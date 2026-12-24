"""Conditional flow matching schedules and ODE sampling helpers.

The implementation follows optimal-transport conditional flow matching (OT-CFM) with linear
interpolants from Lipman et al. (2023), Liu et al. (2023), and Tong et al. (2023).
The logit-normal timestep sampling and resolution-dependent time shift follow Esser et al. (2024).
The nonuniform integration profiles follow the velocity-profile rescheduling study of Bondar and
Babenko (2026).
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import math
import typing

import torch
from torch import Tensor


def apply_time_shift(times: Tensor, shift: float = 1.0) -> Tensor:
    """Apply the resolution-dependent time shift of rectified flow.

    Args:
        times (torch.Tensor): Times in the unit interval with shape `(sample,)`.
        shift (float): Positive shift value. A value of one keeps the times unchanged.

    Returns:
        torch.Tensor: Shifted times in the unit interval.

    Raises:
        ValueError: If the shift value is not positive.
    """
    value = float(shift)
    if value <= 0.0:
        raise ValueError("shift must be positive")
    denominator = 1.0 + (value - 1.0) * times
    result = value * times / denominator
    return result


def sample_logit_normal_times(
    sample_count: int,
    mean: float = 0.0,
    standard_deviation: float = 1.0,
    shift: float = 1.0,
    device: typing.Union[torch.device, str, None] = None,
) -> Tensor:
    """Sample training times from a shifted logit-normal distribution.

    The logit-normal distribution puts more weight on intermediate times, as in Stable
    Diffusion 3.

    Args:
        sample_count (int): Number of times to sample.
        mean (float): Mean of the normal distribution in logit space.
        standard_deviation (float): Standard deviation in logit space.
        shift (float): Positive resolution-dependent shift value.
        device (typing.Union[torch.device, str, None]): Tensor device.

    Returns:
        torch.Tensor: Times in the unit interval with shape `(sample_count,)`.

    Raises:
        ValueError: If the standard deviation or shift is not positive.
    """
    count = int(sample_count)
    deviation = float(standard_deviation)
    if count < 1:
        raise ValueError("sample_count must be at least one")
    if deviation <= 0.0:
        raise ValueError("standard_deviation must be positive")

    target_device = torch.device(device) if device is not None else torch.device("cpu")
    normal = torch.randn(count, dtype=torch.float32, device=target_device)
    logits = float(mean) + deviation * normal
    times = torch.sigmoid(logits)
    result = apply_time_shift(times, float(shift))
    return result


def sample_uniform_times(
    sample_count: int,
    shift: float = 1.0,
    device: typing.Union[torch.device, str, None] = None,
) -> Tensor:
    """Sample training times from a shifted uniform distribution.

    Args:
        sample_count (int): Number of times to sample.
        shift (float): Positive resolution-dependent shift value.
        device (typing.Union[torch.device, str, None]): Tensor device.

    Returns:
        torch.Tensor: Times in the unit interval with shape `(sample_count,)`.

    Raises:
        ValueError: If the sample count is below one.
    """
    count = int(sample_count)
    if count < 1:
        raise ValueError("sample_count must be at least one")
    target_device = torch.device(device) if device is not None else torch.device("cpu")
    times = torch.rand(count, dtype=torch.float32, device=target_device)
    result = apply_time_shift(times, float(shift))
    return result


def build_time_grid(
    sampling_step_count: int,
    profile: str = "linear",
) -> list[float]:
    """Build an increasing integration grid from noise time zero to data time one.

    The `linear` profile uses uniform steps.
    The `ease_in_out` profile uses a raised-cosine movement profile with slow start and end
    segments.

    Args:
        sampling_step_count (int): Number of integration steps.
        profile (str): Integration profile name, either `linear` or `ease_in_out`.

    Returns:
        list[float]: Increasing time grid with `sampling_step_count + 1` values.

    Raises:
        ValueError: If the step count is below one or the profile is unknown.
    """
    steps = int(sampling_step_count)
    if steps < 1:
        raise ValueError("sampling_step_count must be at least one")

    profile_name = str(profile).lower()
    positions = [index / float(steps) for index in range(steps + 1)]

    if profile_name == "linear":
        result = positions
    elif profile_name == "ease_in_out":
        result = [0.5 * (1.0 - math.cos(math.pi * position)) for position in positions]
    else:
        raise ValueError(f"Unknown time profile: {profile}")

    result[0] = 0.0
    result[-1] = 1.0
    return result


def integrate_velocity(
    velocity_function: typing.Callable[[Tensor, Tensor], Tensor],
    noises: Tensor,
    sampling_step_count: int,
    solver: str = "euler",
    time_profile: str = "linear",
) -> Tensor:
    """Integrate a learned velocity field from noise time zero to data time one.

    The `euler` solver uses one network evaluation per step.
    The `heun` solver uses two network evaluations per step and second-order accuracy.

    Args:
        velocity_function (typing.Callable[[Tensor, Tensor], Tensor]): Function that maps
            `(state, times)` to the predicted velocity.
        noises (torch.Tensor): Initial Gaussian noises with shape `(batch, channels, height, width)`.
        sampling_step_count (int): Number of integration steps.
        solver (str): Solver name, either `euler` or `heun`.
        time_profile (str): Integration profile name, either `linear` or `ease_in_out`.

    Returns:
        torch.Tensor: Final generated states.

    Raises:
        ValueError: If the solver name is unknown or a predicted shape is wrong.
    """
    solver_name = str(solver).lower()
    if solver_name not in {"euler", "heun"}:
        raise ValueError(f"Unknown solver: {solver}")

    grid = build_time_grid(sampling_step_count, time_profile)
    current = noises
    batch_size = int(current.shape[0])

    for position in range(len(grid) - 1):
        current_time = float(grid[position])
        next_time = float(grid[position + 1])
        step_size = next_time - current_time
        current_times = torch.full(
            (batch_size,),
            current_time,
            dtype=torch.float32,
            device=current.device,
        )
        next_times = torch.full(
            (batch_size,),
            next_time,
            dtype=torch.float32,
            device=current.device,
        )
        first_velocity = velocity_function(current, current_times)

        if first_velocity.shape != current.shape:
            raise ValueError("Predicted velocity shape must match the state shape")

        if solver_name == "heun":
            predicted_next = current + step_size * first_velocity
            second_velocity = velocity_function(predicted_next, next_times)
            if second_velocity.shape != current.shape:
                raise ValueError("Predicted velocity shape must match the state shape")
            current = current + 0.5 * step_size * (first_velocity + second_velocity)
        else:
            current = current + step_size * first_velocity
        # end if

    result = current
    return result


class FlowMatchingSchedule:
    """Linear-interpolant conditional flow matching schedule.

    Attributes:
        time_sampling (str): Time sampling distribution name.
        logit_mean (float): Logit-normal mean.
        logit_std (float): Logit-normal standard deviation.
        time_shift (float): Resolution-dependent time shift.
        solver (str): ODE solver name.
        time_profile (str): Integration profile name.
        device (torch.device): Tensor device.
    """

    def __init__(
        self,
        time_sampling: str = "logit_normal",
        logit_mean: float = 0.0,
        logit_std: float = 1.0,
        time_shift: float = 1.0,
        solver: str = "euler",
        time_profile: str = "linear",
        device: typing.Union[torch.device, str, None] = None,
    ) -> None:
        """Initialize the flow matching schedule.

        Args:
            time_sampling (str): Time sampling distribution, `logit_normal` or `uniform`.
            logit_mean (float): Logit-normal mean.
            logit_std (float): Logit-normal standard deviation.
            time_shift (float): Positive resolution-dependent time shift.
            solver (str): ODE solver, `euler` or `heun`.
            time_profile (str): Integration profile, `linear` or `ease_in_out`.
            device (typing.Union[torch.device, str, None]): Tensor device.

        Raises:
            ValueError: If a schedule parameter is unknown or invalid.
        """
        self.time_sampling = str(time_sampling).lower()
        self.logit_mean = float(logit_mean)
        self.logit_std = float(logit_std)
        self.time_shift = float(time_shift)
        self.solver = str(solver).lower()
        self.time_profile = str(time_profile).lower()
        self.device = torch.device(device) if device is not None else torch.device("cpu")

        if self.time_sampling not in {"logit_normal", "uniform"}:
            raise ValueError(f"Unknown time sampling: {time_sampling}")
        if self.logit_std <= 0.0:
            raise ValueError("logit_std must be positive")
        if self.time_shift <= 0.0:
            raise ValueError("time_shift must be positive")
        if self.solver not in {"euler", "heun"}:
            raise ValueError(f"Unknown solver: {solver}")
        if self.time_profile not in {"linear", "ease_in_out"}:
            raise ValueError(f"Unknown time profile: {time_profile}")

    def sample_times(
        self,
        sample_count: int,
        device: typing.Union[torch.device, str, None] = None,
    ) -> Tensor:
        """Sample training times from the configured distribution.

        Args:
            sample_count (int): Number of times to sample.
            device (typing.Union[torch.device, str, None]): Tensor device.

        Returns:
            torch.Tensor: Times in the unit interval with shape `(sample_count,)`.
        """
        target_device = torch.device(device) if device is not None else self.device
        if self.time_sampling == "logit_normal":
            result = sample_logit_normal_times(
                sample_count,
                self.logit_mean,
                self.logit_std,
                self.time_shift,
                target_device,
            )
        else:
            result = sample_uniform_times(sample_count, self.time_shift, target_device)
        return result

    def interpolate(self, clean_images: Tensor, noises: Tensor, times: Tensor) -> Tensor:
        """Build the linear interpolant between noises and clean images.

        Args:
            clean_images (torch.Tensor): Clean images with shape `(batch, channels, height, width)`.
            noises (torch.Tensor): Standard normal noises with the same shape as the clean images.
            times (torch.Tensor): Times in the unit interval with shape `(batch,)`.

        Returns:
            torch.Tensor: Interpolant states with the same shape as the clean images.
        """
        scales = times.to(device=clean_images.device, dtype=clean_images.dtype).reshape(-1, 1, 1, 1)
        result = (1.0 - scales) * noises + scales * clean_images
        return result

    def target_velocity(self, clean_images: Tensor, noises: Tensor) -> Tensor:
        """Compute the constant conditional velocity for a linear interpolant.

        Args:
            clean_images (torch.Tensor): Clean images with shape `(batch, channels, height, width)`.
            noises (torch.Tensor): Standard normal noises with the same shape as the clean images.

        Returns:
            torch.Tensor: Velocity targets with the same shape as the clean images.
        """
        result = clean_images - noises
        return result

    def loss(self, predicted_velocity: Tensor, target_velocity: Tensor) -> Tensor:
        """Compute the flow matching mean squared error loss.

        Args:
            predicted_velocity (torch.Tensor): Predicted velocity.
            target_velocity (torch.Tensor): Target velocity.

        Returns:
            torch.Tensor: Scalar mean squared error over the batch and tensor elements.
        """
        squared_error = (predicted_velocity.float() - target_velocity.float()) ** 2
        per_sample = squared_error.reshape(squared_error.shape[0], -1).mean(dim=1)
        result = torch.mean(per_sample)
        return result
