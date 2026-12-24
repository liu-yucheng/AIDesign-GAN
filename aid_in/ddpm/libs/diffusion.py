"""Diffusion schedules and reverse-process helpers.

The forward noising process and the simplified training objective follow Ho et al. (2020).
The cosine noise schedule follows Nichol and Dhariwal (2021).
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import math
import typing

import torch
from torch import Tensor


def build_linear_beta_schedule(
    timestep_count: int,
    beta_start: float = 0.0001,
    beta_end: float = 0.02,
) -> Tensor:
    """Build a linear beta schedule.

    Args:
        timestep_count (int): Number of diffusion timesteps.
        beta_start (float): First beta value.
        beta_end (float): Last beta value.

    Returns:
        torch.Tensor: Beta schedule with shape `(timestep_count,)`.
    """
    result = torch.linspace(float(beta_start), float(beta_end), int(timestep_count), dtype=torch.float32)
    return result


def build_cosine_beta_schedule(timestep_count: int, cosine_offset: float = 0.008) -> Tensor:
    """Build a cosine beta schedule.

    Args:
        timestep_count (int): Number of diffusion timesteps.
        cosine_offset (float): Small offset that prevents a zero beta at the start.

    Returns:
        torch.Tensor: Beta schedule with shape `(timestep_count,)`.
    """
    steps = int(timestep_count) + 1
    positions = torch.arange(steps, dtype=torch.float32)
    scaled_positions = (positions / float(timestep_count) + float(cosine_offset)) / (1.0 + float(cosine_offset))
    cumulative_alphas = torch.cos(scaled_positions * math.pi / 2.0) ** 2
    cumulative_alphas = cumulative_alphas / cumulative_alphas[0]
    betas = 1.0 - cumulative_alphas[1:] / cumulative_alphas[:-1]
    betas = torch.clamp(betas, min=1e-8, max=0.999)
    return betas


def build_sampling_indices(sampling_timestep_count: int, timestep_count: int) -> list[int]:
    """Build descending timestep indices for reverse sampling.

    The indices are evenly spaced over the full training schedule and include the first and the last timestep.
    The result contains no duplicate indices.

    Args:
        sampling_timestep_count (int): Requested number of sampling steps.
        timestep_count (int): Number of training timesteps.

    Returns:
        list[int]: Descending zero-based timestep indices.
    """
    total_count = int(timestep_count)
    requested_count = int(sampling_timestep_count)
    requested_count = max(1, min(requested_count, total_count))

    if requested_count == 1:
        values = [total_count - 1]
    else:
        positions = torch.linspace(0.0, float(total_count - 1), requested_count)
        rounded = torch.round(positions).to(torch.long).tolist()
        values = []
        for index in rounded:
            if len(values) == 0 or values[-1] != index:
                values.append(int(index))
    # end if

    result = list(reversed(values))
    return result


class DiffusionSchedule:
    """Forward and reverse diffusion schedule.

    Attributes:
        timestep_count (int): Number of diffusion timesteps.
        betas (torch.Tensor): Beta values with shape `(timestep_count,)`.
        cumulative_alphas (torch.Tensor): Cumulative alpha values with shape `(timestep_count,)`.
    """

    def __init__(
        self,
        timestep_count: int,
        beta_schedule: str = "cosine",
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        cosine_offset: float = 0.008,
        device: typing.Union[torch.device, str, None] = None,
    ) -> None:
        """Initialize the diffusion schedule.

        Args:
            timestep_count (int): Number of diffusion timesteps.
            beta_schedule (str): Schedule name, either `cosine` or `linear`.
            beta_start (float): First beta value for the linear schedule.
            beta_end (float): Last beta value for the linear schedule.
            cosine_offset (float): Offset for the cosine schedule.
            device (typing.Union[torch.device, str, None]): Tensor device.
        """
        schedule_name = str(beta_schedule).lower()
        self.timestep_count = int(timestep_count)
        self.beta_schedule = schedule_name
        self.device = torch.device(device) if device is not None else torch.device("cpu")

        if schedule_name == "cosine":
            betas = build_cosine_beta_schedule(self.timestep_count, cosine_offset)
        elif schedule_name == "linear":
            betas = build_linear_beta_schedule(self.timestep_count, beta_start, beta_end)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
        # end if

        betas = betas.to(self.device)
        alphas = 1.0 - betas
        cumulative_alphas = torch.cumprod(alphas, dim=0)
        previous_cumulative_alphas = torch.cat(
            (torch.ones(1, dtype=alphas.dtype, device=self.device), cumulative_alphas[:-1]),
            dim=0,
        )
        posterior_variances = betas * (1.0 - previous_cumulative_alphas) / (1.0 - cumulative_alphas)
        posterior_variances = torch.clamp(posterior_variances, min=0.0)

        self.betas = betas
        """Beta values."""
        self.alphas = alphas
        """Alpha values."""
        self.cumulative_alphas = cumulative_alphas
        """Cumulative alpha values."""
        self.previous_cumulative_alphas = previous_cumulative_alphas
        """Previous cumulative alpha values."""
        self.posterior_variances = posterior_variances
        """Posterior variances."""

    def sample_timesteps(
        self,
        batch_size: int,
        device: typing.Union[torch.device, str, None] = None,
    ) -> Tensor:
        """Sample uniform random timesteps.

        Args:
            batch_size (int): Batch size.
            device (typing.Union[torch.device, str, None]): Tensor device.

        Returns:
            torch.Tensor: Timestep indices with shape `(batch_size,)`.
        """
        target_device = torch.device(device) if device is not None else self.device
        result = torch.randint(
            0,
            self.timestep_count,
            (int(batch_size),),
            dtype=torch.long,
            device=target_device,
        )
        return result

    def add_noise(self, clean_images: Tensor, noise: Tensor, timesteps: Tensor) -> Tensor:
        """Add forward-process noise to clean images at the given timesteps.

        Args:
            clean_images (torch.Tensor): Clean images with shape `(batch, channels, height, width)`.
            noise (torch.Tensor): Standard normal noise with the same shape as the clean images.
            timesteps (torch.Tensor): Timestep indices with shape `(batch,)`.

        Returns:
            torch.Tensor: Noisy images with the same shape as the clean images.
        """
        cumulative = self.cumulative_alphas.index_select(0, timesteps)
        sqrt_cumulative = torch.sqrt(cumulative).reshape(-1, 1, 1, 1)
        sqrt_one_minus = torch.sqrt(1.0 - cumulative).reshape(-1, 1, 1, 1)
        result = sqrt_cumulative * clean_images + sqrt_one_minus * noise
        return result

    def estimate_clean_images(self, noisy_images: Tensor, predicted_noise: Tensor, timesteps: Tensor) -> Tensor:
        """Estimate clean images from noisy images and predicted noise.

        Args:
            noisy_images (torch.Tensor): Noisy images with shape `(batch, channels, height, width)`.
            predicted_noise (torch.Tensor): Predicted noise with the same shape as the noisy images.
            timesteps (torch.Tensor): Timestep indices with shape `(batch,)`.

        Returns:
            torch.Tensor: Estimated clean images.
        """
        cumulative = self.cumulative_alphas.index_select(0, timesteps)
        sqrt_cumulative = torch.sqrt(cumulative).reshape(-1, 1, 1, 1)
        sqrt_one_minus = torch.sqrt(1.0 - cumulative).reshape(-1, 1, 1, 1)
        result = (noisy_images - sqrt_one_minus * predicted_noise) / sqrt_cumulative
        return result

    def sample_previous(
        self,
        noisy_images: Tensor,
        predicted_noise: Tensor,
        timestep_index: int,
        previous_timestep_index: int,
        noise: typing.Union[Tensor, None] = None,
        clip_estimated_clean: bool = False,
    ) -> Tensor:
        """Sample the previous reverse-process state.

        Args:
            noisy_images (torch.Tensor): Current noisy images.
            predicted_noise (torch.Tensor): Predicted noise for the current timestep.
            timestep_index (int): Zero-based current timestep index.
            previous_timestep_index (int): Zero-based previous timestep index, or `-1` for the clean sample.
            noise (typing.Union[torch.Tensor, None]): Standard normal noise for the previous state.
            clip_estimated_clean (bool): Whether to clamp the clean image estimate to the normalized range `[-1, 1]`.

        Returns:
            torch.Tensor: Previous noisy images, or the clean image estimate when the previous index is `-1`.
        """
        alpha_bar_t = self.cumulative_alphas[int(timestep_index)]
        if int(previous_timestep_index) < 0:
            alpha_bar_previous = torch.ones_like(alpha_bar_t)
        else:
            alpha_bar_previous = self.cumulative_alphas[int(previous_timestep_index)]
        # end if

        beta_t = 1.0 - alpha_bar_t / alpha_bar_previous
        alpha_t = alpha_bar_t / alpha_bar_previous
        one_minus_alpha_bar_t = 1.0 - alpha_bar_t
        one_minus_alpha_bar_previous = 1.0 - alpha_bar_previous
        posterior_variance = (one_minus_alpha_bar_previous / one_minus_alpha_bar_t) * beta_t
        posterior_variance = torch.clamp(posterior_variance, min=0.0)

        estimated_clean = self.estimate_clean_images(
            noisy_images,
            predicted_noise,
            torch.full((noisy_images.shape[0],), int(timestep_index), dtype=torch.long, device=noisy_images.device),
        )
        if clip_estimated_clean:
            estimated_clean = torch.clamp(estimated_clean, -1.0, 1.0)
        clean_coefficient = torch.sqrt(alpha_bar_previous) * beta_t / one_minus_alpha_bar_t
        noisy_coefficient = torch.sqrt(alpha_t) * one_minus_alpha_bar_previous / one_minus_alpha_bar_t
        mean = clean_coefficient * estimated_clean + noisy_coefficient * noisy_images

        if int(previous_timestep_index) < 0:
            result = mean
        else:
            if noise is None:
                noise = torch.randn_like(noisy_images)
            # end if
            result = mean + torch.sqrt(posterior_variance) * noise
        # end if

        return result
