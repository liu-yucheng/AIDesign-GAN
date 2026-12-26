"""Flow matching denoiser modeler.

The modeler trains a velocity field with optimal-transport conditional flow matching on a linear
interpolant, following Lipman et al. (2023), Liu et al. (2023), and Tong et al. (2023).
Time sampling follows the logit-normal and time shift recipe of Esser et al. (2024).
The modeler maintains an exponential moving average of the weights for sampling and export.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import math
import os
import pathlib
import typing

import torch
from torch import Tensor

from aid_in.libs import pretrained
from aid_in.libs.fm import accelerations, flow_matching, structs
from aid_in.libs.fm.modelers import _helpers, modeler


class DenoiserModeler(modeler.Modeler):
    """Denoiser modeler for a flow matching transformer."""

    def __init__(
        self,
        model_path: typing.Union[str, pathlib.Path],
        config: dict,
        device: torch.device,
        gpu_count: int,
        train: bool = True,
        aggressive_acceleration: typing.Any = accelerations.DEFAULT_AGGRESSIVE_ACCELERATION,
    ) -> None:
        """Initialize the flow matching denoiser modeler.

        Args:
            model_path (typing.Union[str, pathlib.Path]): Model folder path.
            config (dict): Denoiser configuration.
            device (torch.device): Device for model execution.
            gpu_count (int): Number of GPUs to use.
            train (bool): Whether to create the optimizer and EMA weights.
            aggressive_acceleration (typing.Any): Aggressive acceleration switch.
        """
        super().__init__(
            model_path,
            config,
            device,
            gpu_count,
            aggressive_acceleration=aggressive_acceleration,
        )

        struct_location = pathlib.Path(self.model_path) / str(self.config["struct_name"])
        struct_definition = structs.DenoiserStruct.load(struct_location)
        exec(struct_definition, {"self": self})
        self.model = self.model.to(self.device)
        self.model = _helpers.parallel_model(self.model, self.device, self.gpu_count)

        image_channel_count = int(self.config["image_channel_count"])
        image_resolution = int(self.config["image_resolution"])

        self.input_shapes = [
            [1, image_channel_count, image_resolution, image_resolution],
            [1],
        ]
        self.input_dtypes = [torch.float32, torch.float32]
        self.input_names = ["noisy_images", "times"]
        self.output_shape = [1, image_channel_count, image_resolution, image_resolution]

        self.schedule = flow_matching.FlowMatchingSchedule(
            time_sampling=str(self.config.get("time_sampling", "logit_normal")),
            logit_mean=float(self.config.get("logit_mean", 0.0)),
            logit_std=float(self.config.get("logit_std", 1.0)),
            time_shift=float(self.config.get("time_shift", 1.0)),
            solver=str(self.config.get("solver", "euler")),
            time_profile=str(self.config.get("time_profile", "linear")),
            device=self.device,
        )
        """Flow matching schedule."""

        self._init_after_model_setup(train)

        self._ema_decay = float(self.config.get("ema_decay", 0.0))
        """Exponential moving average decay."""
        self._ema_model: typing.Union[torch.nn.Module, None] = None
        """Exponential moving average model copy."""
        self._ema_step_count = 0
        """Number of optimizer steps applied to the EMA weights."""
        if self._ema_decay > 0.0:
            self._ema_model = copy.deepcopy(self.model)
            self._ema_model.to(self.device)
            self._ema_model.train(False)

        optimizer_config = self.config["adamw_optimizer"]
        self._base_learning_rate = float(optimizer_config["learning_rate"])
        """Base learning rate."""
        self._lr_schedule = str(self.config.get("lr_schedule", "constant")).lower()
        """Learning rate schedule name."""
        self._warmup_epochs = int(self.config.get("warmup_epochs", 0))
        """Warmup epoch count for the cosine schedule."""
        self._min_learning_rate_ratio = float(self.config.get("min_learning_rate_ratio", 0.05))
        """Minimum learning rate ratio for the cosine schedule."""

    def _find_inference_model(self) -> torch.nn.Module:
        """Return the model used for sampling, previews, and export.

        Returns:
            torch.nn.Module: EMA model when available, otherwise the raw model.
        """
        if self._ema_model is not None:
            result = self._ema_model
        else:
            result = self.model
        return result

    def load_pretrained(self) -> typing.Union[dict, None]:
        """Load compatible raw and exponential moving average weights from the pre-trained model.

        The `auto` weight type pairs raw model weights with exponential moving average weights when both exist.
        The method also resets the exponential moving average step count.

        Returns:
            typing.Union[dict, None]: Match report, or None when no pre-trained model is configured.

        Raises:
            FileNotFoundError: If the pre-trained model or state file does not exist.
            ValueError: If the weight type is unsupported or no parameter matches.
        """
        if not self.has_pretrained():
            return None

        pretrained_model_path = str(self.config[pretrained.PRETRAINED_MODEL_PATH_KEY])
        location = pretrained.resolve_pretrained_state_location(self.model_path, pretrained_model_path)
        weight_type = str(
            self.config.get(pretrained.PRETRAINED_WEIGHT_TYPE_KEY, pretrained.DEFAULT_PRETRAINED_WEIGHT_TYPE)
        )
        model_state, ema_state, source_weight_type = pretrained.load_pretrained_states(location, weight_type)
        report = pretrained.apply_pretrained_state(self.model, model_state)

        if self._ema_model is not None:
            ema_report = pretrained.apply_pretrained_state(self._ema_model, ema_state)
            report["ema_matched_tensor_count"] = ema_report["matched_tensor_count"]
            report["ema_total_target_tensor_count"] = ema_report["total_target_tensor_count"]
            self._ema_step_count = 0

        report["source_model_path"] = pretrained_model_path
        report["source_state_location"] = location
        report["source_weight_type"] = source_weight_type
        self.pretrained_report = report
        return report

    def _state_dict_on_cpu(self, model: torch.nn.Module) -> dict:
        """Return a CPU state dictionary copy for a model.

        Args:
            model (torch.nn.Module): Source model.

        Returns:
            dict: State dictionary with CPU tensors.
        """
        result = {}
        for key, value in model.state_dict().items():
            if isinstance(value, torch.Tensor):
                result[key] = value.detach().cpu().clone()
            else:
                result[key] = copy.deepcopy(value)
        return result

    def load(self) -> None:
        """Load the latest model, EMA, optimizer, and coordinator checkpoint files."""
        super().load()

        if self._ema_model is None:
            return

        state_location, optimizer_location, coords_location = _helpers.find_save_locations(
            self.model_path, self.config
        )
        slot_locations = _helpers.find_checkpoint_locations(state_location, optimizer_location, coords_location)
        state_current, _, _ = slot_locations["curr"]
        loaded = None

        if os.path.exists(state_current):
            loaded = _helpers.load_torch_file(state_current, map_location="cpu", weights_only=True)

        if isinstance(loaded, dict) and "ema_state_dict" in loaded:
            self._ema_model.load_state_dict(loaded["ema_state_dict"])
        else:
            self._ema_model.load_state_dict(self.model.state_dict())
        self._ema_model.to(self.device)
        self._ema_model.train(False)

    def save(
        self,
        training_state: typing.Union[dict, None] = None,
        epoch_number: typing.Union[int, None] = None,
        reset_history: bool = False,
    ) -> None:
        """Save raw and EMA model weights, optimizer state, and coordinator state.

        Args:
            training_state (typing.Union[dict, None]): Training loop information.
            epoch_number (typing.Union[int, None]): Epoch number of the checkpoint.
            reset_history (bool): Whether to remove previous epoch checkpoints first.
        """
        state_location, optimizer_location, coords_location = _helpers.find_save_locations(
            self.model_path, self.config
        )
        slot_locations = _helpers.find_checkpoint_locations(state_location, optimizer_location, coords_location)
        state_current, optimizer_current, coords_current = slot_locations["curr"]
        same_epoch = self.saved_epoch_number is not None and self.saved_epoch_number == epoch_number
        has_epoch_history = self.saved_epoch_number is None or self.saved_epoch_number >= 1
        should_rotate = (
            not reset_history
            and epoch_number is not None
            and epoch_number >= 1
            and not same_epoch
            and has_epoch_history
            and os.path.exists(state_current)
        )

        if reset_history:
            _helpers.clear_checkpoint_files(state_location, optimizer_location, coords_location)
        elif should_rotate:
            _helpers.rotate_checkpoint_files(state_location, optimizer_location, coords_location)

        model_state = self._state_dict_on_cpu(self.model)
        if self._ema_model is not None:
            ema_state = self._state_dict_on_cpu(self._ema_model)
        else:
            ema_state = model_state
        checkpoint = {
            "model_state_dict": model_state,
            "ema_state_dict": ema_state,
        }
        _helpers.save_torch_file(checkpoint, state_current)

        if self.optim is not None:
            _helpers.save_optimizer_state(self.optim, optimizer_current)

        _helpers.save_coords_state(training_state, epoch_number, coords_current)
        self.saved_epoch_number = epoch_number

    def step_optim(self) -> None:
        """Update the model parameters and the exponential moving average weights."""
        super().step_optim()

        if self._ema_model is None or self._ema_decay <= 0.0 or self.optim is None:
            return

        decay = min(max(self._ema_decay, 0.0), 0.99999)
        with torch.no_grad():
            for ema_parameter, parameter in zip(self._ema_model.parameters(), self.model.parameters()):
                ema_parameter.data.mul_(decay).add_(parameter.data, alpha=1.0 - decay)
            for ema_buffer, buffer in zip(self._ema_model.buffers(), self.model.buffers()):
                ema_buffer.copy_(buffer)
        self._ema_step_count += 1

    def set_training_progress(self, completed_epoch_count: int, total_epoch_count: int) -> None:
        """Set the learning rate for the completed epoch count.

        Args:
            completed_epoch_count (int): Number of completed epochs.
            total_epoch_count (int): Total number of epochs in the training run.
        """
        if self.optim is None:
            return

        if self._lr_schedule != "cosine":
            return

        warmup = max(0, min(int(self._warmup_epochs), int(total_epoch_count) - 1))
        completed = max(0, int(completed_epoch_count))
        total = max(1, int(total_epoch_count))

        if warmup > 0 and completed < warmup:
            scale = float(completed + 1) / float(warmup + 1)
        else:
            remaining_epochs = max(1, total - warmup)
            progress = min(1.0, max(0.0, float(completed - warmup) / float(remaining_epochs)))
            minimum = min(max(self._min_learning_rate_ratio, 0.0), 1.0)
            scale = minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(progress * math.pi))
        # end if

        learning_rate = self._base_learning_rate * scale
        for parameter_group in self.optim.param_groups:
            parameter_group["lr"] = learning_rate

    def train(self, clean_images: Tensor) -> float:
        """Run one training backward pass on a clean image batch.

        The caller must manage gradient clearing and the optimizer step.

        Args:
            clean_images (torch.Tensor): Clean images with shape `(batch, channels, height, width)`.

        Returns:
            float: Mean squared error velocity loss value.

        Raises:
            ValueError: If the optimizer is None.
        """
        if self.optim is None:
            raise ValueError("self.optim cannot be None")

        model_training = self.model.training
        self.model.train(True)

        with self.activation_offloading():
            with self.autocast():
                clean_images = clean_images.to(self.device, non_blocking=self.non_blocking)
                batch_size = int(clean_images.shape[0])
                noises = torch.randn_like(clean_images)
                times = self.schedule.sample_times(batch_size, self.device)
                noisy_images = self.schedule.interpolate(clean_images, noises, times)
                target_velocity = self.schedule.target_velocity(clean_images, noises)
                predicted_velocity = self.model(noisy_images, times)
                loss = self.schedule.loss(predicted_velocity, target_velocity)
            # end with

            loss.backward()
        # end with

        self.model.train(model_training)
        result = float(loss.detach().cpu().item())
        return result

    def validate(self, clean_images: Tensor, noise: Tensor, times: Tensor) -> float:
        """Validate the model on one clean image batch with fixed noise and times.

        Args:
            clean_images (torch.Tensor): Clean images.
            noise (torch.Tensor): Fixed standard normal noise.
            times (torch.Tensor): Fixed times in the unit interval.

        Returns:
            float: Mean squared error velocity loss value.
        """
        inference_model = self._find_inference_model()
        model_training = inference_model.training
        inference_model.train(False)

        with self.autocast(), torch.inference_mode():
            moved_clean = clean_images.to(self.device, non_blocking=self.non_blocking)
            moved_noise = noise.to(self.device, non_blocking=self.non_blocking)
            moved_times = times.to(self.device, non_blocking=self.non_blocking)
            noisy_images = self.schedule.interpolate(moved_clean, moved_noise, moved_times)
            target_velocity = self.schedule.target_velocity(moved_clean, moved_noise)
            predicted_velocity = inference_model(noisy_images, moved_times)
            loss = self.schedule.loss(predicted_velocity, target_velocity)
        # end with

        if inference_model is self.model:
            self.model.train(model_training)
        result = float(loss.detach().cpu().item())
        return result

    def predict_velocity(self, noisy_images: Tensor, times: Tensor) -> Tensor:
        """Predict velocities for interpolant states and continuous times.

        Args:
            noisy_images (torch.Tensor): Interpolant states.
            times (torch.Tensor): Continuous times in the unit interval.

        Returns:
            torch.Tensor: Predicted velocities on the CPU.
        """
        inference_model = self._find_inference_model()
        model_training = inference_model.training
        inference_model.train(False)

        with self.autocast(), torch.inference_mode():
            moved_images = noisy_images.to(self.device, non_blocking=self.non_blocking)
            moved_times = times.to(self.device, non_blocking=self.non_blocking)
            predicted_velocity = inference_model(moved_images, moved_times)
            predicted_velocity = predicted_velocity.detach()
        # end with

        if inference_model is self.model:
            self.model.train(model_training)
        result = predicted_velocity.float().cpu()
        return result

    def create_denoising_preview(
        self,
        clean_images: Tensor,
        noise: Tensor,
        times: Tensor,
    ) -> typing.Tuple[Tensor, Tensor, Tensor]:
        """Create clean, interpolated, and one-step clean-estimate preview tensors.

        Args:
            clean_images (torch.Tensor): Clean images on any device.
            noise (torch.Tensor): Standard normal noise on any device.
            times (torch.Tensor): Continuous times in the unit interval on any device.

        Returns:
            typing.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Clean images,
            interpolated states, and estimated clean images on the CPU.
        """
        inference_model = self._find_inference_model()
        model_training = inference_model.training
        inference_model.train(False)

        with self.autocast(), torch.inference_mode():
            moved_clean = clean_images.to(self.device, non_blocking=self.non_blocking)
            moved_noise = noise.to(self.device, non_blocking=self.non_blocking)
            moved_times = times.to(self.device, non_blocking=self.non_blocking)
            noisy_images = self.schedule.interpolate(moved_clean, moved_noise, moved_times)
            predicted_velocity = inference_model(noisy_images, moved_times)
            scales = moved_times.reshape(-1, 1, 1, 1)
            estimated_clean = noisy_images - scales * predicted_velocity
            estimated_clean = torch.clamp(estimated_clean, -1.0, 1.0)
        # end with

        if inference_model is self.model:
            self.model.train(model_training)
        result = (
            moved_clean.detach().float().cpu(),
            noisy_images.detach().float().cpu(),
            estimated_clean.detach().float().cpu(),
        )
        return result

    def generate(self, noises: Tensor, sampling_timestep_count: int) -> Tensor:
        """Generate images from Gaussian noises with the flow matching ODE solver.

        Args:
            noises (torch.Tensor): Standard normal initial noises with shape `(batch, channels, height, width)`.
            sampling_timestep_count (int): Number of integration steps.

        Returns:
            torch.Tensor: Generated images on the CPU.
        """
        inference_model = self._find_inference_model()
        model_training = inference_model.training
        inference_model.train(False)

        with self.autocast(), torch.inference_mode():
            current = noises.to(self.device, non_blocking=self.non_blocking)

            def velocity_function(state: Tensor, times: Tensor) -> Tensor:
                """Evaluate the velocity field."""
                return inference_model(state, times)

            current = flow_matching.integrate_velocity(
                velocity_function,
                current,
                int(sampling_timestep_count),
                solver=self.schedule.solver,
                time_profile=self.schedule.time_profile,
            )
            current = torch.clamp(current, -1.0, 1.0)
        # end with

        if inference_model is self.model:
            self.model.train(model_training)
        result = current.detach().float().cpu()
        return result

    def export_model(
        self,
        to_path: typing.Union[str, pathlib.Path],
        script_name: str,
        onnx_name: str,
    ) -> None:
        """Export the EMA or raw model in TorchScript and ONNX formats.

        Args:
            to_path (typing.Union[str, pathlib.Path]): Export folder path.
            script_name (str): TorchScript file name.
            onnx_name (str): ONNX file name.
        """
        inference_model = self._find_inference_model()
        inference_model.train(False)
        script_location = str(pathlib.Path(str(to_path)) / str(script_name))
        onnx_location = str(pathlib.Path(str(to_path)) / str(onnx_name))
        _helpers.save_torch_script(
            inference_model,
            script_location,
            self.input_shapes,
            self.input_dtypes,
            self.torch_cpu,
            self.device,
            input_names=self.input_names,
        )
        _helpers.save_onnx(
            inference_model,
            onnx_location,
            self.input_shapes,
            self.input_dtypes,
            self.torch_cpu,
            self.device,
            input_names=self.input_names,
            output_names=["predicted_velocity"],
        )
