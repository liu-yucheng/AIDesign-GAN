"""Denoiser modeler.

The denoiser predicts forward-process noise for a noisy image and a diffusion timestep.
The training objective and reverse sampling follow Ho et al. (2020).
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import typing

import torch
from torch import Tensor

from aid_in.libs.ddpm import accelerations, diffusion, structs
from aid_in.libs.ddpm.modelers import _helpers, modeler


class DenoiserModeler(modeler.Modeler):
    """Denoiser modeler for a denoising diffusion probabilistic model."""

    def __init__(
        self,
        model_path: typing.Union[str, pathlib.Path],
        config: dict,
        device: torch.device,
        gpu_count: int,
        train: bool = True,
        aggressive_acceleration: typing.Any = accelerations.DEFAULT_AGGRESSIVE_ACCELERATION,
    ) -> None:
        """Initialize the denoiser modeler.

        Args:
            model_path (typing.Union[str, pathlib.Path]): Model folder path.
            config (dict): Denoiser configuration.
            device (torch.device): Device for model execution.
            gpu_count (int): Number of GPUs to use.
            train (bool): Whether to create the optimizer.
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
        self.input_dtypes = [torch.float32, torch.long]
        self.input_names = ["noisy_images", "timesteps"]
        self.output_shape = [1, image_channel_count, image_resolution, image_resolution]

        self.schedule = diffusion.DiffusionSchedule(
            timestep_count=int(self.config["timestep_count"]),
            beta_schedule=str(self.config["beta_schedule"]),
            beta_start=float(self.config["beta_start"]),
            beta_end=float(self.config["beta_end"]),
            cosine_offset=float(self.config["cosine_offset"]),
            device=self.device,
        )
        """Diffusion schedule."""

        self._init_after_model_setup(train)

    def _move_validation_inputs(
        self,
        clean_images: Tensor,
        noise: Tensor,
        timesteps: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Move validation tensors to the model device and build noisy images."""
        clean_images = clean_images.to(self.device, non_blocking=self.non_blocking)
        noise = noise.to(self.device, non_blocking=self.non_blocking)
        timesteps = timesteps.to(self.device, non_blocking=self.non_blocking)
        noisy_images = self.schedule.add_noise(clean_images, noise, timesteps)
        result = clean_images, noise, timesteps, noisy_images
        return result

    def train(self, clean_images: Tensor) -> float:
        """Run one training backward pass on a clean image batch.

        The caller must manage gradient clearing and the optimizer step.

        Args:
            clean_images (torch.Tensor): Clean images with shape `(batch, channels, height, width)`.

        Returns:
            float: Mean squared error loss value.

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
                timesteps = self.schedule.sample_timesteps(batch_size, self.device)
                noise = torch.randn_like(clean_images)
                noisy_images = self.schedule.add_noise(clean_images, noise, timesteps)
                predicted_noise = self.model(noisy_images, timesteps)
                loss = torch.nn.functional.mse_loss(predicted_noise.float(), noise.float())
            # end with

            loss.backward()
        # end with

        self.model.train(model_training)
        result = float(loss.detach().cpu().item())
        return result

    def validate(self, clean_images: Tensor, noise: Tensor, timesteps: Tensor) -> float:
        """Validate the model on one clean image batch with fixed noise and timesteps.

        Args:
            clean_images (torch.Tensor): Clean images.
            noise (torch.Tensor): Fixed standard normal noise.
            timesteps (torch.Tensor): Fixed timestep indices.

        Returns:
            float: Mean squared error loss value.
        """
        model_training = self.model.training
        self.model.train(False)

        with self.autocast(), torch.inference_mode():
            _, moved_noise, moved_timesteps, noisy_images = self._move_validation_inputs(
                clean_images,
                noise,
                timesteps,
            )
            predicted_noise = self.model(noisy_images, moved_timesteps)
            loss = torch.nn.functional.mse_loss(predicted_noise.float(), moved_noise.float())
        # end with

        self.model.train(model_training)
        result = float(loss.detach().cpu().item())
        return result

    def predict_noise(self, noisy_images: Tensor, timesteps: Tensor) -> Tensor:
        """Predict noise for noisy images and timesteps.

        Args:
            noisy_images (torch.Tensor): Noisy images.
            timesteps (torch.Tensor): Timestep indices.

        Returns:
            torch.Tensor: Predicted noise on the CPU.
        """
        model_training = self.model.training
        self.model.train(False)

        with self.autocast(), torch.inference_mode():
            moved_images = noisy_images.to(self.device, non_blocking=self.non_blocking)
            moved_timesteps = timesteps.to(self.device, non_blocking=self.non_blocking)
            predicted_noise = self.model(moved_images, moved_timesteps)
            predicted_noise = predicted_noise.detach()
        # end with

        self.model.train(model_training)
        result = predicted_noise.float().cpu()
        return result

    def create_denoising_preview(
        self,
        clean_images: Tensor,
        noise: Tensor,
        timesteps: Tensor,
    ) -> typing.Tuple[Tensor, Tensor, Tensor]:
        """Create clean, noisy, and denoised-estimate preview tensors.

        Args:
            clean_images (torch.Tensor): Clean images on any device.
            noise (torch.Tensor): Standard normal noise on any device.
            timesteps (torch.Tensor): Timestep indices on any device.

        Returns:
            typing.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Clean images, noisy images,
            and denoised estimates on the CPU.
        """
        model_training = self.model.training
        self.model.train(False)

        with self.autocast(), torch.inference_mode():
            moved_clean = clean_images.to(self.device, non_blocking=self.non_blocking)
            moved_noise = noise.to(self.device, non_blocking=self.non_blocking)
            moved_timesteps = timesteps.to(self.device, non_blocking=self.non_blocking)
            noisy_images = self.schedule.add_noise(moved_clean, moved_noise, moved_timesteps)
            predicted_noise = self.model(noisy_images, moved_timesteps)
            estimated_clean = self.schedule.estimate_clean_images(noisy_images, predicted_noise, moved_timesteps)
            estimated_clean = torch.clamp(estimated_clean, -1.0, 1.0)
        # end with

        self.model.train(model_training)
        result = (
            moved_clean.detach().float().cpu(),
            noisy_images.detach().float().cpu(),
            estimated_clean.detach().float().cpu(),
        )
        return result

    def generate(self, noises: Tensor, sampling_timestep_count: int) -> Tensor:
        """Generate images from Gaussian noises by reverse diffusion.

        Args:
            noises (torch.Tensor): Initial noises with shape `(batch, channels, height, width)`.
            sampling_timestep_count (int): Number of reverse diffusion steps.

        Returns:
            torch.Tensor: Generated images on the CPU.
        """
        model_training = self.model.training
        self.model.train(False)

        sampling_indices = diffusion.build_sampling_indices(
            int(sampling_timestep_count),
            self.schedule.timestep_count,
        )

        with self.autocast(), torch.inference_mode():
            current = noises.to(self.device, non_blocking=self.non_blocking)
            for position, timestep_index in enumerate(sampling_indices):
                if position + 1 < len(sampling_indices):
                    previous_index = sampling_indices[position + 1]
                else:
                    previous_index = -1
                # end if

                timesteps = torch.full(
                    (int(current.shape[0]),),
                    int(timestep_index),
                    dtype=torch.long,
                    device=self.device,
                )
                predicted_noise = self.model(current, timesteps)
                step_noise = None
                if previous_index >= 0:
                    step_noise = torch.randn_like(current)
                # end if
                current = self.schedule.sample_previous(
                    current,
                    predicted_noise,
                    int(timestep_index),
                    int(previous_index),
                    step_noise,
                    clip_estimated_clean=True,
                )
            # end for
        # end with

        self.model.train(model_training)
        result = current.detach().float().cpu()
        return result
