"""Denoiser modeler.

The denoiser predicts the denoised image for a noisy image and a continuous noise level.
The training objective, Karras preconditioning, noise sampling, and DDIM sampling follow Reuss et al. (2024).
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import typing

import torch
from torch import Tensor

from aid_in.libs.dit import accelerations, diffusion, structs
from aid_in.libs.dit.modelers import _helpers, modeler


class DenoiserModeler(modeler.Modeler):
    """Denoiser modeler for a continuous-time Diffusion Transformer."""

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
        self.input_dtypes = [torch.float32, torch.float32]
        self.input_names = ["noisy_images", "noise_levels"]
        self.output_shape = [1, image_channel_count, image_resolution, image_resolution]

        self.schedule = diffusion.MDTContinuousDiffusion(
            sigma_min=float(self.config["sigma_min"]),
            sigma_max=float(self.config["sigma_max"]),
            sigma_data=float(self.config["sigma_data"]),
            noise_location=float(self.config["noise_location"]),
            noise_scale=float(self.config["noise_scale"]),
            device=self.device,
        )
        """Continuous-time diffusion helper."""

        self._init_after_model_setup(train)

    def _move_validation_inputs(
        self,
        clean_images: Tensor,
        noise: Tensor,
        sigmas: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Move validation tensors to the model device and build noisy images."""
        clean_images = clean_images.to(self.device, non_blocking=self.non_blocking)
        noise = noise.to(self.device, non_blocking=self.non_blocking)
        sigmas = sigmas.to(self.device, non_blocking=self.non_blocking)
        noisy_images = self.schedule.add_noise(clean_images, noise, sigmas)
        result = clean_images, noise, sigmas, noisy_images
        return result

    def _weighted_loss(self, predicted_clean: Tensor, clean_images: Tensor, sigmas: Tensor) -> Tensor:
        """Compute the weighted mean squared error in clean image space."""
        squared_error = (predicted_clean.float() - clean_images.float()) ** 2
        per_sample = squared_error.reshape(squared_error.shape[0], -1).mean(dim=1)
        weights = self.schedule.loss_weight(sigmas).float()
        result = torch.mean(per_sample * weights)
        return result

    def train(self, clean_images: Tensor) -> float:
        """Run one training backward pass on a clean image batch.

        The caller must manage gradient clearing and the optimizer step.

        Args:
            clean_images (torch.Tensor): Clean images with shape `(batch, channels, height, width)`.

        Returns:
            float: Weighted mean squared error loss value.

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
                sigmas = self.schedule.sample_sigmas(batch_size, self.device)
                noise = torch.randn_like(clean_images)
                noisy_images = self.schedule.add_noise(clean_images, noise, sigmas)
                predicted_clean = self.model(noisy_images, sigmas)
                loss = self._weighted_loss(predicted_clean, clean_images, sigmas)
            # end with

            loss.backward()
        # end with

        self.model.train(model_training)
        result = float(loss.detach().cpu().item())
        return result

    def validate(self, clean_images: Tensor, noise: Tensor, sigmas: Tensor) -> float:
        """Validate the model on one clean image batch with fixed noise and noise levels.

        Args:
            clean_images (torch.Tensor): Clean images.
            noise (torch.Tensor): Fixed standard normal noise.
            sigmas (torch.Tensor): Fixed continuous noise levels.

        Returns:
            float: Weighted mean squared error loss value.
        """
        model_training = self.model.training
        self.model.train(False)

        with self.autocast(), torch.inference_mode():
            moved_clean, _, moved_sigmas, noisy_images = self._move_validation_inputs(
                clean_images,
                noise,
                sigmas,
            )
            predicted_clean = self.model(noisy_images, moved_sigmas)
            loss = self._weighted_loss(predicted_clean, moved_clean, moved_sigmas)
        # end with

        self.model.train(model_training)
        result = float(loss.detach().cpu().item())
        return result

    def predict_clean(self, noisy_images: Tensor, noise_levels: Tensor) -> Tensor:
        """Predict clean images for noisy images and continuous noise levels.

        Args:
            noisy_images (torch.Tensor): Noisy images.
            noise_levels (torch.Tensor): Continuous noise levels.

        Returns:
            torch.Tensor: Predicted clean images on the CPU.
        """
        model_training = self.model.training
        self.model.train(False)

        with self.autocast(), torch.inference_mode():
            moved_images = noisy_images.to(self.device, non_blocking=self.non_blocking)
            moved_levels = noise_levels.to(self.device, non_blocking=self.non_blocking)
            predicted_clean = self.model(moved_images, moved_levels)
            predicted_clean = predicted_clean.detach()
        # end with

        self.model.train(model_training)
        result = predicted_clean.float().cpu()
        return result

    def predict_noise(self, noisy_images: Tensor, noise_levels: Tensor) -> Tensor:
        """Compatibility alias for `predict_clean`.

        Args:
            noisy_images (torch.Tensor): Noisy images.
            noise_levels (torch.Tensor): Continuous noise levels.

        Returns:
            torch.Tensor: Predicted clean images on the CPU.
        """
        result = self.predict_clean(noisy_images, noise_levels)
        return result

    def create_denoising_preview(
        self,
        clean_images: Tensor,
        noise: Tensor,
        sigmas: Tensor,
    ) -> typing.Tuple[Tensor, Tensor, Tensor]:
        """Create clean, noisy, and denoised-estimate preview tensors.

        Args:
            clean_images (torch.Tensor): Clean images on any device.
            noise (torch.Tensor): Standard normal noise on any device.
            sigmas (torch.Tensor): Continuous noise levels on any device.

        Returns:
            typing.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Clean images, noisy images,
            and denoised estimates on the CPU.
        """
        model_training = self.model.training
        self.model.train(False)

        with self.autocast(), torch.inference_mode():
            moved_clean = clean_images.to(self.device, non_blocking=self.non_blocking)
            moved_noise = noise.to(self.device, non_blocking=self.non_blocking)
            moved_sigmas = sigmas.to(self.device, non_blocking=self.non_blocking)
            noisy_images = self.schedule.add_noise(moved_clean, moved_noise, moved_sigmas)
            estimated_clean = self.model(noisy_images, moved_sigmas)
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
        """Generate images from Gaussian noises with the MDT DDIM sampler.

        Args:
            noises (torch.Tensor): Standard normal initial noises with shape `(batch, channels, height, width)`.
            sampling_timestep_count (int): Number of reverse diffusion steps.

        Returns:
            torch.Tensor: Generated images on the CPU.
        """
        model_training = self.model.training
        self.model.train(False)

        sigma_schedule = diffusion.build_exponential_sigma_schedule(
            int(sampling_timestep_count),
            self.schedule.sigma_min,
            self.schedule.sigma_max,
        )

        with self.autocast(), torch.inference_mode():
            current = noises.to(self.device, non_blocking=self.non_blocking) * self.schedule.sigma_max
            for position in range(len(sigma_schedule) - 1):
                sigma_current = float(sigma_schedule[position])
                sigma_next = float(sigma_schedule[position + 1])
                noise_levels = torch.full(
                    (int(current.shape[0]),),
                    sigma_current,
                    dtype=torch.float32,
                    device=self.device,
                )
                predicted_clean = self.model(current, noise_levels)
                current = self.schedule.sample_previous(
                    current,
                    predicted_clean,
                    sigma_current,
                    sigma_next,
                )
            # end for
        # end with

        self.model.train(model_training)
        result = current.detach().float().cpu()
        return result
