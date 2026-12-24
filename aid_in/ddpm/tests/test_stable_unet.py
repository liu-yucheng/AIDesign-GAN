"""Tests for the stable residual U-Net denoiser."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import torch

from aid_in.ddpm.libs.modelers import stable_unet


def test_stable_denoising_unet_forward_shape_and_finite_values():
    """Tests that the stable denoiser maps noisy images and timesteps to finite noise predictions."""
    model = stable_unet.StableDenoisingUNet(
        image_channel_count=3,
        feature_map_count=8,
        image_resolution=8,
        timestep_count=100,
        channel_multipliers=[1, 2],
        time_embedding_feature_count=16,
    )
    model.train(True)
    noisy_images = torch.randn(2, 3, 8, 8)
    timesteps = torch.tensor([0, 99], dtype=torch.long)
    predicted_noise = model(noisy_images, timesteps)

    assert predicted_noise.shape == noisy_images.shape
    assert torch.isfinite(predicted_noise).all()


def test_stable_denoising_unet_scripts_and_runs():
    """Tests that the stable denoiser supports TorchScript export."""
    model = stable_unet.StableDenoisingUNet(
        image_channel_count=3,
        feature_map_count=8,
        image_resolution=8,
        timestep_count=100,
        channel_multipliers=[1, 2],
        time_embedding_feature_count=16,
    )
    model.train(False)
    scripted_model = torch.jit.script(model)
    noisy_images = torch.randn(2, 3, 8, 8)
    timesteps = torch.tensor([0, 50], dtype=torch.long)
    with torch.no_grad():
        predicted_noise = scripted_model(noisy_images, timesteps)

    assert predicted_noise.shape == noisy_images.shape
    assert torch.isfinite(predicted_noise).all()
