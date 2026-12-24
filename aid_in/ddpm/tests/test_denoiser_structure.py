"""Tests for the default denoiser structure."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib

import torch

from aid_in.ddpm.libs import configs, defaults, modelers


def test_test_denoiser_structure_runs_and_uses_residual_convolutions():
    """Tests that the test denoiser structure runs and uses residual convolutions."""
    model_path = pathlib.Path(defaults.default_test_data_path) / "test_model"
    modelers_config = configs.ModelersConfig.verify(configs.ModelersConfig.load_from_path(model_path))
    denoiser_config = modelers_config["denoiser"]
    denoiser = modelers.DenoiserModeler(
        model_path,
        denoiser_config,
        torch.device("cpu"),
        0,
        train=False,
    )

    noisy_images = torch.randn(2, 3, 16, 16)
    timesteps = torch.tensor([0, 15], dtype=torch.long)
    predicted_noise = denoiser.predict_noise(noisy_images, timesteps)

    assert predicted_noise.shape == noisy_images.shape
    residual_layers = [
        module for module in denoiser.model.modules() if isinstance(module, modelers.ResidualConvolution)
    ]
    assert len(residual_layers) > 0
    shortcuts = [module for module in denoiser.model.modules() if isinstance(module, modelers.WeightedLayerShortcut)]
    assert len(shortcuts) > 0
    assert max(shortcut._weight_logits.numel() for shortcut in shortcuts) >= 5


def test_test_denoiser_generation_shape_and_finite_values():
    """Tests that reverse sampling returns the requested image count and finite values."""
    model_path = pathlib.Path(defaults.default_test_data_path) / "test_model"
    modelers_config = configs.ModelersConfig.verify(configs.ModelersConfig.load_from_path(model_path))
    denoiser_config = modelers_config["denoiser"]
    denoiser = modelers.DenoiserModeler(
        model_path,
        denoiser_config,
        torch.device("cpu"),
        0,
        train=False,
    )

    noises = torch.randn(2, 3, 16, 16)
    images = denoiser.generate(noises, 4)
    assert images.shape == noises.shape
    assert torch.isfinite(images).all()
