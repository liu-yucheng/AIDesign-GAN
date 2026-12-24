"""Tests for the default flow matching denoiser structure."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib

import torch

from aid_in.fm.libs import configs, defaults, modelers


def test_test_denoiser_structure_runs_and_uses_attention_residuals():
    """Tests that the test denoiser structure runs and uses MDT modules."""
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
    times = torch.tensor([0.25, 0.75], dtype=torch.float32)
    predicted_velocity = denoiser.predict_velocity(noisy_images, times)

    assert predicted_velocity.shape == noisy_images.shape
    assert torch.isfinite(predicted_velocity).all()
    encoder_blocks = [module for module in denoiser.model.modules() if isinstance(module, modelers.MDTEncoderBlock)]
    assert len(encoder_blocks) == 1
    decoder_blocks = [module for module in denoiser.model.modules() if isinstance(module, modelers.MDTDecoderBlock)]
    assert len(decoder_blocks) == 2
    residual_layers = [module for module in denoiser.model.modules() if isinstance(module, modelers.AttentionResidual)]
    assert len(residual_layers) == 10
    cross_layers = [module for module in denoiser.model.modules() if isinstance(module, modelers.CrossAttention)]
    assert len(cross_layers) == 2


def test_test_denoiser_generation_shape_and_finite_values():
    """Tests that ODE sampling returns the requested image count and finite values."""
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


def test_test_denoiser_structure_exports_script():
    """Tests that the default test denoiser supports TorchScript scripting."""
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
    denoiser.model.train(False)
    scripted = torch.jit.script(denoiser.model)
    noisy_images = torch.randn(1, 3, 16, 16)
    times = torch.tensor([0.5], dtype=torch.float32)
    with torch.no_grad():
        predicted_velocity = scripted(noisy_images, times)

    assert predicted_velocity.shape == noisy_images.shape
    assert torch.isfinite(predicted_velocity).all()
