"""Tests for the Diffusion Transformer denoiser and Attention Residuals."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pytest
import torch

from aid_in.libs.dit.modelers import attention_residuals, dit_model, interpolation


def test_linear_interpolation_matches_endpoints_and_shape():
    """Tests that n-dimensional linear interpolation fits any tensor rank."""
    source = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    target_shape = [2, 5, 7]
    resized = interpolation.linearly_interpolate_tensor(source, target_shape)

    assert resized.shape == (2, 5, 7)
    assert resized[0, 0, 0].item() == pytest.approx(source[0, 0, 0].item())
    assert resized[0, -1, -1].item() == pytest.approx(source[0, -1, -1].item())


def test_linear_interpolation_fits_four_dimensional_tensors():
    """Tests that n-dimensional linear interpolation fits image tensors of different sizes."""
    source = torch.randn(2, 3, 4, 4)
    target_shape = [2, 5, 6, 8]
    resized = interpolation.linearly_interpolate_tensor(source, target_shape)

    assert resized.shape == (2, 5, 6, 8)
    assert torch.isfinite(resized).all()


def test_attention_residual_weights_initialize_equal_and_blend_sources():
    """Tests that Attention Residual initializes uniform weights and blends all sources."""
    residual = attention_residuals.AttentionResidual(4)
    source_one = torch.ones(1, 2, 4)
    source_two = torch.full((1, 2, 4), 3.0)
    reference = torch.zeros(1, 2, 4)
    with torch.no_grad():
        residual._query.zero_()
    output = residual([source_one, source_two], reference)

    assert output.reshape(-1).tolist() == pytest.approx([2.0] * 8)


def test_attention_residual_matches_mismatched_source_shapes():
    """Tests that Attention Residual interpolates a source with a different shape."""
    residual = attention_residuals.AttentionResidual(4)
    source_one = torch.zeros(1, 2, 4)
    source_two = torch.ones(1, 3, 4)
    reference = torch.zeros(1, 2, 4)
    with torch.no_grad():
        residual._query.zero_()
    output = residual([source_one, source_two], reference)

    assert output.shape == reference.shape
    assert output.reshape(-1).tolist() == pytest.approx([0.5] * 8)


def test_dit_block_ada_ln_zero_starts_as_identity_map():
    """Tests that the adaLN-Zero modulation starts at zero and the block starts as an identity map."""
    block = dit_model.DiTBlock(hidden_size=8, head_count=2, mlp_ratio=2.0)
    sources = [torch.randn(2, 4, 8)]
    reference = sources[0]
    conditioning = torch.randn(2, 8)
    with torch.no_grad():
        modulation = block._modulation(torch.nn.functional.silu(conditioning))
        assert torch.count_nonzero(modulation).item() == 0
        attention_output, mlp_output = block(sources, reference, conditioning)
    assert torch.count_nonzero(attention_output).item() == 0
    assert torch.count_nonzero(mlp_output).item() == 0


def test_dit_denoiser_maps_noisy_images_and_timesteps_to_noise_and_scripts():
    """Tests that the DiT denoiser maps inputs to finite noise and supports TorchScript."""
    model = dit_model.DiTDenoiser(
        image_channel_count=3,
        image_resolution=8,
        patch_size=4,
        hidden_size=16,
        depth=2,
        head_count=4,
        mlp_ratio=2.0,
        timestep_count=20,
        time_embedding_feature_count=16,
    )
    model.train(False)
    noisy_images = torch.randn(2, 3, 8, 8)
    timesteps = torch.tensor([0, 19], dtype=torch.long)
    with torch.no_grad():
        predicted_noise = model(noisy_images, timesteps)
    assert predicted_noise.shape == noisy_images.shape
    assert torch.isfinite(predicted_noise).all()

    scripted = torch.jit.script(model)
    with torch.no_grad():
        scripted_noise = scripted(noisy_images, timesteps)
    assert scripted_noise.shape == noisy_images.shape
    assert torch.isfinite(scripted_noise).all()
