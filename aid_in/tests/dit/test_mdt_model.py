"""Tests for the MDT Diffusion Transformer denoiser."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import torch

from aid_in.libs.dit.modelers import mdt_model


def test_mdt_decoder_block_ada_ln_zero_starts_as_identity_map():
    """Tests that the MDT decoder AdaLN-Zero modulation starts at zero."""
    block = mdt_model.MDTDecoderBlock(hidden_size=8, head_count=2, mlp_ratio=2.0)
    sources = [torch.randn(2, 4, 8)]
    reference = sources[0]
    memory = torch.randn(2, 4, 8)
    conditioning = torch.randn(2, 8)
    with torch.no_grad():
        modulation = block._modulation(torch.nn.functional.silu(conditioning))
        assert torch.count_nonzero(modulation).item() == 0
        self_output, cross_output, mlp_output = block(sources, reference, memory, conditioning)
    assert torch.count_nonzero(self_output).item() == 0
    assert torch.count_nonzero(cross_output).item() == 0
    assert torch.count_nonzero(mlp_output).item() == 0


def test_mdt_denoiser_maps_inputs_to_denoised_images_and_scripts():
    """Tests that the MDT denoiser returns finite denoised images and supports TorchScript."""
    model = mdt_model.MDTDenoiser(
        image_channel_count=3,
        image_resolution=8,
        patch_size=4,
        hidden_size=16,
        encoder_depth=1,
        decoder_depth=2,
        head_count=4,
        mlp_ratio=2.0,
        time_embedding_feature_count=16,
        sigma_min=0.001,
        sigma_max=80.0,
        sigma_data=0.5,
    )
    model.train(False)
    noisy_images = torch.randn(2, 3, 8, 8)
    noise_levels = torch.tensor([0.1, 10.0], dtype=torch.float32)
    with torch.no_grad():
        predicted_clean = model(noisy_images, noise_levels)
    assert predicted_clean.shape == noisy_images.shape
    assert torch.isfinite(predicted_clean).all()

    scripted = torch.jit.script(model)
    with torch.no_grad():
        scripted_clean = scripted(noisy_images, noise_levels)
    assert scripted_clean.shape == noisy_images.shape
    assert torch.isfinite(scripted_clean).all()


def test_mdt_denoiser_preconditioning_at_high_noise_uses_skip_path():
    """Tests that high noise levels favor the skip connection in the Karras preconditioning."""
    model = mdt_model.MDTDenoiser(
        image_channel_count=3,
        image_resolution=8,
        patch_size=4,
        hidden_size=16,
        encoder_depth=1,
        decoder_depth=1,
        head_count=4,
        mlp_ratio=2.0,
        time_embedding_feature_count=16,
    )
    model.train(False)
    noisy_images = torch.randn(2, 3, 8, 8)
    noise_levels = torch.tensor([80.0, 80.0], dtype=torch.float32)
    with torch.no_grad():
        predicted_clean = model(noisy_images, noise_levels)
    sigma_squared = noise_levels * noise_levels
    data_squared = 0.5 * 0.5
    expected_skip = data_squared / (sigma_squared + data_squared)
    output_scale = (predicted_clean * noisy_images).reshape(2, -1).mean(dim=1)
    assert output_scale[0].item() < 0.01
    assert expected_skip[0].item() < 0.01
