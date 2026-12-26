"""Tests for the default configuration values."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aid_in.libs.dit import configs


def test_default_denoiser_image_shape():
    """Tests that the default denoiser input and output shape is 3 channels by 64 pixels by 64 pixels."""
    export_config = configs.DenoiserConfig.load_default()
    assert export_config["image_channel_count"] == 3
    assert export_config["image_resolution"] == 64

    modelers_config = configs.ModelersConfig.load_default()
    denoiser_config = modelers_config["denoiser"]
    assert denoiser_config["image_channel_count"] == 3
    assert denoiser_config["image_resolution"] == 64


def test_default_mdt_diffusion_values():
    """Tests that the default diffusion uses the MDT continuous-time configuration."""
    export_config = configs.DenoiserConfig.load_default()
    assert export_config["sigma_min"] == 0.001
    assert export_config["sigma_max"] == 80.0
    assert export_config["sigma_data"] == 0.5

    modelers_config = configs.ModelersConfig.load_default()
    denoiser_config = modelers_config["denoiser"]
    assert denoiser_config["sigma_min"] == 0.001
    assert denoiser_config["sigma_max"] == 80.0
    assert denoiser_config["sigma_data"] == 0.5


def test_default_mdt_architecture_values():
    """Tests that the default model uses an MDT encoder-decoder with AdaLN-Zero and Attention Residuals."""
    modelers_config = configs.ModelersConfig.load_default()
    denoiser_config = modelers_config["denoiser"]
    assert denoiser_config["patch_size"] == 4
    assert denoiser_config["hidden_size"] == 256
    assert denoiser_config["encoder_depth"] == 2
    assert denoiser_config["decoder_depth"] == 6
    assert denoiser_config["head_count"] == 4
    assert denoiser_config["mlp_ratio"] == 4.0
    assert denoiser_config["adamw_optimizer"]["learning_rate"] == 0.0001


def test_default_checkpoint_file_paths():
    """Tests that the default configuration points to the current epoch checkpoint files."""
    modelers_config = configs.ModelersConfig.load_default()
    denoiser_config = modelers_config["denoiser"]
    assert denoiser_config["state_name"] == "model_saves/denoiser_state_curr.pt.zip"
    assert denoiser_config["optim_name"] == "model_saves/denoiser_optim_curr.pt.zip"
    assert denoiser_config["coords_name"] == "model_saves/denoiser_coords_curr.pt.zip"
