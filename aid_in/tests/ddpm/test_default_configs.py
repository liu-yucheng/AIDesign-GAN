"""Tests for the default configuration values."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aid_in.libs.ddpm import configs


def test_default_denoiser_image_shape():
    """Tests that the default denoiser input and output shape is 3 channels by 64 pixels by 64 pixels."""
    export_config = configs.DenoiserConfig.load_default()
    assert export_config["image_channel_count"] == 3
    assert export_config["image_resolution"] == 64

    modelers_config = configs.ModelersConfig.load_default()
    denoiser_config = modelers_config["denoiser"]
    assert denoiser_config["image_channel_count"] == 3
    assert denoiser_config["image_resolution"] == 64


def test_default_timestep_count():
    """Tests that the default diffusion timestep count is 1000."""
    export_config = configs.DenoiserConfig.load_default()
    assert export_config["timestep_count"] == 1000

    modelers_config = configs.ModelersConfig.load_default()
    denoiser_config = modelers_config["denoiser"]
    assert denoiser_config["timestep_count"] == 1000


def test_default_checkpoint_file_paths():
    """Tests that the default configuration points to the current epoch checkpoint files."""
    modelers_config = configs.ModelersConfig.load_default()
    denoiser_config = modelers_config["denoiser"]
    assert denoiser_config["state_name"] == "model_saves/denoiser_state_curr.pt.zip"
    assert denoiser_config["optim_name"] == "model_saves/denoiser_optim_curr.pt.zip"
    assert denoiser_config["coords_name"] == "model_saves/denoiser_coords_curr.pt.zip"
