"""Tests for the default configuration values."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aid_in.libs.gan import configs

_GenConfig = configs.GenConfig
_ModelersConfig = configs.ModelersConfig


def test_default_generator_input_shape():
    """Tests that the default generator input shape is 3 channels by 8 pixels by 8 pixels."""
    export_config = _GenConfig.load_default()
    assert export_config["noise_channel_count"] == 3
    assert export_config["noise_resolution"] == 8

    modelers_config = _ModelersConfig.load_default()
    generator_config = modelers_config["generator"]
    assert generator_config["noise_channel_count"] == 3
    assert generator_config["noise_resolution"] == 8


def test_default_checkpoint_file_paths():
    """Tests that the default configuration points to the current epoch checkpoint files."""
    modelers_config = _ModelersConfig.load_default()
    discriminator_config = modelers_config["discriminator"]
    assert discriminator_config["state_name"] == "model_saves/discriminator_state_curr.pt.zip"
    assert discriminator_config["optim_name"] == "model_saves/discriminator_optim_curr.pt.zip"
    assert discriminator_config["coords_name"] == "model_saves/discriminator_coords_curr.pt.zip"
    generator_config = modelers_config["generator"]
    assert generator_config["state_name"] == "model_saves/generator_state_curr.pt.zip"
    assert generator_config["optim_name"] == "model_saves/generator_optim_curr.pt.zip"
    assert generator_config["coords_name"] == "model_saves/generator_coords_curr.pt.zip"
