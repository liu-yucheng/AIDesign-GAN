"""Tests for the default configuration values."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aidesign_gan.libs import configs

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
