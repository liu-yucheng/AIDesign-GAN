"""Tests for the default configuration values."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aid_in.libs.fm import configs


def test_default_denoiser_image_shape():
    """Tests that the default denoiser input and output shape is 3 channels by 64 pixels by 64 pixels."""
    export_config = configs.DenoiserConfig.load_default()
    assert export_config["image_channel_count"] == 3
    assert export_config["image_resolution"] == 64

    modelers_config = configs.ModelersConfig.load_default()
    denoiser_config = modelers_config["denoiser"]
    assert denoiser_config["image_channel_count"] == 3
    assert denoiser_config["image_resolution"] == 64


def test_default_flow_matching_values():
    """Tests that the default flow matching configuration uses the research-backed recipe."""
    export_config = configs.DenoiserConfig.load_default()
    assert export_config["time_sampling"] == "logit_normal"
    assert export_config["time_shift"] == 1.0
    assert export_config["solver"] == "euler"
    assert export_config["time_profile"] == "linear"

    modelers_config = configs.ModelersConfig.load_default()
    denoiser_config = modelers_config["denoiser"]
    assert denoiser_config["time_sampling"] == "logit_normal"
    assert denoiser_config["logit_std"] == 1.0
    assert denoiser_config["time_shift"] == 1.0
    assert denoiser_config["solver"] == "euler"
    assert denoiser_config["time_profile"] == "linear"
    assert denoiser_config["ema_decay"] == 0.9995
    assert denoiser_config["lr_schedule"] == "cosine"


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
