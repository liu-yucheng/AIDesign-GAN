"""Default values.

Do not change these values unless you know what you are doing.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib

_library_path = pathlib.Path(__file__).parent
"""Library path."""
_subpackage_path = _library_path.parent
"""Subpackage path."""
_main_package_path = _subpackage_path.parent
"""Main package path."""
_repository_path = _main_package_path.parent
"""Repository path."""

app_data_path = str(_repository_path / ".aid_in_appdata")
"""Application data path."""
test_data_path = str(_repository_path / ".aid_in_test_data" / "ddpm")
"""Test data path."""

default_configs_path = str(_repository_path / "aid_in_default_configs")
"""Default configuration path."""
default_app_data_path = str(pathlib.Path(default_configs_path) / "app_data")
"""Default application data path."""
default_ddpm_export_path = str(pathlib.Path(default_configs_path) / "ddpm_export")
"""Default export path."""
default_ddpm_model_path = str(pathlib.Path(default_configs_path) / "ddpm_model")
"""Default model path."""
default_test_data_path = str(pathlib.Path(default_configs_path) / "test_data" / "ddpm")
"""Default test data path."""

ddpm_train_status_name = "ddpm_train_status.json"
"""Training command status name."""
ddpm_generate_status_name = "ddpm_generate_status.json"
"""Generation command status name."""
ddpm_export_status_name = "ddpm_export_status.json"
"""Exportation command status name."""

format_config_name = "format_config.json"
"""Format configuration name."""
coords_config_name = "coords_config.json"
"""Coordinators configuration name."""
modelers_config_name = "modelers_config.json"
"""Modelers configuration name."""
denoiser_struct_name = "denoiser_struct.py"
"""Denoiser structure name."""

model_saves_name = "model_saves"
"""Model save folder name."""
denoiser_state_name = "denoiser_state_curr.pt.zip"
"""Denoiser state name."""
denoiser_optim_name = "denoiser_optim_curr.pt.zip"
"""Denoiser optimizer name."""
denoiser_coords_name = "denoiser_coords_curr.pt.zip"
"""Denoiser coordinator name."""

denoiser_config_name = "denoiser_config.json"
"""Denoiser export configuration name."""
denoiser_preview_name = "denoiser_preview.png"
"""Denoiser preview name."""
denoiser_state_onnx_name = "denoiser_state.onnx"
"""Denoiser ONNX state name."""
denoiser_state_script_name = "denoiser_state_script.pt"
"""Denoiser TorchScript state name."""
