"""Tests for pre-trained weight reuse in the FM modelers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import shutil
import typing

import torch

from aid_in.libs.fm import configs, defaults, modelers
from aid_in.libs.fm.modelers import _helpers


def _prepare_model_folder(
    tmp_path: pathlib.Path,
    name: str,
    resolution: int,
    pretrained_model_path: typing.Union[str, None] = None,
    pretrained_weight_type: typing.Union[str, None] = None,
) -> tuple[pathlib.Path, dict]:
    """Create a temporary FM model folder from the test model."""
    source_folder = pathlib.Path(defaults.default_test_data_path) / "test_model"
    model_folder = tmp_path / name
    shutil.copytree(source_folder, model_folder)
    modelers_config = configs.ModelersConfig.load_from_path(model_folder)
    denoiser_config = modelers_config["denoiser"]
    denoiser_config["image_resolution"] = resolution

    if pretrained_model_path is not None:
        denoiser_config["pretrained_model_path"] = pretrained_model_path
    if pretrained_weight_type is not None:
        denoiser_config["pretrained_weight_type"] = pretrained_weight_type

    modelers_config = configs.ModelersConfig.verify(modelers_config)
    configs.ModelersConfig.save_to_path(modelers_config, model_folder)
    result = model_folder, modelers_config
    return result


def _shift_state_dict(state: dict, offset: float) -> dict:
    """Return a cloned state dictionary with a value offset on floating-point tensors."""
    result = {}

    for name, value in state.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            result[name] = value.detach().clone() + offset
        elif isinstance(value, torch.Tensor):
            result[name] = value.detach().clone()
        else:
            result[name] = value

    return result


def _create_source_checkpoint(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, dict, dict]:
    """Create a source FM model folder with distinct raw and EMA state dictionaries."""
    source_folder, source_config = _prepare_model_folder(tmp_path, "source", 16)
    torch.manual_seed(101)
    source_modeler = modelers.DenoiserModeler(
        source_folder,
        source_config["denoiser"],
        torch.device("cpu"),
        0,
        train=False,
    )
    source_state = {
        name: value.detach().clone()
        for name, value in source_modeler.model.state_dict().items()
        if isinstance(value, torch.Tensor)
    }
    model_state = _shift_state_dict(source_state, 1.0)
    ema_state = _shift_state_dict(source_state, 2.0)
    state_location = source_folder / "model_saves" / "denoiser_state_curr.pt.zip"
    checkpoint = {
        "model_state_dict": model_state,
        "ema_state_dict": ema_state,
    }
    _helpers.save_torch_file(checkpoint, state_location)
    result = source_folder, model_state, ema_state
    return result


def test_pretrained_auto_pairs_raw_and_ema_weights(tmp_path: pathlib.Path) -> None:
    """Tests that auto weight reuse loads raw and EMA weights into matching target models."""
    source_folder, model_state, ema_state = _create_source_checkpoint(tmp_path)
    target_folder, target_config = _prepare_model_folder(tmp_path, "target", 32, str(source_folder))
    torch.manual_seed(202)
    target_modeler = modelers.DenoiserModeler(
        target_folder,
        target_config["denoiser"],
        torch.device("cpu"),
        0,
        train=False,
    )
    position_key = "_input_projection._position_embedding"
    target_position_before = target_modeler.model.state_dict()[position_key].clone()
    report = target_modeler.load_pretrained()

    assert report["matched_parameter_tensor_count"] == report["total_target_parameter_tensor_count"]
    assert report["matched_tensor_count"] == report["total_target_tensor_count"] - 1
    assert report["skipped_shape_mismatch_names"] == [position_key]
    assert report["source_weight_type"] == "auto"
    assert "ema_matched_tensor_count" in report
    assert report["ema_matched_tensor_count"] == report["matched_tensor_count"]
    assert torch.equal(target_modeler.model.state_dict()[position_key], target_position_before)
    assert target_modeler._ema_model is not None

    for name, value in target_modeler.model.state_dict().items():
        source_value = model_state[name]

        if tuple(source_value.shape) == tuple(value.shape):
            assert torch.allclose(value, source_value)

    for name, value in target_modeler._ema_model.state_dict().items():
        source_value = ema_state[name]

        if tuple(source_value.shape) == tuple(value.shape):
            assert torch.allclose(value, source_value)

    assert target_modeler.pretrained_report is report


def test_pretrained_ema_weight_type_loads_only_ema_weights(tmp_path: pathlib.Path) -> None:
    """Tests that explicit EMA weight reuse loads EMA weights into raw and EMA models."""
    source_folder, _, ema_state = _create_source_checkpoint(tmp_path)
    target_folder, target_config = _prepare_model_folder(
        tmp_path,
        "target",
        32,
        str(source_folder),
        "ema",
    )
    torch.manual_seed(303)
    target_modeler = modelers.DenoiserModeler(
        target_folder,
        target_config["denoiser"],
        torch.device("cpu"),
        0,
        train=False,
    )
    report = target_modeler.load_pretrained()

    assert report["source_weight_type"] == "ema"
    assert target_modeler._ema_model is not None

    for name, value in target_modeler.model.state_dict().items():
        source_value = ema_state[name]

        if tuple(source_value.shape) == tuple(value.shape):
            assert torch.allclose(value, source_value)

    for name, value in target_modeler._ema_model.state_dict().items():
        source_value = ema_state[name]

        if tuple(source_value.shape) == tuple(value.shape):
            assert torch.allclose(value, source_value)


def test_resume_without_checkpoint_preserves_pretrained_raw_and_ema_weights(tmp_path: pathlib.Path) -> None:
    """Tests that a fresh FM resume saves and reloads the pre-trained raw and EMA weights."""
    source_folder, model_state, ema_state = _create_source_checkpoint(tmp_path)
    target_folder, target_config = _prepare_model_folder(tmp_path, "target", 32, str(source_folder))
    torch.manual_seed(404)
    target_modeler = modelers.DenoiserModeler(
        target_folder,
        target_config["denoiser"],
        torch.device("cpu"),
        0,
        train=False,
    )
    target_modeler.load()

    assert target_modeler.pretrained_report is not None
    assert pathlib.Path(target_folder / "model_saves" / "denoiser_state_curr.pt.zip").is_file()
    assert target_modeler._ema_model is not None

    for name, value in target_modeler.model.state_dict().items():
        source_value = model_state[name]

        if tuple(source_value.shape) == tuple(value.shape):
            assert torch.allclose(value, source_value)

    for name, value in target_modeler._ema_model.state_dict().items():
        source_value = ema_state[name]

        if tuple(source_value.shape) == tuple(value.shape):
            assert torch.allclose(value, source_value)
