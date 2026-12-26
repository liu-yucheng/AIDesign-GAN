"""Tests for pre-trained weight reuse in the DiT modelers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import shutil
import typing

import torch

from aid_in.libs.dit import configs, defaults, modelers


def _prepare_model_folder(
    tmp_path: pathlib.Path,
    name: str,
    resolution: int,
    pretrained_model_path: typing.Union[str, None] = None,
    decoder_depth: typing.Union[int, None] = None,
) -> tuple[pathlib.Path, dict]:
    """Create a temporary DiT model folder from the test model."""
    source_folder = pathlib.Path(defaults.default_test_data_path) / "test_model"
    model_folder = tmp_path / name
    shutil.copytree(source_folder, model_folder)
    modelers_config = configs.ModelersConfig.load_from_path(model_folder)
    denoiser_config = modelers_config["denoiser"]
    denoiser_config["image_resolution"] = resolution

    if pretrained_model_path is not None:
        denoiser_config["pretrained_model_path"] = pretrained_model_path
    if decoder_depth is not None:
        denoiser_config["decoder_depth"] = decoder_depth

    modelers_config = configs.ModelersConfig.verify(modelers_config)
    configs.ModelersConfig.save_to_path(modelers_config, model_folder)
    result = model_folder, modelers_config
    return result


def test_pretrained_resolution_transfer_loads_parameters_and_keeps_position_embedding(
    tmp_path: pathlib.Path,
) -> None:
    """Tests that 16-pixel weights transfer to a 32-pixel model and reuse matching tensors."""
    source_folder, source_config = _prepare_model_folder(tmp_path, "source", 16)
    torch.manual_seed(123)
    source_modeler = modelers.DenoiserModeler(
        source_folder,
        source_config["denoiser"],
        torch.device("cpu"),
        0,
        train=False,
    )
    source_modeler.save(epoch_number=0, reset_history=True)
    source_state = {
        name: value.detach().clone()
        for name, value in source_modeler.model.state_dict().items()
        if isinstance(value, torch.Tensor)
    }

    target_folder, target_config = _prepare_model_folder(tmp_path, "target", 32, str(source_folder))
    torch.manual_seed(456)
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
    target_state = target_modeler.model.state_dict()

    assert report["matched_parameter_tensor_count"] == report["total_target_parameter_tensor_count"]
    assert report["matched_tensor_count"] == report["total_target_tensor_count"] - 1
    assert report["skipped_shape_mismatch_names"] == [position_key]
    assert report["missing_in_source_names"] == []
    assert report["source_weight_type"] == "model"
    assert report["source_state_location"] == str(source_folder / "model_saves" / "denoiser_state_curr.pt.zip")
    assert target_state[position_key].shape == target_position_before.shape
    assert torch.equal(target_state[position_key], target_position_before)
    assert target_state[position_key].shape != source_state[position_key].shape

    for name, value in target_state.items():
        source_value = source_state[name]

        if tuple(source_value.shape) == tuple(value.shape):
            assert torch.allclose(value, source_value)

    assert target_modeler.pretrained_report is report
    noisy_images = torch.randn(1, 3, 32, 32)
    noise_levels = torch.tensor([1.0], dtype=torch.float32)
    predicted_clean = target_modeler.predict_clean(noisy_images, noise_levels)
    assert predicted_clean.shape == noisy_images.shape
    assert torch.isfinite(predicted_clean).all()


def test_pretrained_deeper_decoder_loads_shared_blocks_and_keeps_new_block(tmp_path: pathlib.Path) -> None:
    """Tests that a deeper target model keeps its extra decoder block at initialization."""
    source_folder, source_config = _prepare_model_folder(tmp_path, "source", 16, decoder_depth=2)
    torch.manual_seed(11)
    source_modeler = modelers.DenoiserModeler(
        source_folder,
        source_config["denoiser"],
        torch.device("cpu"),
        0,
        train=False,
    )
    source_modeler.save(epoch_number=0, reset_history=True)

    target_folder, target_config = _prepare_model_folder(
        tmp_path,
        "target",
        16,
        str(source_folder),
        decoder_depth=3,
    )
    torch.manual_seed(22)
    target_modeler = modelers.DenoiserModeler(
        target_folder,
        target_config["denoiser"],
        torch.device("cpu"),
        0,
        train=False,
    )
    report = target_modeler.load_pretrained()

    assert report["matched_parameter_tensor_count"] > 0
    assert report["matched_parameter_tensor_count"] < report["total_target_parameter_tensor_count"]
    missing_names = report["missing_in_source_names"]
    assert any(name.startswith("_decoder_blocks.2.") for name in missing_names)
    target_parameters = dict(target_modeler.model.named_parameters())
    assert any(name.startswith("_decoder_blocks.2.") for name in target_parameters)


def test_resume_without_checkpoint_reuses_pretrained_weights(tmp_path: pathlib.Path) -> None:
    """Tests that a fresh resume loads pre-trained weights and saves the initial target epoch."""
    source_folder, source_config = _prepare_model_folder(tmp_path, "source", 16)
    torch.manual_seed(33)
    source_modeler = modelers.DenoiserModeler(
        source_folder,
        source_config["denoiser"],
        torch.device("cpu"),
        0,
        train=False,
    )
    source_modeler.save(epoch_number=0, reset_history=True)
    source_state = {
        name: value.detach().clone()
        for name, value in source_modeler.model.state_dict().items()
        if isinstance(value, torch.Tensor)
    }

    target_folder, target_config = _prepare_model_folder(tmp_path, "target", 32, str(source_folder))
    torch.manual_seed(44)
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

    for name, value in target_modeler.model.state_dict().items():
        source_value = source_state[name]

        if tuple(source_value.shape) == tuple(value.shape):
            assert torch.allclose(value, source_value)
