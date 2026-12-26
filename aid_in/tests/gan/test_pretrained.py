"""Tests for pre-trained weight reuse in the GAN modelers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import shutil
import typing

import torch

from aid_in.libs.gan import configs, defaults, modelers


def _prepare_model_folder(
    tmp_path: pathlib.Path,
    name: str,
    resolution: int,
    pretrained_model_path: typing.Union[str, None] = None,
) -> tuple[pathlib.Path, dict]:
    """Create a temporary GAN model folder from the test model."""
    source_folder = pathlib.Path(defaults.default_test_data_path) / "test_model"
    model_folder = tmp_path / name
    shutil.copytree(source_folder, model_folder)
    modelers_config = configs.ModelersConfig.load_from_path(model_folder)

    for section_name in ("discriminator", "generator"):
        section = modelers_config[section_name]
        section["image_resolution"] = resolution

        if pretrained_model_path is not None:
            section["pretrained_model_path"] = pretrained_model_path

    modelers_config = configs.ModelersConfig.verify(modelers_config)
    configs.ModelersConfig.save_to_path(modelers_config, model_folder)
    result = model_folder, modelers_config
    return result


def test_pretrained_resolution_transfer_loads_discriminator_and_generator(tmp_path: pathlib.Path) -> None:
    """Tests that GAN discriminator and generator weights transfer from 32 to 64 pixels."""
    source_folder, source_config = _prepare_model_folder(tmp_path, "source", 32)
    torch.manual_seed(707)
    source_discriminator = modelers.DiscModeler(
        source_folder,
        source_config["discriminator"],
        torch.device("cpu"),
        0,
        train=False,
    )
    source_generator = modelers.GenModeler(
        source_folder,
        source_config["generator"],
        torch.device("cpu"),
        0,
        train=False,
    )
    source_discriminator.save(epoch_number=0, reset_history=True)
    source_generator.save(epoch_number=0, reset_history=True)
    source_discriminator_state = {
        name: value.detach().clone()
        for name, value in source_discriminator.model.state_dict().items()
        if isinstance(value, torch.Tensor)
    }
    source_generator_state = {
        name: value.detach().clone()
        for name, value in source_generator.model.state_dict().items()
        if isinstance(value, torch.Tensor)
    }
    target_folder, target_config = _prepare_model_folder(tmp_path, "target", 64, str(source_folder))
    torch.manual_seed(808)
    target_discriminator = modelers.DiscModeler(
        target_folder,
        target_config["discriminator"],
        torch.device("cpu"),
        0,
        train=False,
    )
    target_generator = modelers.GenModeler(
        target_folder,
        target_config["generator"],
        torch.device("cpu"),
        0,
        train=False,
    )
    discriminator_report = target_discriminator.load_pretrained()
    generator_report = target_generator.load_pretrained()

    assert discriminator_report["matched_parameter_tensor_count"] > 0
    assert discriminator_report["matched_tensor_count"] == discriminator_report["total_target_tensor_count"]
    assert discriminator_report["skipped_shape_mismatch_names"] == []
    assert generator_report["matched_parameter_tensor_count"] > 0
    assert generator_report["matched_tensor_count"] == generator_report["total_target_tensor_count"]
    assert generator_report["skipped_shape_mismatch_names"] == []
    assert discriminator_report["source_state_location"] == str(
        source_folder / "model_saves" / "discriminator_state_curr.pt.zip"
    )
    assert generator_report["source_state_location"] == str(
        source_folder / "model_saves" / "generator_state_curr.pt.zip"
    )

    for name, value in target_discriminator.model.state_dict().items():
        assert torch.allclose(value, source_discriminator_state[name])

    for name, value in target_generator.model.state_dict().items():
        assert torch.allclose(value, source_generator_state[name])

    assert target_discriminator.pretrained_report is discriminator_report
    assert target_generator.pretrained_report is generator_report
