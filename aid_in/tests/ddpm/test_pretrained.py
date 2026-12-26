"""Tests for pre-trained weight reuse in the DDPM modelers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import shutil
import typing

import torch

from aid_in.libs.ddpm import configs, defaults, modelers


def _prepare_model_folder(
    tmp_path: pathlib.Path,
    name: str,
    resolution: int,
    pretrained_model_path: typing.Union[str, None] = None,
) -> tuple[pathlib.Path, dict]:
    """Create a temporary DDPM model folder from the test model."""
    source_folder = pathlib.Path(defaults.default_test_data_path) / "test_model"
    model_folder = tmp_path / name
    shutil.copytree(source_folder, model_folder)
    modelers_config = configs.ModelersConfig.load_from_path(model_folder)
    denoiser_config = modelers_config["denoiser"]
    denoiser_config["image_resolution"] = resolution

    if pretrained_model_path is not None:
        denoiser_config["pretrained_model_path"] = pretrained_model_path

    modelers_config = configs.ModelersConfig.verify(modelers_config)
    configs.ModelersConfig.save_to_path(modelers_config, model_folder)
    result = model_folder, modelers_config
    return result


def test_pretrained_resolution_transfer_loads_every_tensor(tmp_path: pathlib.Path) -> None:
    """Tests that a fully convolutional DDPM denoiser reuses all weights at a higher resolution."""
    source_folder, source_config = _prepare_model_folder(tmp_path, "source", 16)
    torch.manual_seed(505)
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
    torch.manual_seed(606)
    target_modeler = modelers.DenoiserModeler(
        target_folder,
        target_config["denoiser"],
        torch.device("cpu"),
        0,
        train=False,
    )
    report = target_modeler.load_pretrained()

    assert report["matched_parameter_tensor_count"] == report["total_target_parameter_tensor_count"]
    assert report["matched_tensor_count"] == report["total_target_tensor_count"]
    assert report["skipped_shape_mismatch_names"] == []
    assert report["missing_in_source_names"] == []
    assert report["source_weight_type"] == "model"
    assert report["source_state_location"] == str(source_folder / "model_saves" / "denoiser_state_curr.pt.zip")

    for name, value in target_modeler.model.state_dict().items():
        assert torch.allclose(value, source_state[name])

    assert target_modeler.pretrained_report is report
    noisy_images = torch.randn(1, 3, 32, 32)
    timesteps = torch.tensor([0], dtype=torch.long)
    predicted_noise = target_modeler.predict_noise(noisy_images, timesteps)
    assert predicted_noise.shape == noisy_images.shape
    assert torch.isfinite(predicted_noise).all()
