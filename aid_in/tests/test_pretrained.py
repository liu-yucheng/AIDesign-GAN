"""Tests for the pre-trained weight reuse helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import json
import pathlib

import pytest
import torch
from torch import nn

from aid_in.libs import pretrained


def test_verify_pretrained_config_adds_defaults_and_rejects_unknown_type() -> None:
    """Tests configuration defaults, empty path handling, and weight type validation."""
    config = {}
    pretrained.verify_pretrained_config(config)
    assert config[pretrained.PRETRAINED_MODEL_PATH_KEY] is None
    assert config[pretrained.PRETRAINED_WEIGHT_TYPE_KEY] == "auto"
    assert not pretrained.has_pretrained_model(config)

    config = {
        pretrained.PRETRAINED_MODEL_PATH_KEY: "   ",
        pretrained.PRETRAINED_WEIGHT_TYPE_KEY: " EMA ",
    }
    pretrained.verify_pretrained_config(config)
    assert config[pretrained.PRETRAINED_MODEL_PATH_KEY] is None
    assert config[pretrained.PRETRAINED_WEIGHT_TYPE_KEY] == "ema"

    config = {pretrained.PRETRAINED_MODEL_PATH_KEY: "../source", pretrained.PRETRAINED_WEIGHT_TYPE_KEY: "bad"}
    with pytest.raises(ValueError):
        pretrained.verify_pretrained_config(config)


def test_resolve_pretrained_state_location_reads_source_modelers_config(tmp_path: pathlib.Path) -> None:
    """Tests pre-trained state resolution from a model folder and a direct file path."""
    target_path = tmp_path / "target"
    target_path.mkdir()
    source_path = tmp_path / "source"
    state_location = source_path / "states" / "custom_state.pt"
    state_location.parent.mkdir(parents=True)
    torch.save({"weight": torch.ones(2)}, state_location)
    config_location = source_path / "modelers_config.json"
    with open(config_location, "w", encoding="utf-8") as config_file:
        json.dump({"denoiser": {"state_name": "states/custom_state.pt"}}, config_file)

    resolved = pretrained.resolve_pretrained_state_location(target_path, "../source")
    assert pathlib.Path(resolved) == state_location.resolve()
    resolved_direct = pretrained.resolve_pretrained_state_location(target_path, str(state_location))
    assert pathlib.Path(resolved_direct) == state_location.resolve()

    with pytest.raises(FileNotFoundError):
        pretrained.resolve_pretrained_state_location(target_path, "../missing")


def test_load_pretrained_states_selects_model_and_ema_weights(tmp_path: pathlib.Path) -> None:
    """Tests raw and exponential moving average state selection."""
    model_state = {"weight": torch.ones(2)}
    ema_state = {"weight": torch.full((2,), 2.0)}
    wrapper_location = tmp_path / "wrapper.pt"
    torch.save({"model_state_dict": model_state, "ema_state_dict": ema_state}, wrapper_location)

    selected_model, selected_ema, label = pretrained.load_pretrained_states(wrapper_location, "auto")
    assert label == "auto"
    assert torch.equal(selected_model["weight"], model_state["weight"])
    assert torch.equal(selected_ema["weight"], ema_state["weight"])

    selected_model, selected_ema, label = pretrained.load_pretrained_states(wrapper_location, "ema")
    assert label == "ema"
    assert torch.equal(selected_model["weight"], ema_state["weight"])
    assert torch.equal(selected_ema["weight"], ema_state["weight"])

    selected_model, selected_ema, label = pretrained.load_pretrained_states(wrapper_location, "model")
    assert label == "model"
    assert torch.equal(selected_model["weight"], model_state["weight"])
    assert torch.equal(selected_ema["weight"], model_state["weight"])

    raw_location = tmp_path / "raw.pt"
    torch.save(model_state, raw_location)
    selected_model, selected_ema, label = pretrained.load_pretrained_states(raw_location, "auto")
    assert label == "model"
    assert torch.equal(selected_model["weight"], model_state["weight"])
    assert torch.equal(selected_ema["weight"], model_state["weight"])

    with pytest.raises(ValueError):
        pretrained.load_pretrained_states(raw_location, "ema")
    with pytest.raises(ValueError):
        pretrained.load_pretrained_states(raw_location, "unknown")


def test_apply_pretrained_state_skips_shape_mismatches_and_missing_keys() -> None:
    """Tests compatible tensor matching, shape mismatch skipping, and report counts."""
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    original_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    source_state = {
        "module.0.weight": torch.full_like(original_state["0.weight"], 5.0),
        "module.0.bias": torch.full((1,), 7.0),
        "module.1.weight": original_state["1.weight"],
        "module.1.bias": original_state["1.bias"],
        "module.extra.weight": torch.ones(2, 2),
    }
    report = pretrained.apply_pretrained_state(model, source_state)
    loaded_state = model.state_dict()

    assert torch.allclose(loaded_state["0.weight"], torch.full_like(original_state["0.weight"], 5.0))
    assert torch.equal(loaded_state["0.bias"], original_state["0.bias"])
    assert torch.equal(loaded_state["1.weight"], original_state["1.weight"])
    assert torch.equal(loaded_state["1.bias"], original_state["1.bias"])
    assert report["matched_tensor_count"] == 3
    assert report["total_target_tensor_count"] == 4
    assert report["skipped_shape_mismatch_names"] == ["0.bias"]
    assert report["missing_in_source_names"] == []
    assert report["unexpected_in_source_count"] == 1
    assert report["matched_parameter_tensor_count"] == 3
    assert report["total_target_parameter_tensor_count"] == 4

    formatted = pretrained.format_pretrained_report(
        {
            **report,
            "source_state_location": "source.pt",
            "source_weight_type": "model",
        }
    )
    assert "source.pt" in formatted
    assert "3 / 4 tensors" in formatted


def test_apply_pretrained_state_requires_matching_parameter() -> None:
    """Tests that a source state without any matching parameter fails."""
    model = nn.Linear(4, 2)
    source_state = {"weight": torch.ones(2, 2), "bias": torch.ones(3)}
    with pytest.raises(ValueError):
        pretrained.apply_pretrained_state(model, source_state)
