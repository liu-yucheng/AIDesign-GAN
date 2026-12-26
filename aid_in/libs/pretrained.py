"""Pre-trained weight reuse helpers for AIDesign modelers.

The helpers resolve a pre-trained model folder or state file, select the raw or
exponential moving average weights, and copy every compatible tensor into a
target model.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import io
import json
import pathlib
import typing
import zipfile

import torch
from torch import nn

PRETRAINED_MODEL_PATH_KEY = "pretrained_model_path"
"""Modeler configuration key for the pre-trained model folder or state file."""

PRETRAINED_WEIGHT_TYPE_KEY = "pretrained_weight_type"
"""Modeler configuration key for the pre-trained weight type."""

DEFAULT_PRETRAINED_WEIGHT_TYPE = "auto"
"""Default pre-trained weight type."""

PRETRAINED_WEIGHT_TYPES = ("auto", "ema", "model")
"""Allowed pre-trained weight types."""

MODELERS_CONFIG_NAME = "modelers_config.json"
"""Modelers configuration file name in a model folder."""

DEFAULT_SOURCE_SECTION_NAME = "denoiser"
"""Default modelers configuration section for a pre-trained diffusion model."""

DEFAULT_SOURCE_STATE_NAME = "model_saves/denoiser_state_curr.pt.zip"
"""Default current state location relative to a pre-trained diffusion model folder."""


def verify_pretrained_config(config: dict) -> None:
    """Add defaults and verify the pre-trained reuse keys of a modeler configuration.

    Args:
        config (dict): Modeler configuration dictionary that is modified in place.

    Raises:
        ValueError: If the weight type is not supported.
    """
    path_key = PRETRAINED_MODEL_PATH_KEY

    if path_key not in config or config[path_key] is None:
        config[path_key] = None
    else:
        path_text = str(config[path_key]).strip()
        config[path_key] = path_text if len(path_text) > 0 else None

    weight_key = PRETRAINED_WEIGHT_TYPE_KEY

    if weight_key not in config or config[weight_key] is None:
        config[weight_key] = DEFAULT_PRETRAINED_WEIGHT_TYPE
    else:
        config[weight_key] = str(config[weight_key]).strip().lower()

    if config[weight_key] not in PRETRAINED_WEIGHT_TYPES:
        allowed_text = ", ".join(PRETRAINED_WEIGHT_TYPES)
        raise ValueError(f"pretrained_weight_type must be one of: {allowed_text}")


def has_pretrained_model(config: dict) -> bool:
    """Return whether a modeler configuration selects a pre-trained model.

    Args:
        config (dict): Modeler configuration dictionary.

    Returns:
        bool: Whether a pre-trained model path is set.
    """
    value = config.get(PRETRAINED_MODEL_PATH_KEY)

    if value is None:
        result = False
    else:
        result = len(str(value).strip()) > 0

    return result


def resolve_pretrained_state_location(
    target_model_path: typing.Union[str, pathlib.Path],
    pretrained_model_path: typing.Union[str, pathlib.Path],
    source_section_name: str = DEFAULT_SOURCE_SECTION_NAME,
    fallback_state_name: str = DEFAULT_SOURCE_STATE_NAME,
) -> str:
    """Resolve the pre-trained state file from a model folder or a direct file path.

    A relative path is resolved against the target model folder.
    When the path is a model folder, the source modelers configuration selects the state file.
    The fallback state name applies when the source modelers configuration is absent.

    Args:
        target_model_path (typing.Union[str, pathlib.Path]): Target model folder path.
        pretrained_model_path (typing.Union[str, pathlib.Path]): Pre-trained model folder or state file path.
        source_section_name (str): Modelers configuration section of the source model.
        fallback_state_name (str): Relative state file name without a source configuration.

    Returns:
        str: Resolved pre-trained state file location.

    Raises:
        FileNotFoundError: If the pre-trained path or state file does not exist.
    """
    source_path = pathlib.Path(str(pretrained_model_path).strip())

    if not source_path.is_absolute():
        source_path = pathlib.Path(str(target_model_path)) / source_path

    source_path = source_path.resolve()

    if source_path.is_file():
        result = str(source_path)
        return result

    if not source_path.is_dir():
        raise FileNotFoundError(f"Pre-trained model path does not exist: {source_path}")

    relative_state_name = str(fallback_state_name)
    config_location = source_path / MODELERS_CONFIG_NAME

    if config_location.is_file():
        with open(config_location, "r", encoding="utf-8") as config_file:
            source_config = json.load(config_file)

        source_section = source_config.get(source_section_name)

        if isinstance(source_section, dict) and source_section.get("state_name") is not None:
            relative_state_name = str(source_section["state_name"])

    state_location = source_path / relative_state_name

    if not state_location.is_file():
        raise FileNotFoundError(f"Pre-trained state file does not exist: {state_location}")

    result = str(state_location)
    return result


def load_torch_file(location: typing.Union[str, pathlib.Path]) -> typing.Any:
    """Load an object from a zip-compressed or legacy PyTorch file.

    Args:
        location (typing.Union[str, pathlib.Path]): Source file location.

    Returns:
        typing.Any: Loaded object.
    """
    file_location = pathlib.Path(str(location))

    if file_location.suffix == ".zip" and zipfile.is_zipfile(str(file_location)):
        with zipfile.ZipFile(file_location, mode="r") as archive:
            entry_names = archive.namelist()

            if len(entry_names) > 0:
                entry_name = entry_names[0]

                with archive.open(entry_name, mode="r") as entry:
                    buffer = io.BytesIO(entry.read())

                result = torch.load(buffer, map_location="cpu", weights_only=True)
                return result

    result = torch.load(str(file_location), map_location="cpu", weights_only=True)
    return result


def load_pretrained_states(location: typing.Union[str, pathlib.Path], weight_type: str = "auto") -> tuple:
    """Load the model and exponential moving average state dictionaries from a source state file.

    The `auto` weight type pairs raw model weights with exponential moving average weights when both exist.
    The `ema` weight type selects only exponential moving average weights.
    The `model` weight type selects only raw model weights.

    Args:
        location (typing.Union[str, pathlib.Path]): Source state file location.
        weight_type (str): Weight type name.

    Returns:
        tuple: Model state dictionary, exponential moving average state dictionary, and selected weight label.

    Raises:
        ValueError: If the weight type is unsupported or the requested weights are absent.
    """
    weight_name = str(weight_type).strip().lower()

    if weight_name not in PRETRAINED_WEIGHT_TYPES:
        allowed_text = ", ".join(PRETRAINED_WEIGHT_TYPES)
        raise ValueError(f"pretrained_weight_type must be one of: {allowed_text}")

    loaded = load_torch_file(location)
    has_wrapper = isinstance(loaded, dict) and ("model_state_dict" in loaded or "ema_state_dict" in loaded)

    if has_wrapper:
        model_value = loaded.get("model_state_dict")
        ema_value = loaded.get("ema_state_dict")
        model_state = model_value if isinstance(model_value, dict) else None
        ema_state = ema_value if isinstance(ema_value, dict) else None

        if weight_name == "ema":
            if ema_state is None:
                raise ValueError('The pre-trained state file has no "ema_state_dict"')

            result = ema_state, ema_state, "ema"
        elif weight_name == "model":
            if model_state is None:
                raise ValueError('The pre-trained state file has no "model_state_dict"')

            result = model_state, model_state, "model"
        elif model_state is not None and ema_state is not None:
            result = model_state, ema_state, "auto"
        elif model_state is not None:
            result = model_state, model_state, "model"
        elif ema_state is not None:
            result = ema_state, ema_state, "ema"
        else:
            raise ValueError("The pre-trained state file contains no usable state dictionary")
    else:
        if not isinstance(loaded, dict):
            raise ValueError("The pre-trained state file does not contain a state dictionary")

        if weight_name == "ema":
            raise ValueError('The pre-trained state file has no "ema_state_dict"')

        result = loaded, loaded, "model"

    return result


def _strip_parallel_prefix(state: dict) -> dict:
    """Remove a uniform `module.` prefix from a state dictionary.

    Args:
        state (dict): State dictionary.

    Returns:
        dict: State dictionary without the uniform parallel wrapper prefix.
    """
    keys = list(state.keys())

    if len(keys) > 0 and all(str(key).startswith("module.") for key in keys):
        result = {str(key)[len("module.") :]: value for key, value in state.items()}
    else:
        result = {str(key): value for key, value in state.items()}

    return result


def apply_pretrained_state(model: nn.Module, source_state: dict) -> dict:
    """Copy every shape-compatible tensor from a source state into a model.

    Missing source keys and shape mismatches stay at the target initialization.
    At least one model parameter tensor must match the source state.

    Args:
        model (torch.nn.Module): Target model.
        source_state (dict): Source state dictionary.

    Returns:
        dict: Match report with tensor, parameter, and key counts.

    Raises:
        ValueError: If no model parameter tensor matches the source state.
    """
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    target_state = base_model.state_dict()
    normalized_source = _strip_parallel_prefix(source_state)
    named_parameters = list(base_model.named_parameters())
    parameter_names = {name for name, _ in named_parameters}
    parameter_values = {name: int(parameter.numel()) for name, parameter in named_parameters}
    matched_state: dict[str, typing.Any] = {}
    skipped_names: list[str] = []
    missing_names: list[str] = []

    for name, target_value in target_state.items():
        if name not in normalized_source:
            missing_names.append(name)
            continue

        source_value = normalized_source[name]
        target_is_tensor = isinstance(target_value, torch.Tensor)
        source_is_tensor = isinstance(source_value, torch.Tensor)

        if not target_is_tensor or not source_is_tensor:
            if target_is_tensor != source_is_tensor:
                skipped_names.append(name)
            else:
                matched_state[name] = source_value
            continue

        if tuple(target_value.shape) != tuple(source_value.shape):
            skipped_names.append(name)
            continue

        matched_state[name] = source_value.detach().to(device=target_value.device, dtype=target_value.dtype)

    expected_keys = set(target_state.keys())
    unexpected_names = [name for name in normalized_source if name not in expected_keys]
    matched_parameter_names = [name for name in matched_state if name in parameter_names]

    if len(matched_parameter_names) == 0:
        raise ValueError("No pre-trained parameter matched the target model")

    base_model.load_state_dict(matched_state, strict=False)
    matched_parameter_value_count = sum(parameter_values[name] for name in matched_parameter_names)
    total_parameter_value_count = sum(parameter_values.values())
    report = {
        "matched_tensor_count": len(matched_state),
        "total_target_tensor_count": len(target_state),
        "matched_parameter_tensor_count": len(matched_parameter_names),
        "total_target_parameter_tensor_count": len(parameter_names),
        "matched_parameter_value_count": int(matched_parameter_value_count),
        "total_target_parameter_value_count": int(total_parameter_value_count),
        "skipped_shape_mismatch_names": skipped_names,
        "missing_in_source_names": missing_names,
        "unexpected_in_source_count": len(unexpected_names),
    }
    return report


def format_pretrained_report(report: dict) -> str:
    """Format a pre-trained weight match report as one log line.

    Args:
        report (dict): Match report from `apply_pretrained_state` with source metadata.

    Returns:
        str: Human-readable one-line report.
    """
    source_location = str(report.get("source_state_location", "<unknown>"))
    source_weight_type = str(report.get("source_weight_type", "<unknown>"))
    matched_parameters = int(report.get("matched_parameter_value_count", 0))
    total_parameters = int(report.get("total_target_parameter_value_count", 0))
    matched_tensors = int(report.get("matched_tensor_count", 0))
    total_tensors = int(report.get("total_target_tensor_count", 0))
    skipped_names = report.get("skipped_shape_mismatch_names", [])
    missing_names = report.get("missing_in_source_names", [])
    unexpected_count = int(report.get("unexpected_in_source_count", 0))
    text = (
        f"Pretrained weights: {matched_parameters} / {total_parameters} parameters, "
        f"{matched_tensors} / {total_tensors} tensors, "
        f"skipped {len(skipped_names)} shape mismatches, "
        f"missing {len(missing_names)} keys, "
        f"unexpected {unexpected_count} source keys, "
        f"source: {source_location} ({source_weight_type})"
    )
    return text
