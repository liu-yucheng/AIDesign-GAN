"""Modeler helper functions."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import io
import os
import pathlib
import typing
import zipfile

import torch
from torch import jit, nn, onnx, optim

from aid_in.libs.dit import optims

CHECKPOINT_FORMAT_VERSION = 1
"""Checkpoint format version."""

EPOCH_SLOT_NAMES = ("curr", "prev_1", "prev_2")
"""Epoch checkpoint slot names from newest to oldest."""

TORCH_FILE_COMPRESS_LEVEL = 5
"""ZIP deflate compression level for PyTorch files."""


def load_state_dict(
    location: typing.Union[str, pathlib.Path],
    target: typing.Union[nn.Module, optim.Optimizer],
    save_device: typing.Union[torch.device, None] = None,
    run_device: typing.Union[torch.device, None] = None,
    optimizer: bool = False,
) -> None:
    """Load a state dictionary into a module or optimizer.

    Args:
        location (typing.Union[str, pathlib.Path]): State file location.
        target (typing.Union[nn.Module, optim.Optimizer]): Target object.
        save_device (typing.Union[torch.device, None]): Saving device.
        run_device (typing.Union[torch.device, None]): Running device.
        optimizer (bool): Whether the target is an optimizer.
    """
    file_location = str(location)

    if not optimizer:
        if save_device is None or run_device is None:
            raise ValueError("Both save_device and run_device must be non-None for a module")
        target.to(save_device)

    target.load_state_dict(torch.load(file_location, weights_only=True))

    if not optimizer:
        target.to(run_device)


def save_state_dict(
    source: typing.Union[nn.Module, optim.Optimizer],
    location: typing.Union[str, pathlib.Path],
    save_device: typing.Union[torch.device, None] = None,
    run_device: typing.Union[torch.device, None] = None,
    optimizer: bool = False,
) -> None:
    """Save a state dictionary from a module or optimizer.

    Args:
        source (typing.Union[nn.Module, optim.Optimizer]): Source object.
        location (typing.Union[str, pathlib.Path]): State file location.
        save_device (typing.Union[torch.device, None]): Saving device.
        run_device (typing.Union[torch.device, None]): Running device.
        optimizer (bool): Whether the source is an optimizer.
    """
    file_location = pathlib.Path(str(location))

    if not optimizer:
        if save_device is None or run_device is None:
            raise ValueError("Both save_device and run_device must be non-None for a module")
        source.to(save_device)

    file_location.parent.mkdir(parents=True, exist_ok=True)

    torch.save(source.state_dict(), str(file_location))

    if not optimizer:
        source.to(run_device)


def _make_dummy_inputs(
    input_shapes: list[list[int]],
    input_dtypes: list[torch.dtype],
    device: torch.device,
) -> list[torch.Tensor]:
    """Create dummy tensors for model export."""
    dummy_inputs: list[torch.Tensor] = []

    for index, shape in enumerate(input_shapes):
        dtype = input_dtypes[index]
        if dtype.is_floating_point:
            dummy_inputs.append(torch.randn(*shape, dtype=dtype, device=device))
        else:
            dummy_inputs.append(torch.zeros(*shape, dtype=dtype, device=device))

    return dummy_inputs


def save_torch_script(
    model: nn.Module,
    location: typing.Union[str, pathlib.Path],
    input_shapes: list[list[int]],
    input_dtypes: list[torch.dtype],
    save_device: torch.device,
    run_device: torch.device,
    input_names: typing.Union[list[str], None] = None,
    output_names: typing.Union[list[str], None] = None,
) -> None:
    """Save a TorchScript compiled model.

    Args:
        model (torch.nn.Module): Model to compile.
        location (typing.Union[str, pathlib.Path]): Output file location.
        input_shapes (list[list[int]]): Input tensor shapes.
        input_dtypes (list[torch.dtype]): Input tensor data types.
        save_device (torch.device): Device used for compilation.
        run_device (torch.device): Device used during normal operation.
        input_names (typing.Union[list[str], None]): Optional input names.
        output_names (typing.Union[list[str], None]): Optional output names.
    """
    file_location = pathlib.Path(str(location))
    file_location.parent.mkdir(parents=True, exist_ok=True)
    model.to(save_device)
    dummy_inputs = _make_dummy_inputs(input_shapes, input_dtypes, save_device)
    script = jit.script(model, example_inputs=[tuple(dummy_inputs)])
    jit.save(script, str(file_location))
    model.to(run_device)


def save_onnx(
    model: nn.Module,
    location: typing.Union[str, pathlib.Path],
    input_shapes: list[list[int]],
    input_dtypes: list[torch.dtype],
    save_device: torch.device,
    run_device: torch.device,
    input_names: typing.Union[list[str], None] = None,
    output_names: typing.Union[list[str], None] = None,
) -> None:
    """Save a model in ONNX format.

    Args:
        model (torch.nn.Module): Model to export.
        location (typing.Union[str, pathlib.Path]): Output file location.
        input_shapes (list[list[int]]): Input tensor shapes.
        input_dtypes (list[torch.dtype]): Input tensor data types.
        save_device (torch.device): Device used for export.
        run_device (torch.device): Device used during normal operation.
        input_names (typing.Union[list[str], None]): Optional input names.
        output_names (typing.Union[list[str], None]): Optional output names.
    """
    file_location = pathlib.Path(str(location))
    file_location.parent.mkdir(parents=True, exist_ok=True)
    model.to(save_device)
    dummy_inputs = _make_dummy_inputs(input_shapes, input_dtypes, save_device)
    script = jit.script(model, example_inputs=[tuple(dummy_inputs)])
    export_names: typing.Union[list[str], None] = None
    if input_names is not None:
        export_names = input_names

    export_kwargs: dict[str, typing.Any] = {
        "model": script,
        "args": tuple(dummy_inputs),
        "f": str(file_location),
        "dynamo": False,
        "opset_version": 18,
    }
    if export_names is not None:
        export_kwargs["input_names"] = export_names
    if output_names is not None:
        export_kwargs["output_names"] = output_names

    onnx.export(**export_kwargs)
    model.to(run_device)


def find_model_sizes(model: nn.Module) -> tuple[int, int]:
    """Find the total parameter count and training parameter count.

    Args:
        model (torch.nn.Module): Model to inspect.

    Returns:
        tuple[int, int]: Total parameter count and training parameter count.
    """
    training = model.training
    size = 0
    training_size = 0

    for parameter in model.parameters():
        parameter_size = parameter.numel()
        size += parameter_size
        if training and parameter.requires_grad:
            training_size += parameter_size

    result = size, training_size
    return result


def parallel_model(model: nn.Module, device: torch.device, gpu_count: int) -> nn.Module:
    """Wrap a model in DataParallel when multiple CUDA devices are used.

    Args:
        model (torch.nn.Module): Model to wrap.
        device (torch.device): Selected device.
        gpu_count (int): Requested GPU count.

    Returns:
        torch.nn.Module: Parallelized or original model.
    """
    if device.type == "cuda" and int(gpu_count) > 1:
        result = nn.DataParallel(model, list(range(int(gpu_count))))
    else:
        result = model
    return result


def find_params_init_func(config: typing.Union[dict, None] = None) -> typing.Callable[[nn.Module], None]:
    """Build a parameter initialization function from the configuration.

    Args:
        config (typing.Union[dict, None]): Parameter initialization configuration.

    Returns:
        typing.Callable[[nn.Module], None]: Parameter initialization function.
    """
    convolution_weight_mean = 0.0
    convolution_weight_std = 0.02
    convolution_bias_mean = 0.0
    convolution_bias_std = 0.0002

    normalization_weight_mean = 1.0
    normalization_weight_std = 0.02
    normalization_bias_mean = 0.0
    normalization_bias_std = 0.0002

    other_weight_mean = 0.0
    other_weight_std = 0.02
    other_bias_mean = 0.0
    other_bias_std = 0.0002

    if config is not None:
        convolution = config["conv"]
        convolution_weight_mean = float(convolution["weight_mean"])
        convolution_weight_std = float(convolution["weight_std"])
        if "bias_mean" in convolution:
            convolution_bias_mean = float(convolution["bias_mean"])
        if "bias_std" in convolution:
            convolution_bias_std = float(convolution["bias_std"])

        normalization = config["batch_norm"]
        normalization_weight_mean = float(normalization["weight_mean"])
        normalization_weight_std = float(normalization["weight_std"])
        normalization_bias_mean = float(normalization["bias_mean"])
        normalization_bias_std = float(normalization["bias_std"])

        if "others" in config:
            others = config["others"]
            other_weight_mean = float(others["weight_mean"])
            other_weight_std = float(others["weight_std"])
            other_bias_mean = float(others["bias_mean"])
            other_bias_std = float(others["bias_std"])

    def result_func(module: nn.Module) -> None:
        """Initialize the parameters of one module."""
        if getattr(module, "_preserve_initialization", False):
            return
        if isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight.data, convolution_weight_mean, convolution_weight_std)
            if module.bias is not None:
                nn.init.normal_(module.bias.data, convolution_bias_mean, convolution_bias_std)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.normal_(module.weight.data, normalization_weight_mean, normalization_weight_std)
            nn.init.normal_(module.bias.data, normalization_bias_mean, normalization_bias_std)
        elif isinstance(module, nn.LayerNorm):
            return
        else:
            if hasattr(module, "weight") and module.weight is not None:
                nn.init.normal_(module.weight.data, other_weight_mean, other_weight_std)
            if hasattr(module, "bias") and module.bias is not None:
                nn.init.normal_(module.bias.data, other_bias_mean, other_bias_std)

    return result_func


def find_save_locations(model_path: typing.Union[str, pathlib.Path], config: dict) -> tuple[str, str, str]:
    """Find the model state, optimizer state, and coordinator state locations.

    Args:
        model_path (typing.Union[str, pathlib.Path]): Model folder path.
        config (dict): Denoiser configuration.

    Returns:
        tuple[str, str, str]: State location, optimizer location, and coordinator location.
    """
    state_name = os.path.relpath(str(config["state_name"]))
    optimizer_name = os.path.relpath(str(config["optim_name"]))
    coords_name = os.path.relpath(str(config["coords_name"]))
    state_location = str(pathlib.Path(str(model_path)) / state_name)
    optimizer_location = str(pathlib.Path(str(model_path)) / optimizer_name)
    coords_location = str(pathlib.Path(str(model_path)) / coords_name)
    result = state_location, optimizer_location, coords_location
    return result


def save_torch_file(source: typing.Any, location: typing.Union[str, pathlib.Path]) -> None:
    """Save an object to a level 5 zip-compressed PyTorch file.

    Args:
        source (typing.Any): Object to save.
        location (typing.Union[str, pathlib.Path]): Target zip file location.
    """
    file_location = pathlib.Path(str(location))
    file_location.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save(source, buffer)
    entry_name = file_location.stem
    compression = zipfile.ZIP_DEFLATED

    with zipfile.ZipFile(
        file_location,
        mode="w",
        compression=compression,
        compresslevel=TORCH_FILE_COMPRESS_LEVEL,
    ) as archive:
        archive.writestr(entry_name, buffer.getvalue())


def load_torch_file(
    location: typing.Union[str, pathlib.Path],
    map_location: typing.Any = "cpu",
    weights_only: bool = True,
) -> typing.Any:
    """Load an object from a zip-compressed or legacy PyTorch file.

    Args:
        location (typing.Union[str, pathlib.Path]): Source file location.
        map_location (typing.Any): Target loading device.
        weights_only (bool): Whether to load only tensor-like data.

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
                result = torch.load(buffer, map_location=map_location, weights_only=weights_only)
                return result

    result = torch.load(str(file_location), map_location=map_location, weights_only=weights_only)
    return result


def find_slot_location(
    current_location: typing.Union[str, pathlib.Path],
    slot_name: str,
) -> str:
    """Find one epoch slot location from the current slot file location.

    Args:
        current_location (typing.Union[str, pathlib.Path]): Current slot file location.
        slot_name (str): Slot name.

    Returns:
        str: Slot file location.

    Raises:
        ValueError: If the current slot file name does not end with `_curr.pt.zip`.
    """
    current_path = pathlib.Path(str(current_location))
    current_name = current_path.name
    current_marker = "_curr.pt.zip"

    if not current_name.endswith(current_marker):
        raise ValueError(f'Current checkpoint file name must end with "{current_marker}": {current_name}')

    prefix = current_name[: -len(current_marker)]
    file_name = f"{prefix}_{slot_name}.pt.zip"
    result = str(current_path.with_name(file_name))
    return result


def find_checkpoint_locations(
    state_location: typing.Union[str, pathlib.Path],
    optimizer_location: typing.Union[str, pathlib.Path],
    coords_location: typing.Union[str, pathlib.Path],
) -> dict[str, tuple[str, str, str]]:
    """Find the state, optimizer, and coordinator files for each epoch slot.

    Args:
        state_location (typing.Union[str, pathlib.Path]): Current state file location.
        optimizer_location (typing.Union[str, pathlib.Path]): Current optimizer file location.
        coords_location (typing.Union[str, pathlib.Path]): Current coordinator file location.

    Returns:
        dict[str, tuple[str, str, str]]: Slot locations mapped to state, optimizer, and coordinator files.
    """
    result: dict[str, tuple[str, str, str]] = {}

    for slot_name in EPOCH_SLOT_NAMES:
        state_file = find_slot_location(state_location, slot_name)
        optimizer_file = find_slot_location(optimizer_location, slot_name)
        coords_file = find_slot_location(coords_location, slot_name)

        result[slot_name] = (state_file, optimizer_file, coords_file)

    return result


def clear_checkpoint_files(
    state_location: typing.Union[str, pathlib.Path],
    optimizer_location: typing.Union[str, pathlib.Path],
    coords_location: typing.Union[str, pathlib.Path],
) -> None:
    """Remove all epoch checkpoint files.

    Args:
        state_location (typing.Union[str, pathlib.Path]): Current state file location.
        optimizer_location (typing.Union[str, pathlib.Path]): Current optimizer file location.
        coords_location (typing.Union[str, pathlib.Path]): Current coordinator file location.
    """
    slot_locations = find_checkpoint_locations(state_location, optimizer_location, coords_location)

    for slot_name in EPOCH_SLOT_NAMES:
        for location in slot_locations[slot_name]:
            file_location = pathlib.Path(location)
            if file_location.exists():
                file_location.unlink()


def rotate_checkpoint_files(
    state_location: typing.Union[str, pathlib.Path],
    optimizer_location: typing.Union[str, pathlib.Path],
    coords_location: typing.Union[str, pathlib.Path],
) -> None:
    """Shift all epoch checkpoint files down by one slot.

    Args:
        state_location (typing.Union[str, pathlib.Path]): Current state file location.
        optimizer_location (typing.Union[str, pathlib.Path]): Current optimizer file location.
        coords_location (typing.Union[str, pathlib.Path]): Current coordinator file location.
    """
    slot_locations = find_checkpoint_locations(state_location, optimizer_location, coords_location)

    for group_index in range(3):
        current = pathlib.Path(slot_locations["curr"][group_index])
        previous_one = pathlib.Path(slot_locations["prev_1"][group_index])
        previous_two = pathlib.Path(slot_locations["prev_2"][group_index])

        if previous_two.exists():
            previous_two.unlink()

        if previous_one.exists():
            previous_one.replace(previous_two)

        if current.exists():
            current.replace(previous_one)


def save_model_state(
    model: nn.Module,
    location: typing.Union[str, pathlib.Path],
    save_device: torch.device,
    run_device: torch.device,
) -> None:
    """Save a model state file.

    Args:
        model (torch.nn.Module): Source model.
        location (typing.Union[str, pathlib.Path]): State file location.
        save_device (torch.device): Saving device.
        run_device (torch.device): Running device.
    """
    model.to(save_device)
    save_torch_file(model.state_dict(), location)
    model.to(run_device)


def load_model_state(
    location: typing.Union[str, pathlib.Path],
    model: nn.Module,
    save_device: torch.device,
    run_device: torch.device,
) -> None:
    """Load a model state file.

    Args:
        location (typing.Union[str, pathlib.Path]): State file location.
        model (torch.nn.Module): Target model.
        save_device (torch.device): Saving device.
        run_device (torch.device): Running device.
    """
    loaded = load_torch_file(location, map_location="cpu", weights_only=True)
    is_checkpoint = isinstance(loaded, dict) and "model_state_dict" in loaded

    if is_checkpoint:
        model_state = loaded["model_state_dict"]
    else:
        model_state = loaded

    model.to(save_device)
    model.load_state_dict(model_state)
    model.to(run_device)


def save_optimizer_state(
    optimizer: optim.Optimizer,
    location: typing.Union[str, pathlib.Path],
) -> None:
    """Save an optimizer state file.

    Args:
        optimizer (torch.optim.Optimizer): Source optimizer.
        location (typing.Union[str, pathlib.Path]): Optimizer state file location.
    """
    save_torch_file(optimizer.state_dict(), location)


def load_optimizer_state(
    location: typing.Union[str, pathlib.Path],
    optimizer: optim.Optimizer,
) -> bool:
    """Load an optimizer state file.

    Args:
        location (typing.Union[str, pathlib.Path]): Optimizer state file location.
        optimizer (torch.optim.Optimizer): Target optimizer.

    Returns:
        bool: Whether optimizer state was loaded.
    """
    file_location = pathlib.Path(str(location))

    if not file_location.exists():
        return False

    loaded = load_torch_file(file_location, map_location="cpu", weights_only=True)

    if isinstance(loaded, dict) and "optimizer_state_dict" in loaded:
        optimizer_state = loaded["optimizer_state_dict"]
    else:
        optimizer_state = loaded

    if optimizer_state is None:
        return False

    optimizer.load_state_dict(optimizer_state)
    result = True
    return result


def save_coords_state(
    training_state: typing.Union[dict, None],
    epoch_number: typing.Union[int, None],
    location: typing.Union[str, pathlib.Path],
) -> None:
    """Save a coordinator state file with training loop information.

    Args:
        training_state (typing.Union[dict, None]): Training loop information.
        epoch_number (typing.Union[int, None]): Epoch number of the checkpoint.
        location (typing.Union[str, pathlib.Path]): Coordinator state file location.
    """
    if isinstance(training_state, dict):
        coords_state = dict(training_state)
    else:
        coords_state = {}

    coords_state["format_version"] = CHECKPOINT_FORMAT_VERSION
    coords_state["epoch"] = epoch_number
    save_torch_file(coords_state, location)


def load_coords_state(
    location: typing.Union[str, pathlib.Path],
) -> tuple[typing.Union[dict, None], typing.Union[int, None]]:
    """Load a coordinator state file with training loop information.

    Args:
        location (typing.Union[str, pathlib.Path]): Coordinator state file location.

    Returns:
        tuple[typing.Union[dict, None], typing.Union[int, None]]: Training loop information and epoch number.
    """
    file_location = pathlib.Path(str(location))

    if not file_location.exists():
        return None, None

    loaded = load_torch_file(file_location, map_location="cpu", weights_only=True)

    if not isinstance(loaded, dict):
        return None, None

    if "training_state" in loaded:
        training_state = loaded["training_state"]
    else:
        training_state = dict(loaded)

    epoch_number = loaded.get("epoch")
    result = training_state, epoch_number
    return result


def load_legacy_training_state(
    location: typing.Union[str, pathlib.Path],
) -> tuple[typing.Union[dict, None], typing.Union[int, None]]:
    """Load training loop information from a legacy combined checkpoint.

    Args:
        location (typing.Union[str, pathlib.Path]): Legacy checkpoint location.

    Returns:
        tuple[typing.Union[dict, None], typing.Union[int, None]]: Training loop information and epoch number.
    """
    file_location = pathlib.Path(str(location))

    if not file_location.exists():
        return None, None

    loaded = load_torch_file(file_location, map_location="cpu", weights_only=True)

    if not isinstance(loaded, dict):
        return None, None

    if "training_state" not in loaded:
        return None, None

    training_state = loaded["training_state"]
    epoch_number = loaded.get("epoch")
    result = training_state, epoch_number
    return result


def setup_optimizer(model: nn.Module, config: dict) -> optim.Optimizer:
    """Create the configured optimizer.

    Args:
        model (torch.nn.Module): Model to optimize.
        config (dict): AdamW optimizer configuration.

    Returns:
        torch.optim.Optimizer: Configured optimizer.
    """
    result = optims.setup_adamw(model, config)
    return result
