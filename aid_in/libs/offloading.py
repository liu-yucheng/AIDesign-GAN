"""Training memory detection, estimation, and offloading helpers.

The planner detects available dedicated GPU memory first.
It estimates the training peak memory before training starts.
It keeps the full workload on the GPU when the estimate fits with a safety reserve.
It selects CPU activation offloading only when GPU-only methods are insufficient.
It selects SSD activation offloading only when CPU memory is also insufficient.

Optional dependencies are imported only inside the functions that need them.
The built-in CPU and SSD paths use PyTorch and the Python standard library only.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import contextlib
import ctypes
import datetime
import importlib
import json
import math
import os
import pathlib
import random
import shutil
import sys
import tempfile
import time
import typing

import numpy
import torch
from torch.autograd.graph import saved_tensors_hooks

DEFAULT_OFFLOAD_MODE = "auto"
"""Default offloading mode."""
OFFLOAD_MODES = ("auto", "gpu", "cpu", "ssd")
"""Allowed offloading mode names."""
DEFAULT_SAFETY_RATIO = 0.15
"""Default fraction of each memory or storage budget kept in reserve."""
DEFAULT_OFFLOAD_THRESHOLD_BYTES = 1024 * 1024
"""Default minimum saved tensor size in bytes for activation offloading."""
DEFAULT_GPU_OVERHEAD_BYTES = 64 * 1024 * 1024
"""Default GPU allocator and kernel workspace overhead in bytes."""
DEFAULT_CPU_STAGING_BYTES = 64 * 1024 * 1024
"""Default CPU staging and runtime overhead in bytes."""
DEFAULT_SSD_STAGING_FRACTION = 0.15
"""Default fraction of an offloaded activation batch used as SSD staging memory."""
DEFAULT_SSD_ARCHIVE_FACTOR = 1.05
"""Default factor for serialization overhead on SSD storage."""
MINIMUM_GPU_ACTIVATION_PER_SAMPLE_BYTES = 192.0 * 1024 * 1024
"""Default calibration for the DiT and FM activation bytes per sample at 64 by 64."""
MINIMUM_DDPM_ACTIVATION_PER_SAMPLE_BYTES = 81.3 * 1024 * 1024
"""Default calibration for the DDPM activation bytes per sample at 64 by 64."""
MINIMUM_GAN_ACTIVATION_PER_SAMPLE_BYTES = 17.5 * 1024 * 1024
"""Default calibration for the GAN activation bytes per sample at 64 by 64."""
CHECKPOINT_ACTIVATION_FACTORS = {"ddpm": 0.55, "dit": 0.45, "fm": 0.45, "gan": 1.0}
"""Estimated remaining activation fraction with activation checkpointing."""
OFFLOAD_ACTIVATION_FACTORS = {"ddpm": 0.30, "dit": 0.20, "fm": 0.20, "gan": 0.60}
"""Estimated remaining GPU activation fraction with activation offloading."""
ARCHITECTURES = ("gan", "ddpm", "dit", "fm")
"""Supported model architecture names."""
DEFAULT_TIME_OVERHEAD_FACTOR = 1.2
"""Default factor for validation, checkpoint, and logging overhead in time estimates."""
TRAINING_FORECAST_FILE_NAME = "training_plan.json"
"""Training results file name for the pre-training memory and time forecast."""


def _mebibytes(value: float) -> float:
    """Convert a value in mebibytes to bytes."""
    result = float(value) * 1024.0 * 1024.0
    return result


def verify_offload_mode(value: typing.Any) -> str:
    """Verify and normalize an offloading mode.

    Args:
        value (typing.Any): Requested offloading mode.

    Returns:
        str: Verified mode name in `auto`, `gpu`, `cpu`, or `ssd`.

    Raises:
        ValueError: If the mode name is unknown.
    """
    mode = str(value).strip().lower()
    if mode not in OFFLOAD_MODES:
        allowed = ", ".join(OFFLOAD_MODES)
        raise ValueError(f"offload_mode must be one of {allowed}; got {value!r}")
    return mode


def verify_architecture(value: typing.Any) -> str:
    """Verify and normalize a model architecture name.

    Args:
        value (typing.Any): Requested architecture name.

    Returns:
        str: Verified architecture name in `gan`, `ddpm`, `dit`, or `fm`.

    Raises:
        ValueError: If the architecture name is unknown.
    """
    architecture = str(value).strip().lower()
    if architecture not in ARCHITECTURES:
        allowed = ", ".join(ARCHITECTURES)
        raise ValueError(f"architecture must be one of {allowed}; got {value!r}")
    return architecture


def find_optional_dependency(module_name: str) -> typing.Any:
    """Import an optional offloading dependency only when a caller needs it.

    Args:
        module_name (str): Importable module name.

    Returns:
        typing.Any: Imported module, or None when the module is absent.
    """
    try:
        result = importlib.import_module(module_name)
    except ImportError:
        result = None
    return result


class MemoryCapacity:
    """Detected memory and storage capacity for a training run.

    Attributes:
        gpu_total_bytes (int): Total dedicated GPU memory in bytes.
        gpu_free_bytes (int): Dedicated GPU memory free according to the driver.
        gpu_reserved_bytes (int): GPU memory reserved by the PyTorch caching allocator.
        gpu_available_bytes (int): GPU memory available to this process from now on.
        cpu_total_bytes (int): Total system memory in bytes.
        cpu_available_bytes (int): System memory currently available in bytes.
        disk_total_bytes (int): Total storage in bytes at the offload location.
        disk_free_bytes (int): Free storage in bytes at the offload location.
    """

    def __init__(
        self,
        gpu_total_bytes: int = 0,
        gpu_free_bytes: int = 0,
        gpu_reserved_bytes: int = 0,
        cpu_total_bytes: int = 0,
        cpu_available_bytes: int = 0,
        disk_total_bytes: int = 0,
        disk_free_bytes: int = 0,
    ) -> None:
        """Initialize the memory capacity.

        Args:
            gpu_total_bytes (int): Total dedicated GPU memory in bytes.
            gpu_free_bytes (int): Dedicated GPU memory free according to the driver.
            gpu_reserved_bytes (int): GPU memory reserved by the PyTorch caching allocator.
            cpu_total_bytes (int): Total system memory in bytes.
            cpu_available_bytes (int): System memory currently available in bytes.
            disk_total_bytes (int): Total storage in bytes at the offload location.
            disk_free_bytes (int): Free storage in bytes at the offload location.
        """
        self.gpu_total_bytes = max(0, int(gpu_total_bytes))
        self.gpu_free_bytes = max(0, int(gpu_free_bytes))
        self.gpu_reserved_bytes = max(0, int(gpu_reserved_bytes))
        gpu_available = self.gpu_free_bytes + self.gpu_reserved_bytes
        if self.gpu_total_bytes > 0:
            gpu_available = min(gpu_available, self.gpu_total_bytes)
        self.gpu_available_bytes = max(0, int(gpu_available))
        self.cpu_total_bytes = max(0, int(cpu_total_bytes))
        self.cpu_available_bytes = max(0, int(cpu_available_bytes))
        self.disk_total_bytes = max(0, int(disk_total_bytes))
        self.disk_free_bytes = max(0, int(disk_free_bytes))


class MemoryPlan:
    """Training memory plan for one model architecture and batch size.

    Attributes:
        architecture (str): Model architecture name.
        requested_mode (str): Requested offloading mode.
        device_type (str): Device type such as `cuda` or `cpu`.
        offload_storage (str): Activation offload destination in `none`, `cpu`, or `ssd`.
        activation_checkpointing (bool): Whether activation checkpointing is enabled.
        micro_batch_size (int): Images per forward and backward pass.
        gradient_accumulation_steps (int): Micro-batches per optimizer step.
        batch_size (int): Configured effective batch size.
        safety_ratio (float): Fraction reserved from each capacity value.
        gpu_budget_bytes (int): Usable GPU budget in bytes after the safety reserve.
        cpu_budget_bytes (int): Usable CPU budget in bytes after the safety reserve.
        disk_budget_bytes (int): Usable disk budget in bytes after the safety reserve.
        gpu_total_bytes (int): Total dedicated GPU memory in bytes.
        gpu_available_bytes (int): GPU memory available before training in bytes.
        cpu_total_bytes (int): Total system memory in bytes.
        cpu_available_bytes (int): CPU memory available in bytes.
        disk_total_bytes (int): Total storage in bytes at the offload location.
        disk_free_bytes (int): Free storage in bytes at the offload location.
        estimated_gpu_bytes (int): Estimated peak GPU memory in bytes.
        estimated_cpu_bytes (int): Estimated additional CPU memory in bytes.
        estimated_disk_bytes (int): Estimated additional SSD storage in bytes.
        activation_bytes_per_sample (int): Estimated activation bytes per sample.
        persistent_gpu_bytes (int): Estimated persistent GPU state in bytes.
        offload_directory (typing.Union[str, None]): Base directory for SSD offload files.
        reason (str): Reason or strategy label chosen by the planner.
    """

    def __init__(
        self,
        architecture: str,
        requested_mode: str,
        device_type: str = "cpu",
        offload_storage: str = "none",
        activation_checkpointing: bool = False,
        micro_batch_size: int = 1,
        gradient_accumulation_steps: int = 1,
        batch_size: int = 1,
        safety_ratio: float = DEFAULT_SAFETY_RATIO,
        gpu_budget_bytes: int = 0,
        cpu_budget_bytes: int = 0,
        disk_budget_bytes: int = 0,
        gpu_total_bytes: int = 0,
        gpu_available_bytes: int = 0,
        cpu_total_bytes: int = 0,
        cpu_available_bytes: int = 0,
        disk_total_bytes: int = 0,
        disk_free_bytes: int = 0,
        estimated_gpu_bytes: int = 0,
        estimated_cpu_bytes: int = 0,
        estimated_disk_bytes: int = 0,
        activation_bytes_per_sample: int = 0,
        persistent_gpu_bytes: int = 0,
        offload_directory: typing.Union[str, None] = None,
        reason: str = "",
    ) -> None:
        """Initialize the training memory plan.

        Args:
            architecture (str): Model architecture name.
            requested_mode (str): Requested offloading mode.
            device_type (str): Device type such as `cuda` or `cpu`.
            offload_storage (str): Activation offload destination in `none`, `cpu`, or `ssd`.
            activation_checkpointing (bool): Whether activation checkpointing is enabled.
            micro_batch_size (int): Images per forward and backward pass.
            gradient_accumulation_steps (int): Micro-batches per optimizer step.
            batch_size (int): Configured effective batch size.
            safety_ratio (float): Fraction reserved from each capacity value.
            gpu_budget_bytes (int): Usable GPU budget in bytes.
            cpu_budget_bytes (int): Usable CPU budget in bytes.
            disk_budget_bytes (int): Usable disk budget in bytes.
            gpu_total_bytes (int): Total dedicated GPU memory in bytes.
            gpu_available_bytes (int): GPU memory available before training in bytes.
            cpu_total_bytes (int): Total system memory in bytes.
            cpu_available_bytes (int): CPU memory available in bytes.
            disk_total_bytes (int): Total storage in bytes.
            disk_free_bytes (int): Free storage in bytes.
            estimated_gpu_bytes (int): Estimated peak GPU memory in bytes.
            estimated_cpu_bytes (int): Estimated additional CPU memory in bytes.
            estimated_disk_bytes (int): Estimated additional SSD storage in bytes.
            activation_bytes_per_sample (int): Estimated activation bytes per sample.
            persistent_gpu_bytes (int): Estimated persistent GPU state in bytes.
            offload_directory (typing.Union[str, None]): Base directory for SSD offload files.
            reason (str): Reason or strategy label chosen by the planner.
        """
        self.architecture = str(architecture)
        self.requested_mode = str(requested_mode)
        self.device_type = str(device_type)
        self.offload_storage = str(offload_storage)
        self.activation_checkpointing = bool(activation_checkpointing)
        self.micro_batch_size = max(1, int(micro_batch_size))
        self.gradient_accumulation_steps = max(1, int(gradient_accumulation_steps))
        self.batch_size = max(1, int(batch_size))
        self.safety_ratio = float(safety_ratio)
        self.gpu_budget_bytes = max(0, int(gpu_budget_bytes))
        self.cpu_budget_bytes = max(0, int(cpu_budget_bytes))
        self.disk_budget_bytes = max(0, int(disk_budget_bytes))
        self.gpu_total_bytes = max(0, int(gpu_total_bytes))
        self.gpu_available_bytes = max(0, int(gpu_available_bytes))
        self.cpu_total_bytes = max(0, int(cpu_total_bytes))
        self.cpu_available_bytes = max(0, int(cpu_available_bytes))
        self.disk_total_bytes = max(0, int(disk_total_bytes))
        self.disk_free_bytes = max(0, int(disk_free_bytes))
        self.estimated_gpu_bytes = max(0, int(estimated_gpu_bytes))
        self.estimated_cpu_bytes = max(0, int(estimated_cpu_bytes))
        self.estimated_disk_bytes = max(0, int(estimated_disk_bytes))
        self.activation_bytes_per_sample = max(0, int(activation_bytes_per_sample))
        self.persistent_gpu_bytes = max(0, int(persistent_gpu_bytes))
        self.offload_directory = offload_directory
        self.reason = str(reason)

    @property
    def uses_offloading(self) -> bool:
        """Return whether the plan offloads activations from GPU memory."""
        result = self.offload_storage in {"cpu", "ssd"}
        return result


def _detect_windows_memory() -> tuple[int, int]:
    """Read total and available system memory through the Windows API."""

    class MemoryStatus(ctypes.Structure):
        """Windows memory status structure."""

        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            ("total_physical", ctypes.c_ulonglong),
            ("available_physical", ctypes.c_ulonglong),
            ("total_page_file", ctypes.c_ulonglong),
            ("available_page_file", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("available_virtual", ctypes.c_ulonglong),
            ("available_extended_virtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(MemoryStatus)
    succeeded = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    if not succeeded:
        result = 0, 0
    else:
        result = int(status.total_physical), int(status.available_physical)
    return result


def _detect_linux_memory() -> tuple[int, int]:
    """Read total and available system memory from procfs."""
    values: dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as stream:
            for line in stream:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    values[parts[0][:-1]] = int(parts[1]) * 1024
    except (OSError, ValueError):
        values = {}
    total = values.get("MemTotal", 0)
    available = values.get("MemAvailable", 0)
    if available <= 0:
        available = values.get("MemFree", 0) + values.get("Buffers", 0) + values.get("Cached", 0)
    result = total, available
    return result


def _detect_posix_memory() -> tuple[int, int]:
    """Read total and available system memory through POSIX sysconf values."""
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        total_pages = int(os.sysconf("SC_PHYS_PAGES"))
        available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        result = page_size * total_pages, page_size * available_pages
    except (AttributeError, OSError, ValueError):
        result = 0, 0
    return result


def detect_system_memory() -> tuple[int, int]:
    """Detect total and available system memory in bytes.

    The function tries the optional `psutil` package only when it is needed.
    It falls back to the Python standard library when `psutil` is absent.

    Returns:
        tuple[int, int]: Total system memory and available system memory in bytes.
    """
    psutil = find_optional_dependency("psutil")
    if psutil is not None:
        try:
            info = psutil.virtual_memory()
            result = int(info.total), int(info.available)
            return result
        except Exception:
            pass

    if sys.platform.startswith("win"):
        result = _detect_windows_memory()
    elif sys.platform.startswith("linux"):
        result = _detect_linux_memory()
    else:
        result = _detect_posix_memory()
    return result


def detect_gpu_memory(device: typing.Union[torch.device, None]) -> tuple[int, int, int]:
    """Detect dedicated GPU memory values for a device.

    Args:
        device (typing.Union[torch.device, None]): Torch device.

    Returns:
        tuple[int, int, int]: Total, driver-free, and allocator-reserved bytes.
    """
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        result = 0, 0, 0
        return result
    index = device.index if device.index is not None else torch.cuda.current_device()
    total_bytes = int(torch.cuda.get_device_properties(index).total_memory)
    free_bytes, _ = torch.cuda.mem_get_info(index)
    reserved_bytes = int(torch.cuda.memory_reserved(index))
    result = total_bytes, int(free_bytes), reserved_bytes
    return result


def detect_disk_memory(storage_path: typing.Union[str, pathlib.Path, None]) -> tuple[int, int]:
    """Detect total and free storage at an offload location.

    Args:
        storage_path (typing.Union[str, pathlib.Path, None]): Target storage location.

    Returns:
        tuple[int, int]: Total storage and free storage in bytes.
    """
    if storage_path is None:
        path = pathlib.Path(tempfile.gettempdir())
    else:
        path = pathlib.Path(str(storage_path))
    try:
        path = path.resolve()
        while not path.exists() and path != path.parent:
            path = path.parent
        usage = shutil.disk_usage(str(path))
        result = int(usage.total), int(usage.free)
    except OSError:
        result = 0, 0
    return result


def detect_memory_capacity(
    device: typing.Union[torch.device, None],
    storage_path: typing.Union[str, pathlib.Path, None] = None,
) -> MemoryCapacity:
    """Detect GPU, CPU, and disk capacity for training memory planning.

    Args:
        device (typing.Union[torch.device, None]): Torch device.
        storage_path (typing.Union[str, pathlib.Path, None]): SSD offload location.

    Returns:
        MemoryCapacity: Detected memory and storage capacity.
    """
    gpu_total, gpu_free, gpu_reserved = detect_gpu_memory(device)
    cpu_total, cpu_available = detect_system_memory()
    disk_total, disk_free = detect_disk_memory(storage_path)
    result = MemoryCapacity(
        gpu_total_bytes=gpu_total,
        gpu_free_bytes=gpu_free,
        gpu_reserved_bytes=gpu_reserved,
        cpu_total_bytes=cpu_total,
        cpu_available_bytes=cpu_available,
        disk_total_bytes=disk_total,
        disk_free_bytes=disk_free,
    )
    return result


def _normalize_configurations(
    architecture: str,
    configurations: typing.Union[dict, list[dict], tuple[dict, ...], None],
) -> list[dict]:
    """Normalize model configurations into a list of model configuration dictionaries."""
    if configurations is None:
        result = [{}]
    elif isinstance(configurations, dict):
        if architecture == "gan" and ("generator" in configurations or "discriminator" in configurations):
            result = [configurations[key] for key in ("generator", "discriminator") if key in configurations]
            if len(result) == 0:
                result = [configurations]
        else:
            result = [configurations]
    else:
        result = [item for item in configurations]
        if len(result) == 0:
            result = [{}]
    return result


def _uses_bf16_autocast(device: typing.Union[torch.device, None], aggressive_acceleration: bool) -> bool:
    """Return whether the acceleration mode uses bfloat16 autocast on the device."""
    result = bool(
        aggressive_acceleration
        and device is not None
        and device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )
    return result


def estimate_activation_bytes_per_sample(
    architecture: typing.Any,
    configurations: typing.Union[dict, list[dict], tuple[dict, ...], None],
    aggressive_acceleration: bool = True,
    device: typing.Union[torch.device, None] = None,
) -> float:
    """Estimate activation bytes per sample from the architecture configuration.

    The calibration values come from measured default configurations at 64 by 64 resolution.
    Other resolutions and widths scale the calibration values with analytic factors.

    Args:
        architecture (typing.Any): Model architecture name.
        configurations (typing.Union[dict, list[dict], tuple[dict, ...], None]): Model configuration.
        aggressive_acceleration (bool): Whether automatic mixed precision is active.
        device (typing.Union[torch.device, None]): Torch device.

    Returns:
        float: Estimated activation bytes per sample.
    """
    architecture = verify_architecture(architecture)
    configs = _normalize_configurations(architecture, configurations)
    result = 0.0

    if architecture == "ddpm":
        config = configs[0]
        resolution = float(config.get("image_resolution", 64))
        feature_count = float(config.get("feature_map_count", 64))
        multipliers = config.get("channel_multipliers", [1, 2, 2, 4])
        sum_of_squares = sum(float(value) ** 2 for value in multipliers)
        multiplier_scale = sum_of_squares / 25.0 if sum_of_squares > 0 else 1.0
        scale = (resolution / 64.0) ** 2 * (feature_count / 64.0) ** 2 * multiplier_scale
        result = MINIMUM_DDPM_ACTIVATION_PER_SAMPLE_BYTES * scale
    elif architecture in {"dit", "fm"}:
        config = configs[0]
        resolution = float(config.get("image_resolution", 64))
        patch_size = max(1.0, float(config.get("patch_size", 4)))
        hidden_size = float(config.get("hidden_size", 256))
        encoder_depth = float(config.get("encoder_depth", 2))
        decoder_depth = float(config.get("decoder_depth", 6))
        token_count = (resolution / patch_size) ** 2
        total_depth = max(1.0, encoder_depth + decoder_depth)
        scale = (token_count / 256.0) * (hidden_size / 256.0) * (total_depth / 8.0) ** 2
        result = MINIMUM_GPU_ACTIVATION_PER_SAMPLE_BYTES * scale
    else:
        for config in configs:
            resolution = float(config.get("image_resolution", 64))
            feature_count = float(config.get("feature_map_count", config.get("feature_map_size", 64)))
            scale = (resolution / 64.0) ** 2 * (feature_count / 64.0) ** 2
            result = max(result, MINIMUM_GAN_ACTIVATION_PER_SAMPLE_BYTES * scale)
        if result <= 0.0:
            result = MINIMUM_GAN_ACTIVATION_PER_SAMPLE_BYTES

    if device is not None and device.type == "cuda" and not _uses_bf16_autocast(device, aggressive_acceleration):
        result *= 2.0

    return result


def estimate_persistent_bytes(
    architecture: typing.Any,
    models: typing.Union[list[torch.nn.Module], tuple[torch.nn.Module, ...], None],
    configurations: typing.Union[dict, list[dict], tuple[dict, ...], None] = None,
) -> int:
    """Estimate persistent GPU bytes for parameters, gradients, optimizer state, and EMA.

    Args:
        architecture (typing.Any): Model architecture name.
        models (typing.Union[list[torch.nn.Module], tuple[torch.nn.Module, ...], None]): Models to inspect.
        configurations (typing.Union[dict, list[dict], tuple[dict, ...], None]): Model configuration.

    Returns:
        int: Estimated persistent GPU bytes.
    """
    architecture = verify_architecture(architecture)
    configs = _normalize_configurations(architecture, configurations)
    parameter_bytes = 0
    trainable_count = 0
    trainable_bytes = 0

    for model in models or []:
        if model is None:
            continue
        for parameter in model.parameters():
            element_size = parameter.element_size()
            parameter_bytes += parameter.numel() * element_size
            if parameter.requires_grad:
                trainable_count += parameter.numel()
                trainable_bytes += parameter.numel() * element_size

    optimizer_multiplier = 3 if architecture == "gan" else 2
    optimizer_state_bytes = trainable_count * 4 * optimizer_multiplier
    ema_bytes = 0
    if architecture == "fm" and len(configs) > 0:
        ema_decay = float(configs[0].get("ema_decay", 0.0))
        if ema_decay > 0.0:
            ema_bytes = parameter_bytes
    total = parameter_bytes + trainable_bytes + optimizer_state_bytes + ema_bytes
    total += DEFAULT_GPU_OVERHEAD_BYTES
    return int(total)


def _validate_planner_arguments(batch_size: int, gpu_count: int, safety_ratio: float) -> tuple[int, int, float]:
    """Validate and normalize planner arguments."""
    batch = max(1, int(batch_size))
    gpu_number = max(1, int(gpu_count))
    safety = min(max(float(safety_ratio), 0.0), 0.9)
    result = batch, gpu_number, safety
    return result


def _build_plan(
    architecture: str,
    mode: str,
    device: typing.Union[torch.device, None],
    capacity: MemoryCapacity,
    batch_size: int,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    activation_checkpointing: bool,
    offload_storage: str,
    safety_ratio: float,
    gpu_budget_bytes: int,
    cpu_budget_bytes: int,
    disk_budget_bytes: int,
    estimated_gpu_bytes: int,
    estimated_cpu_bytes: int,
    estimated_disk_bytes: int,
    activation_bytes_per_sample: int,
    persistent_gpu_bytes: int,
    offload_directory: typing.Union[str, None],
    reason: str,
) -> MemoryPlan:
    """Build a training memory plan from normalized values."""
    device_type = "cpu" if device is None else str(device.type)
    result = MemoryPlan(
        architecture=architecture,
        requested_mode=mode,
        device_type=device_type,
        offload_storage=offload_storage,
        activation_checkpointing=activation_checkpointing,
        micro_batch_size=micro_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        batch_size=batch_size,
        safety_ratio=safety_ratio,
        gpu_budget_bytes=gpu_budget_bytes,
        cpu_budget_bytes=cpu_budget_bytes,
        disk_budget_bytes=disk_budget_bytes,
        gpu_total_bytes=capacity.gpu_total_bytes,
        gpu_available_bytes=capacity.gpu_available_bytes,
        cpu_total_bytes=capacity.cpu_total_bytes,
        cpu_available_bytes=capacity.cpu_available_bytes,
        disk_total_bytes=capacity.disk_total_bytes,
        disk_free_bytes=capacity.disk_free_bytes,
        estimated_gpu_bytes=estimated_gpu_bytes,
        estimated_cpu_bytes=estimated_cpu_bytes,
        estimated_disk_bytes=estimated_disk_bytes,
        activation_bytes_per_sample=activation_bytes_per_sample,
        persistent_gpu_bytes=persistent_gpu_bytes,
        offload_directory=offload_directory,
        reason=reason,
    )
    return result


def _find_reason(
    architecture: str,
    activation_checkpointing: bool,
    micro_batch_size: int,
    batch_size: int,
    offload_storage: str,
) -> str:
    """Find a concise plan reason label from the selected methods."""
    parts: list[str] = []
    if offload_storage == "cpu":
        parts.append("cpu_activation_offload")
    elif offload_storage == "ssd":
        parts.append("ssd_activation_offload")
    if activation_checkpointing:
        parts.append("activation_checkpointing")
    if micro_batch_size < batch_size and architecture != "gan":
        parts.append("gradient_accumulation")
    if len(parts) == 0:
        parts.append("direct_gpu_fit")
    result = "_".join(parts)
    return result


def _candidate_micro_batches(batch_size: int) -> list[int]:
    """Return candidate micro-batch sizes from the batch size down to one."""
    result = list(range(batch_size, 0, -1))
    return result


def _per_device_batch_size(batch_size: int, gpu_count: int) -> int:
    """Return the estimated per-device batch size for data-parallel training."""
    result = max(1, int(math.ceil(float(batch_size) / float(max(1, gpu_count)))))
    return result


def _candidate_gpu_methods(architecture: str, batch_size: int) -> list[tuple[bool, int]]:
    """Return GPU-only memory reduction candidates in preference order."""
    candidates: list[tuple[bool, int]] = []
    if architecture == "ddpm":
        candidates = [(True, micro) for micro in _candidate_micro_batches(batch_size)]
    elif architecture in {"dit", "fm"}:
        candidates = [(False, micro) for micro in range(batch_size - 1, 0, -1)]
        candidates += [(True, micro) for micro in _candidate_micro_batches(batch_size)]
    return candidates


def _candidate_offload_methods(architecture: str, batch_size: int) -> list[tuple[bool, int]]:
    """Return activation offload candidates in preference order."""
    if architecture == "gan":
        result = [(False, batch_size)]
    else:
        result = [(False, micro) for micro in _candidate_micro_batches(batch_size)]
        result += [(True, micro) for micro in _candidate_micro_batches(batch_size)]
    return result


def _raise_memory_plan_error(
    architecture: str,
    mode: str,
    batch_size: int,
    capacity: MemoryCapacity,
    gpu_budget_bytes: int,
    estimated_gpu_bytes: int,
    cpu_budget_bytes: int,
    offload_cpu_bytes: int,
    disk_budget_bytes: int,
    offload_disk_bytes: int,
) -> typing.NoReturn:
    """Raise a descriptive error when no training memory plan fits."""
    message = (
        f"Training memory plan failed: architecture={architecture} mode={mode} batch_size={batch_size}\n"
        f"GPU: estimated={estimated_gpu_bytes} bytes, budget={gpu_budget_bytes} bytes, "
        f"total={capacity.gpu_total_bytes} bytes, available={capacity.gpu_available_bytes} bytes\n"
        f"CPU: offload need={offload_cpu_bytes} bytes, budget={cpu_budget_bytes} bytes, "
        f"total={capacity.cpu_total_bytes} bytes, available={capacity.cpu_available_bytes} bytes\n"
        f"SSD: offload need={offload_disk_bytes} bytes, budget={disk_budget_bytes} bytes, "
        f"free={capacity.disk_free_bytes} bytes\n"
        "Reduce the batch size, free memory, or switch to a more permissive offload mode."
    )
    raise RuntimeError(message)


def build_training_memory_plan(
    architecture: typing.Any,
    batch_size: int,
    device: typing.Union[torch.device, None],
    configurations: typing.Union[dict, list[dict], tuple[dict, ...], None] = None,
    models: typing.Union[list[torch.nn.Module], tuple[torch.nn.Module, ...], None] = None,
    gpu_count: int = 1,
    aggressive_acceleration: bool = True,
    mode: typing.Any = DEFAULT_OFFLOAD_MODE,
    capacity: typing.Union[MemoryCapacity, None] = None,
    safety_ratio: float = DEFAULT_SAFETY_RATIO,
    offload_directory: typing.Union[str, pathlib.Path, None] = None,
) -> MemoryPlan:
    """Select the lowest-cost training memory plan that fits the available memory.

    The planner tries the full GPU workload first.
    It then tries GPU-only activation checkpointing and gradient accumulation.
    It tries CPU activation offloading only when GPU-only plans do not fit.
    It tries SSD activation offloading only when CPU memory is also insufficient.

    Args:
        architecture (typing.Any): Model architecture name.
        batch_size (int): Effective batch size.
        device (typing.Union[torch.device, None]): Torch training device.
        configurations (typing.Union[dict, list[dict], tuple[dict, ...], None]): Model configuration.
        models (typing.Union[list[torch.nn.Module], tuple[torch.nn.Module, ...], None]): Models to inspect.
        gpu_count (int): Requested GPU count.
        aggressive_acceleration (bool): Whether automatic mixed precision is active.
        mode (typing.Any): Requested offloading mode in `auto`, `gpu`, `cpu`, or `ssd`.
        capacity (typing.Union[MemoryCapacity, None]): Optional injected capacity for tests.
        safety_ratio (float): Fraction reserved from each capacity value.
        offload_directory (typing.Union[str, pathlib.Path, None]): SSD offload location.

    Returns:
        MemoryPlan: Selected training memory plan.

    Raises:
        RuntimeError: If no allowed plan fits the available memory.
    """
    architecture = verify_architecture(architecture)
    mode = verify_offload_mode(mode)
    batch_size, gpu_count, safety_ratio = _validate_planner_arguments(batch_size, gpu_count, safety_ratio)
    normalized_configurations = _normalize_configurations(architecture, configurations)
    directory = None if offload_directory is None else str(offload_directory)
    if capacity is None:
        capacity = detect_memory_capacity(device, directory)

    gpu_budget = int(capacity.gpu_available_bytes * (1.0 - safety_ratio))
    cpu_budget = int(capacity.cpu_available_bytes * (1.0 - safety_ratio))
    disk_budget = int(capacity.disk_free_bytes * (1.0 - safety_ratio))
    per_sample = estimate_activation_bytes_per_sample(
        architecture,
        normalized_configurations,
        aggressive_acceleration=aggressive_acceleration,
        device=device,
    )
    persistent = estimate_persistent_bytes(architecture, models, normalized_configurations)
    device_batch_size = _per_device_batch_size(batch_size, gpu_count)
    full_activation = int(per_sample * device_batch_size)
    direct_peak = persistent + full_activation

    if device is None or device.type != "cuda":
        result = _build_plan(
            architecture=architecture,
            mode=mode,
            device=device,
            capacity=capacity,
            batch_size=batch_size,
            micro_batch_size=batch_size,
            gradient_accumulation_steps=1,
            activation_checkpointing=False,
            offload_storage="none",
            safety_ratio=safety_ratio,
            gpu_budget_bytes=0,
            cpu_budget_bytes=cpu_budget,
            disk_budget_bytes=disk_budget,
            estimated_gpu_bytes=direct_peak,
            estimated_cpu_bytes=0,
            estimated_disk_bytes=0,
            activation_bytes_per_sample=int(per_sample),
            persistent_gpu_bytes=persistent,
            offload_directory=directory,
            reason="no_cuda_device",
        )
        return result

    if direct_peak <= gpu_budget:
        result = _build_plan(
            architecture=architecture,
            mode=mode,
            device=device,
            capacity=capacity,
            batch_size=batch_size,
            micro_batch_size=batch_size,
            gradient_accumulation_steps=1,
            activation_checkpointing=False,
            offload_storage="none",
            safety_ratio=safety_ratio,
            gpu_budget_bytes=gpu_budget,
            cpu_budget_bytes=cpu_budget,
            disk_budget_bytes=disk_budget,
            estimated_gpu_bytes=int(direct_peak),
            estimated_cpu_bytes=0,
            estimated_disk_bytes=0,
            activation_bytes_per_sample=int(per_sample),
            persistent_gpu_bytes=persistent,
            offload_directory=directory,
            reason="direct_gpu_fit",
        )
        return result

    minimum_gpu_only_peak = direct_peak
    for checkpointing, micro_batch in _candidate_gpu_methods(architecture, batch_size):
        if not checkpointing and micro_batch == batch_size:
            continue
        factor = CHECKPOINT_ACTIVATION_FACTORS[architecture] if checkpointing else 1.0
        device_micro_batch = _per_device_batch_size(micro_batch, gpu_count)
        estimated_gpu = int(persistent + per_sample * device_micro_batch * factor)
        minimum_gpu_only_peak = min(minimum_gpu_only_peak, estimated_gpu)
        if estimated_gpu <= gpu_budget:
            steps = int(math.ceil(float(batch_size) / float(micro_batch)))
            reason = _find_reason(architecture, checkpointing, micro_batch, batch_size, "none")
            result = _build_plan(
                architecture=architecture,
                mode=mode,
                device=device,
                capacity=capacity,
                batch_size=batch_size,
                micro_batch_size=micro_batch,
                gradient_accumulation_steps=steps,
                activation_checkpointing=checkpointing,
                offload_storage="none",
                safety_ratio=safety_ratio,
                gpu_budget_bytes=gpu_budget,
                cpu_budget_bytes=cpu_budget,
                disk_budget_bytes=disk_budget,
                estimated_gpu_bytes=estimated_gpu,
                estimated_cpu_bytes=0,
                estimated_disk_bytes=0,
                activation_bytes_per_sample=int(per_sample),
                persistent_gpu_bytes=persistent,
                offload_directory=directory,
                reason=reason,
            )
            return result

    offload_methods = _candidate_offload_methods(architecture, batch_size)
    offload_factor = OFFLOAD_ACTIVATION_FACTORS[architecture]
    minimum_offload_gpu = persistent + int(offload_factor * per_sample)
    minimum_offload_cpu = int(per_sample) + DEFAULT_CPU_STAGING_BYTES
    minimum_offload_disk = int(per_sample * DEFAULT_SSD_ARCHIVE_FACTOR) + DEFAULT_CPU_STAGING_BYTES
    allow_cpu = mode in {"auto", "cpu", "ssd"}
    allow_ssd = mode in {"auto", "ssd"}

    if allow_cpu:
        for checkpointing, micro_batch in offload_methods:
            factor = offload_factor * (0.5 if checkpointing else 1.0)
            device_micro_batch = _per_device_batch_size(micro_batch, gpu_count)
            estimated_gpu = int(persistent + per_sample * device_micro_batch * factor)
            activation_bytes = int(per_sample * micro_batch)
            estimated_cpu = activation_bytes + DEFAULT_CPU_STAGING_BYTES
            minimum_offload_gpu = min(minimum_offload_gpu, estimated_gpu)
            minimum_offload_cpu = min(minimum_offload_cpu, estimated_cpu)
            if estimated_gpu > gpu_budget:
                continue
            if capacity.cpu_available_bytes <= 0 or estimated_cpu > cpu_budget:
                continue
            steps = int(math.ceil(float(batch_size) / float(micro_batch)))
            reason = _find_reason(architecture, checkpointing, micro_batch, batch_size, "cpu")
            result = _build_plan(
                architecture=architecture,
                mode=mode,
                device=device,
                capacity=capacity,
                batch_size=batch_size,
                micro_batch_size=micro_batch,
                gradient_accumulation_steps=steps,
                activation_checkpointing=checkpointing,
                offload_storage="cpu",
                safety_ratio=safety_ratio,
                gpu_budget_bytes=gpu_budget,
                cpu_budget_bytes=cpu_budget,
                disk_budget_bytes=disk_budget,
                estimated_gpu_bytes=estimated_gpu,
                estimated_cpu_bytes=estimated_cpu,
                estimated_disk_bytes=0,
                activation_bytes_per_sample=int(per_sample),
                persistent_gpu_bytes=persistent,
                offload_directory=directory,
                reason=reason,
            )
            return result

    if allow_ssd:
        for checkpointing, micro_batch in offload_methods:
            factor = offload_factor * (0.5 if checkpointing else 1.0)
            device_micro_batch = _per_device_batch_size(micro_batch, gpu_count)
            estimated_gpu = int(persistent + per_sample * device_micro_batch * factor)
            activation_bytes = int(per_sample * micro_batch)
            staging_bytes = int(
                min(activation_bytes, max(DEFAULT_CPU_STAGING_BYTES, DEFAULT_SSD_STAGING_FRACTION * activation_bytes))
            )
            estimated_cpu = staging_bytes + DEFAULT_CPU_STAGING_BYTES
            estimated_disk = int(activation_bytes * DEFAULT_SSD_ARCHIVE_FACTOR) + DEFAULT_CPU_STAGING_BYTES
            minimum_offload_gpu = min(minimum_offload_gpu, estimated_gpu)
            minimum_offload_cpu = min(minimum_offload_cpu, estimated_cpu)
            minimum_offload_disk = min(minimum_offload_disk, estimated_disk)
            if estimated_gpu > gpu_budget:
                continue
            if capacity.cpu_available_bytes > 0 and estimated_cpu > cpu_budget:
                continue
            if capacity.disk_free_bytes <= 0 or estimated_disk > disk_budget:
                continue
            steps = int(math.ceil(float(batch_size) / float(micro_batch)))
            reason = _find_reason(architecture, checkpointing, micro_batch, batch_size, "ssd")
            result = _build_plan(
                architecture=architecture,
                mode=mode,
                device=device,
                capacity=capacity,
                batch_size=batch_size,
                micro_batch_size=micro_batch,
                gradient_accumulation_steps=steps,
                activation_checkpointing=checkpointing,
                offload_storage="ssd",
                safety_ratio=safety_ratio,
                gpu_budget_bytes=gpu_budget,
                cpu_budget_bytes=cpu_budget,
                disk_budget_bytes=disk_budget,
                estimated_gpu_bytes=estimated_gpu,
                estimated_cpu_bytes=estimated_cpu,
                estimated_disk_bytes=estimated_disk,
                activation_bytes_per_sample=int(per_sample),
                persistent_gpu_bytes=persistent,
                offload_directory=directory,
                reason=reason,
            )
            return result

    _raise_memory_plan_error(
        architecture=architecture,
        mode=mode,
        batch_size=batch_size,
        capacity=capacity,
        gpu_budget_bytes=gpu_budget,
        estimated_gpu_bytes=min(minimum_gpu_only_peak, minimum_offload_gpu),
        cpu_budget_bytes=cpu_budget,
        offload_cpu_bytes=minimum_offload_cpu,
        disk_budget_bytes=disk_budget,
        offload_disk_bytes=minimum_offload_disk,
    )


def _format_mebibytes(value: typing.Any) -> str:
    """Format a byte count as mebibytes."""
    result = f"{float(value) / (1024.0 * 1024.0):.1f} MiB"
    return result


def format_memory_plan(plan: typing.Union[MemoryPlan, None]) -> str:
    """Format a training memory plan as a multi-line log message.

    Args:
        plan (typing.Union[MemoryPlan, None]): Training memory plan.

    Returns:
        str: Multi-line log message.
    """
    if plan is None:
        result = "Offload plan: not configured"
        return result

    lines = [
        f"Offload plan: mode={plan.requested_mode}  storage={plan.offload_storage}  reason={plan.reason}",
        (
            f"Estimated GPU peak: {_format_mebibytes(plan.estimated_gpu_bytes)} / "
            f"{_format_mebibytes(plan.gpu_budget_bytes)} budget  "
            f"(available {_format_mebibytes(plan.gpu_available_bytes)}, "
            f"total {_format_mebibytes(plan.gpu_total_bytes)}, reserve {plan.safety_ratio:.0%})"
        ),
        (
            f"Estimated CPU offload: {_format_mebibytes(plan.estimated_cpu_bytes)} / "
            f"{_format_mebibytes(plan.cpu_budget_bytes)} budget  "
            f"(available {_format_mebibytes(plan.cpu_available_bytes)}, "
            f"total {_format_mebibytes(plan.cpu_total_bytes)})"
        ),
        (
            f"Estimated SSD offload: {_format_mebibytes(plan.estimated_disk_bytes)} / "
            f"{_format_mebibytes(plan.disk_budget_bytes)} budget  "
            f"(free {_format_mebibytes(plan.disk_free_bytes)}, "
            f"total {_format_mebibytes(plan.disk_total_bytes)})"
        ),
        (
            f"Micro-batch: {plan.micro_batch_size}  Gradient accumulation steps: "
            f"{plan.gradient_accumulation_steps}  Activation checkpointing: "
            f"{plan.activation_checkpointing}"
        ),
    ]
    result = "\n".join(lines)
    return result


class TrainingTimeEstimate:
    """Estimated training time measured from a short synthetic probe.

    Attributes:
        estimated_seconds (typing.Union[float, None]): Estimated total training seconds, or None when unavailable.
        micro_step_seconds (typing.Union[float, None]): Measured micro-batch step seconds, or None.
        optimizer_step_seconds (typing.Union[float, None]): Estimated seconds per optimizer step, or None.
        optimizer_step_count (int): Planned number of optimizer steps or GAN training batches.
        accumulation_steps (int): Gradient accumulation steps used by the estimate.
        overhead_factor (float): Multiplier for validation, checkpoint, and logging overhead.
        source (str): Estimate source label.
        message (str): Estimate status or failure message.
    """

    def __init__(
        self,
        estimated_seconds: typing.Union[float, None] = None,
        micro_step_seconds: typing.Union[float, None] = None,
        optimizer_step_seconds: typing.Union[float, None] = None,
        optimizer_step_count: int = 0,
        accumulation_steps: int = 1,
        overhead_factor: float = DEFAULT_TIME_OVERHEAD_FACTOR,
        source: str = "unavailable",
        message: str = "",
    ) -> None:
        """Initialize the training time estimate.

        Args:
            estimated_seconds (typing.Union[float, None]): Estimated total training seconds, or None.
            micro_step_seconds (typing.Union[float, None]): Measured micro-batch step seconds, or None.
            optimizer_step_seconds (typing.Union[float, None]): Estimated seconds per optimizer step, or None.
            optimizer_step_count (int): Planned number of optimizer steps or GAN training batches.
            accumulation_steps (int): Gradient accumulation steps used by the estimate.
            overhead_factor (float): Multiplier for validation, checkpoint, and logging overhead.
            source (str): Estimate source label.
            message (str): Estimate status or failure message.
        """
        self.estimated_seconds = None if estimated_seconds is None else max(0.0, float(estimated_seconds))
        self.micro_step_seconds = None if micro_step_seconds is None else max(0.0, float(micro_step_seconds))
        self.optimizer_step_seconds = (
            None if optimizer_step_seconds is None else max(0.0, float(optimizer_step_seconds))
        )
        self.optimizer_step_count = max(0, int(optimizer_step_count))
        self.accumulation_steps = max(1, int(accumulation_steps))
        self.overhead_factor = max(1.0, float(overhead_factor))
        self.source = str(source)
        self.message = str(message)


def format_duration(seconds: typing.Union[float, int, None]) -> str:
    """Format a duration in seconds as a compact human-readable text.

    Args:
        seconds (typing.Union[float, int, None]): Duration in seconds.

    Returns:
        str: Human-readable duration text.
    """
    if seconds is None:
        result = "unknown"
        return result

    value = max(0.0, float(seconds))
    if value < 60.0:
        result = f"{value:.2f} s"
    elif value < 3600.0:
        minutes = int(value // 60.0)
        remainder = value - float(minutes * 60)
        result = f"{minutes} m {remainder:04.1f} s"
    else:
        hours = int(value // 3600.0)
        remainder = value - float(hours * 3600)
        minutes = int(remainder // 60.0)
        remainder = remainder - float(minutes * 60)
        result = f"{hours} h {minutes:02d} m {remainder:04.1f} s"
    return result


def _format_time_estimate(estimate: typing.Union[TrainingTimeEstimate, None]) -> list[str]:
    """Format training time estimate lines for logs."""
    if estimate is None:
        result = ["Estimated training time: not available (no time estimate was made)"]
        return result

    if estimate.estimated_seconds is None:
        result = [f"Estimated training time: not available ({estimate.message})"]
        return result

    step_seconds = estimate.optimizer_step_seconds or 0.0
    lines = [
        (
            f"Estimated training time: {format_duration(estimate.estimated_seconds)} "
            f"({estimate.estimated_seconds:.2f} s, optimizer steps: {estimate.optimizer_step_count}, "
            f"per optimizer step: {step_seconds:.4f} s, overhead factor: {estimate.overhead_factor:.2f})"
        ),
        f"Training time estimate source: {estimate.source}",
    ]
    if estimate.message:
        lines.append(f"Training time estimate note: {estimate.message}")
    return lines


def format_training_forecast(
    plan: typing.Union[MemoryPlan, None],
    time_estimate: typing.Union[TrainingTimeEstimate, None] = None,
) -> str:
    """Format the pre-training memory and time forecast as a multi-line log message.

    Args:
        plan (typing.Union[MemoryPlan, None]): Training memory plan.
        time_estimate (typing.Union[TrainingTimeEstimate, None]): Training time estimate.

    Returns:
        str: Multi-line forecast log message.
    """
    if plan is None:
        lines = ["Training forecast (before training):", "Offload plan: not configured"]
        lines.extend(_format_time_estimate(time_estimate))
        result = "\n".join(lines)
        return result

    lines = [
        "Training forecast (before training):",
        (
            f"Offloading mode: {plan.requested_mode}  Selected activation storage: {plan.offload_storage}  "
            f"Reason: {plan.reason}"
        ),
        (
            f"Estimated peak GPU memory usage: {_format_mebibytes(plan.estimated_gpu_bytes)} "
            f"(budget {_format_mebibytes(plan.gpu_budget_bytes)}, "
            f"available {_format_mebibytes(plan.gpu_available_bytes)}, "
            f"total {_format_mebibytes(plan.gpu_total_bytes)})"
        ),
        (
            f"Estimated peak CPU offload memory usage: {_format_mebibytes(plan.estimated_cpu_bytes)} "
            f"(budget {_format_mebibytes(plan.cpu_budget_bytes)}, "
            f"available {_format_mebibytes(plan.cpu_available_bytes)}, "
            f"total {_format_mebibytes(plan.cpu_total_bytes)})"
        ),
        (
            f"Estimated peak SSD offload storage usage: {_format_mebibytes(plan.estimated_disk_bytes)} "
            f"(budget {_format_mebibytes(plan.disk_budget_bytes)}, "
            f"free {_format_mebibytes(plan.disk_free_bytes)}, "
            f"total {_format_mebibytes(plan.disk_total_bytes)})"
        ),
        (
            f"Batch size: {plan.batch_size}  Micro-batch size: {plan.micro_batch_size}  "
            f"Gradient accumulation steps: {plan.gradient_accumulation_steps}  "
            f"Activation checkpointing: {plan.activation_checkpointing}"
        ),
    ]
    lines.extend(_format_time_estimate(time_estimate))
    result = "\n".join(lines)
    return result


def build_training_forecast_report(
    plan: typing.Union[MemoryPlan, None],
    time_estimate: typing.Union[TrainingTimeEstimate, None] = None,
) -> dict:
    """Build a JSON-serializable pre-training forecast report.

    Args:
        plan (typing.Union[MemoryPlan, None]): Training memory plan.
        time_estimate (typing.Union[TrainingTimeEstimate, None]): Training time estimate.

    Returns:
        dict: Forecast report dictionary.
    """
    report: dict[str, typing.Any] = {
        "schema_version": 1,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    if plan is not None:
        report.update(
            {
                "offloading_mode": plan.requested_mode,
                "offload_storage": plan.offload_storage,
                "reason": plan.reason,
                "activation_checkpointing": plan.activation_checkpointing,
                "batch_size": plan.batch_size,
                "micro_batch_size": plan.micro_batch_size,
                "gradient_accumulation_steps": plan.gradient_accumulation_steps,
                "estimated_peak_gpu_bytes": plan.estimated_gpu_bytes,
                "estimated_peak_gpu_mib": round(plan.estimated_gpu_bytes / (1024.0 * 1024.0), 3),
                "gpu_budget_bytes": plan.gpu_budget_bytes,
                "gpu_available_bytes": plan.gpu_available_bytes,
                "gpu_total_bytes": plan.gpu_total_bytes,
                "estimated_peak_cpu_bytes": plan.estimated_cpu_bytes,
                "estimated_peak_cpu_mib": round(plan.estimated_cpu_bytes / (1024.0 * 1024.0), 3),
                "cpu_budget_bytes": plan.cpu_budget_bytes,
                "cpu_available_bytes": plan.cpu_available_bytes,
                "cpu_total_bytes": plan.cpu_total_bytes,
                "estimated_peak_ssd_bytes": plan.estimated_disk_bytes,
                "estimated_peak_ssd_mib": round(plan.estimated_disk_bytes / (1024.0 * 1024.0), 3),
                "ssd_budget_bytes": plan.disk_budget_bytes,
                "ssd_free_bytes": plan.disk_free_bytes,
                "ssd_total_bytes": plan.disk_total_bytes,
                "safety_ratio": plan.safety_ratio,
            }
        )
    else:
        report.update(
            {
                "offloading_mode": None,
                "offload_storage": None,
                "reason": "not_configured",
                "activation_checkpointing": False,
                "batch_size": None,
                "micro_batch_size": None,
                "gradient_accumulation_steps": None,
                "estimated_peak_gpu_bytes": None,
                "estimated_peak_gpu_mib": None,
                "gpu_budget_bytes": None,
                "gpu_available_bytes": None,
                "gpu_total_bytes": None,
                "estimated_peak_cpu_bytes": None,
                "estimated_peak_cpu_mib": None,
                "cpu_budget_bytes": None,
                "cpu_available_bytes": None,
                "cpu_total_bytes": None,
                "estimated_peak_ssd_bytes": None,
                "estimated_peak_ssd_mib": None,
                "ssd_budget_bytes": None,
                "ssd_free_bytes": None,
                "ssd_total_bytes": None,
                "safety_ratio": None,
            }
        )

    if time_estimate is not None:
        report.update(
            {
                "estimated_training_seconds": time_estimate.estimated_seconds,
                "estimated_training_time": format_duration(time_estimate.estimated_seconds),
                "micro_step_seconds": time_estimate.micro_step_seconds,
                "optimizer_step_seconds": time_estimate.optimizer_step_seconds,
                "optimizer_step_count": time_estimate.optimizer_step_count,
                "time_accumulation_steps": time_estimate.accumulation_steps,
                "time_overhead_factor": time_estimate.overhead_factor,
                "time_estimate_source": time_estimate.source,
                "time_estimate_message": time_estimate.message,
            }
        )
    else:
        report.update(
            {
                "estimated_training_seconds": None,
                "estimated_training_time": "unknown",
                "micro_step_seconds": None,
                "optimizer_step_seconds": None,
                "optimizer_step_count": None,
                "time_accumulation_steps": None,
                "time_overhead_factor": None,
                "time_estimate_source": None,
                "time_estimate_message": None,
            }
        )
    return report


def save_training_forecast(
    location: typing.Union[str, pathlib.Path],
    plan: typing.Union[MemoryPlan, None],
    time_estimate: typing.Union[TrainingTimeEstimate, None] = None,
) -> str:
    """Save the pre-training forecast report as a JSON file.

    Args:
        location (typing.Union[str, pathlib.Path]): Report file location.
        plan (typing.Union[MemoryPlan, None]): Training memory plan.
        time_estimate (typing.Union[TrainingTimeEstimate, None]): Training time estimate.

    Returns:
        str: Saved report path.
    """
    path = pathlib.Path(str(location))
    path.parent.mkdir(parents=True, exist_ok=True)
    report = build_training_forecast_report(plan, time_estimate)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return str(path)


def _snapshot_rng_state() -> dict:
    """Capture Python, NumPy, and Torch random number generator states."""
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    result = {
        "python": random.getstate(),
        "numpy": numpy.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": cuda_state,
    }
    return result


def _restore_rng_state(state: dict) -> None:
    """Restore Python, NumPy, and Torch random number generator states."""
    random.setstate(state["python"])
    numpy.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    cuda_state = state.get("cuda", [])
    if torch.cuda.is_available() and len(cuda_state) > 0:
        torch.cuda.set_rng_state_all(cuda_state)


def _snapshot_model_state(model: torch.nn.Module) -> dict:
    """Copy a model state dictionary to CPU memory for probe restoration."""
    result: dict[str, typing.Any] = {}
    for key, value in model.state_dict().items():
        if isinstance(value, torch.Tensor):
            result[key] = value.detach().cpu().clone()
        else:
            result[key] = value
    return result


def _restore_model_state(model: torch.nn.Module, state: dict) -> None:
    """Restore a model state dictionary from CPU copies."""
    model.load_state_dict(state)


def _synchronize_device(device: typing.Union[torch.device, None]) -> None:
    """Synchronize a CUDA device before or after a timing probe."""
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _measure_seconds(function: typing.Callable[[], typing.Any], device: typing.Union[torch.device, None]) -> float:
    """Measure a function call in seconds with CUDA synchronization."""
    _synchronize_device(device)
    started = time.perf_counter()
    function()
    _synchronize_device(device)
    result = time.perf_counter() - started
    return result


def _probe_diffusion_time(
    architecture: str,
    plan: MemoryPlan,
    modeler: typing.Any,
    batch_size: int,
    image_channel_count: int,
    image_resolution: int,
    optimizer_step_count: int,
) -> tuple[float, float, int, str]:
    """Probe one micro-batch training step for DDPM, DiT, or FM."""
    device = getattr(modeler, "device", None)
    micro_batch_size = min(max(1, int(plan.micro_batch_size)), batch_size)
    clean_images = torch.randn(
        micro_batch_size,
        int(image_channel_count),
        int(image_resolution),
        int(image_resolution),
        device=device,
    )

    def run_probe() -> None:
        """Run one micro-batch training call."""
        modeler.clear_grads()
        modeler.train(clean_images)

    run_probe()
    micro_step_seconds = _measure_seconds(run_probe, device)
    accumulation_steps = max(1, int(plan.gradient_accumulation_steps))
    optimizer_step_seconds = micro_step_seconds * float(accumulation_steps)
    total_seconds = optimizer_step_seconds * float(optimizer_step_count) * DEFAULT_TIME_OVERHEAD_FACTOR
    message = "Measured one synthetic micro-batch with the selected plan and scaled by accumulation steps."
    del architecture
    return total_seconds, micro_step_seconds, accumulation_steps, message


def _probe_gan_time(
    plan: MemoryPlan,
    modelers: list[typing.Any],
    batch_size: int,
    image_channel_count: int,
    image_resolution: int,
    optimizer_step_count: int,
    algorithm_name: str,
    real_label: float,
    fake_label: float,
) -> tuple[float, float, int, str]:
    """Probe one synthetic GAN training batch for discriminator and generator time."""
    discriminator = modelers[0]
    generator = modelers[1]
    device = getattr(discriminator, "device", None)
    micro_batch_size = max(1, min(int(plan.micro_batch_size), batch_size))
    real_data = torch.randn(
        micro_batch_size,
        int(image_channel_count),
        int(image_resolution),
        int(image_resolution),
        device=device,
    )
    fake_data = torch.randn_like(real_data)
    fake_noises = generator.gen_noises(micro_batch_size)
    algorithm = str(algorithm_name).lower()
    uses_fair_training = "fair" in algorithm

    if uses_fair_training:

        def run_discriminator() -> None:
            """Run one fair discriminator training call."""
            discriminator.clear_grads()
            discriminator.train_fair(generator.model, real_data, real_label, fake_noises, fake_label)

        def run_generator() -> None:
            """Run one fair generator training call."""
            generator.clear_grads()
            generator.train_fair(discriminator.model, real_data, fake_label, fake_noises, real_label)

        run_discriminator()
        discriminator.clear_grads()
        run_generator()
        generator.clear_grads()
        discriminator_seconds = _measure_seconds(run_discriminator, device)
        discriminator.clear_grads()
        generator_seconds = _measure_seconds(run_generator, device)
        batch_seconds = discriminator_seconds + generator_seconds
    else:

        def run_discriminator_real() -> None:
            """Run one real discriminator training call."""
            discriminator.clear_grads()
            discriminator.train(real_data, real_label)

        def run_discriminator_fake() -> None:
            """Run one fake discriminator training call."""
            discriminator.clear_grads()
            discriminator.train(fake_data, fake_label)

        def run_generator_test() -> None:
            """Run one generator inference call used to build fake discriminator data."""
            generator.test(fake_noises)

        def run_generator() -> None:
            """Run one generator training call."""
            generator.clear_grads()
            generator.train(discriminator.model, fake_noises, real_label)

        run_discriminator_real()
        discriminator.clear_grads()
        run_discriminator_fake()
        discriminator.clear_grads()
        run_generator_test()
        run_generator()
        generator.clear_grads()
        discriminator.clear_grads()
        real_seconds = _measure_seconds(run_discriminator_real, device)
        discriminator.clear_grads()
        fake_seconds = _measure_seconds(run_discriminator_fake, device)
        discriminator.clear_grads()
        test_seconds = _measure_seconds(run_generator_test, device)
        generator_seconds = _measure_seconds(run_generator, device)
        batch_seconds = real_seconds + fake_seconds + test_seconds + generator_seconds

    total_seconds = batch_seconds * float(optimizer_step_count) * DEFAULT_TIME_OVERHEAD_FACTOR
    message = "Measured one synthetic GAN batch with the selected plan."
    return total_seconds, batch_seconds, 1, message


def estimate_training_time(
    architecture: typing.Any,
    plan: typing.Union[MemoryPlan, None],
    modelers: typing.Union[list[typing.Any], tuple[typing.Any, ...], None],
    batch_size: int,
    image_channel_count: int,
    image_resolution: int,
    training_batch_count: int,
    iter_count: int = 1,
    epoch_count: int = 1,
    algorithm_name: str = "",
    real_label: float = 1.0,
    fake_label: float = 0.0,
    overhead_factor: float = DEFAULT_TIME_OVERHEAD_FACTOR,
) -> TrainingTimeEstimate:
    """Estimate total training time by probing one synthetic step with the selected plan.

    The probe saves and restores model states, BatchNorm buffers, and random number generator states.
    The probe does not run an optimizer step, so optimizer states remain unchanged.

    Args:
        architecture (typing.Any): Model architecture name.
        plan (typing.Union[MemoryPlan, None]): Training memory plan.
        modelers (typing.Union[list[typing.Any], tuple[typing.Any, ...], None]): Modeler objects.
        batch_size (int): Configured effective batch size.
        image_channel_count (int): Input image channel count.
        image_resolution (int): Input image resolution.
        training_batch_count (int): Training batches per epoch.
        iter_count (int): Number of iterations.
        epoch_count (int): Number of epochs per iteration.
        algorithm_name (str): GAN algorithm name.
        real_label (float): GAN real label value.
        fake_label (float): GAN fake label value.
        overhead_factor (float): Multiplier for validation, checkpoint, and logging overhead.

    Returns:
        TrainingTimeEstimate: Estimated training time and probe details.
    """
    architecture = verify_architecture(architecture)
    batch_size = max(1, int(batch_size))
    training_batch_count = max(0, int(training_batch_count))
    iter_count = max(0, int(iter_count))
    epoch_count = max(0, int(epoch_count))
    optimizer_step_count = training_batch_count * iter_count * epoch_count
    modeler_list = [modeler for modeler in (modelers or []) if modeler is not None]

    if plan is None or len(modeler_list) == 0:
        result = TrainingTimeEstimate(
            optimizer_step_count=optimizer_step_count,
            overhead_factor=overhead_factor,
            source="unavailable",
            message="The memory plan or modeler is missing.",
        )
        return result

    if optimizer_step_count == 0:
        result = TrainingTimeEstimate(
            estimated_seconds=0.0,
            micro_step_seconds=0.0,
            optimizer_step_seconds=0.0,
            optimizer_step_count=0,
            accumulation_steps=max(1, int(plan.gradient_accumulation_steps)),
            overhead_factor=overhead_factor,
            source="no_steps",
            message="No training batches are scheduled.",
        )
        return result

    if architecture == "gan" and len(modeler_list) < 2:
        result = TrainingTimeEstimate(
            optimizer_step_count=optimizer_step_count,
            overhead_factor=overhead_factor,
            source="unavailable",
            message="The GAN time probe needs both modelers.",
        )
        return result

    models: list[torch.nn.Module] = []
    for modeler in modeler_list:
        model = getattr(modeler, "model", None)
        if isinstance(model, torch.nn.Module):
            models.append(model)
    rng_state = _snapshot_rng_state()
    model_states = [(model, _snapshot_model_state(model), bool(model.training)) for model in models]
    saved_overhead = min(max(float(overhead_factor), 1.0), 1000.0)

    try:
        for model in models:
            model.train(True)
        if architecture == "gan":
            total_seconds, step_seconds, accumulation_steps, message = _probe_gan_time(
                plan=plan,
                modelers=modeler_list,
                batch_size=batch_size,
                image_channel_count=int(image_channel_count),
                image_resolution=int(image_resolution),
                optimizer_step_count=optimizer_step_count,
                algorithm_name=algorithm_name,
                real_label=float(real_label),
                fake_label=float(fake_label),
            )
        else:
            total_seconds, step_seconds, accumulation_steps, message = _probe_diffusion_time(
                architecture=architecture,
                plan=plan,
                modeler=modeler_list[0],
                batch_size=batch_size,
                image_channel_count=int(image_channel_count),
                image_resolution=int(image_resolution),
                optimizer_step_count=optimizer_step_count,
            )
        total_seconds = total_seconds * saved_overhead / DEFAULT_TIME_OVERHEAD_FACTOR
        result = TrainingTimeEstimate(
            estimated_seconds=total_seconds,
            micro_step_seconds=step_seconds,
            optimizer_step_seconds=step_seconds * float(accumulation_steps),
            optimizer_step_count=optimizer_step_count,
            accumulation_steps=accumulation_steps,
            overhead_factor=saved_overhead,
            source="micro_batch_probe",
            message=message,
        )
    except Exception as error:
        result = TrainingTimeEstimate(
            optimizer_step_count=optimizer_step_count,
            overhead_factor=saved_overhead,
            source="unavailable",
            message=f"Probe failed: {type(error).__name__}: {error}",
        )
    finally:
        for model in models:
            model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for model, state, training in model_states:
            model.load_state_dict(state)
            model.train(training)
        for modeler in modeler_list:
            clear_grads = getattr(modeler, "clear_grads", None)
            if callable(clear_grads):
                try:
                    clear_grads()
                except Exception:
                    pass
        _restore_rng_state(rng_state)

    return result


class _OffloadedTensor:
    """Internal record for a saved tensor moved out of GPU memory.

    Attributes:
        storage (str): Offload destination in `cpu` or `ssd`.
        payload (typing.Any): Host tensor for CPU offload or file path for SSD offload.
        device (torch.device): Original tensor device.
        size_bytes (int): Tensor storage size in bytes.
    """

    __slots__ = ("storage", "payload", "device", "size_bytes")

    def __init__(self, storage: str, payload: typing.Any, device: torch.device, size_bytes: int) -> None:
        """Initialize the offloaded tensor record.

        Args:
            storage (str): Offload destination in `cpu` or `ssd`.
            payload (typing.Any): Host tensor or file path.
            device (torch.device): Original tensor device.
            size_bytes (int): Tensor storage size in bytes.
        """
        self.storage = storage
        self.payload = payload
        self.device = device
        self.size_bytes = int(size_bytes)


class ActivationOffloadContext:
    """Context manager that offloads saved CUDA tensors during forward and backward.

    Attributes:
        storage (str): Offload destination in `cpu` or `ssd`.
        directory (typing.Union[str, None]): Base directory for SSD offload files.
        threshold_bytes (int): Minimum tensor size in bytes for offloading.
        pin_memory (bool): Whether CPU offload uses pinned host memory when available.
        offloaded_bytes (int): Total bytes packed for offloading.
        peak_offloaded_bytes (int): Peak bytes held in offloaded storage.
    """

    def __init__(
        self,
        storage: str,
        directory: typing.Union[str, pathlib.Path, None] = None,
        threshold_bytes: int = DEFAULT_OFFLOAD_THRESHOLD_BYTES,
        pin_memory: bool = False,
    ) -> None:
        """Initialize the activation offload context.

        Args:
            storage (str): Offload destination in `cpu` or `ssd`.
            directory (typing.Union[str, pathlib.Path, None]): Base directory for SSD offload files.
            threshold_bytes (int): Minimum tensor size in bytes for offloading.
            pin_memory (bool): Whether CPU offload tries pinned host memory.

        Raises:
            ValueError: If the storage name is not `cpu` or `ssd`.
        """
        storage = str(storage).strip().lower()
        if storage not in {"cpu", "ssd"}:
            raise ValueError(f"storage must be cpu or ssd; got {storage!r}")
        self.storage = storage
        self.directory = None if directory is None else str(directory)
        self.threshold_bytes = max(0, int(threshold_bytes))
        self.pin_memory = bool(pin_memory)
        self.offloaded_bytes = 0
        self.peak_offloaded_bytes = 0
        self._live_bytes = 0
        self._hooks: typing.Any = None
        self._temporary_directory: typing.Union[str, None] = None
        self._tensor_counter = 0

    def _pack(self, tensor: torch.Tensor) -> typing.Any:
        """Copy a saved CUDA tensor to CPU memory or an SSD file."""
        size_bytes = tensor.numel() * tensor.element_size()
        if not tensor.is_cuda or size_bytes < self.threshold_bytes:
            return tensor

        if self.storage == "ssd":
            assert self._temporary_directory is not None
            host_tensor = tensor.detach().to(device="cpu", copy=True)
            self._tensor_counter += 1
            path = os.path.join(self._temporary_directory, f"tensor-{self._tensor_counter:08d}.pt")
            torch.save(host_tensor, path)
            del host_tensor
            payload: typing.Any = path
        else:
            payload = tensor.detach().to(device="cpu", copy=True)
            if self.pin_memory:
                try:
                    pinned = torch.empty_like(payload, pin_memory=True)
                    pinned.copy_(payload, non_blocking=False)
                    payload = pinned
                except RuntimeError:
                    pass

        record = _OffloadedTensor(self.storage, payload, tensor.device, size_bytes)
        self.offloaded_bytes += size_bytes
        self._live_bytes += size_bytes
        self.peak_offloaded_bytes = max(self.peak_offloaded_bytes, self._live_bytes)
        return record

    def _unpack(self, packed: typing.Any) -> typing.Any:
        """Restore an offloaded tensor to its original CUDA device."""
        if not isinstance(packed, _OffloadedTensor):
            return packed

        if packed.storage == "ssd":
            host_tensor = torch.load(packed.payload, map_location="cpu", weights_only=True)
            try:
                os.remove(packed.payload)
            except OSError:
                pass
        else:
            host_tensor = packed.payload
        result = host_tensor.to(device=packed.device, non_blocking=False)
        self._live_bytes = max(0, self._live_bytes - packed.size_bytes)
        return result

    def __enter__(self) -> "ActivationOffloadContext":
        """Enter the saved tensor hook context and prepare SSD storage when needed."""
        if self.storage == "ssd":
            base_directory = self.directory
            if base_directory is not None:
                pathlib.Path(base_directory).mkdir(parents=True, exist_ok=True)
            self._temporary_directory = tempfile.mkdtemp(prefix="aid-in-offload-", dir=base_directory)
        self._hooks = saved_tensors_hooks(self._pack, self._unpack)
        self._hooks.__enter__()
        return self

    def __exit__(self, exception_type: typing.Any, exception: typing.Any, traceback: typing.Any) -> None:
        """Exit the saved tensor hook context and remove temporary SSD files."""
        try:
            if self._hooks is not None:
                self._hooks.__exit__(exception_type, exception, traceback)
                self._hooks = None
        finally:
            if self._temporary_directory is not None:
                shutil.rmtree(self._temporary_directory, ignore_errors=True)
                self._temporary_directory = None


def create_activation_offload_context(
    plan: typing.Union[MemoryPlan, None],
) -> typing.Any:
    """Create an activation offload context for a training memory plan.

    Args:
        plan (typing.Union[MemoryPlan, None]): Training memory plan, or None.

    Returns:
        typing.Any: Activation offload context or a null context.
    """
    if plan is None or plan.offload_storage not in {"cpu", "ssd"}:
        result: typing.Any = contextlib.nullcontext()
    else:
        result = ActivationOffloadContext(
            storage=plan.offload_storage,
            directory=plan.offload_directory,
            threshold_bytes=DEFAULT_OFFLOAD_THRESHOLD_BYTES,
            pin_memory=False,
        )
    return result


def set_activation_checkpointing(model: typing.Any, enabled: bool) -> None:
    """Set the activation checkpointing switch on a model when it supports the switch.

    Args:
        model (typing.Any): Torch module, possibly wrapped by DataParallel.
        enabled (bool): Whether to enable activation checkpointing.
    """
    target = model
    if target is not None and hasattr(target, "module"):
        module = getattr(target, "module")
        if isinstance(module, torch.nn.Module) and hasattr(module, "set_activation_checkpointing"):
            target = module
    setter = getattr(target, "set_activation_checkpointing", None)
    if callable(setter):
        setter(bool(enabled))
