"""Acceleration mode helpers.

Control the trade-off between training speed and exact reproducibility.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import contextlib
import os
import typing

import torch

DEFAULT_AGGRESSIVE_ACCELERATION = True
"""Default aggressive acceleration switch."""

_CUBLAS_WORKSPACE_CONFIG_KEY = "CUBLAS_WORKSPACE_CONFIG"
"""Environment variable key for deterministic cuBLAS workspace configuration."""
_CUBLAS_WORKSPACE_CONFIG_VALUE = ":4096:8"
"""Environment variable value for deterministic cuBLAS workspace configuration."""


def verify_acceleration(aggressive_acceleration: typing.Any) -> bool:
    """Verify an aggressive acceleration switch and return its boolean form.

    Args:
        aggressive_acceleration (typing.Any): Aggressive acceleration switch.

    Returns:
        bool: Verified aggressive acceleration switch.
    """
    result = bool(aggressive_acceleration)
    return result


def configure_torch(aggressive_acceleration: typing.Any) -> bool:
    """Configure the global PyTorch acceleration settings.

    The aggressive acceleration enables cuDNN benchmarking, TF32, and non-deterministic kernels.
    The reproducible mode enables deterministic algorithms and disables TF32.

    Args:
        aggressive_acceleration (typing.Any): Aggressive acceleration switch.

    Returns:
        bool: Verified aggressive acceleration switch.
    """
    result = verify_acceleration(aggressive_acceleration)

    if result:
        os.environ.pop(_CUBLAS_WORKSPACE_CONFIG_KEY, None)
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        os.environ[_CUBLAS_WORKSPACE_CONFIG_KEY] = _CUBLAS_WORKSPACE_CONFIG_VALUE
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    return result


def find_amp_dtype(aggressive_acceleration: typing.Any, device: typing.Any) -> typing.Any:
    """Find the automatic mixed precision data type for the given arguments.

    Automatic mixed precision uses bfloat16 only with aggressive acceleration on a CUDA device
    that supports bfloat16.

    Args:
        aggressive_acceleration (typing.Any): Aggressive acceleration switch.
        device (typing.Any): PyTorch device.

    Returns:
        typing.Any: PyTorch data type, or None when automatic mixed precision is disabled.
    """
    result = None
    aggressive = verify_acceleration(aggressive_acceleration)

    if aggressive and device is not None and device.type == "cuda" and torch.cuda.is_bf16_supported():
        result = torch.bfloat16

    return result


def create_autocast_context(amp_dtype: typing.Any) -> typing.Any:
    """Create an automatic mixed precision context for the given data type.

    Args:
        amp_dtype (typing.Any): PyTorch data type, or None.

    Returns:
        typing.Any: Torch autocast context or a null context.
    """
    if amp_dtype is None:
        result: typing.Any = contextlib.nullcontext()
    else:
        result = torch.amp.autocast("cuda", dtype=amp_dtype)

    return result
