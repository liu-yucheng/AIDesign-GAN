"""Acceleration mode helpers.

Controls the trade-off between training speed and exact reproducibility.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import contextlib
import os
import typing

import torch

_autocast = torch.amp.autocast
_cuda = torch.cuda
_cudnn = torch.backends.cudnn
_matmul = torch.backends.cuda.matmul
_nullcontext = contextlib.nullcontext
_set_float32_matmul_precision = torch.set_float32_matmul_precision
_use_deterministic_algorithms = torch.use_deterministic_algorithms

DEFAULT_AGGRESSIVE_ACCELERATION = True
"""Default aggressive acceleration switch."""

_CUBLAS_WORKSPACE_CONFIG_KEY = "CUBLAS_WORKSPACE_CONFIG"
_CUBLAS_WORKSPACE_CONFIG_VALUE = ":4096:8"


def verify_acceleration(aggressive_acceleration):
    """Verifies an aggressive acceleration switch and returns its boolean form.

    Args:
        aggressive_acceleration: an aggressive acceleration switch

    Returns:
        result: the verified aggressive acceleration switch
    """
    result = bool(aggressive_acceleration)
    return result


def configure_torch(aggressive_acceleration):
    """Configures the PyTorch global acceleration settings.

    The aggressive acceleration enables cuDNN benchmarking, TF32, and non-deterministic kernels.
    The reproducible mode enables deterministic algorithms and disables TF32.

    Args:
        aggressive_acceleration: an aggressive acceleration switch

    Returns:
        result: the verified aggressive acceleration switch
    """
    result = verify_acceleration(aggressive_acceleration)

    if result:
        os.environ.pop(_CUBLAS_WORKSPACE_CONFIG_KEY, None)

        _use_deterministic_algorithms(False)
        _cudnn.benchmark = True
        _cudnn.deterministic = False
        _cudnn.allow_tf32 = True
        _matmul.allow_tf32 = True
        _set_float32_matmul_precision("high")
    else:  # elif not result:
        os.environ[_CUBLAS_WORKSPACE_CONFIG_KEY] = _CUBLAS_WORKSPACE_CONFIG_VALUE

        _use_deterministic_algorithms(True)
        _cudnn.benchmark = False
        _cudnn.deterministic = True
        _cudnn.allow_tf32 = False
        _matmul.allow_tf32 = False
        _set_float32_matmul_precision("highest")
    # end if

    return result


def find_amp_dtype(aggressive_acceleration, device):
    """Finds the automatic mixed precision data type for the given arguments.

    Automatic mixed precision uses bfloat16 only with aggressive acceleration on a CUDA device
    that supports bfloat16.

    Args:
        aggressive_acceleration: an aggressive acceleration switch
        device: a PyTorch device

    Returns:
        result: a PyTorch dtype or None when automatic mixed precision is disabled
    """
    result = None
    aggressive = verify_acceleration(aggressive_acceleration)

    if aggressive and device is not None and device.type == "cuda" and _cuda.is_bf16_supported():
        result = torch.bfloat16
    # end if

    return result


def create_autocast_context(amp_dtype):
    """Creates an automatic mixed precision context for the given data type.

    Args:
        amp_dtype: a PyTorch dtype or None

    Returns:
        result: a torch.autocast context or a null context
    """
    if amp_dtype is None:
        result: typing.Any = _nullcontext()
    else:
        result = _autocast("cuda", dtype=amp_dtype)
    # end if

    return result
