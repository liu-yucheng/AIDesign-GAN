"""Linear interpolation helpers for n-dimensional tensor shape matching."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import typing

import torch
from torch import Tensor


def _interpolation_parameters(
    input_size: int,
    output_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> typing.Tuple[Tensor, Tensor, Tensor]:
    """Build the lower index, upper index, and weight vectors for linear interpolation."""
    denominator = output_size - 1
    numerators = torch.arange(output_size, dtype=torch.long, device=device) * (input_size - 1)
    lower_indices = torch.div(numerators, denominator, rounding_mode="floor")
    remainders = numerators - lower_indices * denominator
    upper_indices = torch.where(remainders > 0, lower_indices + 1, lower_indices)
    upper_weights = remainders.to(dtype) / float(denominator)
    return lower_indices, upper_indices, upper_weights


def _interpolate_dimension_zero(values: Tensor, output_size: int) -> Tensor:
    """Linearly interpolate dimension zero."""
    input_size = int(values.shape[0])
    if input_size == output_size:
        return values
    if input_size == 1 or output_size == 1:
        count = output_size if input_size == 1 else 1
        indices = torch.zeros(count, dtype=torch.long, device=values.device)
        result = torch.index_select(values, 0, indices)
        return result
    lower, upper, weights = _interpolation_parameters(input_size, output_size, values.device, values.dtype)
    shape = [output_size] + [1] * (values.dim() - 1)
    weights = weights.reshape(shape)
    result = torch.index_select(values, 0, lower) * (1.0 - weights) + torch.index_select(values, 0, upper) * weights
    return result


def _interpolate_dimension_one(values: Tensor, output_size: int) -> Tensor:
    """Linearly interpolate dimension one."""
    input_size = int(values.shape[1])
    if input_size == output_size:
        return values
    if input_size == 1 or output_size == 1:
        count = output_size if input_size == 1 else 1
        indices = torch.zeros(count, dtype=torch.long, device=values.device)
        result = torch.index_select(values, 1, indices)
        return result
    lower, upper, weights = _interpolation_parameters(input_size, output_size, values.device, values.dtype)
    shape = [1, output_size] + [1] * (values.dim() - 2)
    weights = weights.reshape(shape)
    result = torch.index_select(values, 1, lower) * (1.0 - weights) + torch.index_select(values, 1, upper) * weights
    return result


def _interpolate_dimension_two(values: Tensor, output_size: int) -> Tensor:
    """Linearly interpolate dimension two."""
    input_size = int(values.shape[2])
    if input_size == output_size:
        return values
    if input_size == 1 or output_size == 1:
        count = output_size if input_size == 1 else 1
        indices = torch.zeros(count, dtype=torch.long, device=values.device)
        result = torch.index_select(values, 2, indices)
        return result
    lower, upper, weights = _interpolation_parameters(input_size, output_size, values.device, values.dtype)
    shape = [1, 1, output_size] + [1] * (values.dim() - 3)
    weights = weights.reshape(shape)
    result = torch.index_select(values, 2, lower) * (1.0 - weights) + torch.index_select(values, 2, upper) * weights
    return result


def _interpolate_dimension_three(values: Tensor, output_size: int) -> Tensor:
    """Linearly interpolate dimension three."""
    input_size = int(values.shape[3])
    if input_size == output_size:
        return values
    if input_size == 1 or output_size == 1:
        count = output_size if input_size == 1 else 1
        indices = torch.zeros(count, dtype=torch.long, device=values.device)
        result = torch.index_select(values, 3, indices)
        return result
    lower, upper, weights = _interpolation_parameters(input_size, output_size, values.device, values.dtype)
    shape = [1, 1, 1, output_size] + [1] * (values.dim() - 4)
    weights = weights.reshape(shape)
    result = torch.index_select(values, 3, lower) * (1.0 - weights) + torch.index_select(values, 3, upper) * weights
    return result


def _interpolate_dimension_four(values: Tensor, output_size: int) -> Tensor:
    """Linearly interpolate dimension four."""
    input_size = int(values.shape[4])
    if input_size == output_size:
        return values
    if input_size == 1 or output_size == 1:
        count = output_size if input_size == 1 else 1
        indices = torch.zeros(count, dtype=torch.long, device=values.device)
        result = torch.index_select(values, 4, indices)
        return result
    lower, upper, weights = _interpolation_parameters(input_size, output_size, values.device, values.dtype)
    shape = [1, 1, 1, 1, output_size] + [1] * (values.dim() - 5)
    weights = weights.reshape(shape)
    result = torch.index_select(values, 4, lower) * (1.0 - weights) + torch.index_select(values, 4, upper) * weights
    return result


def linearly_interpolate_tensor(source: Tensor, target_shape: typing.List[int]) -> Tensor:
    """Linearly interpolate an n-dimensional tensor to a target shape.

    Each dimension is interpolated independently with endpoint-preserving linear interpolation.
    The function is differentiable and supports TorchScript and ONNX export.
    Tensor ranks from one to five are supported.

    Args:
        source (torch.Tensor): Input tensor with one to five dimensions.
        target_shape (list of int): Requested shape for the output tensor.

    Returns:
        torch.Tensor: Interpolated tensor with the requested shape.

    Raises:
        ValueError: If the source rank and the target rank differ or the rank is above five.
    """
    if source.dim() != len(target_shape):
        raise ValueError("source and target_shape must have the same rank")

    result = source
    rank = int(source.dim())

    if rank > 0:
        result = _interpolate_dimension_zero(result, int(target_shape[0]))
    if rank > 1:
        result = _interpolate_dimension_one(result, int(target_shape[1]))
    if rank > 2:
        result = _interpolate_dimension_two(result, int(target_shape[2]))
    if rank > 3:
        result = _interpolate_dimension_three(result, int(target_shape[3]))
    if rank > 4:
        result = _interpolate_dimension_four(result, int(target_shape[4]))
    if rank > 5:
        raise ValueError("linearly_interpolate_tensor supports ranks from one to five")

    return result
