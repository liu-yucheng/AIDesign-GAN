"""Residual resize-convolution neural network modules.

The design follows the residual resize-convolution architecture from the
AIDesign machine-learning assignment code base.
Every learnable layer has a residual branch and a direct-pass shortcut.
Bilinear interpolation resizes spatial dimensions, and linear interpolation
resizes feature counts on the direct-pass shortcut.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import numpy
import torch
from torch import Tensor, nn


def make_activation(activation_name: str) -> nn.Module:
    """Return an activation module for the given activation name.

    Args:
        activation_name (str): One of `relu`, `leaky`, or `none`.

    Returns:
        torch.nn.Module: Activation module.
    """
    if activation_name == "leaky":
        return nn.LeakyReLU(negative_slope=0.2, inplace=True)
    if activation_name == "relu":
        return nn.ReLU(inplace=True)
    return nn.Identity()


def linearly_interpolate_feature_count(
    values: Tensor,
    output_count: int,
    dimension: int,
) -> Tensor:
    """Linearly interpolate one feature dimension to a requested feature count.

    The first and the last input features map to the first and the last output features.
    Intermediate output features are linear blends of the two neighboring input features.

    Args:
        values (torch.Tensor): Input tensor with at least one dimension.
        output_count (int): Requested number of features along the selected dimension.
        dimension (int): Dimension to interpolate. Negative values count from the last dimension.

    Returns:
        torch.Tensor: Tensor with `output_count` features along the selected dimension.
    """
    normalized_dimension = dimension % values.ndim
    input_count = int(values.shape[normalized_dimension])
    output_count = int(output_count)
    if input_count == output_count:
        return values
    if input_count == 1:
        repeat_indices = torch.zeros(output_count, dtype=torch.long, device=values.device)
        return torch.index_select(values, normalized_dimension, repeat_indices)
    if output_count == 1:
        first_indices = torch.zeros(1, dtype=torch.long, device=values.device)
        return torch.index_select(values, normalized_dimension, first_indices)
    positions = torch.linspace(
        0.0,
        float(input_count - 1),
        output_count,
        dtype=values.dtype,
        device=values.device,
    )
    lower_indices = torch.floor(positions).long()
    upper_indices = torch.ceil(positions).long()
    upper_weights = positions - lower_indices.to(values.dtype)
    broadcast_shape: list[int] = []
    for axis in range(values.ndim):
        if axis == normalized_dimension:
            broadcast_shape.append(output_count)
        else:
            broadcast_shape.append(1)
    upper_weights = upper_weights.reshape(broadcast_shape)
    lower_values = torch.index_select(values, normalized_dimension, lower_indices)
    upper_values = torch.index_select(values, normalized_dimension, upper_indices)
    return lower_values * (1.0 - upper_weights) + upper_values * upper_weights


def _interpolate_channels(shortcut: Tensor, output_count: int) -> Tensor:
    """Linearly interpolate the channel count of a 4D feature map.

    Args:
        shortcut (torch.Tensor): Input feature map with shape `(N, C, H, W)`.
        output_count (int): Requested channel count.

    Returns:
        torch.Tensor: Feature map with the requested channel count.
    """
    input_count = int(shortcut.shape[1])
    if input_count == output_count:
        return shortcut
    if input_count == 1:
        return shortcut.repeat(1, output_count, 1, 1)
    if output_count == 1:
        first_indices = torch.zeros(1, dtype=torch.long, device=shortcut.device)
        return torch.index_select(shortcut, 1, first_indices)
    positions = torch.linspace(
        0.0,
        float(input_count - 1),
        output_count,
        dtype=shortcut.dtype,
        device=shortcut.device,
    )
    lower_indices = torch.floor(positions).long()
    upper_indices = torch.ceil(positions).long()
    upper_weights = positions - lower_indices.to(shortcut.dtype)
    upper_weights = upper_weights.reshape(1, output_count, 1, 1)
    lower_values = torch.index_select(shortcut, 1, lower_indices)
    upper_values = torch.index_select(shortcut, 1, upper_indices)
    return lower_values * (1.0 - upper_weights) + upper_values * upper_weights


def _interpolate_features(inputs: Tensor, output_count: int) -> Tensor:
    """Linearly interpolate the last feature dimension of an input tensor.

    Args:
        inputs (torch.Tensor): Input features with at least one dimension.
        output_count (int): Requested number of output features.

    Returns:
        torch.Tensor: Features with the requested feature count.
    """
    input_count = int(inputs.shape[-1])
    leading_shape: list[int] = []
    for axis in range(inputs.ndim - 1):
        leading_shape.append(int(inputs.shape[axis]))
    flattened = inputs.reshape(-1, input_count)
    if input_count == output_count:
        result = flattened
    elif input_count == 1:
        result = flattened.repeat(1, output_count)
    elif output_count == 1:
        first_indices = torch.zeros(1, dtype=torch.long, device=inputs.device)
        result = torch.index_select(flattened, 1, first_indices)
    else:
        positions = torch.linspace(
            0.0,
            float(input_count - 1),
            output_count,
            dtype=inputs.dtype,
            device=inputs.device,
        )
        lower_indices = torch.floor(positions).long()
        upper_indices = torch.ceil(positions).long()
        upper_weights = positions - lower_indices.to(inputs.dtype)
        lower_values = torch.index_select(flattened, 1, lower_indices)
        upper_values = torch.index_select(flattened, 1, upper_indices)
        result = lower_values * (1.0 - upper_weights) + upper_values * upper_weights
    leading_shape.append(output_count)
    return result.reshape(leading_shape)


class StaticReshape(nn.Module):
    """Reshape a batched tensor into a fixed trailing shape.

    Attributes:
        _shape (tuple[int, ...]): Fixed trailing shape after the batch dimension.
    """

    def __init__(self, shape: tuple[int, ...]) -> None:
        """Initialize the reshape module.

        Args:
            shape (tuple[int, ...]): Fixed trailing shape after the batch dimension.
        """
        super().__init__()
        self._shape = tuple(shape)

    def forward(self, inputs: Tensor) -> Tensor:
        """Reshape the input with a dynamic batch dimension.

        Args:
            inputs (torch.Tensor): Input tensor with a leading batch dimension.

        Returns:
            torch.Tensor: Reshaped tensor.
        """
        return inputs.reshape(-1, *self._shape)


class ResidualConvolution(nn.Module):
    """A resize-convolution layer with a direct-pass shortcut.

    The layer resizes the input with bilinear interpolation when the spatial size changes.
    The learnable residual is a 3x3 convolution with stride 1 and reflection padding 1.
    The direct pass has no learnable parameter.
    Bilinear interpolation fits the spatial size, and linear interpolation between feature channels
    fits the channel count.

    Attributes:
        _convolution (torch.nn.Conv2d): Learnable residual convolution.
        _normalization (torch.nn.BatchNorm2d): Normalization after the convolution.
        _reflection_padding (torch.nn.ReflectionPad2d): Reflection padding before the convolution.
        _resize_factor (float): Spatial resize factor for the layer.
        _activation (torch.nn.Module): Activation after the residual sum.
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        resize_factor: float = 1.0,
        activation_name: str = "relu",
        normalization_scale: float = 0.1,
    ) -> None:
        """Initialize the resize-convolution layer.

        Args:
            input_channels (int): Number of input channels.
            output_channels (int): Number of output channels.
            resize_factor (float): Spatial resize factor for the layer.
            activation_name (str): Activation after the residual sum.
            normalization_scale (float): Initial scale of the batch-normalization residual.
        """
        super().__init__()
        self._convolution = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=3,
            stride=1,
            padding=0,
            bias=False,
        )
        nn.init.kaiming_normal_(
            self._convolution.weight,
            a=0.2,
            mode="fan_in",
            nonlinearity="leaky_relu",
        )
        self._normalization = nn.BatchNorm2d(output_channels)
        nn.init.constant_(self._normalization.weight, normalization_scale)
        nn.init.zeros_(self._normalization.bias)
        self._reflection_padding = nn.ReflectionPad2d(1)
        self._resize_factor = float(resize_factor)
        self._activation = make_activation(activation_name)

    def forward(self, inputs: Tensor) -> Tensor:
        """Compute the residual output with the direct pass added.

        Args:
            inputs (torch.Tensor): Input feature map.

        Returns:
            torch.Tensor: Output feature map.
        """
        shortcut = inputs
        if self._resize_factor != 1.0:
            output_height = int(round(inputs.shape[2] * self._resize_factor))
            output_width = int(round(inputs.shape[3] * self._resize_factor))
            shortcut = torch.nn.functional.interpolate(
                inputs,
                size=(output_height, output_width),
                mode="bilinear",
                align_corners=False,
            )
        padded = self._reflection_padding(shortcut)
        residual = self._normalization(self._convolution(padded))
        shortcut = _interpolate_channels(shortcut, self._convolution.out_channels)
        return self._activation(residual + shortcut)


class ResidualLinear(nn.Module):
    """A linear layer with a direct-pass shortcut.

    The linear layer computes only the residual.
    The direct pass has no learnable parameter.
    Linear interpolation from the input size to the output size fits the feature count.

    Attributes:
        _linear (torch.nn.Linear): Learnable residual linear layer.
        _activation (torch.nn.Module): Activation after the residual sum.
    """

    def __init__(
        self,
        input_features: int,
        output_features: int,
        activation_name: str = "relu",
    ) -> None:
        """Initialize the residual linear layer.

        Args:
            input_features (int): Number of input features.
            output_features (int): Number of output features.
            activation_name (str): Activation after the residual sum.
        """
        super().__init__()
        self._linear = nn.Linear(input_features, output_features)
        nn.init.normal_(
            self._linear.weight,
            mean=0.0,
            std=0.1 / numpy.sqrt(float(input_features)),
        )
        nn.init.zeros_(self._linear.bias)
        self._activation = make_activation(activation_name)

    def forward(self, inputs: Tensor) -> Tensor:
        """Compute the residual output with the direct pass added.

        Args:
            inputs (torch.Tensor): Input features.

        Returns:
            torch.Tensor: Output features.
        """
        residual = self._linear(inputs)
        shortcut = _interpolate_features(inputs, self._linear.out_features)
        return self._activation(residual + shortcut)
