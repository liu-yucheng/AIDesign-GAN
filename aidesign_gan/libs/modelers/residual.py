"""Residual resize-convolution neural network modules with weighted layer shortcuts.

The design extends the residual resize-convolution architecture from the
AIDesign machine-learning assignment code base.
Every learnable layer has a residual branch and a direct-pass shortcut.
The direct-pass shortcut is a learnable softmax weighted sum of the raw input of the module sequence
and all previous layer outputs.
The softmax logits start at zero, so all source weights initialize equal.
Bilinear interpolation resizes spatial dimensions, and linear interpolation
resizes feature counts and tensor shapes on the direct-pass shortcut.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import typing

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
    computation_dtype = torch.float32
    if values.dtype != torch.float16 and values.dtype != torch.bfloat16:
        computation_dtype = values.dtype
    positions = torch.linspace(
        0.0,
        float(input_count - 1),
        output_count,
        dtype=computation_dtype,
        device=values.device,
    )
    lower_indices = torch.floor(positions).long().clamp(min=0, max=input_count - 1)
    upper_indices = torch.ceil(positions).long().clamp(min=0, max=input_count - 1)
    upper_weights = (positions - lower_indices.to(computation_dtype)).to(dtype=values.dtype)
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
    computation_dtype = torch.float32
    if shortcut.dtype != torch.float16 and shortcut.dtype != torch.bfloat16:
        computation_dtype = shortcut.dtype
    positions = torch.linspace(
        0.0,
        float(input_count - 1),
        output_count,
        dtype=computation_dtype,
        device=shortcut.device,
    )
    lower_indices = torch.floor(positions).long().clamp(min=0, max=input_count - 1)
    upper_indices = torch.ceil(positions).long().clamp(min=0, max=input_count - 1)
    upper_weights = (positions - lower_indices.to(computation_dtype)).to(dtype=shortcut.dtype)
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
        computation_dtype = torch.float32
        if inputs.dtype != torch.float16 and inputs.dtype != torch.bfloat16:
            computation_dtype = inputs.dtype
        positions = torch.linspace(
            0.0,
            float(input_count - 1),
            output_count,
            dtype=computation_dtype,
            device=inputs.device,
        )
        lower_indices = torch.floor(positions).long().clamp(min=0, max=input_count - 1)
        upper_indices = torch.ceil(positions).long().clamp(min=0, max=input_count - 1)
        upper_weights = (positions - lower_indices.to(computation_dtype)).to(dtype=inputs.dtype)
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


class WeightedLayerShortcut(nn.Module):
    """A learnable softmax weighted sum of the raw input and previous layer outputs.

    Every source has one learnable scalar weight logit.
    The softmax of the logits gives the source weights.
    The weight logits start at zero, so all source weights initialize equal.
    Feature counts and spatial shapes are matched with linear interpolation.

    Attributes:
        _weight_logits (torch.nn.Parameter): Learnable softmax logits for the sources.
        _spatial_mode (typing.Union[str, None]): Spatial interpolation mode, or None for flat features.
    """

    def __init__(self, spatial_mode: typing.Union[str, None] = None) -> None:
        """Initialize the weighted layer shortcut.

        Args:
            spatial_mode (typing.Union[str, None]): Spatial interpolation mode, or None for flat features.
        """
        super().__init__()
        self._weight_logits = nn.Parameter(torch.zeros(1))
        self._spatial_mode = spatial_mode

    def set_source_count(self, source_count: int) -> None:
        """Set the source count and reset all source weights to equal values.

        Args:
            source_count (int): Number of raw input and previous layer output sources.
        """
        self._weight_logits = nn.Parameter(torch.zeros(int(source_count)))

    def _match_shape(self, source: Tensor, target: Tensor) -> Tensor:
        """Interpolate one source tensor to the target shape.

        Args:
            source (torch.Tensor): Raw input or previous layer output.
            target (torch.Tensor): Target tensor that defines the output shape and data type.

        Returns:
            torch.Tensor: Source tensor with the target shape and data type.
        """
        if source.shape == target.shape:
            return source.to(dtype=target.dtype)
        if self._spatial_mode is not None and source.dim() == 4 and target.dim() == 4:
            target_height = int(target.shape[2])
            target_width = int(target.shape[3])
            target_channel_count = int(target.shape[1])
            needs_spatial_resize = int(source.shape[2]) != target_height or int(source.shape[3]) != target_width
            needs_channel_resize = int(source.shape[1]) != target_channel_count
            source_area = int(source.shape[2]) * int(source.shape[3])
            target_area = target_height * target_width
            channel_first = needs_spatial_resize and needs_channel_resize and source_area <= target_area
            resized = source
            if channel_first:
                resized = _interpolate_channels(resized, target_channel_count)
            if needs_spatial_resize:
                resized = torch.nn.functional.interpolate(
                    resized,
                    size=(target_height, target_width),
                    mode="bilinear",
                    align_corners=False,
                )
            if needs_channel_resize and not channel_first:
                resized = _interpolate_channels(resized, target_channel_count)
            return resized.to(dtype=target.dtype)
        source_features = source.reshape(source.shape[0], -1)
        target_feature_count = 1
        for axis in range(1, target.dim()):
            target_feature_count *= int(target.shape[axis])
        resized_features = _interpolate_features(source_features, target_feature_count)
        return resized_features.reshape(target.shape).to(dtype=target.dtype)

    def forward(
        self,
        sources: typing.List[Tensor],
        target: Tensor,
        shortcut_cache: typing.Optional[typing.Dict[int, Tensor]] = None,
    ) -> Tensor:
        """Compute the softmax weighted sum of the source tensors.

        Args:
            sources (list of torch.Tensor): Raw input and previous layer outputs.
            target (torch.Tensor): Target tensor that defines the output shape and data type.
            shortcut_cache (optional dict): Per-forward cache of resized source tensors.

        Returns:
            torch.Tensor: Weighted shortcut tensor with the target shape and data type.
        """
        weights = torch.softmax(self._weight_logits, dim=0).to(dtype=target.dtype)
        if torch.jit.is_scripting():
            result = torch.zeros_like(target)
            for index in range(len(sources)):
                resized_source = self._match_shape(sources[index], target)
                result = result + weights[index] * resized_source
            return result
        target_total = 1
        for axis in range(1, target.dim()):
            target_total *= int(target.shape[axis])
        target_height = 0
        target_width = 0
        if target.dim() == 4:
            target_height = int(target.shape[2])
            target_width = int(target.shape[3])
        resized_sources: typing.List[Tensor] = []
        for index in range(len(sources)):
            cache_key = index * (1 << 46) + target_height * (1 << 36) + target_width * (1 << 26) + target_total
            resized_source: typing.Optional[Tensor] = None
            if shortcut_cache is not None:
                cached = shortcut_cache.get(cache_key)
                if cached is not None:
                    resized_source = cached
            if resized_source is None:
                resized_source = self._match_shape(sources[index], target)
                if shortcut_cache is not None:
                    shortcut_cache[cache_key] = resized_source
            resized_sources.append(resized_source)
        if len(resized_sources) == 1:
            return weights[0] * resized_sources[0]
        stacked_sources = torch.stack(resized_sources, dim=0)
        weight_shape: typing.List[int] = [len(resized_sources)]
        for axis in range(target.dim()):
            weight_shape.append(1)
        weighted_sources = stacked_sources * weights.reshape(weight_shape)
        return weighted_sources.sum(dim=0)


class ResidualLayer(nn.Module):
    """Base class for a residual layer with a weighted layer shortcut.

    Attributes:
        _shortcut (WeightedLayerShortcut): Learnable softmax weighted shortcut.
    """

    def __init__(self, spatial_mode: typing.Union[str, None] = None) -> None:
        """Initialize the weighted layer shortcut.

        Args:
            spatial_mode (typing.Union[str, None]): Spatial interpolation mode, or None for flat features.
        """
        super().__init__()
        self._shortcut = WeightedLayerShortcut(spatial_mode=spatial_mode)

    def set_shortcut_source_count(self, source_count: int) -> None:
        """Set the number of weighted layer shortcut sources.

        Args:
            source_count (int): Number of raw input and previous layer output sources.
        """
        self._shortcut.set_source_count(source_count)

    def forward(
        self,
        inputs: Tensor,
        sources: typing.List[Tensor],
        shortcut_cache: typing.Optional[typing.Dict[int, Tensor]] = None,
    ) -> Tensor:
        """Compute the residual output with the weighted layer shortcut added.

        Args:
            inputs (torch.Tensor): Input from the previous layer.
            sources (list of torch.Tensor): Raw input and previous layer outputs.
            shortcut_cache (dict): Per-forward cache of resized source tensors.

        Returns:
            torch.Tensor: Output tensor.
        """
        raise NotImplementedError("ResidualLayer.forward must be implemented by a subclass")


class ResidualConvolution(ResidualLayer):
    """A resize-convolution layer with a weighted layer shortcut.

    The layer resizes the previous-layer input with bilinear interpolation when the spatial size changes.
    The learnable residual is a 3x3 convolution with stride 1, padding 1, and reflection padding by default.
    The direct pass is a weighted layer shortcut over the raw input and all previous layer outputs.
    Bilinear interpolation fits the spatial size, and linear interpolation between feature channels
    fits the channel count.

    Attributes:
        _convolution (torch.nn.Conv2d): Learnable residual convolution with reflection padding by default.
        _normalization (torch.nn.BatchNorm2d): Normalization after the convolution.
        _shortcut (WeightedLayerShortcut): Learnable softmax weighted shortcut.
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
        padding_mode: str = "reflect",
    ) -> None:
        """Initialize the resize-convolution layer.

        Args:
            input_channels (int): Number of input channels.
            output_channels (int): Number of output channels.
            resize_factor (float): Spatial resize factor for the layer.
            activation_name (str): Activation after the residual sum.
            normalization_scale (float): Initial scale of the batch-normalization residual.
            padding_mode (str): Padding mode for the residual convolution. Defaults to `reflect`.
        """
        super().__init__(spatial_mode="bilinear")
        self._convolution = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            padding_mode=padding_mode,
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
        self._resize_factor = float(resize_factor)
        self._activation = make_activation(activation_name)

    def forward(
        self,
        inputs: Tensor,
        sources: typing.List[Tensor],
        shortcut_cache: typing.Optional[typing.Dict[int, Tensor]] = None,
    ) -> Tensor:
        """Compute the residual output with the weighted layer shortcut added.

        Args:
            inputs (torch.Tensor): Input feature map from the previous layer.
            sources (list of torch.Tensor): Raw input and previous layer outputs.
            shortcut_cache (dict): Per-forward cache of resized source tensors.

        Returns:
            torch.Tensor: Output feature map.
        """
        output_height = int(round(inputs.shape[2] * self._resize_factor))
        output_width = int(round(inputs.shape[3] * self._resize_factor))
        residual_inputs = inputs
        if self._resize_factor != 1.0:
            residual_inputs = torch.nn.functional.interpolate(
                inputs,
                size=(output_height, output_width),
                mode="bilinear",
                align_corners=False,
            )
        residual = self._normalization(self._convolution(residual_inputs))
        shortcut = self._shortcut(sources, residual, shortcut_cache)
        return self._activation(residual + shortcut)


class ResidualLinear(ResidualLayer):
    """A linear layer with a weighted layer shortcut.

    The linear layer computes the residual from the previous-layer input.
    The direct pass is a weighted layer shortcut over the raw input and all previous layer outputs.
    Linear interpolation fits the feature count.

    Attributes:
        _linear (torch.nn.Linear): Learnable residual linear layer.
        _shortcut (WeightedLayerShortcut): Learnable softmax weighted shortcut.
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
        super().__init__(spatial_mode=None)
        self._linear = nn.Linear(input_features, output_features)
        nn.init.normal_(
            self._linear.weight,
            mean=0.0,
            std=0.1 / numpy.sqrt(float(input_features)),
        )
        nn.init.zeros_(self._linear.bias)
        self._activation = make_activation(activation_name)

    def forward(
        self,
        inputs: Tensor,
        sources: typing.List[Tensor],
        shortcut_cache: typing.Optional[typing.Dict[int, Tensor]] = None,
    ) -> Tensor:
        """Compute the residual output with the weighted layer shortcut added.

        Args:
            inputs (torch.Tensor): Input features from the previous layer.
            sources (list of torch.Tensor): Raw input and previous layer outputs.
            shortcut_cache (dict): Per-forward cache of resized source tensors.

        Returns:
            torch.Tensor: Output features.
        """
        residual = self._linear(inputs)
        shortcut = self._shortcut(sources, residual, shortcut_cache)
        return self._activation(residual + shortcut)


class _SourceIgnoringAdapter(nn.Module):
    """Adapt a module that takes one input to the residual layer interface.

    Attributes:
        module (torch.nn.Module): Wrapped module.
    """

    def __init__(self, module: nn.Module) -> None:
        """Initialize the adapter.

        Args:
            module (torch.nn.Module): Module to wrap.
        """
        super().__init__()
        self.module = module

    def forward(
        self,
        inputs: Tensor,
        sources: typing.List[Tensor],
        shortcut_cache: typing.Optional[typing.Dict[int, Tensor]] = None,
    ) -> Tensor:
        """Forward the inputs through the wrapped module.

        Args:
            inputs (torch.Tensor): Input tensor for the wrapped module.
            sources (list of torch.Tensor): Raw input and previous layer outputs.
            shortcut_cache (dict): Per-forward cache of resized source tensors.

        Returns:
            torch.Tensor: Output tensor.
        """
        return self.module(inputs)


class ResidualSequential(nn.Module):
    """A module sequence whose residual layers use weighted layer shortcuts.

    Each residual layer receives the raw sequence input and all previous module outputs as shortcut sources.

    Attributes:
        layers (torch.nn.ModuleList): Wrapped sequence layers.
    """

    def __init__(self, *modules: nn.Module) -> None:
        """Initialize the sequence.

        Args:
            *modules (torch.nn.Module): Modules in sequence order.
        """
        super().__init__()
        wrapped_layers: list[nn.Module] = []
        source_count = 1
        for module in modules:
            if isinstance(module, ResidualLayer):
                wrapped_layers.append(module)
                module.set_shortcut_source_count(source_count)
            else:
                wrapped_layers.append(_SourceIgnoringAdapter(module))
            source_count += 1
        self.layers = nn.ModuleList(wrapped_layers)

    def forward(self, inputs: Tensor) -> Tensor:
        """Forward the raw input through each layer in sequence.

        Args:
            inputs (torch.Tensor): Raw input of the module sequence.

        Returns:
            torch.Tensor: Output tensor of the last layer.
        """
        outputs = inputs
        history: typing.List[Tensor] = [inputs]
        if torch.jit.is_scripting():
            for layer in self.layers:
                outputs = layer(outputs, history, None)
                history.append(outputs)
        else:
            shortcut_cache: typing.Dict[int, Tensor] = {}
            for layer in self.layers:
                outputs = layer(outputs, history, shortcut_cache)
                history.append(outputs)
        return outputs
