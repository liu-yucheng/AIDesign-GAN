"""Stable residual U-Net denoiser with GroupNorm and sinusoidal timestep conditioning.

This optional denoiser provides bounded residual connections, normalized feature maps, and a stable output path.
It is an alternative structure for the model folder structure fragment.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import math
import typing

import torch
from torch import Tensor, nn
from torch.nn import functional


def _group_count(channel_count: int) -> int:
    """Choose a group count that divides the channel count.

    Args:
        channel_count (int): Feature channel count.

    Returns:
        int: Group count for `torch.nn.GroupNorm`.
    """
    if channel_count % 8 == 0:
        return 8
    if channel_count % 4 == 0:
        return 4
    return 1


def _build_sinusoidal_timestep_table(timestep_count: int, embedding_feature_count: int) -> Tensor:
    """Build a sinusoidal timestep embedding table.

    Args:
        timestep_count (int): Number of timesteps.
        embedding_feature_count (int): Even feature count of each embedding.

    Returns:
        torch.Tensor: Table with shape `(timestep_count, embedding_feature_count)`.

    Raises:
        ValueError: If `embedding_feature_count` is odd or not positive.
    """
    total_timesteps = int(timestep_count)
    feature_count = int(embedding_feature_count)

    if feature_count <= 0 or feature_count % 2 != 0:
        raise ValueError("embedding_feature_count must be a positive even integer")

    half_count = feature_count // 2
    denominator = float(max(half_count - 1, 1))
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(half_count, dtype=torch.float32) / denominator)
    positions = torch.arange(total_timesteps, dtype=torch.float32).unsqueeze(1)
    arguments = positions * frequencies.unsqueeze(0)
    result = torch.cat((torch.sin(arguments), torch.cos(arguments)), dim=1)
    return result


class StableGroupNorm(nn.Module):
    """Group normalization with learnable channel scale and shift parameters.

    The scale and shift parameters use custom attribute names so that the default
    parameter initializer in the modeler does not overwrite them.

    Attributes:
        _normalization (torch.nn.Module): Group normalization layer without affine parameters.
        _scale (torch.nn.Parameter): Per-channel multiplicative scale.
        _shift (torch.nn.Parameter): Per-channel additive shift.
    """

    def __init__(self, channel_count: int) -> None:
        """Initialize the normalized affine layer.

        Args:
            channel_count (int): Feature channel count.
        """
        super().__init__()
        groups = _group_count(channel_count)
        self._normalization = nn.GroupNorm(groups, channel_count, affine=False)
        self._scale = nn.Parameter(torch.ones(1, channel_count, 1, 1))
        self._shift = nn.Parameter(torch.zeros(1, channel_count, 1, 1))

    def forward(self, inputs: Tensor) -> Tensor:
        """Normalize the inputs, then apply the channel scale and shift.

        Args:
            inputs (torch.Tensor): Input feature map with shape `(batch, channels, height, width)`.

        Returns:
            torch.Tensor: Normalized feature map.
        """
        normalized = self._normalization(inputs)
        result = normalized * self._scale + self._shift
        return result


class StableResidualBlock(nn.Module):
    """Residual convolution block with scaled timestep feature modulation.

    Attributes:
        _normalization_one (torch.nn.Module): First normalization layer.
        _convolution_one (torch.nn.Module): First convolution layer.
        _time_projection (torch.nn.Module): Timestep projection network.
        _normalization_two (torch.nn.Module): Second normalization layer.
        _convolution_two (torch.nn.Module): Second convolution layer.
        _skip (torch.nn.Module): Shortcut projection layer.
    """

    def __init__(self, input_channels: int, output_channels: int, time_features: int) -> None:
        """Initialize the stable residual block.

        Args:
            input_channels (int): Input channel count.
            output_channels (int): Output channel count.
            time_features (int): Timestep embedding feature count.
        """
        super().__init__()
        self._normalization_one = StableGroupNorm(input_channels)
        self._convolution_one = nn.Conv2d(input_channels, output_channels, 3, padding=1)
        self._time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_features, output_channels * 2),
        )
        self._normalization_two = StableGroupNorm(output_channels)
        self._convolution_two = nn.Conv2d(output_channels, output_channels, 3, padding=1)
        if input_channels == output_channels:
            self._skip: nn.Module = nn.Identity()
        else:
            self._skip = nn.Conv2d(input_channels, output_channels, 1)
        last_linear = self._time_projection[1]
        if isinstance(last_linear, nn.Linear):
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)
        nn.init.zeros_(self._convolution_two.weight)
        nn.init.zeros_(self._convolution_two.bias)

    def forward(self, inputs: Tensor, time_embeddings: Tensor) -> Tensor:
        """Apply the timestep-conditioned residual block.

        Args:
            inputs (torch.Tensor): Input feature map with shape `(batch, channels, height, width)`.
            time_embeddings (torch.Tensor): Timestep embeddings with shape `(batch, features)`.

        Returns:
            torch.Tensor: Output feature map.
        """
        hidden = self._convolution_one(functional.silu(self._normalization_one(inputs)))
        projection = self._time_projection(time_embeddings)
        scale, shift = projection.chunk(2, dim=1)
        scale = scale.reshape(scale.shape[0], scale.shape[1], 1, 1)
        shift = shift.reshape(shift.shape[0], shift.shape[1], 1, 1)
        hidden = self._normalization_two(hidden) * (1.0 + scale) + shift
        hidden = self._convolution_two(functional.silu(hidden))
        return hidden + self._skip(inputs)


class StableDownStage(nn.Module):
    """Downsampling stage with two stable residual blocks.

    Attributes:
        _first_block (torch.nn.Module): First residual block.
        _second_block (torch.nn.Module): Second residual block.
        _downsample (torch.nn.Module): Downsampling layer or identity layer.
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        time_features: int,
        downsample: bool,
    ) -> None:
        """Initialize the downsampling stage.

        Args:
            input_channels (int): Input channel count.
            output_channels (int): Output channel count.
            time_features (int): Timestep embedding feature count.
            downsample (bool): Whether to halve the spatial resolution.
        """
        super().__init__()
        self._first_block = StableResidualBlock(input_channels, output_channels, time_features)
        self._second_block = StableResidualBlock(output_channels, output_channels, time_features)
        if downsample:
            self._downsample: nn.Module = nn.Conv2d(output_channels, output_channels, 3, stride=2, padding=1)
        else:
            self._downsample = nn.Identity()

    def forward(self, inputs: Tensor, time_embeddings: Tensor) -> typing.Tuple[Tensor, Tensor]:
        """Apply the downsampling stage.

        Args:
            inputs (torch.Tensor): Input feature map.
            time_embeddings (torch.Tensor): Timestep embeddings.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Skip feature map and downsampled feature map.
        """
        features = self._first_block(inputs, time_embeddings)
        features = self._second_block(features, time_embeddings)
        downsampled = self._downsample(features)
        result = features, downsampled
        return result


class StableUpStage(nn.Module):
    """Upsampling stage with an upsample projection and two stable residual blocks.

    Attributes:
        _upsample (torch.nn.Module): Upsampling and channel projection sequence.
        _first_block (torch.nn.Module): First residual block after concatenation.
        _second_block (torch.nn.Module): Second residual block.
    """

    def __init__(
        self,
        input_channels: int,
        skip_channels: int,
        time_features: int,
    ) -> None:
        """Initialize the upsampling stage.

        Args:
            input_channels (int): Channel count from the lower resolution.
            skip_channels (int): Channel count of the skip feature map.
            time_features (int): Timestep embedding feature count.
        """
        super().__init__()
        self._upsample = nn.Sequential(
            nn.Upsample(scale_factor=2.0, mode="nearest"),
            nn.Conv2d(input_channels, skip_channels, 3, padding=1),
        )
        self._first_block = StableResidualBlock(skip_channels * 2, skip_channels, time_features)
        self._second_block = StableResidualBlock(skip_channels, skip_channels, time_features)

    def forward(self, inputs: Tensor, skip_features: Tensor, time_embeddings: Tensor) -> Tensor:
        """Apply the upsampling stage.

        Args:
            inputs (torch.Tensor): Lower-resolution feature map.
            skip_features (torch.Tensor): Skip feature map from the downsampling path.
            time_embeddings (torch.Tensor): Timestep embeddings.

        Returns:
            torch.Tensor: Upsampled feature map.
        """
        hidden = self._upsample(inputs)
        hidden = torch.cat((hidden, skip_features), dim=1)
        hidden = self._first_block(hidden, time_embeddings)
        result = self._second_block(hidden, time_embeddings)
        return result


class StableDenoisingUNet(nn.Module):
    """Stable residual U-Net denoiser with sinusoidal timestep conditioning.

    Attributes:
        _level_count (int): Number of U-Net resolution levels.
        _down_stages (torch.nn.ModuleList): Downsampling stages.
        _mid_block_one (torch.nn.Module): First bottleneck block.
        _mid_block_two (torch.nn.Module): Second bottleneck block.
        _up_stages (torch.nn.ModuleList): Upsampling stages.
        _out_norm (torch.nn.Module): Output normalization layer.
        _out_conv (torch.nn.Module): Output convolution layer.
        _gate_slope (torch.nn.Parameter): Learnable steepness of the input skip gate.
        _gate_center (torch.nn.Parameter): Learnable center of the input skip gate.
        _gate_channel (torch.nn.Parameter): Per-channel scale of the input skip gate.
    """

    def __init__(
        self,
        image_channel_count: int,
        feature_map_count: int,
        image_resolution: int,
        timestep_count: int,
        channel_multipliers: typing.Sequence[int],
        time_embedding_feature_count: typing.Union[int, None] = None,
    ) -> None:
        """Initialize the stable residual U-Net denoiser.

        Args:
            image_channel_count (int): Image channel count.
            feature_map_count (int): Base feature map count.
            image_resolution (int): Input and output image resolution.
            timestep_count (int): Number of diffusion timesteps.
            channel_multipliers (typing.Sequence[int]): Channel multiplier for each resolution level.
            time_embedding_feature_count (typing.Union[int, None]): Timestep embedding feature count.

        Raises:
            ValueError: If the configuration cannot form a valid stable U-Net.
        """
        super().__init__()
        multipliers = [int(value) for value in channel_multipliers]
        level_count = len(multipliers)

        if level_count < 2:
            raise ValueError("channel_multipliers must contain at least two levels")

        if any(value < 1 for value in multipliers):
            raise ValueError("channel_multipliers values must be positive integers")

        downsampling_factor = 2 ** (level_count - 1)

        if int(image_resolution) % downsampling_factor != 0:
            raise ValueError("image_resolution must be divisible by the downsampling factor")

        if int(feature_map_count) < 1 or int(image_channel_count) < 1 or int(timestep_count) < 1:
            raise ValueError("channel counts and timestep_count must be positive integers")

        if time_embedding_feature_count is None:
            embedding_count = int(feature_map_count) * 4
        else:
            embedding_count = int(time_embedding_feature_count)

        if embedding_count <= 0 or embedding_count % 2 != 0:
            raise ValueError("time_embedding_feature_count must be a positive even integer")

        channels = [int(feature_map_count) * multiplier for multiplier in multipliers]
        self._level_count = level_count
        timestep_table = _build_sinusoidal_timestep_table(int(timestep_count), embedding_count)
        self.register_buffer("_timestep_table", timestep_table)
        self._time_network = nn.Sequential(
            nn.Linear(embedding_count, embedding_count),
            nn.SiLU(),
            nn.Linear(embedding_count, embedding_count),
            nn.SiLU(),
        )

        self._down_stages = nn.ModuleList()
        input_channels = int(image_channel_count)
        for level in range(level_count):
            downsample = level < level_count - 1
            self._down_stages.append(
                StableDownStage(
                    input_channels,
                    channels[level],
                    embedding_count,
                    downsample,
                )
            )
            input_channels = channels[level]

        self._mid_block_one = StableResidualBlock(channels[-1], channels[-1], embedding_count)
        self._mid_block_two = StableResidualBlock(channels[-1], channels[-1], embedding_count)

        self._up_stages = nn.ModuleList()
        for level in range(level_count - 2, -1, -1):
            self._up_stages.append(
                StableUpStage(
                    channels[level + 1],
                    channels[level],
                    embedding_count,
                )
            )

        self._out_norm = StableGroupNorm(channels[0])
        self._out_conv = nn.Conv2d(channels[0], int(image_channel_count), 3, padding=1)
        nn.init.zeros_(self._out_conv.weight)
        nn.init.zeros_(self._out_conv.bias)
        self._timestep_scale = float(max(int(timestep_count) - 1, 1))
        self._gate_slope = nn.Parameter(torch.full((1,), 12.0))
        self._gate_center = nn.Parameter(torch.full((1,), 0.08))
        self._gate_channel = nn.Parameter(torch.ones(int(image_channel_count)))

    def forward(self, noisy_images: Tensor, timesteps: Tensor) -> Tensor:
        """Predict the noise in the noisy images.

        Args:
            noisy_images (torch.Tensor): Noisy images with shape `(batch, channels, height, width)`.
            timesteps (torch.Tensor): Zero-based timestep indices with shape `(batch,)`.

        Returns:
            torch.Tensor: Predicted noise with the same shape as the noisy images.
        """
        time_embeddings = self._timestep_table.index_select(0, timesteps)
        time_embeddings = self._time_network(time_embeddings)

        hidden = noisy_images
        skips: typing.List[Tensor] = []
        for stage in self._down_stages:
            features, hidden = stage(hidden, time_embeddings)
            skips.append(features)

        hidden = self._mid_block_one(hidden, time_embeddings)
        hidden = self._mid_block_two(hidden, time_embeddings)

        skip_index = self._level_count - 2
        for stage in self._up_stages:
            hidden = stage(hidden, skips[skip_index], time_embeddings)
            skip_index -= 1

        hidden = functional.silu(self._out_norm(hidden))
        gate_values = torch.sigmoid(
            self._gate_slope * (timesteps.to(torch.float32) / self._timestep_scale - self._gate_center)
        )
        gate_values = gate_values.reshape(gate_values.shape[0], 1, 1, 1)
        channel_gate = self._gate_channel.reshape(1, self._gate_channel.shape[0], 1, 1)
        result = self._out_conv(hidden) + gate_values * channel_gate * noisy_images
        return result
