"""Weighted layer shortcut residual U-Net denoiser with sinusoidal timestep conditioning.

The U-Net backbone and timestep embedding follow Ho et al. (2020).
The time-conditioned residual blocks follow the conditioning idea in Nichol and Dhariwal (2021).
Every residual convolution uses the weighted layer shortcut design from the residual layer library.
Each resolution stage blends the raw stage input and all previous stage layer outputs in its shortcut.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import math
import typing

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from aid_in.libs.ddpm.modelers import residual


def build_sinusoidal_timestep_table(timestep_count: int, embedding_feature_count: int) -> Tensor:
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
    # end if

    half_count = feature_count // 2
    denominator = float(max(half_count - 1, 1))
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(half_count, dtype=torch.float32) / denominator)
    positions = torch.arange(total_timesteps, dtype=torch.float32).unsqueeze(1)
    arguments = positions * frequencies.unsqueeze(0)
    result = torch.cat((torch.sin(arguments), torch.cos(arguments)), dim=1)
    return result


class TimedResidualConvolutionBlock(nn.Module):
    """Residual convolution block with FiLM timestep conditioning and weighted layer shortcuts.

    Attributes:
        _input_channels (int): Input channel count.
        _output_channels (int): Output channel count.
        _time_scale_shift (torch.nn.Module): Residual linear time projection.
        _first_convolution (torch.nn.Module): First weighted layer shortcut residual convolution.
        _second_convolution (torch.nn.Module): Second weighted layer shortcut residual convolution.
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        time_embedding_feature_count: int,
    ) -> None:
        """Initialize the timed residual convolution block.

        Args:
            input_channels (int): Input channel count.
            output_channels (int): Output channel count.
            time_embedding_feature_count (int): Timestep embedding feature count.
        """
        super().__init__()
        self._input_channels = int(input_channels)
        self._output_channels = int(output_channels)
        self._time_scale_shift = residual.ResidualSequential(
            residual.ResidualLinear(
                time_embedding_feature_count,
                time_embedding_feature_count,
                activation_name="leaky",
            ),
            residual.ResidualLinear(
                time_embedding_feature_count,
                self._input_channels * 2,
                activation_name="none",
            ),
        )
        self._first_convolution = residual.ResidualConvolution(
            self._input_channels,
            self._output_channels,
            activation_name="leaky",
        )
        self._second_convolution = residual.ResidualConvolution(
            self._output_channels,
            self._output_channels,
            activation_name="leaky",
        )

    def set_shortcut_source_count(self, source_count: int) -> None:
        """Set the shortcut source count for the two residual convolutions.

        Args:
            source_count (int): Number of sources for the first residual convolution.
        """
        self._first_convolution.set_shortcut_source_count(int(source_count))
        self._second_convolution.set_shortcut_source_count(int(source_count) + 1)

    def forward(
        self,
        inputs: Tensor,
        time_embeddings: Tensor,
        sources: typing.List[Tensor],
        shortcut_cache: typing.Optional[typing.Dict[int, Tensor]],
    ) -> Tensor:
        """Apply the timestep-conditioned residual convolution block.

        Args:
            inputs (torch.Tensor): Input feature map with shape `(batch, channels, height, width)`.
            time_embeddings (torch.Tensor): Timestep embeddings with shape `(batch, features)`.
            sources (list of torch.Tensor): Raw stage input and previous stage layer outputs.
            shortcut_cache (dict): Per-forward cache of resized source tensors.

        Returns:
            torch.Tensor: Output feature map.
        """
        scale_shift = self._time_scale_shift(time_embeddings)
        scale = scale_shift[:, : self._input_channels].unsqueeze(-1).unsqueeze(-1)
        shift = scale_shift[:, self._input_channels :].unsqueeze(-1).unsqueeze(-1)
        conditioned_inputs = inputs * (1.0 + scale) + shift
        hidden = self._first_convolution(conditioned_inputs, sources, shortcut_cache)
        sources.append(hidden)
        result = self._second_convolution(hidden, sources, shortcut_cache)
        sources.append(result)
        return result


class ResidualDownStage(nn.Module):
    """Downsampling stage of the residual U-Net.

    The stage shares one shortcut history across its two timed residual blocks and its downsample convolution.

    Attributes:
        _first_block (torch.nn.Module): First timed residual block.
        _second_block (torch.nn.Module): Second timed residual block.
        _downsample (torch.nn.Module): Weighted layer shortcut resize convolution for spatial downsampling.
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        time_embedding_feature_count: int,
        resize_factor: float,
    ) -> None:
        """Initialize the downsampling stage.

        Args:
            input_channels (int): Input channel count.
            output_channels (int): Output channel count.
            time_embedding_feature_count (int): Timestep embedding feature count.
            resize_factor (float): Spatial resize factor for the downsampling convolution.
        """
        super().__init__()
        self._first_block = TimedResidualConvolutionBlock(
            input_channels,
            output_channels,
            time_embedding_feature_count,
        )
        self._second_block = TimedResidualConvolutionBlock(
            output_channels,
            output_channels,
            time_embedding_feature_count,
        )
        self._downsample = residual.ResidualConvolution(
            output_channels,
            output_channels,
            resize_factor=resize_factor,
            activation_name="leaky",
        )
        self._first_block.set_shortcut_source_count(1)
        self._second_block.set_shortcut_source_count(3)
        self._downsample.set_shortcut_source_count(5)

    def forward(self, inputs: Tensor, time_embeddings: Tensor) -> typing.Tuple[Tensor, Tensor]:
        """Apply the downsampling stage.

        Args:
            inputs (torch.Tensor): Input feature map.
            time_embeddings (torch.Tensor): Timestep embeddings.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Skip feature map and downsampled feature map.
        """
        sources: typing.List[Tensor] = [inputs]
        shortcut_cache: typing.Optional[typing.Dict[int, Tensor]] = None
        if not torch.jit.is_scripting():
            shortcut_cache = {}
        features = self._first_block(inputs, time_embeddings, sources, shortcut_cache)
        features = self._second_block(features, time_embeddings, sources, shortcut_cache)
        downsampled = self._downsample(features, sources, shortcut_cache)
        result = features, downsampled
        return result


class ResidualUpStage(nn.Module):
    """Upsampling stage of the residual U-Net.

    The stage shares one shortcut history across its upsample convolution, concat step, and timed residual blocks.

    Attributes:
        _upsample (torch.nn.Module): Weighted layer shortcut resize convolution for spatial upsampling.
        _first_block (torch.nn.Module): First timed residual block after concatenation.
        _second_block (torch.nn.Module): Second timed residual block.
    """

    def __init__(
        self,
        input_channels: int,
        skip_channels: int,
        time_embedding_feature_count: int,
    ) -> None:
        """Initialize the upsampling stage.

        Args:
            input_channels (int): Input channel count from the lower resolution.
            skip_channels (int): Channel count of the skip feature map.
            time_embedding_feature_count (int): Timestep embedding feature count.
        """
        super().__init__()
        self._upsample = residual.ResidualConvolution(
            input_channels,
            skip_channels,
            resize_factor=2.0,
            activation_name="leaky",
        )
        self._first_block = TimedResidualConvolutionBlock(
            skip_channels * 2,
            skip_channels,
            time_embedding_feature_count,
        )
        self._second_block = TimedResidualConvolutionBlock(
            skip_channels,
            skip_channels,
            time_embedding_feature_count,
        )
        self._upsample.set_shortcut_source_count(1)
        self._first_block.set_shortcut_source_count(3)
        self._second_block.set_shortcut_source_count(5)

    def forward(self, inputs: Tensor, skip_features: Tensor, time_embeddings: Tensor) -> Tensor:
        """Apply the upsampling stage.

        Args:
            inputs (torch.Tensor): Lower-resolution feature map.
            skip_features (torch.Tensor): Skip feature map from the downsampling path.
            time_embeddings (torch.Tensor): Timestep embeddings.

        Returns:
            torch.Tensor: Upsampled feature map.
        """
        sources: typing.List[Tensor] = [inputs]
        shortcut_cache: typing.Optional[typing.Dict[int, Tensor]] = None
        if not torch.jit.is_scripting():
            shortcut_cache = {}
        upsampled = self._upsample(inputs, sources, shortcut_cache)
        sources.append(upsampled)
        concatenated = torch.cat((upsampled, skip_features), dim=1)
        sources.append(concatenated)
        features = self._first_block(concatenated, time_embeddings, sources, shortcut_cache)
        result = self._second_block(features, time_embeddings, sources, shortcut_cache)
        return result


class DenoisingResidualUNet(nn.Module):
    """Weighted layer shortcut residual U-Net denoiser.

    The down stages, bottleneck blocks, and up stages use shared shortcut histories.
    Each residual layer blends the raw stage input and all previous stage layer outputs in its shortcut.

    Attributes:
        _image_channel_count (int): Image channel count.
        _level_count (int): Number of U-Net resolution levels.
        _up_stage_count (int): Number of upsampling stages.
    """

    def __init__(
        self,
        image_channel_count: int,
        feature_map_count: int,
        image_resolution: int,
        timestep_count: int,
        channel_multipliers: typing.Sequence[int] = (1, 2, 2, 4),
        time_embedding_feature_count: typing.Union[int, None] = None,
    ) -> None:
        """Initialize the residual U-Net denoiser.

        Args:
            image_channel_count (int): Image channel count.
            feature_map_count (int): Base feature map count.
            image_resolution (int): Input and output image resolution.
            timestep_count (int): Number of diffusion timesteps.
            channel_multipliers (typing.Sequence[int]): Channel multiplier for each resolution level.
            time_embedding_feature_count (typing.Union[int, None]): Timestep embedding feature count.

        Raises:
            ValueError: If the configuration cannot form a valid U-Net.
        """
        super().__init__()
        multipliers = [int(value) for value in channel_multipliers]
        level_count = len(multipliers)

        if level_count < 2:
            raise ValueError("channel_multipliers must contain at least two levels")
        # end if

        if any(value < 1 for value in multipliers):
            raise ValueError("channel_multipliers values must be positive integers")
        # end if

        downsampling_factor = 2 ** (level_count - 1)

        if int(image_resolution) % downsampling_factor != 0:
            raise ValueError("image_resolution must be divisible by the downsampling factor")
        # end if

        if int(feature_map_count) < 1 or int(image_channel_count) < 1 or int(timestep_count) < 1:
            raise ValueError("channel counts and timestep_count must be positive integers")
        # end if

        embedding_count = (
            int(time_embedding_feature_count)
            if time_embedding_feature_count is not None
            else int(feature_map_count) * 4
        )
        channel_counts = [int(feature_map_count) * multiplier for multiplier in multipliers]

        self._image_channel_count = int(image_channel_count)
        self._level_count = level_count
        self._up_stage_count = level_count - 1
        self._activation_checkpointing = False
        """Whether activation checkpointing is enabled for training."""

        timestep_table = build_sinusoidal_timestep_table(int(timestep_count), embedding_count)
        self.register_buffer("_timestep_table", timestep_table)
        self._time_projection = residual.ResidualSequential(
            residual.ResidualLinear(embedding_count, embedding_count, activation_name="leaky"),
            residual.ResidualLinear(embedding_count, embedding_count, activation_name="leaky"),
        )
        self._input_projection = residual.ResidualSequential(
            residual.ResidualConvolution(
                self._image_channel_count,
                channel_counts[0],
                activation_name="leaky",
            )
        )

        down_stages: list[nn.Module] = []
        for level_index in range(level_count):
            input_channels = channel_counts[level_index - 1] if level_index > 0 else channel_counts[0]
            downsampling_factor = 0.5 if level_index < level_count - 1 else 1.0
            down_stages.append(
                ResidualDownStage(
                    input_channels,
                    channel_counts[level_index],
                    embedding_count,
                    downsampling_factor,
                )
            )
        # end for
        self._down_stages = nn.ModuleList(down_stages)

        self._bottleneck_first = TimedResidualConvolutionBlock(
            channel_counts[-1],
            channel_counts[-1],
            embedding_count,
        )
        self._bottleneck_second = TimedResidualConvolutionBlock(
            channel_counts[-1],
            channel_counts[-1],
            embedding_count,
        )
        self._bottleneck_first.set_shortcut_source_count(1)
        self._bottleneck_second.set_shortcut_source_count(3)

        up_stages: list[nn.Module] = []
        for skip_level in range(level_count - 2, -1, -1):
            up_stages.append(
                ResidualUpStage(
                    channel_counts[skip_level + 1],
                    channel_counts[skip_level],
                    embedding_count,
                )
            )
        # end for
        self._up_stages = nn.ModuleList(up_stages)

        self._output_projection = residual.ResidualSequential(
            residual.ResidualConvolution(
                channel_counts[0],
                channel_counts[0],
                activation_name="leaky",
            ),
            residual.ResidualConvolution(
                channel_counts[0],
                self._image_channel_count,
                activation_name="none",
                normalization_scale=1.0,
            ),
        )

    def set_activation_checkpointing(self, enabled: bool) -> None:
        """Set whether training uses activation checkpointing.

        Args:
            enabled (bool): Whether activation checkpointing is enabled.
        """
        self._activation_checkpointing = bool(enabled)

    def forward(self, noisy_images: Tensor, timesteps: Tensor) -> Tensor:
        """Predict the noise in the noisy images.

        Args:
            noisy_images (torch.Tensor): Noisy images with shape `(batch, channels, height, width)`.
            timesteps (torch.Tensor): Zero-based timestep indices with shape `(batch,)`.

        Returns:
            torch.Tensor: Predicted noise with the same shape as the noisy images.
        """
        if not torch.jit.is_scripting() and self._activation_checkpointing and self.training:
            result = self._forward_checkpointed(noisy_images, timesteps)
        else:
            result = self._forward_plain(noisy_images, timesteps)
        return result

    def _forward_plain(self, noisy_images: Tensor, timesteps: Tensor) -> Tensor:
        """Predict noise without activation checkpointing."""
        time_embeddings = self._timestep_table.index_select(0, timesteps)
        time_embeddings = self._time_projection(time_embeddings)

        hidden = self._input_projection(noisy_images)
        skip_features: typing.List[Tensor] = []

        for stage in self._down_stages:
            features, hidden = stage(hidden, time_embeddings)
            skip_features.append(features)
        # end for

        bottleneck_sources: typing.List[Tensor] = [hidden]
        bottleneck_cache: typing.Optional[typing.Dict[int, Tensor]] = None
        if not torch.jit.is_scripting():
            bottleneck_cache = {}
        hidden = self._bottleneck_first(hidden, time_embeddings, bottleneck_sources, bottleneck_cache)
        hidden = self._bottleneck_second(hidden, time_embeddings, bottleneck_sources, bottleneck_cache)

        skip_index = self._level_count - 2
        for stage in self._up_stages:
            hidden = stage(hidden, skip_features[skip_index], time_embeddings)
            skip_index -= 1
        # end for

        result = self._output_projection(hidden)
        return result

    def _forward_checkpointed(self, noisy_images: Tensor, timesteps: Tensor) -> Tensor:
        """Predict noise with non-reentrant activation checkpointing on the U-Net stages."""
        time_embeddings = self._timestep_table.index_select(0, timesteps)
        time_embeddings = self._time_projection(time_embeddings)

        hidden = self._input_projection(noisy_images)
        skip_features: typing.List[Tensor] = []

        for stage in self._down_stages:
            features, hidden = checkpoint(stage, hidden, time_embeddings, use_reentrant=False)
            skip_features.append(features)
        # end for

        bottleneck_sources: typing.List[Tensor] = [hidden]
        bottleneck_cache: typing.Optional[typing.Dict[int, Tensor]] = {}
        hidden = self._bottleneck_first(hidden, time_embeddings, bottleneck_sources, bottleneck_cache)
        hidden = self._bottleneck_second(hidden, time_embeddings, bottleneck_sources, bottleneck_cache)

        skip_index = self._level_count - 2
        for stage in self._up_stages:
            hidden = checkpoint(stage, hidden, skip_features[skip_index], time_embeddings, use_reentrant=False)
            skip_index -= 1
        # end for

        result = self._output_projection(hidden)
        return result
