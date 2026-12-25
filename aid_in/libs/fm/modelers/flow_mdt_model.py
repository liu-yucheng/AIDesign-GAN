"""MDT-style flow matching transformer with AdaLN-Zero and Attention Residuals.

The encoder-decoder design follows the Multimodal Diffusion Transformer (MDT) in Reuss et al. (2024).
The decoder blocks use AdaLN-Zero conditioning from Peebles and Xie (2022).
The residual depth aggregation uses Full Attention Residuals from Kimi Team (2026).
The network takes an interpolant state and a continuous flow time and predicts the velocity field.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import typing

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

from aid_in.libs.fm.modelers import attention_residuals, dit_model, mdt_model


def build_time_embedding(times: Tensor, feature_count: int) -> Tensor:
    """Build sinusoidal embeddings for continuous flow times.

    Args:
        times (torch.Tensor): Continuous times in the unit interval with shape `(batch,)`.
        feature_count (int): Even feature count of each embedding.

    Returns:
        torch.Tensor: Embeddings with shape `(batch, feature_count)`.
    """
    result = mdt_model.build_continuous_sinusoidal_embedding(times, feature_count)
    return result


class FlowMDTDenoiser(nn.Module):
    """MDT Diffusion Transformer velocity predictor for flow matching.

    Attributes:
        _patch_size (int): Patch height and width in pixels.
        _image_channel_count (int): Image channel count.
        _hidden_size (int): Transformer hidden size.
        _embedding_feature_count (int): Sinusoidal time embedding feature count.
        _grid_height (int): Patch grid height.
        _grid_width (int): Patch grid width.
    """

    def __init__(
        self,
        image_channel_count: int,
        image_resolution: int,
        patch_size: int,
        hidden_size: int,
        encoder_depth: int,
        decoder_depth: int,
        head_count: int,
        mlp_ratio: float = 4.0,
        time_embedding_feature_count: int = 256,
    ) -> None:
        """Initialize the flow matching MDT transformer.

        Args:
            image_channel_count (int): Image channel count.
            image_resolution (int): Input and output image resolution in pixels.
            patch_size (int): Patch height and width in pixels.
            hidden_size (int): Transformer hidden size.
            encoder_depth (int): Number of MDT encoder blocks.
            decoder_depth (int): Number of MDT decoder blocks.
            head_count (int): Number of attention heads.
            mlp_ratio (float): Feed-forward hidden expansion ratio.
            time_embedding_feature_count (int): Sinusoidal time embedding feature count.

        Raises:
            ValueError: If the configuration cannot form a valid model.
        """
        super().__init__()
        total_features = int(hidden_size)
        encoder_layers = int(encoder_depth)
        decoder_layers = int(decoder_depth)
        embedding_features = int(time_embedding_feature_count)
        resolution = int(image_resolution)
        patch = int(patch_size)

        if total_features < 1 or encoder_layers < 1 or decoder_layers < 1:
            raise ValueError("hidden_size, encoder_depth, and decoder_depth must be positive integers")
        if embedding_features <= 0 or embedding_features % 2 != 0:
            raise ValueError("time_embedding_feature_count must be a positive even integer")
        if patch < 1 or resolution < 1 or resolution % patch != 0:
            raise ValueError("image_resolution must be divisible by a positive patch_size")

        self._patch_size = patch
        self._image_channel_count = int(image_channel_count)
        self._hidden_size = total_features
        self._embedding_feature_count = embedding_features
        self._grid_height = resolution // patch
        self._grid_width = resolution // patch
        self._activation_checkpointing = False
        """Whether activation checkpointing is enabled for training."""

        self._input_projection = dit_model.PatchEmbedding(
            self._image_channel_count,
            total_features,
            patch,
            resolution,
        )
        self._time_embedding = nn.Sequential(
            nn.Linear(embedding_features, total_features),
            nn.SiLU(),
            nn.Linear(total_features, total_features),
            nn.SiLU(),
        )
        self._encoder = mdt_model.MDTEncoder(total_features, encoder_layers, int(head_count), float(mlp_ratio))

        decoder_blocks: typing.List[nn.Module] = []
        for _ in range(decoder_layers):
            decoder_blocks.append(mdt_model.MDTDecoderBlock(total_features, int(head_count), float(mlp_ratio)))
        self._decoder_blocks = nn.ModuleList(decoder_blocks)

        self._final_residual = attention_residuals.AttentionResidual(total_features)
        self._final_norm = nn.LayerNorm(total_features, elementwise_affine=False, eps=1e-6)
        self._final_modulation = nn.Linear(total_features, total_features * 2)
        self._final_layer = nn.Linear(total_features, patch * patch * self._image_channel_count)
        self._final_layer._preserve_initialization = True
        nn.init.zeros_(self._final_layer.weight)
        nn.init.zeros_(self._final_layer.bias)

    def set_activation_checkpointing(self, enabled: bool) -> None:
        """Set whether training uses activation checkpointing.

        Args:
            enabled (bool): Whether activation checkpointing is enabled.
        """
        self._activation_checkpointing = bool(enabled)

    def forward(self, noisy_images: Tensor, times: Tensor) -> Tensor:
        """Predict the velocity field for an interpolant state and a flow time.

        Args:
            noisy_images (torch.Tensor): Interpolant states with shape `(batch, channels, height, width)`.
            times (torch.Tensor): Continuous times in the unit interval with shape `(batch,)`.

        Returns:
            torch.Tensor: Predicted velocities with the same shape as the interpolant states.
        """
        if not torch.jit.is_scripting() and self._activation_checkpointing and self.training:
            result = self._forward_checkpointed(noisy_images, times)
        else:
            result = self._forward_plain(noisy_images, times)
        return result

    def _forward_plain(self, noisy_images: Tensor, times: Tensor) -> Tensor:
        """Predict velocities without activation checkpointing."""
        batch_size = int(noisy_images.shape[0])
        total_features = self._hidden_size
        flow_times = times.to(device=noisy_images.device, dtype=torch.float32)

        conditioning_embedding = build_time_embedding(flow_times, self._embedding_feature_count)
        conditioning = self._time_embedding(conditioning_embedding)

        tokens = self._input_projection(noisy_images)
        memory = self._encoder(tokens)
        reference = tokens
        sources: typing.List[Tensor] = [tokens]
        for block in self._decoder_blocks:
            self_output, cross_output, mlp_output = block(sources, reference, memory, conditioning)
            sources.append(self_output)
            sources.append(cross_output)
            sources.append(mlp_output)

        hidden = self._final_residual(sources, reference)
        final_modulation = self._final_modulation(functional.silu(conditioning))
        final_modulation = final_modulation.reshape(batch_size, 2, total_features)
        final_shift = final_modulation[:, 0, :].unsqueeze(1)
        final_scale = final_modulation[:, 1, :].unsqueeze(1)
        hidden = self._final_norm(hidden) * (1.0 + final_scale) + final_shift

        hidden = self._final_layer(hidden)
        patch = self._patch_size
        grid_height = self._grid_height
        grid_width = self._grid_width
        channels = self._image_channel_count
        hidden = hidden.reshape(batch_size, grid_height, grid_width, patch, patch, channels)
        hidden = hidden.permute(0, 5, 1, 3, 2, 4)
        result = hidden.reshape(batch_size, channels, grid_height * patch, grid_width * patch)
        return result

    def _forward_checkpointed(self, noisy_images: Tensor, times: Tensor) -> Tensor:
        """Predict velocities with checkpointed decoder blocks."""
        batch_size = int(noisy_images.shape[0])
        total_features = self._hidden_size
        flow_times = times.to(device=noisy_images.device, dtype=torch.float32)

        conditioning_embedding = build_time_embedding(flow_times, self._embedding_feature_count)
        conditioning = self._time_embedding(conditioning_embedding)

        tokens = self._input_projection(noisy_images)
        memory = self._encoder(tokens)
        reference = tokens
        sources: typing.List[Tensor] = [tokens]
        for block in self._decoder_blocks:
            outputs = checkpoint(
                block,
                tuple(sources),
                reference,
                memory,
                conditioning,
                use_reentrant=False,
            )
            self_output, cross_output, mlp_output = outputs
            sources.append(self_output)
            sources.append(cross_output)
            sources.append(mlp_output)

        hidden = self._final_residual(sources, reference)
        final_modulation = self._final_modulation(functional.silu(conditioning))
        final_modulation = final_modulation.reshape(batch_size, 2, total_features)
        final_shift = final_modulation[:, 0, :].unsqueeze(1)
        final_scale = final_modulation[:, 1, :].unsqueeze(1)
        hidden = self._final_norm(hidden) * (1.0 + final_scale) + final_shift

        hidden = self._final_layer(hidden)
        patch = self._patch_size
        grid_height = self._grid_height
        grid_width = self._grid_width
        channels = self._image_channel_count
        hidden = hidden.reshape(batch_size, grid_height, grid_width, patch, patch, channels)
        hidden = hidden.permute(0, 5, 1, 3, 2, 4)
        result = hidden.reshape(batch_size, channels, grid_height * patch, grid_width * patch)
        return result
