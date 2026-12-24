"""Diffusion Transformer denoiser with adaLN-Zero and Attention Residuals.

The network design follows the Diffusion Transformer architecture in Peebles and Xie (2022).
Each block uses adaLN-Zero conditioning from the timestep embedding.
The residual stream uses Full Attention Residuals from Kimi Team (2026).
Every source shape mismatch uses n-dimensional linear interpolation to fit the target shape.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import math
import typing

import torch
from torch import Tensor, nn
from torch.nn import functional

from aid_in.dit.libs.modelers import attention_residuals


def build_sinusoidal_timestep_table(timestep_count: int, feature_count: int) -> Tensor:
    """Build a sinusoidal timestep embedding table.

    Args:
        timestep_count (int): Number of timesteps.
        feature_count (int): Even feature count of each embedding.

    Returns:
        torch.Tensor: Table with shape `(timestep_count, feature_count)`.

    Raises:
        ValueError: If `feature_count` is odd or not positive.
    """
    total_timesteps = int(timestep_count)
    total_features = int(feature_count)

    if total_features <= 0 or total_features % 2 != 0:
        raise ValueError("feature_count must be a positive even integer")

    half_count = total_features // 2
    denominator = float(max(half_count - 1, 1))
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(half_count, dtype=torch.float32) / denominator)
    positions = torch.arange(total_timesteps, dtype=torch.float32).unsqueeze(1)
    arguments = positions * frequencies.unsqueeze(0)
    result = torch.cat((torch.sin(arguments), torch.cos(arguments)), dim=1)
    return result


def build_sincos_position_embedding(
    grid_height: int,
    grid_width: int,
    feature_count: int,
) -> Tensor:
    """Build a fixed two-dimensional sine-cosine position embedding.

    The embedding splits the feature dimension between the row and column grids.
    Each grid uses half of its features for sine values and half for cosine values.

    Args:
        grid_height (int): Token grid height.
        grid_width (int): Token grid width.
        feature_count (int): Hidden feature count, divisible by four.

    Returns:
        torch.Tensor: Position embedding with shape `(1, grid_height * grid_width, feature_count)`.

    Raises:
        ValueError: If `feature_count` is not a positive multiple of four.
    """
    total_features = int(feature_count)

    if total_features <= 0 or total_features % 4 != 0:
        raise ValueError("feature_count must be a positive multiple of four")

    quarter_count = total_features // 4
    denominator = float(max(quarter_count - 1, 1))
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(quarter_count, dtype=torch.float32) / denominator)
    row_positions = torch.arange(int(grid_height), dtype=torch.float32).unsqueeze(1)
    column_positions = torch.arange(int(grid_width), dtype=torch.float32).unsqueeze(1)
    row_angles = row_positions * frequencies.unsqueeze(0)
    column_angles = column_positions * frequencies.unsqueeze(0)
    row_embedding = torch.cat((torch.sin(row_angles), torch.cos(row_angles)), dim=1)
    column_embedding = torch.cat((torch.sin(column_angles), torch.cos(column_angles)), dim=1)
    row_count = int(grid_height)
    column_count = int(grid_width)
    row_table = row_embedding.unsqueeze(1).expand(row_count, column_count, total_features // 2)
    column_table = column_embedding.unsqueeze(0).expand(row_count, column_count, total_features // 2)
    table = torch.cat((row_table, column_table), dim=2)
    result = table.reshape(1, row_count * column_count, total_features)
    return result


class PatchEmbedding(nn.Module):
    """Patchify an image tensor into a token sequence with position embeddings.

    Attributes:
        _projection (torch.nn.Conv2d): Patch projection convolution.
    """

    def __init__(
        self,
        image_channel_count: int,
        hidden_size: int,
        patch_size: int,
        image_resolution: int,
    ) -> None:
        """Initialize the patch embedding layer.

        Args:
            image_channel_count (int): Input image channel count.
            hidden_size (int): Transformer hidden size.
            patch_size (int): Patch height and width in pixels.
            image_resolution (int): Input image height and width in pixels.

        Raises:
            ValueError: If the image resolution is not divisible by the patch size.
        """
        super().__init__()
        resolution = int(image_resolution)
        patch = int(patch_size)

        if patch < 1 or resolution < 1 or resolution % patch != 0:
            raise ValueError("image_resolution must be divisible by a positive patch_size")

        grid_height = resolution // patch
        grid_width = resolution // patch
        self._projection = nn.Conv2d(
            int(image_channel_count),
            int(hidden_size),
            kernel_size=patch,
            stride=patch,
        )
        position_embedding = build_sincos_position_embedding(grid_height, grid_width, int(hidden_size))
        self.register_buffer("_position_embedding", position_embedding)

    def forward(self, images: Tensor) -> Tensor:
        """Convert an image batch into a position-encoded token sequence.

        Args:
            images (torch.Tensor): Image tensor with shape `(batch, channels, height, width)`.

        Returns:
            torch.Tensor: Token tensor with shape `(batch, token_count, hidden_size)`.
        """
        projected = self._projection(images)
        tokens = projected.flatten(2).transpose(1, 2)
        result = tokens + self._position_embedding.to(dtype=tokens.dtype)
        return result


class SelfAttention(nn.Module):
    """Multi-head self-attention over a token sequence.

    Attributes:
        _head_count (int): Number of attention heads.
        _head_feature_count (int): Feature count of each head.
        _scale (float): Inverse square root of the head feature count.
        _query_key_value (torch.nn.Linear): Joint query, key, and value projection.
        _output (torch.nn.Linear): Output projection.
    """

    def __init__(self, hidden_size: int, head_count: int) -> None:
        """Initialize the self-attention layer.

        Args:
            hidden_size (int): Hidden feature count.
            head_count (int): Number of attention heads.

        Raises:
            ValueError: If the hidden size is not divisible by the head count.
        """
        super().__init__()
        total_features = int(hidden_size)
        total_heads = int(head_count)

        if total_heads < 1 or total_features < 1 or total_features % total_heads != 0:
            raise ValueError("hidden_size must be divisible by a positive head_count")

        self._head_count = total_heads
        self._head_feature_count = total_features // total_heads
        self._scale = 1.0 / math.sqrt(float(self._head_feature_count))
        self._query_key_value = nn.Linear(total_features, total_features * 3)
        self._output = nn.Linear(total_features, total_features)

    def forward(self, inputs: Tensor) -> Tensor:
        """Apply multi-head self-attention.

        Args:
            inputs (torch.Tensor): Token tensor with shape `(batch, token_count, hidden_size)`.

        Returns:
            torch.Tensor: Attended token tensor with the same shape as the inputs.
        """
        batch_size = int(inputs.shape[0])
        token_count = int(inputs.shape[1])
        total_features = int(inputs.shape[2])
        projected = self._query_key_value(inputs)
        projected = projected.reshape(
            batch_size,
            token_count,
            3,
            self._head_count,
            self._head_feature_count,
        )
        query = projected[:, :, 0, :, :].transpose(1, 2)
        key = projected[:, :, 1, :, :].transpose(1, 2)
        value = projected[:, :, 2, :, :].transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1)) * self._scale
        probabilities = torch.softmax(scores, dim=-1)
        context = torch.matmul(probabilities, value)
        context = context.transpose(1, 2).reshape(batch_size, token_count, total_features)
        result = self._output(context)
        return result


class PointwiseFeedForward(nn.Module):
    """Pointwise feed-forward network with GELU activation.

    Attributes:
        _first (torch.nn.Linear): Input projection.
        _second (torch.nn.Linear): Output projection.
    """

    def __init__(self, hidden_size: int, expansion_ratio: float = 4.0) -> None:
        """Initialize the feed-forward network.

        Args:
            hidden_size (int): Hidden feature count.
            expansion_ratio (float): Hidden expansion ratio of the inner layer.
        """
        super().__init__()
        total_features = int(hidden_size)
        inner_features = max(1, int(round(float(expansion_ratio) * float(total_features))))
        self._first = nn.Linear(total_features, inner_features)
        self._second = nn.Linear(inner_features, total_features)

    def forward(self, inputs: Tensor) -> Tensor:
        """Apply the feed-forward network.

        Args:
            inputs (torch.Tensor): Token tensor with shape `(batch, token_count, hidden_size)`.

        Returns:
            torch.Tensor: Token tensor with the same shape as the inputs.
        """
        hidden = functional.gelu(self._first(inputs), approximate="tanh")
        result = self._second(hidden)
        return result


class DiTBlock(nn.Module):
    """Diffusion Transformer block with adaLN-Zero and Attention Residuals.

    The block derives shift, scale, and gate values from the conditioning vector.
    Attention Residuals aggregate the token embedding and all preceding sublayer outputs.
    The modulation and output projections start at zero so that each block starts as the identity map.

    Attributes:
        _norm_one (torch.nn.LayerNorm): Attention input normalization.
        _norm_two (torch.nn.LayerNorm): Feed-forward input normalization.
        _attention (SelfAttention): Multi-head self-attention.
        _mlp (PointwiseFeedForward): Pointwise feed-forward network.
        _modulation (torch.nn.Linear): AdaLN-Zero modulation projection.
        _attention_residual (AttentionResidual): Attention residual before attention.
        _mlp_residual (AttentionResidual): Attention residual before the feed-forward network.
    """

    def __init__(
        self,
        hidden_size: int,
        head_count: int,
        mlp_ratio: float = 4.0,
        epsilon: float = 1e-6,
    ) -> None:
        """Initialize the Diffusion Transformer block.

        Args:
            hidden_size (int): Hidden feature count.
            head_count (int): Number of attention heads.
            mlp_ratio (float): Hidden expansion ratio of the feed-forward network.
            epsilon (float): Normalization stability constant.
        """
        super().__init__()
        total_features = int(hidden_size)
        self._norm_one = nn.LayerNorm(total_features, elementwise_affine=False, eps=float(epsilon))
        self._norm_two = nn.LayerNorm(total_features, elementwise_affine=False, eps=float(epsilon))
        self._attention = SelfAttention(total_features, int(head_count))
        self._mlp = PointwiseFeedForward(total_features, float(mlp_ratio))
        self._modulation = nn.Linear(total_features, total_features * 6)
        self._modulation._preserve_initialization = True
        nn.init.zeros_(self._modulation.weight)
        nn.init.zeros_(self._modulation.bias)
        self._attention_residual = attention_residuals.AttentionResidual(total_features, float(epsilon))
        self._mlp_residual = attention_residuals.AttentionResidual(total_features, float(epsilon))

    def forward(
        self,
        sources: typing.List[Tensor],
        reference: Tensor,
        conditioning: Tensor,
    ) -> typing.Tuple[Tensor, Tensor]:
        """Apply the block and return the attention and feed-forward outputs.

        Args:
            sources (list of torch.Tensor): Token embedding and preceding sublayer outputs.
            reference (torch.Tensor): Token tensor that defines the target shape.
            conditioning (torch.Tensor): Timestep conditioning with shape `(batch, hidden_size)`.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Attention output and feed-forward output.
        """
        batch_size = int(conditioning.shape[0])
        total_features = int(conditioning.shape[1])
        modulation = self._modulation(functional.silu(conditioning))
        modulation = modulation.reshape(batch_size, 6, total_features)
        shift_attention = modulation[:, 0, :].unsqueeze(1)
        scale_attention = modulation[:, 1, :].unsqueeze(1)
        gate_attention = modulation[:, 2, :].unsqueeze(1)
        shift_mlp = modulation[:, 3, :].unsqueeze(1)
        scale_mlp = modulation[:, 4, :].unsqueeze(1)
        gate_mlp = modulation[:, 5, :].unsqueeze(1)

        attention_input = self._attention_residual(sources, reference)
        normalized_attention = self._norm_one(attention_input) * (1.0 + scale_attention) + shift_attention
        attention_output = self._attention(normalized_attention) * gate_attention

        mlp_sources: typing.List[Tensor] = []
        for source in sources:
            mlp_sources.append(source)
        mlp_sources.append(attention_output)
        mlp_input = self._mlp_residual(mlp_sources, reference)
        normalized_mlp = self._norm_two(mlp_input) * (1.0 + scale_mlp) + shift_mlp
        mlp_output = self._mlp(normalized_mlp) * gate_mlp
        result = attention_output, mlp_output
        return result


class DiTDenoiser(nn.Module):
    """Diffusion Transformer denoiser with adaLN-Zero conditioning and Attention Residuals.

    The denoiser patchifies a noisy image, processes the token sequence with Diffusion Transformer blocks,
    aggregates the depth sources with a final Attention Residual, and unpatchifies the prediction.
    The output has the same shape as the input image batch.

    Attributes:
        _patch_size (int): Patch height and width in pixels.
        _image_channel_count (int): Image channel count.
        _grid_height (int): Token grid height.
        _grid_width (int): Token grid width.
        _blocks (torch.nn.ModuleList): Diffusion Transformer blocks.
        _final_residual (AttentionResidual): Final depth aggregation layer.
        _final_norm (torch.nn.LayerNorm): Final normalization layer.
        _final_modulation (torch.nn.Linear): Final shift and scale projection.
        _final_layer (torch.nn.Linear): Final token decoder with zero initialization.
    """

    def __init__(
        self,
        image_channel_count: int,
        image_resolution: int,
        patch_size: int,
        hidden_size: int,
        depth: int,
        head_count: int,
        mlp_ratio: float = 4.0,
        timestep_count: int = 1000,
        time_embedding_feature_count: int = 256,
    ) -> None:
        """Initialize the Diffusion Transformer denoiser.

        Args:
            image_channel_count (int): Image channel count.
            image_resolution (int): Input and output image resolution in pixels.
            patch_size (int): Patch height and width in pixels.
            hidden_size (int): Transformer hidden size.
            depth (int): Number of Diffusion Transformer blocks.
            head_count (int): Number of attention heads.
            mlp_ratio (float): Hidden expansion ratio of each feed-forward network.
            timestep_count (int): Number of diffusion timesteps.
            time_embedding_feature_count (int): Sinusoidal timestep embedding feature count.

        Raises:
            ValueError: If the configuration cannot form a valid Diffusion Transformer.
        """
        super().__init__()
        total_features = int(hidden_size)
        total_depth = int(depth)
        total_timesteps = int(timestep_count)
        embedding_features = int(time_embedding_feature_count)
        resolution = int(image_resolution)
        patch = int(patch_size)

        if total_features < 1 or total_depth < 1 or total_timesteps < 1:
            raise ValueError("hidden_size, depth, and timestep_count must be positive integers")
        if embedding_features <= 0 or embedding_features % 2 != 0:
            raise ValueError("time_embedding_feature_count must be a positive even integer")
        if patch < 1 or resolution < 1 or resolution % patch != 0:
            raise ValueError("image_resolution must be divisible by a positive patch_size")

        self._patch_size = patch
        self._image_channel_count = int(image_channel_count)
        self._hidden_size = total_features
        self._grid_height = resolution // patch
        self._grid_width = resolution // patch

        timestep_table = build_sinusoidal_timestep_table(total_timesteps, embedding_features)
        self.register_buffer("_timestep_table", timestep_table)
        self._time_embedding = nn.Sequential(
            nn.Linear(embedding_features, total_features),
            nn.SiLU(),
            nn.Linear(total_features, total_features),
            nn.SiLU(),
        )
        self._input_projection = PatchEmbedding(
            self._image_channel_count,
            total_features,
            patch,
            resolution,
        )

        blocks: typing.List[nn.Module] = []
        for _ in range(total_depth):
            blocks.append(DiTBlock(total_features, int(head_count), float(mlp_ratio)))
        self._blocks = nn.ModuleList(blocks)

        self._final_residual = attention_residuals.AttentionResidual(total_features)
        self._final_norm = nn.LayerNorm(total_features, elementwise_affine=False, eps=1e-6)
        self._final_modulation = nn.Linear(total_features, total_features * 2)
        self._final_layer = nn.Linear(
            total_features,
            patch * patch * self._image_channel_count,
        )
        self._final_layer._preserve_initialization = True
        nn.init.zeros_(self._final_layer.weight)
        nn.init.zeros_(self._final_layer.bias)

    def forward(self, noisy_images: Tensor, timesteps: Tensor) -> Tensor:
        """Predict the noise in the noisy images.

        Args:
            noisy_images (torch.Tensor): Noisy images with shape `(batch, channels, height, width)`.
            timesteps (torch.Tensor): Zero-based timestep indices with shape `(batch,)`.

        Returns:
            torch.Tensor: Predicted noise with the same shape as the noisy images.
        """
        batch_size = int(noisy_images.shape[0])
        total_features = self._hidden_size
        conditioning = self._timestep_table.index_select(0, timesteps)
        conditioning = self._time_embedding(conditioning)

        tokens = self._input_projection(noisy_images)
        reference = tokens
        sources: typing.List[Tensor] = [tokens]

        for block in self._blocks:
            attention_output, mlp_output = block(sources, reference, conditioning)
            sources.append(attention_output)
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
