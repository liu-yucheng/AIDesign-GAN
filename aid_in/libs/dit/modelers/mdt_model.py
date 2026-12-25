"""MDT-style Diffusion Transformer denoiser with adaLN-Zero and Attention Residuals.

The encoder-decoder design follows the Multimodal Diffusion Transformer (MDT) in Reuss et al. (2024).
The denoising decoder uses AdaLN-Zero conditioning from the Diffusion Transformer in Peebles and Xie (2022).
The residual depth aggregation uses Full Attention Residuals from Kimi Team (2026).
The model applies Karras noise preconditioning and predicts the denoised image.
Every source shape mismatch uses n-dimensional linear interpolation to fit the target shape.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import math
import typing

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

from aid_in.libs.dit.modelers import attention_residuals, dit_model


def build_continuous_sinusoidal_embedding(noise_levels: Tensor, feature_count: int) -> Tensor:
    """Build sinusoidal embeddings for continuous noise levels.

    Args:
        noise_levels (torch.Tensor): Continuous noise levels with shape `(batch,)`.
        feature_count (int): Even feature count of each embedding.

    Returns:
        torch.Tensor: Embeddings with shape `(batch, feature_count)`.

    Raises:
        ValueError: If `feature_count` is odd or not positive.
    """
    total_features = int(feature_count)
    if total_features <= 0 or total_features % 2 != 0:
        raise ValueError("feature_count must be a positive even integer")

    half_count = total_features // 2
    denominator = float(max(half_count - 1, 1))
    position_indices = torch.arange(half_count, dtype=noise_levels.dtype, device=noise_levels.device)
    frequencies = torch.exp(-math.log(10000.0) * position_indices / denominator)
    positions = noise_levels.to(torch.float32).unsqueeze(1) * 1000.0
    angles = positions * frequencies.unsqueeze(0)
    result = torch.cat((torch.sin(angles), torch.cos(angles)), dim=1)
    return result


class MDTEncoderBlock(nn.Module):
    """MDT encoder transformer block with Attention Residuals.

    Attributes:
        _norm_one (torch.nn.LayerNorm): Attention input normalization.
        _norm_two (torch.nn.LayerNorm): Feed-forward input normalization.
        _attention (dit_model.SelfAttention): Self-attention layer.
        _mlp (dit_model.PointwiseFeedForward): Feed-forward network.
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
        """Initialize the MDT encoder block.

        Args:
            hidden_size (int): Hidden feature count.
            head_count (int): Number of attention heads.
            mlp_ratio (float): Feed-forward hidden expansion ratio.
            epsilon (float): Normalization stability constant.
        """
        super().__init__()
        total_features = int(hidden_size)
        self._norm_one = nn.LayerNorm(total_features, elementwise_affine=False, eps=float(epsilon))
        self._norm_two = nn.LayerNorm(total_features, elementwise_affine=False, eps=float(epsilon))
        self._attention = dit_model.SelfAttention(total_features, int(head_count))
        self._mlp = dit_model.PointwiseFeedForward(total_features, float(mlp_ratio))
        self._attention_residual = attention_residuals.AttentionResidual(total_features, float(epsilon))
        self._mlp_residual = attention_residuals.AttentionResidual(total_features, float(epsilon))

    def forward(
        self,
        sources: typing.List[Tensor],
        reference: Tensor,
    ) -> typing.Tuple[Tensor, Tensor]:
        """Apply the encoder block and return attention and feed-forward outputs.

        Args:
            sources (list of torch.Tensor): Token embedding and preceding sublayer outputs.
            reference (torch.Tensor): Token tensor that defines the target shape.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Attention output and feed-forward output.
        """
        attention_input = self._attention_residual(sources, reference)
        attention_output = self._attention(self._norm_one(attention_input))

        mlp_sources: typing.List[Tensor] = []
        for source in sources:
            mlp_sources.append(source)
        mlp_sources.append(attention_output)
        mlp_input = self._mlp_residual(mlp_sources, reference)
        mlp_output = self._mlp(self._norm_two(mlp_input))
        result = attention_output, mlp_output
        return result


class MDTEncoder(nn.Module):
    """MDT encoder that converts observation tokens into latent context tokens.

    Attributes:
        _blocks (torch.nn.ModuleList): Encoder transformer blocks.
        _final_residual (AttentionResidual): Final Attention Residual layer.
    """

    def __init__(
        self,
        hidden_size: int,
        layer_count: int,
        head_count: int,
        mlp_ratio: float = 4.0,
        epsilon: float = 1e-6,
    ) -> None:
        """Initialize the MDT encoder.

        Args:
            hidden_size (int): Hidden feature count.
            layer_count (int): Number of encoder blocks.
            head_count (int): Number of attention heads.
            mlp_ratio (float): Feed-forward hidden expansion ratio.
            epsilon (float): Normalization stability constant.

        Raises:
            ValueError: If the hidden size or layer count is not positive.
        """
        super().__init__()
        total_features = int(hidden_size)
        total_layers = int(layer_count)
        if total_features < 1 or total_layers < 1:
            raise ValueError("hidden_size and layer_count must be positive integers")

        blocks: typing.List[nn.Module] = []
        for _ in range(total_layers):
            blocks.append(MDTEncoderBlock(total_features, int(head_count), float(mlp_ratio), float(epsilon)))
        self._blocks = nn.ModuleList(blocks)
        self._final_residual = attention_residuals.AttentionResidual(total_features, float(epsilon))

    def forward(self, tokens: Tensor) -> Tensor:
        """Encode tokens into latent context tokens.

        Args:
            tokens (torch.Tensor): Token tensor with shape `(batch, token_count, hidden_size)`.

        Returns:
            torch.Tensor: Latent context tokens with the same shape.
        """
        reference = tokens
        sources: typing.List[Tensor] = [tokens]
        for block in self._blocks:
            attention_output, mlp_output = block(sources, reference)
            sources.append(attention_output)
            sources.append(mlp_output)
        result = self._final_residual(sources, reference)
        return result


class CrossAttention(nn.Module):
    """Multi-head cross-attention from decoder tokens to encoder memory tokens.

    Attributes:
        _head_count (int): Number of attention heads.
        _head_feature_count (int): Feature count of each head.
        _scale (float): Inverse square root of the head feature count.
        _query (torch.nn.Linear): Query projection for decoder tokens.
        _key_value (torch.nn.Linear): Joint key and value projection for memory tokens.
        _output (torch.nn.Linear): Output projection.
    """

    def __init__(self, hidden_size: int, head_count: int) -> None:
        """Initialize the cross-attention layer.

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
        self._query = nn.Linear(total_features, total_features)
        self._key_value = nn.Linear(total_features, total_features * 2)
        self._output = nn.Linear(total_features, total_features)

    def forward(self, inputs: Tensor, memory: Tensor) -> Tensor:
        """Apply multi-head cross-attention.

        Args:
            inputs (torch.Tensor): Decoder tokens with shape `(batch, query_count, hidden_size)`.
            memory (torch.Tensor): Encoder tokens with shape `(batch, memory_count, hidden_size)`.

        Returns:
            torch.Tensor: Attended tokens with the same shape as the inputs.
        """
        batch_size = int(inputs.shape[0])
        query_count = int(inputs.shape[1])
        memory_count = int(memory.shape[1])
        total_features = int(inputs.shape[2])

        query = self._query(inputs).reshape(
            batch_size,
            query_count,
            self._head_count,
            self._head_feature_count,
        )
        query = query.transpose(1, 2)
        key_value = self._key_value(memory).reshape(
            batch_size,
            memory_count,
            2,
            self._head_count,
            self._head_feature_count,
        )
        key = key_value[:, :, 0, :, :].transpose(1, 2)
        value = key_value[:, :, 1, :, :].transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1)) * self._scale
        probabilities = torch.softmax(scores, dim=-1)
        context = torch.matmul(probabilities, value)
        context = context.transpose(1, 2).reshape(batch_size, query_count, total_features)
        result = self._output(context)
        return result


class MDTDecoderBlock(nn.Module):
    """MDT diffusion decoder block with AdaLN-Zero and Attention Residuals.

    The block conditions on the noise level with AdaLN-Zero modulation for self-attention, cross-attention,
    and the feed-forward network.
    Attention Residuals aggregate the decoder token embedding and all preceding sublayer outputs.

    Attributes:
        _self_norm (torch.nn.LayerNorm): Self-attention input normalization.
        _cross_norm (torch.nn.LayerNorm): Cross-attention input normalization.
        _mlp_norm (torch.nn.LayerNorm): Feed-forward input normalization.
        _self_attention (dit_model.SelfAttention): Self-attention layer.
        _cross_attention (CrossAttention): Cross-attention layer.
        _mlp (dit_model.PointwiseFeedForward): Feed-forward network.
        _modulation (torch.nn.Linear): AdaLN-Zero modulation projection for three sublayers.
        _self_residual (AttentionResidual): Attention residual before self-attention.
        _cross_residual (AttentionResidual): Attention residual before cross-attention.
        _mlp_residual (AttentionResidual): Attention residual before the feed-forward network.
    """

    def __init__(
        self,
        hidden_size: int,
        head_count: int,
        mlp_ratio: float = 4.0,
        epsilon: float = 1e-6,
    ) -> None:
        """Initialize the MDT decoder block.

        Args:
            hidden_size (int): Hidden feature count.
            head_count (int): Number of attention heads.
            mlp_ratio (float): Feed-forward hidden expansion ratio.
            epsilon (float): Normalization stability constant.
        """
        super().__init__()
        total_features = int(hidden_size)
        self._self_norm = nn.LayerNorm(total_features, elementwise_affine=False, eps=float(epsilon))
        self._cross_norm = nn.LayerNorm(total_features, elementwise_affine=False, eps=float(epsilon))
        self._mlp_norm = nn.LayerNorm(total_features, elementwise_affine=False, eps=float(epsilon))
        self._self_attention = dit_model.SelfAttention(total_features, int(head_count))
        self._cross_attention = CrossAttention(total_features, int(head_count))
        self._mlp = dit_model.PointwiseFeedForward(total_features, float(mlp_ratio))
        self._modulation = nn.Linear(total_features, total_features * 9)
        self._modulation._preserve_initialization = True
        nn.init.zeros_(self._modulation.weight)
        nn.init.zeros_(self._modulation.bias)
        self._self_residual = attention_residuals.AttentionResidual(total_features, float(epsilon))
        self._cross_residual = attention_residuals.AttentionResidual(total_features, float(epsilon))
        self._mlp_residual = attention_residuals.AttentionResidual(total_features, float(epsilon))

    def forward(
        self,
        sources: typing.List[Tensor],
        reference: Tensor,
        memory: Tensor,
        conditioning: Tensor,
    ) -> typing.Tuple[Tensor, Tensor, Tensor]:
        """Apply the decoder block and return three sublayer outputs.

        Args:
            sources (list of torch.Tensor): Token embedding and preceding sublayer outputs.
            reference (torch.Tensor): Token tensor that defines the target shape.
            memory (torch.Tensor): Encoder latent context tokens.
            conditioning (torch.Tensor): Noise-level conditioning with shape `(batch, hidden_size)`.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Self-attention, cross-attention,
            and feed-forward outputs.
        """
        batch_size = int(conditioning.shape[0])
        total_features = int(conditioning.shape[1])
        modulation = self._modulation(functional.silu(conditioning))
        modulation = modulation.reshape(batch_size, 9, total_features)
        shift_self = modulation[:, 0, :].unsqueeze(1)
        scale_self = modulation[:, 1, :].unsqueeze(1)
        gate_self = modulation[:, 2, :].unsqueeze(1)
        shift_cross = modulation[:, 3, :].unsqueeze(1)
        scale_cross = modulation[:, 4, :].unsqueeze(1)
        gate_cross = modulation[:, 5, :].unsqueeze(1)
        shift_mlp = modulation[:, 6, :].unsqueeze(1)
        scale_mlp = modulation[:, 7, :].unsqueeze(1)
        gate_mlp = modulation[:, 8, :].unsqueeze(1)

        self_input = self._self_residual(sources, reference)
        self_normalized = self._self_norm(self_input) * (1.0 + scale_self) + shift_self
        self_output = self._self_attention(self_normalized) * gate_self

        after_self: typing.List[Tensor] = []
        for source in sources:
            after_self.append(source)
        after_self.append(self_output)
        cross_input = self._cross_residual(after_self, reference)
        cross_normalized = self._cross_norm(cross_input) * (1.0 + scale_cross) + shift_cross
        cross_output = self._cross_attention(cross_normalized, memory) * gate_cross

        after_cross: typing.List[Tensor] = []
        for source in after_self:
            after_cross.append(source)
        after_cross.append(cross_output)
        mlp_input = self._mlp_residual(after_cross, reference)
        mlp_normalized = self._mlp_norm(mlp_input) * (1.0 + scale_mlp) + shift_mlp
        mlp_output = self._mlp(mlp_normalized) * gate_mlp
        result = self_output, cross_output, mlp_output
        return result


class MDTDenoiser(nn.Module):
    """MDT-style Diffusion Transformer denoiser with Karras preconditioning.

    The network patchifies a noisy image, encodes observation tokens with an MDT encoder,
    denoises the tokens with an MDT decoder with AdaLN-Zero and Attention Residuals,
    and unpatchifies the prediction.
    The forward pass applies the Karras preconditioning functions and returns the denoised image.

    Attributes:
        _patch_size (int): Patch height and width in pixels.
        _image_channel_count (int): Image channel count.
        _hidden_size (int): Transformer hidden size.
        _grid_height (int): Token grid height.
        _grid_width (int): Token grid width.
        _sigma_min (float): Minimum noise level.
        _sigma_max (float): Maximum noise level.
        _sigma_data (float): Standard deviation of the training data.
        _encoder (MDTEncoder): MDT encoder.
        _decoder_blocks (torch.nn.ModuleList): MDT decoder blocks.
        _final_residual (AttentionResidual): Final Attention Residual layer.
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
        encoder_depth: int,
        decoder_depth: int,
        head_count: int,
        mlp_ratio: float = 4.0,
        time_embedding_feature_count: int = 256,
        sigma_min: float = 0.001,
        sigma_max: float = 80.0,
        sigma_data: float = 0.5,
    ) -> None:
        """Initialize the MDT Diffusion Transformer denoiser.

        Args:
            image_channel_count (int): Image channel count.
            image_resolution (int): Input and output image resolution in pixels.
            patch_size (int): Patch height and width in pixels.
            hidden_size (int): Transformer hidden size.
            encoder_depth (int): Number of MDT encoder blocks.
            decoder_depth (int): Number of MDT decoder blocks.
            head_count (int): Number of attention heads.
            mlp_ratio (float): Feed-forward hidden expansion ratio.
            time_embedding_feature_count (int): Sinusoidal noise embedding feature count.
            sigma_min (float): Minimum noise level.
            sigma_max (float): Maximum noise level.
            sigma_data (float): Standard deviation of the training data.

        Raises:
            ValueError: If the configuration cannot form a valid MDT denoiser.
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
        if float(sigma_min) <= 0.0 or float(sigma_max) <= float(sigma_min) or float(sigma_data) <= 0.0:
            raise ValueError("sigma_min, sigma_max, and sigma_data must form a positive increasing range")

        self._patch_size = patch
        self._image_channel_count = int(image_channel_count)
        self._hidden_size = total_features
        self._embedding_feature_count = embedding_features
        self._grid_height = resolution // patch
        self._grid_width = resolution // patch
        self._sigma_min = float(sigma_min)
        self._sigma_max = float(sigma_max)
        self._sigma_data = float(sigma_data)
        self._activation_checkpointing = False
        """Whether activation checkpointing is enabled for training."""

        self._input_projection = dit_model.PatchEmbedding(
            self._image_channel_count,
            total_features,
            patch,
            resolution,
        )
        self._noise_embedding = nn.Sequential(
            nn.Linear(embedding_features, total_features),
            nn.SiLU(),
            nn.Linear(total_features, total_features),
            nn.SiLU(),
        )
        self._encoder = MDTEncoder(total_features, encoder_layers, int(head_count), float(mlp_ratio))

        decoder_blocks: typing.List[nn.Module] = []
        for _ in range(decoder_layers):
            decoder_blocks.append(MDTDecoderBlock(total_features, int(head_count), float(mlp_ratio)))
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

    def forward(self, noisy_images: Tensor, noise_levels: Tensor) -> Tensor:
        """Predict the denoised image with Karras preconditioning.

        Args:
            noisy_images (torch.Tensor): Noisy images with shape `(batch, channels, height, width)`.
            noise_levels (torch.Tensor): Continuous noise levels with shape `(batch,)`.

        Returns:
            torch.Tensor: Predicted clean images with the same shape as the noisy images.
        """
        if not torch.jit.is_scripting() and self._activation_checkpointing and self.training:
            result = self._forward_checkpointed(noisy_images, noise_levels)
        else:
            result = self._forward_plain(noisy_images, noise_levels)
        return result

    def _forward_plain(self, noisy_images: Tensor, noise_levels: Tensor) -> Tensor:
        """Predict clean images without activation checkpointing."""
        batch_size = int(noisy_images.shape[0])
        total_features = self._hidden_size
        sigmas = noise_levels.to(device=noisy_images.device, dtype=torch.float32)
        sigma_squared = sigmas * sigmas
        data_squared = self._sigma_data * self._sigma_data
        sigma_sum = sigma_squared + data_squared
        c_in = torch.rsqrt(sigma_sum)
        c_skip = data_squared / sigma_sum
        c_out = sigmas * self._sigma_data * torch.rsqrt(sigma_sum)
        c_noise = 0.25 * torch.log(torch.clamp(sigmas, min=1e-8))

        scaled_images = noisy_images * c_in.reshape(batch_size, 1, 1, 1)
        conditioning_embedding = build_continuous_sinusoidal_embedding(c_noise, self._embedding_feature_count)
        conditioning = self._noise_embedding(conditioning_embedding)

        tokens = self._input_projection(scaled_images)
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
        decoded = hidden.reshape(batch_size, channels, grid_height * patch, grid_width * patch)
        skip_scale = c_skip.reshape(batch_size, 1, 1, 1)
        out_scale = c_out.reshape(batch_size, 1, 1, 1)
        result = skip_scale * noisy_images + out_scale * decoded
        return result

    def _forward_checkpointed(self, noisy_images: Tensor, noise_levels: Tensor) -> Tensor:
        """Predict clean images with checkpointed decoder blocks."""
        batch_size = int(noisy_images.shape[0])
        total_features = self._hidden_size
        sigmas = noise_levels.to(device=noisy_images.device, dtype=torch.float32)
        sigma_squared = sigmas * sigmas
        data_squared = self._sigma_data * self._sigma_data
        sigma_sum = sigma_squared + data_squared
        c_in = torch.rsqrt(sigma_sum)
        c_skip = data_squared / sigma_sum
        c_out = sigmas * self._sigma_data * torch.rsqrt(sigma_sum)
        c_noise = 0.25 * torch.log(torch.clamp(sigmas, min=1e-8))

        scaled_images = noisy_images * c_in.reshape(batch_size, 1, 1, 1)
        conditioning_embedding = build_continuous_sinusoidal_embedding(c_noise, self._embedding_feature_count)
        conditioning = self._noise_embedding(conditioning_embedding)

        tokens = self._input_projection(scaled_images)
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
        decoded = hidden.reshape(batch_size, channels, grid_height * patch, grid_width * patch)
        skip_scale = c_skip.reshape(batch_size, 1, 1, 1)
        out_scale = c_out.reshape(batch_size, 1, 1, 1)
        result = skip_scale * noisy_images + out_scale * decoded
        return result
