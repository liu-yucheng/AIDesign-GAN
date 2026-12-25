"""Modelers.

Neural network modelers and helper classes.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aid_in.libs.dit.modelers import attention_residuals, denoiser_modeler, dit_model, interpolation, mdt_model

AttentionResidual = attention_residuals.AttentionResidual
"""Attention Residual module for depth-wise source aggregation."""
CrossAttention = mdt_model.CrossAttention
"""Multi-head cross-attention module for MDT decoders."""
DenoiserModeler = denoiser_modeler.DenoiserModeler
"""Denoiser modeler class."""
DiTBlock = dit_model.DiTBlock
"""Diffusion Transformer block with adaLN-Zero and Attention Residuals."""
DiTDenoiser = dit_model.DiTDenoiser
"""Diffusion Transformer denoiser class."""
MDTDecoderBlock = mdt_model.MDTDecoderBlock
"""MDT decoder block with AdaLN-Zero and Attention Residuals."""
MDTDenoiser = mdt_model.MDTDenoiser
"""MDT Diffusion Transformer denoiser with Karras preconditioning."""
MDTEncoder = mdt_model.MDTEncoder
"""MDT encoder transformer."""
MDTEncoderBlock = mdt_model.MDTEncoderBlock
"""MDT encoder block with Attention Residuals."""
PatchEmbedding = dit_model.PatchEmbedding
"""Patch embedding module for Diffusion Transformers."""
SelfAttention = dit_model.SelfAttention
"""Multi-head self-attention module."""
linearly_interpolate_tensor = interpolation.linearly_interpolate_tensor
"""N-dimensional linear interpolation helper."""
