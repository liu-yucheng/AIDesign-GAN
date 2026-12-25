"""Modelers.

Neural network modelers and helper classes.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aid_in.libs.ddpm.modelers import denoiser_modeler, denoising_unet, residual, stable_unet

DenoiserModeler = denoiser_modeler.DenoiserModeler
"""Denoiser modeler class."""
DenoisingResidualUNet = denoising_unet.DenoisingResidualUNet
"""Residual U-Net denoiser class."""
ResidualConvolution = residual.ResidualConvolution
"""Residual convolution layer."""
ResidualLinear = residual.ResidualLinear
"""Residual linear layer."""
ResidualSequential = residual.ResidualSequential
"""Residual module sequence."""
StaticReshape = residual.StaticReshape
"""Static reshape module."""
StableDenoisingUNet = stable_unet.StableDenoisingUNet
"""Stable residual U-Net denoiser class."""
WeightedLayerShortcut = residual.WeightedLayerShortcut
"""Weighted layer shortcut module."""
