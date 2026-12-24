"""Training algorithms."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aid_in.ddpm.libs.algos import algo, denoising_diffusion_algo

Algo = algo.Algo
"""Default algorithm base class."""
DenoisingDiffusionAlgo = denoising_diffusion_algo.DenoisingDiffusionAlgo
"""Denoising diffusion training algorithm."""
