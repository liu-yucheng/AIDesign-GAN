"""Attention Residuals modules for depth-wise softmax source aggregation.

The design follows the Full Attention Residuals formulation in Kimi Team (2026).
Each layer aggregates the token embedding and all preceding layer outputs with a learned pseudo-query.
The keys use RMSNorm before the pseudo-query dot product.
When a source shape differs from the target shape, linear interpolation fits the source to the target shape.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import typing

import torch
from torch import Tensor, nn

from aid_in.libs.dit.modelers import interpolation


class AttentionResidual(nn.Module):
    """Softmax attention over depth sources with a learned pseudo-query.

    Every layer output and the token embedding are keys and values for deeper layers.
    The module normalizes the keys with RMSNorm, scores them with a learned query vector,
    and returns the softmax-weighted sum of the value tensors.
    Shape mismatches between a source and the reference tensor use n-dimensional linear interpolation.

    Attributes:
        _query (torch.nn.Parameter): Learned pseudo-query vector.
        _norm_weight (torch.nn.Parameter): Learnable RMSNorm scale vector.
        _epsilon (float): Small constant for RMSNorm stability.
    """

    def __init__(self, feature_count: int, epsilon: float = 1e-6) -> None:
        """Initialize the attention residual module.

        Args:
            feature_count (int): Hidden feature count of the last tensor dimension.
            epsilon (float): Small constant for RMSNorm stability.
        """
        super().__init__()
        self._query = nn.Parameter(torch.zeros(int(feature_count)))
        self._norm_weight = nn.Parameter(torch.ones(int(feature_count)))
        self._epsilon = float(epsilon)

    def forward(self, sources: typing.List[Tensor], reference: Tensor) -> Tensor:
        """Aggregate the source tensors into the reference shape.

        Args:
            sources (list of torch.Tensor): Token embedding and previous layer outputs.
            reference (torch.Tensor): Target tensor that defines the output shape and data type.

        Returns:
            torch.Tensor: Softmax weighted source sum with the reference shape.

        Raises:
            ValueError: If the source list is empty.
        """
        if len(sources) == 0:
            raise ValueError("sources must not be empty")

        target_shape = list(reference.shape)
        matched_sources: typing.List[Tensor] = []
        for source in sources:
            matched = interpolation.linearly_interpolate_tensor(source, target_shape)
            matched_sources.append(matched.to(dtype=reference.dtype))
        stacked_sources = torch.stack(matched_sources, dim=0)

        mean_square = torch.mean(stacked_sources * stacked_sources, dim=-1, keepdim=True)
        normalized_keys = stacked_sources * torch.rsqrt(mean_square + self._epsilon) * self._norm_weight
        logits = torch.sum(normalized_keys * self._query, dim=-1)
        weights = torch.softmax(logits, dim=0)
        result = torch.sum(stacked_sources * weights.unsqueeze(-1), dim=0)
        return result
