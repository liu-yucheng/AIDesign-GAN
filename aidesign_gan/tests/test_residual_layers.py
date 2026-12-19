"""Tests for the residual layers with raw-input shortcuts."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pytest
import torch
from torch import nn

from aidesign_gan.libs.modelers import residual

_ResidualConvolution = residual.ResidualConvolution
_ResidualLinear = residual.ResidualLinear
_ResidualSequential = residual.ResidualSequential


def test_convolution_shortcut_uses_raw_input():
    """Tests that the convolution shortcut comes from the raw input."""
    layer = _ResidualConvolution(1, 2, activation_name="none")
    with torch.no_grad():
        layer._convolution.weight.zero_()
        layer._normalization.weight.zero_()
        layer._normalization.bias.zero_()

    raw_inputs = torch.arange(4, dtype=torch.float).reshape(1, 1, 2, 2)
    previous_inputs = torch.zeros(1, 1, 4, 4)
    expected = torch.nn.functional.interpolate(
        raw_inputs,
        size=(4, 4),
        mode="bilinear",
        align_corners=False,
    ).repeat(1, 2, 1, 1)

    output = layer(previous_inputs, raw_inputs)
    assert output.reshape(-1).tolist() == pytest.approx(expected.reshape(-1).tolist())


def test_linear_shortcut_uses_raw_input():
    """Tests that the linear shortcut comes from the raw input."""
    layer = _ResidualLinear(4, 4, activation_name="none")
    with torch.no_grad():
        layer._linear.weight.zero_()
        layer._linear.bias.zero_()

    raw_inputs = torch.arange(4, dtype=torch.float).reshape(1, 2, 2)
    previous_inputs = torch.zeros(1, 4)
    expected = raw_inputs.flatten(1)

    output = layer(previous_inputs, raw_inputs)
    assert output.reshape(-1).tolist() == pytest.approx(expected.reshape(-1).tolist())


def test_sequential_passes_raw_input_to_residual_layers():
    """Tests that each residual layer receives the raw sequence input."""
    transformation = nn.Linear(4, 4)
    with torch.no_grad():
        transformation.weight.copy_(torch.eye(4) * 2.0)
        transformation.bias.zero_()
    residual_layer = _ResidualLinear(4, 4, activation_name="none")
    with torch.no_grad():
        residual_layer._linear.weight.zero_()
        residual_layer._linear.bias.zero_()

    model = _ResidualSequential(nn.Flatten(), transformation, residual_layer)
    raw_inputs = torch.arange(4, dtype=torch.float).reshape(1, 2, 2)
    expected = raw_inputs.flatten(1)

    output = model(raw_inputs)
    assert output.reshape(-1).tolist() == pytest.approx(expected.reshape(-1).tolist())
