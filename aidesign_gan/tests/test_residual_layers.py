"""Tests for the residual layers with weighted layer shortcuts."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pytest
import torch
from torch import nn

from aidesign_gan.libs.modelers import residual

_ResidualConvolution = residual.ResidualConvolution
_ResidualLinear = residual.ResidualLinear
_ResidualSequential = residual.ResidualSequential
_StaticReshape = residual.StaticReshape
_WeightedLayerShortcut = residual.WeightedLayerShortcut


def test_shortcut_weights_initialize_equal():
    """Tests that weighted layer shortcuts initialize all source weights equal."""
    shortcut = _WeightedLayerShortcut()
    shortcut.set_source_count(4)
    weights = torch.softmax(shortcut._weight_logits.detach(), dim=0)
    assert shortcut._weight_logits.detach().reshape(-1).tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])
    assert weights.reshape(-1).tolist() == pytest.approx([0.25, 0.25, 0.25, 0.25])


def test_convolution_uses_reflection_padding_by_default():
    """Tests that the residual convolution uses reflection padding by default."""
    layer = _ResidualConvolution(3, 4, activation_name="none")
    assert layer._convolution.padding == (1, 1)
    assert layer._convolution.padding_mode == "reflect"


def test_convolution_shortcut_blends_all_sources():
    """Tests that the convolution shortcut blends all sources with softmax weights and shape matching."""
    layer = _ResidualConvolution(1, 2, activation_name="none")
    layer.set_shortcut_source_count(3)
    with torch.no_grad():
        layer._convolution.weight.zero_()
        layer._normalization.weight.zero_()
        layer._normalization.bias.zero_()
        layer._shortcut._weight_logits.copy_(torch.tensor([0.3, -0.7, 1.2]))

    raw_inputs = torch.arange(4, dtype=torch.float).reshape(1, 1, 2, 2)
    previous_inputs = torch.arange(16, dtype=torch.float).reshape(1, 1, 4, 4)
    same_shape_source = torch.arange(32, dtype=torch.float).reshape(1, 2, 4, 4) / 8.0
    sources = [raw_inputs, previous_inputs, same_shape_source]
    raw_shortcut = torch.nn.functional.interpolate(
        raw_inputs,
        size=(4, 4),
        mode="bilinear",
        align_corners=False,
    ).repeat(1, 2, 1, 1)
    previous_shortcut = previous_inputs.repeat(1, 2, 1, 1)
    probabilities = torch.softmax(torch.tensor([0.3, -0.7, 1.2]), dim=0)
    expected = (
        probabilities[0] * raw_shortcut + probabilities[1] * previous_shortcut + probabilities[2] * same_shape_source
    )

    output = layer(previous_inputs, sources, {})
    assert output.reshape(-1).tolist() == pytest.approx(expected.reshape(-1).tolist())


def test_linear_shortcut_blends_all_sources():
    """Tests that the linear shortcut blends all sources with softmax weights."""
    layer = _ResidualLinear(4, 4, activation_name="none")
    layer.set_shortcut_source_count(2)
    with torch.no_grad():
        layer._linear.weight.zero_()
        layer._linear.bias.zero_()
        layer._shortcut._weight_logits.copy_(torch.tensor([1.2, -0.4]))

    raw_inputs = torch.arange(4, dtype=torch.float).reshape(1, 2, 2)
    previous_inputs = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
    sources = [raw_inputs, previous_inputs]
    probabilities = torch.softmax(torch.tensor([1.2, -0.4]), dim=0)
    expected = probabilities[0] * raw_inputs.flatten(1) + probabilities[1] * previous_inputs

    output = layer(previous_inputs, sources, {})
    assert output.reshape(-1).tolist() == pytest.approx(expected.reshape(-1).tolist())


def test_sequential_passes_history_to_residual_layers():
    """Tests that each residual layer receives the raw input and all previous outputs."""
    transformation = nn.Linear(4, 4)
    with torch.no_grad():
        transformation.weight.copy_(torch.eye(4) * 2.0)
        transformation.bias.zero_()
    residual_layer = _ResidualLinear(4, 4, activation_name="none")
    with torch.no_grad():
        residual_layer._linear.weight.zero_()
        residual_layer._linear.bias.zero_()
        residual_layer._shortcut._weight_logits.zero_()

    model = _ResidualSequential(nn.Flatten(), transformation, residual_layer)
    raw_inputs = torch.arange(4, dtype=torch.float).reshape(1, 2, 2)
    raw_features = raw_inputs.flatten(1)
    transformed_features = raw_features * 2.0
    expected = (raw_features + raw_features + transformed_features) / 3.0

    output = model(raw_inputs)
    assert residual_layer._shortcut._weight_logits.numel() == 3
    assert output.reshape(-1).tolist() == pytest.approx(expected.reshape(-1).tolist())


def test_sequential_matches_shapes_across_convolution_and_linear_layers():
    """Tests that weighted shortcuts match shapes across convolution and linear layers."""
    linear_layer = _ResidualLinear(4, 4, activation_name="none")
    convolution_layer = _ResidualConvolution(1, 1, activation_name="none")
    with torch.no_grad():
        linear_layer._linear.weight.zero_()
        linear_layer._linear.bias.zero_()
        convolution_layer._convolution.weight.zero_()
        convolution_layer._normalization.weight.zero_()
        convolution_layer._normalization.bias.zero_()

    model = _ResidualSequential(
        nn.Flatten(),
        linear_layer,
        _StaticReshape((1, 2, 2)),
        convolution_layer,
    )
    raw_inputs = torch.arange(4, dtype=torch.float).reshape(1, 1, 2, 2)
    output = model(raw_inputs)

    assert linear_layer._shortcut._weight_logits.numel() == 2
    assert convolution_layer._shortcut._weight_logits.numel() == 4
    assert output.shape == (1, 1, 2, 2)
    assert torch.isfinite(output).all()
