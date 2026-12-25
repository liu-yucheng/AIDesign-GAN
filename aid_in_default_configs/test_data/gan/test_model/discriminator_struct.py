# ruff: noqa: F821
# AIDesign-In-Modeling GAN default discriminator structure.
# Residual resize-convolution neural network.
# Each residual layer blends the raw input and all previous layer outputs in a weighted layer shortcut.

from torch import nn

from aid_in.libs.gan.modelers import residual

image_resolution = int(self.config["image_resolution"])
image_channel_count = int(self.config["image_channel_count"])
label_resolution = int(self.config["label_resolution"])
label_channel_count = int(self.config["label_channel_count"])
feature_map_count = int(self.config["feature_map_count"])

feature_scale = feature_map_count / 64.0
input_resize_factor = 32.0 / image_resolution
label_feature_count = label_channel_count * label_resolution * label_resolution

ResidualConvolution = residual.ResidualConvolution
ResidualLinear = residual.ResidualLinear
StaticReshape = residual.StaticReshape
ResidualSequential = residual.ResidualSequential

self.model = ResidualSequential(
    ResidualConvolution(
        image_channel_count,
        3,
        resize_factor=input_resize_factor,
        activation_name="leaky",
    ),
    ResidualConvolution(3, int(round(8 * feature_scale)), resize_factor=1.0, activation_name="leaky"),
    ResidualConvolution(
        int(round(8 * feature_scale)),
        int(round(16 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(16 * feature_scale)),
        int(round(32 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(32 * feature_scale)),
        int(round(64 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(64 * feature_scale)),
        int(round(80 * feature_scale)),
        resize_factor=0.5,
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(80 * feature_scale)),
        int(round(80 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(80 * feature_scale)),
        int(round(80 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(80 * feature_scale)),
        int(round(80 * feature_scale)),
        resize_factor=0.5,
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(80 * feature_scale)),
        int(round(80 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(80 * feature_scale)),
        int(round(80 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(80 * feature_scale)),
        int(round(160 * feature_scale)),
        resize_factor=0.5,
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(160 * feature_scale)),
        int(round(160 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(160 * feature_scale)),
        int(round(160 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(160 * feature_scale)),
        int(round(160 * feature_scale)),
        resize_factor=1.0,
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(160 * feature_scale)),
        int(round(160 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(160 * feature_scale)),
        int(round(160 * feature_scale)),
        activation_name="leaky",
    ),
    nn.Flatten(),
    ResidualLinear(
        int(round(160 * feature_scale)) * 4 * 4,
        int(round(160 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualLinear(
        int(round(160 * feature_scale)),
        int(round(160 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualLinear(
        int(round(160 * feature_scale)),
        int(round(160 * feature_scale)),
        activation_name="leaky",
    ),
    nn.Linear(int(round(160 * feature_scale)), label_feature_count),
    StaticReshape((label_channel_count, label_resolution, label_resolution)),
    nn.Sigmoid(),
)

# Currently, torch.compile does not support Windows because OpenAI's triton does not support Windows.
# self.model = torch.compile(self.model)
