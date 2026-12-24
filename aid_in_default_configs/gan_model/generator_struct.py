# ruff: noqa: F821
# AIDesign-In-Modeling GAN default generator structure.
# Residual resize-convolution neural network.
# Each residual layer blends the raw input and all previous layer outputs in a weighted layer shortcut.

from torch import nn

from aid_in.gan.libs.modelers import residual

noise_resolution = int(self.config["noise_resolution"])
noise_channel_count = int(self.config["noise_channel_count"])
image_resolution = int(self.config["image_resolution"])
image_channel_count = int(self.config["image_channel_count"])
feature_map_count = int(self.config["feature_map_count"])

feature_scale = feature_map_count / 64.0
latent_feature_count = noise_channel_count * noise_resolution * noise_resolution
output_resize_factor = image_resolution / 32.0

ResidualConvolution = residual.ResidualConvolution
ResidualLinear = residual.ResidualLinear
StaticReshape = residual.StaticReshape
ResidualSequential = residual.ResidualSequential

self.model = ResidualSequential(
    nn.Flatten(),
    ResidualLinear(latent_feature_count, int(round(160 * feature_scale)), activation_name="leaky"),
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
    ResidualLinear(
        int(round(160 * feature_scale)),
        int(round(160 * feature_scale)) * 4 * 4,
        activation_name="leaky",
    ),
    StaticReshape((int(round(160 * feature_scale)), 4, 4)),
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
    ResidualConvolution(
        int(round(160 * feature_scale)),
        int(round(80 * feature_scale)),
        resize_factor=2.0,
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
        resize_factor=2.0,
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
        int(round(64 * feature_scale)),
        resize_factor=2.0,
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(64 * feature_scale)),
        int(round(32 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(32 * feature_scale)),
        int(round(16 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(16 * feature_scale)),
        int(round(8 * feature_scale)),
        activation_name="leaky",
    ),
    ResidualConvolution(
        int(round(8 * feature_scale)),
        3,
        resize_factor=1.0,
        activation_name="leaky",
    ),
    ResidualConvolution(3, 3, activation_name="none", normalization_scale=1.0),
    ResidualConvolution(
        3,
        image_channel_count,
        resize_factor=output_resize_factor,
        activation_name="none",
        normalization_scale=1.0,
    ),
    nn.Tanh(),
)

# Currently, torch.compile does not support Windows because OpenAI's triton does not support Windows.
# self.model = torch.compile(self.model)
