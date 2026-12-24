# ruff: noqa: F821
# AIDesign-In-Modeling DDPM default denoiser structure.
# Weighted layer shortcut residual resize-convolution U-Net with sinusoidal timestep conditioning.

from aid_in.ddpm.libs.modelers import denoising_unet

image_resolution = int(self.config["image_resolution"])
image_channel_count = int(self.config["image_channel_count"])
feature_map_count = int(self.config["feature_map_count"])
timestep_count = int(self.config["timestep_count"])
channel_multipliers = [int(value) for value in self.config["channel_multipliers"]]
time_embedding_feature_count = int(self.config["time_embedding_feature_count"])

self.model = denoising_unet.DenoisingResidualUNet(
    image_channel_count=image_channel_count,
    feature_map_count=feature_map_count,
    image_resolution=image_resolution,
    timestep_count=timestep_count,
    channel_multipliers=channel_multipliers,
    time_embedding_feature_count=time_embedding_feature_count,
)
