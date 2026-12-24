# ruff: noqa: F821
# AIDesign-In-Modeling DiT default denoiser structure.
# MDT-style Diffusion Transformer with AdaLN-Zero, Karras preconditioning, and Attention Residuals.

from aid_in.dit.libs.modelers import mdt_model

image_resolution = int(self.config["image_resolution"])
image_channel_count = int(self.config["image_channel_count"])
patch_size = int(self.config["patch_size"])
hidden_size = int(self.config["hidden_size"])
encoder_depth = int(self.config["encoder_depth"])
decoder_depth = int(self.config["decoder_depth"])
head_count = int(self.config["head_count"])
mlp_ratio = float(self.config["mlp_ratio"])
time_embedding_feature_count = int(self.config["time_embedding_feature_count"])
sigma_min = float(self.config["sigma_min"])
sigma_max = float(self.config["sigma_max"])
sigma_data = float(self.config["sigma_data"])

self.model = mdt_model.MDTDenoiser(
    image_channel_count=image_channel_count,
    image_resolution=image_resolution,
    patch_size=patch_size,
    hidden_size=hidden_size,
    encoder_depth=encoder_depth,
    decoder_depth=decoder_depth,
    head_count=head_count,
    mlp_ratio=mlp_ratio,
    time_embedding_feature_count=time_embedding_feature_count,
    sigma_min=sigma_min,
    sigma_max=sigma_max,
    sigma_data=sigma_data,
)
