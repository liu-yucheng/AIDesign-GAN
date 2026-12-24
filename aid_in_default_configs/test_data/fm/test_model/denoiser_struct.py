# ruff: noqa: F821
# AIDesign-In-Modeling FM default denoiser structure.
# MDT Diffusion Transformer velocity predictor with AdaLN-Zero and Attention Residuals.

from aid_in.fm.libs.modelers import flow_mdt_model

image_resolution = int(self.config["image_resolution"])
image_channel_count = int(self.config["image_channel_count"])
patch_size = int(self.config["patch_size"])
hidden_size = int(self.config["hidden_size"])
encoder_depth = int(self.config["encoder_depth"])
decoder_depth = int(self.config["decoder_depth"])
head_count = int(self.config["head_count"])
mlp_ratio = float(self.config["mlp_ratio"])
time_embedding_feature_count = int(self.config["time_embedding_feature_count"])

self.model = flow_mdt_model.FlowMDTDenoiser(
    image_channel_count=image_channel_count,
    image_resolution=image_resolution,
    patch_size=patch_size,
    hidden_size=hidden_size,
    encoder_depth=encoder_depth,
    decoder_depth=decoder_depth,
    head_count=head_count,
    mlp_ratio=mlp_ratio,
    time_embedding_feature_count=time_embedding_feature_count,
)
