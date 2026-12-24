# AIDesign-In-Modeling DDPM Export Folder

A folder that holds the subfolders and files that an AIDesign-In-Modeling DDPM export needs.

# Documentation Files

Texts and images.

## `README.md`

This file itself.

## `denoiser_preview.png`

Denoiser preview.

A preview of the images that the denoiser can generate through reverse diffusion.

# Configuration Files

Texts.

## `denoiser_config.json`

Denoiser configuration.

Automatically configured. Not supposed to be edited manually.

- `image_resolution`. Input and output image resolution. Type `int`. Range `[1, )`.
- `image_channel_count`. Image channel count. Type `int`. Range `[1, )`.
- `feature_map_count`. Base feature map count. Type `int`. Range `[1, )`.
- `timestep_count`. Diffusion timestep count. Type `int`. Range `[1, )`.
- `beta_schedule`. Noise schedule name. Type `str`. Values `"cosine"` and `"linear"`.
- `beta_start`. Linear schedule start beta. Type `float`. Range `[0, )`.
- `beta_end`. Linear schedule end beta. Type `float`. Range `[0, )`.
- `cosine_offset`. Cosine schedule offset. Type `float`. Range `[0, )`.
- `channel_multipliers`. Channel multipliers for each U-Net resolution level. Type `list[int]`.
- `time_embedding_feature_count`. Timestep embedding feature count. Type `int`. Range `[1, )`.
- `struct_name`. Structure fragment name. Type `str`.
- `state_script_name`. TorchScript model state file name. Type `str`.
- `state_onnx_name`. ONNX model state file name. Type `str`.
- `preview_name`. Preview image file name. Type `str`.

## `denoiser_struct.py`

Denoiser structure.

Automatically configured. Not supposed to be edited manually.

Python code fragment. Uses the loaded modeler configuration at `self.config` to setup the targeted model structure
at `self.model`.

## `format_config.json`

Format configuration.

Automatically configured. Not supposed to be edited manually.

- `aidesign_ddpm_version`. Type `str`.
- `aidesign_ddpm_repo_tag`. Type `str`.

# State Storage Files

Binaries.

## `model_saves/denoiser_state.onnx`

Denoiser ONNX state.

The model accepts a noisy image tensor and a timestep index tensor.
It returns the predicted noise tensor.

## `model_saves/denoiser_state_script.pt`

Denoiser TorchScript state.

The model accepts a noisy image tensor and a timestep index tensor.
It returns the predicted noise tensor.
