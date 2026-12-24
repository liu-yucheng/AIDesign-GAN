# AIDesign-In-Modeling DiT Export Folder

A folder that holds the subfolders and files that an AIDesign-In-Modeling DiT export needs.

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
- `patch_size`. Patch height and width in pixels. Type `int`. Range `[1, )`.
- `hidden_size`. Transformer hidden feature count. Type `int`. Range `[1, )`.
- `encoder_depth`. Number of MDT encoder blocks. Type `int`. Range `[1, )`.
- `decoder_depth`. Number of MDT decoder blocks. Type `int`. Range `[1, )`.
- `head_count`. Number of attention heads. Type `int`. Range `[1, )`.
- `mlp_ratio`. Feed-forward hidden expansion ratio. Type `float`. Range `[0, )`.
- `time_embedding_feature_count`. Noise embedding feature count. Type `int`. Range `[1, )`.
- `sigma_min`. Minimum continuous noise level. Type `float`. Range `(0, sigma_max)`.
- `sigma_max`. Maximum continuous noise level. Type `float`. Range `(sigma_min, )`.
- `sigma_data`. Training data standard deviation. Type `float`. Range `(0, )`.
- `noise_location`. Log-logistic location. Type `float`.
- `noise_scale`. Log-logistic scale. Type `float`. Range `(0, )`.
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

- `aidesign_dit_version`. Type `str`.
- `aidesign_dit_repo_tag`. Type `str`.

# State Storage Files

Binaries.

## `model_saves/denoiser_state.onnx`

Denoiser ONNX state.

The model accepts a noisy image tensor and a continuous noise level tensor.
It returns the predicted clean image tensor.

## `model_saves/denoiser_state_script.pt`

Denoiser TorchScript state.

The model accepts a noisy image tensor and a continuous noise level tensor.
It returns the predicted clean image tensor.
