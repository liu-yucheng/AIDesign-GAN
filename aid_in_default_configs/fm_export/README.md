# AIDesign-In-Modeling FM Export Folder

A folder that holds the subfolders and files that an AIDesign-In-Modeling FM export needs.

# Documentation Files

Texts and images.

## `README.md`

This file itself.

## `denoiser_preview.png`

Denoiser preview.

A preview of the images that the denoiser can generate through flow matching integration.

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
- `time_embedding_feature_count`. Time embedding feature count. Type `int`. Range `[1, )`.
- `time_sampling`. Time sampling distribution. Type `str`. Values `"logit_normal"` and `"uniform"`.
- `logit_mean`. Logit-normal mean. Type `float`.
- `logit_std`. Logit-normal standard deviation. Type `float`. Range `(0, )`.
- `time_shift`. Resolution-dependent time shift. Type `float`. Range `(0, )`.
- `solver`. ODE solver name. Type `str`. Values `"euler"` and `"heun"`.
- `time_profile`. Integration profile name. Type `str`. Values `"linear"` and `"ease_in_out"`.
- `ema_decay`. Exponential moving average decay. Type `float`. Range `[0, 0.99999]`.
- `lr_schedule`. Learning rate schedule name. Type `str`. Values `"constant"` and `"cosine"`.
- `warmup_epochs`. Warmup epoch count for the cosine schedule. Type `int`. Range `[0, )`.
- `min_learning_rate_ratio`. Minimum learning rate ratio for the cosine schedule. Type `float`. Range `[0, 1]`.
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

- `aid_in_fm_version`. Type `str`.
- `aid_in_fm_repo_tag`. Type `str`.

# State Storage Files

Binaries.

## `model_saves/denoiser_state.onnx`

Denoiser ONNX state.

The model accepts an interpolant image tensor and a continuous time tensor.
It returns the predicted velocity tensor.

## `model_saves/denoiser_state_script.pt`

Denoiser TorchScript state.

The model accepts an interpolant image tensor and a continuous time tensor.
It returns the predicted velocity tensor.
