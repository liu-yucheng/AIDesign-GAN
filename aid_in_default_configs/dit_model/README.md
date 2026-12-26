# AIDesign-In-Modeling DiT Model Folder

A folder that holds the subfolders and files that an AIDesign-In-Modeling DiT model needs.

# Documentation Files

Texts.

## `README.md`

This file itself.

# Configuration Files

Texts.

## `coords_config.json`

Coordinator configuration.

- `training`. Training coordinator configuration. Type `dict`.
  - `mode`. Training mode. Type `str`. Values `"new"` and `"resume"`.
  - `algorithm`. Training algorithm. Type `str`. Value `"denoising_diffusion_algo"`.
  - `aggressive_acceleration`. Aggressive acceleration switch. Type `bool`. Defaults to `true`.
  - `manual_seed`. Manual random seed. Type `typing.Union[None, int]`.
  - `gpu_count`. GPU count. Type `int`. Range `[0, )`.
  - `iter_count`. Iteration count. Type `int`. Range `[0, )`. Compatibility alias `iteration_count`.
  - `epochs_per_iter`. Epochs per iteration. Type `int`. Range `[0, )`. Compatibility alias
    `epochs_per_iteration`.
  - `datasets`. Dataset configuration. Type `dict`.
    - `loader_worker_count`. Loader worker count. Type `int`. Range `[0, )`.
    - `percents_to_use`. Dataset percentage to use. Type `float`. Range `[0, 100]`.
    - `images_per_batch`. Images per batch. Type `int`. Range `[1, )`.
    - `image_resolution`. Image resolution in pixels. Type `int`. Range `[1, )`.
    - `image_channel_count`. Image channel count. Type `int`. Range `[1, )`.
    - `training_set_weight`. Training set weight. Type `float`. Range `[0, )`.
    - `validation_set_weight`. Validation set weight. Type `float`. Range `[0, )`.
    - `random_horizontal_flip`. Whether to apply random horizontal flips. Type `bool`. Defaults to `true`.
  - `retrials`. Exception retry configuration. Type `dict`.
    - `max_count`. Maximum retry count. Type `int`. Range `[0, )`.
    - `delay_seconds`. Delay in seconds before a retry. Type `float`. Range `[0, )`.
- `generation`. Generation coordinator configuration. Type `dict`.
  - `manual_seed`. Manual random seed. Type `typing.Union[None, int]`.
  - `gpu_count`. GPU count. Type `int`. Range `[0, )`.
  - `image_count`. Number of images to generate. Type `int`. Range `[0, )`.
  - `images_per_batch`. Images per batch. Type `int`. Range `[1, )`.
  - `sampling_timestep_count`. Reverse diffusion step count. Type `int`. Range `[1, )`.
  - `grid_mode`. Grid output configuration. Type `dict`.
    - `enabled`. Whether to enable grid mode. Type `bool`.
    - `images_per_grid`. Images per grid. Type `int`. Range `[1, )`.
    - `padding`. Grid padding. Type `int`. Range `[0, )`.
- `exportation`. Exportation coordinator configuration. Type `dict`.
  - `manual_seed`. Manual random seed. Type `typing.Union[None, int]`.
  - `gpu_count`. GPU count. Type `int`. Range `[0, )`.
  - `images_per_batch`. Images per batch. Type `int`. Range `[1, )`.
  - `sampling_timestep_count`. Reverse diffusion step count for the preview. Type `int`. Range `[1, )`.
  - `preview_grids`. Preview grid configuration. Type `dict`.
    - `images_per_grid`. Images per preview grid. Type `int`. Range `[1, )`.
    - `padding`. Grid padding. Type `int`. Range `[0, )`.

## `denoiser_struct.py`

Denoiser structure.

The default structure uses the Diffusion Transformer design with adaLN-Zero conditioning and Full Attention Residuals
in `aid_in.libs.dit.modelers.mdt_model`.
Each decoder block regresses nine shift, scale, and gate vectors from the noise-level conditioning.
The modulation projections and the final decoder layer initialize to zero.
The forward pass applies Karras preconditioning to the continuous noise level.
Each attention residual aggregates the token embedding and all earlier sublayer outputs with softmax attention.
Source shape mismatches use n-dimensional linear interpolation.

Python code fragment. Uses the loaded modeler configuration at `self.config` to setup the targeted model structure
at `self.model`.

`self.config`. Loaded denoiser configuration. Type `dict`.

`self.model`. Targeted model structure to setup. Type `torch.nn.Module`.

**Warning:** Code in this file can possibly make `aid-in dit train`, `aid-in dit generate`, and
`aid-in dit export ...` execute malicious code from this file itself and somewhere else. Please be careful.

## `format_config.json`

Format configuration.

Automatically configured. Not supposed to be edited manually.

- `aidesign_dit_version`. Type `str`.
- `aidesign_dit_repo_tag`. Type `str`.

## `modelers_config.json`

Modelers configuration.

- `denoiser`. Denoiser modeler configuration. Type `dict`.
  - `image_resolution`. Image resolution in pixels. Type `int`. Range `[1, )`.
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
  - `state_name`. Current epoch model state file path relative to the model folder. Type `str`.
  - `optim_name`. Current epoch optimizer state file path relative to the model folder. Type `str`.
  - `coords_name`. Current epoch coordinator state file path relative to the model folder. Type `str`.
  - `pretrained_model_path`. Pre-trained model folder or state file path. Type `typing.Union[str, None]`.
    Defaults to `null`. A relative path is resolved against the target model folder. When the value is a model
    folder, the application reads the source `modelers_config.json` file for its state file name.
  - `pretrained_weight_type`. Pre-trained weight type. Type `str`. Values `"auto"`, `"ema"`, and `"model"`.
    Defaults to `"auto"`. The `"auto"` value pairs raw model weights with EMA weights when both exist.
  - `adamw_optimizer`. AdamW optimizer configuration. Type `dict`.
    - `learning_rate`. Learning rate. Type `float`. Range `[0, )`.
    - `beta1`. First beta value. Type `float`. Range `[0, 1]`.
    - `beta2`. Second beta value. Type `float`. Range `[0, 1]`.
    - `weight_decay`. Weight decay. Type `float`. Range `[0, )`.
  - `params_init`. Parameter initialization configuration. Type `dict`.

# Result Subfolders And Files

Folders, texts, and images.

## `Evaluation`

**Note:** Not present and ready until a `aid-in dit train` session completes.

Evaluation results.
The folder contains `training_vs_generated_25_5x5.png`, a lossless 5 by 5 comparison figure.
The folder also contains `evaluation_metrics.json`, `evaluation_metrics.csv`, and
`training_vs_generated_histograms.png`, which compare the training and generated image sets.

## `Generation-Results`

**Note:** Not present and ready until a `aid-in dit generate` session completes.

Generation results.

## `Training-Results`

**Note:** Not present and ready until a `aid-in dit train` session completes.

Training results.

## `log.txt`

**Note:** Not present and ready until a training, generation, or exportation session completes.

Log.

# State Storage Files

Compressed binaries.
Each `.pt.zip` file contains one `.pt` file with level 5 ZIP deflate compression.

## `denoiser_state_curr.pt.zip`, `denoiser_state_prev_1.pt.zip`, and `denoiser_state_prev_2.pt.zip`

**Note:** Not present and ready until a `aid-in dit train` session completes the needed epoch count.

Denoiser model states.
The application keeps the model states from the most recent three epochs.

## `denoiser_optim_curr.pt.zip`, `denoiser_optim_prev_1.pt.zip`, and `denoiser_optim_prev_2.pt.zip`

**Note:** Not present and ready until a `aid-in dit train` session completes the needed epoch count.

Denoiser optimizer states.
The application keeps the optimizer states from the most recent three epochs.

## `denoiser_coords_curr.pt.zip`, `denoiser_coords_prev_1.pt.zip`, and `denoiser_coords_prev_2.pt.zip`

**Note:** Not present and ready until a `aid-in dit train` session completes the needed epoch count.

Denoiser coordinator save files.
Each file contains the training loop information.
