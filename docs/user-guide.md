# AIDesign-In-Modeling User Guide

# Installation

AIDesign-In-Modeling uses `uv` and Python 3.12.

1. Open a command line window in the repository root.
2. Run `uv sync`.
   This command creates `.venv`, installs `aid_in` in editable mode, and installs the dependencies.
3. For a GPU machine, run `bash ./probe-hardware-info.bash` to detect the hardware.
   Then run `uv lock` and `uv sync` again.
4. Run `uv run aid-in help` to verify the command installation.

# Commands

All commands run through the unified `aid-in` console script.

```text
uv run aid-in <gan|ddpm|dit|fm|...> <command> ...
```

The top-level commands are:

- `help` prints the unified command help page.
- `info` prints the unified package version, author, license, and description.
- `gan <command> ...` runs a GAN command.
- `ddpm <command> ...` runs a DDPM command.
- `dit <command> ...` runs a DiT command.
- `fm <command> ...` runs an FM command.

The GAN, DDPM, DiT, and FM model groups share the following commands:

- `help` prints the model group command help page.
- `info` prints the package information.
- `create <path-to-model>` copies the default model folder to the target path.
- `status` prints the training, generation, and export statuses.
- `model <path-to-model>` selects the model for the next command.
- `dataset <path-to-dataset>` selects the dataset for the next training session.
- `train` starts a training session.
- `generate` starts a generation session.
- `export <path-to-export>` exports the selected model to TorchScript and ONNX.
- `reset` restores the default app data.
- `welcome` prints the welcome message.

Interactive commands show the active configuration and ask for confirmation.
Press Enter to accept the default answer.

For example, run `uv run aid-in gan help` to see the GAN command help page.

# Configuration Folders

The local command status files are in `.aid_in_appdata/`.
The status files have distinct names for each model group, such as `gan_train_status.json`,
`ddpm_train_status.json`, and `dit_train_status.json`.

The default configuration files are in `aid_in_default_configs/`.
The folder contains the `gan_model/`, `gan_export/`, `ddpm_model/`, `ddpm_export/`, `dit_model/`, and `dit_export/`
folders, the shared `app_data/` folder, and the `test_data/` folder.

The test data is in `.aid_in_test_data/`.
Training and generation sessions write results to the selected model workspace folder.

# Model Folder

A GAN model folder contains the following files and folders:

- `coords_config.json` holds the training, generation, and export coordinator settings.
- `modelers_config.json` holds the generator and discriminator settings.
- `format_config.json` holds the format version metadata.
- `generator_struct.py` defines the generator structure.
- `discriminator_struct.py` defines the discriminator structure.
- `model_saves/` holds the compressed model, optimizer, and coordinator save files.
  The state files contain the model weights, the optimizer files contain the optimizer state,
  and the coordinator files contain the training loop information.
  The folder keeps the files from the most recent three epochs.
- `Training-Results/` holds the training logs, plots, and generated images after training.
- `Generation-Results/` holds the generated image grids after generation.

A DDPM, DiT, or FM model folder has the same structure with `denoiser_struct.py` in place of the generator and
discriminator structure files.

The application accepts model folders created by the previous version of the GAN, DDPM, and DiT applications.

# Evaluation Results

DDPM training, DiT training, and FM training write evaluation results to the model workspace `Evaluation/` folder.

The folder contains the following files:

- `training_vs_generated_25_5x5.png` is a lossless 5 by 5 comparison figure of training and generated images.
- `evaluation_metrics.json` holds the comparison metrics, model name, creation time, and metadata.
- `evaluation_metrics.csv` holds the scalar metrics in a two-column CSV table.
- `training_vs_generated_histograms.png` is a per-channel pixel histogram comparison figure.

The metrics include pixel statistics, per-channel statistics, the mean absolute channel mean difference, the mean
absolute channel standard deviation difference, the histogram mean squared error, and the channel Gaussian distance.

# Model Configuration

Each structure file is a Python fragment.
The application executes the fragment with a `self` object that has the following items:

- `self.config` is the model configuration dictionary.
- `self.model` is the model attribute that the fragment sets.

The GAN default structure files import the weighted layer shortcut modules from `aid_in.libs.gan.modelers.residual`.
The DDPM default structure file imports `DenoisingResidualUNet` from `aid_in.libs.ddpm.modelers.denoising_unet`.
The DiT default structure file imports `MDTDenoiser` from `aid_in.libs.dit.modelers.mdt_model`.
The FM default structure file imports `FlowMDTDenoiser` from `aid_in.libs.fm.modelers.flow_mdt_model`.

The GAN generator maps a `3 x 8 x 8` noise tensor to a `3 x 64 x 64` image.
The GAN discriminator maps a `3 x 64 x 64` image to a `1 x 1 x 1` label.
The DDPM denoiser maps a noisy `3 x 64 x 64` image and a timestep index to a `3 x 64 x 64` predicted noise tensor.
The DiT denoiser maps a noisy `3 x 64 x 64` image and a continuous noise level to a `3 x 64 x 64` predicted clean
image tensor.
The FM denoiser maps an interpolant `3 x 64 x 64` image and a continuous flow time to a `3 x 64 x 64` predicted
velocity tensor.

# Training

`aid-in gan train`, `aid-in ddpm train`, `aid-in dit train`, and `aid-in fm train` use the selected model and
dataset paths from the app data.

The GAN training configuration selects one of three algorithms:

- `alt_sgd_algo` runs alternating stochastic gradient descent.
- `pred_alt_sgd_algo` runs predictive alternating stochastic gradient descent.
- `fair_pred_alt_sgd_algo` runs fair predictive alternating stochastic gradient descent.

The DDPM training configuration selects the algorithm `denoising_diffusion_algo` with the simplified mean squared
error noise-prediction objective.
The DiT training configuration selects the algorithm `denoising_diffusion_algo` with the Karras-weighted
continuous-time score matching objective.
The FM training configuration selects the algorithm `flow_matching_algo` with the optimal-transport conditional
flow matching velocity objective.

The training configuration uses the `aggressive_acceleration` item in `coords_config.json`.
The default `aggressive_acceleration` value is `true`.
The `true` value enables cuDNN benchmarking, TF32, automatic mixed precision on supported CUDA devices, pinned
memory, persistent data loader workers, and non-blocking device transfers.
The `true` value reduces the training, validation, and testing time as much as possible.
The `true` value does not guarantee exact reproducibility.

Set `aggressive_acceleration` to `false` in the workspace `coords_config.json` file when you need exact
reproducibility.
The `false` value enables deterministic algorithms, disables TF32, and disables the aggressive data loader options.
Set `manual_seed` to an integer value and record the software versions to reproduce a training result.

# Pre-trained Weight Reuse

GAN, DDPM, DiT, and FM modelers can reuse compatible weights from a trained model folder as the initial weights of a
new model.
This helps a larger model, such as a higher-resolution model trained on an upscaled dataset, start from a trained
model instead of random initialization.

Set the following items in the target model `modelers_config.json` file.
Set the items under `denoiser` for a DDPM, DiT, or FM model.
Set the items under `discriminator` and under `generator` for a GAN model.

- `pretrained_model_path` selects a pre-trained model folder or a pre-trained state file.
  The value is `null` by default, which disables pre-trained weight reuse.
  A relative path is resolved against the target model folder.
  When the value is a model folder, the application reads the state file name from the source `modelers_config.json`
  file.
- `pretrained_weight_type` selects the source weights from a checkpoint that stores raw and EMA weights.
  The allowed values are `auto`, `ema`, and `model`.
  The default value is `auto`.
  The `auto` value loads raw model weights into the target raw model and EMA weights into the target EMA model when
  both exist.
  The `ema` value loads EMA weights into both target models.
  The `model` value loads raw model weights into both target models.
  A state file without an `ema_state_dict` entry rejects the `ema` value and accepts the `model` value.

For example, a target DiT model can set `pretrained_model_path` to a trained DiT model folder such as
`../dit_res-32_y005_20261223-4` and keep `pretrained_weight_type` at `auto`.
The target model folder must contain its own `coords_config.json` file, its own `modelers_config.json` file, and its
own structure files with the target structure.

The application applies pre-trained weights before the first training checkpoint is saved.
This happens in the `new` training mode and in the `resume` training mode when the target model folder has no
checkpoint.
When the target model folder already has a checkpoint, `resume` loads the target checkpoint and does not apply
pre-trained weights again.
The optimizer state starts fresh for the target model.

The application matches source tensors and target tensors by name and shape.
Every tensor with the same name and shape is copied into the target model.
Source tensors with a different shape are skipped and keep the target initialization.
Target tensors without a matching source tensor are also kept at the target initialization.
For DiT and FM models, a higher-resolution target has a different patch position embedding shape, so the target keeps
its own position embedding while reusing the transformer weights.
For DDPM models, the residual U-Net weights have the same shapes at 32 by 32 and 64 by 64 resolutions.
For GAN models, the discriminator and generator structures reuse matching convolution and linear weights at 32 by 32
and 64 by 64 resolutions.
The training log records the matched parameter count, matched tensor count, skipped shape mismatch count, missing key
count, unexpected source key count, source state file, and selected weight type.
The run stops with an error when no target parameter tensor matches the source state.

# Memory Planning and Offloading

The `offload_mode` item in `coords_config.json` controls the training memory plan.
The default value is `auto`.
The allowed values are `auto`, `gpu`, `cpu`, and `ssd`.

- `auto` keeps training on the GPU when it fits, then allows CPU offloading, then allows SSD offloading.
- `gpu` allows GPU-resident plans only and fails when the estimated peak does not fit.
- `cpu` allows GPU and CPU plans and never uses SSD storage.
- `ssd` allows GPU, CPU, and SSD plans.

Before training starts, the training context detects the available dedicated GPU memory, CPU memory, and SSD space.
It estimates the peak GPU memory from the model parameters, optimizer state, and activation model.
A 15% safety reserve is kept for each capacity value.

The planner tries the full batch on the GPU first.
When the full batch fits with the safety reserve, training uses no offloading and no extra memory reduction.
When the full batch does not fit, the planner tries GPU-only activation checkpointing and gradient accumulation.
When no GPU-only plan fits, the planner tries CPU activation offloading and checks the CPU memory estimate.
When the CPU memory estimate does not fit, the planner tries SSD activation offloading.
The SSD plan checks the disk space estimate before training.
An SSD offload plan needs only CPU staging memory and disk space during training.
Temporary SSD offload files are removed after each forward and backward pass.

Before the training loop starts, the program prints a training forecast to stdout and the training log file.
The forecast reports the offloading mode, selected activation storage, reason, estimated peak GPU memory usage,
estimated peak CPU offload memory usage, estimated peak SSD offload storage usage, budgets, micro-batch size,
gradient accumulation steps, activation checkpointing switch, and estimated training time.
The program also writes the forecast to `Training-Results/training_plan.json`.

The training time estimate runs one synthetic micro-batch or GAN batch with the selected plan.
It scales the measured time by the accumulation steps and planned optimizer steps.
It applies a 1.2 overhead factor for validation, checkpoint saving, and logging.
The probe saves and restores model states and random number generator states.
The probe does not run an optimizer step.

Run `./switch-offload-mode.bash [auto|gpu|cpu|ssd]` to change the `offload_mode` value in the default and test
configuration files.
The built-in CPU and SSD paths use PyTorch and the Python standard library only.
The built-in offloading paths do not need a system CUDA toolkit because PyTorch uses its bundled CUDA runtime.
The optional `offload` dependency extra adds `psutil` for CPU memory probing.
Run `uv sync --extra offload` only when you want that optional package.
When `psutil` is absent, the code falls back to the Python standard library.
The optional package is imported only when system memory is probed.

# Generation

`aid-in gan generate` samples noise and runs the generator.
`aid-in ddpm generate` samples standard normal latent noise and runs the reverse diffusion process.
`aid-in dit generate` samples standard normal image noise and runs the deterministic MDT DDIM sampler.
`aid-in fm generate` samples standard normal image noise and integrates the learned velocity with the configured
solver and time profile.
The `sampling_timestep_count` item controls the number of steps for DDPM, DiT, and FM generation.
The commands write the generated image grids and a log file to `Generation-Results/`.

# Export

`aid-in gan export <path-to-export>` writes the generator and discriminator in TorchScript and ONNX formats.
`aid-in ddpm export <path-to-export>` writes the DDPM denoiser in TorchScript and ONNX formats.
`aid-in dit export <path-to-export>` writes the DiT denoiser in TorchScript and ONNX formats.
`aid-in fm export <path-to-export>` writes the FM denoiser in TorchScript and ONNX formats.
The export command copies the model structure files and configuration files to the target folder and writes the
model files, preview image, and logs to `model_saves/`.

# Hardware Selection

The `coords_config.json` files have a `gpu_count` setting for training, generation, and export.
When CUDA is available and `gpu_count` is at least 1, the application uses `cuda:0`.
Otherwise, the application uses the CPU.

The PyTorch dependency version depends on the wheel index in `pyproject.toml`.
Run `bash ./probe-hardware-info.bash` to select the matching wheel index.
The supported configurations are `cpu`, `cu128`, and `cu130`.
