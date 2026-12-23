# AIDesign-GAN User Guide

# Installation

AIDesign-GAN uses `uv` and Python 3.12.

1. Open a command line window in the repository root.
2. Run `uv sync`.
   This command creates `.venv`, installs `aidesign_gan` in editable mode, and installs the dependencies.
3. For a GPU machine, run `bash ./probe-hardware-info.bash` to detect the hardware.
   Then run `uv lock` and `uv sync` again.
4. Run `uv run gan help` to verify the command installation.

# Commands

All commands run through the `gan` console script.

```text
uv run gan <command> ...
```

- `help` prints the command help page.
- `info` prints the package version, author, license, and description.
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

# Model Folder

A model folder contains the following files and folders:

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

# Model Configuration

Each structure file is a Python fragment.
The application executes the fragment with a `self` object that has the following items:

- `self.config` is the generator or discriminator configuration dictionary.
- `self.model` is the model attribute that the fragment sets.

The default structure files import `ResidualConvolution`, `ResidualLinear`, `ResidualSequential`, and `StaticReshape`
from `aidesign_gan.libs.modelers.residual`.
The top-level model uses `ResidualSequential` so each residual layer blends the raw model input and all previous
layer outputs with learnable softmax weights that initialize equal.

The generator configuration keys are:

- `noise_resolution` is the input noise height and width.
- `noise_channel_count` is the input noise channel count.
- `image_resolution` is the output image height and width.
- `image_channel_count` is the output image channel count.
- `feature_map_count` is the feature map scale reference.

The discriminator configuration keys are:

- `image_resolution` is the input image height and width.
- `image_channel_count` is the input image channel count.
- `label_resolution` is the output label height and width.
- `label_channel_count` is the output label channel count.
- `feature_map_count` is the feature map scale reference.

# Training

`gan train` uses the selected model and dataset paths from the app data.

The training configuration selects one of three algorithms:

- `alt_sgd_algo` runs alternating stochastic gradient descent.
- `pred_alt_sgd_algo` runs predictive alternating stochastic gradient descent.
- `fair_pred_alt_sgd_algo` runs fair predictive alternating stochastic gradient descent.

The default training configuration uses `pred_alt_sgd_algo`.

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

The training results include loss plots, training logs, and generated image samples.

# Generation

`gan generate` samples noise and runs the generator.
The command writes the generated image grids and a log file to `Generation-Results/`.

# Export

`gan export <path-to-export>` copies the model structure files and configuration files to the target folder.
It writes the generator and discriminator in TorchScript and ONNX formats to `model_saves/`.
It also writes a generator preview image.

# Hardware Selection

The `coords_config.json` files have a `gpu_count` setting for training, generation, and export.
When CUDA is available and `gpu_count` is at least 1, the application uses `cuda:0`.
Otherwise, the application uses the CPU.

The PyTorch dependency version depends on the wheel index in `pyproject.toml`.
Run `bash ./probe-hardware-info.bash` to select the matching wheel index.
The supported configurations are `cpu`, `cu128`, and `cu130`.
