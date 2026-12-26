<!---
Copyright 2021-2026 Yucheng Liu. Under the AGPL 3.0 License.
AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .
-->

# AIDesign-In-Modeling

AIDesign in-modeling application for GAN, DDPM, DiT, FM, and later model types.

# Installation

This application uses `uv` and Python 3.12.

1. Go to the root directory of this repository.
2. If you use a graphical interface, open a command line window in this directory.
3. Run `uv sync`.
   This command creates `.venv`, installs the project in editable mode, and installs the dependencies from
   `pyproject.toml`.
4. For a GPU machine, run `bash ./probe-hardware-info.bash` to detect the hardware.
   The script updates the PyTorch wheel index in `pyproject.toml` for the local CPU or CUDA configuration.
   Then run `uv lock` and `uv sync` again.
5. Run `uv run aid-in help` to check the command installation.

The project metadata and dependency pins are in `pyproject.toml` and `uv.lock`.

# Usage

Run the application from the repository root with `uv run aid-in <gan|ddpm|dit|fm|...> <command> ...`.

The top-level commands are:

- `uv run aid-in help` shows the unified command help page.
- `uv run aid-in info` shows the unified package information.
- `uv run aid-in gan help` shows the GAN command help page.
- `uv run aid-in ddpm help` shows the DDPM command help page.
- `uv run aid-in dit help` shows the DiT command help page.
- `uv run aid-in fm help` shows the FM command help page.

Each model group supports the same commands:

- `help` shows the model group command help page.
- `info` shows the package information.
- `create <path-to-model>` creates a model folder with the default configuration.
- `status` shows the current command statuses.
- `model <path-to-model>` selects the model for the next session.
- `dataset <path-to-dataset>` selects the dataset for the next training session.
- `train` starts a training session.
- `generate` starts a generation session.
- `export <path-to-export>` exports the selected model to TorchScript and ONNX.
- `reset` resets the app data.
- `welcome` shows the welcome message.

For example, run `uv run aid-in gan train` to start a GAN training session, run `uv run aid-in ddpm generate` to
start a DDPM generation session, run `uv run aid-in dit export <path-to-export>` to export a DiT model, or run
`uv run aid-in fm train` to start a flow matching training session.

# Help Page

```text
Usage: aid-in <gan|ddpm|dit|fm|...> <command> ...
==== Commands ====
help:
    When:   You need help info. For example, now.
    How-to: aid-in help
info:
    When:   You need package info.
    How-to: aid-in info
gan:
    When:   You want to work with generative adversarial networks.
    How-to: aid-in gan <command> ...
    Help:   aid-in gan help
ddpm:
    When:   You want to work with denoising diffusion probabilistic models.
    How-to: aid-in ddpm <command> ...
    Help:   aid-in ddpm help
dit:
    When:   You want to work with diffusion transformers.
    How-to: aid-in dit <command> ...
    Help:   aid-in dit help
fm:
    When:   You want to work with flow matching models.
    How-to: aid-in fm <command> ...
    Help:   aid-in fm help
```

# Package Layout

The Python package is `aid_in`.

- `aid_in.exes` holds the root command, the top-level help and info commands, and the model command subpackages.
- `aid_in.libs` holds the shared defaults, package information, and evaluation metrics helpers.
- `aid_in.libs.gan` is the GAN library subpackage.
- `aid_in.libs.ddpm` is the DDPM library subpackage.
- `aid_in.libs.dit` is the DiT library subpackage.
- `aid_in.libs.fm` is the flow matching library subpackage.

The default configuration folder is `aid_in_default_configs/`.
The local app data folder is `.aid_in_appdata/`.
The local test data folder is `.aid_in_test_data/`.

# Default Neural Network Design

The GAN default generator and discriminator use a weighted layer shortcut (WLS) residual resize-convolution design.
The default generator maps a `3 x 8 x 8` noise tensor to a `3 x 64 x 64` image.
The default discriminator maps a `3 x 64 x 64` image to a `1 x 1 x 1` label.

The DDPM default denoiser uses a WLS residual resize-convolution U-Net design.
The DDPM denoiser maps a noisy `3 x 64 x 64` image and a timestep index to a `3 x 64 x 64` predicted noise tensor.

The DiT default denoiser uses an MDT Diffusion Transformer encoder-decoder design with AdaLN-Zero conditioning and
Full Attention Residuals.
The DiT denoiser maps a noisy `3 x 64 x 64` image and a continuous noise level to a `3 x 64 x 64` predicted clean
image tensor.

The FM denoiser uses an MDT Diffusion Transformer velocity predictor with AdaLN-Zero conditioning and Full Attention
Residuals.
The FM denoiser maps an interpolant `3 x 64 x 64` image and a continuous flow time to a `3 x 64 x 64` predicted
velocity tensor.
The default flow matching recipe uses optimal-transport conditional flow matching with a linear interpolant,
logit-normal time sampling, exponential moving average weights, and a cosine learning rate schedule.

For each residual layer in the GAN and DDPM models, the shortcut is a softmax weighted sum of the raw input and all
previous layer outputs.
Each source has one learnable scalar weight logit.
The logits start at zero, so all source weights initialize equal.
Every residual convolution uses reflection padding by default.

# Features

- Unified `aid-in` command entry for the GAN, DDPM, DiT, and FM model groups.
- Shared default configuration folder, app data folder, and test data folder.
- GAN training with alternating SGD, predictive training, and fair losses.
- DDPM training with the simplified noise-prediction objective and cosine or linear noise schedules.
- DiT training with continuous-time score matching, Karras preconditioning, AdaLN-Zero, and Attention Residuals.
- FM training with optimal-transport conditional flow matching, logit-normal time sampling, EMA weights, Euler and
  Heun ODE solvers, and AdaLN-Zero Attention Residuals.
- Lossless comparison figures, metric reports, and histogram figures in the model workspace `Evaluation/` folder for
  DDPM, DiT, and FM training.
- ONNX and TorchScript model export for the default GAN, DDPM, DiT, and FM models.
- Pre-trained weight reuse for GAN, DDPM, DiT, and FM models with shape-compatible tensor matching,
  raw or exponential moving average source weights, and reuse summaries in the training log.
- Automatic training memory planning for GPU-resident training, GPU activation checkpointing and gradient accumulation,
  CPU activation offloading, and SSD activation offloading.
- A `switch-offload-mode.bash` helper for switching the default training offload mode.
- A pre-training forecast with the selected offloading mode, peak GPU, CPU, and SSD estimates, and estimated
  training time in stdout, the training log, and `Training-Results/training_plan.json`.
- Lazy optional offloading dependencies, with a standard library fallback for system memory probing.

# Evaluation Results

DDPM training, DiT training, and FM training write the following files to the model workspace `Evaluation/`
folder:

- `training_vs_generated_25_5x5.png` contains a lossless 5 by 5 comparison figure.
- `evaluation_metrics.json` contains the comparison metrics, model name, creation time, and metadata.
- `evaluation_metrics.csv` contains the scalar metrics in a CSV table.
- `training_vs_generated_histograms.png` contains per-channel pixel histograms of the training and generated images.

# Dependencies

See `pyproject.toml` and `uv.lock`.

# Testing

Run `uv run pytest` to execute the test suite.
Run `uv run python test_all.py` to execute the same tests with the unittest runner.

# Documentation

The project documentation is in the `docs/` directory.

- [Documentation index](docs/README.md)
- [User guide](docs/user-guide.md)
- [Architecture](docs/architecture.md)
- [Algorithms](docs/algorithms.md)
- [FM research notes](docs/fm-research.md)
- [Development guide](docs/development.md)

# Other `README` Files

Other `README.*` files in this repository are listed below.

- [GAN model `README`](aid_in_default_configs/gan_model/README.md)
- [GAN export `README`](aid_in_default_configs/gan_export/README.md)
- [DDPM model `README`](aid_in_default_configs/ddpm_model/README.md)
- [DDPM export `README`](aid_in_default_configs/ddpm_export/README.md)
- [DiT model `README`](aid_in_default_configs/dit_model/README.md)
- [DiT export `README`](aid_in_default_configs/dit_export/README.md)
- [FM model `README`](aid_in_default_configs/fm_model/README.md)
- [FM export `README`](aid_in_default_configs/fm_export/README.md)

# Code Style

The source code follows the Google Python Style Guide and the repository style guides in `__styles__/`.

Use `uv run ruff format .` for formatting and imports.
Use `uv run ruff check .` for lint checks.
The maximum line length is 119 characters.

# References

**Note:** The references use the IEEE style.
The IEEE style guide is available at https://ieeeauthorcenter.ieee.org/wp-content/uploads/IEEE-Reference-Guide.pdf .

The algorithm documentation in [docs/algorithms.md](docs/algorithms.md) lists the complete references for the GAN,
DDPM, and DiT model groups.
The GAN references cover the adversarial loss, prediction methods, and Wasserstein metric loss.
The DDPM references cover denoising diffusion probabilistic models and improved diffusion schedules.
The DiT references cover the Multimodal Diffusion Transformer, Diffusion Transformers, Attention Residuals, and
Karras preconditioning.

## Copyright

### Textual and Code Contents

```text
Copyright (C) 2021-2026 Yucheng Liu. Under the AGPL 3.0 License.
AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .
```

- [The AGPL 3.0 License.](./LICENSE)

### Non-textual or Non-code Contents

```text
Copyright (C) 2021-2026 Yucheng Liu. Under the CC-BY-SA 4.0 License.
CC-BY-SA 4.0 License: https://creativecommons.org/licenses/by-sa/4.0/legalcode.txt .
```

- [The CC-BY-SA 4.0 License.](./license-2)
