# AIDesign-In-Modeling Development Guide

# Environment

AIDesign-In-Modeling uses `uv` with Python 3.12.

The project metadata is in `pyproject.toml`.
The resolved dependency versions are in `uv.lock`.
The Python version file is `.python-version`.

The checked-in `pyproject.toml` uses the CPU-only PyTorch wheel index.

# Hardware Detection

Run `bash ./probe-hardware-info.bash` to detect the local hardware.

The script does the following steps:

1. It checks for `nvidia-smi`.
2. It reads the GPU name and the CUDA UMD version.
3. It selects `cpu`, `cu128`, or `cu130`.
4. It rewrites the `torch`, `torchvision`, and `torchaudio` entries in `[tool.uv.sources]` and the
   `[[tool.uv.index]]` section in `pyproject.toml`.
5. It prints the selected configuration and index URL.

After the script runs, run `uv lock` and `uv sync`.

You can select a configuration directly with `bash ./probe-hardware-info.bash cpu`,
`bash ./probe-hardware-info.bash cu128`, or `bash ./probe-hardware-info.bash cu130`.

# Dependency Management

Use `uv lock` after a dependency change.
Use `uv sync` to update `.venv`.
Use `uv run <command>` to run a command in the project environment.

Do not add a `requirements.txt` file.

# Testing

Run the full test suite with `uv run pytest`.

The tests are grouped by package area:

- `aid_in/tests/test_unified_cli.py` tests the unified `aid-in` command entry and model group help commands.
- `aid_in/tests/test_evaluation_metrics.py` tests the shared evaluation metrics helper.
- `aid_in/tests/test_pretrained.py` tests the shared pre-trained weight reuse helper.
- `aid_in/tests/gan/` tests the GAN command executables, configuration, acceleration modes, residual layers, and
  training checkpoints.
- `aid_in/tests/ddpm/` tests the DDPM command executables, configuration, acceleration modes, diffusion, denoiser
  structure, residual layers, stable U-Net, and training checkpoints.
- `aid_in/tests/dit/` tests the DiT command executables, configuration, acceleration modes, diffusion, denoiser
  structure, DiT model, MDT model, and training checkpoints.
- `aid_in/tests/fm/` tests the FM command executables, configuration, acceleration modes, flow matching schedule,
  ODE integration, denoiser structure, and training checkpoints.

The tests use the default test models and datasets in `aid_in_default_configs/test_data/`.
The test run creates and removes temporary folders in `.aid_in_test_data/`.

# Model Structure Checks

The default GAN structures load through `GenModeler` and `DiscModeler`.
The generator must map a `(batch, 3, 8, 8)` tensor to a `(batch, 3, 64, 64)` tensor.
The discriminator must map a `(batch, 3, 64, 64)` tensor to a `(batch, 1, 1, 1)` label.

The default DDPM denoiser loads through `DenoiserModeler`.
The default denoiser maps a noisy image tensor with shape `(batch, 3, 64, 64)` and a timestep tensor with shape
`(batch,)` to a predicted noise tensor with shape `(batch, 3, 64, 64)`.

The default DiT denoiser loads through `DenoiserModeler`.
The default denoiser maps a noisy image tensor with shape `(batch, 3, 64, 64)` and a continuous noise level tensor
with shape `(batch,)` to a predicted clean image tensor with shape `(batch, 3, 64, 64)`.

The default FM denoiser loads through `DenoiserModeler`.
The default denoiser maps an interpolant image tensor with shape `(batch, 3, 64, 64)` and a continuous time tensor
with shape `(batch,)` to a predicted velocity tensor with shape `(batch, 3, 64, 64)`.

The export paths use `torch.jit.script` and `torch.onnx.export`.
The ONNX export uses the legacy exporter with opset version 18.
Keep the model module interpolation paths export-compatible.

# Code Style

The code follows the Google Python Style Guide and the style guides in `__styles__/`.

Run `uv run ruff format .` to format the code and organize the imports.
Run `uv run ruff check .` to check the code.
The maximum line length is 119 characters.

Keep one complete sentence on each line in a docstring and in Markdown source files.
End each docstring paragraph and Markdown paragraph with a blank line.

# Release Workflow

Use `gbu` for the release workflow.

The repository uses the `main`, `rel`, and `dev` branches.
Create a feature commit with `gbu update-feature <branch-name> <message>`.
Merge the development updates with `gbu merge-dev-updates`.
Tag the main branch with `gbu tag-main v<major>.<minor>.<patch>`.
Push the branches and tags with `gbu push-updates`.

The current version is 3.5.0.

Run `bash ./switch-offload-mode.bash [auto|gpu|cpu|ssd]` to change the default training offload mode.
The optional `offload` extra installs `psutil` for CPU memory probing.

Do not commit `.venv`, app data, or test data.
