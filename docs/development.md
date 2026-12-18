# AIDesign-GAN Development Guide

# Environment

AIDesign-GAN uses `uv` with Python 3.12.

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
4. It rewrites the `torch` and `torchvision` entries in `[tool.uv.sources]` and the `[[tool.uv.index]]` section in
   `pyproject.toml`.
5. It prints the selected configuration and index URL.

After the script runs, run `uv lock` and `uv sync`.

You can select a configuration directly with `bash ./probe-hardware-info.bash cpu`, `bash ./probe-hardware-info.bash
cu128`, or `bash ./probe-hardware-info.bash cu130`.

# Dependency Management

Use `uv lock` after a dependency change.
Use `uv sync` to update `.venv`.
Use `uv run <command>` to run a command in the project environment.

Do not add a `requirements.txt` file.

# Testing

Run the full test suite with `uv run pytest`.

The test suite in `aidesign_gan/tests/test_as_blackbox.py` tests the command executables as a black box.
It tests the help, info, status, reset, welcome, create, model, dataset, train, generate, and export commands.

The tests use the default test model and dataset in `aidesign_gan_default_configs/test_data/`.
The test run creates and removes temporary folders in the repository root.

# Model Structure Checks

The default structures load through `GenModeler` and `DiscModeler`.
The generator must map a `(batch, 32, 2, 2)` tensor to a `(batch, 3, 64, 64)` tensor.
The discriminator must map a `(batch, 3, 64, 64)` tensor to a `(batch, 1, 1, 1)` label.

The export path uses `torch.jit.script` and `torch.onnx.export`.
The ONNX export uses the legacy exporter with opset version 18.
Keep the residual module interpolation paths export-compatible.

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

The current major version is 2.0.0.

Do not commit `.venv`, app data, test data, or local-only agent files.
