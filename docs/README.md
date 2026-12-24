# AIDesign-In-Modeling Documentation

AIDesign-In-Modeling is a Python application for creating, training, generating from, and exporting GAN, DDPM, and
DiT models.

# Documents

- [User guide](user-guide.md) describes installation, commands, model folders, and evaluation results.
- [Architecture](architecture.md) describes the unified package layout, shared libraries, and model subpackages.
- [Algorithms](algorithms.md) describes the GAN, DDPM, and DiT algorithms and losses.
- [Development guide](development.md) describes the environment, tests, style, and release workflow.

# Quick Start

Run `uv sync` in the repository root to create `.venv` and install the application.

Run `uv run aid-in help` to see the model groups.

Run `uv run aid-in gan help`, `uv run aid-in ddpm help`, or `uv run aid-in dit help` to see the commands of each
model group.

Run `uv run pytest` to run the test suite.

# Key Facts

- The package name is `aid_in`.
- The command name is `aid-in`.
- The model subpackages are `aid_in.gan`, `aid_in.ddpm`, and `aid_in.dit`.
- The default configuration folder is `aid_in_default_configs/`.
- The local app data folder is `.aid_in_appdata/`.
- The local test data folder is `.aid_in_test_data/`.
- The Python requirement is 3.12 or newer.
- The project metadata is in `pyproject.toml`.
- The dependency lock is in `uv.lock`.
