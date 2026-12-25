# AIDesign-In-Modeling Documentation

AIDesign-In-Modeling is a Python application for creating, training, generating from, and exporting GAN, DDPM, DiT,
and FM models.

# Documents

- [User guide](user-guide.md) describes installation, commands, model folders, and evaluation results.
- [Architecture](architecture.md) describes the unified package layout, shared libraries, and model subpackages.
- [Algorithms](algorithms.md) describes the GAN, DDPM, DiT, and FM algorithms and losses.
- [FM research notes](fm-research.md) describes the flow matching literature and selected techniques.
- [Training acceleration research](training-acceleration-research.md) describes the memory capacity options and local
  measurements.
- [Development guide](development.md) describes the environment, tests, style, and release workflow.

# Quick Start

Run `uv sync` in the repository root to create `.venv` and install the application.

Run `uv run aid-in help` to see the model groups.

Run `uv run aid-in gan help`, `uv run aid-in ddpm help`, `uv run aid-in dit help`, or `uv run aid-in fm help` to
see the commands of each model group.

Run `uv run pytest` to run the test suite.

# Key Facts

- The package name is `aid_in`.
- The command name is `aid-in`.
- The model library subpackages are `aid_in.libs.gan`, `aid_in.libs.ddpm`, `aid_in.libs.dit`, and `aid_in.libs.fm`.
- The default configuration folder is `aid_in_default_configs/`.
- The local app data folder is `.aid_in_appdata/`.
- The local test data folder is `.aid_in_test_data/`.
- The Python requirement is 3.12 or newer.
- The project metadata is in `pyproject.toml`.
- The dependency lock is in `uv.lock`.
