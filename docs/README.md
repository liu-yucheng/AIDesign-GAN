# AIDesign-GAN Documentation

AIDesign-GAN is a Python application for creating, training, generating from, and exporting GAN models.

# Documents

- [User guide](user-guide.md) describes installation, commands, and configuration.
- [Architecture](architecture.md) describes the package layout, modelers, and ResNet design.
- [Algorithms](algorithms.md) describes the fair loss functions and predictive training.
- [Development guide](development.md) describes the environment, tests, style, and release workflow.

# Quick Start

Run `uv sync` in the repository root to create `.venv` and install the application.

Run `uv run gan help` to see the commands.

Run `uv run pytest` to run the test suite.

# Key Facts

- The package name is `aidesign_gan`.
- The command name is `gan`.
- The Python requirement is 3.12 or newer.
- The default generator and discriminator use a ResNet resize-convolution design.
- The project metadata is in `pyproject.toml`.
- The dependency lock is in `uv.lock`.
