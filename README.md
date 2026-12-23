<!---
Copyright 2021-2026 Yucheng Liu. Under the AGPL 3.0 License.
AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .
-->

# AIDesign-GAN

AIDesign GAN modeling application.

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
5. Run `uv run gan help` to check the command installation.

The project metadata and dependency pins are in `pyproject.toml` and `uv.lock`.

# Usage

Run the application from the repository root with `uv run gan <command> ...`.

- `uv run gan help` shows the command help page.
- `uv run gan info` shows the package information.
- `uv run gan create <path-to-model>` creates a model folder with the default configuration.
- `uv run gan status` shows the current command statuses.
- `uv run gan model <path-to-model>` selects the model for the next session.
- `uv run gan dataset <path-to-dataset>` selects the dataset for the next training session.
- `uv run gan train` starts a training session.
- `uv run gan generate` starts a generation session.
- `uv run gan export <path-to-export>` exports the selected model to TorchScript and ONNX.
- `uv run gan reset` resets the app data.
- `uv run gan welcome` shows the welcome message.

# Help Page

```text
Usage: gan <command> ...
==== Commands ====
help:
    When:   You need help info. For example, now.
    How-to: gan help
info:
    When:   You need package info.
    How-to: gan info
create:
    When:   You create a new model with the defaults.
    How-to: gan create <path-to-model>
status:
    When:   You check the status of the train and generate commands.
    How-to: gan status
model:
    When:   You select the model for the next training or generation session.
    How-to: gan model <path-to-model>
dataset:
    When:   You select the dataset for the next training session.
    How-to: gan dataset <path-to-dataset>
train:
    When:   You start a training session.
    How-to: gan train
    Notes:
        You will be prompted with the command status. You need to confirm to continue. Depending on your training
        configs, the training session might take minutes, hours, or several days.
generate:
    When:   You start a generation session.
    How-to: gan generate
    Notes:
        You will be prompted with the command status. You need to confirm to continue. Depending on your generation
        configs, the generation session might take seconds or minutes.
export:
    When:   You want to export a selected model to a path for the use in other software products.
    How-to: gan export <path-to-export>
    Notes:  You can use the model export in any software product, including the proprietary ones.
reset:
    When:   You want to reset the app data, which includes the command statuses.
    How-to: gan reset
    Notes:  You will lose the current command statuses after the reset.
welcome:
    When:   You want to display the welcome message.
    How-to: gan welcome
```

# Default Neural Network Design

The default generator and discriminator use a weighted layer shortcut (WLS) ResNet resize-convolution design.

The design extends the reference assignment implementation and provides the following library modules:

- `WeightedLayerShortcut` is a learnable softmax weighted sum of the raw input and previous layer outputs.
- `ResidualConvolution` is a resize-convolution layer with a weighted layer shortcut.
- `ResidualLinear` is a linear layer with a weighted layer shortcut.
- `ResidualSequential` passes the raw sequence input and all previous layer outputs to each residual layer.
- `StaticReshape` reshapes a batched tensor into a fixed trailing shape.

For each residual layer, the shortcut is a softmax weighted sum of the raw input and all previous layer outputs.
Each source has one learnable scalar weight logit.
The logits start at zero, so all source weights initialize equal.
Feature counts and tensor shapes are matched with linear interpolation.
Spatial sizes are matched with bilinear interpolation.

Every residual convolution uses reflection padding by default.

The default generator maps a `3 x 8 x 8` noise tensor to a `3 x 64 x 64` image.
The default discriminator maps a `3 x 64 x 64` image to a `1 x 1 x 1` label.
The default configuration keeps the 64 by 64 image resolution and the 8 by 8 noise resolution with 3 noise channels.

# Features

## Fair Losses

The fair loss objective combines a classic adversarial loss with a cluster loss.
The fair objective extends the classic GAN loss in [1] and the Wasserstein metric loss in [3].

See [the algorithm documentation](docs/algorithms.md) for the full equations.

## Predictive Trainings

The predictive training method updates the optimizer state with a prediction factor.
The method follows the prediction technique in [2] and adds a non-trivial prediction factor.

See [the algorithm documentation](docs/algorithms.md) for the full description.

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
- [Development guide](docs/development.md)

# Other `README` Files

Other `README.*` files in this repository are listed below.

- [GAN model `README`](aidesign_gan_default_configs/gan_model/README.md)
- [GAN export `README`](aidesign_gan_default_configs/gan_export/README.md)

# Code Style

The source code follows the Google Python Style Guide and the repository style guides in `__styles__/`.

Use `uv run ruff format .` for formatting and imports.
Use `uv run ruff check .` for lint checks.
The maximum line length is 119 characters.

# References

**Note:** The references use the IEEE style.
The IEEE style guide is available at https://ieeeauthorcenter.ieee.org/wp-content/uploads/IEEE-Reference-Guide.pdf .

**[1]** I. J. Goodfellow et al. (Jun. 2014). Generative Adversarial Networks. arXiv [Online]. Available:
https://arxiv.org/abs/1406.2661

**[2]** A. Yadav, S. Shah, Z. Xu, D. Jacobs, and T. Goldstein. (Feb. 2018). Stabilizing Adversarial Nets With
Prediction Methods. arXiv [Online]. Available: https://arxiv.org/abs/1705.07364

**[3]** M. Arjovsky, S. Chintala, and L. Bottou. (Dec. 2017). Wasserstein GAN. arXiv [Online]. Available:
https://arxiv.org/abs/1701.07875

**[4]** "PyTorch DCGAN tutorial." PyTorch official website.
https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html (accessed Apr. 28, 2022).

**[5]** "PyTorch Adam optimizer source code." PyTorch official website.
https://pytorch.org/docs/stable/_modules/torch/optim/adam.html#Adam (accessed Apr. 28, 2022).

**[6]** A. Odena, V. Dumoulin, and C. Olah. (Oct. 2016). Deconvolution and Checkerboard Artifacts. Distill [Online].
Available: https://distill.pub/2016/deconv-checkerboard/

**[7]** A. Radford, L. Metz, and S. Chintala. (Jan. 2016). Unsupervised Representation Learning with Deep Convolutional
Generative Adversarial Networks. arXiv [Online]. Available: https://arxiv.org/abs/1511.06434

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
