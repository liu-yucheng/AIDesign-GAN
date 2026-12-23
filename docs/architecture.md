# AIDesign-GAN Architecture

# Package Layout

```text
aidesign_gan/
  __init__.py
  exes/
    gan.py
    gan_create.py
    gan_dataset.py
    gan_export.py
    gan_generate.py
    gan_help.py
    gan_info.py
    gan_model.py
    gan_reset.py
    gan_status.py
    gan_train.py
    gan_welcome.py
  libs/
    algos/
    contexts/
    coords/
    modelers/
    results/
    configs.py
    defaults.py
    optims.py
    pack_info.py
    statuses.py
    structs.py
    utils.py
  tests/
    test_as_blackbox.py
aidesign_gan_default_configs/
  app_data/
  gan_export/
  gan_model/
  test_data/
docs/
```

# Command Layer

`aidesign_gan/exes/gan.py` is the main command entry point.
It reads the first argument and dispatches to one command executable in `aidesign_gan/exes/`.

Each command executable reads the app data from `.aidesign_gan_app_data/`.
The default app data files are in `aidesign_gan_default_configs/app_data/`.

# Library Layer

`aidesign_gan/libs/configs.py` defines and verifies the coordinate configuration and modeler configuration classes.

`aidesign_gan/libs/accelerations.py` configures the PyTorch acceleration settings for the aggressive acceleration
switch. The `true` value targets maximum speed, and the `false` value targets exact reproducibility. It also selects
automatic mixed precision on supported CUDA devices.

`aidesign_gan/libs/contexts/` holds context objects for training, generation, and export.
A context object holds the resolved configuration, random seed, hardware device, dataset or noise batches, and
modelers.

`aidesign_gan/libs/coords/` holds the training, generation, and export coordinators.
A coordinator prepares the context, runs the session, and writes the results and logs.

`aidesign_gan/libs/algos/` holds the training algorithms.
Each algorithm updates the generator and discriminator modelers with the configured loss and optimizer.

`aidesign_gan/libs/modelers/` holds the modeler classes and model helper functions.

`aidesign_gan/libs/results/` writes logs, plots, and image grids.

`aidesign_gan/libs/optims.py` implements the predictive Adam optimizer.

`aidesign_gan/libs/statuses.py` defines the status files in the app data folder.

`aidesign_gan/libs/structs.py` loads the Python structure fragment.

`aidesign_gan/libs/utils.py` provides JSON input and output helpers and a dot-access dictionary.

# Modeler Layer

`Modeler` in `aidesign_gan/libs/modelers/modeler.py` is the base class for the generator and discriminator modelers.
It applies the parameter initialization, creates the optimizer, applies parameter noise, and provides load, save, and
export methods.

`GenModeler` in `aidesign_gan/libs/modelers/gen_modeler.py` owns the generator model and training methods.

`DiscModeler` in `aidesign_gan/libs/modelers/disc_modeler.py` owns the discriminator model and training methods.

`aidesign_gan/libs/modelers/_helpers.py` provides state loading, TorchScript export, ONNX export, parameter
initialization, parameter noising, and fairness factor parsing.

# Weighted Layer Shortcut Modules

`aidesign_gan/libs/modelers/residual.py` defines the weighted layer shortcut (WLS) resize-convolution modules.
The modules extend the reference ResNet design from the AIDesign assignment implementation with weighted layer
shortcuts.

The public modules are:

- `WeightedLayerShortcut` is a learnable softmax weighted sum of the raw input and previous layer outputs.
- `ResidualConvolution` is a resize-convolution layer with a weighted layer shortcut.
- `ResidualLinear` is a linear layer with a weighted layer shortcut.
- `ResidualSequential` passes the raw sequence input and all previous layer outputs to each residual layer.
- `StaticReshape` reshapes a batched tensor into a fixed trailing shape.

The package exports `WeightedLayerShortcut`, `ResidualConvolution`, `ResidualLinear`, and `ResidualSequential`
from `aidesign_gan.libs.modelers`.

## Weighted Layer Shortcut

Each residual layer has one learnable scalar parameter for each shortcut source.
The shortcut uses the softmax of the source parameters as the blend coefficients.
The direct pass is the weighted sum of the processed raw input and all processed previous layer outputs.
All source parameters start at zero, so all initial blend coefficients are equal.
Feature counts and tensor shapes are matched with linear interpolation.
Spatial sizes are matched with bilinear interpolation.

## ResidualConvolution

The layer resizes the previous-layer input with bilinear interpolation when `resize_factor` is not 1.0.
The learnable residual is a 3 by 3 convolution with stride 1 and padding 1.
The convolution uses reflection padding by default.
The residual branch applies batch normalization and an activation.
The weighted layer shortcut matches each source to the residual spatial size and channel count.
The layer adds the residual and the weighted layer shortcut and applies the activation.

## ResidualLinear

The layer computes a learnable linear residual from the previous-layer input.
The weighted layer shortcut flattens each source and matches its feature count with linear interpolation.
The layer adds the residual and the weighted layer shortcut and applies the activation.

## ResidualSequential

The sequence stores the raw input tensor before it applies the first layer.
Each residual layer receives the previous-layer output and the list of raw input and previous module outputs.
Modules that are not residual layers receive only the previous-layer output.
The sequence appends each module output to the shortcut history.

## Default Generator

The default generator flattens the `3 x 8 x 8` noise input and maps it through four `ResidualLinear` layers to a
`160 x 4 x 4` feature map.
It then applies the reference decoder convolution schedule.
The decoder schedule upsamples from 4 by 4 to 8 by 8, 16 by 16, and 32 by 32.
A final `ResidualConvolution` resizes the 32 by 32 map to the configured image resolution.
The default configuration uses a 64 by 64 output with a 2.0 resize factor.
The final layer has no activation before the `Tanh` output.

## Default Discriminator

The default discriminator applies a `ResidualConvolution` with a 0.5 resize factor to map the 64 by 64 input to 32 by
32.
It then applies the reference encoder convolution schedule.
The encoder downsamples from 32 by 32 to 16 by 16, 8 by 8, and 4 by 4.
It flattens the `160 x 4 x 4` feature map and applies three `ResidualLinear` layers.
A linear head produces the label values and a `Sigmoid` activation maps them to the range from 0 to 1.
`StaticReshape` restores the label shape to `(label_channel_count, label_resolution, label_resolution)`.

## Feature Map Scale

The structure files scale the reference channel counts by `feature_map_count / 64`.
The default `feature_map_count` is 64, so the default model uses the exact reference channel counts.

## Export Support

The residual modules support TorchScript scripting and ONNX export.
The interpolations use fixed channel and feature dimensions that the exporters can convert.
The export helper uses the legacy ONNX exporter with opset version 18.

# Result Folders

Training writes plots, logs, and images to `Training-Results/`.
Generation writes image grids and logs to `Generation-Results/`.
Export writes the model files, configuration files, preview image, and logs to the export folder.
