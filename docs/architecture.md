# AIDesign-In-Modeling Architecture

# Package Layout

```text
aid_in/
  __init__.py
  exes/
    __init__.py
    help.py
    info.py
    gan/
      __init__.py
      create.py
      dataset.py
      export.py
      generate.py
      help.py
      info.py
      model.py
      reset.py
      status.py
      train.py
      welcome.py
    ddpm/
      __init__.py
      common.py
      create.py
      dataset.py
      export.py
      generate.py
      help.py
      info.py
      model.py
      reset.py
      status.py
      train.py
      welcome.py
    dit/
      __init__.py
      common.py
      create.py
      dataset.py
      export.py
      generate.py
      help.py
      info.py
      model.py
      reset.py
      status.py
      train.py
      welcome.py
    fm/
      __init__.py
      common.py
      create.py
      dataset.py
      export.py
      generate.py
      help.py
      info.py
      model.py
      reset.py
      status.py
      train.py
      welcome.py
  libs/
    __init__.py
    defaults.py
    evaluation.py
    offloading.py
    pack_info.py
    pretrained.py
    gan/
      __init__.py
    ddpm/
      __init__.py
    dit/
      __init__.py
    fm/
      __init__.py
  tests/
    test_evaluation_metrics.py
    test_offloading.py
    test_pretrained.py
    test_unified_cli.py
    gan/
    ddpm/
    dit/
    fm/
aid_in_default_configs/
  app_data/
  gan_export/
  gan_model/
  ddpm_export/
  ddpm_model/
  dit_export/
  dit_model/
  fm_export/
  fm_model/
  test_data/
    gan/
    ddpm/
    dit/
    fm/
docs/
```

# Command Layer

`aid_in/exes/__init__.py` is the unified command entry point.
It reads the first argument, selects a model group, and dispatches the remaining arguments to the model group
executable.

The model group executables are:

- `aid_in/exes/gan/__init__.py` for the `aid-in gan <command> ...` commands.
- `aid_in/exes/ddpm/__init__.py` for the `aid-in ddpm <command> ...` commands.
- `aid_in/exes/dit/__init__.py` for the `aid-in dit <command> ...` commands.
- `aid_in/exes/fm/__init__.py` for the `aid-in fm <command> ...` commands.

`aid_in/exes/help.py` and `aid_in/exes/info.py` implement the top-level help and info commands.

Each model group executable dispatches to its child command modules in its package directory.
Each child command reads the app data from `.aid_in_appdata/`.
The default app data files are in `aid_in_default_configs/app_data/`.

# Shared Library Layer

`aid_in/libs/defaults.py` defines the unified repository paths for the default configurations, app data, and test
data.

`aid_in/libs/pack_info.py` reads the unified `aid-in` package metadata at runtime.

`aid_in/libs/evaluation.py` implements the shared evaluation metrics helper.
The helper compares training and generated image tensors and writes the metric JSON file, the metric CSV file, and
the histogram comparison figure.

`aid_in/libs/offloading.py` implements the shared training memory detector, estimator, planner, and activation
offload contexts.
The planner selects GPU-resident training first, GPU-only activation checkpointing and gradient accumulation second,
CPU activation offloading third, and SSD activation offloading last.
The module imports optional dependencies only inside the functions that need them.

`aid_in/libs/pretrained.py` implements the shared pre-trained weight reuse helper.
The helper resolves a pre-trained model folder or state file, selects raw or EMA source weights, and copies every
source tensor whose name and shape match the target model.
Missing source keys and shape mismatches keep the target initialization.
The GAN, DDPM, DiT, and FM modeler base classes apply the helper during fresh training initialization and record a
match report in the training log.

# GAN Subpackage

`aid_in/libs/gan/configs.py` defines and verifies the coordinate configuration and modeler configuration classes.
`aid_in/libs/gan/contexts/` holds context objects for training, generation, and export.
`aid_in/libs/gan/coords/` holds the training, generation, and export coordinators.
`aid_in/libs/gan/algos/` holds the `alt_sgd_algo`, `pred_alt_sgd_algo`, and `fair_pred_alt_sgd_algo` training
algorithms.
`aid_in/libs/gan/modelers/` holds the modeler classes and the weighted layer shortcut residual modules.
`aid_in/libs/gan/results/` writes logs, plots, and image grids.
`aid_in/libs/gan/optims.py` implements the predictive Adam optimizer.
`aid_in/libs/gan/statuses.py` defines the status files in the app data folder.
`aid_in/libs/gan/structs.py` loads the Python structure fragment.

`Modeler` is the base class for the generator and discriminator modelers.
`GenModeler` owns the generator model and training methods.
`DiscModeler` owns the discriminator model and training methods.
`aid_in/libs/gan/modelers/residual.py` provides `WeightedLayerShortcut`, `ResidualConvolution`, `ResidualLinear`,
`ResidualSequential`, and `StaticReshape`.

The default generator maps a `3 x 8 x 8` noise tensor to a `3 x 64 x 64` image.
The default discriminator maps a `3 x 64 x 64` image to a `1 x 1 x 1` label.
Every residual convolution uses reflection padding by default.

# DDPM Subpackage

`aid_in/libs/ddpm/configs.py` defines and verifies the coordinator, modeler, export, and format configuration classes.
`aid_in/libs/ddpm/diffusion.py` implements the linear and cosine beta schedules, the forward noising equation, the
clean image estimate, evenly spaced sampling indices, and the reverse transition.
`aid_in/libs/ddpm/contexts/` holds context objects for training, generation, and export.
`aid_in/libs/ddpm/coords/` holds the training, generation, and export coordinators.
`aid_in/libs/ddpm/algos/` holds the `DenoisingDiffusionAlgo` training algorithm.
`aid_in/libs/ddpm/modelers/` holds the modeler classes, the residual resize-convolution modules, and the residual
U-Net denoiser.
`aid_in/libs/ddpm/results/` writes logs, plots, and image grids.

`aid_in/libs/ddpm/modelers/denoising_unet.py` defines the weighted layer shortcut residual U-Net denoiser.
The denoiser uses four resolution levels with channel multipliers `[1, 2, 2, 4]`.
Each resolution level has two timed residual convolution blocks.
Each down stage, bottleneck, and up stage shares one shortcut history across its residual layers.
The default denoiser maps a noisy `3 x 64 x 64` image and a timestep index to a `3 x 64 x 64` predicted noise tensor.

Training writes plots, logs, and denoising previews to `Training-Results/`.
Training writes evaluation results to `Evaluation/`.
The evaluation results include `training_vs_generated_25_5x5.png`, `evaluation_metrics.json`,
`evaluation_metrics.csv`, and `training_vs_generated_histograms.png`.
Generation writes image grids and logs to `Generation-Results/`.
Export writes the model files, configuration files, preview image, and logs to the export folder.

# DiT Subpackage

`aid_in/libs/dit/configs.py` defines and verifies the coordinator, modeler, export, and format configuration classes.
`aid_in/libs/dit/diffusion.py` implements the continuous-time MDT diffusion helper, log-logistic noise level
sampling, Karras preconditioning weights, the exponential sigma schedule, and the deterministic DDIM step.
`aid_in/libs/dit/contexts/` holds context objects for training, generation, and export.
`aid_in/libs/dit/coords/` holds the training, generation, and export coordinators.
`aid_in/libs/dit/algos/` holds the `DenoisingDiffusionAlgo` training algorithm.
`aid_in/libs/dit/modelers/` holds the modeler classes, the interpolation helper, the Attention Residuals module,
the DiT blocks, and the MDT Diffusion Transformer denoiser.
`aid_in/libs/dit/results/` writes logs, plots, and image grids.

`aid_in/libs/dit/modelers/mdt_model.py` defines the MDT Diffusion Transformer denoiser.
`aid_in/libs/dit/modelers/attention_residuals.py` defines the Full Attention Residuals module.
`aid_in/libs/dit/modelers/dit_model.py` holds the shared attention, feed-forward, patch embedding, and position
modules and the earlier Diffusion Transformer denoiser.
The model applies Karras preconditioning and continuous-time diffusion following Reuss et al. (2024).
Each MDT decoder block uses AdaLN-Zero conditioning and Full Attention Residuals.
The default denoiser maps a noisy `3 x 64 x 64` image and a continuous noise level to a `3 x 64 x 64` predicted clean
image tensor.

Training writes plots, logs, and denoising previews to `Training-Results/`.
Training writes evaluation results to `Evaluation/`.
The evaluation results include `training_vs_generated_25_5x5.png`, `evaluation_metrics.json`,
`evaluation_metrics.csv`, and `training_vs_generated_histograms.png`.
Generation writes image grids and logs to `Generation-Results/`.
Export writes the model files, configuration files, preview image, and logs to the export folder.

# FM Subpackage

`aid_in/libs/fm/flow_matching.py` implements the optimal-transport conditional flow matching schedule,
logit-normal time sampling, resolution-dependent time shift, and deterministic ODE integration with Euler and Heun
solvers and linear or ease-in-out time profiles.

`aid_in/libs/fm/configs.py` defines and verifies the coordinator, modeler, export, and format configuration classes.
`aid_in/libs/fm/contexts/` holds context objects for training, generation, and export.
`aid_in/libs/fm/coords/` holds the training, generation, and export coordinators.
`aid_in/libs/fm/algos/` holds the `FlowMatchingAlgo` training algorithm.
`aid_in/libs/fm/modelers/` holds the flow matching modeler, the MDT Diffusion Transformer velocity predictor, and the
reused Attention Residuals and interpolation modules.
`aid_in/libs/fm/results/` writes logs, plots, and image grids.

`aid_in/libs/fm/modelers/flow_mdt_model.py` defines `FlowMDTDenoiser`.
The denoiser uses an MDT encoder-decoder with AdaLN-Zero conditioning and Full Attention Residuals.
It predicts the velocity field for a linear-interpolant state and a continuous flow time.
The default modeler configuration uses logit-normal time sampling, exponential moving average weights, and a cosine
learning rate schedule with warmup.
The denoiser modeler saves the raw weights and exponential moving average weights in each epoch state file.

Training writes plots, logs, and previews to `Training-Results/`.
Training writes evaluation results to `Evaluation/`.
The evaluation results include `training_vs_generated_25_5x5.png`, `evaluation_metrics.json`,
`evaluation_metrics.csv`, and `training_vs_generated_histograms.png`.
Generation writes image grids and logs to `Generation-Results/`.
Export writes the model files, configuration files, preview image, and logs to the export folder.

# Configuration Storage

The default configurations are in `aid_in_default_configs/`.
The local app data is in `.aid_in_appdata/`.
The local test data is in `.aid_in_test_data/`.
Each model group keeps its own model, export, and test data subfolders under the default configuration folder.
