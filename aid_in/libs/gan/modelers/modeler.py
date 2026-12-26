"""Modeler."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import typing
from os import path as ospath

import torch
from torch import nn, optim

from aid_in.libs import offloading, pretrained
from aid_in.libs.gan import accelerations
from aid_in.libs.gan import optims as libs_optims
from aid_in.libs.gan.modelers import _helpers

# Aliases

_Adam = optim.Adam
_BCELoss = nn.BCELoss
_Callable = typing.Callable
_clear_checkpoint_files = _helpers.clear_checkpoint_files
_exists = ospath.exists
_find_checkpoint_locations = _helpers.find_checkpoint_locations
_find_model_sizes = _helpers.find_model_sizes
_find_params_init_func = _helpers.find_params_init_func
_find_params_noising_func = _helpers.find_params_noising_func
_find_save_locs = _helpers.find_save_locs
_join = ospath.join
_load_coords_state = _helpers.load_coords_state
_load_legacy_training_state = _helpers.load_legacy_training_state
_load_model_state = _helpers.load_model_state
_load_optimizer_state = _helpers.load_optimizer_state
_Module = nn.Module
_PredAdam = libs_optims.PredAdam
_rotate_checkpoint_files = _helpers.rotate_checkpoint_files
_save_coords_state = _helpers.save_coords_state
_save_model_state = _helpers.save_model_state
_save_optimizer_state = _helpers.save_optimizer_state
_save_torch_script = _helpers.save_torch_script
_save_onnx = _helpers.save_onnx
_setup_pred_adam = _helpers.setup_pred_adam
_Softsign = nn.Softsign
_torch_device = torch.device
_Union = typing.Union

# End


class Modeler:
    """Modeler base class."""

    pretrained_source_section_name = pretrained.DEFAULT_SOURCE_SECTION_NAME
    """Modelers configuration section name of a source pre-trained model."""
    pretrained_fallback_state_name = pretrained.DEFAULT_SOURCE_STATE_NAME
    """Fallback state file name relative to a source pre-trained model folder."""

    def __init__(
        self,
        model_path,
        config,
        device,
        gpu_count,
        aggressive_acceleration=accelerations.DEFAULT_AGGRESSIVE_ACCELERATION,
    ):
        """Initialize the instance with the given arguments.

        Args:
            model_path: a model path
            config: a modelers config
            device: Device to use.
                Will be the GPUs if they are available.
            gpu_count: Number of GPUs to use.
                0 means no GPU available.
                >= 1 means some GPUs available.
            aggressive_acceleration: an optional aggressive acceleration switch
        """
        self.model_path = model_path
        """Model path."""
        self.config = config
        """Discriminator / Generator modelers config subconfig."""
        self.device = device
        """Device to use, will be the GPUs if they are available."""
        self.gpu_count = gpu_count
        """Number of GPUs to use, >= 1 if GPUs are available."""
        self.aggressive_acceleration = accelerations.verify_acceleration(aggressive_acceleration)
        """Aggressive acceleration switch."""
        self.amp_dtype = accelerations.find_amp_dtype(self.aggressive_acceleration, self.device)
        """Automatic mixed precision data type or None when disabled."""
        self.non_blocking = bool(
            self.aggressive_acceleration and self.device is not None and self.device.type == "cuda"
        )
        """Whether to use non-blocking host-to-device transfers."""

        self.bce_loss = _BCELoss()
        """Binary cross entropy loss function."""
        self.softsign = _Softsign()
        """Softsign function."""
        self.torch_cpu = _torch_device("cpu")
        """Torch cpu."""
        self.eps = 1e-6
        """Epsilon, a small dummy value used to avoid NaNs in computation.

        Typically used to replace the result of 1 / inf.
        """
        self.wmm_factor = float(1)
        """Wasserstein metric mean factor.

        Used to control the slopes of the cluster losses.
        Possible values:
            When eps is 1e-6, the factor is 1.0.
                tensor(1.0) * softsign(logit(tensor(0.0), eps=1e-6)) == tensor(-0.9325).
                tensor(1.0) * softsign(logit(tensor(0.49), eps=1e-6)) == tensor(-0.0385).
        """

        self.model: _Union[_Module, None] = None
        """Model, a pytorch nn module, definitely runs on GPUs if they are available."""
        self.input_shape = None
        """Model input shape."""
        self.output_shape = None
        """Model output shape."""
        self.optim: _Union[_PredAdam, _Adam, None] = None
        """Optimizer, can run on GPUs if they are available."""
        self.noise_func: _Union[_Callable, None] = None
        """Model noise function."""
        self.size = None
        """Total size of the model."""
        self.training_size = None
        """Training size of the model, 0 if the model is not initialized to the training mode."""
        self.has_fairness = None
        """Whether the modeler has a fairness config."""
        self.saved_epoch_number = None
        """Epoch number of the latest saved checkpoint."""
        self.loaded_training_state = None
        """Training loop information loaded from the latest checkpoint."""
        self.pretrained_report: typing.Union[dict, None] = None
        """Match report from the latest pre-trained weight reuse."""
        self.offloading_plan = None
        """Training memory and offloading plan."""

    def _init_after_model_setup(self, train=True):
        """Initialize the instance with the given arguments after the model setup.

        Args:
            train: Training mode switch.
                Controls whether to setup self.optim
        """
        # Setup model parameters
        params_init_key = "params_init"

        if params_init_key in self.config:
            params_init_func = _find_params_init_func(self.config[params_init_key])
        else:
            params_init_func = _find_params_init_func()
        # end if

        self.model.apply(params_init_func)

        # Setup self.optim
        if train:
            self.optim = _setup_pred_adam(self.model, self.config["adam_optimizer"])

        self.model.train(train)

        # Setup self._noise_func
        params_noising_key = "params_noising"

        if params_noising_key in self.config:
            self.noise_func = _find_params_noising_func(self.config[params_noising_key])
        else:
            self.noise_func = _find_params_noising_func()
        # end if

        # Setup the self.*_size attributes
        size, training_size = _find_model_sizes(self.model)
        self.size = size
        self.training_size = training_size

        # Setup the self.has_* attributes
        self.has_fairness = "fairness" in self.config

    def has_pretrained(self):
        """Returns whether the modeler configuration selects a pre-trained model.

        Returns:
            result: whether a pre-trained model path is set
        """
        result = pretrained.has_pretrained_model(self.config)
        return result

    def load_pretrained(self):
        """Loads compatible weights from the configured pre-trained model.

        Every source tensor whose name and shape match the target model is copied.
        Missing source tensors and shape mismatches keep the target initialization.

        Returns:
            report: match report, or None when no pre-trained model is configured

        Raises:
            FileNotFoundError: if the pre-trained model or state file does not exist
            ValueError: if the weight type is unsupported or no parameter matches
        """
        if not self.has_pretrained():
            return None

        pretrained_model_path = str(self.config[pretrained.PRETRAINED_MODEL_PATH_KEY])
        location = pretrained.resolve_pretrained_state_location(
            self.model_path,
            pretrained_model_path,
            self.pretrained_source_section_name,
            self.pretrained_fallback_state_name,
        )
        weight_type = str(
            self.config.get(pretrained.PRETRAINED_WEIGHT_TYPE_KEY, pretrained.DEFAULT_PRETRAINED_WEIGHT_TYPE)
        )
        model_state, _, source_weight_type = pretrained.load_pretrained_states(location, weight_type)
        report = pretrained.apply_pretrained_state(self.model, model_state)
        report["source_model_path"] = pretrained_model_path
        report["source_state_location"] = location
        report["source_weight_type"] = source_weight_type
        self.pretrained_report = report
        return report

    def load(self):
        """Loads the latest model, optimizer, and coordinator checkpoint files."""
        locs = _find_save_locs(self.model_path, self.config)
        state_loc, optim_loc, coords_loc = locs
        slot_locs = _find_checkpoint_locations(state_loc, optim_loc, coords_loc)
        state_current, optim_current, coords_current = slot_locs["curr"]
        self.loaded_training_state = None

        if _exists(state_current):
            _load_model_state(state_current, self.model, self.torch_cpu, self.device)

            if self.optim is not None:
                _load_optimizer_state(optim_current, self.optim)
            # end if

            training_state, epoch_number = _load_coords_state(coords_current)
            self.loaded_training_state = training_state
            self.saved_epoch_number = epoch_number
        elif _exists(state_loc):
            _load_model_state(state_loc, self.model, self.torch_cpu, self.device)

            if self.optim is not None:
                _load_optimizer_state(optim_loc, self.optim)
            # end if

            training_state, epoch_number = _load_legacy_training_state(state_loc)
            self.loaded_training_state = training_state
            self.saved_epoch_number = epoch_number
        else:
            if self.has_pretrained():
                self.load_pretrained()
            # end if

            self.save(epoch_number=0, reset_history=True)
        # end if

    def save(self, training_state=None, epoch_number=None, reset_history=False):
        """Saves model, optimizer, and coordinator checkpoint files for the current epoch.

        Args:
            training_state: optional training loop information
            epoch_number: optional epoch number
            reset_history: whether to remove previous epoch checkpoints first
        """
        locs = _find_save_locs(self.model_path, self.config)
        state_loc, optim_loc, coords_loc = locs
        slot_locs = _find_checkpoint_locations(state_loc, optim_loc, coords_loc)
        state_current, optim_current, coords_current = slot_locs["curr"]
        same_epoch = self.saved_epoch_number is not None and self.saved_epoch_number == epoch_number
        has_epoch_history = self.saved_epoch_number is None or self.saved_epoch_number >= 1
        should_rotate = (
            not reset_history
            and epoch_number is not None
            and epoch_number >= 1
            and not same_epoch
            and has_epoch_history
            and _exists(state_current)
        )

        if reset_history:
            _clear_checkpoint_files(state_loc, optim_loc, coords_loc)
        elif should_rotate:
            _rotate_checkpoint_files(state_loc, optim_loc, coords_loc)
        # end if

        _save_model_state(self.model, state_current, self.torch_cpu, self.device)

        if self.optim is not None:
            _save_optimizer_state(self.optim, optim_current)
        # end if

        _save_coords_state(training_state, epoch_number, coords_current)
        self.saved_epoch_number = epoch_number

    def export_model(self, to_path, script_name, onnx_name):
        """Exports the model TorchScript and ONNX with the give args.

        Args:
            to_path: a path
            script_name: a script name
            onnx_name: an ONNX name
        """
        to_path = str(to_path)
        script_name = str(script_name)
        onnx_name = str(onnx_name)

        script_loc = _join(to_path, script_name)
        onnx_loc = _join(to_path, onnx_name)

        _save_torch_script(self.model, script_loc, self.input_shape, self.torch_cpu, self.device)
        _save_onnx(self.model, onnx_loc, self.input_shape, self.torch_cpu, self.device)

    def apply_offloading_plan(self, plan):
        """Applies a training memory plan to the modeler and its model.

        Args:
            plan: an optional training memory plan
        """
        self.offloading_plan = plan
        checkpointing = bool(plan is not None and plan.activation_checkpointing)
        offloading.set_activation_checkpointing(self.model, checkpointing)

    def activation_offloading(self):
        """Creates the activation offloading context selected by the memory plan.

        Returns:
            result: an activation offload context or a null context
        """
        result = offloading.create_activation_offload_context(self.offloading_plan)
        return result

    def autocast(self):
        """Creates the automatic mixed precision context for this modeler.

        Returns:
            result: a torch.autocast context or a null context
        """
        result = accelerations.create_autocast_context(self.amp_dtype)
        return result

    def clear_grads(self):
        """Clears the gradients by calling the zero_grad function of self.model and self.optim."""
        self.model.zero_grad()
        self.optim.zero_grad()

    def predict(self):
        """Updates self.model to the predicted state by calling the predict function of self.optim."""
        self.optim.predict()

    def step_optim(self):
        """Updates self.model by calling the step function of self.optim."""
        self.optim.step()

    def restore(self):
        """Restores self.model to the before prediction state by calling the restore function of self.optim."""
        self.optim.restore()

    def apply_noise(self):
        """Applies the noise function self._noise_func to self.model.

        Raises:
            ValueError: if self._noise_func is None
        """
        if self.noise_func is None:
            raise ValueError("self.noise_func cannot be None")

        self.model.apply(self.noise_func)
