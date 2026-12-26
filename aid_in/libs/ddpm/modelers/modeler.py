"""Modeler base class."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import os
import pathlib
import typing

import torch

from aid_in.libs import offloading, pretrained
from aid_in.libs.ddpm import accelerations
from aid_in.libs.ddpm.modelers import _helpers


class Modeler:
    """Modeler base class."""

    def __init__(
        self,
        model_path: typing.Union[str, pathlib.Path],
        config: dict,
        device: torch.device,
        gpu_count: int,
        aggressive_acceleration: typing.Any = accelerations.DEFAULT_AGGRESSIVE_ACCELERATION,
    ) -> None:
        """Initialize the modeler.

        Args:
            model_path (typing.Union[str, pathlib.Path]): Model folder path.
            config (dict): Model configuration.
            device (torch.device): Device for model execution.
            gpu_count (int): Number of GPUs to use.
            aggressive_acceleration (typing.Any): Aggressive acceleration switch.
        """
        self.model_path = str(model_path)
        """Model folder path."""
        self.config = config
        """Model configuration."""
        self.device = device
        """Device for model execution."""
        self.gpu_count = int(gpu_count)
        """Number of GPUs to use."""
        self.aggressive_acceleration = accelerations.verify_acceleration(aggressive_acceleration)
        """Aggressive acceleration switch."""
        self.amp_dtype = accelerations.find_amp_dtype(self.aggressive_acceleration, self.device)
        """Automatic mixed precision data type, or None."""
        self.non_blocking = bool(
            self.aggressive_acceleration and self.device is not None and self.device.type == "cuda"
        )
        """Whether to use non-blocking host-to-device transfers."""
        self.torch_cpu = torch.device("cpu")
        """CPU device."""

        self.model: typing.Union[torch.nn.Module, None] = None
        """Model module."""
        self.input_shapes: typing.Union[list[list[int]], None] = None
        """Input tensor shapes."""
        self.input_dtypes: typing.Union[list[torch.dtype], None] = None
        """Input tensor data types."""
        self.input_names: typing.Union[list[str], None] = None
        """Input tensor names."""
        self.output_shape: typing.Union[list[int], None] = None
        """Output tensor shape."""
        self.optim: typing.Union[torch.optim.Optimizer, None] = None
        """Optimizer."""
        self.size: typing.Union[int, None] = None
        """Total model parameter count."""
        self.training_size: typing.Union[int, None] = None
        """Training model parameter count."""
        self.saved_epoch_number: typing.Union[int, None] = None
        """Epoch number of the latest saved checkpoint."""
        self.loaded_training_state: typing.Union[dict, None] = None
        """Training loop information loaded from the latest checkpoint."""
        self.pretrained_report: typing.Union[dict, None] = None
        """Match report from the latest pre-trained weight reuse."""
        self.offloading_plan: typing.Union[offloading.MemoryPlan, None] = None
        """Training memory and offloading plan."""

    def _init_after_model_setup(self, train: bool = True) -> None:
        """Initialize parameters, optimizer, and size fields after model setup.

        Args:
            train (bool): Whether to create the optimizer.
        """
        if "params_init" in self.config:
            params_init_func = _helpers.find_params_init_func(self.config["params_init"])
        else:
            params_init_func = _helpers.find_params_init_func()

        self.model.apply(params_init_func)

        if train:
            self.optim = _helpers.setup_optimizer(self.model, self.config["adam_optimizer"])

        self.model.train(train)
        size, training_size = _helpers.find_model_sizes(self.model)
        self.size = size
        self.training_size = training_size

    def has_pretrained(self) -> bool:
        """Return whether the modeler configuration selects a pre-trained model.

        Returns:
            bool: Whether a pre-trained model path is set.
        """
        result = pretrained.has_pretrained_model(self.config)
        return result

    def load_pretrained(self) -> typing.Union[dict, None]:
        """Load compatible weights from the configured pre-trained model.

        The method uses every source tensor whose name and shape match the target model.
        Missing source tensors and shape mismatches keep the target initialization.

        Returns:
            typing.Union[dict, None]: Match report, or None when no pre-trained model is configured.

        Raises:
            FileNotFoundError: If the pre-trained model or state file does not exist.
            ValueError: If the weight type is unsupported or no parameter matches.
        """
        if not self.has_pretrained():
            return None

        pretrained_model_path = str(self.config[pretrained.PRETRAINED_MODEL_PATH_KEY])
        location = pretrained.resolve_pretrained_state_location(self.model_path, pretrained_model_path)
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

    def load(self) -> None:
        """Load the latest model, optimizer, and coordinator checkpoint files."""
        state_location, optimizer_location, coords_location = _helpers.find_save_locations(
            self.model_path, self.config
        )
        slot_locations = _helpers.find_checkpoint_locations(state_location, optimizer_location, coords_location)
        state_current, optimizer_current, coords_current = slot_locations["curr"]
        self.loaded_training_state = None

        if os.path.exists(state_current):
            _helpers.load_model_state(state_current, self.model, self.torch_cpu, self.device)

            if self.optim is not None:
                _helpers.load_optimizer_state(optimizer_current, self.optim)

            training_state, epoch_number = _helpers.load_coords_state(coords_current)
            self.loaded_training_state = training_state
            self.saved_epoch_number = epoch_number
        elif os.path.exists(state_location):
            _helpers.load_model_state(state_location, self.model, self.torch_cpu, self.device)

            if self.optim is not None:
                _helpers.load_optimizer_state(optimizer_location, self.optim)

            training_state, epoch_number = _helpers.load_legacy_training_state(state_location)
            self.loaded_training_state = training_state
            self.saved_epoch_number = epoch_number
        else:
            if self.has_pretrained():
                self.load_pretrained()
            self.save(epoch_number=0, reset_history=True)

    def save(
        self,
        training_state: typing.Union[dict, None] = None,
        epoch_number: typing.Union[int, None] = None,
        reset_history: bool = False,
    ) -> None:
        """Save model, optimizer, and coordinator checkpoint files for the current epoch.

        Args:
            training_state (typing.Union[dict, None]): Training loop information.
            epoch_number (typing.Union[int, None]): Epoch number of the checkpoint.
            reset_history (bool): Whether to remove previous epoch checkpoints first.
        """
        state_location, optimizer_location, coords_location = _helpers.find_save_locations(
            self.model_path, self.config
        )
        slot_locations = _helpers.find_checkpoint_locations(state_location, optimizer_location, coords_location)
        state_current, optimizer_current, coords_current = slot_locations["curr"]
        same_epoch = self.saved_epoch_number is not None and self.saved_epoch_number == epoch_number
        has_epoch_history = self.saved_epoch_number is None or self.saved_epoch_number >= 1
        should_rotate = (
            not reset_history
            and epoch_number is not None
            and epoch_number >= 1
            and not same_epoch
            and has_epoch_history
            and os.path.exists(state_current)
        )

        if reset_history:
            _helpers.clear_checkpoint_files(state_location, optimizer_location, coords_location)
        elif should_rotate:
            _helpers.rotate_checkpoint_files(state_location, optimizer_location, coords_location)

        _helpers.save_model_state(self.model, state_current, self.torch_cpu, self.device)

        if self.optim is not None:
            _helpers.save_optimizer_state(self.optim, optimizer_current)

        _helpers.save_coords_state(training_state, epoch_number, coords_current)
        self.saved_epoch_number = epoch_number

    def export_model(
        self,
        to_path: typing.Union[str, pathlib.Path],
        script_name: str,
        onnx_name: str,
    ) -> None:
        """Export the model in TorchScript and ONNX formats.

        Args:
            to_path (typing.Union[str, pathlib.Path]): Export folder path.
            script_name (str): TorchScript file name.
            onnx_name (str): ONNX file name.
        """
        script_location = str(pathlib.Path(str(to_path)) / str(script_name))
        onnx_location = str(pathlib.Path(str(to_path)) / str(onnx_name))
        _helpers.save_torch_script(
            self.model,
            script_location,
            self.input_shapes,
            self.input_dtypes,
            self.torch_cpu,
            self.device,
            input_names=self.input_names,
        )
        _helpers.save_onnx(
            self.model,
            onnx_location,
            self.input_shapes,
            self.input_dtypes,
            self.torch_cpu,
            self.device,
            input_names=self.input_names,
            output_names=["predicted_noise"],
        )

    def apply_offloading_plan(self, plan: typing.Union[offloading.MemoryPlan, None]) -> None:
        """Apply a training memory plan to the modeler and its model.

        Args:
            plan (typing.Union[offloading.MemoryPlan, None]): Training memory plan.
        """
        self.offloading_plan = plan
        checkpointing = bool(plan is not None and plan.activation_checkpointing)
        offloading.set_activation_checkpointing(self.model, checkpointing)

    def activation_offloading(self) -> typing.Any:
        """Create the activation offloading context selected by the memory plan.

        Returns:
            typing.Any: Activation offload context or a null context.
        """
        result = offloading.create_activation_offload_context(self.offloading_plan)
        return result

    def train_batch(self, clean_images: torch.Tensor) -> float:
        """Run training backward passes for one configured effective batch.

        The method splits the batch by the planned micro-batch size.
        It accumulates gradients and returns the sample-weighted mean loss.
        The caller must still clear gradients before the first pass and step the optimizer once after the batch.

        Args:
            clean_images (torch.Tensor): Clean images with shape `(batch, channels, height, width)`.

        Returns:
            float: Sample-weighted mean loss value.
        """
        total_count = int(clean_images.shape[0])
        micro_batch_size = (
            int(self.offloading_plan.micro_batch_size) if self.offloading_plan is not None else total_count
        )
        if micro_batch_size < 1:
            micro_batch_size = 1
        if micro_batch_size >= total_count:
            result = self.train(clean_images)
            return result

        total_loss = 0.0
        for start_index in range(0, total_count, micro_batch_size):
            chunk = clean_images[start_index : start_index + micro_batch_size]
            chunk_count = int(chunk.shape[0])
            chunk_loss = self.train(chunk)
            total_loss += float(chunk_loss) * float(chunk_count)
        result = total_loss / float(max(1, total_count))
        return result

    def autocast(self) -> typing.Any:
        """Create the automatic mixed precision context.

        Returns:
            typing.Any: Torch autocast context or a null context.
        """
        result = accelerations.create_autocast_context(self.amp_dtype)
        return result

    def clear_grads(self) -> None:
        """Clear the model and optimizer gradients."""
        self.model.zero_grad()
        if self.optim is not None:
            self.optim.zero_grad()

    def step_optim(self) -> None:
        """Update the model parameters with one optimizer step."""
        if self.optim is not None:
            self.optim.step()
