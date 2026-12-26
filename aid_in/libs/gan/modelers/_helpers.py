"""Helpers.

Helper classes and functions.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import io
import os
import typing
import zipfile
from os import path as ospath

import torch
from torch import jit, nn, onnx, optim
from torch.nn import init as nn_init

from aid_in.libs.gan import optims as libs_optims

_Adam = optim.Adam
_basename = ospath.basename
_BatchNorm = nn.BatchNorm2d
_BytesIO = io.BytesIO
_Conv = nn.Conv2d
_DataParallel = nn.DataParallel
_dirname = ospath.dirname
_exists = ospath.exists
_is_zipfile = zipfile.is_zipfile
_jit_load = jit.load
_jit_save = jit.save
_jit_script = jit.script
_join = ospath.join
_makedirs = os.makedirs
_remove = os.remove
_replace = os.replace
_splitext = ospath.splitext
_Module = nn.Module
_normal_inplace = nn_init.normal_
_onnx_export = onnx.export
_Optimizer = optim.Optimizer
_PredAdam = libs_optims.PredAdam
_relpath = ospath.relpath
_ScriptModule = torch.ScriptModule
_Tensor = torch.Tensor
_torch_device = torch.device
_torch_full = torch.full
_torch_load = torch.load
_torch_randn = torch.randn
_torch_save = torch.save
_torch_zeros_like = torch.zeros_like
_Union = typing.Union
_ZIP_DEFLATED = zipfile.ZIP_DEFLATED
_ZipFile = zipfile.ZipFile

CHECKPOINT_FORMAT_VERSION = 1
"""Checkpoint format version."""

EPOCH_SLOT_NAMES = ("curr", "prev_1", "prev_2")
"""Epoch checkpoint slot names from newest to oldest."""

TORCH_FILE_COMPRESS_LEVEL = 5
"""ZIP deflate compression level for PyTorch files."""


def load_state_dict(loc, obj, save_dev=None, run_dev=None, optim=False):
    """Loads the state dict from a location to an object.

    This function works as the following.
    If not optim, moves the given object to the saving device.
    Loads the object state dict from the location.
    If not optim, moves the given object to the running device.

    Args:
        loc: a location
        obj: an object that implements the obj.load_state_dict method
        save_dev: an optional saving device
        run_dev: an optional running device
        optim: an optional optim flag marking if the obj is an Optimizer

    Raises:
        ValueError: when optim is False, but either save_device or run_device is None
    """
    loc = str(loc)
    obj: _Union[_Module, _Optimizer] = obj
    save_dev: _torch_device = save_dev
    run_dev: _torch_device = run_dev
    optim = bool(optim)

    if optim is False:
        if (save_dev is None) or (run_dev is None):
            raise ValueError("Both save_dev and run_dev need to be non-None when optim is False")
        # end if
    # end if

    if not optim:
        obj.to(save_dev)

    obj.load_state_dict(_torch_load(loc))

    if not optim:
        obj.to(run_dev)
    # end if


def save_state_dict(obj, loc, save_dev=None, run_dev=None, optim=False):
    """Saves the state dict from an object to a location.

    This function works as the following.
    If not optim, moves the given object to the saving device.
    Saves the object state dict to the location.
    If not optim, moves the given object to the running device.

    Args:
        obj: an object that implements the obj.state_dict method
        loc: a location
        save_dev: an optional saving device
        run_dev: an optional running device
        optim: an optional optim flag marking if the obj is an Optimizer

    Raises:
        ValueError: when optim is False, but either save_device or run_device is None
    """
    obj: _Union[_Module, _Optimizer] = obj
    loc = str(loc)
    save_dev: _torch_device = save_dev
    run_dev: _torch_device = run_dev
    optim = bool(optim)

    if optim is False:
        if (save_dev is None) or (run_dev is None):
            raise ValueError("Both save_dev and run_dev need to be non-None when optim is False")
        # end if
    # end if

    loc_parent = _dirname(loc)

    if not _exists(loc_parent):
        _makedirs(loc_parent)

    if not optim:
        obj.to(save_dev)

    file = open(loc, "w+")
    _torch_save(obj.state_dict(), loc)
    file.close()

    if not optim:
        obj.to(run_dev)
    # end if


def load_torch_script(loc, save_dev, run_dev):
    """Loads the TorchScript from a location.

    This function works as the following.
    Loads the result from the location.
    Moves the result to the saving device.
    Moves the result to the running device.
    Returns the result.

    Args:
        loc: a location
        save_dev: a saving device
        run_dev: a running device

    Returns:
        result: a ScriptModule or ScriptFunction
    """
    loc = str(loc)
    save_dev: _torch_device = save_dev
    run_dev: _torch_device = run_dev

    result: _Union[_ScriptModule, _Module] = _jit_load(loc)
    result.to(save_dev)
    result.to(run_dev)
    return result


def save_torch_script(obj, loc, input_shape, save_dev, run_dev):
    """Saves the TorchScript compiled from an object to a location.

    This function works as the following.
    Moves the given object to the saving device.
    Compiles the given object to JIT TorchScript.
    Saves the compiled script to the location.
    Moves the given object to the running device.

    Args:
        obj: an object that is TorchScript compilable
        loc: a location
        input_shape: an input shape
        save_dev: a saving device
        run_dev: a running device
    """
    obj: _Module = obj
    loc = str(loc)
    input_shape: list[int] = input_shape
    save_dev: _torch_device = save_dev
    run_dev: _torch_device = run_dev

    loc_parent = _dirname(loc)

    if not _exists(loc_parent):
        _makedirs(loc_parent)

    obj.to(save_dev)
    dummy_input = _torch_randn(*input_shape, device=save_dev)
    script_inputs = [(dummy_input,)]
    script: _ScriptModule = _jit_script(obj=obj, example_inputs=script_inputs)
    file = open(loc, "w+")
    _jit_save(script, loc)
    file.close()
    obj.to(run_dev)


def save_onnx(obj, loc, input_shape, save_dev, run_dev):
    """Saves an object in the ONNX format to a location.

    This function works as the following.
    Moves the given object to the saving device.
    Compiles the given object to JIT TorchScript.
    Exports the compiled script to ONNX and saves the exportation to the location.
    Moves the given object to the running device.

    Args:
        obj: an object that is TorchScript and ONNX compilable
        loc: a location
        input_shape: an input shape
        save_dev: a saving device
        run_dev: a running device
    """
    obj: _Module = obj
    loc = str(loc)
    input_shape: list[int] = input_shape
    save_dev: _torch_device = save_dev
    run_dev: _torch_device = run_dev

    loc_parent = _dirname(loc)

    if not _exists(loc_parent):
        _makedirs(loc_parent)

    obj.to(save_dev)
    dummy_input = _torch_randn(*input_shape, device=save_dev)
    script_inputs = [(dummy_input,)]
    script: _ScriptModule = _jit_script(obj=obj, example_inputs=script_inputs)
    onnx_args = (dummy_input,)
    file = open(loc, "w+")

    # NOTE: The legacy exporter accepts a TorchScript module directly.
    # NOTE: Opset version 18 matches the current ONNX exporter default.
    _onnx_export(model=script, args=onnx_args, f=loc, dynamo=False, opset_version=18)

    file.close()
    obj.to(run_dev)


def find_model_sizes(model):
    """Finds the total size and training size of a model.

    Args:
        model: a model

    Returns:
        result: a tuple that contains the following items
        size, : total size
        training_size: training size
    """
    model: _Module = model

    training = model.training
    size = 0
    training_size = 0

    for param in model.parameters():
        param_size = param.numel()
        size += param_size

        if training and param.requires_grad:
            training_size += param_size
    # end for

    result = size, training_size
    return result


def paral_model(model, device, gpu_count):
    """Finds the parallelized model with the given args.

    If the GPU count is 0 or 1, or the GPUs do not support CUDA, this function returns the original model.

    Args:
        model: a model
        device: a device to use
        gpu_count: number of GPUs to use

    Returns:
        model: the parallelized/original model
    """
    model: _Module = model
    device: _torch_device = device
    gpu_count = int(gpu_count)

    if device.type == "cuda" and gpu_count > 1:
        model = _DataParallel(model, list(range(gpu_count)))

    return model


def setup_adam(model, config):
    """Sets up an Adam optimizer with the given args.

    Args:
        model: a model
        config: an adam_optimizer config dict

    Returns:
        adam: the Adam optimizer
    """
    model: _Module = model
    config: dict = config

    params = model.parameters()

    lr = config["learning_rate"]
    lr = float(lr)

    beta1 = config["beta1"]
    beta1 = float(beta1)

    beta2 = config["beta2"]
    beta2 = float(beta2)

    adam = _Adam(params, lr=lr, betas=(beta1, beta2))
    return adam


def setup_pred_adam(model, config):
    """Sets up a predictive Adam optimizer with the given args.

    Args:
        model: a model
        config: an adam_optimizer config dict

    Returns:
        pred_adam: the predictive Adam optimizer
    """
    model: _Module = model
    config: dict = config

    params = model.parameters()

    lr = config["learning_rate"]
    lr = float(lr)

    beta1 = config["beta1"]
    beta1 = float(beta1)

    beta2 = config["beta2"]
    beta2 = float(beta2)

    pred_factor_key = "pred_factor"

    if pred_factor_key in config:
        pred_factor = config[pred_factor_key]
        pred_factor = float(pred_factor)

        pred_adam = _PredAdam(params, lr=lr, betas=(beta1, beta2), pred_factor=pred_factor)
    else:  # elif pred_factor_key not in config:
        pred_adam = _PredAdam(params, lr=lr, betas=(beta1, beta2))
    # end if

    return pred_adam


def find_params_init_func(config=None):
    """Finds the parameters initialization function with the given args.

    Args:
        config: a params_init config or None

    Returns:
        result_func: the resulting parameters initialization function
    """
    wm_key = "weight_mean"
    ws_key = "weight_std"
    bm_key = "bias_mean"
    bs_key = "bias_std"

    cw_mean = float(0)
    cw_std = 0.02
    cb_mean = float(0)
    cb_std = 0.0002

    bnw_mean = float(1)
    bnw_std = 0.02
    bnb_mean = float(0)
    bnb_std = 0.0002

    ow_mean = float(0)
    ow_std = 0.02
    ob_mean = float(0)
    ob_std = 0.0002

    if config is not None:
        config: dict = config
        conv = config["conv"]

        cw_mean = float(conv[wm_key])
        cw_std = float(conv[ws_key])

        if bm_key in conv:
            cb_mean = float(conv[bm_key])

        if bs_key in conv:
            cb_std = float(conv[bs_key])

        bn = config["batch_norm"]

        bnw_mean = float(bn[wm_key])
        bnw_std = float(bn[ws_key])
        bnb_mean = float(bn[bm_key])
        bnb_std = float(bn[bs_key])

        if "others" in config:
            others = config["others"]

            ow_mean = float(others[wm_key])
            ow_std = float(others[ws_key])
            ob_mean = float(others[bm_key])
            ob_std = float(others[bs_key])
        # end if
    # end if

    def result_func(model):
        """Initializes model parameters.

        Args:
            model: the model
        """
        model: _Union[_Module, _Conv, _BatchNorm] = model

        if isinstance(model, _Conv):
            _normal_inplace(model.weight.data, cw_mean, cw_std)

            if model.bias is not None:
                _normal_inplace(model.bias.data, cb_mean, cb_std)
            # end if
        elif isinstance(model, _BatchNorm):
            _normal_inplace(model.weight.data, bnw_mean, bnw_std)
            _normal_inplace(model.bias.data, bnb_mean, bnb_std)
        else:
            if hasattr(model, "weight") and model.weight is not None:
                _normal_inplace(model.weight.data, ow_mean, ow_std)
            # end if

            if hasattr(model, "bias") and model.bias is not None:
                _normal_inplace(model.bias.data, ob_mean, ob_std)
            # end if
        # end if

    # end def

    return result_func


def find_params_noising_func(config=None):
    """Finds the parameters noising function with the given args.

    Args:
        config: a params_noising config or None

    Returns:
        result_func: the resulting parameters noising function
    """
    dwm_key = "delta_weight_mean"
    dws_key = "delta_weight_std"
    dbm_key = "delta_bias_mean"
    dbs_key = "delta_bias_std"

    cdw_mean = float(0)
    cdw_std = 0.0002
    cdb_mean = float(0)
    cdb_std = 2e-6

    bndw_mean = float(0)
    bndw_std = 0.0002
    bndb_mean = float(0)
    bndb_std = 2e-6

    odw_mean = float(0)
    odw_std = 0.0002
    odb_mean = float(0)
    odb_std = 2e-6

    if config is not None:
        config: dict = config
        conv = config["conv"]

        cdw_mean = float(conv[dwm_key])
        cdw_std = float(conv[dws_key])

        if dbm_key in conv:
            cdb_mean = float(conv[dbm_key])

        if dbs_key in conv:
            cdb_std = float(conv[dbs_key])

        bn = config["batch_norm"]

        bndw_mean = float(bn[dwm_key])
        bndw_std = float(bn[dws_key])
        bndb_mean = float(bn[dbm_key])
        bndb_std = float(bn[dbs_key])

        if "others" in config:
            others = config["others"]

            odw_mean = float(others[dwm_key])
            odw_std = float(others[dws_key])
            odb_mean = float(others[dbm_key])
            odb_std = float(others[dbs_key])
        # end if
    # end if

    def result_func(model):
        """Noises model parameters.

        Args:
            model: the model
        """
        model: _Union[_Module, _Conv, _BatchNorm] = model

        if isinstance(model, _Conv):
            dws = _torch_zeros_like(model.weight.data)
            _normal_inplace(dws, cdw_mean, cdw_std)
            model.weight.data.add_(dws)

            if model.bias is not None:
                dbs = _torch_zeros_like(model.bias.data)
                _normal_inplace(dbs, cdb_mean, cdb_std)
                model.bias.data.add_(dbs)
            # end if
        elif isinstance(model, _BatchNorm):
            dws = _torch_zeros_like(model.weight.data)
            _normal_inplace(dws, bndw_mean, bndw_std)
            model.weight.data.add_(dws)

            dbs = _torch_zeros_like(model.bias.data)
            _normal_inplace(dbs, bndb_mean, bndb_std)
            model.bias.data.add_(dbs)
        else:
            if hasattr(model, "weight") and model.weight is not None:
                dws = _torch_zeros_like(model.weight.data)
                _normal_inplace(dws, odw_mean, odw_std)
                model.weight.data.add_(dws)
            # end if

            if hasattr(model, "bias") and model.bias is not None:
                dbs = _torch_zeros_like(model.bias.data)
                _normal_inplace(dbs, odb_mean, odb_std)
                model.bias.data.add_(dbs)
            # end if
        # end if

    # end def

    return result_func


def prep_batch_and_labels(batch, label, device, non_blocking=False):
    """Prepares batch and labels with the given args.

    Args:
        batch: a batch
        label: a target label
        device: a device to use
        non_blocking: whether to use a non-blocking host-to-device transfer

    Returns:
        result: a tuple that contains the following items
        batch, : the prepared batch
        labels : the prepared labels
    """
    batch: _Tensor = batch
    label = float(label)
    device: _torch_device = device
    non_blocking = bool(non_blocking)

    batch = batch.to(device, non_blocking=non_blocking)
    label_size = (batch.size()[0],)
    labels = _torch_full(label_size, label, dtype=torch.float, device=device)

    result = batch, labels
    return result


def find_fairness_factors(config=None):
    """Finds the fairness factors with the given args.

    Args:
        config: a fairness config or None.

    Returns:
        results: a tuple that contains the following items
        dx_fac, : D(X) factor
        dgz_fac, : D(G(Z)) factor
        clust_dx_fac: cluster D(X) factor
        clust_dgz_fac: cluster D(G(Z)) factor
        clust_dx_oa_slope: cluster D(X) overact slope
        clust_dgz_oa_slope: cluster D(G(Z)) overact slope
    """
    if config is not None:
        dx_fac = float(config["dx_factor"])
        dgz_fac = float(config["dgz_factor"])
        clust_dx_fac = float(config["cluster_dx_factor"])
        clust_dgz_fac = float(config["cluster_dgz_factor"])

        clust_dx_oa_slope_key = "cluster_dx_overact_slope"

        if clust_dx_oa_slope_key in config:
            clust_dx_oa_slope = float(config[clust_dx_oa_slope_key])
        else:
            clust_dx_oa_slope = float(1)
        # end if

        clust_dgz_oa_slope_key = "cluster_dgz_overact_slope"

        if clust_dgz_oa_slope_key in config:
            clust_dgz_oa_slope = float(config[clust_dgz_oa_slope_key])
        else:
            clust_dgz_oa_slope = float(1)
        # end if
    else:
        dx_fac = 0.5
        dgz_fac = 0.5
        clust_dx_fac = float(0)
        clust_dgz_fac = float(0)
        clust_dx_oa_slope = float(1)
        clust_dgz_oa_slope = float(1)
    # end if

    results = (
        dx_fac,
        dgz_fac,
        clust_dx_fac,
        clust_dgz_fac,
        clust_dx_oa_slope,
        clust_dgz_oa_slope,
    )
    return results


def find_save_locs(model_path, config):
    """Finds the model save locs.

    Args:
        model_path: a model path
        config: a modelers subconfig

    Returns:
        results: a tuple of the following items
        state_loc, : the state location
        optim_loc, : the optimizer location
        coords_loc, : the coordinator location
    """
    model_path = str(model_path)
    config: dict = config

    state_name = config["state_name"]
    optim_name = config["optim_name"]
    coords_name = config["coords_name"]

    state_name = _relpath(state_name)
    optim_name = _relpath(optim_name)
    coords_name = _relpath(coords_name)

    state_loc = _join(model_path, state_name)
    optim_loc = _join(model_path, optim_name)
    coords_loc = _join(model_path, coords_name)

    results = state_loc, optim_loc, coords_loc
    return results


def save_torch_file(source, loc):
    """Saves an object to a level 5 zip-compressed PyTorch file.

    Args:
        source: an object to save
        loc: a target zip file location
    """
    loc = str(loc)
    loc_parent = _dirname(loc)

    if not _exists(loc_parent):
        _makedirs(loc_parent)
    # end if

    buffer = _BytesIO()
    _torch_save(source, buffer)
    entry_name = _splitext(_basename(loc))[0]

    with _ZipFile(
        loc,
        mode="w",
        compression=_ZIP_DEFLATED,
        compresslevel=TORCH_FILE_COMPRESS_LEVEL,
    ) as archive:
        archive.writestr(entry_name, buffer.getvalue())
    # end with


def load_torch_file(loc, map_location="cpu", weights_only=True):
    """Loads an object from a zip-compressed or legacy PyTorch file.

    Args:
        loc: a source file location
        map_location: a target loading device
        weights_only: whether to load only tensor-like data

    Returns:
        result: the loaded object
    """
    loc = str(loc)

    if loc.endswith(".zip") and _is_zipfile(loc):
        with _ZipFile(loc, mode="r") as archive:
            entry_names = archive.namelist()

            if len(entry_names) > 0:
                entry_name = entry_names[0]

                with archive.open(entry_name, mode="r") as entry:
                    buffer = _BytesIO(entry.read())
                # end with

                result = _torch_load(buffer, map_location=map_location, weights_only=weights_only)
                return result
            # end if
        # end with
    # end if

    result = _torch_load(loc, map_location=map_location, weights_only=weights_only)
    return result


def find_slot_location(current_loc, slot_name):
    """Finds one epoch slot location from the current slot file location.

    Args:
        current_loc: a current slot file location
        slot_name: a slot name

    Returns:
        result: a slot file location

    Raises:
        ValueError: If the current slot file location does not end with `_curr.pt.zip`.
    """
    current_loc = str(current_loc)
    current_marker = "_curr.pt.zip"

    if not current_loc.endswith(current_marker):
        raise ValueError(f'Current checkpoint file location must end with "{current_marker}": {current_loc}')
    # end if

    prefix = current_loc[: -len(current_marker)]
    result = f"{prefix}_{slot_name}.pt.zip"
    return result


def find_checkpoint_locations(state_loc, optim_loc, coords_loc):
    """Finds the state, optimizer, and coordinator files for each epoch slot.

    Args:
        state_loc: a current state file location
        optim_loc: a current optimizer file location
        coords_loc: a current coordinator file location

    Returns:
        result: slot locations mapped to state, optimizer, and coordinator files
    """
    result = {}

    for slot_name in EPOCH_SLOT_NAMES:
        state_file = find_slot_location(state_loc, slot_name)
        optimizer_file = find_slot_location(optim_loc, slot_name)
        coords_file = find_slot_location(coords_loc, slot_name)
        result[slot_name] = (state_file, optimizer_file, coords_file)
    # end for

    return result


def clear_checkpoint_files(state_loc, optim_loc, coords_loc):
    """Removes all epoch checkpoint files.

    Args:
        state_loc: a current state file location
        optim_loc: a current optimizer file location
        coords_loc: a current coordinator file location
    """
    slot_locations = find_checkpoint_locations(state_loc, optim_loc, coords_loc)

    for slot_name in EPOCH_SLOT_NAMES:
        for loc in slot_locations[slot_name]:
            if _exists(loc):
                _remove(loc)
            # end if
        # end for
    # end for


def rotate_checkpoint_files(state_loc, optim_loc, coords_loc):
    """Shifts all epoch checkpoint files down by one slot.

    Args:
        state_loc: a current state file location
        optim_loc: a current optimizer file location
        coords_loc: a current coordinator file location
    """
    slot_locations = find_checkpoint_locations(state_loc, optim_loc, coords_loc)

    for group_index in range(3):
        current = slot_locations["curr"][group_index]
        previous_one = slot_locations["prev_1"][group_index]
        previous_two = slot_locations["prev_2"][group_index]

        if _exists(previous_two):
            _remove(previous_two)
        # end if

        if _exists(previous_one):
            _replace(previous_one, previous_two)
        # end if

        if _exists(current):
            _replace(current, previous_one)
        # end if
    # end for


def save_model_state(model, loc, save_dev, run_dev):
    """Saves a model state file.

    Args:
        model: a source model
        loc: a state file location
        save_dev: a saving device
        run_dev: a running device
    """
    model.to(save_dev)
    save_torch_file(model.state_dict(), loc)
    model.to(run_dev)


def load_model_state(loc, model, save_dev, run_dev):
    """Loads a model state file.

    Args:
        loc: a state file location
        model: a target model
        save_dev: a saving device
        run_dev: a running device
    """
    loaded = load_torch_file(loc, map_location="cpu", weights_only=True)
    is_checkpoint = isinstance(loaded, dict) and "model_state_dict" in loaded

    if is_checkpoint:
        model_state = loaded["model_state_dict"]
    else:
        model_state = loaded
    # end if

    model.to(save_dev)
    model.load_state_dict(model_state)
    model.to(run_dev)


def save_optimizer_state(optim, loc):
    """Saves an optimizer state file.

    Args:
        optim: a source optimizer
        loc: an optimizer state file location
    """
    save_torch_file(optim.state_dict(), loc)


def load_optimizer_state(loc, optim):
    """Loads an optimizer state file.

    Args:
        loc: an optimizer state file location
        optim: a target optimizer

    Returns:
        result: whether optimizer state was loaded
    """
    loc = str(loc)

    if not _exists(loc):
        return False
    # end if

    loaded = load_torch_file(loc, map_location="cpu", weights_only=True)

    if isinstance(loaded, dict) and "optimizer_state_dict" in loaded:
        optimizer_state = loaded["optimizer_state_dict"]
    else:
        optimizer_state = loaded
    # end if

    if optimizer_state is None:
        return False
    # end if

    optim.load_state_dict(optimizer_state)
    result = True
    return result


def save_coords_state(training_state, epoch_number, loc):
    """Saves a coordinator state file with training loop information.

    Args:
        training_state: optional training loop information
        epoch_number: an optional epoch number
        loc: a coordinator state file location
    """
    if isinstance(training_state, dict):
        coords_state = dict(training_state)
    else:
        coords_state = {}
    # end if

    coords_state["format_version"] = CHECKPOINT_FORMAT_VERSION
    coords_state["epoch"] = epoch_number
    save_torch_file(coords_state, loc)


def load_coords_state(loc):
    """Loads a coordinator state file with training loop information.

    Args:
        loc: a coordinator state file location

    Returns:
        result: a tuple that contains the following items
        training_state: optional training loop information
        epoch_number: optional epoch number
    """
    loc = str(loc)

    if not _exists(loc):
        return None, None
    # end if

    loaded = load_torch_file(loc, map_location="cpu", weights_only=True)

    if not isinstance(loaded, dict):
        return None, None
    # end if

    if "training_state" in loaded:
        training_state = loaded["training_state"]
    else:
        training_state = dict(loaded)
    # end if

    epoch_number = loaded.get("epoch")
    result = training_state, epoch_number
    return result


def load_legacy_training_state(loc):
    """Loads training loop information from a legacy combined checkpoint.

    Args:
        loc: a legacy checkpoint location

    Returns:
        result: a tuple that contains the following items
        training_state: optional training loop information
        epoch_number: optional epoch number
    """
    loc = str(loc)

    if not _exists(loc):
        return None, None
    # end if

    loaded = load_torch_file(loc, map_location="cpu", weights_only=True)

    if not isinstance(loaded, dict):
        return None, None
    # end if

    if "training_state" not in loaded:
        return None, None
    # end if

    training_state = loaded["training_state"]
    epoch_number = loaded.get("epoch")
    result = training_state, epoch_number
    return result


def find_batch_means(batch):
    """Finds the means for the elements in a batch.

    Args:
        batch: a batch

    Returns
        batch: the batch means
    """
    batch: _Tensor = batch
    batch_dims = [index for index in range(len(batch.shape))]
    reduce_dims = batch_dims[1:]
    batch = batch.mean(dim=reduce_dims)
    return batch
