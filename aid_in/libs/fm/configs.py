"""Configuration classes and verification helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import typing

from aid_in.libs import offloading, pretrained
from aid_in.libs.fm import accelerations, defaults, pack_info, utils


class Config:
    """Configuration base class."""

    default_loc: typing.Union[str, None] = None
    """Default configuration location."""
    default_name: typing.Union[str, None] = None
    """Default configuration file name."""

    @classmethod
    def load(cls, from_file: typing.Union[str, pathlib.Path]) -> dict:
        """Load a configuration from a JSON file.

        Args:
            from_file (typing.Union[str, pathlib.Path]): JSON file location.

        Returns:
            dict: Loaded configuration.
        """
        result = utils.load_json(str(from_file))
        result = dict(result)
        return result

    @classmethod
    def load_default(cls) -> dict:
        """Load the default configuration.

        Returns:
            dict: Default configuration.
        """
        result = cls.load(cls.default_loc)
        return result

    @classmethod
    def load_from_path(cls, path: typing.Union[str, pathlib.Path]) -> dict:
        """Load the configuration named `default_name` from a folder.

        Args:
            path (typing.Union[str, pathlib.Path]): Folder path.

        Returns:
            dict: Loaded configuration.
        """
        location = pathlib.Path(str(path)) / str(cls.default_name)
        result = cls.load(location)
        return result

    @classmethod
    def save(cls, from_dict: dict, to_file: typing.Union[str, pathlib.Path]) -> None:
        """Save a configuration to a JSON file.

        Args:
            from_dict (dict): Configuration dictionary.
            to_file (typing.Union[str, pathlib.Path]): JSON file location.
        """
        utils.save_json(dict(from_dict), str(to_file))

    @classmethod
    def save_to_path(cls, from_dict: dict, path: typing.Union[str, pathlib.Path]) -> None:
        """Save a configuration named `default_name` to a folder.

        Args:
            from_dict (dict): Configuration dictionary.
            path (typing.Union[str, pathlib.Path]): Folder path.
        """
        location = pathlib.Path(str(path)) / str(cls.default_name)
        cls.save(from_dict, location)

    @classmethod
    def verify(cls, from_dict: dict) -> dict:
        """Verify a configuration dictionary.

        Args:
            from_dict (dict): Configuration dictionary.

        Returns:
            dict: Verified configuration dictionary.
        """
        result = from_dict
        return result

    @classmethod
    def _verify_string(cls, from_dict: dict, key: str) -> None:
        """Verify a string value."""
        from_dict[key] = str(from_dict[key])

    @classmethod
    def _verify_boolean(cls, from_dict: dict, key: str) -> None:
        """Verify a boolean value."""
        from_dict[key] = bool(from_dict[key])

    @classmethod
    def _verify_integer_at_least_zero(cls, from_dict: dict, key: str) -> None:
        """Verify an integer value that is at least zero."""
        value = int(from_dict[key])
        value = abs(value)
        from_dict[key] = value

    @classmethod
    def _verify_integer_at_least_one(cls, from_dict: dict, key: str) -> None:
        """Verify an integer value that is at least one."""
        value = int(from_dict[key])
        value = abs(value)
        value = max(value, 1)
        from_dict[key] = value

    @classmethod
    def _verify_integer_or_none(cls, from_dict: dict, key: str) -> None:
        """Verify an integer value that can be None."""
        value = from_dict[key]
        if value is not None:
            value = int(value)
        from_dict[key] = value

    @classmethod
    def _verify_float(cls, from_dict: dict, key: str) -> None:
        """Verify a float value."""
        from_dict[key] = float(from_dict[key])

    @classmethod
    def _verify_float_at_least_zero(cls, from_dict: dict, key: str) -> None:
        """Verify a float value that is at least zero."""
        value = float(from_dict[key])
        value = abs(value)
        from_dict[key] = value

    @classmethod
    def _verify_float_clamped(cls, from_dict: dict, key: str, bound_one: float, bound_two: float) -> None:
        """Verify a float value within two bounds."""
        value = float(from_dict[key])
        from_dict[key] = utils.clamp_float(value, bound_one, bound_two)


class CoordsConfig(Config):
    """Coordinator configuration."""

    default_loc = str(pathlib.Path(defaults.default_fm_model_path) / defaults.coords_config_name)
    """Default configuration location."""
    default_name = defaults.coords_config_name
    """Default configuration file name."""

    @classmethod
    def verify(cls, from_dict: dict) -> dict:
        """Verify the coordinator configuration.

        Args:
            from_dict (dict): Coordinator configuration dictionary.

        Returns:
            dict: Verified coordinator configuration dictionary.
        """
        from_dict = super().verify(from_dict)

        training = from_dict["training"]
        cls._verify_string(training, "mode")
        cls._verify_string(training, "algorithm")
        cls._verify_integer_or_none(training, "manual_seed")
        cls._verify_integer_at_least_zero(training, "gpu_count")

        acceleration_key = "aggressive_acceleration"
        if acceleration_key not in training:
            training[acceleration_key] = accelerations.DEFAULT_AGGRESSIVE_ACCELERATION
        cls._verify_boolean(training, acceleration_key)
        training[acceleration_key] = accelerations.verify_acceleration(training[acceleration_key])

        offload_mode_key = "offload_mode"
        if offload_mode_key not in training:
            training[offload_mode_key] = offloading.DEFAULT_OFFLOAD_MODE
        training[offload_mode_key] = offloading.verify_offload_mode(training[offload_mode_key])

        cls._verify_integer_alias(training, "iter_count", "iteration_count")
        cls._verify_integer_alias(training, "epochs_per_iter", "epochs_per_iteration")

        datasets = training["datasets"]
        cls._verify_integer_at_least_zero(datasets, "loader_worker_count")
        cls._verify_float_clamped(datasets, "percents_to_use", 0.0, 100.0)
        cls._verify_integer_at_least_one(datasets, "images_per_batch")
        cls._verify_integer_at_least_one(datasets, "image_resolution")
        cls._verify_integer_at_least_one(datasets, "image_channel_count")
        cls._verify_float_at_least_zero(datasets, "training_set_weight")
        cls._verify_float_at_least_zero(datasets, "validation_set_weight")

        flip_key = "random_horizontal_flip"
        if flip_key not in datasets:
            datasets[flip_key] = True
        cls._verify_boolean(datasets, flip_key)

        if "retrials" in training:
            retrials = training["retrials"]
            cls._verify_integer_at_least_zero(retrials, "max_count")
            cls._verify_float_at_least_zero(retrials, "delay_seconds")

        generation = from_dict["generation"]
        cls._verify_integer_or_none(generation, "manual_seed")
        cls._verify_integer_at_least_zero(generation, "gpu_count")
        cls._verify_integer_at_least_zero(generation, "image_count")
        cls._verify_integer_at_least_one(generation, "images_per_batch")

        sampling_key = "sampling_timestep_count"
        if sampling_key not in generation:
            generation[sampling_key] = 250
        cls._verify_integer_at_least_one(generation, sampling_key)

        grid = generation["grid_mode"]
        cls._verify_boolean(grid, "enabled")
        cls._verify_integer_at_least_one(grid, "images_per_grid")
        cls._verify_integer_at_least_zero(grid, "padding")

        if "exportation" in from_dict:
            exportation = from_dict["exportation"]
            cls._verify_integer_or_none(exportation, "manual_seed")
            cls._verify_integer_at_least_zero(exportation, "gpu_count")
            cls._verify_integer_at_least_one(exportation, "images_per_batch")

            if sampling_key not in exportation:
                exportation[sampling_key] = 250
            cls._verify_integer_at_least_one(exportation, sampling_key)

            preview = exportation["preview_grids"]
            cls._verify_integer_at_least_one(preview, "images_per_grid")
            cls._verify_integer_at_least_zero(preview, "padding")

        result = from_dict
        return result

    @classmethod
    def _verify_integer_alias(cls, from_dict: dict, primary_key: str, alias_key: str) -> None:
        """Verify an integer configuration key that has a compatibility alias."""
        if primary_key in from_dict:
            cls._verify_integer_at_least_zero(from_dict, primary_key)
            from_dict[alias_key] = from_dict[primary_key]
        elif alias_key in from_dict:
            cls._verify_integer_at_least_zero(from_dict, alias_key)
            from_dict[primary_key] = from_dict[alias_key]
        else:
            raise KeyError(f'from_dict has no key "{primary_key}" nor "{alias_key}"')


class ModelersConfig(Config):
    """Modelers configuration."""

    default_loc = str(pathlib.Path(defaults.default_fm_model_path) / defaults.modelers_config_name)
    """Default configuration location."""
    default_name = defaults.modelers_config_name
    """Default configuration file name."""

    @classmethod
    def _verify_mdt_denoiser(cls, from_dict: dict) -> None:
        """Verify common MDT flow matching denoiser configuration values.

        Args:
            from_dict (dict): Denoiser configuration dictionary.
        """
        cls._verify_integer_at_least_one(from_dict, "image_resolution")
        cls._verify_integer_at_least_one(from_dict, "image_channel_count")
        cls._verify_integer_at_least_one(from_dict, "patch_size")
        cls._verify_integer_at_least_one(from_dict, "hidden_size")
        cls._verify_integer_at_least_one(from_dict, "encoder_depth")
        cls._verify_integer_at_least_one(from_dict, "decoder_depth")
        cls._verify_integer_at_least_one(from_dict, "head_count")
        cls._verify_float_at_least_zero(from_dict, "mlp_ratio")
        cls._verify_integer_at_least_one(from_dict, "time_embedding_feature_count")
        cls._verify_string(from_dict, "time_sampling")
        cls._verify_float(from_dict, "logit_mean")
        cls._verify_float_at_least_zero(from_dict, "logit_std")
        cls._verify_float_at_least_zero(from_dict, "time_shift")
        cls._verify_string(from_dict, "solver")
        cls._verify_string(from_dict, "time_profile")
        cls._verify_float_clamped(from_dict, "ema_decay", 0.0, 0.99999)
        cls._verify_string(from_dict, "lr_schedule")
        cls._verify_integer_at_least_zero(from_dict, "warmup_epochs")
        cls._verify_float_clamped(from_dict, "min_learning_rate_ratio", 0.0, 1.0)

        if from_dict["image_resolution"] % from_dict["patch_size"] != 0:
            raise ValueError("image_resolution must be divisible by patch_size")
        if from_dict["hidden_size"] % from_dict["head_count"] != 0:
            raise ValueError("hidden_size must be divisible by head_count")
        if from_dict["hidden_size"] % 4 != 0:
            raise ValueError("hidden_size must be divisible by four for the position embedding")
        if from_dict["time_embedding_feature_count"] % 2 != 0:
            raise ValueError("time_embedding_feature_count must be an even integer")
        if from_dict["logit_std"] <= 0.0:
            raise ValueError("logit_std must be positive")
        if from_dict["time_shift"] <= 0.0:
            raise ValueError("time_shift must be positive")
        if from_dict["time_sampling"] not in {"logit_normal", "uniform"}:
            raise ValueError("time_sampling must be logit_normal or uniform")
        if from_dict["solver"] not in {"euler", "heun"}:
            raise ValueError("solver must be euler or heun")
        if from_dict["time_profile"] not in {"linear", "ease_in_out"}:
            raise ValueError("time_profile must be linear or ease_in_out")
        if from_dict["lr_schedule"] not in {"constant", "cosine"}:
            raise ValueError("lr_schedule must be constant or cosine")

        cls._verify_string(from_dict, "struct_name")
        if "state_name" in from_dict:
            cls._verify_string(from_dict, "state_name")
        if "optim_name" in from_dict:
            cls._verify_string(from_dict, "optim_name")
        if "coords_name" in from_dict:
            cls._verify_string(from_dict, "coords_name")

        if "adamw_optimizer" in from_dict:
            adamw = from_dict["adamw_optimizer"]
            cls._verify_float_at_least_zero(adamw, "learning_rate")
            cls._verify_float_clamped(adamw, "beta1", 0.0, 1.0)
            cls._verify_float_clamped(adamw, "beta2", 0.0, 1.0)
            cls._verify_float_at_least_zero(adamw, "weight_decay")

        if "params_init" in from_dict:
            params_init = from_dict["params_init"]
            convolution = params_init["conv"]
            cls._verify_float(convolution, "weight_mean")
            cls._verify_float_at_least_zero(convolution, "weight_std")
            if "bias_mean" in convolution:
                cls._verify_float(convolution, "bias_mean")
            if "bias_std" in convolution:
                cls._verify_float_at_least_zero(convolution, "bias_std")

            batch_normalization = params_init["batch_norm"]
            cls._verify_float(batch_normalization, "weight_mean")
            cls._verify_float_at_least_zero(batch_normalization, "weight_std")
            cls._verify_float(batch_normalization, "bias_mean")
            cls._verify_float_at_least_zero(batch_normalization, "bias_std")

            if "others" in params_init:
                others = params_init["others"]
                cls._verify_float(others, "weight_mean")
                cls._verify_float_at_least_zero(others, "weight_std")
                cls._verify_float(others, "bias_mean")
                cls._verify_float_at_least_zero(others, "bias_std")

    @classmethod
    def verify(cls, from_dict: dict) -> dict:
        """Verify the modelers configuration.

        Args:
            from_dict (dict): Modelers configuration dictionary.

        Returns:
            dict: Verified modelers configuration dictionary.
        """
        from_dict = super().verify(from_dict)
        denoiser = from_dict["denoiser"]
        cls._verify_mdt_denoiser(denoiser)
        if "adamw_optimizer" not in denoiser:
            raise KeyError('from_dict has no key "adamw_optimizer"')
        cls._verify_string(denoiser, "state_name")
        cls._verify_string(denoiser, "optim_name")
        cls._verify_string(denoiser, "coords_name")
        pretrained.verify_pretrained_config(denoiser)
        result = from_dict
        return result


class DenoiserConfig(Config):
    """Denoiser export configuration."""

    default_loc = str(pathlib.Path(defaults.default_fm_export_path) / defaults.denoiser_config_name)
    """Default configuration location."""
    default_name = defaults.denoiser_config_name
    """Default configuration file name."""

    @classmethod
    def verify(cls, from_dict: dict) -> dict:
        """Verify the denoiser export configuration.

        Args:
            from_dict (dict): Denoiser export configuration dictionary.

        Returns:
            dict: Verified denoiser export configuration dictionary.
        """
        from_dict = super().verify(from_dict)
        ModelersConfig._verify_mdt_denoiser(from_dict)
        cls._verify_string(from_dict, "struct_name")
        cls._verify_string(from_dict, "state_script_name")
        cls._verify_string(from_dict, "state_onnx_name")
        cls._verify_string(from_dict, "preview_name")
        result = from_dict
        return result


class FormatConfig(Config):
    """Format configuration."""

    default_loc = str(pathlib.Path(defaults.default_fm_model_path) / defaults.format_config_name)
    """Default configuration location."""
    default_name = defaults.format_config_name
    """Default configuration file name."""
    ver = pack_info.ver
    """Format version."""

    @classmethod
    def load_default(cls) -> dict:
        """Load the default format configuration.

        Returns:
            dict: Default format configuration.
        """
        result = super().load_default()
        version = cls.ver
        result["aid_in_fm_version"] = version
        result["aid_in_fm_repo_tag"] = "v" + version
        return result

    @classmethod
    def verify(cls, from_dict: dict) -> dict:
        """Verify the format configuration.

        Args:
            from_dict (dict): Format configuration dictionary.

        Returns:
            dict: Verified format configuration dictionary.
        """
        from_dict = super().verify(from_dict)
        cls._verify_string(from_dict, "aid_in_fm_version")
        cls._verify_string(from_dict, "aid_in_fm_repo_tag")
        result = from_dict
        return result
