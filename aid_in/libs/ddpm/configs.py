"""Configuration classes and verification helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import typing

from aid_in.libs import offloading, pretrained
from aid_in.libs.ddpm import accelerations, defaults, pack_info, utils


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

    default_loc = str(pathlib.Path(defaults.default_ddpm_model_path) / defaults.coords_config_name)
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
            generation[sampling_key] = 1000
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
                exportation[sampling_key] = 1000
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

    default_loc = str(pathlib.Path(defaults.default_ddpm_model_path) / defaults.modelers_config_name)
    """Default configuration location."""
    default_name = defaults.modelers_config_name
    """Default configuration file name."""

    @classmethod
    def _verify_denoiser_commons(cls, from_dict: dict) -> None:
        """Verify common denoiser configuration values."""
        cls._verify_integer_at_least_one(from_dict, "image_resolution")
        cls._verify_integer_at_least_one(from_dict, "image_channel_count")

        count_key = "feature_map_count"
        size_key = "feature_map_size"
        if count_key in from_dict:
            cls._verify_integer_at_least_one(from_dict, count_key)
            from_dict[size_key] = from_dict[count_key]
        elif size_key in from_dict:
            cls._verify_integer_at_least_one(from_dict, size_key)
            from_dict[count_key] = from_dict[size_key]
        else:
            raise KeyError(f'from_dict has no key "{count_key}" nor "{size_key}"')

        cls._verify_integer_at_least_one(from_dict, "timestep_count")
        cls._verify_string(from_dict, "beta_schedule")

        if from_dict["beta_schedule"] not in {"cosine", "linear"}:
            raise ValueError(f"Unknown beta schedule: {from_dict['beta_schedule']}")

        cls._verify_float_at_least_zero(from_dict, "beta_start")
        cls._verify_float_at_least_zero(from_dict, "beta_end")
        cls._verify_float_at_least_zero(from_dict, "cosine_offset")

        multipliers = from_dict["channel_multipliers"]
        verified_multipliers = []
        for multiplier in multipliers:
            verified_multipliers.append(max(abs(int(multiplier)), 1))
        if len(verified_multipliers) < 2:
            raise ValueError("channel_multipliers must contain at least two levels")
        from_dict["channel_multipliers"] = verified_multipliers

        if "time_embedding_feature_count" in from_dict:
            cls._verify_integer_at_least_one(from_dict, "time_embedding_feature_count")

        cls._verify_string(from_dict, "struct_name")
        cls._verify_string(from_dict, "state_name")
        cls._verify_string(from_dict, "optim_name")
        cls._verify_string(from_dict, "coords_name")

        adam = from_dict["adam_optimizer"]
        cls._verify_float_at_least_zero(adam, "learning_rate")
        cls._verify_float_clamped(adam, "beta1", 0.0, 1.0)
        cls._verify_float_clamped(adam, "beta2", 0.0, 1.0)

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
        cls._verify_denoiser_commons(denoiser)
        pretrained.verify_pretrained_config(denoiser)
        result = from_dict
        return result


class DenoiserConfig(Config):
    """Denoiser export configuration."""

    default_loc = str(pathlib.Path(defaults.default_ddpm_export_path) / defaults.denoiser_config_name)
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
        cls._verify_integer_at_least_one(from_dict, "image_resolution")
        cls._verify_integer_at_least_one(from_dict, "image_channel_count")

        count_key = "feature_map_count"
        size_key = "feature_map_size"
        if count_key in from_dict:
            cls._verify_integer_at_least_one(from_dict, count_key)
            from_dict[size_key] = from_dict[count_key]
        elif size_key in from_dict:
            cls._verify_integer_at_least_one(from_dict, size_key)
            from_dict[count_key] = from_dict[size_key]
        else:
            raise KeyError(f'from_dict has no key "{count_key}" nor "{size_key}"')

        if size_key in from_dict:
            del from_dict[size_key]

        cls._verify_integer_at_least_one(from_dict, "timestep_count")
        cls._verify_string(from_dict, "beta_schedule")

        if from_dict["beta_schedule"] not in {"cosine", "linear"}:
            raise ValueError(f"Unknown beta schedule: {from_dict['beta_schedule']}")

        cls._verify_float_at_least_zero(from_dict, "beta_start")
        cls._verify_float_at_least_zero(from_dict, "beta_end")
        cls._verify_float_at_least_zero(from_dict, "cosine_offset")

        multipliers = from_dict["channel_multipliers"]
        verified_multipliers = []
        for multiplier in multipliers:
            verified_multipliers.append(max(abs(int(multiplier)), 1))
        if len(verified_multipliers) < 2:
            raise ValueError("channel_multipliers must contain at least two levels")
        from_dict["channel_multipliers"] = verified_multipliers

        if "time_embedding_feature_count" in from_dict:
            cls._verify_integer_at_least_one(from_dict, "time_embedding_feature_count")

        cls._verify_string(from_dict, "struct_name")
        cls._verify_string(from_dict, "state_script_name")
        cls._verify_string(from_dict, "state_onnx_name")
        cls._verify_string(from_dict, "preview_name")
        result = from_dict
        return result


class FormatConfig(Config):
    """Format configuration."""

    default_loc = str(pathlib.Path(defaults.default_ddpm_model_path) / defaults.format_config_name)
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
        result["aidesign_ddpm_version"] = version
        result["aidesign_ddpm_repo_tag"] = "v" + version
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
        cls._verify_string(from_dict, "aidesign_ddpm_version")
        cls._verify_string(from_dict, "aidesign_ddpm_repo_tag")
        result = from_dict
        return result
