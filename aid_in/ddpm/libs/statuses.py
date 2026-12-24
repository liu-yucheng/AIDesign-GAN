"""Status file helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import typing

from aid_in.ddpm.libs import defaults, utils


class Status:
    """Status base class."""

    default_loc: typing.Union[str, None] = None
    """Default status location."""
    default_name: typing.Union[str, None] = None
    """Default status file name."""

    @classmethod
    def load(cls, from_file: typing.Union[str, pathlib.Path]) -> dict:
        """Load a status from a JSON file.

        Args:
            from_file (typing.Union[str, pathlib.Path]): JSON file location.

        Returns:
            dict: Loaded status dictionary.
        """
        result = utils.load_json(str(from_file))
        result = dict(result)
        return result

    @classmethod
    def load_default(cls) -> dict:
        """Load the default status.

        Returns:
            dict: Default status dictionary.
        """
        result = cls.load(cls.default_loc)
        return result

    @classmethod
    def load_from_path(cls, path: typing.Union[str, pathlib.Path]) -> dict:
        """Load the status named `default_name` from a folder.

        Args:
            path (typing.Union[str, pathlib.Path]): Folder path.

        Returns:
            dict: Loaded status dictionary.
        """
        location = pathlib.Path(str(path)) / str(cls.default_name)
        result = cls.load(location)
        return result

    @classmethod
    def save(cls, from_dict: dict, to_file: typing.Union[str, pathlib.Path]) -> None:
        """Save a status to a JSON file.

        Args:
            from_dict (dict): Status dictionary.
            to_file (typing.Union[str, pathlib.Path]): JSON file location.
        """
        utils.save_json(dict(from_dict), str(to_file))

    @classmethod
    def save_to_path(cls, from_dict: dict, path: typing.Union[str, pathlib.Path]) -> None:
        """Save a status named `default_name` to a folder.

        Args:
            from_dict (dict): Status dictionary.
            path (typing.Union[str, pathlib.Path]): Folder path.
        """
        location = pathlib.Path(str(path)) / str(cls.default_name)
        cls.save(from_dict, location)

    @classmethod
    def verify(cls, from_dict: dict) -> dict:
        """Verify a status dictionary.

        Args:
            from_dict (dict): Status dictionary.

        Returns:
            dict: Verified status dictionary.
        """
        result = from_dict
        return result

    @classmethod
    def _verify_string_or_none(cls, from_dict: dict, key: str) -> None:
        """Verify a string value that can be None."""
        value = from_dict[key]
        if value is not None:
            value = str(value)
        from_dict[key] = value


class DiffusionTrainStatus(Status):
    """Status of the training command."""

    default_loc = str(pathlib.Path(defaults.default_app_data_path) / defaults.ddpm_train_status_name)
    """Default status location."""
    default_name = defaults.ddpm_train_status_name
    """Default status file name."""

    @classmethod
    def verify(cls, from_dict: dict) -> dict:
        """Verify the training status.

        Args:
            from_dict (dict): Training status dictionary.

        Returns:
            dict: Verified training status dictionary.
        """
        from_dict = super().verify(from_dict)
        cls._verify_string_or_none(from_dict, "dataset_path")
        cls._verify_string_or_none(from_dict, "model_path")
        result = from_dict
        return result


class DiffusionGenerateStatus(Status):
    """Status of the generation command."""

    default_loc = str(pathlib.Path(defaults.default_app_data_path) / defaults.ddpm_generate_status_name)
    """Default status location."""
    default_name = defaults.ddpm_generate_status_name
    """Default status file name."""

    @classmethod
    def verify(cls, from_dict: dict) -> dict:
        """Verify the generation status.

        Args:
            from_dict (dict): Generation status dictionary.

        Returns:
            dict: Verified generation status dictionary.
        """
        from_dict = super().verify(from_dict)
        cls._verify_string_or_none(from_dict, "model_path")
        result = from_dict
        return result


class DiffusionExportStatus(Status):
    """Status of the exportation command."""

    default_loc = str(pathlib.Path(defaults.default_app_data_path) / defaults.ddpm_export_status_name)
    """Default status location."""
    default_name = defaults.ddpm_export_status_name
    """Default status file name."""

    @classmethod
    def verify(cls, from_dict: dict) -> dict:
        """Verify the exportation status.

        Args:
            from_dict (dict): Exportation status dictionary.

        Returns:
            dict: Verified exportation status dictionary.
        """
        from_dict = super().verify(from_dict)
        cls._verify_string_or_none(from_dict, "model_path")
        result = from_dict
        return result
