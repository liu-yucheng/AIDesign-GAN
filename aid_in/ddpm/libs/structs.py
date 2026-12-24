"""Structure fragment helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import typing

from aid_in.ddpm.libs import defaults, utils


class Struct:
    """Structure base class."""

    default_loc: typing.Union[str, None] = None
    """Default structure location."""
    default_name: typing.Union[str, None] = None
    """Default structure file name."""

    @classmethod
    def load(cls, from_file: typing.Union[str, pathlib.Path]) -> str:
        """Load a structure fragment from a file.

        Args:
            from_file (typing.Union[str, pathlib.Path]): File location.

        Returns:
            str: Structure fragment text.
        """
        result = utils.load_text(str(from_file))
        return result

    @classmethod
    def load_default(cls) -> str:
        """Load the default structure fragment.

        Returns:
            str: Default structure fragment text.
        """
        result = cls.load(cls.default_loc)
        return result

    @classmethod
    def load_from_path(cls, path: typing.Union[str, pathlib.Path]) -> str:
        """Load the structure fragment named `default_name` from a folder.

        Args:
            path (typing.Union[str, pathlib.Path]): Folder path.

        Returns:
            str: Structure fragment text.
        """
        location = pathlib.Path(str(path)) / str(cls.default_name)
        result = cls.load(location)
        return result


class DenoiserStruct(Struct):
    """Denoiser structure."""

    default_loc = str(pathlib.Path(defaults.default_ddpm_model_path) / defaults.denoiser_struct_name)
    """Default structure location."""
    default_name = defaults.denoiser_struct_name
    """Default structure file name."""
