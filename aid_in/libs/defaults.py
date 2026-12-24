"""Default values for the unified in-modeling application.

Not supposed to be changed.
Change only if you know what you are doing.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib

_library_path = pathlib.Path(__file__).parent
"""Library path."""
_main_package_path = _library_path.parent
"""Main package path."""
_repository_path = _main_package_path.parent
"""Repository path."""

default_configs_path = str(_repository_path / "aid_in_default_configs")
"""Default configuration path."""
default_app_data_path = str(pathlib.Path(default_configs_path) / "app_data")
"""Default application data path."""
default_test_data_path = str(pathlib.Path(default_configs_path) / "test_data")
"""Default test data path."""

app_data_path = str(_repository_path / ".aid_in_appdata")
"""Application data path."""
test_data_path = str(_repository_path / ".aid_in_test_data")
"""Test data path."""
