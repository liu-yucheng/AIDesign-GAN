"""Runs all the tests in the tests modules and sub-packages of the main package."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import unittest

_repository_path = pathlib.Path(__file__).parent
"""Repository path."""
_package_path = _repository_path / "aid_in"
"""Main package path."""
_test_paths = [
    _package_path / "tests",
    _package_path / "gan" / "tests",
    _package_path / "ddpm" / "tests",
    _package_path / "dit" / "tests",
    _package_path / "fm" / "tests",
]
"""Test directories."""


def main() -> None:
    """Run this module as an executable."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    for test_path in _test_paths:
        discovered = loader.discover(
            start_dir=str(test_path),
            pattern="test*.py",
            top_level_dir=str(_repository_path),
        )
        suite.addTests(discovered)

    runner = unittest.TextTestRunner(verbosity=1)
    runner.run(test=suite)


if __name__ == "__main__":
    main()
