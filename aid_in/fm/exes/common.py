"""Shared command executable helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import shutil

from aid_in.fm.libs import defaults


def ensure_app_data() -> None:
    """Create the application data folder and restore missing default status files."""
    app_data_path = pathlib.Path(defaults.app_data_path)
    default_app_data_path = pathlib.Path(defaults.default_app_data_path)
    if not app_data_path.exists():
        shutil.copytree(str(default_app_data_path), str(app_data_path), dirs_exist_ok=True)
        return
    for default_file in default_app_data_path.iterdir():
        if default_file.is_file():
            target_file = app_data_path / default_file.name
            if not target_file.exists():
                shutil.copy2(str(default_file), str(target_file))


def format_status_lines(
    status: dict,
    tab_width_one: int = 4,
    tab_width_two: int = 8,
) -> list[str]:
    """Format status dictionary items as indented text lines.

    Args:
        status (dict): Status dictionary.
        tab_width_one (int): Leading indentation width.
        tab_width_two (int): Key-to-value alignment width.

    Returns:
        list[str]: Formatted lines.
    """
    tab_one = " " * int(tab_width_one)
    tab_two_width = int(tab_width_two)
    lines: list[str] = []

    for key in status:
        key_text = str(key)
        value_text = str(status[key])
        padding_width = tab_two_width - len(key_text) % tab_two_width
        line = f"{tab_one}{key_text}:{' ' * padding_width}{value_text}"
        lines.append(line)

    return lines
