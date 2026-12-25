""" "aid-in ddpm create" command executable.

Child command of "aid-in ddpm".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import pathlib
import shutil
import sys

from aid_in.libs.ddpm import configs, defaults

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in ddpm create <path-to-model>"
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in ddpm help

""".strip()
"""Usage."""

info = r"""

Created a model at {}

""".strip()
"""Primary information to display."""

too_few_arguments_info = rf"""

"{brief_usage}" gets too few arguments
Expects 1 arguments; Gets {{}} arguments
{usage}

""".strip()
"""Information displayed when receiving too few arguments."""

too_many_arguments_info = rf"""

"{brief_usage}" gets too many arguments
Expects 1 arguments; Gets {{}} arguments
{usage}

""".strip()
"""Information displayed when receiving too many arguments."""

model_exists_info = rf"""

"{brief_usage}" finds that the model already exists
Please check the model at: {{}}
{usage}

""".strip()
"""Information displayed when the model already exists."""

model_is_not_directory_info = rf"""

"{brief_usage}" finds that the model exists but not as a directory
Please check the model at: {{}}
{usage}

""".strip()
"""Information displayed when the model exists but is not a directory."""


def run() -> None:
    """Run the executable as a command."""
    argument_count = len(argument_list)

    if argument_count < 1:
        print(too_few_arguments_info.format(argument_count), file=sys.stderr)
        sys.exit(1)
    elif argument_count == 1:
        path_to_model = pathlib.Path(str(argument_list.pop(0)))
        if not path_to_model.is_absolute():
            path_to_model = pathlib.Path(".") / path_to_model
        resolved_model_path = path_to_model.resolve()

        if resolved_model_path.exists() and resolved_model_path.is_dir():
            print(model_exists_info.format(str(resolved_model_path)), file=sys.stderr)
            sys.exit(1)

        if resolved_model_path.exists() and not resolved_model_path.is_dir():
            print(model_is_not_directory_info.format(str(resolved_model_path)), file=sys.stderr)
            sys.exit(1)

        shutil.copytree(defaults.default_ddpm_model_path, str(resolved_model_path), dirs_exist_ok=True)
        format_config = configs.FormatConfig.load_default()
        format_config = configs.FormatConfig.verify(format_config)
        configs.FormatConfig.save_to_path(format_config, str(resolved_model_path))

        print(info.format(str(resolved_model_path)))
        sys.exit(0)
    else:
        print(too_many_arguments_info.format(argument_count), file=sys.stderr)
        sys.exit(1)


def main() -> None:
    """Start the executable."""
    global argument_list

    argument_list = copy.deepcopy(sys.argv)
    argument_list.pop(0)
    run()


if __name__ == "__main__":
    main()
