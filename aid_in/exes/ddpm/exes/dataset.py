""" "aid-in ddpm dataset" command executable.

Child command of "aid-in ddpm".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import pathlib
import sys

from aid_in.exes.ddpm.exes import common
from aid_in.libs.ddpm import defaults, statuses

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in ddpm dataset <path-to-dataset>"
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in ddpm help

""".strip()
"""Usage."""

info = r"""

Selected the dataset at: {}
Applied the selection to "aid-in ddpm train"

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

dataset_does_not_exist_info = rf"""

"{brief_usage}" cannot find the dataset
Please check if the dataset is present at: {{}}
{usage}

""".strip()
"""Information displayed when the selected dataset does not exist."""

dataset_is_not_directory_info = rf"""

"{brief_usage}" finds that the dataset is not a directory
Please check if the dataset appears as a directory at: {{}}
{usage}

""".strip()
"""Information displayed when the selected dataset is not a directory."""


def run() -> None:
    """Run the executable as a command."""
    argument_count = len(argument_list)

    if argument_count < 1:
        print(too_few_arguments_info.format(argument_count), file=sys.stderr)
        sys.exit(1)
    elif argument_count == 1:
        path_to_dataset = pathlib.Path(str(argument_list.pop(0)))
        if not path_to_dataset.is_absolute():
            path_to_dataset = pathlib.Path(".") / path_to_dataset
        resolved_dataset_path = str(path_to_dataset.resolve())

        if not pathlib.Path(resolved_dataset_path).exists():
            print(dataset_does_not_exist_info.format(resolved_dataset_path), file=sys.stderr)
            sys.exit(1)

        if not pathlib.Path(resolved_dataset_path).is_dir():
            print(dataset_is_not_directory_info.format(resolved_dataset_path), file=sys.stderr)
            sys.exit(1)

        common.ensure_app_data()
        train_status = statuses.DiffusionTrainStatus.load_from_path(defaults.app_data_path)
        train_status["dataset_path"] = resolved_dataset_path
        train_status = statuses.DiffusionTrainStatus.verify(train_status)
        statuses.DiffusionTrainStatus.save_to_path(train_status, defaults.app_data_path)

        print(info.format(resolved_dataset_path))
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
