""" "aid-in fm model" command executable.

Child command of "aid-in fm".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import pathlib
import sys

from aid_in.exes.fm.exes import common
from aid_in.libs.fm import defaults, statuses

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in fm model <path-to-model>"
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in fm help

""".strip()
"""Usage."""

info = r"""

Selected the model at: {}
Applied the selection to the following commands:
    "aid-in fm train", "aid-in fm generate", "aid-in fm export ..."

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

model_does_not_exist_info = rf"""

"{brief_usage}" cannot find the model
Please check if the model is present at: {{}}
{usage}

""".strip()
"""Information displayed when the selected model does not exist."""

model_is_not_directory_info = rf"""

"{brief_usage}" finds that the model is not a directory
Please check if the model appears as a directory at: {{}}
{usage}

""".strip()
"""Information displayed when the selected model is not a directory."""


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
        resolved_model_path = str(path_to_model.resolve())

        if not pathlib.Path(resolved_model_path).exists():
            print(model_does_not_exist_info.format(resolved_model_path), file=sys.stderr)
            sys.exit(1)

        if not pathlib.Path(resolved_model_path).is_dir():
            print(model_is_not_directory_info.format(resolved_model_path), file=sys.stderr)
            sys.exit(1)

        common.ensure_app_data()
        train_status = statuses.FlowMatchingTrainStatus.load_from_path(defaults.app_data_path)
        generate_status = statuses.FlowMatchingGenerateStatus.load_from_path(defaults.app_data_path)
        export_status = statuses.FlowMatchingExportStatus.load_from_path(defaults.app_data_path)

        train_status["model_path"] = resolved_model_path
        generate_status["model_path"] = resolved_model_path
        export_status["model_path"] = resolved_model_path

        train_status = statuses.FlowMatchingTrainStatus.verify(train_status)
        generate_status = statuses.FlowMatchingGenerateStatus.verify(generate_status)
        export_status = statuses.FlowMatchingExportStatus.verify(export_status)

        statuses.FlowMatchingTrainStatus.save_to_path(train_status, defaults.app_data_path)
        statuses.FlowMatchingGenerateStatus.save_to_path(generate_status, defaults.app_data_path)
        statuses.FlowMatchingExportStatus.save_to_path(export_status, defaults.app_data_path)

        print(info.format(resolved_model_path))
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
