""" "aid-in fm reset" command executable.

Child command of "aid-in fm".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import sys

from aid_in.exes.fm.exes import common
from aid_in.libs.fm import defaults, statuses

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in fm reset"
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in fm help

""".strip()
"""Usage."""

info = r"""

Completed resetting the app data at: {}

""".strip()
"""Primary information to display."""

too_many_arguments_info = rf"""

"{brief_usage}" gets too many arguments
Expects 0 arguments; Gets {{}} arguments
{usage}

""".strip()
"""Information displayed when receiving too many arguments."""


def run() -> None:
    """Run the executable as a command."""
    argument_count = len(argument_list)

    if argument_count == 0:
        common.ensure_app_data()
        train_status = statuses.FlowMatchingTrainStatus.load_default()
        generate_status = statuses.FlowMatchingGenerateStatus.load_default()
        export_status = statuses.FlowMatchingExportStatus.load_default()

        statuses.FlowMatchingTrainStatus.save_to_path(train_status, defaults.app_data_path)
        statuses.FlowMatchingGenerateStatus.save_to_path(generate_status, defaults.app_data_path)
        statuses.FlowMatchingExportStatus.save_to_path(export_status, defaults.app_data_path)

        print(info.format(defaults.app_data_path))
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
