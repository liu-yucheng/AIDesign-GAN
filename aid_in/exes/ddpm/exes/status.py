""" "aid-in ddpm status" command executable.

Child command of "aid-in ddpm".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import sys

from aid_in.exes.ddpm.exes import common
from aid_in.libs.ddpm import defaults, statuses

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in ddpm status"
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in ddpm help

""".strip()
"""Usage."""

info = r"""

App data is at: {}
"aid-in ddpm train" status:
{}
"aid-in ddpm generate" status:
{}
"aid-in ddpm export ..." status:
{}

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
        train_status = statuses.DiffusionTrainStatus.load_from_path(defaults.app_data_path)
        generate_status = statuses.DiffusionGenerateStatus.load_from_path(defaults.app_data_path)
        export_status = statuses.DiffusionExportStatus.load_from_path(defaults.app_data_path)

        train_info = "\n".join(common.format_status_lines(train_status))
        generate_info = "\n".join(common.format_status_lines(generate_status))
        export_info = "\n".join(common.format_status_lines(export_status))

        print(info.format(defaults.app_data_path, train_info, generate_info, export_info))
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
