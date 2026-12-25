""" "aid-in ddpm info" command executable.

Child command of "aid-in ddpm".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import sys

from aid_in.libs.ddpm import pack_info

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in ddpm info"
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in ddpm help

""".strip()
"""Usage."""

info = rf"""

AIDesign-In-Modeling DDPM package info:
    Package name:   {pack_info.pack_name}
    Version:        {pack_info.ver}
    Author:         {pack_info.author}
    Copyright:      {pack_info.cr}
    Description:    {pack_info.desc}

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
        print(info)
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
