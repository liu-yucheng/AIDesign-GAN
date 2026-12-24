""" "aid-in" command executable."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import sys

from aid_in.libs import pack_info

# Aliases

_argv = sys.argv
_deepcopy = copy.deepcopy
_exit = sys.exit
_stderr = sys.stderr

# -

brief_usage = "aid-in <gan|ddpm|dit|fm|...> ..."
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in help

""".strip()
"""Usage."""

info = rf"""

AIDesign-In-Modeling (aid-in) {pack_info.ver}
{usage}

""".strip()
"""Primary info to display."""

unknown_cmd_info = rf"""

"{brief_usage}" gets an unknown command: {{}}
{usage}

""".strip()
"""Info to display when getting an unknown command."""

unknown_arg_info = rf"""

"{brief_usage}" gets an unknown argument: {{}}
{usage}

""".strip()
"""Info to display when getting an unknown argument."""

argv_copy = None
"""Consumable copy of sys.argv."""


def _run_model_group(group_name: str):
    """Run a model group command.

    Args:
        group_name (str): Model group name.
    """
    if group_name == "gan":
        from aid_in.gan.exes import gan as model_exe
    elif group_name == "ddpm":
        from aid_in.ddpm.exes import ddpm as model_exe
    elif group_name == "dit":
        from aid_in.dit.exes import dit as model_exe
    else:  # elif group_name == "fm":
        from aid_in.fm.exes import fm as model_exe

    model_exe.run(argv_copy)


def _run_command():
    """Run the command."""
    global argv_copy
    argv_copy = [str(argument) for argument in argv_copy]

    assert len(argv_copy) > 0

    command = argv_copy.pop(0)

    if len(command) <= 0:
        print(unknown_cmd_info.format(command), file=_stderr)
        _exit(1)
    elif command[0] == "-":
        print(unknown_arg_info.format(command), file=_stderr)
        _exit(1)
    elif command == "help":
        from aid_in.exes import aid_in_help

        aid_in_help.argv_copy = argv_copy
        aid_in_help.run()
    elif command == "info":
        from aid_in.exes import aid_in_info

        aid_in_info.argv_copy = argv_copy
        aid_in_info.run()
    elif command in ("gan", "ddpm", "dit", "fm"):
        _run_model_group(command)
    else:
        print(unknown_cmd_info.format(command), file=_stderr)
        _exit(1)
    # end if


def main():
    """Start the executable."""
    global argv_copy
    argv_length = len(_argv)

    assert argv_length >= 1

    if argv_length == 1:
        print(info)
        _exit(0)
    else:  # elif argv_length > 1:
        argv_copy = _deepcopy(_argv)
        argv_copy.pop(0)
        _run_command()


if __name__ == "__main__":
    main()
