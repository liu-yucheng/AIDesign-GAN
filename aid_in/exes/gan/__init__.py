""" "gan" command executable.

AIDesign-In-Modeling GAN main command.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import sys

from aid_in.libs.gan import pack_info

# Aliases

_argv = sys.argv
_deepcopy = copy.deepcopy
_exit = sys.exit
_stderr = sys.stderr

# End of aliases

brief_usage = "aid-in gan <command> ..."
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in gan help

""".strip()
"""Usage."""

# Nominal info strings

info = rf"""

AIDesign-In-Modeling GAN (aid-in) {pack_info.ver}
{usage}

""".strip()
"""Primary info to display."""

# End of nominal info strings
# Error info strings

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

# End of error info strings

argv_copy = None
"""Consumable copy of sys.argv."""


def _run_command():
    """Run the command."""
    global argv_copy

    argv_copy = [str(elem) for elem in argv_copy]

    assert len(argv_copy) > 0

    command = argv_copy.pop(0)
    command = str(command)

    if len(command) <= 0:
        print(unknown_cmd_info.format(command), file=_stderr)
        _exit(1)
    elif command[0] == "-":
        print(unknown_arg_info.format(command), file=_stderr)
        _exit(1)
    elif command == "help":
        from aid_in.exes.gan.exes import help as help_command

        help_command.argv_copy = argv_copy
        help_command.run()
    elif command == "welcome":
        from aid_in.exes.gan.exes import welcome as welcome_command

        welcome_command.argv_copy = argv_copy
        welcome_command.run()
    elif command == "create":
        from aid_in.exes.gan.exes import create as create_command

        create_command.argv_copy = argv_copy
        create_command.run()
    elif command == "status":
        from aid_in.exes.gan.exes import status as status_command

        status_command.argv_copy = argv_copy
        status_command.run()
    elif command == "model":
        from aid_in.exes.gan.exes import model as model_command

        model_command.argv_copy = argv_copy
        model_command.run()
    elif command == "dataset":
        from aid_in.exes.gan.exes import dataset as dataset_command

        dataset_command.argv_copy = argv_copy
        dataset_command.run()
    elif command == "generate":
        from aid_in.exes.gan.exes import generate as generate_command

        generate_command.argv_copy = argv_copy
        generate_command.run()
    elif command == "train":
        from aid_in.exes.gan.exes import train as train_command

        train_command.argv_copy = argv_copy
        train_command.run()
    elif command == "reset":
        from aid_in.exes.gan.exes import reset as reset_command

        reset_command.argv_copy = argv_copy
        reset_command.run()
    elif command == "export":
        from aid_in.exes.gan.exes import export as export_command

        export_command.argv_copy = argv_copy
        export_command.run()
    elif command == "info":
        from aid_in.exes.gan.exes import info as info_command

        info_command.argv_copy = argv_copy
        info_command.run()
    else:
        print(unknown_cmd_info.format(command), file=_stderr)
        _exit(1)
    # end if


def run(argument_list=None):
    """Run the command with the given arguments.

    Args:
        argument_list (list[str] | None): Arguments after the "gan" group name.
    """
    global argv_copy

    if argument_list is None:
        argument_list = list(_argv[1:])

    argument_list = [str(element) for element in argument_list]

    if len(argument_list) == 0:
        print(info)
        _exit(0)
    else:  # elif len(argument_list) > 0:
        argv_copy = argument_list
        _run_command()
    # end if


def main():
    """Starts the executable."""
    run()


if __name__ == "__main__":
    main()
