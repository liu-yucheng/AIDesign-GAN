""" "gan" command executable.

AIDesign-In-Modeling GAN main command.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import sys

from aid_in.gan.libs import pack_info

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
        from aid_in.gan.exes import gan_help

        gan_help.argv_copy = argv_copy
        gan_help.run()
    elif command == "welcome":
        from aid_in.gan.exes import gan_welcome

        gan_welcome.argv_copy = argv_copy
        gan_welcome.run()
    elif command == "create":
        from aid_in.gan.exes import gan_create

        gan_create.argv_copy = argv_copy
        gan_create.run()
    elif command == "status":
        from aid_in.gan.exes import gan_status

        gan_status.argv_copy = argv_copy
        gan_status.run()
    elif command == "model":
        from aid_in.gan.exes import gan_model

        gan_model.argv_copy = argv_copy
        gan_model.run()
    elif command == "dataset":
        from aid_in.gan.exes import gan_dataset

        gan_dataset.argv_copy = argv_copy
        gan_dataset.run()
    elif command == "generate":
        from aid_in.gan.exes import gan_generate

        gan_generate.argv_copy = argv_copy
        gan_generate.run()
    elif command == "train":
        from aid_in.gan.exes import gan_train

        gan_train.argv_copy = argv_copy
        gan_train.run()
    elif command == "reset":
        from aid_in.gan.exes import gan_reset

        gan_reset.argv_copy = argv_copy
        gan_reset.run()
    elif command == "export":
        from aid_in.gan.exes import gan_export

        gan_export.argv_copy = argv_copy
        gan_export.run()
    elif command == "info":
        from aid_in.gan.exes import gan_info

        gan_info.argv_copy = argv_copy
        gan_info.run()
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
