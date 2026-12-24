""" "ddpm" command executable.

AIDesign-In-Modeling DDPM main command.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import importlib
import sys

from aid_in.ddpm.libs import pack_info

COMMAND_MODULES = {
    "help": "ddpm_help",
    "welcome": "ddpm_welcome",
    "create": "ddpm_create",
    "status": "ddpm_status",
    "model": "ddpm_model",
    "dataset": "ddpm_dataset",
    "generate": "ddpm_generate",
    "train": "ddpm_train",
    "reset": "ddpm_reset",
    "export": "ddpm_export",
    "info": "ddpm_info",
}
"""Mapping from command names to executable module names."""


def run(argument_list=None) -> None:
    """Run the command with the given arguments.

    Args:
        argument_list (list[str] | None): Arguments after the "ddpm" group name.
    """
    if argument_list is None:
        argument_list = copy.deepcopy(sys.argv)
        argument_list.pop(0)
    else:
        argument_list = copy.deepcopy(list(argument_list))

    argument_list = [str(argument) for argument in argument_list]
    argument_count = len(argument_list)

    if argument_count == 0:
        print(
            f"AIDesign-In-Modeling DDPM (aid-in) {pack_info.ver}\n\n"
            "Usage: aid-in ddpm <command> ...\nHelp: aid-in ddpm help"
        )
        sys.exit(0)

    command = str(argument_list.pop(0))
    if len(command) <= 0:
        print(f'"aid-in ddpm <command> ..." gets an unknown command: {command}', file=sys.stderr)
        sys.exit(1)
    if command.startswith("-"):
        print(f'"aid-in ddpm <command> ..." gets an unknown argument: {command}', file=sys.stderr)
        sys.exit(1)
    if command not in COMMAND_MODULES:
        print(f'"aid-in ddpm <command> ..." gets an unknown command: {command}', file=sys.stderr)
        sys.exit(1)

    module = importlib.import_module(f"aid_in.ddpm.exes.{COMMAND_MODULES[command]}")
    module.argument_list = argument_list
    module.run()


def main() -> None:
    """Start the executable."""
    run()


if __name__ == "__main__":
    main()
