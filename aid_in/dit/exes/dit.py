""" "dit" command executable.

AIDesign-In-Modeling DiT main command.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import importlib
import sys

from aid_in.dit.libs import pack_info

COMMAND_MODULES = {
    "help": "dit_help",
    "welcome": "dit_welcome",
    "create": "dit_create",
    "status": "dit_status",
    "model": "dit_model",
    "dataset": "dit_dataset",
    "generate": "dit_generate",
    "train": "dit_train",
    "reset": "dit_reset",
    "export": "dit_export",
    "info": "dit_info",
}
"""Mapping from command names to executable module names."""


def run(argument_list=None) -> None:
    """Run the command with the given arguments.

    Args:
        argument_list (list[str] | None): Arguments after the "dit" group name.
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
            f"AIDesign-In-Modeling DiT (aid-in) {pack_info.ver}\n\n"
            "Usage: aid-in dit <command> ...\nHelp: aid-in dit help"
        )
        sys.exit(0)

    command = str(argument_list.pop(0))
    if len(command) <= 0:
        print(f'"aid-in dit <command> ..." gets an unknown command: {command}', file=sys.stderr)
        sys.exit(1)
    if command.startswith("-"):
        print(f'"aid-in dit <command> ..." gets an unknown argument: {command}', file=sys.stderr)
        sys.exit(1)
    if command not in COMMAND_MODULES:
        print(f'"aid-in dit <command> ..." gets an unknown command: {command}', file=sys.stderr)
        sys.exit(1)

    module = importlib.import_module(f"aid_in.dit.exes.{COMMAND_MODULES[command]}")
    module.argument_list = argument_list
    module.run()


def main() -> None:
    """Start the executable."""
    run()


if __name__ == "__main__":
    main()
