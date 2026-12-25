""" "aid-in ddpm help" command executable.

Child command of "aid-in ddpm".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import pydoc
import sys

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in ddpm help"
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in ddpm help

""".strip()
"""Usage."""

info = r"""

Usage: aid-in ddpm <command> ...
==== Commands ====
help:
    When:   You need help info. For example, now.
    How-to: aid-in ddpm help
info:
    When:   You need package info.
    How-to: aid-in ddpm info
create:
    When:   You create a new model with the defaults.
    How-to: aid-in ddpm create <path-to-model>
status:
    When:   You check the status of the train and generate commands.
    How-to: aid-in ddpm status
model:
    When:   You select the model for the next training, generation, or exportation session.
    How-to: aid-in ddpm model <path-to-model>
dataset:
    When:   You select the dataset for the next training session.
    How-to: aid-in ddpm dataset <path-to-dataset>
train:
    When:   You start a training session.
    How-to: aid-in ddpm train
    Notes:
        You will be prompted with the command status. You need to confirm to continue. Depending on your training
        configs, the training session might take minutes, hours, or several days.
generate:
    When:   You start a generation session.
    How-to: aid-in ddpm generate
    Notes:
        You will be prompted with the command status. You need to confirm to continue. Depending on your generation
        configs, the generation session might take seconds or minutes.
export:
    When:   You want to export a selected model to a path for the use in other software products.
    How-to: aid-in ddpm export <path-to-export>
    Notes:  You can use the model export in any software product, including the proprietary ones.
reset:
    When:   You want to reset the app data, which includes the command statuses.
    How-to: aid-in ddpm reset
    Notes:  You will lose the current command statuses after the reset.
welcome:
    When:   You want to display the welcome message.
    How-to: aid-in ddpm welcome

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
        pydoc.pager(info)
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
