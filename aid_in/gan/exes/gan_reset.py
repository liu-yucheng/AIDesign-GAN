""" "aid-in gan reset" command executable.

Child command of "aid-in gan."
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import shutil
import sys
from os import path as ospath

from aid_in.gan.libs import defaults, statuses

# Aliases

_argv = sys.argv
_copytree = shutil.copytree
_deepcopy = copy.deepcopy
_exists = ospath.exists
_exit = sys.exit
_ExportStatus = statuses.GANExportStatus
_GenStatus = statuses.GANGenerateStatus
_stderr = sys.stderr
_TrainStatus = statuses.GANTrainStatus

# End of aliases

brief_usage = "aid-in gan reset"
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in gan help

""".strip()
"""Usage."""

# Nominal info strings

info = r"""

Completed resetting the app data at: {}

""".strip()
"""Primary info to display."""

# End of nominal info strings
# Error info strings

too_many_args_info = rf"""

"{brief_usage}" gets too many arguments
Expects 0 arguments; Gets {{}} arguments
{usage}

""".strip()
"""Info to display when getting too many arguments."""

# End of error info strings

argv_copy = None
"""Consumable copy of sys.argv."""


def run():
    """Runs the executable as a command."""
    global argv_copy
    argv_copy_length = len(argv_copy)

    assert argv_copy_length >= 0

    if argv_copy_length == 0:
        if not _exists(defaults.app_data_path):
            _copytree(
                defaults.default_app_data_path,
                defaults.app_data_path,
                dirs_exist_ok=True,
            )

        train_status = _TrainStatus.load_default()
        gen_status = _GenStatus.load_default()
        export_status = _ExportStatus.load_default()

        _TrainStatus.save_to_path(train_status, defaults.app_data_path)
        _GenStatus.save_to_path(gen_status, defaults.app_data_path)
        _ExportStatus.save_to_path(export_status, defaults.app_data_path)

        print(info.format(defaults.app_data_path))
        _exit(0)
    else:  # elif argv_copy_length > 0:
        print(too_many_args_info.format(argv_copy_length), file=_stderr)
        _exit(1)
    # end if


def main():
    """Starts the executable."""
    global argv_copy
    argv_length = len(_argv)

    assert argv_length >= 1

    argv_copy = _deepcopy(_argv)
    argv_copy.pop(0)
    run()


if __name__ == "__main__":
    main()
