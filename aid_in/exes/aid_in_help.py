""" "aid-in help" command executable."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import pydoc
import sys

# Aliases

_argv = sys.argv
_deepcopy = copy.deepcopy
_exit = sys.exit
_pager = pydoc.pager
_stderr = sys.stderr

# -

brief_usage = "aid-in help"
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in help

""".strip()
"""Usage."""

info = r"""

Usage: aid-in <gan|ddpm|dit|fm|...> <command> ...
==== Commands ====
help:
    When:   You need help info. For example, now.
    How-to: aid-in help
info:
    When:   You need package info.
    How-to: aid-in info
gan:
    When:   You want to work with generative adversarial networks.
    How-to: aid-in gan <command> ...
    Help:   aid-in gan help
ddpm:
    When:   You want to work with denoising diffusion probabilistic models.
    How-to: aid-in ddpm <command> ...
    Help:   aid-in ddpm help
dit:
    When:   You want to work with diffusion transformers.
    How-to: aid-in dit <command> ...
    Help:   aid-in dit help
fm:
    When:   You want to work with flow matching models.
    How-to: aid-in fm <command> ...
    Help:   aid-in fm help

""".strip()
"""Primary info to display."""

too_many_args_info = rf"""

"{brief_usage}" gets too many arguments
Expects 0 arguments; Gets {{}} arguments
{usage}

""".strip()
"""Info to display when the executable gets too many arguments."""

argv_copy = None
"""Consumable copy of sys.argv."""


def run():
    """Run the executable as a command."""
    global argv_copy
    argv_copy_length = len(argv_copy)

    assert argv_copy_length >= 0

    if argv_copy_length == 0:
        _pager(info)
        _exit(0)
    else:  # elif argv_copy_length > 0:
        print(too_many_args_info.format(argv_copy_length), file=_stderr)
        _exit(1)


def main():
    """Start the executable."""
    global argv_copy
    argv_length = len(_argv)

    assert argv_length >= 1

    argv_copy = _deepcopy(_argv)
    argv_copy.pop(0)
    run()


if __name__ == "__main__":
    main()
