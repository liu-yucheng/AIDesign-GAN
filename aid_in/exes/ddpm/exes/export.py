""" "aid-in ddpm export" command executable.

Child command of "aid-in ddpm".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import datetime
import pathlib
import sys
import traceback
import typing

from aid_in.exes.ddpm.exes import common
from aid_in.libs.ddpm import coords, defaults, statuses, utils

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in ddpm export <path-to-export>"
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in ddpm help

""".strip()
"""Usage."""

timeout = 30.0
"""Confirmation timeout in seconds."""

info = rf"""

"{brief_usage}":
{{}}
Exporting to: {{}}
-
Please confirm the above exportation session setup
Do you want to continue? [ Y (Yes) | n (no) ]: < default: Yes, timeout: {timeout} seconds >

""".strip()
"""Primary information to display."""

will_start_session_info = r"""

Will start an exportation session
---- The following will be logged to: {} ----

""".strip()
"""Information displayed when the session starts."""

completed_session_info = r"""

---- The above has been logged to: {} ----
Completed the exportation session
You can check the export at: {}

""".strip()
"""Information displayed when the session completes."""

aborted_session_info = r"""

Aborted the exportation session

""".strip()
"""Information displayed when the user aborts the session."""

too_few_arguments_info = rf"""

"{brief_usage}" gets too few arguments
Expects 1 arguments; Gets {{}} arguments
{usage}

""".strip()
"""Information displayed when receiving too few arguments."""

too_many_arguments_info = rf"""

"{brief_usage}" gets too many arguments
Expects 1 arguments; Gets {{}} arguments
{usage}

""".strip()
"""Information displayed when receiving too many arguments."""

export_path_exists_info = rf"""

"{brief_usage}" finds that export path already exists
Please check the export at: {{}}
{usage}

""".strip()
"""Information displayed when the export path already exists."""

none_model_info = rf"""

"{brief_usage}" finds that the "model_path" selection is None
Please select a model with the "aid-in ddpm model ..." command
{usage}

""".strip()
"""Information displayed when the model selection is None."""

stopped_session_info = r"""

---- The above has been logged to: {} ----
Stopped the exportation session
Please check the export at: {}

""".strip()
"""Information displayed when the session stops from an exception."""

session_header_info = r"""

AIDesign-In-Modeling DDPM exportation session
Model path: {}
Export path: {}
-

""".strip()
"""Session header information."""

session_stop_trailer_info = r"""

-
Execution stopped after: {} (days, hours: minutes: seconds)
End of AIDesign-In-Modeling DDPM exportation session (stopped from an exception)

""".strip()
"""Session trailer information after execution stops."""

session_completion_trailer_info = r"""

-
Execution time: {} (days, hours: minutes: seconds)
End of AIDesign-In-Modeling DDPM exportation session

""".strip()
"""Session trailer information after execution completes."""


def _start_session(model_path: str, export_path: str, log_location: str) -> None:
    """Start the exportation session."""
    start_time = datetime.datetime.now()
    log_file: typing.IO = open(log_location, "a+", encoding="utf-8")
    all_logs = [sys.stdout, log_file]
    error_logs = [sys.stderr, log_file]
    utils.log_line(all_logs, session_header_info.format(model_path, export_path))

    try:
        debug_level = 1
        coordinator = coords.ExportCoord(model_path, export_path, all_logs, debug_level)
        coordinator.prepare()
        coordinator.start()
    except BaseException:
        utils.log_string(error_logs, traceback.format_exc())
        end_time = datetime.datetime.now()
        execution_time = end_time - start_time
        utils.log_line(all_logs, session_stop_trailer_info.format(execution_time))
        log_file.close()
        raise

    end_time = datetime.datetime.now()
    execution_time = end_time - start_time
    utils.log_line(all_logs, session_completion_trailer_info.format(execution_time))
    log_file.close()


def run() -> None:
    """Run the executable as a command."""
    argument_count = len(argument_list)

    if argument_count < 1:
        print(too_few_arguments_info.format(argument_count), file=sys.stderr)
        sys.exit(1)
    if argument_count > 1:
        print(too_many_arguments_info.format(argument_count), file=sys.stderr)
        sys.exit(1)

    path_to_export = pathlib.Path(str(argument_list.pop(0)))
    if not path_to_export.is_absolute():
        path_to_export = pathlib.Path(".") / path_to_export
    resolved_export_path = path_to_export.resolve()

    if resolved_export_path.exists():
        print(export_path_exists_info.format(str(resolved_export_path)), file=sys.stderr)
        sys.exit(1)

    resolved_export_path.mkdir(parents=True, exist_ok=True)
    export_path = str(resolved_export_path)

    common.ensure_app_data()
    export_status = statuses.DiffusionExportStatus.load_from_path(defaults.app_data_path)
    export_status = statuses.DiffusionExportStatus.verify(export_status)
    model_path = export_status["model_path"]

    if model_path is None:
        print(none_model_info, file=sys.stderr)
        sys.exit(1)

    model_path = str(model_path)
    export_info = "\n".join(common.format_status_lines(export_status))

    timed_input = utils.TimedInput()
    print(info.format(export_info, export_path))
    answer = timed_input.take(timeout)
    if answer is None:
        answer = "Yes"
        print(f"\n{answer} (timeout)")
    elif len(answer) <= 0:
        answer = "Yes"
        print(f"{answer} (default)")
    print("-")

    if answer.lower() in {"yes", "y"}:
        log_location = str(pathlib.Path(model_path) / "log.txt")
        print(will_start_session_info.format(log_location))
        try:
            _start_session(model_path, export_path, log_location)
        except BaseException as base_exception:
            exit_code = base_exception.code if isinstance(base_exception, SystemExit) else 1
            print(stopped_session_info.format(log_location, export_path), file=sys.stderr)
            sys.exit(exit_code)
        print(completed_session_info.format(log_location, export_path))
    else:
        print(aborted_session_info)

    sys.exit(0)


def main() -> None:
    """Start the executable."""
    global argument_list

    argument_list = copy.deepcopy(sys.argv)
    argument_list.pop(0)
    run()


if __name__ == "__main__":
    main()
