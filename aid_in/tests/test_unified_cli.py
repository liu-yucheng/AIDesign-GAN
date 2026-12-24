"""Tests for the unified "aid-in" command entry."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import os
import pathlib
import subprocess
import sys


def _run_command(command: str, timeout: float = 60.0) -> tuple[int, str, str]:
    """Run a shell command and return the exit code and output texts.

    Args:
        command (str): Shell command.
        timeout (float): Timeout length in seconds.

    Returns:
        tuple[int, str, str]: Exit code, standard output, and standard error.
    """
    environment = dict(os.environ)
    script_directory = str(pathlib.Path(sys.executable).parent)
    environment["PATH"] = script_directory + os.pathsep + environment.get("PATH", "")
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        shell=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
    )
    return completed.returncode, completed.stdout, completed.stderr


def test_main_command() -> None:
    """Tests that the main command prints the unified usage."""
    exit_code, stdout, stderr = _run_command("aid-in")
    assert exit_code == 0, stderr
    assert "AIDesign-In-Modeling (aid-in)" in stdout
    assert "Usage: aid-in <gan|ddpm|dit|fm|...> ..." in stdout


def test_help_command() -> None:
    """Tests that the help command lists all model groups."""
    exit_code, stdout, stderr = _run_command("aid-in help")
    assert exit_code == 0, stderr
    for group_name in ["gan", "ddpm", "dit", "fm"]:
        assert f"aid-in {group_name} help" in stdout


def test_info_command() -> None:
    """Tests that the info command reports the unified package name."""
    exit_code, stdout, stderr = _run_command("aid-in info")
    assert exit_code == 0, stderr
    assert "AIDesign-In-Modeling package info:" in stdout
    assert "aid-in" in stdout


def test_model_group_help_commands() -> None:
    """Tests that each model group help command works through the unified entry."""
    for group_name in ["gan", "ddpm", "dit", "fm"]:
        exit_code, stdout, stderr = _run_command(f"aid-in {group_name} help")
        assert exit_code == 0, stderr
        assert f"Usage: aid-in {group_name} <command> ..." in stdout


def test_unknown_command() -> None:
    """Tests that an unknown model group returns a non-zero exit code."""
    exit_code, _, stderr = _run_command("aid-in unknown-group")
    assert exit_code != 0
    assert "unknown command" in stderr
