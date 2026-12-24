"""Utility helpers for file input and output, logging, clamping, and timed input."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import asyncio
import json
import pathlib
import random
import sys
import threading
import typing

import torch
from PIL import Image


def load_json(from_file: typing.Union[str, typing.Any]) -> typing.Any:
    """Load the data from a JSON file.

    Args:
        from_file (str): JSON file location.

    Returns:
        typing.Any: Loaded JSON value.
    """
    file_location = str(from_file)

    with open(file_location, "r", encoding="utf-8") as file:
        result = json.load(file)

    return result


def save_json(from_object: typing.Any, to_file: typing.Union[str, typing.Any]) -> None:
    """Save the data to a JSON file.

    Args:
        from_object (typing.Any): JSON-serializable value.
        to_file (str): JSON file location.
    """
    file_location = str(to_file)

    with open(file_location, "w", encoding="utf-8", newline="\n") as file:
        json.dump(from_object, file, indent=4)


def load_text(from_file: typing.Union[str, typing.Any]) -> str:
    """Load the text from a file.

    Args:
        from_file (str): File location.

    Returns:
        str: File text.
    """
    file_location = str(from_file)

    with open(file_location, "r", encoding="utf-8") as file:
        result = file.read()

    return result


def save_text(from_text: str, to_file: typing.Union[str, typing.Any]) -> None:
    """Save the text to a file.

    Args:
        from_text (str): Text to save.
        to_file (str): File location.
    """
    file_location = str(to_file)
    text = str(from_text)

    with open(file_location, "w", encoding="utf-8", newline="\n") as file:
        file.write(text)


def log_string(logs: typing.Iterable[typing.IO], string: str = "") -> None:
    """Write a string to each log object.

    Args:
        logs (typing.Iterable[typing.IO]): Log file objects.
        string (str): String to write.
    """
    text = str(string)

    for log in logs:
        log.write(text)


def log_line(logs: typing.Iterable[typing.IO], line: str = "") -> None:
    """Write a line to each log object.

    Args:
        logs (typing.Iterable[typing.IO]): Log file objects.
        line (str): Line to write.
    """
    text = str(line)
    text = text + "\n"

    for log in logs:
        log.write(text)


def flush_logs(logs: typing.Iterable[typing.IO]) -> None:
    """Flush each log object.

    Args:
        logs (typing.Iterable[typing.IO]): Log file objects.
    """
    for log in logs:
        log.flush()


def rand_bool() -> bool:
    """Return a random boolean value.

    Returns:
        bool: Random boolean value.
    """
    result = bool(random.randint(0, 1))
    return result


def clamp_float(value: typing.Any, bound_one: typing.Any, bound_two: typing.Any) -> float:
    """Clamp a value to the range between two bounds.

    Args:
        value (typing.Any): Input value.
        bound_one (typing.Any): First bound.
        bound_two (typing.Any): Second bound.

    Returns:
        float: Clamped value.
    """
    input_value = float(value)
    first_bound = float(bound_one)
    second_bound = float(bound_two)

    if first_bound < second_bound:
        floor = first_bound
        ceiling = second_bound
    else:
        floor = second_bound
        ceiling = first_bound

    result = input_value

    if result < floor:
        result = floor

    if result > ceiling:
        result = ceiling

    return result


def clamp_int(value: typing.Any, bound_one: typing.Any, bound_two: typing.Any) -> int:
    """Clamp an integer value to the range between two bounds.

    Args:
        value (typing.Any): Input value.
        bound_one (typing.Any): First bound.
        bound_two (typing.Any): Second bound.

    Returns:
        int: Clamped integer value.
    """
    input_value = int(value)
    first_bound = int(bound_one)
    second_bound = int(bound_two)

    if first_bound < second_bound:
        floor = first_bound
        ceiling = second_bound
    else:
        floor = second_bound
        ceiling = first_bound

    result = input_value

    if result < floor:
        result = floor

    if result > ceiling:
        result = ceiling

    return result


def save_image_as_png_max_compression(image: torch.Tensor, to_file: typing.Union[str, pathlib.Path]) -> None:
    """Save an image tensor to a PNG file with maximum compression.

    Args:
        image (torch.Tensor): Image tensor with shape `(3, height, width)` and values in `[0, 1]`.
        to_file (typing.Union[str, pathlib.Path]): PNG file location.
    """
    file_location = str(to_file)
    pixel_values = image.detach().cpu().float().mul(255.0).add(0.5).clamp(0.0, 255.0).permute(1, 2, 0)
    pixel_array = pixel_values.to(torch.uint8).numpy()
    pillow_image = Image.fromarray(pixel_array)
    pillow_image.save(file_location, format="PNG", compress_level=9, optimize=True)


class TimedInput:
    """Platform-independent timed command line input helper."""

    def __init__(self) -> None:
        """Initialize the timed input helper."""
        self._input_string: typing.Union[str, None] = None
        subprocess_code = "input_string = input()\nprint(input_string)\n"
        self._subprocess_code = subprocess_code
        self._subprocess: typing.Any = None

    async def _async_run_subprocess(self) -> None:
        """Run the subprocess that reads command line input."""
        self._subprocess = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            self._subprocess_code,
            stdin=sys.stdin,
            stdout=asyncio.subprocess.PIPE,
        )
        data = await self._subprocess.stdout.readline()
        self._input_string = data.decode("utf-8", "replace").rstrip()
        await self._subprocess.wait()

    def _take(self) -> None:
        """Run the asynchronous input operation."""
        self._subprocess = None
        asyncio.run(self._async_run_subprocess())

    def take(self, timeout: float = 5.0) -> typing.Union[str, None]:
        """Read a command line input string with a timeout.

        Args:
            timeout (float): Timeout in seconds.

        Returns:
            typing.Union[str, None]: Input string, or None after a timeout.
        """
        timeout_seconds = float(timeout)
        self._input_string = None
        thread = threading.Thread(target=self._take)
        thread.start()
        thread.join(timeout_seconds)

        if self._input_string is None and self._subprocess is not None:
            self._subprocess.terminate()

        return self._input_string
