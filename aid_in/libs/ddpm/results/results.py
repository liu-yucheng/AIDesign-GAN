"""Results base class."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import typing

from aid_in.libs import offloading
from aid_in.libs.ddpm import contexts, utils


class Results:
    """Results base class."""

    def __init__(
        self,
        path: typing.Union[str, pathlib.Path],
        logs: typing.Iterable[typing.IO],
        debug_level: int = 0,
    ) -> None:
        """Initialize the results object.

        Args:
            path (typing.Union[str, pathlib.Path]): Results root path.
            logs (typing.Iterable[typing.IO]): Log file objects.
            debug_level (int): Debug level.
        """
        self.logs = list(logs)
        """Log file objects."""
        self.debug_level = int(debug_level)
        """Debug level."""
        self.context: typing.Union[contexts.Context, None] = None
        """Context used by result helpers."""
        self._path = str(path)
        """Results root path."""

    def find_context(self, context_argument: typing.Union[contexts.Context, None]) -> contexts.Context:
        """Find the context to use.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.

        Returns:
            contexts.Context: Context to use.

        Raises:
            ValueError: If both the argument and the stored context are None.
        """
        if context_argument is None and self.context is None:
            raise ValueError("At least one of context_argument and self.context must be non-None")
        if context_argument is not None:
            result = context_argument
        else:
            result = self.context
        return result

    def find_needs_log(self, debug_level: int) -> bool:
        """Return whether a debug level triggers a log.

        Args:
            debug_level (int): Debug level.

        Returns:
            bool: Whether the debug level triggers a log.
        """
        result = int(debug_level) <= self.debug_level
        return result

    def log_string(self, string: str = "", debug_level: int = 0) -> None:
        """Log a string.

        Args:
            string (str): String to log.
            debug_level (int): Debug level.
        """
        if self.find_needs_log(debug_level):
            utils.log_string(self.logs, string)

    def log_line(self, line: str = "", debug_level: int = 0) -> None:
        """Log a line.

        Args:
            line (str): Line to log.
            debug_level (int): Debug level.
        """
        if self.find_needs_log(debug_level):
            utils.log_line(self.logs, line)

    def flush_logs(self) -> None:
        """Flush all log objects."""
        utils.flush_logs(self.logs)

    def ensure_folders(self, debug_level: int = 0) -> None:
        """Create the results folder.

        Args:
            debug_level (int): Debug level.
        """
        pathlib.Path(self._path).mkdir(parents=True, exist_ok=True)
        self.log_line(f"Results ensured folder: {self._path}", debug_level)

    def log_config_locations(self, cconfig_location: str, mconfig_location: str, debug_level: int = 0) -> None:
        """Log coordinator and modelers configuration locations.

        Args:
            cconfig_location (str): Coordinator configuration location.
            mconfig_location (str): Modelers configuration location.
            debug_level (int): Debug level.
        """
        info = f"Used the coords config at: {cconfig_location}\nUsed the modelers config at: {mconfig_location}"
        self.log_line(info, debug_level)

    def log_rand(self, context_argument: typing.Union[contexts.Context, None] = None, debug_level: int = 0) -> None:
        """Log random seed information.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context = self.find_context(context_argument)
        info = f"Random seed ({current_context.rand.mode}): {current_context.rand.seed}"
        self.log_line(info, debug_level)

    def log_hw(self, context_argument: typing.Union[contexts.Context, None] = None, debug_level: int = 0) -> None:
        """Log hardware information.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context = self.find_context(context_argument)
        info = f'PyTorch device: "{current_context.hw.device}"  GPU count: {current_context.hw.gpu_count}'
        self.log_line(info, debug_level)

    def log_acceleration(
        self,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
    ) -> None:
        """Log acceleration information.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context = self.find_context(context_argument)
        info = f"Aggressive acceleration: {current_context.aggressive_acceleration}"
        self.log_line(info, debug_level)

    def log_offloading(
        self,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
    ) -> None:
        """Log training memory and offloading plan information.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context = self.find_context(context_argument)
        time_estimate = getattr(current_context, "training_time_estimate", None)
        info = offloading.format_training_forecast(current_context.offloading_plan, time_estimate)
        self.log_line(info, debug_level)

    def save_training_forecast(
        self,
        context_argument: typing.Union[contexts.Context, None] = None,
    ) -> str:
        """Save the pre-training memory and time forecast to the training results folder.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.

        Returns:
            str: Saved forecast file path.
        """
        current_context = self.find_context(context_argument)
        location = str(pathlib.Path(self._path) / offloading.TRAINING_FORECAST_FILE_NAME)
        time_estimate = getattr(current_context, "training_time_estimate", None)
        result = offloading.save_training_forecast(location, current_context.offloading_plan, time_estimate)
        return result
