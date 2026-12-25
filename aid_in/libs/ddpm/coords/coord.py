"""Coordinator base class."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import typing


class Coord:
    """Coordinator base class."""

    def __init__(
        self,
        model_path: str,
        logs: typing.Iterable[typing.IO],
        debug_level: int = 0,
    ) -> None:
        """Initialize the coordinator.

        Args:
            model_path (str): Model folder path.
            logs (typing.Iterable[typing.IO]): Log file objects.
            debug_level (int): Debug level.
        """
        self._model_path = str(model_path)
        """Model folder path."""
        self._logs = list(logs)
        """Log file objects."""
        self._debug_level = int(debug_level)
        """Debug level."""
        self._cconfig: typing.Union[dict, None] = None
        """Coordinator configuration."""
        self._cconfig_location: typing.Union[str, None] = None
        """Coordinator configuration location."""
        self._mconfig: typing.Union[dict, None] = None
        """Modelers configuration."""
        self._mconfig_location: typing.Union[str, None] = None
        """Modelers configuration location."""
        self._results: typing.Any = None
        """Results object."""
        self._context: typing.Any = None
        """Context object."""
        self._results_ready = False
        """Whether the results object is ready."""
        self._context_ready = False
        """Whether the context object is ready."""
        self._prepared = False
        """Whether preparation is complete."""

    def _prepare_results(self) -> None:
        """Prepare the results object."""
        pass

    def _prepare_context(self) -> None:
        """Prepare the context object."""
        pass

    def prepare(self) -> None:
        """Prepare everything that the start method needs."""
        pass

    def start(self) -> None:
        """Start the coordinator action."""
        pass
