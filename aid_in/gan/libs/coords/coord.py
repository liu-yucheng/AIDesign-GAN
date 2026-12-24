"""Coordinator."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .


class Coord:
    """Coordinator base class."""

    def __init__(self, model_path, logs, debug_level=0):
        """Initialize the instance with the given arguments.

        Args:
            model_path: the model path
            logs: the log file objects
            debug_level: an optional debug level
        """
        model_path = str(model_path)
        logs = list(logs)
        debug_level = int(debug_level)

        self._model_path = model_path
        """Model path."""
        self._logs = logs
        """Log file objects"""
        self._debug_level = debug_level
        """Debug level."""
        self._cconfig = None
        """Coords config."""
        self._cconfig_loc = None
        """Coords config location."""
        self._mconfig = None
        """Modelers config."""
        self._mconfig_loc = None
        """Modelers config location."""
        self._results = None
        """Results."""
        self._context = None
        """Context."""
        self._results_ready = False
        """Whether self.results is ready."""
        self._context_ready = False
        """Whether self.context is ready."""
        self._prepared = False
        """Whether self is prepared for the upcoming start method call."""

    def _prep_results(self):
        """Supposed to prepare self.result.

        This method is abstract and does nothing.
        """
        pass

    def _prep_context(self):
        """Supposed to prepare self.context.

        This method is abstract and does nothing.
        """
        pass

    def prep(self):
        """Supposed to prepare everything that the start method needs.

        This method is abstract and does nothing.
        """
        pass

    def start(self):
        """Supposed to start the coordinator's action.

        This method is abstract and does nothing.
        """
        pass
