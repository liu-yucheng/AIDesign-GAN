"""Generation results."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aidesign_gan.libs import contexts
from aidesign_gan.libs.results import results

_GenContext = contexts.GenContext
_Results = results.Results


class GenResults(_Results):
    """Generation results."""

    def __init__(self, path, logs, debug_level=0):
        """Initialize the instance with the given arguments.

        Args:
            path: the root path of the results
            logs: the log file objects
            debug_level: an optional debug level
        """
        super().__init__(path, logs, debug_level)

    def log_g(self, context=None, debug_level=0):
        """Logs the generator modelers info.

        Args:
            context: optional context
            debug_level: an optional debug level
        """
        c: _GenContext = self.find_context(context)

        info = str(
            "- Generator modeler\n"
            "Model:  Size: {}  Training size: {}  Struct: See below\n"
            "- Generator model structure\n"
            "{}\n"
            "-"
        ).format(c.g.size, c.g.training_size, str(c.g.model))

        self.logln(info, debug_level)

    def log_batch(self, context=None, debug_level=0):
        """Logs the batch info.

        Args:
            context: optional context
            debug_level: an optional debug level
        """
        c: _GenContext = self.find_context(context)

        needs_log = (
            c.batch_prog.index == 0
            or (c.batch_prog.index + 1) % 15 == 0
            or c.batch_prog.index == c.batch_prog.count - 1
        )

        if not needs_log:
            return

        self.logln(
            f"Generated image batch {c.batch_prog.index + 1} / {c.batch_prog.count}",
            debug_level,
        )
