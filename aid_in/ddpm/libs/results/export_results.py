"""Exportation results."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import typing

from aid_in.ddpm.libs import contexts
from aid_in.ddpm.libs.results import results


class ExportResults(results.Results):
    """Exportation results."""

    def __init__(
        self,
        path: typing.Union[str, pathlib.Path],
        logs: typing.Iterable[typing.IO],
        debug_level: int = 0,
    ) -> None:
        """Initialize the exportation results object.

        Args:
            path (typing.Union[str, pathlib.Path]): Results root path.
            logs (typing.Iterable[typing.IO]): Log file objects.
            debug_level (int): Debug level.
        """
        super().__init__(path, logs, debug_level)

    def log_denoiser(
        self,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
    ) -> None:
        """Log denoiser modeler information.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context: contexts.ExportContext = self.find_context(context_argument)
        info = (
            "- Denoiser modeler\n"
            "Model:  Size: {}  Training size: {}  Struct: See below\n"
            "- Denoiser model structure\n"
            "{}\n"
            "-"
        ).format(
            current_context.denoiser.size,
            current_context.denoiser.training_size,
            str(current_context.denoiser.model),
        )
        self.log_line(info, debug_level)

    def log_preview_batch(
        self,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
    ) -> None:
        """Log a preview generation batch.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context: contexts.ExportContext = self.find_context(context_argument)
        index = int(current_context.batch_progress.index)
        count = int(current_context.batch_progress.count)
        needs_log = index == 0 or (index + 1) % 15 == 0 or index == count - 1
        if not needs_log:
            return
        self.log_line(f"Generated preview batch {index + 1} / {count}", debug_level)
