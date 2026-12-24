"""Algorithm base class."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import gc
import time
import traceback
import typing

import torch

from aid_in.ddpm.libs import contexts, results


class Algo:
    """Algorithm base class."""

    def __init__(self) -> None:
        """Initialize the algorithm."""
        self.context: typing.Union[contexts.Context, None] = None
        """Context."""
        self.results: typing.Union[results.Results, None] = None
        """Results object."""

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

    def find_results(self, results_argument: typing.Union[results.Results, None]) -> results.Results:
        """Find the results object to use.

        Args:
            results_argument (typing.Union[results.Results, None]): Results argument.

        Returns:
            results.Results: Results object to use.

        Raises:
            ValueError: If both the argument and the stored results are None.
        """
        if results_argument is None and self.results is None:
            raise ValueError("At least one of results_argument and self.results must be non-None")
        if results_argument is not None:
            result = results_argument
        else:
            result = self.results
        return result

    def start(
        self,
        context: typing.Union[contexts.Context, None] = None,
        results: typing.Union[results.Results, None] = None,
    ) -> None:
        """Start the algorithm.

        This base method is intentionally empty.

        Args:
            context (typing.Union[contexts.Context, None]): Optional context.
            results (typing.Union[results.Results, None]): Optional results object.
        """
        _ = context, results

    def _run_retry_preparation(
        self,
        context: typing.Union[contexts.Context, None] = None,
        results: typing.Union[results.Results, None] = None,
    ) -> None:
        """Prepare for a retry after an epoch exception."""
        current_context: contexts.TrainContext = self.find_context(context)
        current_results: results.TrainResults = self.find_results(results)
        info = f"--- Retrial exception stack trace\n{traceback.format_exc()}--- End of retrial exception stack trace"
        current_results.log_line(info)
        current_results.log_retrial("Preparing for", 0.0, context)
        time.sleep(current_context.loops.retry.delay)
        current_results.log_retrial("Preparing for", current_context.loops.retry.delay, context)
        current_results.log_line("Started CPU memory garbage collection")
        gc.collect()
        current_results.log_line("Completed CPU memory garbage collection")

        if torch.cuda.is_available():
            current_results.log_line("Started GPU memory garbage collection")
            torch.cuda.empty_cache()
            current_results.log_line("Completed GPU memory garbage collection")

        current_results.log_retrial("Started", current_context.loops.retry.delay, context)
