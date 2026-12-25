"""Denoising diffusion probabilistic model training algorithm.

The training loop follows Algorithm 1 of Ho et al. (2020).
The algorithm trains a denoiser to predict the forward-process noise from noisy images and timesteps.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import typing

import numpy

from aid_in.libs.ddpm import contexts, results
from aid_in.libs.ddpm.algos import algo


class DenoisingDiffusionAlgo(algo.Algo):
    """Algorithm that trains a denoising diffusion probabilistic model."""

    def __init__(self) -> None:
        """Initialize the algorithm."""
        super().__init__()

    def _train_epoch(
        self,
        context: typing.Union[contexts.Context, None] = None,
        results: typing.Union[results.Results, None] = None,
    ) -> None:
        """Train the denoiser for one epoch."""
        current_context: contexts.TrainContext = self.find_context(context)
        current_results: results.TrainResults = self.find_results(results)
        current_results.log_line("Started training denoiser")

        losses: list[float] = []
        current_context.loops.train.index = 0
        denoiser = current_context.mods.denoiser

        for batch in current_context.data.train.loader:
            clean_images = batch[0]
            denoiser.clear_grads()
            loss = denoiser.train_batch(clean_images)
            denoiser.step_optim()
            current_context.latest.training_loss = loss
            losses.append(loss)
            current_results.log_batch("training")
            current_context.loops.train.index += 1

        epoch_loss = float(numpy.array(losses).mean())
        current_context.losses.training.append(epoch_loss)
        current_results.log_epoch_loss("training")

    def _validate_epoch(
        self,
        context: typing.Union[contexts.Context, None] = None,
        results: typing.Union[results.Results, None] = None,
    ) -> None:
        """Validate the denoiser for one epoch with fixed validation noise."""
        current_context: contexts.TrainContext = self.find_context(context)
        current_results: results.TrainResults = self.find_results(results)
        current_results.log_line("Started validating denoiser")

        losses: list[float] = []
        current_context.loops.valid.index = 0
        denoiser = current_context.mods.denoiser
        validation_batches = current_context.noises.validation_batches

        for batch in current_context.data.valid.loader:
            clean_images = batch[0]
            noise, timesteps = validation_batches[current_context.loops.valid.index]
            loss = denoiser.validate(clean_images, noise, timesteps)
            current_context.latest.validation_loss = loss
            losses.append(loss)
            current_results.log_batch("validation")
            current_context.loops.valid.index += 1

        epoch_loss = float(numpy.array(losses).mean())
        current_context.losses.validation.append(epoch_loss)
        current_results.log_epoch_loss("validation")

    def _save_best(
        self,
        context: typing.Union[contexts.Context, None] = None,
        results: typing.Union[results.Results, None] = None,
    ) -> None:
        """Log best validation loss and save the denoiser state."""
        current_context: contexts.TrainContext = self.find_context(context)
        current_results: results.TrainResults = self.find_results(results)
        current_results.log_best_losses(context)

        current_loss = current_context.losses.validation[-1]
        if current_context.bests.validation_loss is None or current_loss <= current_context.bests.validation_loss:
            current_context.bests.validation_loss = current_loss

        epoch_number = int(current_context.progress.completed_epoch_count) + 1
        current_context.progress.completed_epoch_count = epoch_number
        training_state = current_context.export_training_state()
        current_context.mods.denoiser.save(
            training_state=training_state,
            epoch_number=epoch_number,
        )
        current_results.log_model_action("save")

    def _run_normal_epoch(
        self,
        context: typing.Union[contexts.Context, None] = None,
        results: typing.Union[results.Results, None] = None,
    ) -> None:
        """Run one normal training and validation epoch."""
        current_results: results.TrainResults = self.find_results(results)
        current_results.log_epoch("Started", context)
        self._train_epoch(context, results)
        self._validate_epoch(context, results)
        self._save_best(context, results)
        current_results.save_losses(context)
        current_results.save_images_after_train(context)
        current_results.log_line("--")
        current_results.flush_logs()

    def _run_iteration(
        self,
        context: typing.Union[contexts.Context, None] = None,
        results: typing.Union[results.Results, None] = None,
    ) -> None:
        """Run all epochs in one iteration."""
        current_context: contexts.TrainContext = self.find_context(context)
        current_context.loops.epoch.index = 0

        while current_context.loops.epoch.index < current_context.loops.epoch.count:
            try:
                self._run_normal_epoch(context, results)
                current_context.loops.epoch.index += 1
            except Exception as exception:
                if current_context.loops.retry.index < current_context.loops.retry.max_count:
                    self._run_retry_preparation(context, results)
                    current_context.loops.retry.index += 1
                else:
                    raise exception
            # end try

    def start(
        self,
        context: typing.Union[contexts.Context, None] = None,
        results: typing.Union[results.Results, None] = None,
    ) -> None:
        """Start the denoising diffusion training algorithm.

        Args:
            context (typing.Union[contexts.Context, None]): Optional context.
            results (typing.Union[results.Results, None]): Optional results object.
        """
        super().start(context, results)
        current_context: contexts.TrainContext = self.find_context(context)
        current_results: results.TrainResults = self.find_results(results)

        current_results.log_line("Started denoising diffusion algorithm\n-")
        current_results.save_train_images(current_context)
        current_results.save_valid_images(current_context)
        current_results.save_images_before_train(current_context)

        current_context.loops.iter_.index = 0
        while current_context.loops.iter_.index < current_context.loops.iter_.count:
            boundary = float(current_context.progress.completed_epoch_count)
            boundaries = current_context.progress.iteration_boundaries

            if len(boundaries) == 0 or boundaries[-1] != boundary:
                boundaries.append(boundary)

            current_results.log_iter("Started", current_context)
            self._run_iteration(context, results)
            current_results.log_line("-")
            current_results.flush_logs()
            current_context.loops.iter_.index += 1

        current_results.save_evaluation_figure(current_context)
        current_results.log_line("-\nCompleted denoising diffusion algorithm")
