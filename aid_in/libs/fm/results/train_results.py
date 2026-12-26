"""Training results."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import datetime
import math
import pathlib
import typing

import matplotlib
import numpy
import torch
from matplotlib import lines, pyplot
from torchvision import utils as torchvision_utils

from aid_in.libs import evaluation, pretrained
from aid_in.libs.fm import contexts
from aid_in.libs.fm.results import results


class TrainResults(results.Results):
    """Training results."""

    def __init__(
        self,
        path: typing.Union[str, pathlib.Path],
        logs: typing.Iterable[typing.IO],
        debug_level: int = 0,
    ) -> None:
        """Initialize the training results object.

        Args:
            path (typing.Union[str, pathlib.Path]): Results root path.
            logs (typing.Iterable[typing.IO]): Log file objects.
            debug_level (int): Debug level.
        """
        super().__init__(path, logs, debug_level)
        self._generated_images_path = str(pathlib.Path(self._path) / "Generated-Images")
        """Generated preview image folder."""
        self._evaluation_path = str(pathlib.Path(self._path).parent / "Evaluation")
        """Evaluation results folder."""
        matplotlib.use("agg")

    def ensure_folders(self, debug_level: int = 0) -> None:
        """Create the results folders.

        Args:
            debug_level (int): Debug level.
        """
        super().ensure_folders(debug_level)
        pathlib.Path(self._generated_images_path).mkdir(parents=True, exist_ok=True)
        pathlib.Path(self._evaluation_path).mkdir(parents=True, exist_ok=True)
        self.log_line(f"Ensured folder: {self._generated_images_path}", debug_level)

    def log_data(
        self,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
    ) -> None:
        """Log dataset information.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        info = (
            f"Dataset:  Total size: {current_context.data.size}  "
            f"Size to use: {current_context.data.size_to_use}\n"
            f"Subsets:  Training set size: {current_context.data.train.size}  "
            f"Validation set size: {current_context.data.valid.size}"
        )
        self.log_line(info, debug_level)

    def log_mods(
        self,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
    ) -> None:
        """Log denoiser modeler information.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        denoiser = current_context.mods.denoiser
        adam_config = denoiser.config["adamw_optimizer"]
        info = (
            "- Denoiser modeler\n"
            "Model:  Size: {}  Training size: {}  Struct: See below\n"
            "AdamW optimizer:  Learning rate: {:g}  Beta 1: {:g}  Beta 2: {:g}  Weight decay: {:g}\n"
            "- Denoiser model struct\n"
            "{}\n"
            "-"
        ).format(
            denoiser.size,
            denoiser.training_size,
            float(adam_config["learning_rate"]),
            float(adam_config["beta1"]),
            float(adam_config["beta2"]),
            float(adam_config["weight_decay"]),
            str(denoiser.model),
        )
        self.log_line(info, debug_level)

    def log_mode(
        self,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
    ) -> None:
        """Log the training mode.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        self.log_line(f"Training mode: {current_context.mode}", debug_level)
        denoiser = current_context.mods.denoiser

        if denoiser is not None and denoiser.pretrained_report is not None:
            report_line = pretrained.format_pretrained_report(denoiser.pretrained_report)
            self.log_line(report_line, debug_level)

    def log_algo(self, algo_name: str, debug_level: int = 0) -> None:
        """Log the training algorithm name.

        Args:
            algo_name (str): Algorithm name.
            debug_level (int): Debug level.
        """
        self.log_line(f"Algo: {algo_name}", debug_level)

    def log_iter(
        self,
        prefix: str,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
    ) -> None:
        """Log iteration progress.

        Args:
            prefix (str): Prefix text.
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        info = f"- {prefix} iter {current_context.loops.iter_.index + 1} / {current_context.loops.iter_.count}"
        self.log_line(info, debug_level)

    def log_epoch(
        self,
        prefix: str,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
    ) -> None:
        """Log epoch progress.

        Args:
            prefix (str): Prefix text.
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        info = (
            f"-- {prefix} epoch {current_context.loops.iter_.index + 1}."
            f"{current_context.loops.epoch.index + 1} / {current_context.loops.iter_.count}."
            f"{current_context.loops.epoch.count}"
        )
        self.log_line(info, debug_level)

    def _find_train_needs_log(self, context_argument: typing.Union[contexts.Context, None] = None) -> bool:
        """Return whether the current training batch needs a log."""
        current_context: contexts.TrainContext = self.find_context(context_argument)
        training_index = int(current_context.loops.train.index)
        result = (
            training_index == 0
            or (training_index + 1) % 30 == 0
            or training_index == int(current_context.data.train.batch_count) - 1
        )
        return result

    def _find_valid_needs_log(self, context_argument: typing.Union[contexts.Context, None] = None) -> bool:
        """Return whether the current validation batch needs a log."""
        current_context: contexts.TrainContext = self.find_context(context_argument)
        validation_index = int(current_context.loops.valid.index)
        result = (
            validation_index == 0
            or (validation_index + 1) % 15 == 0
            or validation_index == int(current_context.data.valid.batch_count) - 1
        )
        return result

    def log_batch(
        self,
        batch_type: str,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
    ) -> None:
        """Log a training or validation batch loss.

        Args:
            batch_type (str): Batch type, either `training` or `validation`.
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        if batch_type == "training":
            needs_log = self._find_train_needs_log(context_argument)
            batch_index = current_context.loops.train.index
            batch_count = current_context.loops.train.count
            loss = current_context.latest.training_loss
        elif batch_type == "validation":
            needs_log = self._find_valid_needs_log(context_argument)
            batch_index = current_context.loops.valid.index
            batch_count = current_context.loops.valid.count
            loss = current_context.latest.validation_loss
        else:
            return
        # end if

        if not needs_log:
            return

        info = (
            f"--- Batch {current_context.loops.iter_.index + 1}."
            f"{current_context.loops.epoch.index + 1}.{batch_type}.{batch_index + 1} / "
            f"{current_context.loops.iter_.count}.{current_context.loops.epoch.count}."
            f"{batch_type}.{batch_count}\n"
            f"Mean squared error loss: {loss:.6f}\n"
            f"---"
        )
        self.log_line(info, debug_level)

    def log_epoch_loss(self, loss_type: str, debug_level: int = 0) -> None:
        """Log an epoch average loss.

        Args:
            loss_type (str): Loss type, either `training` or `validation`.
            debug_level (int): Debug level.
        """
        current_context: contexts.TrainContext = self.find_context(self.context)
        if loss_type == "training":
            loss = current_context.losses.training[-1]
        else:
            loss = current_context.losses.validation[-1]
        self.log_line(f"Epoch {loss_type} loss: {loss:.6f}", debug_level)

    def log_best_losses(
        self,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
    ) -> None:
        """Log the current and previous best validation losses.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        current_loss = current_context.losses.validation[-1]
        previous_best = current_context.bests.validation_loss
        if previous_best is None:
            previous_best_text = "None"
        else:
            previous_best_text = f"{previous_best:.6f}"
        info = f"Denoiser:  Current loss: {current_loss:.6f}  Previous best loss: {previous_best_text}"
        self.log_line(info, debug_level)

    def log_model_action(self, action_type: str, debug_level: int = 0) -> None:
        """Log a denoiser model save or load action.

        Args:
            action_type (str): Action type, either `save` or `load`.
            debug_level (int): Debug level.
        """
        if action_type == "save":
            info = "Saved denoiser"
        elif action_type == "load":
            info = "Loaded denoiser"
        else:
            info = f"Denoiser action: {action_type}"
        self.log_line(info, debug_level)

    def log_retrial(
        self,
        prefix: str,
        delayed: float,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
    ) -> None:
        """Log retry progress.

        Args:
            prefix (str): Prefix text.
            delayed (float): Delay already elapsed in seconds.
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        info = (
            f"-- {prefix} retrial {current_context.loops.retry.index + 1} / "
            f"{current_context.loops.retry.max_count}  Delayed {delayed} / "
            f"{current_context.loops.retry.delay} (seconds)"
        )
        self.log_line(info, debug_level)

    def _make_grid(
        self,
        images: torch.Tensor,
        batch_size: int,
        column_count: typing.Union[int, None] = None,
        padding: int = 2,
    ) -> numpy.ndarray:
        """Make a normalized image grid as a NumPy array.

        Args:
            images (torch.Tensor): Image batch.
            batch_size (int): Image count.
            column_count (typing.Union[int, None]): Optional column count.
            padding (int): Grid padding in pixels.

        Returns:
            numpy.ndarray: Image grid.
        """
        if column_count is None:
            row_count = max(1, math.ceil(batch_size**0.5))
        else:
            row_count = max(1, int(column_count))

        grid = torchvision_utils.make_grid(
            images,
            nrow=row_count,
            padding=int(padding),
            normalize=True,
            value_range=(-1.0, 1.0),
        )
        grid = grid.detach().cpu()
        result = numpy.transpose(grid.numpy(), (1, 2, 0))
        return result

    def _save_single_grid(
        self,
        images: torch.Tensor,
        title: str,
        location: str,
        debug_level: int = 0,
        dpi: int = 160,
    ) -> None:
        """Save one image grid figure."""
        batch_size = int(images.shape[0])
        grid = self._make_grid(images, batch_size)
        figure = pyplot.figure(figsize=(8, 8))
        pyplot.axis("off")
        pyplot.title(title)
        pyplot.imshow(grid)
        if self.find_needs_log(debug_level):
            pyplot.savefig(location, dpi=dpi, pil_kwargs={"quality": 95})
        pyplot.close(figure)

    def save_train_images(self, context_argument: typing.Union[contexts.Context, None] = None) -> None:
        """Save the first training image batch grid.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        batch = next(iter(current_context.data.train.loader))
        images = batch[0].detach().cpu()
        location = str(pathlib.Path(self._path) / "Training-Images.jpg")
        self._save_single_grid(images, "Training Images", location)
        self.log_line("Saved training images")

    def save_valid_images(self, context_argument: typing.Union[contexts.Context, None] = None) -> None:
        """Save the first validation image batch grid.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        batch = next(iter(current_context.data.valid.loader))
        images = batch[0].detach().cpu()
        location = str(pathlib.Path(self._path) / "Validation-Images.jpg")
        self._save_single_grid(images, "Validation Images", location)
        self.log_line("Saved validation images")

    def _find_sampling_timestep_count(
        self,
        context_argument: typing.Union[contexts.Context, None] = None,
    ) -> int:
        """Find the configured reverse sampling timestep count.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.

        Returns:
            int: Reverse sampling timestep count.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        coordinator_config = current_context.cconfig if current_context.cconfig is not None else {}
        generation_config = coordinator_config.get("generation", {})
        value = int(generation_config.get("sampling_timestep_count", 10))
        result = max(1, value)
        return result

    def _save_denoising_figure(
        self,
        title: str,
        location: str,
        context_argument: typing.Union[contexts.Context, None] = None,
        debug_level: int = 0,
        dpi: int = 120,
    ) -> None:
        """Save a training image, interpolated input, and generated output preview figure.

        Args:
            title (str): Figure title.
            location (str): Figure file location.
            context_argument (typing.Union[contexts.Context, None]): Context argument.
            debug_level (int): Debug level.
            dpi (int): Figure resolution.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        denoiser = current_context.mods.denoiser
        clean_images = current_context.noises.reference_clean_images
        noise = current_context.noises.reference_noise
        times = current_context.noises.reference_times
        clean_images, noisy_images, _ = denoiser.create_denoising_preview(
            clean_images,
            noise,
            times,
        )
        sampling_timestep_count = self._find_sampling_timestep_count(context_argument)
        generated_images = denoiser.generate(noise, sampling_timestep_count).detach().cpu()

        batch_size = int(clean_images.shape[0])
        training_grid = self._make_grid(clean_images, batch_size)
        noisy_grid = self._make_grid(noisy_images, batch_size)
        generated_grid = self._make_grid(generated_images, batch_size)

        figure = pyplot.figure(figsize=(18, 7))
        subplot_figure, axes = pyplot.subplots(1, 3)
        axes[0].axis("off")
        axes[0].set_title("Training Dataset")
        axes[0].imshow(training_grid)
        axes[1].axis("off")
        axes[1].set_title("Interpolated Input")
        axes[1].imshow(noisy_grid)
        axes[2].axis("off")
        axes[2].set_title("Generated Output")
        axes[2].imshow(generated_grid)
        subplot_figure.suptitle(title)
        subplot_figure.tight_layout()
        if self.find_needs_log(debug_level):
            pyplot.savefig(location, dpi=dpi, pil_kwargs={"quality": 95})
        pyplot.close(subplot_figure)
        pyplot.close(figure)

    def save_images_before_train(self, context_argument: typing.Union[contexts.Context, None] = None) -> None:
        """Save a denoising preview before training.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
        """
        now = datetime.datetime.now()
        timestamp = (
            f"Time-{now.year:04}{now.month:02}{now.day:02}-{now.hour:02}"
            f"{now.minute:02}{now.second:02}-{now.microsecond:06}"
        )
        location = str(pathlib.Path(self._generated_images_path) / f"Before-Training-{timestamp}.jpg")
        self._save_denoising_figure(
            "Flow Matching Preview Before Training",
            location,
            context_argument,
        )
        self.log_line("Saved flow matching preview before training")

    def save_images_after_train(self, context_argument: typing.Union[contexts.Context, None] = None) -> None:
        """Save a flow matching preview after the current epoch.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        now = datetime.datetime.now()
        timestamp = (
            f"Time-{now.year:04}{now.month:02}{now.day:02}-{now.hour:02}"
            f"{now.minute:02}{now.second:02}-{now.microsecond:06}"
        )
        iteration = current_context.loops.iter_.index + 1
        epoch = current_context.loops.epoch.index + 1
        name = f"Iter-{iteration}-Epoch-{epoch}-Denoised-{timestamp}.jpg"
        location = str(pathlib.Path(self._generated_images_path) / name)
        title = f"Iter {iteration} Epoch {epoch} Generated Preview After Training"
        self._save_denoising_figure(title, location, context_argument)
        self.log_line("Saved generated preview after training")

    def _collect_loaded_images(
        self,
        loader: typing.Any,
        count: int,
    ) -> torch.Tensor:
        """Collect a fixed number of images from a data loader.

        Args:
            loader (typing.Any): Image data loader.
            count (int): Requested image count.

        Returns:
            torch.Tensor: Collected images.

        Raises:
            ValueError: If the loader yields no images.
        """
        collected: list[torch.Tensor] = []
        collected_count = 0
        target_count = max(1, int(count))

        while collected_count < target_count:
            made_progress = False

            for batch in loader:
                images = batch[0].detach().cpu()
                needed = target_count - collected_count
                take = min(needed, int(images.shape[0]))

                if take > 0:
                    collected.append(images[:take])
                    collected_count += take
                    made_progress = True

                if collected_count >= target_count:
                    break

            if not made_progress:
                break

        if len(collected) == 0:
            raise ValueError("loader yielded no images")

        result = torch.cat(collected, dim=0)
        return result

    def save_evaluation_figure(self, context_argument: typing.Union[contexts.Context, None] = None) -> None:
        """Save a lossless 5 by 5 comparison figure and evaluation metrics.

        The function also writes the metric JSON file, metric CSV file, and histogram figure
        into the Evaluation folder beside the comparison figure.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        denoiser = current_context.mods.denoiser
        training_images = self._collect_loaded_images(current_context.data.train.loader, 25).detach().cpu()
        image_channel_count = int(denoiser.config["image_channel_count"])
        image_resolution = int(denoiser.config["image_resolution"])
        sampling_timestep_count = self._find_sampling_timestep_count(context_argument)
        noises = torch.randn(25, image_channel_count, image_resolution, image_resolution)
        generated_images = denoiser.generate(noises, sampling_timestep_count).detach().cpu()

        training_grid = self._make_grid(training_images, 25, column_count=5, padding=0)
        generated_grid = self._make_grid(generated_images, 25, column_count=5, padding=0)
        model_path = current_context.model_path

        if model_path is None:
            model_name = pathlib.Path(self._path).parent.name
        else:
            model_name = pathlib.Path(str(model_path)).name

        pathlib.Path(self._evaluation_path).mkdir(parents=True, exist_ok=True)
        location = str(pathlib.Path(self._evaluation_path) / "training_vs_generated_25_5x5.png")
        figure, axes = pyplot.subplots(1, 2, figsize=(12.9, 7.2))
        axes[0].axis("off")
        axes[0].set_title("Training (25, 5x5)")
        axes[0].imshow(training_grid, interpolation="nearest")
        axes[1].axis("off")
        axes[1].set_title("Generated (25, 5x5)")
        axes[1].imshow(generated_grid, interpolation="nearest")
        figure.suptitle(f"{model_name} training vs. generated")
        figure.tight_layout()
        figure.savefig(location, format="png", dpi=100)
        pyplot.close(figure)
        evaluation_metadata = {
            "evaluation_figure": pathlib.Path(location).name,
            "sampling_timestep_count": int(sampling_timestep_count),
        }
        metric_paths = evaluation.save_evaluation_metrics(
            self._evaluation_path,
            model_name,
            training_images,
            generated_images,
            metadata=evaluation_metadata,
        )
        self.log_line("Saved lossless evaluation figure")
        self.log_line(f"Saved evaluation metrics at: {metric_paths['json']}")

    def save_losses(self, context_argument: typing.Union[contexts.Context, None] = None) -> None:
        """Save the training and validation loss plot.

        Args:
            context_argument (typing.Union[contexts.Context, None]): Context argument.
        """
        current_context: contexts.TrainContext = self.find_context(context_argument)
        iteration = int(current_context.loops.iter_.index)
        epoch_count = int(current_context.loops.epoch.count)
        epoch_list = list(range(1, len(current_context.losses.training) + 1))
        boundaries = current_context.progress.iteration_boundaries

        if len(boundaries) == 0:
            boundaries = [float(epoch_count * value) for value in range(iteration + 1)]

        iteration_lines = [value + 0.5 for value in boundaries]

        location = str(pathlib.Path(self._path) / "Denoiser-Losses.jpg")
        figure = pyplot.figure(figsize=(10, 5))
        pyplot.title("Denoiser Losses")
        pyplot.plot(epoch_list, current_context.losses.training, alpha=0.8, color="b", label="Training")
        pyplot.plot(epoch_list, current_context.losses.validation, alpha=0.8, color="r", label="Validation")

        for value in iteration_lines:
            pyplot.axvline(value, alpha=0.6, color="gray")

        pyplot.xlabel("Epoch No.")
        pyplot.xticks(epoch_list)
        pyplot.ylabel("Mean squared error loss")

        box = pyplot.gca().get_position()
        pyplot.gca().set_position([box.x0 * 0.825, box.y0, box.width * 0.9, box.height])
        handles, labels = pyplot.gca().get_legend_handles_labels()
        handles.append(lines.Line2D([0], [0], alpha=0.6, color="gray"))
        labels.append("Iteration")
        pyplot.legend(
            handles=handles,
            labels=labels,
            bbox_to_anchor=(1.125, 0.5),
            loc="center",
            fontsize="small",
        )
        pyplot.savefig(location, dpi=160, pil_kwargs={"quality": 95})
        pyplot.close(figure)
        self.log_line("Saved denoiser losses plot")
