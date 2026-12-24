"""Generation coordinator."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import datetime
import math
import pathlib
import typing

import torch
from torchvision import utils as torchvision_utils

from aid_in.ddpm.libs import configs, contexts, defaults, results, utils
from aid_in.ddpm.libs.coords import coord


class GenCoord(coord.Coord):
    """Generation coordinator."""

    def __init__(
        self,
        model_path: str,
        logs: typing.Iterable[typing.IO],
        debug_level: int = 0,
    ) -> None:
        """Initialize the generation coordinator.

        Args:
            model_path (str): Model folder path.
            logs (typing.Iterable[typing.IO]): Log file objects.
            debug_level (int): Debug level.
        """
        super().__init__(model_path, logs, debug_level)
        self._results_path = str(pathlib.Path(self._model_path) / "Generation-Results")
        """Generation results folder path."""

    def _prepare_results(self) -> None:
        """Prepare the generation results object."""
        super()._prepare_results()
        self._results = results.GenResults(self._results_path, self._logs, self._debug_level)
        self._results.ensure_folders()
        self._results_ready = True
        self._results.log_line("Coordinator prepared results")

    def _prepare_context(self) -> None:
        """Prepare the generation context."""
        super()._prepare_context()
        if not self._results_ready:
            self._prepare_results()

        cconfig_location = str(pathlib.Path(self._model_path) / defaults.coords_config_name)
        self._cconfig = configs.CoordsConfig.verify(configs.CoordsConfig.load_from_path(self._model_path))
        mconfig_location = str(pathlib.Path(self._model_path) / defaults.modelers_config_name)
        self._mconfig = configs.ModelersConfig.verify(configs.ModelersConfig.load_from_path(self._model_path))
        self._results.log_config_locations(cconfig_location, mconfig_location)

        self._context = contexts.GenContext()
        self._context.model_path = self._model_path
        self._context.cconfig = self._cconfig
        self._context.mconfig = self._mconfig
        self._results.context = self._context

        self._context.setup_rand()
        self._results.log_rand()
        self._context.setup_hw()
        self._results.log_hw()
        self._context.setup_acceleration()
        self._results.log_acceleration()
        self._context.setup_the_rest()
        self._results.log_denoiser()

        self._context_ready = True
        self._results.log_line("Coordinator prepared context")

    def prepare(self) -> None:
        """Prepare everything that the start method needs."""
        if not self._results_ready:
            self._prepare_results()
        if not self._context_ready:
            self._prepare_context()

        self._prepared = True
        self._results.log_line("Coordinator completed preparation")
        self._results.flush_logs()

    def _make_timestamp(self) -> str:
        """Make a file name timestamp."""
        now = datetime.datetime.now()
        result = (
            f"Time-{now.year:04}{now.month:02}{now.day:02}-{now.hour:02}"
            f"{now.minute:02}{now.second:02}-{now.microsecond:06}"
        )
        return result

    def _save_generation_results(self) -> None:
        """Save generated grids or individual images."""
        current_context = self._context
        current_results = self._results
        images = torch.cat(current_context.images.to_save, dim=0).detach().cpu()
        timestamp = self._make_timestamp()

        if current_context.grids.enabled:
            start_index = 0
            grid_index = 0
            while start_index < current_context.images.count:
                end_index = min(start_index + current_context.grids.size_each, current_context.images.count)
                chunk = images[start_index:end_index]
                grid = torchvision_utils.make_grid(
                    chunk,
                    nrow=math.ceil(current_context.grids.size_each**0.5),
                    padding=current_context.grids.padding,
                    normalize=True,
                    value_range=(-1.0, 1.0),
                )
                location = pathlib.Path(self._results_path) / f"Grid-{grid_index + 1}-{timestamp}.png"
                utils.save_image_as_png_max_compression(grid, location)
                grid_index += 1
                start_index = end_index

            info = f"Generated {grid_index} grids, each has {current_context.grids.size_each} images"
        else:
            for image_index in range(int(images.shape[0])):
                image = images[image_index : image_index + 1]
                grid = torchvision_utils.make_grid(
                    image,
                    normalize=True,
                    value_range=(-1.0, 1.0),
                )
                location = pathlib.Path(self._results_path) / f"Image-{image_index + 1}-{timestamp}.png"
                utils.save_image_as_png_max_compression(grid, location)

            info = f"Generated {images.shape[0]} images"

        current_results.log_line(info)

    def start(self) -> None:
        """Start the generation process."""
        if not self._prepared:
            self.prepare()

        current_results = self._results
        current_context = self._context
        current_results.log_line("Started generation\n-")
        current_context.images.to_save = []
        current_context.batch_progress.index = 0

        while current_context.batch_progress.index < current_context.batch_progress.count:
            noise_batch = current_context.noise_batches[current_context.batch_progress.index]
            image_batch = current_context.denoiser.generate(
                noise_batch,
                current_context.sampling_timestep_count,
            )
            current_context.images.to_save.append(image_batch)
            current_results.log_batch()
            current_context.batch_progress.index += 1

        self._save_generation_results()
        current_results.log_line("-\nCompleted generation")
        current_results.flush_logs()
