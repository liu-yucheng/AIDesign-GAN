"""Exportation coordinator."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import math
import pathlib
import shutil
import typing

import torch
from torchvision import utils as torchvision_utils

from aid_in.libs.ddpm import configs, contexts, defaults, results, utils
from aid_in.libs.ddpm.coords import coord


class ExportCoord(coord.Coord):
    """Exportation coordinator."""

    def __init__(
        self,
        model_path: str,
        export_path: str,
        logs: typing.Iterable[typing.IO],
        debug_level: int = 0,
    ) -> None:
        """Initialize the exportation coordinator.

        Args:
            model_path (str): Model folder path.
            export_path (str): Export folder path.
            logs (typing.Iterable[typing.IO]): Log file objects.
            debug_level (int): Debug level.
        """
        super().__init__(model_path, logs, debug_level)
        self._export_path = str(export_path)
        """Export folder path."""

    def _prepare_results(self) -> None:
        """Prepare the exportation results object."""
        super()._prepare_results()
        self._results = results.ExportResults(self._export_path, self._logs, self._debug_level)
        self._results.ensure_folders()
        self._results_ready = True
        self._results.log_line("Coordinator prepared results")

    def _prepare_context(self) -> None:
        """Prepare the exportation context."""
        super()._prepare_context()
        if not self._results_ready:
            self._prepare_results()

        cconfig_location = str(pathlib.Path(self._model_path) / defaults.coords_config_name)
        self._cconfig = configs.CoordsConfig.verify(configs.CoordsConfig.load_from_path(self._model_path))
        mconfig_location = str(pathlib.Path(self._model_path) / defaults.modelers_config_name)
        self._mconfig = configs.ModelersConfig.verify(configs.ModelersConfig.load_from_path(self._model_path))
        self._results.log_config_locations(cconfig_location, mconfig_location)

        self._context = contexts.ExportContext()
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

    def _copy_default_export(self) -> None:
        """Copy the default export template to the export path."""
        _ = self._context
        shutil.copytree(defaults.default_ddpm_export_path, self._export_path, dirs_exist_ok=True)
        self._results.log_line("Copied the default denoising diffusion export")

    def _copy_format_config(self) -> None:
        """Copy the model format configuration to the export path."""
        source_location = pathlib.Path(self._model_path) / defaults.format_config_name
        target_location = pathlib.Path(self._export_path) / defaults.format_config_name
        shutil.copy(str(source_location), str(target_location))
        self._results.log_line("Copied the model format configuration")

    def _copy_denoiser_struct(self) -> None:
        """Copy the denoiser structure fragment to the export path."""
        denoiser_config = self._mconfig["denoiser"]
        structure_name = str(denoiser_config["struct_name"])
        source_location = pathlib.Path(self._model_path) / structure_name
        target_location = pathlib.Path(self._export_path) / structure_name
        shutil.copy(str(source_location), str(target_location))
        self._results.log_line("Copied the denoiser structure")

    def _save_denoiser_config(self) -> None:
        """Save the denoiser export configuration."""
        config_location = pathlib.Path(self._export_path) / defaults.denoiser_config_name
        configs.DenoiserConfig.save(self._context.denoiser_config, config_location)
        self._results.log_line("Saved the denoiser configuration")

    def _export_denoiser_model(self) -> None:
        """Export the denoiser model in TorchScript and ONNX formats."""
        export_path = pathlib.Path(self._export_path) / defaults.model_saves_name
        self._context.denoiser.export_model(
            export_path,
            defaults.denoiser_state_script_name,
            defaults.denoiser_state_onnx_name,
        )
        self._results.log_line("Exported the denoiser model in TorchScript and ONNX formats")

    def _save_preview(self) -> None:
        """Generate and save the denoiser preview grid."""
        current_context = self._context
        current_context.gen_images.to_save = []
        current_context.batch_progress.index = 0

        while current_context.batch_progress.index < current_context.batch_progress.count:
            noise_batch = current_context.noise_batches[current_context.batch_progress.index]
            image_batch = current_context.denoiser.generate(
                noise_batch,
                current_context.sampling_timestep_count,
            )
            current_context.gen_images.to_save.append(image_batch)
            self._results.log_preview_batch()
            current_context.batch_progress.index += 1

        images = torch.cat(current_context.gen_images.to_save, dim=0).detach().cpu()
        grid = torchvision_utils.make_grid(
            images,
            nrow=math.ceil(current_context.gen_previews.image_count**0.5),
            padding=current_context.gen_previews.padding,
            normalize=True,
            value_range=(-1.0, 1.0),
        )
        location = pathlib.Path(self._export_path) / defaults.denoiser_preview_name
        utils.save_image_as_png_max_compression(grid, location)
        info = f"Saved the denoiser preview grid, which contains {current_context.gen_previews.image_count} images"
        self._results.log_line(info)

    def start(self) -> None:
        """Start the exportation process."""
        if not self._prepared:
            self.prepare()

        current_results = self._results
        current_results.log_line("Started exportation\n-")
        self._copy_default_export()
        self._copy_format_config()
        self._copy_denoiser_struct()
        self._save_denoiser_config()
        self._export_denoiser_model()
        self._save_preview()
        current_results.log_line("-\nCompleted exportation")
        current_results.flush_logs()
