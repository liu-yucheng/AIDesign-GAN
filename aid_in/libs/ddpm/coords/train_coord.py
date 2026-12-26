"""Training coordinator."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import typing

from aid_in.libs.ddpm import algos, configs, contexts, defaults, results
from aid_in.libs.ddpm.coords import coord


class TrainCoord(coord.Coord):
    """Training coordinator."""

    def __init__(
        self,
        dataset_path: str,
        model_path: str,
        logs: typing.Iterable[typing.IO],
        debug_level: int = 0,
    ) -> None:
        """Initialize the training coordinator.

        Args:
            dataset_path (str): Dataset path.
            model_path (str): Model folder path.
            logs (typing.Iterable[typing.IO]): Log file objects.
            debug_level (int): Debug level.
        """
        super().__init__(model_path, logs, debug_level)
        self._dataset_path = str(dataset_path)
        """Dataset path."""
        self._algo: typing.Union[algos.Algo, None] = None
        """Training algorithm."""
        self._algo_ready = False
        """Whether the algorithm is ready."""

    def _prepare_results(self) -> None:
        """Prepare the training results object."""
        super()._prepare_results()
        results_path = str(pathlib.Path(self._model_path) / "Training-Results")
        self._results = results.TrainResults(results_path, self._logs, self._debug_level)
        self._results.ensure_folders()
        self._results_ready = True
        self._results.log_line("Coordinator prepared results")

    def _prepare_context(self) -> None:
        """Prepare the training context."""
        super()._prepare_context()
        if not self._results_ready:
            self._prepare_results()

        self._cconfig_location = str(pathlib.Path(self._model_path) / defaults.coords_config_name)
        self._cconfig = configs.CoordsConfig.verify(configs.CoordsConfig.load_from_path(self._model_path))
        self._mconfig_location = str(pathlib.Path(self._model_path) / defaults.modelers_config_name)
        self._mconfig = configs.ModelersConfig.verify(configs.ModelersConfig.load_from_path(self._model_path))
        self._results.log_config_locations(self._cconfig_location, self._mconfig_location)

        self._context = contexts.TrainContext()
        self._context.dataset_path = self._dataset_path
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
        self._context.setup_data()
        self._results.log_data()
        self._context.setup_mods()
        self._results.log_mods()
        self._context.setup_offloading()
        self._results.log_offloading()
        self._context.setup_loops()
        self._context.setup_stats()
        self._context.setup_mode()
        self._results.log_mode()
        self._context.setup_noises()

        self._context_ready = True
        self._results.log_line("Coordinator prepared context")

    def _prepare_algo(self) -> None:
        """Prepare the training algorithm."""
        if not self._results_ready:
            self._prepare_results()
        if not self._context_ready:
            self._prepare_context()

        algorithm_name = str(self._cconfig["training"]["algorithm"])
        if algorithm_name in {"denoising_diffusion_algo", "ddpm_algo"}:
            self._algo = algos.DenoisingDiffusionAlgo()
        else:
            raise ValueError(f"Unknown algorithm: {algorithm_name}")

        self._results.log_algo(algorithm_name)
        self._algo.context = self._context
        self._algo.results = self._results
        self._algo_ready = True
        self._results.log_line("Coordinator prepared algorithm")

    def prepare(self) -> None:
        """Prepare everything that the start method needs."""
        if not self._results_ready:
            self._prepare_results()
        if not self._context_ready:
            self._prepare_context()
        if not self._algo_ready:
            self._prepare_algo()

        self._prepared = True
        self._results.log_line("Coordinator completed preparation")
        self._results.flush_logs()

    def start(self) -> None:
        """Start the training process."""
        if not self._prepared:
            self.prepare()

        current_results = self._results
        current_results.save_training_forecast()
        current_results.log_line("Started training\n-")
        self._algo.start()
        current_results.log_line("-\nCompleted training")
        current_results.flush_logs()
