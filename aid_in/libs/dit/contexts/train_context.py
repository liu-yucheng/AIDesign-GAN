"""Training context."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import random
import typing

import numpy
import torch
from torch.utils import data
from torchvision import datasets, transforms

from aid_in.libs import offloading
from aid_in.libs.dit import accelerations, modelers
from aid_in.libs.dit.contexts import context


class _DataSubset:
    """Data subset description."""

    def __init__(self) -> None:
        """Initialize the data subset description."""
        self.loader: typing.Union[data.DataLoader, None] = None
        """Data loader."""
        self.size: typing.Union[int, None] = None
        """Image count."""
        self.batch_count: typing.Union[int, None] = None
        """Batch count."""


class _IterationEpochBatch:
    """Loop counter description."""

    def __init__(self) -> None:
        """Initialize the loop counter description."""
        self.count: typing.Union[int, None] = None
        """Total count."""
        self.index: typing.Union[int, None] = None
        """Current index."""


class _RetrySettings:
    """Exception retry settings."""

    def __init__(self) -> None:
        """Initialize the retry settings."""
        self.index: typing.Union[int, None] = None
        """Current retry index."""
        self.max_count: typing.Union[int, None] = None
        """Maximum retry count."""
        self.delay: typing.Union[float, None] = None
        """Delay in seconds."""


class _ProgressInfo:
    """Training progress information."""

    def __init__(self) -> None:
        """Initialize the training progress information."""
        self.completed_epoch_count: int = 0
        """Total completed epoch count."""
        self.iteration_boundaries: list[float] = []
        """Cumulative epoch counts at iteration starts."""


class TrainContext(context.Context):
    """Training context."""

    class DataInfo:
        """Dataset information."""

        def __init__(self) -> None:
            """Initialize the dataset information."""
            self.size: typing.Union[int, None] = None
            """Dataset image count."""
            self.size_to_use: typing.Union[int, None] = None
            """Image count to use."""
            self.batch_size: typing.Union[int, None] = None
            """Images per batch."""
            self.train = _DataSubset()
            """Training subset."""
            self.valid = _DataSubset()
            """Validation subset."""

    class ModInfo:
        """Modeler information."""

        def __init__(self) -> None:
            """Initialize the modeler information."""
            self.denoiser: typing.Union[modelers.DenoiserModeler, None] = None
            """Denoiser modeler."""

    class LoopInfo:
        """Loop information."""

        def __init__(self) -> None:
            """Initialize the loop information."""
            self.iter_ = _IterationEpochBatch()
            """Iteration control."""
            self.epoch = _IterationEpochBatch()
            """Epoch control."""
            self.train = _IterationEpochBatch()
            """Training batch control."""
            self.valid = _IterationEpochBatch()
            """Validation batch control."""
            self.retry = _RetrySettings()
            """Retry control."""

    class LatestInfo:
        """Latest loss information."""

        def __init__(self) -> None:
            """Initialize the latest loss information."""
            self.training_loss: typing.Union[float, None] = None
            """Latest training batch loss."""
            self.validation_loss: typing.Union[float, None] = None
            """Latest validation batch loss."""

    class LossInfo:
        """Epoch loss lists."""

        def __init__(self) -> None:
            """Initialize the epoch loss lists."""
            self.training: list[float] = []
            """Training epoch losses."""
            self.validation: list[float] = []
            """Validation epoch losses."""

    class BestInfo:
        """Best loss information."""

        def __init__(self) -> None:
            """Initialize the best loss information."""
            self.validation_loss: typing.Union[float, None] = None
            """Best validation loss."""

    class NoiseInfo:
        """Fixed validation noise information."""

        def __init__(self) -> None:
            """Initialize the fixed validation noise information."""
            self.validation_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
            """Fixed validation noise and noise level pairs."""
            self.reference_clean_images: typing.Union[torch.Tensor, None] = None
            """Reference clean images."""
            self.reference_noise: typing.Union[torch.Tensor, None] = None
            """Reference noise."""
            self.reference_noise_levels: typing.Union[torch.Tensor, None] = None
            """Reference continuous noise levels."""

    def __init__(self) -> None:
        """Initialize the training context."""
        super().__init__()
        self.dataset_path: typing.Union[str, None] = None
        """Dataset path."""
        self.data = type(self).DataInfo()
        """Dataset information."""
        self.mods = type(self).ModInfo()
        """Modeler information."""
        self.mode: typing.Union[str, None] = None
        """Training mode."""
        self.loops = type(self).LoopInfo()
        """Loop information."""
        self.latest = type(self).LatestInfo()
        """Latest loss information."""
        self.losses = type(self).LossInfo()
        """Epoch loss lists."""
        self.bests = type(self).BestInfo()
        """Best loss information."""
        self.noises = type(self).NoiseInfo()
        """Fixed validation noise information."""
        self.progress = _ProgressInfo()
        """Training progress information."""

    def setup_rand(
        self,
        dataset_path: typing.Union[str, None] = None,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Set random seeds from the training configuration.

        Args:
            dataset_path (typing.Union[str, None]): Dataset path.
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.
        """
        _ = dataset_path, model_path, mconfig
        coordinator_config = self.find_cconfig(cconfig)
        self._setup_rand("training", coordinator_config)

    def setup_hw(
        self,
        dataset_path: typing.Union[str, None] = None,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Select the hardware device from the training configuration.

        Args:
            dataset_path (typing.Union[str, None]): Dataset path.
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.
        """
        _ = dataset_path, model_path, mconfig
        coordinator_config = self.find_cconfig(cconfig)
        self._setup_hw("training", coordinator_config)

    def setup_acceleration(
        self,
        dataset_path: typing.Union[str, None] = None,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Configure acceleration settings from the training configuration.

        Args:
            dataset_path (typing.Union[str, None]): Dataset path.
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.
        """
        _ = dataset_path, model_path, mconfig
        coordinator_config = self.find_cconfig(cconfig)
        self._setup_acceleration("training", coordinator_config)

    def setup_data(
        self,
        dataset_path: typing.Union[str, None] = None,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Set up the dataset loaders.

        Args:
            dataset_path (typing.Union[str, None]): Dataset path.
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.

        Raises:
            ValueError: If the dataset contains too few images to use.
        """
        if dataset_path is None and self.dataset_path is None:
            raise ValueError("At least one of dataset_path and self.dataset_path must be non-None")

        if dataset_path is not None:
            path = str(dataset_path)
        else:
            path = str(self.dataset_path)
        coordinator_config = self.find_cconfig(cconfig)
        _ = model_path, mconfig

        config = coordinator_config["training"]["datasets"]
        image_resolution = int(config["image_resolution"])
        channel_count = int(config["image_channel_count"])
        train_weight = float(config["training_set_weight"])
        valid_weight = float(config["validation_set_weight"])
        percents_to_use = float(config["percents_to_use"])
        worker_count = int(config["loader_worker_count"])
        batch_size = int(config["images_per_batch"])
        random_horizontal_flip = bool(config.get("random_horizontal_flip", True))

        means = [0.5 for _ in range(channel_count)]
        standard_deviations = [0.5 for _ in range(channel_count)]
        transform_steps: list[typing.Any] = [
            transforms.Resize(image_resolution, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_resolution),
        ]
        if random_horizontal_flip:
            transform_steps.append(transforms.RandomHorizontalFlip())
        transform_steps.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(means, standard_deviations),
            ]
        )

        dataset = datasets.ImageFolder(root=path, transform=transforms.Compose(transform_steps))

        subset_ratios = numpy.array([train_weight, valid_weight])
        subset_ratio_sum = subset_ratios.sum()
        if subset_ratio_sum == 0:
            subset_ratio_sum = 1
        subset_ratios = subset_ratios / subset_ratio_sum

        size = len(dataset)
        indices = list(range(size))
        random.shuffle(indices)
        size_to_use = int((percents_to_use / 100.0) * size)
        size_to_use = max(size_to_use, 2)

        if size_to_use > size:
            raise ValueError(f"Not enough images to use: size={size}, size_to_use={size_to_use}")

        indices_to_use = indices[0:size_to_use]
        train_end = int(subset_ratios[0] * size_to_use)
        train_end = max(train_end, 1)
        train_end = min(train_end, size_to_use - 1)

        train_set = data.Subset(dataset, indices_to_use[0:train_end])
        valid_set = data.Subset(dataset, indices_to_use[train_end:size_to_use])

        aggressive = accelerations.verify_acceleration(self.aggressive_acceleration)
        pin_memory = bool(aggressive and self.hw.device is not None and self.hw.device.type == "cuda")
        loader_options: dict[str, typing.Any] = {}
        if aggressive and worker_count > 0:
            loader_options["persistent_workers"] = True
            loader_options["prefetch_factor"] = 2

        train_loader = data.DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            num_workers=worker_count,
            pin_memory=pin_memory,
            **loader_options,
        )
        valid_loader = data.DataLoader(
            valid_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=worker_count,
            pin_memory=pin_memory,
            **loader_options,
        )

        self.data.size = size
        self.data.size_to_use = size_to_use
        self.data.batch_size = batch_size
        self.data.train.loader = train_loader
        self.data.train.size = len(train_set)
        self.data.train.batch_count = len(train_loader)
        self.data.valid.loader = valid_loader
        self.data.valid.size = len(valid_set)
        self.data.valid.batch_count = len(valid_loader)

    def setup_mods(
        self,
        dataset_path: typing.Union[str, None] = None,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Set up the denoiser modeler.

        Args:
            dataset_path (typing.Union[str, None]): Dataset path.
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.

        Raises:
            ValueError: If the device is None.
        """
        if self.hw.device is None:
            raise ValueError("self.hw.device cannot be None")

        _ = dataset_path, cconfig
        resolved_model_path = self.find_model_path(model_path)
        modelers_config = self.find_mconfig(mconfig)
        denoiser_config = modelers_config["denoiser"]
        self.mods.denoiser = modelers.DenoiserModeler(
            resolved_model_path,
            denoiser_config,
            self.hw.device,
            self.hw.gpu_count,
            aggressive_acceleration=self.aggressive_acceleration,
        )

    def setup_offloading(
        self,
        dataset_path: typing.Union[str, None] = None,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Estimate peak training memory and configure GPU, CPU, or SSD offloading.

        Args:
            dataset_path (typing.Union[str, None]): Dataset path.
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.

        Raises:
            ValueError: If the hardware or denoiser modeler is missing.
        """
        if self.hw.device is None or self.mods.denoiser is None:
            raise ValueError("The hardware and denoiser modeler must be set up first")

        _ = dataset_path, mconfig
        coordinator_config = self.find_cconfig(cconfig)
        training_config = coordinator_config["training"]
        mode = training_config.get("offload_mode", offloading.DEFAULT_OFFLOAD_MODE)
        batch_size = int(training_config["datasets"]["images_per_batch"])
        resolved_model_path = self.find_model_path(model_path)
        offload_directory = str(pathlib.Path(resolved_model_path) / "Offload-Cache")
        plan = offloading.build_training_memory_plan(
            architecture="dit",
            batch_size=batch_size,
            device=self.hw.device,
            configurations=self.mods.denoiser.config,
            models=[self.mods.denoiser.model],
            gpu_count=max(1, int(self.hw.gpu_count or 1)),
            aggressive_acceleration=self.aggressive_acceleration,
            mode=mode,
            offload_directory=offload_directory,
        )
        self.offloading_plan = plan
        self.mods.denoiser.apply_offloading_plan(plan)
        dataset_config = training_config["datasets"]
        iter_count = int(training_config.get("iter_count", training_config.get("iteration_count", 1)))
        epoch_count = int(training_config.get("epochs_per_iter", training_config.get("epochs_per_iteration", 1)))
        self.training_time_estimate = offloading.estimate_training_time(
            architecture="dit",
            plan=plan,
            modelers=[self.mods.denoiser],
            batch_size=batch_size,
            image_channel_count=int(dataset_config["image_channel_count"]),
            image_resolution=int(dataset_config["image_resolution"]),
            training_batch_count=int(self.data.train.batch_count or 0),
            iter_count=iter_count,
            epoch_count=epoch_count,
        )

    def setup_mode(
        self,
        dataset_path: typing.Union[str, None] = None,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Load or initialize the denoiser model according to the training mode.

        Args:
            dataset_path (typing.Union[str, None]): Dataset path.
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.

        Raises:
            ValueError: If the denoiser is None or the training mode is unknown.
        """
        if self.mods.denoiser is None:
            raise ValueError("self.mods.denoiser cannot be None")

        _ = dataset_path, model_path, mconfig
        coordinator_config = self.find_cconfig(cconfig)
        mode = str(coordinator_config["training"]["mode"])
        self.mode = mode

        if mode == "new":
            if self.mods.denoiser.has_pretrained():
                self.mods.denoiser.load_pretrained()
            self.mods.denoiser.save(
                training_state=self.export_training_state(),
                epoch_number=0,
                reset_history=True,
            )
        elif mode == "resume":
            self.mods.denoiser.load()
            loaded_training_state = self.mods.denoiser.loaded_training_state

            if loaded_training_state is not None:
                self.import_training_state(loaded_training_state)
            else:
                self.mods.denoiser.save(
                    training_state=self.export_training_state(),
                    epoch_number=self.mods.denoiser.saved_epoch_number,
                )
        else:
            raise ValueError(f"Unknown training mode: {mode}")

    def setup_loops(
        self,
        dataset_path: typing.Union[str, None] = None,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Set up the loop control values.

        Args:
            dataset_path (typing.Union[str, None]): Dataset path.
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.
        """
        _ = dataset_path, model_path, mconfig
        coordinator_config = self.find_cconfig(cconfig)
        config = coordinator_config["training"]

        retry_max_count = 3
        retry_delay = 3.0
        if "retrials" in config:
            retry_max_count = int(config["retrials"]["max_count"])
            retry_delay = float(config["retrials"]["delay_seconds"])

        self.loops.iter_.count = int(config["iter_count"])
        self.loops.iter_.index = 0
        self.loops.epoch.count = int(config["epochs_per_iter"])
        self.loops.epoch.index = 0
        self.loops.train.count = int(self.data.train.batch_count)
        self.loops.train.index = 0
        self.loops.valid.count = int(self.data.valid.batch_count)
        self.loops.valid.index = 0
        self.loops.retry.index = 0
        self.loops.retry.max_count = retry_max_count
        self.loops.retry.delay = retry_delay

    def setup_stats(
        self,
        dataset_path: typing.Union[str, None] = None,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Set up the loss statistics.

        Args:
            dataset_path (typing.Union[str, None]): Dataset path.
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.
        """
        _ = dataset_path, model_path, cconfig, mconfig
        self.latest.training_loss = None
        self.latest.validation_loss = None
        self.losses.training = []
        self.losses.validation = []
        self.bests.validation_loss = None
        self.progress.completed_epoch_count = 0
        self.progress.iteration_boundaries = []

    def export_training_state(self) -> dict:
        """Export training loop information for a checkpoint.

        Returns:
            dict: Training loop information.
        """
        loops = self.loops
        training_state = {
            "completed_epoch_count": int(self.progress.completed_epoch_count),
            "iteration_boundaries": [float(value) for value in self.progress.iteration_boundaries],
            "mode": self.mode,
            "random": {
                "mode": self.rand.mode,
                "seed": self.rand.seed,
            },
            "loops": {
                "iter_count": loops.iter_.count,
                "iter_index": loops.iter_.index,
                "epoch_count": loops.epoch.count,
                "epoch_index": loops.epoch.index,
                "train_count": loops.train.count,
                "train_index": loops.train.index,
                "valid_count": loops.valid.count,
                "valid_index": loops.valid.index,
                "retry_index": loops.retry.index,
                "retry_max_count": loops.retry.max_count,
                "retry_delay": loops.retry.delay,
            },
            "latest": {
                "training_loss": self.latest.training_loss,
                "validation_loss": self.latest.validation_loss,
            },
            "losses": {
                "training": [float(value) for value in self.losses.training],
                "validation": [float(value) for value in self.losses.validation],
            },
            "bests": {
                "validation_loss": self.bests.validation_loss,
            },
        }
        return training_state

    def import_training_state(self, training_state: dict) -> None:
        """Import training loop information from a checkpoint.

        Args:
            training_state (dict): Training loop information.
        """
        if not isinstance(training_state, dict):
            return

        completed_epoch_count = training_state.get("completed_epoch_count", 0)
        self.progress.completed_epoch_count = int(completed_epoch_count)
        iteration_boundaries = training_state.get("iteration_boundaries", [])
        self.progress.iteration_boundaries = [float(value) for value in iteration_boundaries]

        latest = training_state.get("latest", {})
        self.latest.training_loss = latest.get("training_loss")
        self.latest.validation_loss = latest.get("validation_loss")

        losses = training_state.get("losses", {})
        training_losses = losses.get("training", [])
        validation_losses = losses.get("validation", [])
        self.losses.training = [float(value) for value in training_losses]
        self.losses.validation = [float(value) for value in validation_losses]

        bests = training_state.get("bests", {})
        self.bests.validation_loss = bests.get("validation_loss")

    def setup_noises(
        self,
        dataset_path: typing.Union[str, None] = None,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Set up fixed validation noise and reference denoising inputs.

        Args:
            dataset_path (typing.Union[str, None]): Dataset path.
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.

        Raises:
            ValueError: If required context objects are missing.
        """
        if self.data.valid.loader is None or self.mods.denoiser is None:
            raise ValueError("The validation loader and denoiser modeler must be set up")

        _ = dataset_path, model_path, cconfig, mconfig
        denoiser = self.mods.denoiser
        validation_batches: list[tuple[torch.Tensor, torch.Tensor]] = []

        for batch in self.data.valid.loader:
            clean_images, _ = batch
            batch_size = int(clean_images.shape[0])
            noise = torch.randn_like(clean_images)
            sigmas = denoiser.schedule.sample_sigmas(batch_size, torch.device("cpu"))
            validation_batches.append((noise, sigmas))

        reference_clean = next(iter(self.data.train.loader))[0]
        reference_noise = torch.randn_like(reference_clean)
        reference_sigma = float((denoiser.schedule.sigma_min * denoiser.schedule.sigma_max) ** 0.5)
        reference_noise_levels = torch.full(
            (int(reference_clean.shape[0]),),
            reference_sigma,
            dtype=torch.float32,
        )

        self.noises.validation_batches = validation_batches
        self.noises.reference_clean_images = reference_clean
        self.noises.reference_noise = reference_noise
        self.noises.reference_noise_levels = reference_noise_levels
