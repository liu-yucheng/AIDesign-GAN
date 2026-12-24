"""Generation context."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import typing

import torch

from aid_in.ddpm.libs import modelers
from aid_in.ddpm.libs.contexts import context


class GenContext(context.Context):
    """Generation context."""

    class ImageInfo:
        """Generated image information."""

        def __init__(self) -> None:
            """Initialize the generated image information."""
            self.count: typing.Union[int, None] = None
            """Image count."""
            self.per_batch: typing.Union[int, None] = None
            """Image count per batch."""
            self.to_save: typing.Union[list[torch.Tensor], None] = None
            """Generated image batches."""

    class GridInfo:
        """Grid mode information."""

        def __init__(self) -> None:
            """Initialize the grid mode information."""
            self.enabled: typing.Union[bool, None] = None
            """Whether grid mode is enabled."""
            self.size_each: typing.Union[int, None] = None
            """Images per grid."""
            self.padding: typing.Union[int, None] = None
            """Grid padding."""

    class BatchProgress:
        """Batch progress information."""

        def __init__(self) -> None:
            """Initialize the batch progress information."""
            self.count: typing.Union[int, None] = None
            """Total batch count."""
            self.index: typing.Union[int, None] = None
            """Current batch index."""

    def __init__(self) -> None:
        """Initialize the generation context."""
        super().__init__()
        self.denoiser: typing.Union[modelers.DenoiserModeler, None] = None
        """Denoiser modeler."""
        self.images = type(self).ImageInfo()
        """Generated image information."""
        self.grids = type(self).GridInfo()
        """Grid mode information."""
        self.sampling_timestep_count: typing.Union[int, None] = None
        """Reverse sampling step count."""
        self.noise_batches: typing.Union[list[torch.Tensor], None] = None
        """Initial noise batches."""
        self.batch_progress = type(self).BatchProgress()
        """Batch progress."""

    def setup_rand(
        self,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Set random seeds from the generation configuration.

        Args:
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.
        """
        _ = model_path, mconfig
        coordinator_config = self.find_cconfig(cconfig)
        self._setup_rand("generation", coordinator_config)

    def setup_hw(
        self,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Select the hardware device from the generation configuration.

        Args:
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.
        """
        _ = model_path, mconfig
        coordinator_config = self.find_cconfig(cconfig)
        self._setup_hw("generation", coordinator_config)

    def setup_acceleration(
        self,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Configure acceleration settings from the generation configuration.

        Args:
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.
        """
        _ = model_path, mconfig
        coordinator_config = self.find_cconfig(cconfig)
        self._setup_acceleration("generation", coordinator_config)

    def setup_the_rest(
        self,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Set up the denoiser modeler, image settings, and noise batches.

        Args:
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.

        Raises:
            ValueError: If the device is None.
        """
        if self.hw.device is None:
            raise ValueError("self.hw.device cannot be None")

        resolved_model_path = self.find_model_path(model_path)
        coordinator_config = self.find_cconfig(cconfig)
        modelers_config = self.find_mconfig(mconfig)

        denoiser_config = modelers_config["denoiser"]
        self.denoiser = modelers.DenoiserModeler(
            resolved_model_path,
            denoiser_config,
            self.hw.device,
            self.hw.gpu_count,
            train=False,
            aggressive_acceleration=self.aggressive_acceleration,
        )
        self.denoiser.load()

        generation_config = coordinator_config["generation"]
        self.images.count = int(generation_config["image_count"])
        self.images.per_batch = int(generation_config["images_per_batch"])
        self.images.to_save = []
        self.sampling_timestep_count = int(generation_config["sampling_timestep_count"])

        grid_config = generation_config["grid_mode"]
        self.grids.enabled = bool(grid_config["enabled"])
        self.grids.size_each = int(grid_config["images_per_grid"])
        self.grids.padding = int(grid_config["padding"])

        image_channel_count = int(denoiser_config["image_channel_count"])
        image_resolution = int(denoiser_config["image_resolution"])
        remaining = int(self.images.count)
        noise_batches: list[torch.Tensor] = []

        while remaining > 0:
            batch_count = min(remaining, int(self.images.per_batch))
            noise = torch.randn(batch_count, image_channel_count, image_resolution, image_resolution)
            noise_batches.append(noise)
            remaining -= batch_count

        self.noise_batches = noise_batches
        self.batch_progress.count = len(noise_batches)
        self.batch_progress.index = 0
