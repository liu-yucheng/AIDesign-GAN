"""Exportation context."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import typing

import torch

from aid_in.libs.fm import configs, modelers
from aid_in.libs.fm.contexts import context


class ExportContext(context.Context):
    """Exportation context."""

    class ImageInfo:
        """Preview image information."""

        def __init__(self) -> None:
            """Initialize the preview image information."""
            self.count: typing.Union[int, None] = None
            """Image count."""
            self.per_batch: typing.Union[int, None] = None
            """Image count per batch."""
            self.to_save: typing.Union[list[torch.Tensor], None] = None
            """Generated preview batches."""

    class PreviewInfo:
        """Preview grid information."""

        def __init__(self) -> None:
            """Initialize the preview grid information."""
            self.image_count: typing.Union[int, None] = None
            """Images per preview grid."""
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
        """Initialize the exportation context."""
        super().__init__()
        self.denoiser: typing.Union[modelers.DenoiserModeler, None] = None
        """Denoiser modeler."""
        self.gen_images = type(self).ImageInfo()
        """Preview image information."""
        self.gen_previews = type(self).PreviewInfo()
        """Preview grid information."""
        self.sampling_timestep_count: typing.Union[int, None] = None
        """Reverse sampling step count."""
        self.noise_batches: typing.Union[list[torch.Tensor], None] = None
        """Initial noise batches."""
        self.batch_progress = type(self).BatchProgress()
        """Batch progress."""
        self.denoiser_config: typing.Union[dict, None] = None
        """Denoiser export configuration."""

    def setup_rand(
        self,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Set random seeds from the exportation configuration.

        Args:
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.
        """
        _ = model_path, mconfig
        coordinator_config = self.find_cconfig(cconfig)
        self._setup_rand("exportation", coordinator_config)

    def setup_hw(
        self,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Select the hardware device from the exportation configuration.

        Args:
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.
        """
        _ = model_path, mconfig
        coordinator_config = self.find_cconfig(cconfig)
        self._setup_hw("exportation", coordinator_config)

    def setup_acceleration(
        self,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Configure acceleration settings from the exportation configuration.

        Args:
            model_path (typing.Union[str, None]): Model path.
            cconfig (typing.Union[dict, None]): Coordinator configuration.
            mconfig (typing.Union[dict, None]): Modelers configuration.
        """
        _ = model_path, mconfig
        coordinator_config = self.find_cconfig(cconfig)
        self._setup_acceleration("exportation", coordinator_config)

    def setup_the_rest(
        self,
        model_path: typing.Union[str, None] = None,
        cconfig: typing.Union[dict, None] = None,
        mconfig: typing.Union[dict, None] = None,
    ) -> None:
        """Set up the denoiser modeler, preview settings, and noise batches.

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

        if "exportation" in coordinator_config:
            exportation_config = coordinator_config["exportation"]
        else:
            default_cconfig = configs.CoordsConfig.load_default()
            exportation_config = default_cconfig["exportation"]

        preview_config = exportation_config["preview_grids"]
        self.gen_images.count = int(preview_config["images_per_grid"])
        self.gen_images.per_batch = int(exportation_config["images_per_batch"])
        self.gen_images.to_save = []
        self.gen_previews.image_count = int(preview_config["images_per_grid"])
        self.gen_previews.padding = int(preview_config["padding"])
        sampling_key = "sampling_timestep_count"
        if sampling_key in exportation_config:
            self.sampling_timestep_count = int(exportation_config[sampling_key])
        else:
            self.sampling_timestep_count = int(denoiser_config["timestep_count"])

        image_channel_count = int(denoiser_config["image_channel_count"])
        image_resolution = int(denoiser_config["image_resolution"])
        remaining = int(self.gen_images.count)
        noise_batches: list[torch.Tensor] = []

        while remaining > 0:
            batch_count = min(remaining, int(self.gen_images.per_batch))
            noise = torch.randn(batch_count, image_channel_count, image_resolution, image_resolution)
            noise_batches.append(noise)
            remaining -= batch_count

        self.noise_batches = noise_batches
        self.batch_progress.count = len(noise_batches)
        self.batch_progress.index = 0

        denoiser_keys = [
            "image_resolution",
            "image_channel_count",
            "patch_size",
            "hidden_size",
            "encoder_depth",
            "decoder_depth",
            "head_count",
            "mlp_ratio",
            "time_embedding_feature_count",
            "time_sampling",
            "logit_mean",
            "logit_std",
            "time_shift",
            "solver",
            "time_profile",
            "ema_decay",
            "lr_schedule",
            "warmup_epochs",
            "min_learning_rate_ratio",
            "struct_name",
        ]
        export_config = configs.DenoiserConfig.load_default()

        for key in denoiser_keys:
            if key in denoiser_config:
                export_config[key] = denoiser_config[key]
        # end for

        self.denoiser_config = configs.DenoiserConfig.verify(export_config)
