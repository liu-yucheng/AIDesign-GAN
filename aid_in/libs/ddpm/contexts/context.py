"""Context base class."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import random
import typing

import numpy
import torch

from aid_in.libs.ddpm import accelerations, configs


class Context:
    """Context base class."""

    class RandomInfo:
        """Random number generator information."""

        def __init__(self) -> None:
            """Initialize the random information."""
            self.mode: typing.Union[str, None] = None
            """Random mode."""
            self.seed: typing.Union[int, None] = None
            """Random seed."""

    class HardwareInfo:
        """Hardware information."""

        def __init__(self) -> None:
            """Initialize the hardware information."""
            self.device: typing.Union[torch.device, None] = None
            """Selected device."""
            self.gpu_count: typing.Union[int, None] = None
            """Number of GPUs to use."""

    def __init__(self) -> None:
        """Initialize the context."""
        self.model_path: typing.Union[str, None] = None
        """Model path."""
        self.cconfig: typing.Union[dict, None] = None
        """Coordinator configuration."""
        self.mconfig: typing.Union[dict, None] = None
        """Modelers configuration."""
        self.rand = type(self).RandomInfo()
        """Random information."""
        self.hw = type(self).HardwareInfo()
        """Hardware information."""
        self.aggressive_acceleration = accelerations.DEFAULT_AGGRESSIVE_ACCELERATION
        """Aggressive acceleration switch."""
        self.offloading_plan = None
        """Training memory and offloading plan."""
        self.training_time_estimate = None
        """Estimated training time from the pre-training probe."""
        torch.set_default_dtype(torch.float32)

    def find_model_path(self, model_path_argument: typing.Union[str, None]) -> str:
        """Find the model path to use.

        Args:
            model_path_argument (typing.Union[str, None]): Model path argument.

        Returns:
            str: Model path to use.

        Raises:
            ValueError: If both the argument and the stored model path are None.
        """
        if model_path_argument is None and self.model_path is None:
            raise ValueError("At least one of model_path_argument and self.model_path must be non-None")
        if model_path_argument is not None:
            result = str(model_path_argument)
        else:
            result = str(self.model_path)
        return result

    def find_cconfig(self, cconfig_argument: typing.Union[dict, None]) -> dict:
        """Find the coordinator configuration to use.

        Args:
            cconfig_argument (typing.Union[dict, None]): Configuration argument.

        Returns:
            dict: Coordinator configuration.

        Raises:
            ValueError: If both the argument and the stored configuration are None.
        """
        if cconfig_argument is None and self.cconfig is None:
            raise ValueError("At least one of cconfig_argument and self.cconfig must be non-None")
        if cconfig_argument is not None:
            result = cconfig_argument
        else:
            result = self.cconfig
        return result

    def find_mconfig(self, mconfig_argument: typing.Union[dict, None]) -> dict:
        """Find the modelers configuration to use.

        Args:
            mconfig_argument (typing.Union[dict, None]): Configuration argument.

        Returns:
            dict: Modelers configuration.

        Raises:
            ValueError: If both the argument and the stored configuration are None.
        """
        if mconfig_argument is None and self.mconfig is None:
            raise ValueError("At least one of mconfig_argument and self.mconfig must be non-None")
        if mconfig_argument is not None:
            result = mconfig_argument
        else:
            result = self.mconfig
        return result

    def _find_section_config(self, cconfig_key: str, cconfig: dict) -> dict:
        """Find a coordinator configuration section with default fallback."""
        if cconfig_key not in cconfig:
            default_cconfig = configs.CoordsConfig.load_default()
            result = default_cconfig[cconfig_key]
        else:
            result = cconfig[cconfig_key]
        return result

    def _setup_rand(self, cconfig_key: str, cconfig: dict) -> None:
        """Set random seeds for Python, NumPy, and PyTorch."""
        section = self._find_section_config(cconfig_key, cconfig)
        manual_seed = section["manual_seed"]
        seed_max = 2**32 - 1

        if isinstance(manual_seed, int) and not isinstance(manual_seed, bool):
            mode = "manual"
            seed = int(manual_seed) % seed_max
        else:
            mode = "auto"
            random.seed(None)
            seed = random.randint(0, seed_max)

        numpy.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        self.rand.mode = mode
        self.rand.seed = seed

    def _setup_hw(self, cconfig_key: str, cconfig: dict) -> None:
        """Select the PyTorch device from the hardware configuration."""
        section = self._find_section_config(cconfig_key, cconfig)
        gpu_count = int(section["gpu_count"])

        if torch.cuda.is_available() and gpu_count > 0:
            device_name = "cuda:0"
        else:
            device_name = "cpu"

        self.hw.device = torch.device(device_name)
        self.hw.gpu_count = gpu_count

    def _setup_acceleration(self, cconfig_key: str, cconfig: dict) -> None:
        """Configure PyTorch acceleration settings from the configuration."""
        section = self._find_section_config(cconfig_key, cconfig)
        acceleration_key = "aggressive_acceleration"

        if acceleration_key in section:
            aggressive_acceleration = section[acceleration_key]
        elif "training" in cconfig and acceleration_key in cconfig["training"]:
            aggressive_acceleration = cconfig["training"][acceleration_key]
        else:
            aggressive_acceleration = accelerations.DEFAULT_AGGRESSIVE_ACCELERATION

        self.aggressive_acceleration = accelerations.configure_torch(aggressive_acceleration)
