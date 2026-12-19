"""Tests for the acceleration modes."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import os
import unittest

import torch

from aidesign_gan.libs import accelerations, configs

_CoordsConfig = configs.CoordsConfig
_TestCase = unittest.TestCase


class TestAccelerationConfig(_TestCase):
    """Tests for the acceleration mode configuration."""

    def test_default_mode(self):
        """Tests that a missing acceleration mode defaults to aggressive."""
        cconfig = _CoordsConfig.load_default()
        del cconfig["training"]["acceleration_mode"]
        cconfig = _CoordsConfig.verify(copy.deepcopy(cconfig))
        self.assertEqual(cconfig["training"]["acceleration_mode"], accelerations.AGGRESSIVE_MODE)

    def test_invalid_mode(self):
        """Tests that an unknown acceleration mode is rejected."""
        cconfig = _CoordsConfig.load_default()
        cconfig["training"]["acceleration_mode"] = "unknown"
        with self.assertRaises(ValueError):
            _CoordsConfig.verify(cconfig)


class TestAccelerationSettings(_TestCase):
    """Tests for the PyTorch acceleration settings."""

    def test_modes(self):
        """Tests that each acceleration mode applies its PyTorch settings."""
        old_benchmark = torch.backends.cudnn.benchmark
        old_deterministic = torch.backends.cudnn.deterministic
        old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        old_deterministic_algorithms = torch.are_deterministic_algorithms_enabled()
        old_matmul_precision = torch.get_float32_matmul_precision()
        old_cublas_workspace_config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

        try:
            accelerations.configure_torch(accelerations.AGGRESSIVE_MODE)
            self.assertTrue(torch.backends.cudnn.benchmark)
            self.assertFalse(torch.backends.cudnn.deterministic)
            self.assertTrue(torch.backends.cudnn.allow_tf32)
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.are_deterministic_algorithms_enabled())

            accelerations.configure_torch(accelerations.REPRODUCIBLE_MODE)
            self.assertFalse(torch.backends.cudnn.benchmark)
            self.assertTrue(torch.backends.cudnn.deterministic)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
        finally:
            torch.backends.cudnn.benchmark = old_benchmark
            torch.backends.cudnn.deterministic = old_deterministic
            torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
            torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
            torch.use_deterministic_algorithms(old_deterministic_algorithms)
            torch.set_float32_matmul_precision(old_matmul_precision)

            if old_cublas_workspace_config is None:
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            else:
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = old_cublas_workspace_config
            # end if


def main():
    """Runs this module as an executable."""
    unittest.main(verbosity=1)


if __name__ == "__main__":
    main()
