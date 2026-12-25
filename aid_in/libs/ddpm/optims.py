"""Optimizer helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from torch import nn, optim


def setup_adam(model: nn.Module, config: dict) -> optim.Adam:
    """Create an Adam optimizer for a model.

    Args:
        model (torch.nn.Module): Model to optimize.
        config (dict): Adam optimizer configuration.

    Returns:
        torch.optim.Adam: Adam optimizer.
    """
    learning_rate = float(config["learning_rate"])
    beta_one = float(config["beta1"])
    beta_two = float(config["beta2"])
    result = optim.Adam(model.parameters(), lr=learning_rate, betas=(beta_one, beta_two))
    return result
