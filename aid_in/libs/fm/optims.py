"""Optimizer helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from torch import nn, optim


def setup_adamw(model: nn.Module, config: dict) -> optim.AdamW:
    """Create an AdamW optimizer for a model.

    The Diffusion Transformer training configuration follows Peebles and Xie (2022).
    The optimizer uses AdamW with a configurable learning rate, beta values, and weight decay.

    Args:
        model (torch.nn.Module): Model to optimize.
        config (dict): AdamW optimizer configuration.

    Returns:
        torch.optim.AdamW: AdamW optimizer.
    """
    learning_rate = float(config["learning_rate"])
    beta_one = float(config["beta1"])
    beta_two = float(config["beta2"])
    weight_decay = float(config.get("weight_decay", 0.0))
    result = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(beta_one, beta_two),
        weight_decay=weight_decay,
    )
    return result
