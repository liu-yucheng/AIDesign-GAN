"""Tests for training checkpoints and epoch state rotation."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib

import torch
from torch import nn

from aidesign_gan.libs.modelers import _helpers

_save_checkpoint = _helpers.save_checkpoint
_load_checkpoint = _helpers.load_checkpoint
_rotate_checkpoint_files = _helpers.rotate_checkpoint_files
_find_previous_state_locations = _helpers.find_previous_state_locations


def test_checkpoint_round_trip_and_epoch_rotation(tmp_path: pathlib.Path) -> None:
    """Tests that checkpoints keep the latest three epochs and restore optimizer state."""
    state_location = str(tmp_path / "model_saves" / "discriminator_state.pt")
    cpu_device = torch.device("cpu")
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = model(torch.ones(1, 4)).sum()
    loss.backward()
    optimizer.step()

    for epoch_number in range(5):
        training_state = {
            "completed_epoch_count": epoch_number,
            "losses": {"training": [float(epoch_number)], "validation": [float(epoch_number)]},
        }

        if epoch_number >= 2:
            _rotate_checkpoint_files(state_location)

        _save_checkpoint(
            model,
            optimizer,
            state_location,
            training_state,
            epoch_number,
            cpu_device,
            cpu_device,
        )

    previous_locations = _find_previous_state_locations(state_location)
    latest_checkpoint = torch.load(state_location, map_location="cpu", weights_only=True)
    previous_one_checkpoint = torch.load(previous_locations[0], map_location="cpu", weights_only=True)
    previous_two_checkpoint = torch.load(previous_locations[1], map_location="cpu", weights_only=True)

    assert latest_checkpoint["epoch"] == 4
    assert previous_one_checkpoint["epoch"] == 3
    assert previous_two_checkpoint["epoch"] == 2
    assert latest_checkpoint["training_state"]["completed_epoch_count"] == 4
    assert "optimizer_state_dict" in latest_checkpoint

    loaded_model = nn.Linear(4, 2)
    loaded_optimizer = torch.optim.Adam(loaded_model.parameters(), lr=0.01)
    training_state, epoch_number, has_optimizer_state = _load_checkpoint(
        state_location,
        loaded_model,
        loaded_optimizer,
        cpu_device,
        cpu_device,
    )

    assert epoch_number == 4
    assert has_optimizer_state
    assert training_state["completed_epoch_count"] == 4
    for name, parameter in model.named_parameters():
        assert torch.allclose(parameter, dict(loaded_model.named_parameters())[name])
