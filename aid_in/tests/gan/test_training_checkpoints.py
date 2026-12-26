"""Tests for training checkpoints, compression, and epoch slot rotation."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import zipfile

import torch
from torch import nn

from aid_in.libs.gan.modelers import _helpers

_save_coords_state = _helpers.save_coords_state
_save_model_state = _helpers.save_model_state
_save_optimizer_state = _helpers.save_optimizer_state
_load_coords_state = _helpers.load_coords_state
_load_model_state = _helpers.load_model_state
_load_optimizer_state = _helpers.load_optimizer_state
_rotate_checkpoint_files = _helpers.rotate_checkpoint_files
_clear_checkpoint_files = _helpers.clear_checkpoint_files
_find_checkpoint_locations = _helpers.find_checkpoint_locations
_EPOCH_SLOT_NAMES = _helpers.EPOCH_SLOT_NAMES


def test_checkpoint_files_compress_and_rotate_three_epochs(tmp_path: pathlib.Path) -> None:
    """Tests that state, optimizer, and coordinator files compress and rotate for three epochs."""
    state_base = str(tmp_path / "model_saves" / "discriminator_state_curr.pt.zip")
    optimizer_base = str(tmp_path / "model_saves" / "discriminator_optim_curr.pt.zip")
    coords_base = str(tmp_path / "model_saves" / "discriminator_coords_curr.pt.zip")
    cpu_device = torch.device("cpu")
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = model(torch.ones(1, 4)).sum()
    loss.backward()
    optimizer.step()

    for epoch_number in range(5):
        training_state = {
            "completed_epoch_count": epoch_number,
            "losses": {"train": {"d": [float(epoch_number)], "g": [float(epoch_number)]}},
            "loops": {"iter_count": 1, "epoch_count": 1},
        }
        slot_locations = _find_checkpoint_locations(state_base, optimizer_base, coords_base)
        state_current, optimizer_current, coords_current = slot_locations["curr"]

        if epoch_number >= 2:
            _rotate_checkpoint_files(state_base, optimizer_base, coords_base)

        _save_model_state(model, state_current, cpu_device, cpu_device)
        _save_optimizer_state(optimizer, optimizer_current)
        _save_coords_state(training_state, epoch_number, coords_current)

    slot_locations = _find_checkpoint_locations(state_base, optimizer_base, coords_base)

    for slot_name, epoch_number in [("curr", 4), ("prev_1", 3), ("prev_2", 2)]:
        state_location, optimizer_location, coords_location = slot_locations[slot_name]

        for location in [state_location, optimizer_location, coords_location]:
            assert location.endswith(".pt.zip")
            assert pathlib.Path(location).is_file()
            assert zipfile.is_zipfile(location)

            with zipfile.ZipFile(location) as archive:
                entry_info = archive.infolist()[0]
                assert entry_info.compress_type == zipfile.ZIP_DEFLATED

        coords_state, loaded_epoch_number = _load_coords_state(coords_location)
        assert loaded_epoch_number == epoch_number
        assert coords_state["completed_epoch_count"] == epoch_number
        assert coords_state["losses"]["train"]["d"] == [float(epoch_number)]
        assert coords_state["loops"]["iter_count"] == 1

    state_location, optimizer_location, _coords_location = slot_locations["curr"]
    loaded_model = nn.Linear(4, 2)
    loaded_optimizer = torch.optim.Adam(loaded_model.parameters(), lr=0.01)
    _load_model_state(state_location, loaded_model, cpu_device, cpu_device)
    assert _load_optimizer_state(optimizer_location, loaded_optimizer)

    for name, parameter in model.named_parameters():
        assert torch.allclose(parameter, dict(loaded_model.named_parameters())[name])

    assert len(loaded_optimizer.state_dict()["state"]) > 0

    _clear_checkpoint_files(state_base, optimizer_base, coords_base)

    for slot_name in _EPOCH_SLOT_NAMES:
        for location in slot_locations[slot_name]:
            assert not pathlib.Path(location).exists()
