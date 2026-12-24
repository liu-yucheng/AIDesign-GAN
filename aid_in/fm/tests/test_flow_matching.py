"""Tests for the flow matching schedule and ODE helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pytest
import torch

from aid_in.fm.libs import flow_matching


def test_time_shift_keeps_endpoints_and_shifts_middle():
    """Tests that the time shift keeps the endpoints and moves the middle time upward."""
    times = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
    shifted = flow_matching.apply_time_shift(times, 3.0)
    assert shifted[0].item() == pytest.approx(0.0)
    assert shifted[2].item() == pytest.approx(1.0)
    assert shifted[1].item() == pytest.approx(0.75)
    with pytest.raises(ValueError):
        flow_matching.apply_time_shift(times, 0.0)


def test_logit_normal_times_stay_in_unit_interval():
    """Tests that sampled logit-normal times and shifts stay inside the open unit interval."""
    torch.manual_seed(7)
    times = flow_matching.sample_logit_normal_times(1024, 0.0, 1.0, 3.0)
    assert times.shape == (1024,)
    assert torch.all(times > 0.0)
    assert torch.all(times < 1.0)


def test_time_grid_profiles():
    """Tests that the linear and ease-in-out time grids increase from zero to one."""
    for profile in ["linear", "ease_in_out"]:
        grid = flow_matching.build_time_grid(8, profile)
        assert len(grid) == 9
        assert grid[0] == 0.0
        assert grid[-1] == 1.0
        for first, second in zip(grid[:-1], grid[1:]):
            assert second > first
    with pytest.raises(ValueError):
        flow_matching.build_time_grid(8, "unknown")


def test_interpolate_and_target_velocity():
    """Tests that the linear interpolant and velocity target have closed-form endpoints."""
    clean = torch.ones(2, 3, 4, 4) * 0.5
    noise = torch.ones(2, 3, 4, 4) * -0.5
    times = torch.tensor([0.0, 1.0], dtype=torch.float32)
    schedule = flow_matching.FlowMatchingSchedule()

    states = schedule.interpolate(clean, noise, times)
    assert torch.allclose(states[0], noise[0])
    assert torch.allclose(states[1], clean[1])

    target = schedule.target_velocity(clean, noise)
    assert torch.allclose(target, torch.ones_like(clean))
    loss = schedule.loss(target, target)
    assert loss.item() == pytest.approx(0.0)


def test_integrate_velocity_exact_linear_field():
    """Tests that Euler and Heun integration recover exact endpoints for a constant field."""
    noises = torch.randn(2, 3, 4, 4)
    target = torch.randn(2, 3, 4, 4)

    def constant_velocity(state: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """Return a constant velocity field."""
        _ = state, times
        return target

    for solver in ["euler", "heun"]:
        for profile in ["linear", "ease_in_out"]:
            result = flow_matching.integrate_velocity(constant_velocity, noises, 4, solver, profile)
            assert torch.allclose(result, noises + target, atol=1e-6)


def test_flow_matching_schedule_rejects_invalid_configuration():
    """Tests that invalid schedule settings raise an error."""
    with pytest.raises(ValueError):
        flow_matching.FlowMatchingSchedule(time_sampling="bad")
    with pytest.raises(ValueError):
        flow_matching.FlowMatchingSchedule(solver="rk4")
    with pytest.raises(ValueError):
        flow_matching.FlowMatchingSchedule(time_profile="bad")
