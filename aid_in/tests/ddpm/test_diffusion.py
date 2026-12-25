"""Tests for the diffusion schedules and reverse-process helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pytest
import torch

from aid_in.libs.ddpm import diffusion


def test_linear_schedule_range_and_shape():
    """Tests that the linear beta schedule has the requested shape and monotonic values."""
    betas = diffusion.build_linear_beta_schedule(1000, 0.0001, 0.02)
    assert betas.shape == (1000,)
    assert float(betas[0]) == pytest.approx(0.0001)
    assert float(betas[-1]) == pytest.approx(0.02)
    assert torch.all(betas[1:] >= betas[:-1])


def test_cosine_schedule_range_and_shape():
    """Tests that the cosine beta schedule is positive and bounded."""
    betas = diffusion.build_cosine_beta_schedule(1000, 0.008)
    assert betas.shape == (1000,)
    assert torch.all(betas > 0)
    assert torch.all(betas <= 0.999)


def test_sampling_indices_descending_and_unique():
    """Tests that sampling indices are descending, unique, and include both endpoints."""
    indices = diffusion.build_sampling_indices(4, 16)
    assert indices[0] == 15
    assert indices[-1] == 0
    assert len(indices) == len(set(indices))
    assert indices == sorted(indices, reverse=True)


def test_forward_noise_and_clean_estimate_round_trip():
    """Tests that the clean image estimate inverts the forward noising equation."""
    schedule = diffusion.DiffusionSchedule(timestep_count=10, beta_schedule="linear")
    clean_images = torch.rand(2, 3, 4, 4) * 2.0 - 1.0
    noise = torch.randn_like(clean_images)
    timesteps = torch.tensor([0, 9], dtype=torch.long)

    noisy_images = schedule.add_noise(clean_images, noise, timesteps)
    estimated_clean = schedule.estimate_clean_images(noisy_images, noise, timesteps)
    assert estimated_clean.reshape(-1).tolist() == pytest.approx(
        clean_images.reshape(-1).tolist(),
        rel=1e-5,
        abs=1e-6,
    )


def test_last_reverse_step_returns_clean_estimate():
    """Tests that the final reverse step returns the clean image estimate without added noise."""
    schedule = diffusion.DiffusionSchedule(timestep_count=10, beta_schedule="linear")
    noisy_images = torch.randn(2, 3, 4, 4)
    predicted_noise = torch.randn_like(noisy_images)
    timesteps = torch.zeros(2, dtype=torch.long)

    expected = schedule.estimate_clean_images(noisy_images, predicted_noise, timesteps)
    output = schedule.sample_previous(noisy_images, predicted_noise, 0, -1)
    assert output.reshape(-1).tolist() == pytest.approx(expected.reshape(-1).tolist(), rel=1e-5)


def test_reverse_step_clips_estimated_clean_when_requested():
    """Tests that optional clean-image clipping bounds the final reverse step."""
    schedule = diffusion.DiffusionSchedule(timestep_count=10, beta_schedule="linear")
    noisy_images = torch.randn(2, 3, 4, 4) * 4.0
    predicted_noise = torch.zeros_like(noisy_images)
    timesteps = torch.zeros(2, dtype=torch.long)

    estimate = schedule.estimate_clean_images(noisy_images, predicted_noise, timesteps)
    output = schedule.sample_previous(
        noisy_images,
        predicted_noise,
        0,
        -1,
        clip_estimated_clean=True,
    )
    assert float(output.max()) <= 1.0
    assert float(output.min()) >= -1.0
    assert output.reshape(-1).tolist() == pytest.approx(
        torch.clamp(estimate, -1.0, 1.0).reshape(-1).tolist(),
        rel=1e-5,
    )
