"""Tests for the diffusion schedules and reverse-process helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pytest
import torch

from aid_in.libs.dit import diffusion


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
    assert estimated_clean.reshape(-1).tolist() == pytest.approx(clean_images.reshape(-1).tolist(), rel=1e-5)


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


def test_truncated_log_logistic_samples_stay_in_sigma_range():
    """Tests that MDT noise level sampling stays within the configured sigma range."""
    sigmas = diffusion.sample_truncated_log_logistic(1024, 0.001, 80.0, 0.0, 1.0)
    assert sigmas.shape == (1024,)
    assert torch.all(sigmas >= 0.001)
    assert torch.all(sigmas <= 80.0)


def test_exponential_sigma_schedule_descends_to_zero():
    """Tests that the MDT exponential sigma schedule descends to zero."""
    schedule = diffusion.build_exponential_sigma_schedule(10, 0.001, 80.0)
    assert len(schedule) == 11
    assert schedule[0] == pytest.approx(80.0)
    assert schedule[-2] == pytest.approx(0.001)
    assert schedule[-1] == 0.0
    assert schedule == sorted(schedule, reverse=True)


def test_mdt_continuous_diffusion_preconditioning_and_ddim_step():
    """Tests that the MDT continuous diffusion helper adds noise, weights loss, and steps to clean."""
    helper = diffusion.MDTContinuousDiffusion(sigma_min=0.001, sigma_max=80.0, sigma_data=0.5)
    clean_images = torch.rand(2, 3, 4, 4)
    noise = torch.randn_like(clean_images)
    sigmas = torch.tensor([0.5, 2.0])
    noisy_images = helper.add_noise(clean_images, noise, sigmas)
    expected_noisy = clean_images + sigmas.reshape(-1, 1, 1, 1) * noise
    assert noisy_images.reshape(-1).tolist() == pytest.approx(expected_noisy.reshape(-1).tolist())

    weights = helper.loss_weight(sigmas)
    expected_weights = (sigmas * sigmas + 0.25) / (sigmas * sigmas * 0.25)
    assert weights.reshape(-1).tolist() == pytest.approx(expected_weights.reshape(-1).tolist())

    predicted_clean = torch.randn_like(noisy_images)
    final = helper.sample_previous(noisy_images, predicted_clean, 0.5, 0.0)
    assert final.reshape(-1).tolist() == pytest.approx(predicted_clean.reshape(-1).tolist())

    middle = helper.sample_previous(noisy_images, predicted_clean, 2.0, 1.0)
    expected_middle = predicted_clean + 0.5 * (noisy_images - predicted_clean)
    assert middle.reshape(-1).tolist() == pytest.approx(expected_middle.reshape(-1).tolist())
