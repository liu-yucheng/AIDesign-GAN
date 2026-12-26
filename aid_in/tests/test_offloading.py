"""Tests for training memory planning and lazy activation offloading."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import json
import pathlib

import pytest
import torch

from aid_in.libs import offloading
from aid_in.libs.ddpm import configs as ddpm_configs
from aid_in.libs.dit import configs as dit_configs
from aid_in.libs.fm import configs as fm_configs
from aid_in.libs.gan import configs as gan_configs

MIB = 1024 * 1024


def _capacity(gpu_mib: int, cpu_mib: int = 8192, disk_mib: int = 65536) -> offloading.MemoryCapacity:
    """Build an injected memory capacity for planner tests."""
    result = offloading.MemoryCapacity(
        gpu_total_bytes=gpu_mib * MIB,
        gpu_free_bytes=gpu_mib * MIB,
        cpu_total_bytes=cpu_mib * MIB,
        cpu_available_bytes=cpu_mib * MIB,
        disk_total_bytes=disk_mib * MIB,
        disk_free_bytes=disk_mib * MIB,
    )
    return result


def test_verify_offload_mode_and_architecture() -> None:
    """Tests that offloading mode and architecture names are verified."""
    for mode in ("auto", "gpu", "cpu", "ssd"):
        assert offloading.verify_offload_mode(f" {mode.upper()} ") == mode
    with pytest.raises(ValueError):
        offloading.verify_offload_mode("nvme")
    assert offloading.verify_architecture("DiT") == "dit"
    with pytest.raises(ValueError):
        offloading.verify_architecture("unknown")


def test_default_configs_define_offload_mode() -> None:
    """Tests that all default configs define and verify the automatic offload mode."""
    for config_class in (
        ddpm_configs.CoordsConfig,
        dit_configs.CoordsConfig,
        fm_configs.CoordsConfig,
        gan_configs.CoordsConfig,
    ):
        config = config_class.load_default()
        assert config["training"]["offload_mode"] == "auto"
        del config["training"]["offload_mode"]
        verified = config_class.verify(config)
        assert verified["training"]["offload_mode"] == offloading.DEFAULT_OFFLOAD_MODE
        verified["training"]["offload_mode"] = "invalid"
        with pytest.raises(ValueError):
            config_class.verify(verified)


def test_direct_gpu_plan_does_not_offload() -> None:
    """Tests that a workload that fits well stays fully on the GPU."""
    model = torch.nn.Linear(1, 1)
    plan = offloading.build_training_memory_plan(
        architecture="dit",
        batch_size=8,
        device=torch.device("cuda:0"),
        configurations={"image_resolution": 64, "patch_size": 4, "hidden_size": 256},
        models=[model],
        capacity=_capacity(4096),
    )
    assert plan.offload_storage == "none"
    assert not plan.uses_offloading
    assert not plan.activation_checkpointing
    assert plan.micro_batch_size == 8
    assert plan.gradient_accumulation_steps == 1
    assert plan.reason == "direct_gpu_fit"


def test_tight_gpu_uses_gradient_accumulation_before_offloading() -> None:
    """Tests that DiT uses GPU-resident gradient accumulation before any offloading."""
    model = torch.nn.Linear(1, 1)
    plan = offloading.build_training_memory_plan(
        architecture="dit",
        batch_size=32,
        device=torch.device("cuda:0"),
        configurations={"image_resolution": 64, "patch_size": 4, "hidden_size": 256},
        models=[model],
        capacity=_capacity(4096),
    )
    assert plan.offload_storage == "none"
    assert not plan.uses_offloading
    assert not plan.activation_checkpointing
    assert 0 < plan.micro_batch_size < 32
    assert plan.gradient_accumulation_steps == 2
    assert plan.estimated_gpu_bytes <= plan.gpu_budget_bytes


def test_ddpm_uses_checkpointing_before_micro_batching() -> None:
    """Tests that DDPM keeps the full batch and uses activation checkpointing first."""
    model = torch.nn.Linear(1, 1)
    plan = offloading.build_training_memory_plan(
        architecture="ddpm",
        batch_size=32,
        device=torch.device("cuda:0"),
        configurations={"image_resolution": 64, "feature_map_count": 64, "channel_multipliers": [1, 2, 2, 4]},
        models=[model],
        capacity=_capacity(2353),
    )
    assert plan.offload_storage == "none"
    assert plan.activation_checkpointing
    assert plan.micro_batch_size == 32
    assert plan.gradient_accumulation_steps == 1
    assert plan.estimated_gpu_bytes <= plan.gpu_budget_bytes


def test_cpu_plan_selected_when_gpu_only_plans_do_not_fit() -> None:
    """Tests that activation offloading moves to CPU before SSD."""
    model = torch.nn.Linear(1, 1)
    plan = offloading.build_training_memory_plan(
        architecture="dit",
        batch_size=32,
        device=torch.device("cuda:0"),
        configurations={"image_resolution": 64, "patch_size": 4, "hidden_size": 256},
        models=[model],
        capacity=_capacity(140, cpu_mib=4096),
    )
    assert plan.offload_storage == "cpu"
    assert plan.uses_offloading
    assert not plan.activation_checkpointing
    assert plan.micro_batch_size == 1
    assert plan.gradient_accumulation_steps == 32
    assert plan.estimated_gpu_bytes <= plan.gpu_budget_bytes
    assert plan.estimated_cpu_bytes <= plan.cpu_budget_bytes
    assert plan.estimated_disk_bytes == 0


def test_ssd_plan_selected_when_cpu_memory_is_insufficient() -> None:
    """Tests that SSD activation offloading is selected only when CPU memory is insufficient."""
    model = torch.nn.Linear(1, 1)
    plan = offloading.build_training_memory_plan(
        architecture="dit",
        batch_size=32,
        device=torch.device("cuda:0"),
        configurations={"image_resolution": 64, "patch_size": 4, "hidden_size": 256},
        models=[model],
        capacity=_capacity(140, cpu_mib=200, disk_mib=4096),
    )
    assert plan.offload_storage == "ssd"
    assert plan.uses_offloading
    assert plan.estimated_gpu_bytes <= plan.gpu_budget_bytes
    assert plan.estimated_cpu_bytes <= plan.cpu_budget_bytes
    assert plan.estimated_disk_bytes <= plan.disk_budget_bytes
    assert plan.estimated_disk_bytes > 0


def test_mode_gpu_fails_instead_of_offloading() -> None:
    """Tests that GPU-only mode fails with a clear error rather than offloading."""
    model = torch.nn.Linear(1, 1)
    with pytest.raises(RuntimeError, match="Training memory plan failed"):
        offloading.build_training_memory_plan(
            architecture="dit",
            batch_size=32,
            device=torch.device("cuda:0"),
            configurations={"image_resolution": 64, "patch_size": 4, "hidden_size": 256},
            models=[model],
            mode="gpu",
            capacity=_capacity(140, cpu_mib=4096),
        )


def test_mode_cpu_fails_instead_of_using_ssd() -> None:
    """Tests that CPU mode fails when CPU memory is insufficient even with free SSD space."""
    model = torch.nn.Linear(1, 1)
    with pytest.raises(RuntimeError, match="Training memory plan failed"):
        offloading.build_training_memory_plan(
            architecture="dit",
            batch_size=32,
            device=torch.device("cuda:0"),
            configurations={"image_resolution": 64, "patch_size": 4, "hidden_size": 256},
            models=[model],
            mode="cpu",
            capacity=_capacity(140, cpu_mib=200, disk_mib=4096),
        )


def test_cpu_device_plan_does_not_offload() -> None:
    """Tests that a CPU training device does not activate an offloading tier."""
    plan = offloading.build_training_memory_plan(
        architecture="ddpm",
        batch_size=32,
        device=torch.device("cpu"),
        configurations={"image_resolution": 64, "feature_map_count": 64, "channel_multipliers": [1, 2, 2, 4]},
        models=[torch.nn.Linear(1, 1)],
        mode="cpu",
    )
    assert plan.offload_storage == "none"
    assert plan.reason == "no_cuda_device"
    assert "Offload plan:" in offloading.format_memory_plan(plan)


def test_optional_dependency_lookup_is_safe_when_missing() -> None:
    """Tests that an absent optional dependency returns None instead of failing."""
    assert offloading.find_optional_dependency("aid_in_missing_optional_dependency") is None


def test_training_forecast_format_and_report(tmp_path: pathlib.Path) -> None:
    """Tests that the pre-training forecast includes memory, mode, time, and JSON report data."""
    plan = offloading.MemoryPlan(
        architecture="ddpm",
        requested_mode="auto",
        device_type="cuda",
        offload_storage="cpu",
        activation_checkpointing=True,
        micro_batch_size=8,
        gradient_accumulation_steps=4,
        batch_size=32,
        estimated_gpu_bytes=800 * MIB,
        estimated_cpu_bytes=512 * MIB,
        estimated_disk_bytes=0,
        gpu_budget_bytes=1000 * MIB,
        cpu_budget_bytes=1024 * MIB,
        disk_budget_bytes=2048 * MIB,
        gpu_total_bytes=2048 * MIB,
        gpu_available_bytes=1200 * MIB,
        cpu_total_bytes=8192 * MIB,
        cpu_available_bytes=2048 * MIB,
        disk_total_bytes=8192 * MIB,
        disk_free_bytes=4096 * MIB,
        reason="cpu_activation_offload_activation_checkpointing_gradient_accumulation",
    )
    time_estimate = offloading.TrainingTimeEstimate(
        estimated_seconds=125.5,
        micro_step_seconds=0.2,
        optimizer_step_seconds=0.8,
        optimizer_step_count=100,
        accumulation_steps=4,
        source="micro_batch_probe",
        message="test",
    )
    text = offloading.format_training_forecast(plan, time_estimate)
    assert "Offloading mode: auto" in text
    assert "Selected activation storage: cpu" in text
    assert "Estimated peak GPU memory usage:" in text
    assert "Estimated peak CPU offload memory usage:" in text
    assert "Estimated peak SSD offload storage usage:" in text
    assert "Estimated training time: 2 m 05.5 s" in text
    assert offloading.format_duration(3661.25) == "1 h 01 m 01.2 s"

    location = tmp_path / "training_plan.json"
    saved = offloading.save_training_forecast(location, plan, time_estimate)
    assert saved == str(location)
    report = json.loads(location.read_text(encoding="utf-8"))
    assert report["offloading_mode"] == "auto"
    assert report["offload_storage"] == "cpu"
    assert report["estimated_peak_gpu_bytes"] == 800 * MIB
    assert report["estimated_peak_cpu_bytes"] == 512 * MIB
    assert report["estimated_training_seconds"] == pytest.approx(125.5)
    assert report["estimated_training_time"] == "2 m 05.5 s"


def test_training_time_estimate_unavailable_without_modelers() -> None:
    """Tests that a missing modeler gives an explicit unavailable estimate."""
    estimate = offloading.estimate_training_time(
        architecture="ddpm",
        plan=None,
        modelers=[],
        batch_size=32,
        image_channel_count=3,
        image_resolution=16,
        training_batch_count=2,
    )
    assert estimate.estimated_seconds is None
    assert estimate.source == "unavailable"
    assert "not available" in offloading.format_training_forecast(None, estimate)


def test_training_time_probe_restores_model_and_rng() -> None:
    """Tests that the timing probe estimates time and restores model and RNG state."""
    from aid_in.libs.ddpm import defaults, modelers

    model_path = pathlib.Path(defaults.default_test_data_path) / "test_model"
    modelers_config = ddpm_configs.ModelersConfig.verify(ddpm_configs.ModelersConfig.load_from_path(model_path))
    denoiser_config = modelers_config["denoiser"]
    modeler = modelers.DenoiserModeler(
        model_path,
        denoiser_config,
        torch.device("cpu"),
        0,
        train=True,
    )
    plan = offloading.build_training_memory_plan(
        architecture="ddpm",
        batch_size=32,
        device=torch.device("cpu"),
        configurations=denoiser_config,
        models=[modeler.model],
        mode="auto",
    )
    modeler.apply_offloading_plan(plan)
    state_before = {key: value.detach().clone() for key, value in modeler.model.state_dict().items()}
    torch_state_before = torch.get_rng_state().clone()
    estimate = offloading.estimate_training_time(
        architecture="ddpm",
        plan=plan,
        modelers=[modeler],
        batch_size=32,
        image_channel_count=3,
        image_resolution=16,
        training_batch_count=2,
        iter_count=1,
        epoch_count=1,
    )
    assert estimate.source == "micro_batch_probe"
    assert estimate.estimated_seconds is not None
    assert estimate.estimated_seconds > 0
    assert estimate.optimizer_step_count == 2
    assert torch.equal(torch.get_rng_state(), torch_state_before)
    assert len(modeler.optim.state) == 0
    for key, value_before in state_before.items():
        assert torch.equal(modeler.model.state_dict()[key], value_before)


@pytest.mark.parametrize("storage", ["cpu", "ssd"])
def test_activation_offload_context_restores_gradients(storage: str, tmp_path: pathlib.Path) -> None:
    """Tests that CPU and SSD saved-tensor offloading restores gradients and cleans SSD files."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to test activation offloading hooks")

    torch.manual_seed(11)
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 32),
    ).cuda()
    inputs = torch.randn(8, 64, device="cuda", requires_grad=True)
    context = offloading.ActivationOffloadContext(
        storage=storage,
        directory=tmp_path,
        threshold_bytes=1,
        pin_memory=False,
    )
    with context:
        loss = model(inputs).square().mean()
        loss.backward()

    assert context.offloaded_bytes > 0
    assert context.peak_offloaded_bytes > 0
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    if storage == "ssd":
        assert list(tmp_path.glob("aid-in-offload-*")) == []
