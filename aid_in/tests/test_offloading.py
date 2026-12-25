"""Tests for training memory planning and lazy activation offloading."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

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
