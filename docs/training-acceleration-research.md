# Training Acceleration and Memory Capacity Research

This note surveys non-experimental open-source options that increase training capacity beyond the 4 GB
VRAM limit of the target laptop.
It evaluates each option against the GAN, DDPM, DiT, and FM models in this repository.
The downloaded papers are in `.refs/related-works/training-acceleration/`.

# Context

The existing `aggressive_acceleration` option from commit `645d2f6` improves speed for work that already
fits in VRAM.
It enables cuDNN benchmarking, TF32, automatic mixed precision, pinned memory, and persistent data loader workers.
It does not increase the memory capacity of the GPU.
This note looks for options that trade speed for capacity.

The target machine is a laptop with the following hardware and software.

- AMD Ryzen 7 5800U, 8 cores and 16 threads.
- 15.4 GB of visible system RAM.
- NVIDIA GeForce RTX 3050 Laptop GPU with 4095.5 MiB of VRAM.
- NVIDIA driver 621.24.
- Windows 11 build 10.0.26300.10253.
- Python 3.12.13.
- PyTorch 2.14.1+cu130 with CUDA 13.0.

All probes used the default model configurations at 64 by 64 resolution and 3 image channels.
All probes set `aggressive_acceleration` to `true`.
The probes used synthetic standard normal tensors, a fixed random seed of 1234, one warmup step, and three
measured steps.
The activation offloading probe used two measured steps because each step was slow.
Peak memory is the maximum `torch.cuda.max_memory_allocated()` value during the measured steps.
Timings are single-run values and show the approximate cost, not a statistically controlled benchmark.
The raw probe scripts and outputs are in the ignored `.outputs/` directory.
The optimizer offloading probe used a separate run with `torchao` 0.18.0.
The FSDP2 probe used a small standalone model with PyTorch 2.14.1.

# Baseline Memory Profile

The model parameters and optimizer states are small on this hardware.
The activations are much larger than the model state for DDPM, DiT, and FM.

| Model | Parameters (MB) | Optimizer state (MB) | Batch | Peak (MB) | Step time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DDPM | 42.95 | 85.91 | 32 | 2799.94 | 499.1 |
| DDPM | 42.95 | 85.91 | 16 | 1490.90 | 289.1 |
| DiT | 44.79 | 89.58 | 16 | 3268.95 | 381.3 |
| DiT | 44.79 | 89.58 | 32 | 6353.08 | 5546.7 |
| FM | 44.79 | 89.58 | 16 | 3316.62 | 385.4 |
| FM | 44.79 | 89.58 | 32 | 6399.75 | 5717.0 |
| GAN generator | 8.10 | 24.30 | 32 | 652.96 | 281.6 |
| GAN discriminator | 7.97 | 23.92 | 32 | 286.35 | 99.6 |

Observations:

- The DDPM activations use about 2600 MB at batch size 32.
- The DiT and FM activations use about 3070 MB at batch size 16 and about 6150 MB at batch size 32.
- The Adam and AdamW states use only about 86 to 90 MB for the three denoisers.
- The GAN fits at batch size 32 with less than 700 MB of peak memory.
- The GPU reports 4096 MiB of total VRAM and 3962 MiB of free VRAM at probe start.

The default DDPM batch size of 32 fits with limited headroom.
The default DiT and FM batch size of 32 does not fit in physical VRAM.
On Windows, the display driver can spill an overcommitted allocation into shared system memory.
The batch size 32 rows for DiT and FM exceeded 6.3 GB of allocated GPU memory, so they ran through that spill path.
They took about 5.5 seconds per step instead of about 0.38 seconds for the resident batch size 16.
An earlier probe run raised `torch.OutOfMemoryError` for DiT at batch size 32.
Do not treat a successful step on Windows as proof that the workload fits in VRAM.

# Options Evaluated

## Activation Checkpointing

Activation checkpointing drops selected forward activations and recomputes them during backward.
PyTorch provides it in `torch.utils.checkpoint` with the non-reentrant mode `use_reentrant=False`.
The method is native to PyTorch, needs no new dependency, and works on Windows.
The paper by Chen et al. (2016) introduced the sublinear memory formulation.

The probe wrapped each DDPM downsampling and upsampling stage and each DiT and FM decoder block.
The DiT and FM blocks need a tuple snapshot of the growing `sources` list before the checkpoint call.
Without that snapshot, recomputation sees a longer list and raises `CheckpointError`.

| Model | Setting | Peak (MB) | Step time (ms) |
| --- | --- | ---: | ---: |
| DDPM | Checkpoint, batch 32 | 1484.23 | 651.5 |
| DDPM | Checkpoint, batch 64 | 2806.40 | 1210.8 |
| DiT | Checkpoint, batch 16 | 1296.75 | 473.0 |
| DiT | Checkpoint, batch 24 | 1867.02 | 675.3 |
| DiT | Checkpoint, batch 32 | 2429.91 | 1245.1 |
| FM | Checkpoint, batch 16 | 1342.29 | 477.2 |
| FM | Checkpoint, batch 24 | 1914.12 | 683.6 |
| FM | Checkpoint, batch 32 | 2477.70 | 1355.3 |

Results:

- DDPM batch size 32 drops from 2800 MB to 1484 MB with about 31% more step time.
- DDPM batch size 64 fits at 2806 MB and 1.21 seconds per step with checkpointing.
- The baseline DDPM batch size 64 used 5407 MB and 9.49 seconds per step through shared-memory spill in an
  earlier probe.
- DiT and FM batch size 32 fit at about 2.4 to 2.5 GB instead of more than 6.3 GB.
- The saved memory is almost entirely activation memory.
- The weights, optimizer states, gradients, and training objective stay unchanged.
- Checkpointing does not change the BatchNorm batch statistics because each batch is still processed whole.

Activation checkpointing is the best general capacity option for this repository.
The main cost is one extra forward pass through the checkpointed regions.

## Gradient Accumulation

Gradient accumulation splits one effective batch into smaller micro-batches before one optimizer step.
It needs no new dependency and works on Windows.
It reduces activation memory in proportion to the micro-batch size.
It does not change the forward computation for models without batch-dependent normalization.

The probe used four micro-batches of 8 to form an effective batch of 32.

| Model | Setting | Peak (MB) | Step time (ms) |
| --- | --- | ---: | ---: |
| DDPM | Four micro-batches of 8 | 878.87 | 639.1 |
| DiT | Four micro-batches of 8 | 1791.76 | 757.8 |
| FM | Four micro-batches of 8 | 1842.49 | 762.8 |

Results:

- DiT and FM reach effective batch size 32 with less memory and less time than activation checkpointing at
  batch size 32.
- The DiT and FM results are mathematically equivalent to a single batch of 32 because both models use
  layer normalization and no batch-dependent normalization.
- DDPM uses `BatchNorm2d`, so micro-batches change the normalization statistics and the running statistics.
- GAN residual blocks also use `BatchNorm2d`, so accumulation changes the batch statistics there as well.
- Gradient accumulation works with activation checkpointing when a micro-batch still does not fit.
- For an uneven final micro-batch, each micro-batch loss must be scaled by its sample count.
- The optimizer step and the flow matching EMA update must run once per effective batch.

Gradient accumulation is the best first option for DiT and FM at the default batch size.
Activation checkpointing is the safer first option for DDPM while the default BatchNorm design remains.

## Activation Offloading

Activation offloading moves saved forward tensors to CPU memory and copies them back during backward.
PyTorch exposes the needed hook through `torch.autograd.graph.saved_tensors_hooks`.
The torchtune project provides a streaming implementation with a communication stream and memory thresholds.
The torchtune documentation recommends using activation offloading together with activation checkpointing.

The probe used a simple unpinned CPU copy of every saved CUDA tensor of at least 1 MB.
A pinned-memory version failed on this machine with `CUDA_ERROR_OUT_OF_MEMORY` from `cuMemHostAlloc`.

| Model | Setting | Peak (MB) | Step time (ms) |
| --- | --- | ---: | ---: |
| DDPM | Offload saved tensors, batch 32 | 799.21 | 2101.5 |
| DiT | Offload saved tensors, batch 32 | 913.05 | 7225.6 |

Results:

- Activation offloading gives the lowest memory in the probe set for DDPM and DiT.
- It is about 4.2 times slower than the baseline for DDPM and about 5.8 times slower than checkpointing
  for DiT at batch size 32.
- The simple hook implementation moves many tensors and breaks compute and transfer overlap.
- The torchtune streaming implementation is framework-specific and needs adaptation and validation on Windows.
- Pinned host allocation was not reliable on this Windows laptop.

Activation offloading is a last-resort option for capacity when checkpointing and gradient accumulation with a
micro-batch of one cannot fit.
It should use a streaming implementation with an unpinned fallback and should be combined with checkpointing.

## Optimizer State Offloading

Optimizer state offloading keeps parameters on the GPU and moves gradients and optimizer state to CPU memory.
The optimizer step runs on the CPU.
The main open-source options are DeepSpeed ZeRO-Offload, PyTorch FSDP2 with `CPUOffloadPolicy`, and the
`CPUOffloadOptimizer` from torchao.

The torchao probe wrapped the existing DDPM and DiT optimizers without changing the model.

| Model | Setting | Peak (MB) | Step time (ms) |
| --- | --- | ---: | ---: |
| DDPM | Offload optimizer state, batch 32 | 2710.24 | 528.4 |
| DDPM | Offload optimizer state and gradients, batch 32 | 2709.18 | 573.3 |
| DiT | Offload optimizer state, batch 8 | 1659.38 | 216.0 |
| DiT | Offload optimizer state and gradients, batch 8 | 1656.71 | 219.8 |

Results:

- Optimizer state offloading saves about 90 MB of peak memory for the current models.
- That saving is about 3% of the 4 GB VRAM budget.
- The activations still dominate the peak memory.
- The CPU optimizer step and the host transfers add latency for a small capacity gain.

The FSDP2 probe used a standalone 4-layer linear model with about 4 million parameters.
It ran through a Gloo process group on native Windows with PyTorch 2.14.1.

| FSDP2 setting | Persistent (MB) | Peak (MB) | Step time (ms) |
| --- | ---: | ---: | ---: |
| No offload | 400.42 | 496.46 | 15.1 |
| CPU offload | 16.28 | 160.82 | 173.7 |

Results:

- FSDP2 `CPUOffloadPolicy` worked on this Windows machine with Gloo in the standalone probe.
- It moved the parameters and optimizer state to CPU memory and cut peak memory by about 68%.
- It was about 11.5 times slower for that small model.
- PyTorch still labels Windows distributed support as a prototype, and NCCL is not available on Windows.
- FSDP2 changes parameters into distributed tensor objects and complicates checkpoint, EMA, and export handling.
- FSDP2 does not offload activations, so it cannot fix the DiT or FM batch size 32 spill by itself.

DeepSpeed ZeRO-Offload is the most mature and widely tested optimizer offloading system.
The official DeepSpeed Windows blog reports native single-GPU training and CPU offloading since version 0.14.5,
and it used a 4 GB RTX A2000 laptop for validation.
In this session, `uv pip install deepspeed==0.20.4` tried to build from source and stopped at
`MissingCUDAException: CUDA_HOME does not exist`.
The official README requires Visual C++ build tools, CUDA tools, and `build_win.bat` for that path.
DeepSpeed also needs a different backward and optimizer-step contract and a different checkpoint format.
Its capacity gain on this repository is limited to the same 86 to 90 MB of optimizer state.

Optimizer state offloading is not recommended as the first capacity fix for this repository.
It becomes useful when model parameters and optimizer state grow much larger than the activation working set.

## Reduced-Precision Optimizer States

bitsandbytes block-wise 8-bit optimizers store Adam state at about 2.3 bytes per parameter instead of 8 bytes.
Dettmers et al. (2021) show near parity with 32-bit optimizers on several workloads.
The current bitsandbytes installation guide lists official Windows x86-64 wheels and support for compute
capability 6.0 and later, which includes the RTX 3050 at compute capability 8.6.

For the current models, an 8-bit Adam state would save about 65 MB per denoiser.
That is again small compared with 1.3 to 6.1 GB of activation memory.
The optimizer state format, the quantization stability, and the checkpoint compatibility need validation for
every model and optimizer hyperparameter.
This option is not tested on this laptop in this session.

Adafactor (Shazeer and Stern, 2018) uses a factored second moment and drops momentum.
It reduces optimizer state to a sublinear size and is available in Hugging Face Transformers.
It changes the optimization dynamics and is not a drop-in replacement for the configured Adam settings.
LOMO and AdaLomo fuse the backward pass with the parameter update and remove most gradient memory.
They are designed for full-parameter language model tuning, use backward hooks, and have different optimizer
semantics from Adam.
Neither option is recommended for the current GAN, DDPM, DiT, and FM training loops without a separate
convergence study.

## Parameter and Disk Offloading

Parameter offloading and NVMe offloading target models whose weights themselves exceed VRAM.
ZeRO-Infinity (Rajbhandari et al., 2021) and ColossalAI Gemini are examples of that class of systems.
The current models have about 43 to 45 MB of parameters and about 8 MB for each GAN network.
Parameter and NVMe offloading would add dependency, platform, and integration cost without a capacity benefit.
They can become relevant if the repository later supports models with hundreds of millions of parameters.

# Recommendation for This Repository

Use the following order for the target laptop.

1. Add gradient accumulation for DiT and FM.
   A micro-batch size of 8 and an effective batch size of 32 gives the best measured time and memory trade-off.
   Make the micro-batch size and the accumulation step count configuration items.
2. Add non-reentrant activation checkpointing for DDPM, DiT, and FM as a training option.
   Use it by default for DiT and FM when the memory budget is tight, and use it for DDPM to preserve the
   configured batch size and BatchNorm statistics.
   Enable it through a training configuration item and keep the exported model path free of checkpoint calls.
3. Keep the current GAN configuration on the full GPU.
   Enable checkpointing only when the GAN batch size or feature width grows.
4. Do not add DeepSpeed, FSDP2, or torchao to the default dependency set for these small models.
   Revisit optimizer state offloading when optimizer memory becomes the largest term.
5. Use activation offloading only as a final fallback with a streaming implementation and a pinned-memory
   fallback.
   Combine it with activation checkpointing and test it on Windows before enabling it by default.
6. Consider 8-bit optimizer states or Adafactor only after the model size grows enough for the optimizer state
   to exceed roughly 1 GB.

# Integration Notes

- Use `use_reentrant=False` for every checkpoint call.
- Pass a tuple snapshot of `sources` into a checkpointed DiT or FM decoder block.
- Wrap at stage or block boundaries, not at individual small operators.
- Guard the checkpoint path with `self.training` and `not torch.jit.is_scripting()` so TorchScript and ONNX
  export remain unchanged.
- Keep parameter names and state dictionary keys unchanged.
  A wrapper module that adds a prefix would break existing checkpoints.
- Keep the checkpoint path stateless apart from existing modules.
- Call the optimizer step once per effective batch, not once per micro-batch.
- Update the flow matching EMA once per optimizer step.
- Scale the loss by the sample count when the final micro-batch is smaller than the other micro-batches.
- Record the activation checkpointing and gradient accumulation settings in logs and checkpoints.
- Treat a peak allocation above physical VRAM as a failed fit on Windows, even when the step completes.
- Use the existing `aggressive_acceleration=false` mode and the test suite to check deterministic and export
  behavior after the change.

# Proposed Configuration Items

These names are suggestions for the next implementation step.

- `training.activation_checkpointing`: Boolean switch for all trainable model types.
- `training.micro_batch_size`: Number of images per forward and backward pass.
- `training.gradient_accumulation_steps`: Number of micro-batches per optimizer step.
- `training.activation_offloading`: Reserved Boolean switch for the last-resort fallback.

The effective batch size should equal `micro_batch_size` times `gradient_accumulation_steps`.
The initial defaults can keep the current effective batch size of 32.

# Source Corpus

The following papers were downloaded from arXiv and checked for the PDF header.

- Chen, Xu, Zhang, and Guestrin (2016). Training Deep Nets with Sublinear Memory Cost.
  arXiv:1604.06174.
  Local file: `2016_Chen-Etal_training-deep-nets-sublinear-memory.pdf`.
- Shazeer and Stern (2018). Adafactor: Adaptive Learning Rates with Sublinear Memory Cost.
  arXiv:1804.04235.
  Local file: `2018_Shazeer-Stern_adafactor.pdf`.
- Rajbhandari, Rasley, Ruwase, and He (2020). ZeRO: Memory Optimizations Toward Training Trillion
  Parameter Models.
  arXiv:1910.02054.
  Local file: `2020_Rajbhandari-Etal_zero.pdf`.
- Ren, Rajbhandari, Aminabadi, Ruwase, Yang, Zhang, Li, and He (2021). ZeRO-Offload: Democratizing
  Billion-Scale Model Training.
  arXiv:2101.06840.
  Local file: `2021_Ren-Etal_zero-offload.pdf`.
- Rajbhandari, Ruwase, Rasley, Smith, and He (2021). ZeRO-Infinity: Breaking the GPU Memory Wall for
  Extreme Scale Deep Learning.
  arXiv:2104.07857.
  Local file: `2021_Rajbhandari-Etal_zero-infinity.pdf`.
- Dettmers, Lewis, Shleifer, and Zettlemoyer (2021). 8-bit Optimizers via Block-wise Quantization.
  arXiv:2110.02861.
  Local file: `2021_Dettmers-Etal_8-bit-optimizers.pdf`.
- Zhao et al. (2023). PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel.
  arXiv:2304.11277.
  Local file: `2023_Zhao-Etal_fsdp.pdf`.
- Lv, Yang, Liu, Guo, and Qiu (2023). Full Parameter Fine-Tuning for Large Language Models with Limited
  Resources.
  arXiv:2306.09782.
  Local file: `2023_Lv-Etal_lomo.pdf`.
- Lv, Yan, Guo, Lv, and Qiu (2023). AdaLomo: Low-memory Optimization with Adaptive Learning Rate.
  arXiv:2310.10195.
  Local file: `2023_Lv-Etal_adalomo.pdf`.

The following official documentation pages were consulted for platform support and implementation details.

- PyTorch activation checkpointing: https://docs.pytorch.org/docs/stable/checkpoint.html
- PyTorch saved tensor hooks tutorial:
  https://docs.pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html
- PyTorch FSDP2 CPU offload policy:
  https://docs.pytorch.org/docs/stable/distributed/fsdp.fully_shard.html
- DeepSpeed Windows support:
  https://github.com/deepspeedai/DeepSpeed/blob/master/blogs/windows/08-2024/README.md
- DeepSpeed Windows installation notes: https://github.com/deepspeedai/DeepSpeed
- torchao optimizer CPU offload:
  https://github.com/pytorch/ao/blob/main/torchao/optim/README.md
- torchtune memory optimization overview:
  https://meta-pytorch.org/torchtune/stable/tutorials/memory_optimizations.html
- torchtune activation offloading source:
  https://github.com/meta-pytorch/torchtune/blob/main/torchtune/training/_activation_offloading.py
- bitsandbytes installation and platform support:
  https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/docs/source/installation.mdx
