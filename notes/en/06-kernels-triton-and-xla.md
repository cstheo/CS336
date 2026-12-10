# Kernels, Triton, and Profiling

**CS336 Spring 2026 · Part II (Systems & Parallelism)** · [中文版](../zh/06-kernels-triton-and-xla.md)  
[Recording: Lecture 6](https://www.youtube.com/watch?v=xnDHaNUvHBg) · [Lecture script](../../lectures/lecture_06.py) · [Assignment 2: Systems](../../asst2/README.md)

Review first: [GPUs, TPUs, and hardware performance](05-gpus-and-tpus.md).

> **Main idea:** Writing fast GPU code requires measuring asynchronously executed kernels properly (`torch.cuda.Event` + profiler traces) and programming at the **thread-block / SRAM-tile level** in Triton so multi-op chains collapse into single HBM reads and writes.

## Accelerator specs and SM hardware physics

Moving down the GPU memory hierarchy drops aggregate bandwidth by **$\sim 56\times$** on B200 (and $>50\times$ on H100/A100):

| Hardware spec | NVIDIA A100 | NVIDIA H100 | NVIDIA B200 (`sm100`) |
| --- | --- | --- | --- |
| **Streaming Multiprocessors (SMs)** | 108 | 132 | 148 |
| **Registers / SM · L1+Shared / SM** | 256 KB · 192 KB | 256 KB · 256 KB | 256 KB · 256 KB (+ TMEM) |
| **L2 Cache · HBM Capacity** | 40 MB · 80 GB | 50 MB · 80 GB | 96–126 MB · 192 GB |
| **Bandwidth (Regs / SRAM / L2 / HBM)** | 116 / 19 / 5–8 / **2 TB/s** | 401 / 33 / 12 / **3.35 TB/s** | 447 / 40 / 17 / **8 TB/s** |

Four hardware interactions govern actual kernel throughput:
- **Warp occupancy:** Each SM holds $65{,}536$ registers and up to $64$ warps. With $128$ threads/block and $160$ regs/thread, $\lfloor 65536 / (128\times 160)\rfloor = 3$ blocks ($12/64 = 18.75\%$ occupancy). Low occupancy is acceptable if **thread coarsening** (each thread processing e.g. 8 elements) hides latency.
- **Shared-memory bank conflicts:** SRAM has 32 four-byte banks; 32 warp threads hitting the same bank serialize $32\times$—fixed via XOR **swizzling** (`row ^ col`).
- **HBM coalescing:** 32 contiguous 4-byte loads merge into one **128-byte** transaction.
- **Wave quantization:** Launching 160 blocks on B200's 148 SMs runs 148 in Wave 1 and leaves 136 SMs idle during Wave 2.

## Rigorous GPU benchmarking and profiling

CUDA kernel launches are **asynchronous** relative to Python CPU execution. Accurate timing demands: (1) warmup iterations (to exclude JIT/allocator/clock ramp-up), (2) `torch.cuda.synchronize()` or `torch.cuda.Event(enable_timing=True)`, and (3) `torch.profiler` / NVIDIA Nsight inspection. Profiler traces reveal exact kernel dispatch—e.g. `cutlass3x_sm100_simt_sgemm_..._64x64x16` exposes Blackwell architecture (`sm100`), precision, and tile shape—showing why small dimension changes can jump to slower fallback kernels.

![Left: unfused 5-kernel PyTorch softmax (~8MN HBM elements) vs. single-kernel fused Triton softmax (2MN). Right: HBM reads and writes across naive vs. fused softmax and GELU.](../figures/06-triton-fusion-kernels.png)

*Original illustration.*

## Four canonical Triton kernel patterns

Triton lifts GPU programming from individual CUDA threads to **blocks (tiles in SRAM)**, automatically compiling block operations to PTX with coalescing and thread coarsening.

$$
\boxed{
\text{Softmax HBM traffic ($M\times N$):}\quad
\underbrace{(5MN+M)\text{ R} + (3MN+2M)\text{ W} \approx 8MN}_{\text{naive PyTorch (5 kernels)}}
\;\longrightarrow\;
\underbrace{MN\text{ R} + MN\text{ W} = 2MN}_{\text{fused Triton (4}\times\text{ reduction)}}
}
$$

| Pattern | Lecture kernel | Launch grid | Core Triton mechanics |
| --- | --- | --- | --- |
| **1. 1D Elementwise** | `triton_gelu_kernel` | `(cdiv(N, 1024),)` | Contiguous 1D offsets + boundary `mask`; matches `torch.compile` |
| **2. Single-block row reduction** | `triton_softmax_kernel` | `(M,)` | `BLOCK_SIZE = next_power_of_2(N)` fits full row in SRAM; `other=-inf`; $4\times$ less HBM traffic |
| **3. Tiled row reduction** | `row_sum_kernel` | `(M,)` | Handles $N > \text{BLOCK\_SIZE}$ by looping tiles into FP32 `acc`, then `tl.sum(acc)` |
| **4. 2D Tiled GEMM + epilogue** | `matmul_relu_kernel` | `(cdiv(M,64), cdiv(N,64))` | 2D strided pointers (`row*stride_r + col*stride_c`), `K`-loop `tl.dot` into FP32 `acc`, fuse `ReLU` before `tl.store` |

## Core insights

- **Triton's sweet spot is SRAM orchestration + epilogue fusion:** Letting Triton emit PTX for thread-level scheduling/coarsening while you control HBM$\leftrightarrow$SRAM tile lifetimes captures near-CUDA speeds in ~30 lines of Python.
- **`torch.compile` handles pointwise chains for free:** For pure elementwise pipelines like GELU, `torch.compile` emits fused Triton kernels matching hand-written implementations—save hand-written Triton for custom tiled reductions and fused attention (FlashAttention-2 in Assignment 2).
- **Never trust wall-clock Python timers on GPU:** Without warmup and `torch.cuda.synchronize()`, you time CPU kernel-enqueue latency (~microseconds) instead of actual GPU execution.
- **Inspecting PTX & profiler names demystifies speed cliffs:** Reading dispatched CUTLASS/Triton kernel names and PTX immediately confirms whether Tensor Cores, fusion, and expected tile shapes actually fired.

*Based on Stanford CS336 Spring 2026 Lecture 6 (`lectures/lecture_06.py`) and public Stanford Online recording.*
