# GPUs, TPUs, and Hardware Performance

**CS336 Spring 2026 · Part II (Systems & Parallelism)** · [中文版](../zh/05-gpus-and-tpus.md)  
[Recording: Lecture 5](https://www.youtube.com/watch?v=izZba4UA7iY) · [Lecture slides](../../lectures/lecture_05.pdf) · [Assignment 2: Systems](../../asst2/README.md)

Review first: [PyTorch and resource accounting](02-pytorch-and-resource-accounting.md).

> **Main idea:** Because Tensor Core compute has scaled $>1000\times$ faster than HBM bandwidth, high-performance deep learning is a **data-movement discipline** governed by six hardware levers—avoiding divergence, lowering precision, fusing ops, recomputing, coalescing memory, and tiling to SRAM and SM waves.

## CPU vs. GPU vs. TPU execution models

After Dennard scaling ended, GPUs achieved $>1000\times$ throughput gains by trading CPU latency-hiding caches/branch predictors for massive arrays of ALUs and Tensor Cores ($>10\times$ faster on matmuls than scalar FP ops).

| Dimension | CPU | GPU (NVIDIA A100 / H100 / B200) | TPU (Google) |
| --- | --- | --- | --- |
| **Primary goal** | Low single-thread latency | High throughput across thousands of threads | High throughput on large systolic matmuls |
| **Execution unit** | OS threads / SIMD lanes | Threads → **32-thread Warps (SIMT)** → Blocks (CTAs) → SMs | Blocks on fewer, larger Matrix Units (**no warps**) |
| **Memory physics** | Deep cache hierarchy | Registers $\to$ per-SM L1/Shared SRAM ($\sim 8\times$ faster, $\sim 100\times$ costlier/B) $\to$ L2 $\to$ HBM | On-chip VMEM/CMEM $\to$ HBM; specialized torus/switched fabric |

![Left: NVIDIA B200 memory hierarchy showing the 56× bandwidth cliff from registers to HBM3e. Right: A100 wave quantization cliff where adding 1 row/column (1792→1793) doubles execution waves.](../figures/05-gpu-hierarchy-tiling.png)

*Original illustration.*

## Six levers to escape the memory wall

1. **Avoid control divergence:** All 32 threads in a warp share one instruction pointer; divergent `if/else` paths serialize execution across both branches.
2. **Low precision & microscaling:** Halving precision from FP32 to FP16 cuts elementwise ReLU traffic from $8\text{ B/FLOP}$ to $4\text{ B/FLOP}$ and unlocks Tensor Cores. Blackwell introduces **MXFP8** (`E4M3` values + 1 `E8M0` scale per 32 elements) and **MXFP4** (1 `E4M3` scale per 16 elements)—note that 1D block scales make backward-pass transposes non-trivial, requiring separate re-quantization.
3. **Operator fusion:** Naive $\sin^2(x)+\cos^2(x)$ launches 5 kernels with 5 HBM round-trips; `torch.compile` fuses them into 1 SRAM/register pass.
4. **Recomputation (min-cut checkpointing):** For 3 stacked sigmoids, recomputing intermediates instead of caching them cuts HBM reads/writes to **$5/8$** of naive—making recomputation *faster* in wall-clock time, not just smaller in memory.
5. **Memory coalescing:** DRAM transfers in burst lines; 32 threads accessing contiguous 4-byte floats coalesce into a single **128-byte** transaction, while strided column access wastes bandwidth.
6. **Tiling & wave quantization:** Partitioning an $N\times N$ matmul into $T\times T$ SRAM tiles reduces global HBM reads per element from $N$ to **$N/T$** ($T\times$ traffic reduction). Choosing shapes that divide SMs cleanly avoids **wave quantization cliffs**:

$$
\boxed{
\text{A100 (108 SMs, }256\times 128\text{ tile):}\quad
1792^2 \Rightarrow 7\times 14 = 98\text{ tiles (1 wave)} \quad\text{vs.}\quad
1793^2 \Rightarrow 8\times 15 = 120\text{ tiles (2 waves!)}
}
$$

## Unpacking FlashAttention: no magic, just the six levers

Standard attention materializes the $T\times T$ score matrix $S=QK^\top/\sqrt{d_h}$ and probabilities $P=\operatorname{softmax}(S)$ in HBM, costing $O(T^2)$ HBM memory and traffic. **FlashAttention** (Dao et al. 2023) combines four of the six levers:

- **Tiling + Fusion:** Streams $Q, K, V$ blocks into per-SM SRAM, fusing matmul, scaling, causal mask, softmax, and $PV$ multiplication without ever writing $S$ or $P$ to HBM ($O(T)$ HBM memory).
- **Online Softmax (Milakov & Gimelshein 2018):** Maintains a running row maximum $m_i$ and rescaled normalizer $\ell_i$ across $K/V$ tiles so exact softmax is computed in a single streaming pass.
- **Backward recomputation:** Saves only output $O$ and log-sum-exp stats $(m,\ell)$ instead of $P$, recomputing attention tiles in SRAM during backward—cutting HBM traffic enough to beat standard attention in wall-clock speed.

## Core insights

- **SRAM is small and pricey, HBM is slow—tiling bridges the gap:** Keeping reuse inside 256 KB per-SM SRAM slashes HBM traffic by the tile factor $T$.
- **Recomputation can improve *speed*, not just memory:** Whenever an op is memory-bound (stacked elementwise ops, FlashAttention backward), trading cheap ALU FLOPs to avoid HBM round-trips strictly reduces latency.
- **Matrix dimensions carry hardware cliffs:** Padding hidden sizes/vocabularies to multiples of $64$/$128$ (and avoiding $N$ just above an SM-wave multiple) avoids sudden $2\times$ slowdowns from uncoalesced loads and partial waves.
- **Microscaling formats (MXFP8/MXFP4) break free transposes:** Because scaling factors span 1D blocks of 16–32 contiguous elements, transposing a tensor for backward GEMMs requires re-quantization along the orthogonal axis.

*Based on Stanford CS336 Spring 2026 Lecture 5 (`lectures/lecture_05.pdf`) and public Stanford Online recording.*
