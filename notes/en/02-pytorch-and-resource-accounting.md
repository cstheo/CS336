# PyTorch (`einops`) and Resource Accounting

**CS336 Spring 2026 · Part I (Foundations & Architecture)** · [中文版](../zh/02-pytorch-and-resource-accounting.md)  
[Recording: Lecture 2](https://www.youtube.com/watch?v=kuYAsz7zspQ) · [Lecture script](../../lectures/lecture_02.py) · [Assignment 1: Basics](../../asst1/README.md)

Review first: [Overview and tokenization](01-overview-and-tokenization.md), CS229 [Backpropagation and optimization](../../../../CS229/sources/notes/en/07-backpropagation-and-optimization.md).

> **Main idea:** Before launching a single GPU job, every LLM workload can be priced via first-principles FLOP, byte, and roofline accounting—where the accelerator ridge point ($\sim 295\text{ FLOP/byte}$ on H100 BF16) separates Tensor Core compute saturation from HBM bandwidth starvation.

## Floating-point precision and tensor memory

Every tensor occupies $\text{numel}\times\text{bytes/elem}$ in contiguous storage accessed via strides (views/transposes cost zero copies until `.contiguous()`). Modern training uses **mixed precision** (BF16/FP8 compute + FP32 optimizer states), and explicit `einops` (`einsum`, `reduce`, `rearrange`) eliminates silent dimension bugs.

| Format | Bytes | Range / precision characteristics | Standard role in LLM systems |
| --- | --- | --- | --- |
| **FP32** | 4 | Wide exponent + 23-bit mantissa | Master weights, AdamW moments $(m,v)$, sensitive ops (`exp`, norms) |
| **FP16** | 2 | Narrow exponent (`1e-8` underflows to `0`) | Legacy mixed precision (requires dynamic loss scaling) |
| **BF16** | 2 | FP32 exponent range (`1e-8 != 0`), 7-bit mantissa | Default for activations, gradients, and GEMMs |
| **FP8** | 1 | `E4M3` ($[-448,448]$) & `E5M2` ($[-57344,57344]$) | Hopper/Blackwell Tensor Core GEMMs |
| **NVFP4** | 0.5 | 15 values in $[-6,6]$ + per-block scale factor | Blackwell ultra-low-precision pretraining (e.g., Nemotron 3 Super) |

- **Static training memory (mixed-precision AdamW):** $2\text{B (BF16 params)} + 2\text{B (BF16 grads)} + 8\text{B (FP32 }m,v) = \mathbf{12\text{ bytes/param}}$ (or **16 bytes/param** when keeping a separate 4B FP32 master weight copy). On $8\times 80\text{ GB}$ H100s ($640\text{ GB}$), the hard parameter ceiling before activations is $640\text{ GB}/12 \approx \mathbf{53.3\text{B}}$ params.

## FLOPs, MFU, and roofline accounting

For a matrix multiplication $(B,D)\times(D,K)$, FLOPs $=2BDK$. In a dense network with $N$ parameters over $D$ tokens, forward takes $2ND$ FLOPs and backward takes $4ND$ FLOPs ($2ND$ for activation gradients $\partial L/\partial h$ + $2ND$ for weight gradients $\partial L/\partial W$), yielding the universal **$6ND$ training rule**:

$$
\boxed{
\text{FLOPs}_{\mathrm{train}} \approx 6ND,\qquad
\text{AI} = \frac{\text{FLOPs}}{\text{Bytes transferred}},\qquad
\text{MFU} = \frac{\text{actual FLOP/s}}{\text{peak FLOP/s}} \le \min\!\left(1,\frac{\text{AI}}{\text{Peak}/\text{BW}}\right)
}
$$

- **Napkin training time:** $70\text{B}$ params $\times 15\text{T}$ tokens $= 6.3\times 10^{24}\text{ FLOPs}$. On $1024$ H100s ($989.5\text{ TFLOP/s}$ dense BF16, $\text{MFU}=0.5$), cluster throughput is $4.38\times 10^{22}\text{ FLOP/day}\implies \mathbf{\approx 144\text{ days}}$.

| Operation (BF16 on H100, ridge $=295.4\text{ F/B}$) | Bytes moved | FLOPs | Arithmetic intensity | Regime |
| --- | --- | --- | --- | --- |
| ReLU ($n$ elems) | $4n$ | $n$ | $0.25$ | Memory-bound |
| GELU ($n$ elems) | $4n$ | $\sim 20n$ | $5.0$ | Memory-bound (same wall-clock as ReLU!) |
| Dot product ($n$) | $4n+2$ | $2n-1$ | $\approx 0.5$ | Memory-bound |
| Matrix-Vector ($n\times n$ by $n$) | $2n^2+4n$ | $2n^2-n$ | $\approx 1.0$ | Memory-bound (**autoregressive decode**) |
| Matrix-Matrix ($n\times n$ @ $n\times n$, $n=1024$) | $6n^2$ | $2n^3$ | $\approx n/3 \approx 341$ | **Compute-bound** (**training / prefill**) |

![Left: H100 BF16 roofline separating memory-bound ops (ReLU, GELU, decode matvec) from compute-bound GEMMs. Right: mixed-precision static memory breakdown and activation checkpointing tradeoff.](../figures/02-roofline-memory-accounting.png)

*Original illustration.*

## Activation memory: gradient accumulation and checkpointing

For an $L$-layer, width-$D$ network with batch $B$ in BF16, caching activations for backprop requires $O(BDL)$ bytes:

- **Gradient accumulation:** Split batch $B$ into $k$ micro-batches of size $B/k$, accumulate gradients before `optimizer.step()` — shrinks activation memory by $k\times$ with zero extra FLOPs (identical math modulo batch-dependent ops).
- **Activation checkpointing (rematerialization):** Storing all $L$ layers costs $O(L)$ memory / $0$ recompute; storing every $\sqrt{L}$ layer and recomputing segments during backward cuts activation memory to **$O(\sqrt{L})$** for only **$1\times$ extra forward pass** ($O(L)$ compute).

## Core insights

- **FLOPs alone do not predict runtime:** GELU executes $\sim 20\times$ more FLOPs than ReLU, yet both transfer $4n$ bytes below the $295\text{ FLOP/byte}$ ridge and finish in nearly identical wall-clock time.
- **Mat-Vec vs. Mat-Mat defines the entire AI Infra split:** Training and prefill run large GEMMs ($\text{AI}\approx n/3$, saturating Tensor Cores), whereas token-by-token decoding runs Mat-Vecs ($\text{AI}\approx 1$, starving Tensor Cores on HBM bandwidth).
- **Optimizer states dominate static weight memory:** Even under BF16 weights and gradients, FP32 AdamW moments take $8\text{B/param}$ ($2/3$ of the 12B budget), directly motivating ZeRO/FSDP sharding.
- **Accelerator hardware keeps steepening the ridge:** From A100 ($312\text{ TFLOP/s}, 2\text{ TB/s}\to 156\text{ F/B}$) to H100 ($989.5\text{ TFLOP/s}, 3.35\text{ TB/s}\to 295\text{ F/B}$) and B200 ($2250\text{ TFLOP/s}, 8\text{ TB/s}\to 281\text{ F/B}$), low-intensity ops only get relatively slower unless fused.

*Based on Stanford CS336 Spring 2026 Lecture 2 (`lectures/lecture_02.py`) and public Stanford Online recording.*
