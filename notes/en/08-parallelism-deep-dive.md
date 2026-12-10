# Parallelism Deep Dive: ZeRO, TP+SP, PP, CP, EP, and 4D Scaling

**CS336 Spring 2026 · Part II (Systems & Parallelism)** · [中文版](../zh/08-parallelism-deep-dive.md)  
[Recording: Lecture 8](https://www.youtube.com/watch?v=6-cXp-aOmdg) · [Lecture slides](../../lectures/lecture_08.pdf) · [Assignment 2: Systems](../../asst2/README.md)

Review first: [Parallelism basics](07-parallelism-basics.md), [Attention alternatives and MoE](04-attention-alternatives-and-moe.md).

> **Main idea:** No single parallelism axis scales both weight and activation memory linearly under bounded batch sizes and tiered interconnects; production frontier training composes **3D/4D/5D parallelism** (`TP+SP`, `EP`, `PP`, `CP`, `DP+ZeRO`) matched to scale-up vs. scale-out network domains.

## ZeRO stages (1, 2, 3 / FSDP) and communication accounting

In mixed precision with $P$ parameters, static model state takes $(4+K)P$ bytes—**16 B/param** with FP32 master weights + Adam $(m,v)$, or **12 B/param** with BF16 optimizer states / Kahan summation (e.g., on $8\times 80\text{ GB}$ A100s, naive DDP fits only $6.66\text{B}$ params vs. $53.3\text{B}$ under ZeRO-3):

| Strategy | What is sharded across $N_{\mathrm{dp}}$ | State memory (12 B/p regime) | Max model ($8\times 80\text{GB}$) | Comm volume / step |
| --- | --- | --- | --- | --- |
| **DDP** | Nothing | $12P$ | $6.66\text{ B}$ | $2P$ (All-Reduce) |
| **ZeRO-1** | Optimizer states | $(4 + 8/N_{\mathrm{dp}})P$ | $16.0\text{ B}$ | $2P$ (RS + AG — **free**) |
| **ZeRO-2** | Opt states + Gradients | $(2 + 10/N_{\mathrm{dp}})P$ | $24.6\text{ B}$ | $2P$ (layerwise RS + free) |
| **ZeRO-3 / FSDP** | Opt + Grads + Params | $12P / N_{\mathrm{dp}}$ | $53.3\text{ B}$ | $3P$ ($1.5\times$, overlapped) |

## Model parallelism: PP, TP+SP, CP, and MoE EP

- **Pipeline Parallelism (PP):** Shards layers across $n_{\mathrm{stages}}$; communicates only $bsh$ per micro-batch at stage boundaries, but incurs startup/flush bubbles (mitigated by 1F1B and **Zero-Bubble PP**, which splits backward into activation grads and weight grads to backfill bubbles):
  $$
  \boxed{
  \frac{t_{\mathrm{bubble}}}{t_{\mathrm{compute}}} = \frac{n_{\mathrm{stages}} - 1}{n_{\mathrm{micro}}},\qquad
  \text{Comm}_{\mathrm{PP}} = bsh\;\text{(P2P)} \quad\text{vs.}\quad
  \text{Comm}_{\mathrm{TP}} = 8bsh\frac{n_{\mathrm{tp}}-1}{n_{\mathrm{tp}}}\;\text{/layer}
  }
  $$
- **Tensor + Sequence Parallelism (TP + SP):** Column-parallel QKV / MLP-up and row-parallel Attn-out / MLP-down require only 2 blocking All-Reduces per Transformer block (no sync on SwiGLU/attention internals). Under TP alone, norms/dropout/inputs still leave **$10sbh$** unsharded activation memory per layer (Korthikanti et al. 2022); **Sequence Parallelism (SP)** shards those pointwise ops along sequence length via All-Gather / Reduce-Scatter, achieving true $1/\text{TP}$ scaling of both weights and activations.
- **Context Parallelism (CP) & Expert Parallelism (EP):** **CP** (Ring Attention) shards ultra-long sequences across GPUs to split KV/activation memory; **EP** shards MoE experts across GPUs using **All-to-All** token dispatch. Because attention prefers TP while MoE MLPs suffer skinny GEMMs under high TP, Megatron decouples `(TP, CP, DP)` for attention from `(ETP, EP, EDP)` for MoE.

![Left: ZeRO-1/2/3 model-state memory per GPU vs. DP degree. Right: mapping 4D/5D parallelism axes onto intra-node NVLink, inter-node InfiniBand/RoCE, and scale-out DP replicas.](../figures/08-parallelism-4d-zero.png)

*Original illustration.*

## Production 4D/5D recipes (2024–2026)

| Frontier model | DP / ZeRO | TP / SP | EP | PP | CP | Systems highlights |
| --- | --- | --- | --- | --- | --- | --- |
| **Llama 3 405B** | 128 | 8 | 0 | 16 | 1 | 3 training stages; frequent GPU failures at 16K-GPU scale |
| **Gemma 2 (27B)** | 768 (ZeRO-3) | 8 | 0 | 0 | 0 | TPU mesh: ZeRO-3 + TP/SP + DP |
| **DeepSeek-V3 (671B)** | ZeRO-1 | **1** | **64** | 16 | — | 64-way EP across 8 nodes, **1F1B All-to-All overlap**, no TP |
| **Qwen 3 (225B-A22B)** | ZeRO | 2 | 32 | 8 | 1 | Decoupled small TP + large EP + PP |
| **Nemotron 3 120B (long-ctx)** | ZeRO | 2 | **64** | 0 | **64** | Large CP=64 for long-context extension alongside EP=64 |

## Core insights

- **The 3D/4D cluster rule of thumb:** First fit weights and activations using intra-node **TP+SP** (cap $\text{TP}\le 8$ on 8-GPU NVLink nodes; or larger scale-up domains like GB200 NVL72 / Huawei CloudMatrix 384) and inter-node **PP** / **EP** / **CP**; then scale remaining GPUs with **DP + ZeRO-1/2/3** and gradient accumulation.
- **ZeRO-1 is strictly free, while ZeRO-3 leaves activations untouched:** ZeRO-1 matches DDP's $2P$ traffic while sharding optimizer state; scaling activations still demands **TP+SP**, FlashAttention, and activation checkpointing (which often *increases* throughput by unlocking larger micro-batches).
- **MoEs shift frontier training from TP to EP:** DeepSeek-V3 (`TP=1, EP=64`) and Yi-Lightning eliminate or minimize TP in favor of cross-node EP overlapped with 1F1B pipeline schedules to keep expert GEMMs wide and Tensor-Core-friendly.
- **Global batch size jointly caps DP and PP:** Too-large DP hits critical batch size diminishing returns, while PP requires $n_{\mathrm{micro}}\gg n_{\mathrm{stages}}$ to amortize bubbles—making TP/EP/CP indispensable at fixed batch size.

*Based on Stanford CS336 Spring 2026 Lecture 8 (`lectures/lecture_08.pdf`) and public Stanford Online recording.*
