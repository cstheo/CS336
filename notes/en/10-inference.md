# Inference Systems: KV Cache, Roofline, and Serving

**CS336 Spring 2026 · Part III (Scaling & Inference)** · [中文版](../zh/10-inference.md)  
[Recording: Lecture 10](https://www.youtube.com/watch?v=EfM546A79aM) · [Lecture script](../../lectures/lecture_10.py)

Review first: [PyTorch and resource accounting](02-pytorch-and-resource-accounting.md), [Attention alternatives and MoE](04-attention-alternatives-and-moe.md).

> **Main idea:** Unlike compute-bound prefill and training, autoregressive decoding is structurally **HBM-bandwidth-bound** (with attention intensity $<1$ regardless of batch size); every modern inference engine either **shrinks bytes moved** (KV compression, quantization, pruning), **converts decode into parallel verification** (speculative decoding), or **eliminates serving memory waste** (continuous batching, PagedAttention).

## Prefill vs. decode arithmetic intensity and KV-cache math

Evaluating a model over $B$ sequences conditioning on $S$ cached tokens while generating $T$ new tokens in BF16 (2 bytes) exposes the fundamental asymmetry between **prefill** ($T=S$) and **decode** ($T=1$) on an H100 (ridge point $=989/3.35\approx \mathbf{295\text{ FLOP/byte}}$):

$$
\boxed{
\text{AI}_{\mathrm{MLP}} \approx B\cdot T,\qquad
\text{AI}_{\mathrm{FlashAttn}} = \frac{ST}{S+T} \;\xrightarrow{T=1}\; \frac{S}{S+1} < 1,\qquad
\text{KV bytes/seq} = 4\,S\,K\,H\,L
}
$$

- **Concrete H100 accounting (Llama 2 13B, $S=1024, L=40, H=128$):** Weights occupy $26.03\text{ GB}$. With MHA ($K=40$), KV cache costs **$0.839\text{ GB/seq}$**: $B=64$ consumes $79.7\text{ GB}$ (near 80 GB OOM) and $B=256$ needs $240.8\text{ GB}$. Switching to **GQA ($K=8$)** cuts KV cache $5\times$ to $0.168\text{ GB/seq}$, fitting $B=256$ inside $65.6\text{ GB}$ and lifting peak throughput from $\sim 2.7\text{K}$ to $>12\text{K tok/s}$!
- **Latency vs. throughput:** Under memory-bound decode, $\text{latency} = (\text{param\_bytes} + B\cdot\text{KV\_bytes})/\text{BW}_{\mathrm{HBM}}$ and $\text{throughput} = B/\text{latency}$. Raising $B$ amortizes weight reads (higher throughput) while growing KV reads (worse per-user latency).

![Left: Llama-2 13B H100 decode latency-throughput frontier comparing MHA (OOM past B=64) vs. GQA (fits B=256). Right: vLLM PagedAttention non-contiguous KV block pool with prefix copy-on-write.](../figures/10-inference-roofline-paged.png)

*Original illustration.*

## Algorithmic speedups: lossy vs. lossless shortcuts

| Category | Technique | How it speeds up inference | Accuracy / systems tradeoff |
| --- | --- | --- | --- |
| **KV compression** | **GQA / MLA / CLA / SWA** | Shrinks $K$ heads, caches latent $c^{KV}$ (DeepSeek-V2: $16384\to 576$), shares across layers, or windows context | Shifts entire latency–throughput frontier; DeepSeek v4 (1M ctx) combines CSA + DSA + HCA |
| **Quantization** | **FP8 / INT8 / INT4 (GPTQ, AWQ)** | $x_q=\operatorname{round}(x/s)+z$; AWQ protects top $0.1\text{–}1\%$ activation-salient weights | FP16$\to$INT3 gives $4\times$ less memory, $3.2\times$ speedup; slight quality loss |
| **Pruning + distill** | Structured layer/head pruning | Calibration (1024 samples) $\to$ prune $\to$ short distillation (NVIDIA 2024) | Cheaper than training smaller dense models from scratch |
| **Speculative decoding** | Draft ($p$, e.g., 1B/8B) + Target ($q$, 8B/70B), Medusa, EAGLE | Drafts $k$ tokens cheaply; target verifies all $k$ in **one compute-bound forward pass** | **Mathematically lossless** via modified rejection sampling: accepts with $\min(1, q/p)$, resamples from $\operatorname{norm}(\max(q-p,0))$ |

## Dynamic serving systems: continuous batching & PagedAttention

Real-world traffic (OpenAI serving $\sim 8.6\text{T tokens/day}$; multi-turn agent traces) arrives asynchronously with unpredictable output lengths:

- **Continuous & selective batching (Orca):** Schedules at the **iteration level** (evicting finished sequences and admitting new requests every decode step) and batches non-attention GEMMs across concatenated `[sum(len), H]` tokens while running attention per sequence.
- **PagedAttention (vLLM) & RadixAttention (SGLang):** Applies OS virtual memory paging to KV cache—allocating fixed-size non-contiguous physical KV blocks to eliminate internal/external fragmentation, enabling **zero-copy prefix sharing** (system prompts, parallel sampling, agent tool loops) via reference-counted **copy-on-write** blocks, paired with fused block-attention / FlashDecoding and CUDA graphs.

## Core insights

- **Batching rescues MLP decode ($\text{AI}=B$) but *cannot* rescue attention decode ($\text{AI}<1$):** Because MLP weights are shared across requests while every sequence reads its own private KV cache, KV-cache capacity and bandwidth form the hard ceiling of LLM serving.
- **Speculative decoding exploits the prefill/decode asymmetry without losing exactness:** Checking $k$ draft tokens in parallel costs roughly the same wall-clock time as decoding 1 token, and rejection sampling guarantees exact draws from $q(x)$—making it pure free speed whenever draft acceptance is high.
- **Serving is an OS memory-management problem:** Unknown generation lengths turn static contiguous KV buffers into severe fragmentation; PagedAttention (and SGLang's prefix RadixTree) recover near-100% KV utilization and directly inspire tiered DRAM/NVMe KV offloading.
- **Long-context agents make KV tiering existential:** With 1M-context windows and multi-step reasoning traces, KV bytes per request rival or exceed model weights—driving architectures like DeepSeek v4 (CSA/DSA/HCA) and hierarchical KV stores.

*Based on Stanford CS336 Spring 2026 Lecture 10 (`lectures/lecture_10.py`) and public Stanford Online recording.*
