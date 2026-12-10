# Overview and Tokenization (BPE)

**CS336 Spring 2026 · Part I (Foundations & Architecture)** · [中文版](../zh/01-overview-and-tokenization.md)  
[Recording: Lecture 1](https://www.youtube.com/watch?v=JuoVZkPBiKk) · [Lecture script](../../lectures/lecture_01.py) · [Assignment 1: Basics](../../asst1/README.md)

Review first: CS229 [Large language models and Transformers](../../../../CS229/sources/notes/en/13-large-language-models-and-transformers.md).

> **Main idea:** Modern language modeling is an efficiency-driven systems discipline ($\text{accuracy}=\text{efficiency}\times\text{resources}$) built on leaky abstractions; tokenization is the first compute-allocation bottleneck, turning raw UTF-8 bytes into compact subwords via Byte-Pair Encoding (BPE) so $O(T^2)$ attention stays tractable.

## Why build language models from scratch

The interface to language models has shifted rapidly from fine-tuning (2018 BERT) to prompting (2020 GPT-3), chat (2022 ChatGPT), and autonomous multi-turn **agents** (2026: SWE-Bench, Terminal-Bench, GPQA, HLE). While moving up abstraction layers improves productivity, ML abstractions remain leaky: architecture, kernel, data, and RL choices interact directly with hardware limits (e.g., DGX B200 at $2.25\text{ PFLOP/s}$ BF16 and $8\text{ TB/s}$ HBM; xAI 230K-GPU clusters; open-weight frontier models such as DeepSeek-V3.2, Qwen3, Kimi K2.5, GLM-5, MiniMax M2.5, and open-source OLMo 3 / Marin).

CS336 organizes end-to-end LM engineering into five pillars: **Basics** (tokenization, architecture, training), **Systems** (kernels, parallelism, inference), **Scaling Laws** (predictable extrapolation), **Data** (extraction, filtering, dedup, mixing), and **Alignment** (SFT, RLHF/DPO, RLVR/GRPO).

$$
\boxed{C \approx 6 N D,\qquad D_{\mathrm{Chinchilla}} \approx 20 N,\qquad \text{compression ratio} = \frac{\text{len}(\text{UTF-8 bytes})}{\text{len}(\text{tokens})}}
$$

For example, training a $70\text{B}$ model on $1\text{T}$ tokens requires $6\times 70\times 10^9\times 10^{12}=4.2\times 10^{23}\text{ FLOPs}$. Because frontier runs cannot be grid-searched directly, small-scale experiments transfer **mechanics, systems mindset, and scaling recipes**—not necessarily raw modeling rankings.

## Tokenization schemes and tradeoffs

A tokenizer maps raw text strings to integer token IDs $x_{1:T}\in V^T$ (`encode`) and back (`decode`). Tokenization is not neutral preprocessing: cutting sequence length by $4\times$ reduces quadratic attention work by $\sim 16\times$ and alters per-byte compute density.

| Scheme | Vocabulary $\|V\|$ | Compression (bytes/tok) | Key strengths & failure modes |
| --- | --- | --- | --- |
| **Byte (UTF-8)** | $256$ | $1.0\times$ | Minimal vocab, zero OOV; sequences are $4\times$ longer, blowing up attention compute |
| **Character (Unicode)** | $\sim 150\text{K}$ | Low ($\sim 1.5\times$) | Worst of both worlds: huge sparse vocab (rare emojis/scripts) and poor compression |
| **Word (regex)** | Unbounded | High | Semantically meaningful; unbounded corpus-dependent vocab and `<UNK>` corrupts perplexity |
| **BPE (byte-level)** | Fixed ($50\text{K}$–$262\text{K}$) | High ($\sim 4\times$ EN) | Data-driven frequent merges + 256-byte fallback (no `<UNK>`); sensitive to spaces, casing, and digit splits |

![Left: iterative byte-level BPE merging starting from 256 UTF-8 bytes. Right: compression ratio vs. vocabulary size across tokenization schemes.](../figures/01-tokenization-bpe.png)

*Original illustration.*

## Byte-Pair Encoding (BPE) algorithm

Byte-level BPE (Sennrich 2016 → GPT-2 → `tiktoken` `o200k_base`) initializes $V=\{0,\dots,255\}$ (all UTF-8 bytes) and runs `num_merges` iterations:

1. **Pre-tokenize** raw text with a regex (preventing merges across punctuation/whitespace boundaries).
2. **Count** all adjacent token pairs $(a,b)$ across the corpus.
3. **Merge** the highest-frequency pair into a new token ID $256+i$ (with deterministic lexicographic tie-breaking) and record the ordered merge rule $(a,b)\to 256+i$.
4. **Encode** new text by converting to UTF-8 bytes and applying learned merges in priority order; **decode** by concatenating token byte sequences (`errors="replace"`).

*(Tokenizer-free byte architectures such as ByT5, MegaByte, BLT, T-FREE, and H-Net aim to remove BPE heuristics, but have not yet matched BPE compute efficiency at frontier scale.)*

## Core insights

- **Tokenization is compute allocation, not mere formatting:** Higher byte-per-token compression directly lowers attention FLOPs and KV-cache footprint, while poor tokenization on non-English text or numbers (`"Hello, 🌍! 你好!"` = 20 UTF-8 bytes) silently taxes those domains with extra tokens per semantic unit.
- **Scale shifts bottlenecks non-uniformly:** Attention vs. MLP FLOP shares and emergent behaviors change with scale; build small systems to master mechanics and scaling recipes, not to over-extrapolate small-scale leaderboard wins.
- **Predictability beats ad-hoc tuning at frontier scale:** At $10^{24}$–$10^{25}$ FLOPs you optimize a *scaling recipe* ($\text{FLOPs}\to\text{hyperparameters}$) rather than guessing isolated settings.
- **Agentic workloads preserve the stack while shifting the bottleneck:** Multi-turn tool-using trajectories leave core primitives (attention, Triton kernels, optimizers) intact while making long-context inference and asynchronous RL rollouts the dominant systems challenge.

*Based on Stanford CS336 Spring 2026 Lecture 1 (`lectures/lecture_01.py`) and public Stanford Online recording.*
