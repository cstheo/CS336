# Attention Alternatives and Mixture of Experts

**CS336 Spring 2026 · Part I (Foundations & Architecture)** · [中文版](../zh/04-attention-alternatives-and-moe.md)  
[Recording: Lecture 4](https://www.youtube.com/watch?v=cKSwj_qZ8Jg) · [Lecture slides](../../lectures/lecture_04.pdf)

Review first: [Transformer architectures and hyperparameters](03-architectures-and-hyperparameters.md).

> **Main idea:** Breaking past dense Transformer scaling walls requires decoupling **sequence length from quadratic state** (via hybrid linear/SSM + full attention or post-hoc sparse attention) and decoupling **parameter capacity from per-token FLOPs** (via fine-grained sparse MoE co-designed with distributed routing).

## Sub-quadratic attention alternatives and hybrids

Standard softmax attention costs $O(n^2 d)$ FLOPs and $O(n)$ decode KV state per layer. Dropping softmax ($\rho=\mathrm{id}$) turns $(QK^\top)V$ into $Q(K^\top V)$ at cost $2nd_vd_k$, unlocking **parallel-training / $O(1)$-recurrent-decode duality**:

$$
\boxed{
\begin{aligned}
\text{Linear / RetNet:} &\quad S_t = \gamma S_{t-1} + k_t v_t^\top,\quad y_t = q_t^\top S_t \\
\text{Mamba-2:} &\quad S_t = \gamma_t S_{t-1} + k_t v_t^\top,\quad y_t = q_t^\top S_t + v_t^\top D \\
\text{Gated DeltaNet (GDN):} &\quad S_t = \gamma_t(I - \beta_t k_t k_t^\top)S_{t-1} + \beta_t k_t v_t^\top,\quad y_t = q_t^\top S_t
\end{aligned}
}
$$

- **Why GDN beats plain linear attention:** Input-dependent decay $\gamma_t=f(x_t)$ and selective key-direction erasure $(I-\beta_t k_t k_t^\top)$ let the fixed-size state matrix $S_t$ act like an online associative memory / fast-weight update.
- **2025–2026 hybrid consensus:** Pure linear/SSM models struggle on exact long-range retrieval, so frontier models interleave them with full attention—**Qwen 3.5** (3:1 GDN:Full), **Nemotron 3** (~3:1 Mamba:Full), **MiniMax M1** (7:1 Linear:Full)—or use **DeepSeek Sparse Attention (DSA)** (DeepSeek-V3.2, GLM-5), adding a lightweight token indexer post-hoc after dense short-context pretraining.
- **Multi-Head Latent Attention (MLA):** Stores only a low-rank latent $c_t^{KV}$ in KV cache. Because $\langle h W^Q, W^{UK} c_t^{KV}\rangle = \langle h(W^Q W^{UK}), c_t^{KV}\rangle$, up-projection $W^{UK}$ absorbs into $W^Q$ at decode—except RoPE rotations $R_q,R_k$ sit in between and block absorption! DeepSeek solves this via **decoupled RoPE** (keeping a few separate un-compressed dimensions purely for rotary positions).

![Left: per-layer decode state growth across Full Attention, 3:1 Hybrid GDN/Mamba, Sliding Window, and pure O(1) recurrent models. Right: DeepSeek-V3 fine-grained MoE with shared expert and aux-loss-free online bias routing.](../figures/04-attention-variants-moe.png)

*Original illustration.*

## Mixture of Experts (MoE): routing, balancing, and systems

MoE replaces dense MLPs with $N$ parallel expert MLPs, routing each token to only its top-$k$ experts (plus optional always-on **shared experts**) so total parameters scale massively at fixed per-token FLOPs.

| Model | Routed / Active ($k$) | Shared | Granularity | Key routing & systems innovation |
| --- | --- | --- | --- | --- |
| **Switch / ST-MoE** | 64 / 1–2 | 0 | $1\times$ | Aux load-balancing loss ($\partial\mathcal{L}_{\mathrm{aux}}/\partial p_i \propto \text{freq}_i$); FP32 router + z-loss |
| **Mixtral / DBRX** | 8/2 · 16/4 | 0 | $1\times$ | Softmax *after* Top-K; coarse experts |
| **DeepSeek-V2** (236B/21B) | 160 / 6 | 2 | $1/10$ | Fine-grained experts + Top-$M$ device routing + MLA |
| **DeepSeek-V3** (671B/37B) | 256 / 8 | 1 | $1/14$ | Sigmoid Top-K + **aux-loss-free online per-expert bias** $b_i$ + MLA + MTP(1) |
| **OLMoE / Llama 4 Maverick** | 64/8 · 128/1 | 0 · 1 | $1/8$ · $1/2$ | OLMoE ablates fine-grained > shared; Maverick pushes $k=1$ extreme sparsity |

- **Systems realities of MoE:** Naive fixed-capacity buffers cause **batch-level token dropping** (making one user's output depend on other requests in the batch!). **MegaBlocks** avoids dropping via block-sparse GEMMs; **Nemotron 3** down-projects MoE activations before dispatch to shrink inter-node All-to-All communication; **upcycling** (Qwen MoE, MiniCPM) initializes MoEs from dense checkpoints.

## Core insights

- **3:1–7:1 hybrids capture both worlds:** Keeping 12–25% full-attention layers restores exact needle-in-a-haystack recall while letting 75–88% GDN/Mamba layers run with $O(1)$ decode state.
- **Post-hoc sparse attention (DSA) avoids pretraining lock-in:** Pretraining dense on short contexts and adapting a learned sparse indexer (DeepSeek-V3.2, GLM-5) yields long-context sparsity without destabilizing early pretraining.
- **Aux-loss-free routing resolves the quality-vs-balance tug-of-war:** Traditional Switch auxiliary losses fight cross-entropy gradients; DeepSeek-V3's dynamic per-expert bias $b_i$ balances hardware load across GPUs without distorting router gradients.
- **MLA is algebraic systems co-design:** Compressing KV cache into latent $c_t^{KV}$ only avoids extra FLOPs/materialization once $W^{UK}$ is folded into $W^Q$ and RoPE is decoupled into dedicated dimensions.

*Based on Stanford CS336 Spring 2026 Lecture 4 (`lectures/lecture_04.pdf`) and public Stanford Online recording.*
