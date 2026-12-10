# Transformer Architectures and Hyperparameters

**CS336 Spring 2026 · Part I (Foundations & Architecture)** · [中文版](../zh/03-architectures-and-hyperparameters.md)  
[Recording: Lecture 3](https://www.youtube.com/watch?v=lVynu4bo1rY) · [Lecture slides](../../lectures/lecture_03.pdf) · [Assignment 1: Basics](../../asst1/README.md)

Review first: [PyTorch and resource accounting](02-pytorch-and-resource-accounting.md).

> **Main idea:** Modern dense LLMs have converged tightly on a bias-free, Pre-RMSNorm, SwiGLU/GeGLU, RoPE, GQA + QK-Norm template where nearly every change since the 2017 Transformer targets data-movement speed, large-scale softmax stability, or decode KV-cache bandwidth rather than raw FLOP count.

## Consensus changes from the 2017 Transformer

Across frontier dense models (Llama 3/4, Qwen 3/3.5, Gemma 2/3/4, OLMo 2/3, Cohere Command A), architectural variance has narrowed sharply around five core choices:

1. **Normalization placement & type:** **Pre-Norm** preserves an unnormalized identity residual highway for stable gradients without heavy warmup; some models (Gemma 2, OLMo 2) add a second post-norm *off* the residual stream. **RMSNorm** drops mean centering and bias terms—yielding real wall-clock speedups because norms are memory-bandwidth-bound (Ivanov et al. 2023):
   $$
   \boxed{\operatorname{RMSNorm}(x)=\frac{x}{\sqrt{\frac{1}{d}\|x\|_2^2+\varepsilon}}\odot\gamma,\qquad \operatorname{SwiGLU}(x)=\big(\operatorname{SiLU}(xW_1)\odot(xV)\big)W_2}
   $$
2. **Bias removal & gated FFNs:** Dropping linear/norm biases improves stability and hardware cleanliness. **SwiGLU** (or **GeGLU** in Gemma 2/3/4; Squared ReLU in Nemotron 340B) uses 3 matrices instead of 2, scaling $d_{\mathrm{ff}}$ from $4d$ down to $\frac{8}{3}d\approx 2.67d$ to match parameter count while improving perplexity.
3. **Positional encodings (RoPE & NoPE hybrids):** **RoPE** rotates paired $(q,k)$ coordinates in 2D by position-dependent angles so inner products depend strictly on relative offset: $\langle f(x,i),f(y,j)\rangle = g(x,y,i-j)$, avoiding additive cross-terms. Recent long-context models (Command A, Llama 4, Gemma 3/4) interleave **RoPE + sliding-window local layers** with **NoPE (or partial-RoPE) full-attention layers** for length extrapolation.

![Left: modern Pre-RMSNorm Transformer block with clean residual highway, RoPE + QK-Norm + GQA, and SwiGLU FFN. Right: architectural convergence from 2017–2020 to 2024–2026.](../figures/03-modern-transformer-arch.png)

*Original illustration.*

## Hyperparameter basins, stability, and KV-cache attention

| Design choice | Modern default / basin | Notable 2025–2026 examples & rationale |
| --- | --- | --- |
| **$d_{\mathrm{ff}}/d_{\mathrm{model}}$** | $\frac{8}{3}\approx 2.67$ (for GLU) | Llama/Qwen/DeepSeek $\approx 2.67$; flat basin $\in[1,10]$; Gemma 3/4 use $4\times$ GLU |
| **Aspect ratio $d_{\mathrm{model}}/n_{\mathrm{layer}}$** | $\sim 100\text{–}130$ | GPT-3/Qwen/OLMo 3 $=128$; overly deep models hurt parallelism & latency (Tay 2021) |
| **Head ratio $h\cdot d_{\mathrm{head}}/d_{\mathrm{model}}$** | $\approx 1.0$ | Standard $1.0$; Qwen 3.5 27B uses $1.2$ ($24\times 256$ vs. $5120$) |
| **Vocabulary size $\|V\|$** | $100\text{K}\text{–}262\text{K}$ | DeepSeek $100\text{K}$, Qwen $152\text{K}$, Gemma 4 $262{,}144$ (multilingual + code efficiency) |
| **Regularization** | Dropout $=0$, WD $=0.1$ | Pretraining rarely overfits on single-epoch web data; WD interacts with cosine LR dynamics |
| **Stability tricks** | **QK-Norm** + **z-loss** | Prevents attention-logit and output-softmax blowup (OLMo 2/3, Qwen3, Gemma 2/4) |

- **Why GQA / MQA / SWA are mandatory for inference (Shazeer 2019):** For batch $b$, length $n$, hidden size $d$, and $h$ heads, parallel attention achieves high intensity $O\!\left((\frac{1}{d/h}+\frac{1}{bn})^{-1}\right)$, whereas **incremental MHA decode** drops to:
  $$
  \boxed{\text{AI}_{\mathrm{MHA\text{-}decode}} = O\!\left(\left(\frac{n}{d}+\frac{1}{b}\right)^{-1}\right) \;\xrightarrow{\;\text{MQA/GQA}\;}\; O\!\left(\left(\frac{1}{d}+\frac{n}{dh}+\frac{1}{b}\right)^{-1}\right)}
  $$
  Sharing KV heads across query groups (**GQA**) shrinks the $n/d$ KV-cache read bottleneck by $n_q/n_{kv}\times$ with virtually zero perplexity loss, while 3:1 or 4:1 **SWA + Full interleaving** caps KV growth on most layers.

## Core insights

- **Data movement justifies "cheap-FLOP" changes:** RMSNorm and bias removal barely alter total FLOPs, yet measurably speed up training because elementwise/norm ops sit deep in the HBM-bandwidth-bound regime.
- **Systems topology selects shapes inside flat loss basins:** Perplexity barely changes across $d_{\mathrm{model}}/n_{\mathrm{layer}}\in[100,200]$; hardware parallelism favors wider, shallower nets over ultra-deep sequential stacks.
- **Softmax layers are the #1 source of training spikes:** Almost all modern stability recipes directly tame softmax exponentials—**QK-Norm** bounds attention logits before softmax, and **z-loss** ($\lambda\log^2 Z$) prevents output-layer logit drift.
- **Weight decay in LLM pretraining is an optimization tool, not an anti-overfitting regularizer:** Even on single-epoch corpora with zero dropout, weight decay shapes effective learning rate dynamics during cosine decay.

*Based on Stanford CS336 Spring 2026 Lecture 3 (`lectures/lecture_03.pdf`) and public Stanford Online recording.*
