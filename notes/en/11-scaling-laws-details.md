# Scaling Laws in Practice: WSD, μP, and Frontier Recipes

**CS336 Spring 2026 · Part III (Scaling & Inference)** · [中文版](../zh/11-scaling-laws-details.md)  
[Recording: Lecture 11](https://www.youtube.com/watch?v=vTfEyOyzV9E) · [Lecture slides](../../lectures/lecture_11.pdf) · [Assignment 3: Scaling](../../asst3/README.md)

Review first: [Scaling laws basics](09-scaling-laws-basics.md).

> **Main idea:** Applying scaling laws in production requires solving three engineering bottlenecks that textbook Chinchilla omits: avoiding $O(n^2)$ cosine sweeps via **WSD schedules**, transferring hyperparameters across widths via **$\mu$P** or empirical fits, and accounting for optimizer/architecture confounders like weight decay and **Muon**.

## Making scaling sweeps affordable: WSD schedules

Standard cosine LR schedules depend on the total token horizon $D$, forcing $O(n^2)$ re-training from scratch for every horizon point in a Chinchilla sweep. **Warmup–Stable–Decay (WSD)** fixes this by running one long constant-LR trunk and branching cheap decay tails (~10% decay in **MiniCPM**; fast warmup + two 10% decays in **DeepSeek**) at arbitrary checkpoints—matching cosine perplexity at a fraction of the compute cost.

## Maximal Update Parametrization ($\mu$P) derivation

Under Standard Parametrization (SP: $\sigma_l = 1/\sqrt{n_{l-1}}$, $\eta_l=\Theta(1)$), optimal learning rates drift downward as width $n_l$ grows, breaking small-to-large transfer. **$\mu$P** (Yang et al. 2022) enforces two stability axioms on deep layers $h_l = W_l h_{l-1}$:

1. **A1 (Init stability):** Entrywise activations stay $\Theta(1)\iff \|h_l\|_2 = \Theta(\sqrt{n_l})$, requiring spectral norm $\|W_l\|_* = \Theta(\sqrt{n_l/n_{l-1}})$.
2. **A2 (Update stability):** One-step entrywise activation change stays $\Theta(1)\iff \|\Delta h_l\|_2 = \Theta(\sqrt{n_l})$, requiring $\|\Delta W_l\|_* = \Theta(\sqrt{n_l/n_{l-1}})$.

Matching matrix concentration $\|W_l\|_*\to \sigma(\sqrt{n_{l-1}}+\sqrt{n_l})$ and gradient scaling $\|\nabla_{W_l}\ell\|_*=\Theta(\sqrt{n_{l-1}/n_l})$ yields the exact $\mu$P vs. SP rules:

$$
\boxed{
\begin{aligned}
\textbf{SP:}\quad &\sigma_l = \Theta\!\left(\frac{1}{\sqrt{n_{l-1}}}\right),\quad \eta_l = \Theta(1) \\
\boldsymbol{\mu}\textbf{P:}\quad &\sigma_l = \Theta\!\left(\frac{1}{\sqrt{n_{l-1}}}\min\!\left(1,\sqrt{\frac{n_l}{n_{l-1}}}\right)\right),\quad
\eta_l^{\mathrm{SGD}} = \Theta\!\left(\frac{n_l}{n_{l-1}}\right),\quad
\eta_l^{\mathrm{Adam}} = \Theta\!\left(\frac{1}{n_{l-1}}\right)
\end{aligned}
}
$$

![Left: Warmup-Stable-Decay (WSD) schedule branching multiple 10% decay tails from one stable trunk. Right: SP optimal LR drifting across widths vs. μP aligning optimal LR at a single value.](../figures/11-wsd-mup-scaling.png)

*Original illustration.*

## Public frontier recipes and optimizer confounders

| Lab / Model | Parametrization | LR / Batch scaling strategy | LR schedule & sizing ratio |
| --- | --- | --- | --- |
| **MiniCPM (2024)** | **$\mu$P** | Constant LR ($\mu$P: `lr=0.01`, `scale_emb=12`, `scale_depth=1.4`) + Kaplan batch law | WSD (~10% decay); high $D/N$ via M1 & M3 |
| **DeepSeek (2024)** | No $\mu$P | Empirical power-law fit on near-optimal runs (within $0.25\%$ of min loss) | WSD-like (two 10% decays); IsoFLOP M2 |
| **Llama 3 (2024)** | Empirical | IsoFLOP + compute-to-downstream benchmark scaling | IsoFLOP **39:1** ($D:N$) |
| **Hunyuan (2024)** | Empirical | MoE IsoFLOP scaling | **96:1** (data : active params) |
| **Kimi K2 (2025)** | Empirical | **Muon** (Newton-Schulz matrix orthogonalization $B_t=USV^\top\to UV^\top$) | MoE sparsity scaling law at frontier scale |

- **Empirical LR/batch caveats (StepFun, InternLM / Zhou+ 2026, Delphi):** Batch size scales primarily with dataset size $D$; naive $\sqrt{\text{batch}}$ LR rules can blow up (Delphi Cautious AdamC), and empirical LR-vs.-$D$ trends shift when switching from cosine to WSD.

## Core insights

- **Two industry camps exist—and both work:** MiniCPM/CerebrasGPT hold optimal LR invariant across width via $\mu$P, while DeepSeek/Qwen/StepFun skip $\mu$P and empirically fit LR/batch power laws over near-optimal proxy runs.
- **$\mu$P is robust to architecture tweaks but fragile to modern regularization:** SwiGLU, squared ReLU, and batch size changes preserve $\mu$P transfer, yet **strong weight decay ($0.1$)**, learnable **RMSNorm gains**, and sign-based optimizers (e.g., Lion) can break zero-shot transfer.
- **WSD unlocks continuous scaling and mid-training:** Separating stable pretraining from short decay branches makes both IsoFLOP scaling sweeps and high-quality mid-training annealing dramatically cheaper.
- **Optimizer benchmarks are deeply confounded by scale and Chinchilla ratio:** Matrix-orthogonalizing optimizers like **Muon** prove viable at frontier scale (Kimi K2), but fair optimizer comparisons require retuning distinct LR/batch scaling laws per optimizer.

*Based on Stanford CS336 Spring 2026 Lecture 11 (`lectures/lecture_11.pdf`) and public Stanford Online recording.*
