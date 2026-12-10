# Scaling Laws Basics: Chinchilla and Compute-Optimal Training

**CS336 Spring 2026 · Part III (Scaling & Inference)** · [中文版](../zh/09-scaling-laws-basics.md)  
[Recording: Lecture 9](https://www.youtube.com/watch?v=Q15rhEWZPQ4) · [Lecture slides](../../lectures/lecture_09.pdf) · [Assignment 3: Scaling](../../asst3/README.md)

Review first: [PyTorch and resource accounting](02-pytorch-and-resource-accounting.md).

> **Main idea:** Language-model cross-entropy loss follows clean empirical power laws in parameters $N$, data $D$, and compute $C=6ND$, letting teams extrapolate optimal sizing for 10,000-B200 frontier runs from tiny proxy experiments—though **inference-optimal** deployment deliberately overtrains far past Chinchilla's training-optimal ratio.

## Why power laws arise: statistical intuition

Power laws appear as straight lines on log-log plots ($L \propto n^{-\alpha}$). Two statistical toy models explain their behavior:

- **Parametric mean estimation:** $\mathbb E[(\hat\mu-\mu)^2]=\sigma^2/n \implies \log(\text{Error}) = -\log n + 2\log\sigma$ (slope $-1$; changing variance shifts the **intercept**, not the slope).
- **Nonparametric regression in $d$ dimensions:** Packing boxes of side $n^{-1/d}$ gives $\text{Error}\propto n^{-1/d}$ (motivating Bahri et al. 2021's hypothesis that empirical LM slope $\alpha$ reflects the data manifold's intrinsic dimensionality—useful intuition, though not airtight).
- **Data composition & repetition:** Changing data quality/domain distribution shifts the **offset** rather than the slope (Hashimoto 2021), while repeating finite unique tokens $U_d$ by $R_d$ epochs yields diminishing *effective* tokens $D'(U_d, R_d)$.
- **Critical batch size:** Increasing batch size trades fewer optimization steps $S$ for more total examples $E$; the critical batch size balances $S_{\min}$ and $E_{\min}$ (tracking gradient noise scale $\operatorname{Tr}(\Sigma_{\mathrm{grad}})/\|\nabla\mathcal L\|^2$) and grows as target loss decreases.

## Joint scaling laws: Kaplan vs. Chinchilla

Given compute $C\approx 6ND$, Chinchilla (Hoffmann et al. 2022) decomposes validation loss into irreducible entropy $E$ plus parameter and data terms:

$$
\boxed{
L(N,D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta},\qquad
C \approx 6ND \;\Longrightarrow\; N_{\mathrm{opt}}\propto C^{a},\; D_{\mathrm{opt}}\propto C^{b}\;\; (D_{\mathrm{opt}}\approx 20N_{\mathrm{opt}})
}
$$

- **Three Chinchilla fitting methods:** (1) **Lower envelope** of all training curves vs. FLOPs; (2) **IsoFLOPs** (fix compute budgets $C$, vary $N$, locate minima of convex loss-vs.-$N$ curves—the cleanest method, later extended to diffusion models and MoEs in Abnar et al. 2025); (3) **Joint parametric fit** on $(N,D)$ (Besiroglu et al. 2024 corrected a fitting bug in the original Method 3, reconciling all three methods).
- **Why Kaplan (2020) disagreed ($N\propto C^{0.73}, D\propto C^{0.27}$):** Kaplan counted only *non-embedding* parameters (distorting small-model ratios) and used fixed/overly long warmup schedules at tiny compute budgets.

![Left: Chinchilla IsoFLOP curves tracing the compute-optimal frontier (D ≈ 20N). Right: training tokens per parameter across models, showing modern inference-aware overtraining well beyond Chinchilla.](../figures/09-scaling-laws-chinchilla.png)

*Original illustration.*

## Training-optimal vs. inference-optimal overtraining

| Model | Tokens / parameter ($D/N$) | Regime |
| --- | --- | --- |
| **GPT-3 (2020)** | $2\times$ | Undertrained (Kaplan era) |
| **Chinchilla (2022)** | **$20\times$** | **Training compute-optimal** |
| **LLaMA 65B / Llama 2 70B** | $22\times$ / $29\times$ | Mildly overtrained |
| **Mistral 7B / Llama 3 70B** | $110\times$ / **$215\times$** | **Inference-optimal overtraining** |

## Core insights

- **Small methodological flaws massively skew extrapolated exponents:** Excluding embedding parameters or mishandling LR warmup/decay flipped Kaplan's $N/D$ allocation far from Chinchilla's balanced scaling.
- **Training-optimal is almost never lifecycle-optimal:** Because inference compute over millions of users dwarfs training FLOPs, modern open models intentionally overtrain $5\text{–}10\times$ past Chinchilla ($100\text{–}200+$ tokens/param) to serve smaller, cheaper checkpoints.
- **IsoFLOP curves generalize cleanly beyond dense LLMs:** Fixing $C$ and scanning $N$ (Method 2) directly maps compute-optimal architectures for MoEs (Abnar et al. 2025) and diffusion models without fragile 5-parameter nonlinear fits.
- **Smooth pretraining loss does not guarantee smooth downstream scaling:** Cross-entropy obeys clean power laws, yet downstream task metrics (Tay et al. 2023) can exhibit sudden jumps, noise, or non-monotonicity—so scaling laws act as *guides*, not guarantees.

*Based on Stanford CS336 Spring 2026 Lecture 9 (`lectures/lecture_09.pdf`) and public Stanford Online recording.*
