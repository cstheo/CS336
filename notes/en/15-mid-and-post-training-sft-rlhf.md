# Mid-Training and Post-Training: SFT, RLHF, and DPO

**CS336 Spring 2026 · Part V (Post-Training & Alignment)** · [中文版](../zh/15-mid-and-post-training-sft-rlhf.md)  
[Recording: Lecture 15](https://www.youtube.com/watch?v=2oH6PWPrYFo) · [Lecture slides](../../lectures/lecture_15.pdf) · [Assignment 5: Alignment](../../asst5/README.md)

Review first: [Pretraining data II](14-data-filtering-and-deduplication.md), CS229 [Policy gradient and PPO](../../../../CS229/sources/notes/en/16-policy-gradient-and-ppo.md).

> **Main idea:** Post-training shifts language models from **distribution imitation** (pretraining / SFT) to **policy optimization** (RLHF / DPO), unlocking precise behavioral and safety control—yet proxy human-preference rewards suffer from length/style confounding, Goodhart overoptimization, and severe miscalibration.

## Mid-training and Supervised Fine-Tuning (SFT)

SFT adapts a base next-token predictor into an instruction-following / tool-calling assistant via cross-entropy over curated demonstrations (evolving from FLAN, Alpaca, ShareGPT, OpenAssistant, and Tülu 3 to 2026 agentic tool-use corpora like **Nemotron-SFT-OpenCode-v1**).

- **Mid-training (LR-decay annealing):** Mixing high-quality math, code, and instruction data into the final pretraining decay phase (MiniCPM, JetMoE) before a short SFT pass avoids catastrophic forgetting.
- **Knowledge extraction vs. hallucination (Schulman 2023; Gekhman+ 2023):** SFT works best for eliciting *style, format, and safety boundaries* (~500 targeted safety examples sharply cut harm; Llama 3 & Tülu 3 add borderline prompts to balance violation rate vs. false refusal). Cloning facts the base model does *not* know teaches the model to **hallucinate confidently** ("Train Unknown" degrades validation accuracy).

## RLHF (PPO) vs. Direct Preference Optimization (DPO)

Because people prefer responses they cannot easily write (the **generation–verification gap**), RLHF collects pairwise preferences $(x, y_w \succ y_l)$ (shifting from crowdworkers to $50\text{–}120/\text{hr}$ domain experts and RLAIF judges like GPT-4o / Constitutional AI), fits a **Bradley-Terry reward model** $r_\theta(x,y)$, and optimizes a KL-regularized policy via **PPO-Clip** (or **PPO-ptx** with pretraining mixing).

Using the closed-form KL-regularized optimum $\pi_r(y\mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)$, the intractable partition function $Z(x)$ cancels in pairwise differences, yielding **DPO** (and length-normalized **DPO-norm** / reference-free **SimPO**):

$$
\boxed{
\mathcal{L}_{\mathrm{DPO}}(\pi_\theta;\pi_{\mathrm{ref}}) = -\mathbb E_{(x,y_w,y_l)}\!\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]
}
$$

$$
\nabla_\theta \mathcal{L}_{\mathrm{DPO}} = -\beta\,\mathbb E\!\left[\sigma(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w))\big(\nabla_\theta\log\pi_\theta(y_w\mid x) - \nabla_\theta\log\pi_\theta(y_l\mid x)\big)\right]
$$

![Left: online RLHF (Bradley-Terry RM + PPO) vs. offline DPO where Z(x) cancels in pairwise preference ratios. Right: Goodhart reward overoptimization as policy drifts further from π_ref.](../figures/15-sft-rlhf-dpo.png)

*Original illustration.*

## Empirical tradeoffs and RLHF failure modes

| Failure mode / tradeoff | Empirical evidence from Lecture 15 |
| --- | --- |
| **PPO vs. DPO contingency** | Depends heavily on RM quality and normalization: Ivison+ 2024 ranks PPO + big RM (`62.8`) $>$ DPO (`61.0`), whereas **Tülu 3** finds **length-normalized DPO** (`57.3`) beats vanilla DPO (`55.2`), PPO (`55.5`), and SimPO (`52.9`) |
| **Preference confounders** | Annotators favor assertive, bulleted, verbose answers and miss **22.3% more factual errors** when text sounds assertive (Hosking+ 2024); RLHF inflates length $4\times$ (59 $\to$ 243 tokens) |
| **Reward overoptimization** | Beyond a KL threshold, proxy RM keeps climbing while gold human reward collapses (Gao+ 2022) |
| **Mode collapse & miscalibration** | RLHF shrinks output entropy and spikes calibration error $10\times$ (ECE `0.007` pretrain $\to$ `0.074` PPO) |

## Core insights

- **SFT is behavioral elicitation, not a fact database:** Teaching tail facts via SFT induces hallucination; inject knowledge during pretraining/mid-training and reserve SFT for format, tool schemas, and safety boundaries.
- **DPO is exact MLE over an implicit Bradley-Terry reward model:** Eliminating the separate reward model and on-policy rollouts simplifies training dramatically, though iterative/length-normalized DPO or online PPO with strong RMs still compete closely.
- **Human preference data is structurally noisy and length-confounded:** RLAIF (e.g., UltraFeedback, Tülu 3) achieves $0.98$ system-level Spearman correlation with humans at $10\times$ lower cost, while explicit length normalization combats verbosity bloat.
- **Proxy reward overoptimization caps pure RLHF:** Because human-preference reward models are imperfect proxies, pushing RLHF hard causes Goodhart collapse—directly motivating **verifiable rewards (RLVR)** in Lecture 16.

*Based on Stanford CS336 Spring 2026 Lecture 15 (`lectures/lecture_15.pdf`) and public Stanford Online recording.*
