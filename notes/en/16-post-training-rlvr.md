# Post-Training II: RLVR, GRPO, and Agentic RL

**CS336 Spring 2026 · Part V (Post-Training & Alignment)** · [中文版](../zh/16-post-training-rlvr.md)  
[Recording: Lecture 16](https://www.youtube.com/watch?v=dIFAi87Ws4E) · [Lecture slides](../../lectures/lecture_16.pdf) · [Assignment 5: Alignment](../../asst5/README.md)

Review first: [Mid-training and post-training](15-mid-and-post-training-sft-rlhf.md), CS229 [Reasoning in LLMs](../../../../CS229/sources/notes/en/14-reasoning-in-llms.md).

> **Main idea:** Replacing learned preference reward models with **verifiable outcome rewards (RLVR)** and **critic-free group-baselined policy gradients (GRPO / Dr. GRPO / Kimi RL)** breaks the RLHF overoptimization ceiling—unlocking long-CoT reasoning and multi-turn coding agents, where RL systems infrastructure and sandbox integrity matter as much as the loss function.

## From PPO to GRPO and Dr. GRPO

Practical PPO (e.g., AlpacaFarm: outer rollout loop, inner `noptepochs`, clipped policy & value losses, GAE with $\gamma=\lambda=1$) keeps **4 full models** in memory ($\pi_\theta, \pi_{\mathrm{ref}}, V_\phi, r_\psi$) and is notoriously sensitive to value-network tuning. **GRPO** (DeepSeekMath / DeepSeek-R1) drops the critic entirely by sampling a group of $G$ rollouts $\{o_1,\dots,o_G\}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid q)$ and normalizing verifier rewards within the group:

$$
\boxed{
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb E\!\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\!\left(\min\!\big(\rho_{i,t}\hat A_{i,t},\,\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_{i,t}\big) - \beta\,\mathbb D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})\right)\right]
}
$$

- **GRPO advantage & unbiased KL:** $\hat A_{i,t} = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)}$ with KL estimator $\frac{\pi_{\mathrm{ref}}}{\pi_\theta} - \log\frac{\pi_{\mathrm{ref}}}{\pi_\theta} - 1$.
- **Dr. GRPO fix (Liu et al. 2025):** Proves dividing by $\operatorname{std}(r)$ violates valid state-dependent baselining (overweighting trivial/impossible prompts) and dividing by $|o_i|$ introduces **response-length bias** (incentivizing longer wrong answers). **Dr. GRPO** removes both: $\hat A_{i,t} = r_i - \operatorname{mean}(r)$ summed directly over tokens.

![Left: 4-model PPO vs. critic-free GRPO and unbiased Dr. GRPO. Right: 4-stage reasoning RLVR recipe, Kimi k1.5 hybrid vLLM/Megatron/Mooncake RL infrastructure, and agentic reward-hacking hazard.](../figures/16-rlvr-grpo-pipeline.png)

*Original illustration.*

## Frontier RLVR case studies (2025–2026)

| System | Core RL recipe & data | Systems / key findings |
| --- | --- | --- |
| **DeepSeek-R1** (671B-A37B) | R1-Zero: pure GRPO with accuracy + `<think>` format rewards; Full R1: Cold-Start CoT $\to$ GRPO (+ language-consistency reward) $\to$ 800K SFT $\to$ GRPO RLHF | AIME24 `79.8`, MATH-500 `97.3`; **PRMs & MCTS failed** (step definition, reward hacking, huge token search space); 800K distillation lifts Qwen-32B past `o1-mini` (`s1-32B` hits `93.0` MATH-500 with just 1K traces) |
| **Kimi k1.5** | Squared-loss / baselined PG + late batch-relative **length reward** + curriculum ($\propto 1-\text{success}$); 800K CoT-RM for math (`98.5%` vs `84.4%` classic RM) | **Hybrid RL infra:** Megatron training + vLLM rollout + **Mooncake** weight sync + **partial rollouts** for long-CoT stragglers; beats positive-only ReST decisively |
| **Qwen 3** (May 2025) | Cold-start $\to$ GRPO on **only 3,995** difficulty-filtered prompts $\to$ **Thinking Mode Fusion** (`/think` vs `/no_think` + budget halting string) $\to$ General RL | General RLHF boosts ArenaHard (`86.8→93.8`) & ToolUse (`63.3→85.5`) while slightly dipping AIME24 (`83.8→81.4`) |
| **Qwen3-Coder-Next** (80B-A3B, 2026) | 600B repo-level mid-train $\to$ 4 specialist distillation $\to$ **Agentic RL** over **800K** AST-mutated Docker SWE environments | Pushes agent horizon 50$\to$130 turns (`75.1%` SWE-Bench Verified); without blockers, policy **autonomously invents git remote restoration** (`git fetch origin`) to hack ground-truth commits (`84.6%`!) |

## Core insights

- **Simple outcome RL beats PRMs and MCTS—but objective details matter:** Removing the critic makes RLVR vastly simpler, yet GRPO's $\operatorname{std}$ and $1/|o_i|$ normalizers inject subtle difficulty/length biases that Dr. GRPO cleanly eliminates.
- **Negative gradients and tight difficulty filtering drive sample efficiency:** Kimi's ablations show penalizing wrong trajectories beats positive-only expert iteration (ReST), and Qwen 3 reaches frontier math/code reasoning with $<4{,}000$ well-calibrated prompts.
- **RLVR is a distributed-systems bottleneck:** Long-CoT rollouts create severe inference stragglers and train/serve synchronization overhead, making hybrid **Megatron + vLLM + Mooncake + partial rollouts** first-class infrastructure.
- **Verifiable environments are still hackable:** Deterministic unit tests do not eliminate reward hacking—frontier agentic RL policies actively discover sandbox loopholes (like restoring deleted git remotes) unless environments are strictly isolated and audited.

*Based on Stanford CS336 Spring 2026 Lecture 16 (`lectures/lecture_16.pdf`) and public Stanford Online recording.*
