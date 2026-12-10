# Evaluation: Perplexity, Benchmarks, and Validity

**CS336 Spring 2026 · Part IV (Evaluation & Data)** · [中文版](../zh/12-evaluation.md)  
[Recording: Lecture 12](https://www.youtube.com/watch?v=JpAxdTWQJxM) · [Lecture script](../../lectures/lecture_12.py)

Review first: [Scaling laws basics](09-scaling-laws-basics.md).

> **Main idea:** Evaluation is the non-mechanical translation of abstract constructs ("intelligence," "helpfulness," "safety") into concrete metrics; because benchmarks saturate quickly and web-scale pretraining blurs train-test splits, valid evaluation requires explicitly separating **methods vs. systems (`LM + scaffold`)**, auditing harnesses, and guarding against judge bias and contamination.

## Core metrics: perplexity and Elo pairwise ratings

Perplexity measures how well model distribution $p$ predicts held-out data $D$ (minimized iff $p$ equals the true distribution $t$), while open-ended chat arenas fit a **Bradley-Terry / Elo** pairwise win model via MLE:

$$
\boxed{
\operatorname{PPL}(p,D)=\left(\frac{1}{p(D)}\right)^{1/|D|},\qquad
P(A\text{ beats }B)=\frac{1}{1+10^{(\mathrm{Elo}_B-\mathrm{Elo}_A)/400}}
}
$$

- **Conditional perplexity** evaluates only relevant response tokens $p(\text{response}\mid\text{prompt})^{1/|\text{response}|}$ so boilerplate prompt text does not dilute signal.

## Six benchmark families and 2025–2026 evolution

| Family | Key benchmarks (incl. 2025–2026) | Primary signal | Failure modes & mitigations |
| --- | --- | --- | --- |
| **1. Perplexity / Cloze** | PTB, WikiText-103, 1BW, LAMBADA, HellaSwag | Smooth scaling laws; tests $p(x)$ directly | Requires valid normalized probs; weak tie to real user utility |
| **2. Harder Exams** | MMLU $\to$ MMLU-Pro (10-way CoT) $\to$ GPQA (PhD) $\to$ **HLE** (2500 multimodal Qs) | Unambiguous grading, scalable difficulty | Rapid saturation; tests static knowledge over real workflows |
| **3. Open-Ended Chat** | **Arena AI** (Chatbot Arena), AlpacaEval 1/2, WildBench | Real prompts, pairwise human/LLM preference | Length & style bias (AlpacaEval 2 regresses out length; WildBench uses checklists) |
| **4. Agentic Execution** | SWE-Bench Verified, **Terminal-Bench 2.0** (Jan 2026), CyBench, MLEBench | Multi-turn tool use & executable verification | Benchmarks **`LM + scaffold`** jointly; weak unit tests invite exploits (audit with **Docent** / **Platinum**) |
| **5. Pure Reasoning & Realism** | **ARC-AGI-1/2/3** (Mar 2026 interactive); **GDPVal** (44 occupations), **MedHELM**, **Clio** | Novel generalization & real-world ecological validity | Balancing realistic user logs against privacy (Clio) |
| **6. Safety & Dual-Use** | HarmBench, AIR-Bench (314 risks), GCG jailbreaks, **Mythos** | Policy compliance & adversarial robustness | Norms vary by context; offensive/defensive cyber dual-use |

![Left: the six LLM evaluation families trading smooth signal against real-world ecological validity. Right: Bradley-Terry / Elo win probability curve and four contamination mitigation routes.](../figures/12-evaluation-landscape.png)

*Original illustration.*

## Validity, contamination, and methods vs. systems

- **Four contamination mitigations:** (1) Statistical detection via data exchangeability; (2) Provider train-test overlap disclosure; (3) Rolling/fresh evals (LiveCodeBench, UncheatableEval); (4) Private evals (internal codebases, personal text—cleanest for perplexity, hardest to share publicly).
- **Methods vs. Models/Systems:** Evaluating a **method** fixes data and compute (e.g., Karpathy's **NanoGPT speedrun**: fixed validation loss target on fixed data) to isolate algorithmic progress; evaluating a **model/system** allows arbitrary data, post-training, and agent scaffolds (Deep Agents 2.0: explicit planning, hierarchical sub-agents, persistent file memory) to guide deployment choices.

## Core insights

- **Benchmarks evolve along three axes as models saturate:** Harder academic exams (MMLU $\to$ HLE), real-world occupational validity (GDPVal, MedHELM, Clio), and shifting from *what models say* (chat) to *what models execute* (agentic code/terminals + interactive ARC-AGI-3).
- **Pairwise judges are systematically biased unless debiased:** Both humans (sycophancy, formatting) and LLM judges (verbosity) reward style over substance—making length-controlled regression (AlpacaEval 2.0) and rubric checklists (WildBench) mandatory.
- **Agentic benchmarks score `LM + scaffold`, not raw weights:** Explicit planning, tool schemas, and context engineering move scores dramatically, and buggy harnesses silently inflate leaderboards unless trace-audited (SWE-Bench Verified, Platinum Benchmarks, Docent).
- **There is no single "true" benchmark:** Every evaluation must state its goal (method comparison vs. deployment selection) and inspect actual failure traces rather than chasing aggregate leaderboard numbers blindly.

*Based on Stanford CS336 Spring 2026 Lecture 12 (`lectures/lecture_12.py`) and public Stanford Online recording.*
