# Pretraining Data I: Sources, Datasets, and Copyright

**CS336 Spring 2026 · Part IV (Evaluation & Data)** · [中文版](../zh/13-data-sources-and-datasets.md)  
[Recording: Lecture 13](https://www.youtube.com/watch?v=-qm0ln33G24) · [Lecture script](../../lectures/lecture_13.py) · [Assignment 4: Data](../../asst4/README.md)

Review first: [Evaluation](12-evaluation.md).

> **Main idea:** *Data does not fall from the sky*—pretraining quality is built through an engineering-heavy, legally constrained pipeline (`live web → crawl/dump → HTML extraction → filtering → deduplication`) that now serves as the primary competitive moat separating frontier language models.

## The three-stage data funnel and raw web sources

Modern LMs train across a funnel where **volume shrinks** while **quality rises**: **Pre-training** ($10\text{T–}36\text{T}$ tokens, e.g., Llama 3 15T, Qwen3 36T; OLMo 2) $\to$ **Mid-training** (high-quality STEM/code/long-context during LR decay; Dolmino) $\to$ **Post-training** (SFT/RLHF/RLVR; Tülu 3). Even open-weight releases increasingly withhold raw base models (e.g., Qwen3.5-397B-A17B instruct-only) and almost never disclose full training corpora due to competition and copyright exposure.

- **Primary raw sources (2026 snapshots):**
  - **Common Crawl:** 300B+ cumulative pages (April 2026 crawl: 2.19B pages, 372.2 TB). Raw **WARC** HTML archives vastly outperform lossy pre-extracted **WET** text: in DCLM ablations, `trafilatura` (`24.5` CORE) and `resiliparse` (`24.1`) beat WET (`20.7`) by $+3.4\text{–}3.8$ points.
  - **Wikipedia** (67M articles, 361 languages; vulnerable to pre-dump poisoning), **GitHub & Software Heritage** (420M+ repos / 28M public; hourly GitHub Archive PR events), and **arXiv** (~3M papers with LaTeX sources).
- **Access & legal boundaries:** Rising `robots.txt` / Cloudflare / ToS barriers ("Decline of Consent") shrink crawlable web supply. Under US Copyright Act (1976), protection is automatic upon fixation; training relies on either **licenses** (Creative Commons, commercial Reddit/Shutterstock/StackExchange deals) or **Fair Use (§107)**. In 2025 US summary judgments, *Bartz v. Anthropic* and *Kadrey v. Meta* treated training itself as fair use on specific records, while **pirated acquisition** (shadow libraries like LibGen/Books3) triggered catastrophic liability ($1.5B Anthropic settlement).

![Left: the three-stage LLM data funnel from trillion-token pretraining through mid-training to post-training. Right: empirical impact of HTML extraction and model-based quality filtering on DCLM CORE and Nemotron-CC MMLU.](../figures/13-pretraining-data-pipeline.png)

*Original illustration.*

## Evolution of pretraining corpora (2019–2025)

| Era / Corpus | Scale | Core curation leap |
| --- | --- | --- |
| **BERT / GPT-2 WebText / C4 (2019)** | 40 GB – 156B tok | Document-level text, Reddit karma proxy, manual C4 heuristics (punctuation, bad-words, drop `{`) |
| **CCNet (2019) / GPT-3 (2020)** | 400B tok | Wikipedia KenLM 5-gram perplexity filter; linear quality classifier `{WebText, Wiki, Books}` vs. CC |
| **The Pile (2021) / LLaMA (2023)** | 275B – 1.2T tok | 22 curated domains (`jusText`, arXiv, StackExchange, Books3); open replications RedPajama / SlimPajama |
| **RefinedWeb (2023) / FineWeb / Dolma (2024)** | 600B – 15T tok | "Web data is all you need": WARC + `trafilatura`, Gopher/C4 rules, MinHash/Bloom dedup, PII redaction |
| **DCLM (2024)** | 3.8T (from 240T) | **fastText classifier** trained on OpenHermes-2.5 + ELI5 positives vs. RefinedWeb (`30.2` CORE vs. `27.5` RefinedWeb) |
| **Nemotron-CC (2024)** | 6.3T (1.1T HQ) | Solves 90% over-filtering via `jusText` yield + classifier ensemble (Nemotron-340B + DCLM) + **synthetic rephrasing** (`59.0` MMLU vs. `42.9` FineWebEdu) |
| **The Stack v2 (2024) / Common Pile (2025)** | 3.1TB+ / 8TB | Linearized PR diffs + LLVM IR (Stack v2); strictly permissive-licensed **Comma v0.1-1T** (legally clean, token-starved) |

## Core insights

- **Raw WARC extraction beats WET permanently:** Lossy HTML-to-text strips structure and code/math formatting that downstream filtering cannot recover (`trafilatura`/`resiliparse` gain +3.8 CORE over WET; `jusText` maximizes token yield for trillion-token scales).
- **Model-based filtering won—then collided with token scarcity:** Instruction-seeded fastText classifiers (DCLM) crush heuristic rules, yet throwing away 90% of the web starves 15T–36T token runs—forcing **Nemotron-CC**'s combination of classifier ensembles and LLM synthetic rephrasing.
- **Copyright law separates *how you acquire data* from *training on it*:** 2025 summary judgments drew a sharp line between fair-use model training and illegal pirated downloads, while purely permissive corpora (Common Pile) still trail frontier models on token volume.

*Based on Stanford CS336 Spring 2026 Lecture 13 (`lectures/lecture_13.py`) and public Stanford Online recording.*
