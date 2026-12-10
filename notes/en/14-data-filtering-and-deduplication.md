# Pretraining Data II: Filtering, Deduplication, and Mixing

**CS336 Spring 2026 · Part IV (Evaluation & Data)** · [中文版](../zh/14-data-filtering-and-deduplication.md)  
[Recording: Lecture 14](https://www.youtube.com/watch?v=5sxHosTLPF8) · [Lecture script](../../lectures/lecture_14.py) · [Assignment 4: Data](../../asst4/README.md)

Review first: [Pretraining data I](13-data-sources-and-datasets.md).

> **Main idea:** Trillion-token data engineering relies on **linear-time probabilistic algorithms** (fast classifiers, MinHash + LSH) and **scale-consistent proxy experiments** (simulated epoching, scale-aware filtering thresholds) so small-scale curation decisions do not overfit when scaled up.

## Transformation and quality filtering

Raw HTML and PDFs require faithful extraction (`trafilatura`/`resiliparse`/`jusText`; **FinePDFs** uses VLM-based RolmOCR / Docling on recrawled PDFs). Filtering casts curation as scoring raw corpus $R$ against a high-quality target $T$:

- **Generative scoring (KenLM):** $\text{score}(x) = p_T(x)$ (e.g., OpenMathText filters ProofPile KenLM $\text{PPL}<15000$ + LaTeX rules + fastText to yield 14.7B tokens where a 1.4B model beats $20\times$ unfiltered data).
- **Discriminative scoring (fastText / distilled LLM):** $\text{score}(x) = p(T\mid x)$ — fastText handles 176-language ID and quality scoring at CPU speed; **phi-1** distilled GPT-4 educational scores onto a random forest; **GPT-3** used stochastic Pareto retention ($\text{Pareto}(\alpha=9) > 1-\text{score}(x)$) to preserve tail diversity.
- **Scale-dependent threshold:** Tight filtering (`dclm`, 98M unique tokens) wins early but overfits sharply once training runs multi-epoch; looser thresholds (`med_quality`, unfiltered `resiliparse`) win at larger token budgets.

## Deduplication: exact hashing, MinHash, and LSH

Web crawls contain extreme duplication (e.g., one C4 product description repeated 61,036 times), inflating memorization and wasting compute. Exact dedup hashes items with fast non-cryptographic hashes (**MurmurHash**, CityHash—never slow SHA-256) in MapReduce. Near-deduplication scales $O(N^2)$ pairwise Jaccard comparisons down to **$O(N)$** via **MinHash + Locality Sensitive Hashing (LSH)**:

$$
\boxed{
\Pr\big[h_{\min}(A)=h_{\min}(B)\big] = \operatorname{Jaccard}(A,B) = \frac{|A\cap B|}{|A\cup B|},\qquad
P(\text{collide}\mid s) = 1 - (1 - s^r)^b,\qquad
t = \left(\frac{1}{b}\right)^{1/r}
}
$$

Partitioning $n = b\cdot r$ MinHash signatures into $b$ bands of $r$ rows (AND within each band, OR across bands) creates a sharp S-curve phase transition around $t=(1/b)^{1/r}$, where $P(\text{collide}\mid t)\approx 1-1/e\approx 0.632$ (e.g., Lee et al. 2022: $b=20, r=450\implies t\approx 0.9934$). Increasing $r$ shifts the threshold right and sharpens it; increasing $b$ shifts it left.

![Left: MinHash + LSH collision S-curve shifting with (b, r) around threshold t = (1/b)^(1/r). Right: scale-dependent filtering showing aggressive filters overfitting via repetition while larger unique pools keep improving.](../figures/14-minhash-lsh-mixing.png)

*Original illustration.*

## Data mixing, simulated epoching, and agentic synthetic data

Mixing weights $p(s)$ across domains determine how many epochs each finite source of size $N_s$ is repeated: $\text{epochs}(s) = p(s)\cdot N_{\mathrm{train}}/N_s$. Naively upweighting a scarce 10B-token source to $p=0.5$ on a 1T-token run causes **50 epochs** of overfitting!

- **Mixing algorithms:** Temperature sampling ($p(s)\propto N_s^\alpha$); **UniMax** (caps max epochs $C$ per source); regression-based optimizers (**RegMix** LightGBM, **DML**, **AutoScale**, **BiMix**, **CLIMB**, and **OlmixBase** [2026] with per-task log-linear regression + explicit repetition constraints).
- **Simulated Epoching (2025):** Downsamples every source capacity by $\rho = N_{\mathrm{small}}/N_{\mathrm{large}}$ during small proxy runs so proxy epoch counts match trillion-token reality.
- **2025–2026 synthetic reasoning & agentic SFT:** **OpenThoughts** (1.2M traces, 16 rollouts/prompt; surprisingly **QwQ-32B** proved a better teacher than stronger DeepSeek-R1!); **SWE-smith** (50K bug-injected tasks); **SWE-rebench** (21K executable Python PR tasks); **SWE-Zero** (300K $\to$ 12M **non-executable** PR trajectories distilled from Qwen3-Coder-480B / `mini-coder-1.7b`, stripping future git commits to prevent "git hacking").

## Core insights

- **No single quality threshold is universally optimal:** Optimal filtering loosens monotonically with training token budget because repeating scarce "top 1%" data causes multi-epoch overfitting.
- **MinHash + LSH converts quadratic near-dedup into a tunable linear-time filter:** Choosing $(b,r)$ directly sets both the similarity cutoff $t=(1/b)^{1/r}$ and false-positive/false-negative sharpness.
- **Proxy data mixing breaks without simulated epoching:** Small proxy runs never exhaust scarce high-quality domains unless source sizes are scaled down proportionally by $N_{\mathrm{small}}/N_{\mathrm{large}}$.
- **Stronger model $\ne$ better distillation teacher, and execution is optional at scale:** Teacher trace style matters more than peak teacher accuracy (QwQ-32B $>$ R1 in OpenThoughts), and frontier models' internal code world models allow scaling SWE-Zero to millions of trajectories without Docker execution overhead.

*Based on Stanford CS336 Spring 2026 Lecture 14 (`lectures/lecture_14.py`) and public Stanford Online recording.*
