# CS336 Spring 2026 Study Notes (English)

**Instructors:** Tatsunori Hashimoto & Percy Liang · [中文索引](../zh/README.md)  
**Official Materials:** [CS336 Spring 2026 Website](https://cs336.stanford.edu/) · [Course Repo Overview](../../README.md) · [YouTube Playlist (Spring 2026)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)

> **Study priority for AI Infra (`PLAN.md` W2–W4):** Prioritize the 9 lessons marked **`★ Core`** (`01–08`, `10` — aligned with Assignments 1 & 2: Basics, Triton FlashAttention, Profiling, and DDP/ZeRO), then skim `09` and `11–17` (`Context`) for scaling, data pipelines, RLVR, and multimodal systems breadth.

## Complete Lecture Notes Map (Lectures 01–17)

| # | Part | Topic (English) | 中文版 | Material | Spring 2026 Recording | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | I · Foundations & Arch | [Overview & Tokenization (BPE)](01-overview-and-tokenization.md) | [中文](../zh/01-overview-and-tokenization.md) | [lecture_01.py](../../lectures/lecture_01.py) | [L1](https://www.youtube.com/watch?v=JuoVZkPBiKk) | ★ Core (W2) |
| 02 | I · Foundations & Arch | [PyTorch (`einops`) & Resource Accounting](02-pytorch-and-resource-accounting.md) | [中文](../zh/02-pytorch-and-resource-accounting.md) | [lecture_02.py](../../lectures/lecture_02.py) | [L2](https://www.youtube.com/watch?v=kuYAsz7zspQ) | ★ Core (W2) |
| 03 | I · Foundations & Arch | [Transformer Architectures & Hyperparameters](03-architectures-and-hyperparameters.md) | [中文](../zh/03-architectures-and-hyperparameters.md) | [lecture_03.pdf](../../lectures/lecture_03.pdf) | [L3](https://www.youtube.com/watch?v=lVynu4bo1rY) | ★ Core (W2) |
| 04 | I · Foundations & Arch | [Attention Alternatives & Mixture of Experts](04-attention-alternatives-and-moe.md) | [中文](../zh/04-attention-alternatives-and-moe.md) | [lecture_04.pdf](../../lectures/lecture_04.pdf) | [L4](https://www.youtube.com/watch?v=cKSwj_qZ8Jg) | ★ Core (W2) |
| 05 | II · Systems & Parallel | [GPUs, TPUs & Hardware Performance](05-gpus-and-tpus.md) | [中文](../zh/05-gpus-and-tpus.md) | [lecture_05.pdf](../../lectures/lecture_05.pdf) | [L5](https://www.youtube.com/watch?v=izZba4UA7iY) | ★ Core (W3) |
| 06 | II · Systems & Parallel | [Kernels, Triton & Profiling](06-kernels-triton-and-xla.md) | [中文](../zh/06-kernels-triton-and-xla.md) | [lecture_06.py](../../lectures/lecture_06.py) | [L6](https://www.youtube.com/watch?v=xnDHaNUvHBg) | ★ Core (W3) |
| 07 | II · Systems & Parallel | [Parallelism Basics: Collectives & Interconnects](07-parallelism-basics.md) | [中文](../zh/07-parallelism-basics.md) | [lecture_07.py](../../lectures/lecture_07.py) | [L7](https://www.youtube.com/watch?v=SzpOcwdIL0Y) | ★ Core (W3) |
| 08 | II · Systems & Parallel | [Parallelism Deep Dive: ZeRO, TP+SP, PP, CP, EP & 4D](08-parallelism-deep-dive.md) | [中文](../zh/08-parallelism-deep-dive.md) | [lecture_08.pdf](../../lectures/lecture_08.pdf) | [L8](https://www.youtube.com/watch?v=6-cXp-aOmdg) | ★ Core (W3) |
| 09 | III · Scaling & Inference | [Scaling Laws Basics: Chinchilla & Overtraining](09-scaling-laws-basics.md) | [中文](../zh/09-scaling-laws-basics.md) | [lecture_09.pdf](../../lectures/lecture_09.pdf) | [L9](https://www.youtube.com/watch?v=Q15rhEWZPQ4) | Context (W4) |
| 10 | III · Scaling & Inference | [Inference Systems: KV Cache, Roofline & Serving](10-inference.md) | [中文](../zh/10-inference.md) | [lecture_10.py](../../lectures/lecture_10.py) | [L10](https://www.youtube.com/watch?v=EfM546A79aM) | ★ Core (W4) |
| 11 | III · Scaling & Inference | [Scaling Laws in Practice: WSD, μP & Frontier Recipes](11-scaling-laws-details.md) | [中文](../zh/11-scaling-laws-details.md) | [lecture_11.pdf](../../lectures/lecture_11.pdf) | [L11](https://www.youtube.com/watch?v=vTfEyOyzV9E) | Context (W4) |
| 12 | IV · Evaluation & Data | [Evaluation: Perplexity, Benchmarks & Validity](12-evaluation.md) | [中文](../zh/12-evaluation.md) | [lecture_12.py](../../lectures/lecture_12.py) | [L12](https://www.youtube.com/watch?v=JpAxdTWQJxM) | Context (W4) |
| 13 | IV · Evaluation & Data | [Pretraining Data I: Sources, Datasets & Copyright](13-data-sources-and-datasets.md) | [中文](../zh/13-data-sources-and-datasets.md) | [lecture_13.py](../../lectures/lecture_13.py) | [L13](https://www.youtube.com/watch?v=-qm0ln33G24) | Context (W4) |
| 14 | IV · Evaluation & Data | [Pretraining Data II: Filtering, Deduplication & Mixing](14-data-filtering-and-deduplication.md) | [中文](../zh/14-data-filtering-and-deduplication.md) | [lecture_14.py](../../lectures/lecture_14.py) | [L14](https://www.youtube.com/watch?v=5sxHosTLPF8) | Context (W4) |
| 15 | V · Post-Training & Align | [Mid-Training & Post-Training: SFT, RLHF & DPO](15-mid-and-post-training-sft-rlhf.md) | [中文](../zh/15-mid-and-post-training-sft-rlhf.md) | [lecture_15.pdf](../../lectures/lecture_15.pdf) | [L15](https://www.youtube.com/watch?v=2oH6PWPrYFo) | Context (W4) |
| 16 | V · Post-Training & Align | [Post-Training II: RLVR, GRPO & Agentic RL](16-post-training-rlvr.md) | [中文](../zh/16-post-training-rlvr.md) | [lecture_16.pdf](../../lectures/lecture_16.pdf) | [L16](https://www.youtube.com/watch?v=dIFAi87Ws4E) | Context (W4) |
| 17 | V · Post-Training & Align | [Multimodal Language Models](17-multimodal-models.md) | [中文](../zh/17-multimodal-models.md) | [lecture_17.py](../../lectures/lecture_17.py) | [L17](https://www.youtube.com/watch?v=26FtD08ZpOU) | Context (W4) |

*Note: Synthesized directly from Stanford CS336 Spring 2026 executable lecture scripts (`lectures/lecture_XX.py`), official PDF slide decks (`lectures/lecture_XX.pdf`), and public Stanford Online YouTube recordings, paired with original figures in `../figures/`.*
