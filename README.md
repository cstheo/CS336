# CS336: Language Modeling from Scratch

Course materials and assignments for **Stanford CS336 (Spring 2026)**, taught by Tatsunori Hashimoto and Percy Liang.

- **Course Website:** [cs336.stanford.edu](https://cs336.stanford.edu/) (previous offerings: [Spring 2025](https://cs336.stanford.edu/spring2025/), [Spring 2024](https://cs336.stanford.edu/spring2024/))
- **Official GitHub Organization:** [github.com/stanford-cs336](https://github.com/stanford-cs336)
- **YouTube Playlists:** [Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) · [Spring 2025](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_)

## Repository Layout

- `notes/` — Symmetric bilingual (`en/` & `zh/`) study notes for Lectures 01–17 with 17 shared diagrams in `notes/figures/` ([Bilingual Portal](notes/README.md) · [English](notes/en/README.md) · [中文版](notes/zh/README.md)).
- `lectures/` — Official executable Python lectures (`lecture_XX.py`), non-executable PDF slides (`lecture_XX.pdf`), pre-rendered traces (`var/traces/`), and lecture assets (`stanford-cs336/lectures`).
- `asst1/` — Assignment 1: Basics (`stanford-cs336/assignment1-basics`).
- `asst2/` — Assignment 2: Systems (`stanford-cs336/assignment2-systems`).
- `asst3/` — Assignment 3: Scaling (`stanford-cs336/assignment3-scaling`).
- `asst4/` — Assignment 4: Data (`stanford-cs336/assignment4-data`).
- `asst5/` — Assignment 5: Alignment and Reasoning RL (`stanford-cs336/assignment5-alignment`).

## Assignments

| # | Topic | Handout | Starter Code | Upstream |
| --- | --- | --- | --- | --- |
| 1 | Basics (BPE tokenizer, Transformer LM, AdamW, training loop) | [PDF](asst1/cs336_assignment1_basics.pdf) | [asst1/](asst1/README.md) | [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics) |
| 2 | Systems (profiling, Triton FlashAttention-2, distributed DDP/ZeRO) | [PDF](asst2/cs336_assignment2_systems.pdf) | [asst2/](asst2/README.md) | [assignment2-systems](https://github.com/stanford-cs336/assignment2-systems) |
| 3 | Scaling (scaling laws and compute-optimal projection) | [PDF](asst3/cs336_assignment3_scaling.pdf) | [asst3/](asst3/README.md) | [assignment3-scaling](https://github.com/stanford-cs336/assignment3-scaling) |
| 4 | Data (Common Crawl extraction, filtering, deduplication) | [PDF](asst4/cs336_assignment4_data.pdf) | [asst4/](asst4/README.md) | [assignment4-data](https://github.com/stanford-cs336/assignment4-data) |
| 5 | Alignment and Reasoning RL (SFT, GRPO/RLVR; optional DPO/safety) | [Main](asst5/cs336_spring2026_assignment5_alignment.pdf) · [Optional](asst5/cs336_spring2026_assignment5_supplement_safety_rlhf.pdf) | [asst5/](asst5/README.md) | [assignment5-alignment](https://github.com/stanford-cs336/assignment5-alignment) |

## Lectures (Spring 2026)

| # | Date | Topic | Instructor | Material | Recording |
| --- | --- | --- | --- | --- | --- |
| 1 | Mon Mar 30 | Overview, tokenization | Percy Liang | [lecture_01.py](lectures/lecture_01.py) | [YouTube](https://www.youtube.com/watch?v=JuoVZkPBiKk) |
| 2 | Wed Apr 1 | PyTorch (`einops`), resource accounting (FLOPs, memory, arithmetic intensity) | Percy Liang | [lecture_02.py](lectures/lecture_02.py) | [YouTube](https://www.youtube.com/watch?v=kuYAsz7zspQ) |
| 3 | Mon Apr 6 | Architectures, hyperparameters | Tatsunori Hashimoto | [lecture_03.pdf](lectures/lecture_03.pdf) | [YouTube](https://www.youtube.com/watch?v=lVynu4bo1rY) |
| 4 | Wed Apr 8 | Attention alternatives and mixture of experts | Tatsunori Hashimoto | [lecture_04.pdf](lectures/lecture_04.pdf) | [YouTube](https://www.youtube.com/watch?v=cKSwj_qZ8Jg) |
| 5 | Mon Apr 13 | GPUs, TPUs | Tatsunori Hashimoto | [lecture_05.pdf](lectures/lecture_05.pdf) | [YouTube](https://www.youtube.com/watch?v=izZba4UA7iY) |
| 6 | Wed Apr 15 | Kernels, Triton, XLA | Percy Liang | [lecture_06.py](lectures/lecture_06.py) | [YouTube](https://www.youtube.com/watch?v=xnDHaNUvHBg) |
| 7 | Mon Apr 20 | Parallelism (part 1) | Percy Liang | [lecture_07.py](lectures/lecture_07.py) | [YouTube](https://www.youtube.com/watch?v=SzpOcwdIL0Y) |
| 8 | Wed Apr 22 | Parallelism (part 2) | Tatsunori Hashimoto | [lecture_08.pdf](lectures/lecture_08.pdf) | [YouTube](https://www.youtube.com/watch?v=6-cXp-aOmdg) |
| 9 | Mon Apr 27 | Scaling laws (part 1) | Tatsunori Hashimoto | [lecture_09.pdf](lectures/lecture_09.pdf) | [YouTube](https://www.youtube.com/watch?v=Q15rhEWZPQ4) |
| 10 | Wed Apr 29 | Inference | Percy Liang | [lecture_10.py](lectures/lecture_10.py) | [YouTube](https://www.youtube.com/watch?v=EfM546A79aM) |
| 11 | Mon May 4 | Scaling laws (part 2) | Tatsunori Hashimoto | [lecture_11.pdf](lectures/lecture_11.pdf) | [YouTube](https://www.youtube.com/watch?v=vTfEyOyzV9E) |
| 12 | Wed May 6 | Evaluation | Percy Liang | [lecture_12.py](lectures/lecture_12.py) | [YouTube](https://www.youtube.com/watch?v=JpAxdTWQJxM) |
| 13 | Mon May 11 | Data (sources, datasets) | Percy Liang | [lecture_13.py](lectures/lecture_13.py) | [YouTube](https://www.youtube.com/watch?v=-qm0ln33G24) |
| 14 | Wed May 13 | Data (filtering, deduplication, mixing, synthetic data) | Percy Liang | [lecture_14.py](lectures/lecture_14.py) | [YouTube](https://www.youtube.com/watch?v=5sxHosTLPF8) |
| 15 | Mon May 18 | Mid/post-training (SFT/RLHF) | Tatsunori Hashimoto | [lecture_15.pdf](lectures/lecture_15.pdf) | [YouTube](https://www.youtube.com/watch?v=2oH6PWPrYFo) |
| 16 | Wed May 20 | Post-training — RLVR | Tatsunori Hashimoto | [lecture_16.pdf](lectures/lecture_16.pdf) | [YouTube](https://www.youtube.com/watch?v=dIFAi87Ws4E) |
| 17 | Wed May 27 | Alignment — multimodality | Percy Liang | [lecture_17.py](lectures/lecture_17.py) | [YouTube](https://www.youtube.com/watch?v=26FtD08ZpOU) |
| 18 | Mon Jun 1 | Guest lecture: Daniel Selsam | Daniel Selsam | — | — |
| 19 | Wed Jun 3 | Guest lecture: Dan Fu | Dan Fu | — | [YouTube](https://www.youtube.com/watch?v=9EEm4iMAF5s) |

## Upstream Snapshots

- `stanford-cs336/lectures` @ `de53a9f`
- `stanford-cs336/assignment1-basics` @ `a158843`
- `stanford-cs336/assignment2-systems` @ `ca8bc81`
- `stanford-cs336/assignment3-scaling` @ `03e9372`
- `stanford-cs336/assignment4-data` @ `0555bea`
- `stanford-cs336/assignment5-alignment` @ `c2734a2`
