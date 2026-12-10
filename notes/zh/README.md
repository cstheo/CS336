# CS336 Spring 2026 课程学习笔记（中文版）

**授课教师：** Tatsunori Hashimoto & Percy Liang · [English Index](../en/README.md)  
**官方资料：** [CS336 Spring 2026 官网](https://cs336.stanford.edu/) · [仓库总览](../../README.md) · [YouTube 官方播放列表（Spring 2026）](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)

> **结合 `PLAN.md` W2–W4 的 AI Infra 精读建议：** 优先吃透标注 **`★ 核心`** 的 9 讲（`01–08` 与 `10`，直连 Assignment 1 & 2 的 Transformer 基础、Triton FlashAttention、Profiling 与 DDP/ZeRO 实现），再快速通读 `09` 与 `11–17`（`视野`）补齐缩放定律、数据管线、RLVR 与多模态全局图景。

## 全课程章节笔记目录（Lectures 01–17）

| 编号 | 模块 | 专题（中文版） | English | 官方材料 | Spring 2026 录像 | 优先级 |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | I · 基础与架构 | [课程概览与分词算法（BPE）](01-overview-and-tokenization.md) | [EN](../en/01-overview-and-tokenization.md) | [lecture_01.py](../../lectures/lecture_01.py) | [L1](https://www.youtube.com/watch?v=JuoVZkPBiKk) | ★ 核心（W2） |
| 02 | I · 基础与架构 | [PyTorch（`einops`）与算力/显存资源核算](02-pytorch-and-resource-accounting.md) | [EN](../en/02-pytorch-and-resource-accounting.md) | [lecture_02.py](../../lectures/lecture_02.py) | [L2](https://www.youtube.com/watch?v=kuYAsz7zspQ) | ★ 核心（W2） |
| 03 | I · 基础与架构 | [现代 Transformer 架构与超参数](03-architectures-and-hyperparameters.md) | [EN](../en/03-architectures-and-hyperparameters.md) | [lecture_03.pdf](../../lectures/lecture_03.pdf) | [L3](https://www.youtube.com/watch?v=lVynu4bo1rY) | ★ 核心（W2） |
| 04 | I · 基础与架构 | [注意力变体与混合专家模型（MoE）](04-attention-alternatives-and-moe.md) | [EN](../en/04-attention-alternatives-and-moe.md) | [lecture_04.pdf](../../lectures/lecture_04.pdf) | [L4](https://www.youtube.com/watch?v=cKSwj_qZ8Jg) | ★ 核心（W2） |
| 05 | II · 系统与并行 | [GPU、TPU 架构与硬件性能模型](05-gpus-and-tpus.md) | [EN](../en/05-gpus-and-tpus.md) | [lecture_05.pdf](../../lectures/lecture_05.pdf) | [L5](https://www.youtube.com/watch?v=izZba4UA7iY) | ★ 核心（W3） |
| 06 | II · 系统与并行 | [算子融合、Triton 编程与性能剖析](06-kernels-triton-and-xla.md) | [EN](../en/06-kernels-triton-and-xla.md) | [lecture_06.py](../../lectures/lecture_06.py) | [L6](https://www.youtube.com/watch?v=xnDHaNUvHBg) | ★ 核心（W3） |
| 07 | II · 系统与并行 | [多卡并行基础：集合通信、互连层级与分布式原语](07-parallelism-basics.md) | [EN](../en/07-parallelism-basics.md) | [lecture_07.py](../../lectures/lecture_07.py) | [L7](https://www.youtube.com/watch?v=SzpOcwdIL0Y) | ★ 核心（W3） |
| 08 | II · 系统与并行 | [并行训练进阶：ZeRO、TP+SP、PP、CP、EP 与 4D 并行](08-parallelism-deep-dive.md) | [EN](../en/08-parallelism-deep-dive.md) | [lecture_08.pdf](../../lectures/lecture_08.pdf) | [L8](https://www.youtube.com/watch?v=6-cXp-aOmdg) | ★ 核心（W3） |
| 09 | III · 缩放与推理 | [缩放定律基础：Chinchilla 与算力最优训练](09-scaling-laws-basics.md) | [EN](../en/09-scaling-laws-basics.md) | [lecture_09.pdf](../../lectures/lecture_09.pdf) | [L9](https://www.youtube.com/watch?v=Q15rhEWZPQ4) | 视野（W4） |
| 10 | III · 缩放与推理 | [推理系统：KV Cache、Roofline 与动态服务优化](10-inference.md) | [EN](../en/10-inference.md) | [lecture_10.py](../../lectures/lecture_10.py) | [L10](https://www.youtube.com/watch?v=EfM546A79aM) | ★ 核心（W4） |
| 11 | III · 缩放与推理 | [缩放定律实践：WSD 调度、μP 迁移与前沿配方](11-scaling-laws-details.md) | [EN](../en/11-scaling-laws-details.md) | [lecture_11.pdf](../../lectures/lecture_11.pdf) | [L11](https://www.youtube.com/watch?v=vTfEyOyzV9E) | 视野（W4） |
| 12 | IV · 评测与数据 | [大模型评测：困惑度、基准体系与有效性](12-evaluation.md) | [EN](../en/12-evaluation.md) | [lecture_12.py](../../lectures/lecture_12.py) | [L12](https://www.youtube.com/watch?v=JpAxdTWQJxM) | 视野（W4） |
| 13 | IV · 评测与数据 | [预训练数据（上）：数据来源、演进史与版权合规](13-data-sources-and-datasets.md) | [EN](../en/13-data-sources-and-datasets.md) | [lecture_13.py](../../lectures/lecture_13.py) | [L13](https://www.youtube.com/watch?v=-qm0ln33G24) | 视野（W4） |
| 14 | IV · 评测与数据 | [预训练数据（下）：过滤、去重、配比与合成数据](14-data-filtering-and-deduplication.md) | [EN](../en/14-data-filtering-and-deduplication.md) | [lecture_14.py](../../lectures/lecture_14.py) | [L14](https://www.youtube.com/watch?v=5sxHosTLPF8) | 视野（W4） |
| 15 | V · 后训练与对齐 | [中训练与后训练：SFT、RLHF 与 DPO](15-mid-and-post-training-sft-rlhf.md) | [EN](../en/15-mid-and-post-training-sft-rlhf.md) | [lecture_15.pdf](../../lectures/lecture_15.pdf) | [L15](https://www.youtube.com/watch?v=2oH6PWPrYFo) | 视野（W4） |
| 16 | V · 后训练与对齐 | [可验证奖励强化学习：RLVR、GRPO 与 Agent RL](16-post-training-rlvr.md) | [EN](../en/16-post-training-rlvr.md) | [lecture_16.pdf](../../lectures/lecture_16.pdf) | [L16](https://www.youtube.com/watch?v=dIFAi87Ws4E) | 视野（W4） |
| 17 | V · 后训练与对齐 | [多模态基础模型：对比编码、VLM 与原生统一架构](17-multimodal-models.md) | [EN](../en/17-multimodal-models.md) | [lecture_17.py](../../lectures/lecture_17.py) | [L17](https://www.youtube.com/watch?v=26FtD08ZpOU) | 视野（W4） |

*说明：本套中英双语笔记严格基于 Stanford CS336 Spring 2026 官方可执行课堂脚本（`lectures/lecture_XX.py`）、PDF 幻灯片（`lectures/lecture_XX.pdf`）与 Stanford Online 公开录像整理，并配有 `../figures/` 原创双栏示意图。*
