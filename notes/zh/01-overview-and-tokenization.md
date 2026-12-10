# 课程概览与分词算法（BPE）

**CS336 Spring 2026 · Part I（基础与架构）** · [English](../en/01-overview-and-tokenization.md)  
[课程录像：Lecture 1](https://www.youtube.com/watch?v=JuoVZkPBiKk) · [课程脚本](../../lectures/lecture_01.py) · [Assignment 1：Basics](../../asst1/README.md)

前置复习：CS229 [大语言模型与 Transformer 架构](../../../../CS229/sources/notes/zh/13-large-language-models-and-transformers.md)。

> **核心主旨：** 现代大语言模型工程本质上是在“有漏抽象（leaky abstractions）”上求解效率最优化问题（$\text{精度}=\text{效率}\times\text{资源}$）；分词（Tokenization）是整个链条的第一个算力分配杠杆，通过字节级 BPE 将原始 UTF-8 字节压缩为紧凑子词，使 $O(T^2)$ 注意力保持可计算。

## 为什么必须从零构建大语言模型

语言模型的使用范式已迅速历经微调（2018 BERT）$\to$ 提示词（2020 GPT-3）$\to$ 对话（2022 ChatGPT）$\to$ 多轮自主 **Agent**（2026：SWE-Bench、Terminal-Bench、GPQA、HLE）。虽然抽象层上移提升了生产力，但 ML 抽象层高度泄漏：架构、内核、数据与 RL 选择直接与底层硬件边界耦合（如 DGX B200 具备 $2.25\text{ PFLOP/s}$ BF16 与 $8\text{ TB/s}$ HBM、xAI 230K GPU 集群，以及开源权重模型 DeepSeek-V3.2、Qwen3、Kimi K2.5、GLM-5、MiniMax M2.5 和全开源 OLMo 3 / Marin）。

CS336 将端到端 LM 工程拆解为五大支柱：**基础（Basics）**、**系统（Systems）**、**缩放定律（Scaling Laws）**、**数据（Data）** 与 **对齐（Alignment）**。

$$
\boxed{C \approx 6 N D,\qquad D_{\mathrm{Chinchilla}} \approx 20 N,\qquad \text{压缩率（compression ratio）} = \frac{\text{len}(\text{UTF-8 字节})}{\text{len}(\text{tokens})}}
$$

例如在 $1\text{T}$ tokens 上训练 $70\text{B}$ 参数模型需消耗 $6\times 70\times 10^9\times 10^{12}=4.2\times 10^{23}\text{ FLOPs}$。前沿规模无法直接做网格搜索，因此小规模实验真正能迁移到大尺度的不是孤立的模型榜单排名，而是**底层机制、系统思维与缩放配方（scaling recipe）**。

## 分词方案对比与权衡

分词器负责在原始字符串与离散整数序列 $x_{1:T}\in V^T$ 之间双向映射（`encode` / `decode`）。它绝非中性预处理：将序列长度压缩 $4\times$ 会直接把二次注意力计算量压低约 $16\times$，并改变每个字节分摊到的计算密度。

| 方案 | 词表规模 $\|V\|$ | 压缩率（字节/token） | 核心优势与失效模式 |
| --- | --- | --- | --- |
| **字节级（UTF-8）** | $256$ | $1.0\times$ | 词表极小、零 OOV；序列拉长 $4\times$，直接引爆二次注意力开销 |
| **字符级（Unicode）** | $\sim 150\text{K}$ | 低（$\sim 1.5\times$） | 两头不讨好：词表巨大且稀疏（生僻 emoji/字符），压缩率仍然很差 |
| **词级（正则切分）** | 无界 | 高 | 语义单元清晰；词表随语料膨胀、低频词欠拟合，`<UNK>` 会破坏困惑度 |
| **字节级 BPE** | 固定（$50\text{K}$–$262\text{K}$） | 高（英文 $\sim 4\times$） | 数据驱动高频合并 + 256 字节兜底（无 `<UNK>`）；对前导空格、大小写和数字切分敏感 |

![左：从 256 个 UTF-8 字节出发的迭代 BPE 合并过程。右：四种分词方案的压缩率与词表规模权衡。](../figures/01-tokenization-bpe.png)

*原创示意图。*

## 字节级 BPE（Byte-Pair Encoding）核心流程

字节级 BPE（Sennrich 2016 $\to$ GPT-2 $\to$ `tiktoken` `o200k_base`）将词表初始化为 $V=\{0,\dots,255\}$（全部 UTF-8 字节），随后迭代执行 `num_merges` 轮：

1. **预分词（Pre-tokenization）：** 用正则切分文本，避免跨越标点与空白边界做无意义合并。
2. **统计相邻对：** 遍历语料统计所有相邻 token 对 $(a,b)$ 的出现频次。
3. **贪心合并：** 将最高频对合并为新 token ID $256+i$（相同频次按字典序确定性打破平局），并记录有序合并规则 $(a,b)\to 256+i$。
4. **编解码：** `encode` 先转 UTF-8 字节，再按训练时的优先级顺序应用合并规则；`decode` 直接拼接字节序列（`errors="replace"`）。

*（无分词器字节模型如 ByT5、MegaByte、BLT、T-FREE 与 H-Net 试图消除 BPE 启发式，但在前沿算力效率上尚未全面替代 BPE。）*

## 核心洞察

- **分词本质上是算力分配机制，而非单纯文本格式化：** 更高的字节/token 压缩率直接削减注意力 FLOPs 与 KV Cache 体积；非英文文本或数字（如 `"Hello, 🌍! 你好!"` 占 20 个 UTF-8 字节）若压缩率差，会在无形中付出额外推理与训练税。
- **规模增长会非线性地改变瓶颈位置：** 注意力与 MLP 的 FLOP 占比随尺度演变，涌现能力仅在大规模显现——小模型练习应聚焦机制与系统直觉，切忌盲目外推小模型建模结论。
- **前沿规模下“可预测性”优先于“单点调优”：** 在 $10^{24}$–$10^{25}$ FLOPs 级别无法试错，必须优化从算力到超参的缩放配方（结合 $\mu$P 迁移）以提前预测目标损失。
- **Agent 浪潮未改变底层原语，却转移了系统瓶颈：** 多轮工具调用轨迹依然依赖相同的注意力、Triton 内核与优化器底座，但将核心系统压力推向了长上下文推理与异步 RL 采样。

*基于 Stanford CS336 Spring 2026 Lecture 1（`lectures/lecture_01.py`）与公开录像整理。*
