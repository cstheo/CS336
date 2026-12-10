# 并行训练进阶：ZeRO、TP+SP、PP、CP、EP 与 4D 并行

**CS336 Spring 2026 · Part II（系统与并行）** · [English](../en/08-parallelism-deep-dive.md)  
[课程录像：Lecture 8](https://www.youtube.com/watch?v=6-cXp-aOmdg) · [课程幻灯片](../../lectures/lecture_08.pdf) · [Assignment 2：Systems](../../asst2/README.md)

前置复习：[多卡并行基础](07-parallelism-basics.md)、[注意力变体与 MoE](04-attention-alternatives-and-moe.md)。

> **核心主旨：** 在批大小有界且集群互连分层的前提下，没有任何单一并行轴能同时线性扩展权重与激活显存；生产级前沿训练必须围绕纵向/横向网络域组合 **3D/4D/5D 并行**（`TP+SP`、`EP`、`PP`、`CP`、`DP+ZeRO`）。

## ZeRO-1/2/3（FSDP）显存与通信账

混合精度训练下，$P$ 参数静态状态占 $(4+K)P$ 字节——标准 FP32 主权重 + Adam 为 **16 B/参数**，BF16 优化器状态（配 Kahan 求和）为 **12 B/参数**（以 $8\times 80\text{ GB}$ A100 为例，朴素 DDP 仅塞得下 $6.66\text{B}$，ZeRO-3 可扩展至 $53.3\text{B}$）：

| 策略 | 跨 $N_{\mathrm{dp}}$ 分片对象 | 状态显存（12 B/p 口径） | 8×80GB 参数上限 | 每步通信量 |
| --- | --- | --- | --- | --- |
| **DDP** | 无 | $12P$ | $6.66\text{ B}$ | $2P$（All-Reduce） |
| **ZeRO-1** | 优化器状态 | $(4 + 8/N_{\mathrm{dp}})P$ | $16.0\text{ B}$ | $2P$（RS + AG，**免费**） |
| **ZeRO-2** | 优化器状态 + 梯度 | $(2 + 10/N_{\mathrm{dp}})P$ | $24.6\text{ B}$ | $2P$（逐层 RS + 释放） |
| **ZeRO-3 / FSDP** | 优化器 + 梯度 + 参数 | $12P / N_{\mathrm{dp}}$ | $53.3\text{ B}$ | $3P$（$1.5\times$，与计算重叠） |

## 模型并行体系：PP、TP+SP、CP 与 MoE EP

- **流水线并行（PP）：** 沿层切分至 $n_{\mathrm{stages}}$，阶段边界每微批仅点对点传 $bsh$，但存在启动/排空气泡（可用 1F1B 及 **Zero-Bubble PP** 缓解——后者将反向拆成激活梯度与权重梯度，把权重梯度塞进气泡）：
  $$
  \boxed{
  \frac{t_{\mathrm{bubble}}}{t_{\mathrm{compute}}} = \frac{n_{\mathrm{stages}} - 1}{n_{\mathrm{micro}}},\qquad
  \text{Comm}_{\mathrm{PP}} = bsh\;\text{（点对点）} \quad\text{vs.}\quad
  \text{Comm}_{\mathrm{TP}} = 8bsh\frac{n_{\mathrm{tp}}-1}{n_{\mathrm{tp}}}\;\text{/层}
  }
  $$
- **张量 + 序列并行（TP + SP）：** 列切分 QKV / MLP-up 与行切分 Attn-out / MLP-down 每块只需 2 次阻塞 All-Reduce。但纯 TP 下 LayerNorm/Dropout/输入仍留有 **$10sbh$** 未切分激活显存（Korthikanti et al. 2022）；**序列并行（SP）**沿序列维切分这些逐点算子（配 All-Gather / Reduce-Scatter），实现权重与激活的双重 $1/\text{TP}$ 线性缩放。
- **上下文并行（CP）与专家并行（EP）：** **CP**（Ring Attention）跨卡切分超长序列以分摊 KV 与激活；**EP** 用 **All-to-All** 分发 token 跨卡切分 MoE 专家。由于注意力偏好高 TP 而 MoE MLP 在高 TP 下会退化成瘦长低效 GEMM，Megatron 将注意力的 `(TP, CP, DP)` 与 MoE 的 `(ETP, EP, EDP)` 彻底解耦。

![左：ZeRO-1/2/3 单卡模型状态显存随 DP 度数的下降曲线。右：4D/5D 并行轴向机内 NVLink、跨机 InfiniBand/RoCE 与外层 DP 副本的拓扑映射。](../figures/08-parallelism-4d-zero.png)

*原创示意图。*

## 生产级前沿模型 4D/5D 并行配方（2024–2026）

| 前沿模型 | DP / ZeRO | TP / SP | EP | PP | CP | 系统亮点 |
| --- | --- | --- | --- | --- | --- | --- |
| **Llama 3 405B** | 128 | 8 | 0 | 16 | 1 | 三阶段训练；16K 卡集群高频故障容错 |
| **Gemma 2（27B）** | 768（ZeRO-3） | 8 | 0 | 0 | 0 | TPU 环面：ZeRO-3 + TP/SP + DP |
| **DeepSeek-V3（671B）** | ZeRO-1 | **1** | **64** | 16 | — | 跨 8 节点 64 路 EP + **1F1B All-to-All 重叠**，零 TP |
| **Qwen 3（225B-A22B）** | ZeRO | 2 | 32 | 8 | 1 | 解耦小 TP + 大 EP + PP |
| **Nemotron 3 120B（长文本）** | ZeRO | 2 | **64** | 0 | **64** | 长上下文阶段启用大 CP=64 与 EP=64 |

## 核心洞察

- **3D/4D 集群排布黄金法则：** 先用机内 **TP+SP**（8 卡 NVLink 机内上限 $\text{TP}\le 8$；或在 GB200 NVL72 / 华为 CloudMatrix 384 等更大超节点内扩展）加跨机 **PP / EP / CP** 把模型与激活装进显存，再把剩余 GPU 全铺给 **DP + ZeRO-1/2/3** 与梯度累积。
- **ZeRO-1 严格免费，但 ZeRO-3 仍不减激活显存：** ZeRO-1 与 DDP 同为 $2P$ 通信；要线性压缩激活必须靠 **TP+SP**、FlashAttention 与激活重计算（释放的显存允许开更大微批次，反而常**提升**总吞吐）。
- **MoE 正在把前沿训练从 TP 推向 EP：** DeepSeek-V3（`TP=1, EP=64`）与 Yi-Lightning 取消或压缩 TP、改用跨节点 EP 配合 1F1B 通信掩盖，保证专家矩阵够宽以打满 Tensor Core。
- **全局批大小同时锁死 DP 与 PP 上限：** 过大 DP 撞上临界批大小收益递减，PP 又需要 $n_{\mathrm{micro}}\gg n_{\mathrm{stages}}$ 摊薄气泡——因此固定批大小下 TP/EP/CP 不可或缺。

*基于 Stanford CS336 Spring 2026 Lecture 8（`lectures/lecture_08.pdf`）与公开录像整理。*
