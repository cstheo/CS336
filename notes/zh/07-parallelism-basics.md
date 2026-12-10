# 多卡并行基础：集合通信、互连层级与分布式原语

**CS336 Spring 2026 · Part II（系统与并行）** · [English](../en/07-parallelism-basics.md)  
[课程录像：Lecture 7](https://www.youtube.com/watch?v=SzpOcwdIL0Y) · [课程脚本](../../lectures/lecture_07.py) · [Assignment 2：Systems](../../asst2/README.md)

前置复习：[算子融合、Triton 编程与性能剖析](06-kernels-triton-and-xla.md)。

> **核心主旨：** 分布式训练只是将单卡存储层级向外延伸到 NVLink 与 InfiniBand；把 `All-Reduce` 分解为 `Reduce-Scatter + All-Gather`，构成了统一 DP、ZeRO、TP、PP 与 EP 并行的核心通信原语。

## 数据中心互连带宽层级

单卡优化弥合 SRAM 与 HBM 鸿沟，多卡训练则必须跨越跨节点与跨 Pod 的又一道百倍带宽悬崖：

| 层级 | 覆盖范围 | 互连介质 | 带宽（课程参考） | 关键系统特性 |
| --- | --- | --- | --- | --- |
| **卡内主存** | 单卡 | HBM3e（B200） | $8.0\text{ TB/s}$ | GPU 主显存 |
| **纵向扩展域（Scale-up）** | 单机 8 卡或 NVL72 机柜（72 卡） | **NVLink 5.0 / NVSwitch** | $1.8\text{ TB/s}$ | 高带宽全互连；阻塞式 TP 的硬前提 |
| **通用主机总线** | 单机 | PCIe 7.0（$\times 16$） | $242\text{ GB/s}$ | 消费级/常规 GPU 总线 |
| **横向扩展（Scale-out）** | 多达 256 节点/Pod | **InfiniBand / RoCE** | $\sim 50\text{ GB/s}$ | **RDMA** 绕过 CPU 与内核 TCP 栈（Meta 广泛采用 RoCE） |
| **普通以太网** | 跨 Pod / 家庭 | 标准 Ethernet | $\sim 0.2\text{ GB/s}$ | 需经 CPU Socket 与内核 TCP 拷贝 |

*（NVIDIA GB200/GB300 NVL72 将单机柜 9 托盘 $\times$ 8 卡 $= 72$ 卡纳入同一个 NVLink 域。）*

## 集合通信原语与总线带宽核算

NCCL 在 GPU 上提供拓扑感知的集合通信（`torch.distributed` 的 `nccl` 后端；CPU 用 `gloo`）。除有根原语（`Broadcast`、`Scatter`、`Gather`、`Reduce`）外，四类对称原语支撑了全部大模型训练：

- **All-Gather：** 每卡持有分片，结束后每卡拼出完整张量（ZeRO-3 / TP 前向汇聚权重）。
- **Reduce-Scatter：** 跨卡规约求和后每卡只留 $1/W$ 分片（ZeRO-1/2/3 梯度同步）。
- **All-Reduce：** 跨卡规约并向所有卡广播完整结果（标准 DDP）。
- **All-to-All：** 跨卡矩阵转置式交换（MoE 专家并行 token 路由）。

$$
\boxed{
\text{All-Reduce} = \text{Reduce-Scatter} + \text{All-Gather},\qquad
\text{BW}_{\mathrm{AR}} = \frac{2(W-1)S}{W\cdot t} \approx \frac{2S}{t},\qquad
\text{BW}_{\mathrm{RS}} = \frac{(W-1)S_{\mathrm{in}}}{W\cdot t}
}
$$

归一化总线带宽抵消了 $(W-1)/W$（及 All-Reduce 两阶段的 $2\times$ 因子），因此实测的 `All-Reduce` 与 `Reduce-Scatter` 有效带宽无论卡数 $W$ 或 Ring/Tree 算法，都能直接与物理链路带宽对照。

![左：将 All-Reduce 拆解为 Reduce-Scatter + All-Gather 说明为何 ZeRO 分片不增加总通信量。右：从 B200 HBM3e 经 NVLink 5.0、PCIe 7.0、InfiniBand 到普通以太网的对数带宽断崖。](../figures/07-collectives-interconnects.png)

*原创示意图。*

## PyTorch 极简实现：DP、TP 与 PP

在深层 MLP（Transformer 的核心 FLOP 瓶颈）上，三种基础并行轴直接对应张量的不同切分维度：

| 并行轴 | 切分维度 | 单卡存储 | 通信原语 |
| --- | --- | --- | --- |
| **数据并行（DP / DDP）** | 批维 $B \to B/W$ | 复制完整模型 | 每步一次 `dist.all_reduce(grad, AVG)` |
| **张量并行（TP）** | 宽度 $D \to D/W$ | $W_{\mathrm{local}}\in\mathbb R^{D\times(D/W)}$ | 每层内部阻塞式 `dist.all_gather` / `all_reduce` |
| **流水线并行（PP）** | 深度 $L \to L/W$ | 连续 $L/W$ 层 | 按微批次（$B/n_{\mathrm{micro}}$）点对点 `dist.send` / `recv` |

## 核心洞察

- **拆分 `All-Reduce` 让 ZeRO 显存分片零通信增量：** 用 `Reduce-Scatter`（同步梯度）+ `All-Gather`（广播更新后参数）替代整体 `All-Reduce`，总字节数仍是 $2S$，却彻底消除了优化器状态冗余。
- **互连带宽决定并行轴落位：** 每层阻塞的 TP 必须留在 NVLink/NVSwitch 域内；PP 仅在阶段边界传少量激活，只要微批次数足够隐藏气泡即可跨 InfiniBand/RoCE 运行。
- **分布式系统的永恒三选一：** 任何中间状态只能在 **（1）驻留本卡 HBM**、**（2）需要时重算**、**（3）放他卡并通信搬运** 之间权衡——只要模型增长快于单卡显存，这一层级矛盾永不消失。
- **用归一化总线带宽公式做集群体检：** 计算 $\frac{2(W-1)S}{Wt}$ 能立即暴露集群是跑满 NVLink/IB 线速还是被拓扑拥塞/慢节点拖垮。

*基于 Stanford CS336 Spring 2026 Lecture 7（`lectures/lecture_07.py`）与公开录像整理。*
