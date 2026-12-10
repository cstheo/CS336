# GPU、TPU 架构与硬件性能模型

**CS336 Spring 2026 · Part II（系统与并行）** · [English](../en/05-gpus-and-tpus.md)  
[课程录像：Lecture 5](https://www.youtube.com/watch?v=izZba4UA7iY) · [课程幻灯片](../../lectures/lecture_05.pdf) · [Assignment 2：Systems](../../asst2/README.md)

前置复习：[PyTorch（`einops`）与算力/显存资源核算](02-pytorch-and-resource-accounting.md)。

> **核心主旨：** 随着 Tensor Core 算力增速远超 HBM 带宽（十年超 $1000\times$ 并行扩张），高性能深度学习本质上是一场**数据搬运博弈**，由六大硬件杠杆支配：消除控制分歧、低精度微缩放、算子融合、重计算、访存合并，以及面向 SRAM 与 SM 波次的分块（Tiling）。

## CPU、GPU 与 TPU 执行模型对比

Dennard 缩放终结后，GPU 放弃 CPU 庞大的分支预测与低延迟缓存，把晶体管倾注到海量 ALU 与 Tensor Core（矩阵乘速度比标量浮点快 $>10\times$）。

| 维度 | CPU | GPU（NVIDIA A100 / H100 / B200） | TPU（Google） |
| --- | --- | --- | --- |
| **设计目标** | 单线程低延迟 | 数万轻量线程高吞吐 | 大尺寸脉动阵列矩阵乘高吞吐 |
| **执行粒度** | OS 线程 / SIMD | 线程 $\to$ **32 线程 Warp（SIMT）** $\to$ 线程块（CTA） $\to$ SM | 少数更大矩阵单元上的 Block（**无 Warp 概念**） |
| **存储物理** | 多级缓存 | 寄存器 $\to$ SM 内 L1/共享 SRAM（快 $\sim 8\times$，贵 $\sim 100\times$/B）$\to$ L2 $\to$ HBM | 片上 VMEM/CMEM $\to$ HBM；专用环面/交换互联 |

![左：NVIDIA B200 存储层级从寄存器到 HBM3e 的 56 倍带宽悬崖。右：A100 波次量化断崖，维度从 1792 增至 1793 即令执行波次翻倍。](../figures/05-gpu-hierarchy-tiling.png)

*原创示意图。*

## 突破访存墙的六大优化杠杆

1. **避免控制流分歧（Control Divergence）：** Warp 内 32 线程共享同一指令指针，`if/else` 分支分歧会迫使两条路径串行执行。
2. **低精度与微缩放（Microscaling）：** ReLU 从 FP32 降至 FP16 可将字节/FLOP 从 $8$ 减半到 $4$ 并开启 Tensor Core。Blackwell 引入 **MXFP8**（`E4M3` 数值 + 每 32 元素共享 1 个 `E8M0` 缩放因子）与 **MXFP4**（每 16 元素 1 个 `E8M0`/`E4M3` 缩放因子）——注意一维分块缩放破坏了免费转置，反向传播矩阵转置必须重新沿正交轴量化。
3. **算子融合（Operator Fusion）：** 朴素 $\sin^2(x)+\cos^2(x)$ 会发射 5 个核函数往返 HBM 5 次；`torch.compile` 将其融合成 1 次片上 SRAM/寄存器遍历。
4. **重计算（Min-Cut Checkpointing）：** 3 个串联 Sigmoid 朴素缓存需 8 次显存读写，丢弃中间值并在反向重算可将流量压至 **$5/8$**——在访存受限场景下，重计算不仅省显存，反而**更快**。
5. **访存合并（Memory Coalescing）：** DRAM 以突发缓存行传输；Warp 内 32 线程读取连续 4 字节浮点数可合并为单次 **128 字节** 事务，跨步列访问则会白白浪费带宽。
6. **分块与波次量化（Tiling & Wave Quantization）：** 将 $N\times N$ 矩阵乘分块为 $T\times T$ SRAM 块，每个元素的 HBM 读取次数从 $N$ 降至 **$N/T$**（流量直降 $T\times$）。维度若未对齐 SM 数量，会触发**波次量化断崖**：

$$
\boxed{
\text{A100（108 SMs，}256\times 128\text{ 分块）：}\quad
1792^2 \Rightarrow 7\times 14 = 98\text{ 块（1 波）} \quad\text{vs.}\quad
1793^2 \Rightarrow 8\times 15 = 120\text{ 块（2 波！）}
}
$$

## 拆解 FlashAttention：没有魔法，只是四大杠杆的组合

标准注意力在 HBM 中物化 $T\times T$ 分数矩阵 $S=QK^\top/\sqrt{d_h}$ 与概率矩阵 $P=\operatorname{softmax}(S)$，耗费 $O(T^2)$ 显存与带宽。**FlashAttention**（Dao et al. 2023）纯粹组合了上述杠杆：

- **分块 + 融合：** 将 $Q,K,V$ 块流式载入 SM 内 SRAM，把矩阵乘、缩放、因果掩码、Softmax 与 $PV$ 全部融合在片上完成，永不向 HBM 写出 $S$ 和 $P$（显存降至 $O(T)$）。
- **在线 Softmax（Milakov & Gimelshein 2018）：** 跨 $K/V$ 块维护滑动行最大值 $m_i$ 与重缩放分母 $\ell_i$，单遍流式求得数学精确的 Softmax。
- **反向重计算：** 仅保存输出 $O$ 与 log-sum-exp 统计量 $(m,\ell)$，反向时在 SRAM 中重算注意力分块——省下的 HBM 流量远大于重算耗时，端到端比标准实现更快。

## 核心洞察

- **SRAM 小而贵、HBM 大而慢，分块是唯一桥梁：** 将数据复用锁定在每 SM 256 KB SRAM 内，能以分块因子 $T$ 倍率削减 HBM 访存。
- **重计算可同时换取显存与速度：** 只要算子处于访存受限区（串联激活、FlashAttention 反向），用廉价 ALU 重算换取少走 HBM 严格更快。
- **矩阵形状存在硬件断崖：** 将隐藏维与词表对齐至 $64$/$128$ 的倍数，并避开刚超过 SM 波次上限的尺寸，可避免突发 $2\times$ 性能跌落。
- **微缩放格式（MXFP8/MXFP4）打破了零代价转置：** 缩放因子绑定一维连续 16–32 元素块，导致反向 GEMM 无法直接复用前向转置视图，必须独立重量化。

*基于 Stanford CS336 Spring 2026 Lecture 5（`lectures/lecture_05.pdf`）与公开录像整理。*
