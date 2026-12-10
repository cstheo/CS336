# PyTorch（`einops`）与算力/显存资源核算

**CS336 Spring 2026 · Part I（基础与架构）** · [English](../en/02-pytorch-and-resource-accounting.md)  
[课程录像：Lecture 2](https://www.youtube.com/watch?v=kuYAsz7zspQ) · [课程脚本](../../lectures/lecture_02.py) · [Assignment 1：Basics](../../asst1/README.md)

前置复习：[课程概览与分词算法](01-overview-and-tokenization.md)、CS229 [反向传播、向量化与优化器](../../../../CS229/sources/notes/zh/07-backpropagation-and-optimization.md)。

> **核心主旨：** 在启动任何 GPU 任务之前，一切大模型工作负载都可以用第一性原理的 FLOPs、字节数与 Roofline 模型精确算账——硬件拐点（H100 BF16 约 $295\text{ FLOP/byte}$）划定了 Tensor Core 算力饱和与 HBM 带宽饥饿的分水岭。

## 浮点精度与张量显存账

张量在显存中以连续缓冲区 + 步幅（stride）存放，占用 $\text{numel}\times\text{单元素字节数}$（切片与转置零拷贝，直至 `.contiguous()`）。现代训练普遍采用**混合精度**（BF16/FP8 计算 + FP32 优化器状态），并配合 `einops`（`einsum`、`reduce`、`rearrange`）显式命名维度以杜绝静默广播 bug。

| 格式 | 字节数 | 数值范围与精度特性 | 大模型系统中的典型角色 |
| --- | --- | --- | --- |
| **FP32** | 4 | 宽指数范围 + 23 位尾数 | 主权重副本、AdamW 一/二阶矩 $(m,v)$、数值敏感算子（`exp`、归一化） |
| **FP16** | 2 | 指数范围窄（`1e-8` 下溢为 `0`） | 早期混合精度（必须配合动态 Loss Scaling） |
| **BF16** | 2 | 与 FP32 同指数范围（`1e-8 != 0`），7 位尾数 | 现代激活、梯度与 GEMM 的默认格式 |
| **FP8** | 1 | `E4M3`（$[-448,448]$）与 `E5M2`（$[-57344,57344]$） | Hopper / Blackwell Tensor Core 低精度矩阵乘 |
| **NVFP4** | 0.5 | $[-6,6]$ 间 15 个离散值 + 分块缩放因子 | Blackwell 超低精度预训练（如 Nemotron 3 Super） |

- **静态训练显存账（混合精度 AdamW）：** $2\text{B（BF16 参数）} + 2\text{B（BF16 梯度）} + 8\text{B（FP32 }m,v) = \mathbf{12\text{ 字节/参数}}$（若额外维护 4B FP32 主权重副本则为 **16 字节/参数**）。在 $8\times 80\text{ GB}$ H100（$640\text{ GB}$）上，未计激活前可容纳的参数上限为 $640\text{ GB}/12 \approx \mathbf{53.3\text{B}}$。

## FLOPs、MFU 与 Roofline 算术强度分析

矩阵乘 $(B,D)\times(D,K)$ 消耗 $2BDK$ FLOPs。对含 $N$ 个参数的稠密网络在 $D$ 个 token 上训练，前向需 $2ND$ FLOPs，反向需 $4ND$ FLOPs（$2ND$ 算激活梯度 $\partial L/\partial h$ + $2ND$ 算权重梯度 $\partial L/\partial W$），由此得到通用的 **$6ND$ 训练法则**：

$$
\boxed{
\text{FLOPs}_{\mathrm{train}} \approx 6ND,\qquad
\text{AI} = \frac{\text{FLOPs}}{\text{搬运字节数}},\qquad
\text{MFU} = \frac{\text{实测 FLOP/s}}{\text{峰值 FLOP/s}} \le \min\!\left(1,\frac{\text{AI}}{\text{Peak}/\text{BW}}\right)
}
$$

- **训练耗时速算：** $70\text{B}$ 参数 $\times 15\text{T}$ tokens $= 6.3\times 10^{24}\text{ FLOPs}$。在 $1024$ 张 H100（稠密 BF16 峰值 $989.5\text{ TFLOP/s}$，$\text{MFU}=0.5$）上，集群日算力约 $4.38\times 10^{22}\text{ FLOP/天}\implies \mathbf{\approx 144\text{ 天}}$。

| 算子（H100 BF16，拐点 $=295.4\text{ F/B}$） | 访存字节 | FLOPs | 算术强度（AI） | 瓶颈类型 |
| --- | --- | --- | --- | --- |
| ReLU（$n$ 元素） | $4n$ | $n$ | $0.25$ | 访存受限（Memory-bound） |
| GELU（$n$ 元素） | $4n$ | $\sim 20n$ | $5.0$ | 访存受限（孤立耗时与 ReLU 几乎相同！） |
| 向量点积（$n$） | $4n+2$ | $2n-1$ | $\approx 0.5$ | 访存受限 |
| 矩阵-向量乘（$n\times n$ 乘 $n$） | $2n^2+4n$ | $2n^2-n$ | $\approx 1.0$ | 访存受限（**自回归 Decode**） |
| 矩阵-矩阵乘（$n\times n$，$n=1024$） | $6n^2$ | $2n^3$ | $\approx n/3 \approx 341$ | **算力受限（训练 / Prefill）** |

![左：H100 BF16 Roofline 曲线区分访存受限算子（ReLU、GELU、Decode 矩阵-向量乘）与算力受限 GEMM。右：混合精度静态显存构成与激活重计算权衡。](../figures/02-roofline-memory-accounting.png)

*原创示意图。*

## 激活显存优化：梯度累积与激活重计算

对 $L$ 层、宽 $D$、批大小 $B$ 的 BF16 网络，反向传播缓存中间激活需 $O(BDL)$ 字节：

- **梯度累积（Gradient Accumulation）：** 将大批次 $B$ 拆成 $k$ 个微批次 $B/k$ 累加梯度后再更新，以**零额外 FLOPs** 将激活显存压缩 $k\times$。
- **激活重计算（Activation Checkpointing）：** 全存需 $O(L)$ 显存 / $0$ 重算；每隔 $\sqrt{L}$ 层存一个检查点并在反向时重算段内前向，只需付出 **$1\times$ 额外前向计算**（$O(L)$ FLOPs）即可将激活显存降至 **$O(\sqrt{L})$**。

## 核心洞察

- **FLOPs 绝不等于真实耗时：** GELU 的 FLOPs 是 ReLU 的 $\sim 20\times$，但二者均远低于 $295\text{ FLOP/byte}$ 拐点且搬运相同 $4n$ 字节，孤立执行时间几乎一致。
- **矩阵-向量乘 vs. 矩阵-矩阵乘决定了整个 AI Infra 的分裂：** 训练与 Prefill 靠大 GEMM（$\text{AI}\approx n/3$）打满 Tensor Core，而逐 token 解码退化为 Mat-Vec（$\text{AI}\approx 1$），严重受困于 HBM 带宽。
- **优化器状态主导静态显存：** 即便权重与梯度已压缩至 BF16，FP32 AdamW 一/二阶矩仍占 $8\text{B/参数}$（12B 账本的 $2/3$），这正是 ZeRO/FSDP 状态分片的直接动因。
- **硬件代际演进持续抬高算力/带宽比：** 从 A100（$312\text{ TFLOP/s}, 2\text{ TB/s}\to 156\text{ F/B}$）到 H100（$989.5\text{ TFLOP/s}, 3.35\text{ TB/s}\to 295\text{ F/B}$）与 B200（$2250\text{ TFLOP/s}, 8\text{ TB/s}\to 281\text{ F/B}$），未融合的低强度算子相对越来越慢。

*基于 Stanford CS336 Spring 2026 Lecture 2（`lectures/lecture_02.py`）与公开录像整理。*
