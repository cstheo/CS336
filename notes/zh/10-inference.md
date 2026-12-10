# 推理系统：KV Cache、Roofline 与动态服务优化

**CS336 Spring 2026 · Part III（缩放与推理）** · [English](../en/10-inference.md)  
[课程录像：Lecture 10](https://www.youtube.com/watch?v=EfM546A79aM) · [课程脚本](../../lectures/lecture_10.py)

前置复习：[PyTorch（`einops`）与算力/显存资源核算](02-pytorch-and-resource-accounting.md)、[注意力变体与 MoE](04-attention-alternatives-and-moe.md)。

> **核心主旨：** 不同于算力受限的训练与 Prefill，自回归 Decode 结构性受困于 **HBM 带宽**（且注意力算术强度恒 $<1$，与批大小无关）；所有现代推理优化归根结底围绕三条路径：**减少搬运字节**（KV 压缩、量化、剪枝）、**把串行生成转为并行校验**（投机解码），以及**消灭动态服务显存碎片**（Continuous Batching、PagedAttention）。

## Prefill vs. Decode 算术强度与 KV Cache 显存账

对批大小 $B$、已缓存上下文 $S$、新生成 $T$ 个 token 的 BF16（2 字节）前向过程，H100（拐点 $=989/3.35\approx \mathbf{295\text{ FLOP/byte}}$）上的 **Prefill（$T=S$）** 与 **Decode（$T=1$）** 呈现出本质不对称：

$$
\boxed{
\text{AI}_{\mathrm{MLP}} \approx B\cdot T,\qquad
\text{AI}_{\mathrm{FlashAttn}} = \frac{ST}{S+T} \;\xrightarrow{T=1}\; \frac{S}{S+1} < 1,\qquad
\text{单序列 KV 字节} = 4\,S\,K\,H\,L
}
$$

- **H100 精确算账（Llama 2 13B，$S=1024, L=40, H=128$）：** 模型权重占 $26.03\text{ GB}$。标准 MHA（$K=40$）下每条序列 KV Cache 占 **$0.839\text{ GB}$**：$B=64$ 即消耗 $79.7\text{ GB}$（逼近 80 GB OOM），$B=256$ 需 $240.8\text{ GB}$。改用 **GQA（$K=8$）** 将 KV 压缩 $5\times$ 至 $0.168\text{ GB/序列}$，$B=256$ 仅占 $65.6\text{ GB}$，峰值吞吐从 $\sim 2.7\text{K}$ 飙升至 $>12\text{K tok/s}$！
- **延迟与吞吐帕累托前沿：** 访存受限 Decode 下，$\text{latency} = (\text{param\_bytes} + B\cdot\text{KV\_bytes})/\text{BW}_{\mathrm{HBM}}$，$\text{throughput} = B/\text{latency}$。增大 $B$ 摊薄权重读取（吞吐上升），但拉高 KV 读取量（单用户延迟变差）。

![左：Llama-2 13B 在 H100 上 Decode 延迟-吞吐前沿对比 MHA（B>64 OOM）与 GQA（容纳 B=256）。右：vLLM PagedAttention 非连续 KV 物理块池与前缀写时复制（COW）。](../figures/10-inference-roofline-paged.png)

*原创示意图。*

## 算法级加速：有损压缩 vs. 无损投机解码

| 类别 | 代表技术 | 加速机理 | 精度 / 系统权衡 |
| --- | --- | --- | --- |
| **KV 压缩** | **GQA / MLA / CLA / SWA** | 缩减 KV 头、缓存潜向量 $c^{KV}$（DeepSeek-V2：$16384\to 576$）、跨层共享或滑动窗口 | 直接把整条延迟-吞吐曲线外推；DeepSeek v4（1M 上下文）结合 CSA + DSA + HCA |
| **量化** | **FP8 / INT8 / INT4（GPTQ、AWQ）** | $x_q=\operatorname{round}(x/s)+z$；AWQ 保护激活显著的 0.1–1% 权重 | FP16$\to$INT3 显存降 $4\times$、提速 $3.2\times$；轻微精度折损 |
| **剪枝 + 蒸馏** | 结构化剪层 / 剪头 / 剪宽 | 1024 条校准样本 $\to$ 剪枝 $\to$ 短程蒸馏（NVIDIA 2024） | 成本远低于从零训练小模型 |
| **投机解码** | 小草稿模型 $p$ + 大目标模型 $q$、Medusa、EAGLE | 小模型廉价起草 $k$ 步；大模型**单次算力受限前向并行校验** | **数学严格无损**：按 $\min(1, q/p)$ 接收，拒绝时从 $\operatorname{norm}(\max(q-p,0))$ 重采样，精确服从 $q$ |

## 动态推理服务系统：Continuous Batching 与 PagedAttention

真实线上流量（如 OpenAI 日处理 $\sim 8.6\text{T tokens}$ 及多轮 Agent 轨迹）异步到达且输出长度不可预知：

- **连续批处理与选择性批处理（Orca）：** 按**单步迭代粒度**调度（请求一结束立即腾槽接入新请求），非注意力 GEMM 将变长序列拼成 `[sum(len), H]` 一起批算，注意力逐序列独立计算。
- **PagedAttention（vLLM）与 RadixAttention（SGLang）：** 借用操作系统虚拟内存分页思想，将 KV Cache 切分为固定大小的非连续物理块，根治内外碎片；配合引用计数与**块级写时复制（Copy-on-Write）**实现系统提示词、并行采样与多轮 Agent 前缀零拷贝共享，并结合融合块注意力 / FlashDecoding 与 CUDA Graphs 消除启动开销。

## 核心洞察

- **批处理救得了 MLP Decode（$\text{AI}=B$），却救不了 Attention Decode（$\text{AI}<1$）：** 全批请求共享同一份 MLP 权重，却各自独占私有 KV Cache，因此 KV 容量与带宽构成了推理服务的终极天花板。
- **投机解码无损收割了 Prefill / Decode 不对称红利：** 并行校验 $k$ 个草稿 token 的耗时与单步解码相近，配合修正拒绝采样数学精确还原目标分布 $q(x)$，只要草稿接受率高就是纯免费加速。
- **在线推理本质上是操作系统内存管理问题：** 未知生成长度会让连续静态 KV 分配产生严重碎片；PagedAttention 与 SGLang RadixTree 将显存利用率拉近 100%，并直接启发了 DRAM/NVMe/HBF 多级 KV 卸载引擎设计。
- **长上下文 Agent 让分层 KV 存储成为刚需：** 在百万级上下文与长程工具调用轨迹下，单请求 KV 体积已逼近甚至超过模型权重——驱动 DeepSeek v4（CSA/DSA/HCA）与异构分层 KV 缓存架构演进。

*基于 Stanford CS336 Spring 2026 Lecture 10（`lectures/lecture_10.py`）与公开录像整理。*
