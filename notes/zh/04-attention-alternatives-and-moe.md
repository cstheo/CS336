# 注意力变体与混合专家模型（MoE）

**CS336 Spring 2026 · Part I（基础与架构）** · [English](../en/04-attention-alternatives-and-moe.md)  
[课程录像：Lecture 4](https://www.youtube.com/watch?v=cKSwj_qZ8Jg) · [课程幻灯片](../../lectures/lecture_04.pdf)

前置复习：[现代 Transformer 架构与超参数](03-architectures-and-hyperparameters.md)。

> **核心主旨：** 突破稠密 Transformer 的扩展上限，必须同时解耦**序列长度与二次状态开销**（混合线性/SSM + 全局注意力或后适配稀疏注意力）以及**参数容量与单 token 算力**（细粒度稀疏 MoE 与分布式路由协同设计）。

## 亚二次注意力变体与混合架构

标准 Softmax 注意力需 $O(n^2 d)$ 算力与 $O(n)$ 解码 KV 状态。去掉非线性（$\rho=\mathrm{id}$）即可利用结合律把 $(QK^\top)V$ 重排为 $Q(K^\top V)$（算力降为 $2nd_vd_k$），开启**训练并行 / 推理 $O(1)$ 循环状态对偶性**：

$$
\boxed{
\begin{aligned}
\text{Linear / RetNet:} &\quad S_t = \gamma S_{t-1} + k_t v_t^\top,\quad y_t = q_t^\top S_t \\
\text{Mamba-2:} &\quad S_t = \gamma_t S_{t-1} + k_t v_t^\top,\quad y_t = q_t^\top S_t + v_t^\top D \\
\text{Gated DeltaNet (GDN):} &\quad S_t = \gamma_t(I - \beta_t k_t k_t^\top)S_{t-1} + \beta_t k_t v_t^\top,\quad y_t = q_t^\top S_t
\end{aligned}
}
$$

- **为何 GDN 显著强于朴素线性注意力：** 输入依赖衰减 $\gamma_t=f(x_t)$ 与沿键方向的选择性擦除 $(I-\beta_t k_t k_t^\top)$ 让固定大小状态矩阵 $S_t$ 具备在线联想记忆 / Fast-Weight 更新能力。
- **2025–2026 混合架构共识：** 纯线性/SSM 模型在精确长距检索上仍有短板，前沿模型普遍按比例穿插全局注意力——**Qwen 3.5**（3:1 GDN:Full）、**Nemotron 3**（约 3:1 Mamba:Full）、**MiniMax M1**（7:1 Linear:Full）——或者采用 **DeepSeek Sparse Attention（DSA）**（DeepSeek-V3.2、GLM-5），在稠密短上下文预训练后再外挂轻量稀疏索引器完成长上下文稀疏适配。
- **多头潜空间注意力（MLA）：** KV Cache 仅缓存低维潜向量 $c_t^{KV}$。解码时由 $\langle h W^Q, W^{UK} c_t^{KV}\rangle = \langle h(W^Q W^{UK}), c_t^{KV}\rangle$ 可将上投影 $W^{UK}$ 直接吸收进 $W^Q$——但 RoPE 旋转矩阵 $R_q,R_k$ 夹在中间会破坏吸收！DeepSeek 通过**解耦 RoPE（Decoupled RoPE）**保留少量独立未压缩维度专供旋转位置编码，完美解决该冲突。

![左：全局注意力、3:1 混合（GDN/Mamba+Full）、滑动窗口与纯 O(1) 循环模型随上下文长度的状态开销对比。右：DeepSeek-V3 细粒度 MoE（共享专家 + 无辅助损失在线偏置路由）。](../figures/04-attention-variants-moe.png)

*原创示意图。*

## 混合专家（MoE）：路由、负载均衡与系统协同

MoE 用 $N$ 个并行专家 MLP 替换稠密 FFN，每个 token 仅激活 top-$k$ 个路由专家（加可选常驻**共享专家**），从而在固定单 token FLOPs 下大幅扩充总参数容量。

| 模型 | 路由 / 激活（$k$） | 共享专家 | 细粒度比例 | 核心路由与系统创新 |
| --- | --- | --- | --- | --- |
| **Switch / ST-MoE** | 64 / 1–2 | 0 | $1\times$ | 辅助均衡损失（$\partial\mathcal{L}_{\mathrm{aux}}/\partial p_i \propto \text{频次}_i$）；FP32 路由 + z-loss |
| **Mixtral / DBRX** | 8/2 · 16/4 | 0 | $1\times$ | 先 Top-K 后 Softmax；粗粒度专家 |
| **DeepSeek-V2**（236B/21B） | 160 / 6 | 2 | $1/10$ | 细粒度专家 + Top-$M$ 设备路由 + MLA |
| **DeepSeek-V3**（671B/37B） | 256 / 8 | 1 | $1/14$ | Sigmoid Top-K + **无辅助损失在线专家偏置** $b_i$ + MLA + MTP(1) |
| **OLMoE / Llama 4 Maverick** | 64/8 · 128/1 | 0 · 1 | $1/8$ · $1/2$ | OLMoE 消融证实增益主来自细粒度；Maverick 推向 $k=1$ 极致稀疏 |

- **MoE 的系统现实：** 固定容量桶引发**批内 token 丢弃（token dropping）**，使同一批次不同用户的输出彼此耦合；**MegaBlocks** 通过块稀疏矩阵乘避免丢弃；**Nemotron 3** 在分发前先降维投影激活以削减跨节点 All-to-All 通信；**Upcycling**（Qwen MoE、MiniCPM）从稠密权重直接热启动 MoE。

## 核心洞察

- **3:1 至 7:1 混合比例兼得速度与召回：** 仅保留 12%–25% 全局注意力层即可守住精确长距检索质量，其余 75%–88% GDN/Mamba 层享受 $O(1)$ 恒定解码状态。
- **后适配稀疏注意力（DSA）规避预训练锁定风险：** 先做稠密短上下文预训练，再接轻量索引器稀疏化（DeepSeek-V3.2、GLM-5），比从零稀疏预训练更稳健。
- **无辅助损失偏置解开了“精度 vs. 均衡”死结：** 传统 Switch 辅助损失会与交叉熵梯度对抗；DeepSeek-V3 用在线更新的每专家偏置 $b_i$ 平衡跨卡负载，不扭曲路由梯度。
- **MLA 是代数与显存缓存的协同设计：** 潜向量压缩唯有在 $W^{UK}$ 吸收进 $W^Q$ 且 RoPE 维度解耦后，才能转化为无额外物化开销的真实 KV Cache 压缩。

*基于 Stanford CS336 Spring 2026 Lecture 4（`lectures/lecture_04.pdf`）与公开录像整理。*
