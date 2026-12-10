# 缩放定律实践：WSD 调度、μP 迁移与前沿配方

**CS336 Spring 2026 · Part III（缩放与推理）** · [English](../en/11-scaling-laws-details.md)  
[课程录像：Lecture 11](https://www.youtube.com/watch?v=vTfEyOyzV9E) · [课程幻灯片](../../lectures/lecture_11.pdf) · [Assignment 3：Scaling](../../asst3/README.md)

前置复习：[缩放定律基础](09-scaling-laws-basics.md)。

> **核心主旨：** 将教科书级 Chinchilla 定律落地到前沿大训，必须攻克三大工程瓶颈：用 **WSD 学习率调度**消除 $O(n^2)$ 余弦重跑开销、用 **$\mu$P** 或经验幂律拟合解决跨宽度超参迁移，并控制权重衰减与 **Muon** 等优化器混杂因子。

## 让缩放扫描算得起：WSD 学习率调度

标准余弦调度绑定总 token 预算 $D$，导致测绘多个数据点时必须从头重训（$O(n^2)$ 成本）。**Warmup–Stable–Decay（WSD）** 跑一条长程恒定学习率主干，在任意检查点分叉拉出廉价退火尾段（**MiniCPM** 约 10% 衰减；**DeepSeek** 快速 warmup + 两段 10% 衰减），以极低成本复现甚至持平余弦最终损失。

## 最大更新参数化（$\mu$P）的核心推导

在标准参数化（SP：$\sigma_l=1/\sqrt{n_{l-1}}, \eta_l=\Theta(1)$）下，宽度 $n_l$ 增大时最优学习率持续左漂，小模型调出的超参无法直接迁移。**$\mu$P**（Yang et al. 2022）对深层线性映射 $h_l = W_l h_{l-1}$ 施加两条稳定性公理：

1. **A1（初始化稳定）：** 逐元素激活保持 $\Theta(1)\iff \|h_l\|_2 = \Theta(\sqrt{n_l})$，要求谱范数 $\|W_l\|_* = \Theta(\sqrt{n_l/n_{l-1}})$。
2. **A2（单步更新稳定）：** 一步梯度更新引起的激活变化保持 $\Theta(1)\iff \|\Delta h_l\|_2 = \Theta(\sqrt{n_l})$，要求 $\|\Delta W_l\|_* = \Theta(\sqrt{n_l/n_{l-1}})$。

结合随机矩阵谱范数集中律 $\|W_l\|_*\to \sigma(\sqrt{n_{l-1}}+\sqrt{n_l})$ 与梯度尺度 $\|\nabla_{W_l}\ell\|_*=\Theta(\sqrt{n_{l-1}/n_l})$，直接导出 $\mu$P 与 SP 的精确对照法则：

$$
\boxed{
\begin{aligned}
\textbf{SP:}\quad &\sigma_l = \Theta\!\left(\frac{1}{\sqrt{n_{l-1}}}\right),\quad \eta_l = \Theta(1) \\
\boldsymbol{\mu}\textbf{P:}\quad &\sigma_l = \Theta\!\left(\frac{1}{\sqrt{n_{l-1}}}\min\!\left(1,\sqrt{\frac{n_l}{n_{l-1}}}\right)\right),\quad
\eta_l^{\mathrm{SGD}} = \Theta\!\left(\frac{n_l}{n_{l-1}}\right),\quad
\eta_l^{\mathrm{Adam}} = \Theta\!\left(\frac{1}{n_{l-1}}\right)
\end{aligned}
}
$$

![左：WSD 调度从单一恒定主干分叉多条 10% 衰减尾段，避免 O(n²) 余弦重跑。右：SP 最优学习率随宽度漂移，而 μP 将不同宽度的最优点对齐到同一学习率。](../figures/11-wsd-mup-scaling.png)

*原创示意图。*

## 前沿公开缩放配方与优化器混杂因子

| 团队 / 模型 | 参数化 | 学习率 / 批大小策略 | 调度与数据参数比 |
| --- | --- | --- | --- |
| **MiniCPM（2024）** | **$\mu$P** | 恒定学习率（`lr=0.01`, `scale_emb=12`, `scale_depth=1.4`）+ Kaplan 批大小律 | WSD（~10% 衰减）；M1 & M3 高 $D/N$ |
| **DeepSeek（2024）** | 非 $\mu$P | 筛选距最优损失 0.25% 内的近优运行拟合经验幂律 | 类 WSD（两段 10% 衰减）；IsoFLOP M2 |
| **Llama 3（2024）** | 经验拟合 | IsoFLOP + 算力到下游基准预测曲线 | IsoFLOP **39:1**（$D:N$） |
| **Hunyuan（2024）** | 经验拟合 | MoE IsoFLOP 缩放 | **96:1**（数据 : 激活参数） |
| **Kimi K2（2025）** | 经验拟合 | **Muon** 优化器（Newton-Schulz 近似矩阵正交化 $B_t=USV^\top\to UV^\top$） | 前沿尺度的 MoE 稀疏度缩放定律 |

- **经验 LR/Batch 陷阱（StepFun、InternLM / Zhou+ 2026、Delphi）：** 最优批大小主要随数据量 $D$ 扩展；机械套用 $\sqrt{\text{batch}}$ 放大 LR 可能直接发散（Delphi Cautious AdamC），且从余弦切到 WSD 后 LR 随 $D$ 的变化规律会发生改变。

## 核心洞察

- **工业界两大超参迁移流派并行且均已验证：** MiniCPM / CerebrasGPT 用 $\mu$P 锁定跨宽度最优学习率不变；DeepSeek / Qwen / StepFun 跳过 $\mu$P，直接基于近优小模型群组拟合 LR/Batch 经验幂律。
- **$\mu$P 对架构改动稳健，但易被现代正则化破坏：** SwiGLU、Squared ReLU 与批大小变化下 $\mu$P 迁移良好，而**强 Weight Decay（$0.1$）**、可学习 **RMSNorm 增益**及符号类优化器（如 Lion）可能破坏零样本迁移。
- **WSD 一举打通缩放扫描与中训练（Mid-training）：** 主干与退火解耦后，不仅 Chinchilla 扫描成本骤降，还天然支持在退火阶段混入高质语料与长上下文。
- **优化器评测极易被尺度与过训练比混淆：** 矩阵正交化优化器 **Muon** 已在 Kimi K2 前沿规模证明有效，但公平对比任何新优化器都必须为其独立重测 LR/Batch 缩放定律。

*基于 Stanford CS336 Spring 2026 Lecture 11（`lectures/lecture_11.pdf`）与公开录像整理。*
