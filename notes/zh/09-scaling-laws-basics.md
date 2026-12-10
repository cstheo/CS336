# 缩放定律基础：Chinchilla 与算力最优训练

**CS336 Spring 2026 · Part III（缩放与推理）** · [English](../en/09-scaling-laws-basics.md)  
[课程录像：Lecture 9](https://www.youtube.com/watch?v=Q15rhEWZPQ4) · [课程幻灯片](../../lectures/lecture_09.pdf) · [Assignment 3：Scaling](../../asst3/README.md)

前置复习：[PyTorch（`einops`）与算力/显存资源核算](02-pytorch-and-resource-accounting.md)。

> **核心主旨：** 大语言模型交叉熵损失在参数量 $N$、数据量 $D$ 与总算力 $C=6ND$ 上遵循极为平滑的幂律，使团队能用小规模代理实验精确外推“万张 B200 跑一月”的资源配比——但**面向推理部署**的现代模型会刻意大幅“过训练”，远远越过 Chinchilla 的训练算力最优比。

## 幂律为何出现：统计直觉

幂律在双对数坐标系下呈直线（$L\propto n^{-\alpha}$），两个经典统计玩具模型提供了底层直觉：

- **参数均值估计：** $\mathbb E[(\hat\mu-\mu)^2]=\sigma^2/n \implies \log(\text{Error}) = -\log n + 2\log\sigma$（斜率 $-1$；方差变化只移动**截距**，不改斜率）。
- **$d$ 维非参数回归：** 边长 $n^{-1/d}$ 的分箱给出 $\text{Error}\propto n^{-1/d}$（启发 Bahri et al. 2021 将经验斜率 $\alpha$ 与数据流形内蕴维度挂钩——直觉有启发，但并非严密定理）。
- **数据分布与重复效应：** 改善数据质量/配比主要平移**截距**而非斜率（Hashimoto 2021）；重复有限唯一语料 $U_d$ 共 $R_d$ 轮会使有效 token 数 $D'(U_d, R_d)$ 边际递减。
- **临界批大小（Critical Batch Size）：** 增大批大小用更多样本 $E$ 换更少步数 $S$，临界批大小在 $S_{\min}$ 与 $E_{\min}$ 间取平衡（近似梯度噪声尺度 $\operatorname{Tr}(\Sigma_{\mathrm{grad}})/\|\nabla\mathcal L\|^2$），且随目标损失降低而增大。

## 联合缩放定律：Kaplan vs. Chinchilla

在固定算力 $C\approx 6ND$ 约束下，Chinchilla（Hoffmann et al. 2022）将验证损失分解为不可约熵 $E$、参数项与数据项：

$$
\boxed{
L(N,D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta},\qquad
C \approx 6ND \;\Longrightarrow\; N_{\mathrm{opt}}\propto C^{a},\; D_{\mathrm{opt}}\propto C^{b}\;\; (D_{\mathrm{opt}}\approx 20N_{\mathrm{opt}})
}
$$

- **Chinchilla 三种拟合法：**（1）**下包络法**（所有训练曲线对 FLOPs 取下包络呈幂律）；（2）**IsoFLOPs 法**（固定算力预算 $C$、扫描模型大小 $N$，凸曲线最低点连成幂律——最稳健，已推广至扩散模型与 MoE，见 Abnar et al. 2025）；（3）**联合参数拟合法**（Besiroglu et al. 2024 修正了原论文方法 3 的拟合误差，令三种方法完全一致）。
- **Kaplan（2020）为何得出不同结论（$N\propto C^{0.73}, D\propto C^{0.27}$）：** Kaplan 将词表嵌入参数排除在 $N$ 之外（扭曲小模型比例），并在小算力点使用了过长的固定 warmup。

![左：Chinchilla IsoFLOP 等算力曲线勾勒出算力最优前沿（D ≈ 20N）。右：代表模型的训练 token/参数比，展示现代推理导向的大幅过训练趋势。](../figures/09-scaling-laws-chinchilla.png)

*原创示意图。*

## 训练最优 vs. 推理最优过训练

| 模型 | Token / 参数比（$D/N$） | 所在区间 |
| --- | --- | --- |
| **GPT-3（2020）** | $2\times$ | 严重欠训练（Kaplan 时期） |
| **Chinchilla（2022）** | **$20\times$** | **训练算力最优** |
| **LLaMA 65B / Llama 2 70B** | $22\times$ / $29\times$ | 轻度过训练 |
| **Mistral 7B / Llama 3 70B** | $110\times$ / **$215\times$** | **推理最优深度过训练** |

## 核心洞察

- **细微实验口径差异即可彻底扭曲外推指数：** 漏算嵌入层参数或未随算力调整学习率调度，就足以把 Kaplan 推向过度偏重参数规模的错误配比。
- **训练算力最优几乎从不是全生命周期最优：** 大规模线上服务的推理总成本远超训练一次的 FLOPs，现代开源模型普遍按 Chinchilla $5\text{–}10\times$ 以上（$100\text{–}200+$ tokens/参数）过训练，以一次性训练换更小、更便宜的推理模型。
- **IsoFLOP 曲线是超越稠密模型的首选工程工具：** 固定 $C$ 扫 $N$（方法 2）无需脆弱的五参非线性拟合，可直接标定 MoE（Abnar+ 2025）与扩散模型的最优结构。
- **平滑预训练损失不保证平滑下游能力：** 交叉熵严格服从幂律，但下游任务指标（Tay+ 2023）常出现跳变或非单调波动——缩放定律应作导航仪而非盲信教条。

*基于 Stanford CS336 Spring 2026 Lecture 9（`lectures/lecture_09.pdf`）与公开录像整理。*
