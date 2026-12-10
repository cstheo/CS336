# 多模态基础模型：对比编码、VLM 与原生统一架构

**CS336 Spring 2026 · Part V（后训练与对齐）** · [English](../en/17-multimodal-models.md)  
[课程录像：Lecture 17](https://www.youtube.com/watch?v=26FtD08ZpOU) · [课程脚本](../../lectures/lecture_17.py)

前置复习：[现代 Transformer 架构与超参数](03-architectures-and-hyperparameters.md)、[可验证奖励强化学习](16-post-training-rlvr.md)。

> **核心主旨：** 现代多模态模型通过**将图像与视频 token 化**把 Transformer 推广为全模态系统，核心设计张力在于**连续语义编码器**（OCR 与理解极强、无法原生出图）与**离散 VQ 分词器**（理解与生成统一、但细节折损且跨模态熵失衡引发训练震荡）之间的路线抉择。

## 对比视觉-语言编码器：CLIP vs. SigLIP

直接预测完整图像描述样本效率极低；**对比学习**将归一化图像与文本特征（$I_e, T_e$）映射到共享空间并计算缩放相似度 $S_{ij} = (I_e T_e^\top)_{ij} e^t$。**CLIP**（4 亿图文对，ViT-L/14@336px $\to 24\times 24 = 576$ 图块）使用全批对称 Softmax InfoNCE，而 **SigLIP**（WebLI）将其改写为彼此独立的成对二元 Sigmoid 损失（$y_{ij}=2\mathbb I[i=j]-1\in\{+1,-1\}$）：

$$
\boxed{
\mathcal{L}_{\mathrm{CLIP}} = -\frac{1}{2n}\sum_{i=1}^n\!\left[\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ij}}} + \log\frac{e^{S_{ii}}}{\sum_j e^{S_{ji}}}\right]
\quad\text{vs.}\quad
\mathcal{L}_{\mathrm{SigLIP}} = \frac{1}{n}\sum_{i=1}^n\sum_{j=1}^n \log\!\Big(1+\exp(-y_{ij}(S_{ij}+b))\Big)
}
$$

- **SigLIP 的系统与扩展优势：** 移除全局 Softmax 消除了跨设备全批同步，在小批次（$<16\text{K}$）下表现优于 CLIP、支持分块扩展到 1M 批次（32K 已足够），训练算力锐减（**32 颗 TPUv4 跑 5 天** vs. CLIP **256 颗 TPUv3 跑 10 天**）。

![左：CLIP 全批对称 InfoNCE 对比 SigLIP 解耦成对 Sigmoid 损失。右：连续视觉编码适配器路线（LLaVA / Qwen2-VL / Qwen3-VL）对比离散早期融合全模态路线（Chameleon）。](../figures/17-multimodal-vlm-architectures.png)

*原创示意图。*

## 连续 VLM 适配器 vs. 离散早期融合全模态模型

| 模型家族 | 视觉 Token 化与空间几何 | 训练策略与核心能力 |
| --- | --- | --- |
| **LLaVA**（2023） | CLIP ViT-L/14 + 极简线性投影 $W$ + Vicuna | 两阶段（先对齐 $W$ $\to$ 再联训 $W$+LLM），15.8 万 GPT-4 合成 COCO 对话 |
| **LLaVA-OneVision**（2024） | **SigLIP** + 两层 MLP + Qwen-2 72B；**AnyRes** 分块（$a\times b$ 切片 + 全局缩略图） | 解决 `336×336` 裁剪毁字问题；统一平衡单图/多图/视频 token 预算，涌现 GUI Agent 迁移 |
| **Qwen2-VL**（2024） | 动态分辨率 + **$2\times 2$ 空间块合并**（$224^2\to 256\to 64+2=66$ tokens）；**3D MRoPE** `(t,h,w)` | 2 fps 视频（上限 16K tokens），保留原生纵横比 |
| **Qwen3-VL**（235B-A22B，2026） | **SigLIP-2** + **交错 MRoPE** `[t w h t w h…]` + **显式视频时间戳 token** + **DeepStack** 跨层视觉注入 | 四阶段（S0: 67B 对齐 @8K $\to$ S1: 1T @8K $\to$ S2: 1T @32K $\to$ S3: 100B @**256K**）；$\sqrt{\text{len}}$ 损失加权；DocVQA（`97.1`）、OCRBench（`920`）与 GUI Agent 全面领先 |
| **Chameleon**（2024） | **离散 VQ-VAE：** `512×512` $\to 32\times 32 = 1024$ 离散视觉 token（$|V_{\mathrm{img}}|=8192$）+ BPE 文本 | 原生早期融合自回归理解 **+** 生图；必须靠 **QK-Norm + z-loss** 压住跨模态范数爆炸 |

## 核心洞察

- **SigLIP 打破了对比预训练对超大同步批次的依赖：** 把 $n$ 路 Softmax 改造成成对二元逻辑回归，削减超 $10\times$ 训练算力并天然适配分块分布式计算。
- **原生分辨率与三维位置几何决定了前沿 VLM 上限：** 放弃死板 `336×336` 裁剪，转向动态分辨率（$2\times 2$ 压缩）、交错 MRoPE（让 `t, w, h` 均分高低频旋转维度）、显式时间戳与 DeepStack 跨层融合，是攻克文档 OCR、长视频与 GUI Agent 的核心密码。
- **跨模态熵失衡是联合训练失稳的根源：** 低熵文本 token 与高熵图像/视频 token 同堂竞争，极易诱发范数漂移（Chameleon 靠 **QK-Norm + z-loss** 兜底）或长视频主导梯度（Qwen3-VL 用 **平方根归一化单 token 损失** 平衡）。
- **理解与生成对视觉表征存在根本拉扯：** 连续对比编码器保住了细粒度语义与 OCR 却无法原生合成像素，离散 VQ 统一了生成却损失细节——因此“连续视觉编码器 + Transformer + 扩散生图头”成为当前最务实的工程主流。

*基于 Stanford CS336 Spring 2026 Lecture 17（`lectures/lecture_17.py`）与公开录像整理。*
