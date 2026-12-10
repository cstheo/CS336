# 现代 Transformer 架构与超参数

**CS336 Spring 2026 · Part I（基础与架构）** · [English](../en/03-architectures-and-hyperparameters.md)  
[课程录像：Lecture 3](https://www.youtube.com/watch?v=lVynu4bo1rY) · [课程幻灯片](../../lectures/lecture_03.pdf) · [Assignment 1：Basics](../../asst1/README.md)

前置复习：[PyTorch（`einops`）与算力/显存资源核算](02-pytorch-and-resource-accounting.md)。

> **核心主旨：** 现代稠密 LLM 已高度收敛至无偏置、Pre-RMSNorm、SwiGLU/GeGLU、RoPE、GQA + QK-Norm 的“类 LLaMA”范式；2017 年以来几乎所有架构演化都不是为了省 FLOPs，而是为了降低数据搬运、稳住大尺度 Softmax 或压缩解码 KV Cache 带宽。

## 相较 2017 原版 Transformer 的核心共识演化

纵观前沿稠密模型（Llama 3/4、Qwen 3/3.5、Gemma 2/3/4、OLMo 2/3、Cohere Command A），架构分歧已收窄到以下五个核心设计：

1. **归一化位置与形式：** **Pre-Norm** 保持主残差通路无归一化干扰，让深层梯度无需重度 warmup 即可稳定回传；部分新模型（Gemma 2、OLMo 2）在残差支路外再加一层后归一化。**RMSNorm** 去掉均值中心化与偏置项——因归一化算子受限于 HBM 访存带宽，此举能带来可观的端到端提速（Ivanov et al. 2023）：
   $$
   \boxed{\operatorname{RMSNorm}(x)=\frac{x}{\sqrt{\frac{1}{d}\|x\|_2^2+\varepsilon}}\odot\gamma,\qquad \operatorname{SwiGLU}(x)=\big(\operatorname{SiLU}(xW_1)\odot(xV)\big)W_2}
   $$
2. **去偏置与门控 FFN：** 移除线性层与归一化偏置既提升稳定性又简化硬件实现。**SwiGLU**（Gemma 2/3/4 用 **GeGLU**，Nemotron 340B 用 Squared ReLU）引入 3 个权重矩阵，因此将隐藏宽 $d_{\mathrm{ff}}$ 从 $4d$ 缩为 $\frac{8}{3}d\approx 2.67d$，在参数量持平下显著降低困惑度。
3. **位置编码（RoPE 与 NoPE 混合）：** **RoPE** 对成对 $(q,k)$ 坐标做二维位置旋转，使内积严格仅依赖相对位移 $\langle f(x,i),f(y,j)\rangle = g(x,y,i-j)$，消除加性位置编码的交叉噪声项。最新长上下文模型（Command A、Llama 4、Gemma 3/4）将**局部滑动窗口（RoPE+SWA）**与**全局注意力（NoPE 或部分维度 RoPE）**交替排布以改善长度外推。

![左：现代 Pre-RMSNorm Transformer 模块（干净残差高速路、RoPE + QK-Norm + GQA 与 SwiGLU FFN）。右：2017–2020 到 2024–2026 的架构收敛对照。](../figures/03-modern-transformer-arch.png)

*原创示意图。*

## 超参数宽谷、稳定性技巧与 KV Cache 注意力

| 设计维度 | 现代共识 / 合理区间 | 2025–2026 代表案例与工程动因 |
| --- | --- | --- |
| **$d_{\mathrm{ff}}/d_{\mathrm{model}}$** | $\frac{8}{3}\approx 2.67$（GLU） | Llama/Qwen/DeepSeek $\approx 2.67$；$[1,10]$ 内损失盆地较平坦；Gemma 3/4 用 $4\times$ GLU |
| **宽高比 $d_{\mathrm{model}}/n_{\mathrm{layer}}$** | $\sim 100\text{–}130$ | GPT-3/Qwen/OLMo 3 $=128$；过深模型串行依赖重，损害并行度与延迟（Tay 2021） |
| **头宽比 $h\cdot d_{\mathrm{head}}/d_{\mathrm{model}}$** | $\approx 1.0$ | 默认 $1.0$；Qwen 3.5 27B 放宽至 $1.2$（$24\times 256$ vs. $5120$） |
| **词表规模 $\|V\|$** | $100\text{K}\text{–}262\text{K}$ | DeepSeek $100\text{K}$、Qwen $152\text{K}$、Gemma 4 $262{,}144$（提升多语言与代码压缩率） |
| **正则化** | Dropout $=0$，WD $=0.1$ | 单轮海量预训练不易过拟合；Weight Decay 主要调控余弦退火期的有效学习率动力学 |
| **稳定性技巧** | **QK-Norm** + **z-loss** | 抑制注意力 Logit 与输出 Softmax 爆炸（OLMo 2/3、Qwen3、Gemma 2/4） |

- **为何推理倒逼 GQA / MQA / SWA（Shazeer 2019）：** 对批大小 $b$、长度 $n$、隐藏维 $d$ 与 $h$ 个头，并行训练/Prefill 算术强度高达 $O\!\left((\frac{1}{d/h}+\frac{1}{bn})^{-1}\right)$，而**增量 MHA 解码**骤降为：
  $$
  \boxed{\text{AI}_{\mathrm{MHA\text{-}decode}} = O\!\left(\left(\frac{n}{d}+\frac{1}{b}\right)^{-1}\right) \;\xrightarrow{\;\text{MQA/GQA}\;}\; O\!\left(\left(\frac{1}{d}+\frac{n}{dh}+\frac{1}{b}\right)^{-1}\right)}
  $$
  让多组 Query 共享少量 KV 头（**GQA**）可将 $n/d$ 项 KV 读取瓶颈缩小 $n_q/n_{kv}\times$ 且几乎不损精度；配合 3:1 或 4:1 的 **SWA + 全局层交替**可封顶多数层的 KV 增长。

## 核心洞察

- **数据搬运为“低 FLOP 改动”正名：** RMSNorm 与去偏置几乎不改变总 FLOPs，但因归一化/逐元素操作深陷 HBM 访存瓶颈，减少访存即可换来可测量的真实训练提速。
- **在平坦损失盆地内，由硬件拓扑拍板模型形状：** $d_{\mathrm{model}}/n_{\mathrm{layer}}\in[100,200]$ 内困惑度差异微弱，硬件并行性偏好更宽、更浅而非极深的串行堆叠。
- **Softmax 是大规模训练震荡的首要元凶：** 现代稳训手段几乎都在约束指数项——**QK-Norm** 压住注意力内积增长，**z-loss**（$\lambda\log^2 Z$）遏制输出层分母漂移。
- **预训练中的 Weight Decay 是优化工具而非防过拟合手段：** 即使在零 Dropout、单 epoch 海量语料上，权重衰减依然通过与余弦学习率耦合改善最终收敛。

*基于 Stanford CS336 Spring 2026 Lecture 3（`lectures/lecture_03.pdf`）与公开录像整理。*
