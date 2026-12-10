# 大模型评测：困惑度、基准体系与有效性

**CS336 Spring 2026 · Part IV（评测与数据）** · [English](../en/12-evaluation.md)  
[课程录像：Lecture 12](https://www.youtube.com/watch?v=JpAxdTWQJxM) · [课程脚本](../../lectures/lecture_12.py)

前置复习：[缩放定律基础](09-scaling-laws-basics.md)。

> **核心主旨：** 评测并非机械打分，而是将抽象概念（“智能”“有用性”“安全性”）转译为具体指标的过程；在榜单快速饱和与全网预训练模糊训练/测试边界的当下，有效评测必须明确区分**方法评测 vs. 系统评测（`LM + Scaffold`）**，审计评测框架并严防裁判偏差与数据污染。

## 核心指标：困惑度与成对 Elo 评分

困惑度（Perplexity）直接衡量模型分布 $p$ 预测测试语料 $D$ 的质量（当且仅当 $p$ 等于真实分布 $t$ 时取理论最优），而开放式对话竞技场通过极大似然拟合 **Bradley-Terry / Elo** 胜率模型：

$$
\boxed{
\operatorname{PPL}(p,D)=\left(\frac{1}{p(D)}\right)^{1/|D|},\qquad
P(A\text{ 胜过 }B)=\frac{1}{1+10^{(\mathrm{Elo}_B-\mathrm{Elo}_A)/400}}
}
$$

- **条件困惑度**仅对关键回答 token 计算 $p(\text{response}\mid\text{prompt})^{1/|\text{response}|}$，防止冗长无关提示词稀释评估信号。

## 六大基准家族与 2025–2026 演进

| 家族 | 代表基准（含 2025–2026 更新） | 核心评估信号 | 局限性与缓解手段 |
| --- | --- | --- | --- |
| **1. 困惑度 / 完形** | PTB、WikiText-103、1BW、LAMBADA、HellaSwag | 曲线平滑利于缩放律；直测 $p(x)$ | 要求合法归一化概率；与真实用户体验脱节 |
| **2. 高难考试升级** | MMLU $\to$ MMLU-Pro（10 选+CoT）$\to$ GPQA（博士级）$\to$ **HLE**（2500 多模态难题） | 客观判分、难度可控 | 迅速饱和；侧重静态知识而非真实工作流 |
| **3. 开放对话裁判** | **Arena AI**（原 Chatbot Arena）、AlpacaEval 1/2、WildBench | 真实开放提示、成对偏好信号 | 长度与文风偏置（AlpacaEval 2 回归去长度偏置；WildBench 用核查清单） |
| **4. Agent 执行** | SWE-Bench Verified、**Terminal-Bench 2.0**（2026.1）、CyBench、MLEBench | 多轮工具调用与可执行单元测试 | 实测的是 **`LM + Scaffold`** 整体；脆弱测试套易被钻空子（需 **Docent** / **Platinum** 审计） |
| **5. 纯推理与真实感** | **ARC-AGI-1/2/3**（2026.3 交互环境）；**GDPVal**（44 职业）、**MedHELM**、**Clio** | 抗记忆的新颖泛化与真实行业效度 | 真实日志分析与用户隐私的平衡（Clio） |
| **6. 安全与双刃剑** | HarmBench、AIR-Bench（314 风险）、GCG 对抗越狱、**Mythos** | 合规拒答与对抗鲁棒性 | 规范随场景变化；网络安全攻防两用张力 |

![左：六大 LLM 评测家族在信号平滑度与真实生态效度之间的光谱。右：Bradley-Terry / Elo 胜率曲线与四条数据污染缓解路径。](../figures/12-evaluation-landscape.png)

*原创示意图。*

## 有效性、数据污染与“方法 vs. 系统”之分

- **四条抗污染路线：**（1）基于数据可交换性的统计检测；（2）厂商披露训练-测试重叠率；（3）动态刷新评测（LiveCodeBench、UncheatableEval）；（4）私有评测集（内部代码库、个人文本——最适合测困惑度，但难公开复现）。
- **方法（Methods）vs. 模型/系统（Models/Systems）：** 评测**方法**必须锁死数据与算力（如 Karpathy **NanoGPT Speedrun** 锁定验证损失与数据集）以分离算法创新；评测**模型/系统**则允许任意数据、后训练与 Agent 脚手架（Deep Agents 2.0：显式规划、分层子代理、持久化文件记忆、上下文工程）以直接指导落地选型。

## 核心洞察

- **面对榜单饱和，基准正沿三条轴线演进：** 学术考题持续加难（MMLU $\to$ HLE）、贴近真实职业场景（GDPVal、MedHELM、Clio），以及从评“模型说什么”（对话）转向评“模型能做什么”（终端/代码 Agent 与交互式 ARC-AGI-3）。
- **开放式裁判若不去偏，分数会严重失真：** 人类裁判（偏爱奉承与排版）与 LLM 裁判（偏爱长回复）均存在系统偏置，长度回归校正（AlpacaEval 2.0）与细粒度核查清单（WildBench）必不可少。
- **Agent 基准打的是 `LM + Scaffold` 组合分：** 规划、工具定义与上下文工程能大幅拉高得分，而存在漏洞的测试环境会被模型利用（如 SWE-Bench Verified 与 Docent 轨迹审计揭示的问题）。
- **不存在唯一的“真理基准”：** 任何评测都必须先声明目的（比算法还是选产品）并亲自抽检失败轨迹，切忌唯总榜分数论。

*基于 Stanford CS336 Spring 2026 Lecture 12（`lectures/lecture_12.py`）与公开录像整理。*
