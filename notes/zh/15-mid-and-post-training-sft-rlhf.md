# 中训练与后训练：SFT、RLHF 与 DPO

**CS336 Spring 2026 · Part V（后训练与对齐）** · [English](../en/15-mid-and-post-training-sft-rlhf.md)  
[课程录像：Lecture 15](https://www.youtube.com/watch?v=2oH6PWPrYFo) · [课程幻灯片](../../lectures/lecture_15.pdf) · [Assignment 5：Alignment](../../asst5/README.md)

前置复习：[预训练数据（下）](14-data-filtering-and-deduplication.md)、CS229 [策略梯度方法：REINFORCE 与 PPO](../../../../CS229/sources/notes/zh/16-policy-gradient-and-ppo.md)。

> **核心主旨：** 后训练把语言模型从**分布模仿**（预训练 / SFT）推向**策略优化**（RLHF / DPO），从而精准塑形行为与安全边界——但人类偏好代理奖励深受长度/文风混杂、古德哈特过优化与概率校准崩塌困扰。

## 中训练（Mid-training）与监督微调（SFT）

SFT 用精选示范上的交叉熵将底座模型转化为指令遵循与工具调用助手（语料从 FLAN、Alpaca、ShareGPT、OpenAssistant、Tülu 3 演进到 2026 年 Agent 工具调用数据集 **Nemotron-SFT-OpenCode-v1**）。

- **中训练（退火期混入）：** 在预训练末期学习率衰减阶段混入高质量数学、代码与指令数据（MiniCPM、JetMoE），再做短程 SFT，可有效缓解灾难性遗忘。
- **能力激发 vs. 幻觉诱发（Schulman 2023；Gekhman+ 2023）：** SFT 最擅长激发已有风格、格式与安全边界（仅约 500 条高质量安全样本即可大幅降害；Llama 3 与 Tülu 3 引入边界提示词平衡违规率与误拒率）。但若强行用 SFT 灌输底座从未学过的长尾事实（“Train Unknown”），行为克隆反而会教会模型**自信地编造幻觉**并拉低验证精度。

## RLHF（PPO）与直接偏好优化（DPO）

由于人类更擅长评判好坏而非亲笔写出完美长文（**生成–验证鸿沟**），RLHF 采集成对偏好 $(x, y_w \succ y_l)$（标注者正从低薪众包升级为 $50\text{–}120/\text{时}$ 领域专家，以及 GPT-4o / Constitutional AI 等 RLAIF 裁判），训练 **Bradley-Terry 奖励模型** $r_\theta(x,y)$，再用 **PPO-Clip**（或混入预训练项的 **PPO-ptx**）最大化带 KL 约束的期望奖励。

利用 KL 约束优化的闭式最优解 $\pi_r(y\mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)$，难算的配分函数 $Z(x)$ 在成对差值中精确消去，直接导出 **DPO**（以及 Tülu 3 的**长度归一化 DPO-norm** 与无参考模型 **SimPO**）：

$$
\boxed{
\mathcal{L}_{\mathrm{DPO}}(\pi_\theta;\pi_{\mathrm{ref}}) = -\mathbb E_{(x,y_w,y_l)}\!\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]
}
$$

$$
\nabla_\theta \mathcal{L}_{\mathrm{DPO}} = -\beta\,\mathbb E\!\left[\sigma(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w))\big(\nabla_\theta\log\pi_\theta(y_w\mid x) - \nabla_\theta\log\pi_\theta(y_l\mid x)\big)\right]
$$

![左：在线 RLHF（Bradley-Terry 奖励模型 + PPO）对比离线 DPO（配分函数 Z(x) 在成对差值中消去）。右：策略偏离 π_ref 过远时代理奖励虚高、真实奖励崩塌的古德哈特过优化现象。](../figures/15-sft-rlhf-dpo.png)

*原创示意图。*

## 经验权衡与 RLHF 典型失效模式

| 失效模式 / 权衡 | Lecture 15 关键实证 |
| --- | --- |
| **PPO vs. DPO 胜负依赖条件** | 强依赖 RM 规模与长度归一化：Ivison+ 2024 中大 RM PPO（`62.8`）$>$ DPO（`61.0`）；而 **Tülu 3** 中**长度归一化 DPO**（`57.3`）反超普通 DPO（`55.2`）、PPO（`55.5`）与 SimPO（`52.9`） |
| **偏好标注混杂偏置** | 标注者偏爱自信、分点且冗长的回答，在语气笃定时漏检事实错误率飙升 **22.3%**（Hosking+ 2024）；RLHF 使回复长度暴涨 $4\times$（59 $\to$ 243 tokens） |
| **奖励过优化（Goodhart）** | 超过一定 KL 距离后，代理 RM 分数继续飙升而真实黄金奖励掉头下滑（Gao+ 2022） |
| **模式坍塌与校准失效** | RLHF 压低输出熵，令期望校准误差飙升 $10\times$（ECE 从预训练 `0.007` 恶化至 PPO `0.074`） |

## 核心洞察

- **SFT 是行为激发器而非知识库：** 用 SFT 硬塞底座未知事实只会诱发幻觉；知识注入应留在预训练与中训练阶段，SFT 专注格式、工具协议与安全边界。
- **DPO 本质上是隐式 Bradley-Terry 奖励模型的极大似然估计：** 它省去了独立 RM 与在线采样，大幅简化系统，但在前沿效果上仍需结合迭代采样或长度归一化才能与强 RM 的在线 PPO 抗衡。
- **人类偏好数据天生带噪且严重受长度混杂：** RLAIF（UltraFeedback、Tülu 3）以 $1/10$ 成本达到 $0.98$ 系统级 Spearman 相关性，同时必须配合长度归一化遏制“注水长文”。
- **代理奖励过优化锁死了纯 RLHF 的能力上限：** 只要奖励模型是有噪代理，强行加大 RL 步数必然触发古德哈特坍塌——这直接催生了第 16 讲的**可验证奖励强化学习（RLVR）**。

*基于 Stanford CS336 Spring 2026 Lecture 15（`lectures/lecture_15.pdf`）与公开录像整理。*
