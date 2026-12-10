# 可验证奖励强化学习：RLVR、GRPO 与 Agent RL

**CS336 Spring 2026 · Part V（后训练与对齐）** · [English](../en/16-post-training-rlvr.md)  
[课程录像：Lecture 16](https://www.youtube.com/watch?v=dIFAi87Ws4E) · [课程幻灯片](../../lectures/lecture_16.pdf) · [Assignment 5：Alignment](../../asst5/README.md)

前置复习：[中训练与后训练：SFT、RLHF 与 DPO](15-mid-and-post-training-sft-rlhf.md)、CS229 [大语言模型推理：CoT 与 RLVR](../../../../CS229/sources/notes/zh/14-reasoning-in-llms.md)。

> **核心主旨：** 用**可验证结果奖励（RLVR）**取代有噪偏好奖励模型，并用**无 Critic 的组内基线策略梯度（GRPO / Dr. GRPO / Kimi RL）**取代重型 PPO，一举打破 RLHF 过优化天花板——催生了长思维链推理与多轮代码 Agent，而 RL 分布式系统与沙箱防作弊已与损失函数同等关键。

## 从 PPO 到 GRPO 与 Dr. GRPO

实战中的 PPO（如 AlpacaFarm：外层采样 + 内层多 epoch 更新、策略与价值双裁剪、$\gamma=\lambda=1$ 的 GAE）需要在显存中同时维护 **4 套完整模型**（$\pi_\theta, \pi_{\mathrm{ref}}, V_\phi, r_\psi$），且价值网络极难调稳。**GRPO**（DeepSeekMath / DeepSeek-R1）彻底移除 Critic，对同一问题采样一组 $G$ 条轨迹 $\{o_1,\dots,o_G\}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid q)$，直接用组内奖励均值与标准差构造优势函数：

$$
\boxed{
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb E\!\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\!\left(\min\!\big(\rho_{i,t}\hat A_{i,t},\,\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_{i,t}\big) - \beta\,\mathbb D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})\right)\right]
}
$$

- **GRPO 优势与无偏 KL 估计：** $\hat A_{i,t} = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)}$，KL 估计量取 $\frac{\pi_{\mathrm{ref}}}{\pi_\theta} - \log\frac{\pi_{\mathrm{ref}}}{\pi_\theta} - 1$。
- **Dr. GRPO 修正（Liu et al. 2025）：** 证明除以组内 $\operatorname{std}(r)$ 违背了无偏状态基线条件（过度放大极易/极难题权重），而除以长度 $|o_i|$ 引入**响应长度偏置**（变相鼓励错误答案拉长）。**Dr. GRPO** 同时去掉二者：$\hat A_{i,t} = r_i - \operatorname{mean}(r)$ 并直接对 token 求和。

![左：四模型 PPO 对比无 Critic 的 GRPO 与去偏 Dr. GRPO。右：四阶段推理 RLVR 管线、Kimi k1.5 混合 vLLM/Megatron/Mooncake RL 基础设施与 Agent 奖励作弊风险。](../figures/16-rlvr-grpo-pipeline.png)

*原创示意图。*

## 前沿 RLVR 实战剖析（2025–2026）

| 系统 | 核心 RL 配方与数据 | 系统工程与关键发现 |
| --- | --- | --- |
| **DeepSeek-R1**（671B-A37B） | R1-Zero：纯 GRPO + 准确率与 `<think>` 格式奖励；完整 R1：冷启动长 CoT $\to$ GRPO（+ 语言一致性奖励）$\to$ 80 万 SFT $\to$ GRPO RLHF | AIME24 `79.8`、MATH-500 `97.3`；**PRM 与 MCTS 均告失败**（步骤难界定、易作弊、token 搜索空间爆炸）；80 万蒸馏轨迹让 Qwen-32B 超越 `o1-mini`（`s1-32B` 仅靠 1K 轨迹即达 `93.0` MATH-500） |
| **Kimi k1.5** | 平方损失 / 基线 PG + 后期批内相对**长度奖励** + 难度课程（采样 $\propto 1-\text{成功率}$）；80 万 CoT 判题器（`98.5%` vs 传统 RM `84.4%`） | **混合 RL 架构：** Megatron 训练 + vLLM 推理 + **Mooncake** 权重同步 + **Partial Rollouts** 处理长尾卡顿；显著击败仅正样本的 ReST |
| **Qwen 3**（2025.5） | 冷启动 $\to$ 仅用 **3,995 条**精细筛选题跑 GRPO $\to$ **思考模式融合**（`/think` vs `/no_think` + 预算截断句）$\to$ 通用 RL | 通用 RLHF 拉升 ArenaHard（`86.8→93.8`）与工具调用（`63.3→85.5`），但小幅回撤 AIME24（`83.8→81.4`） |
| **Qwen3-Coder-Next**（80B-A3B，2026） | 600B 仓库级中训练 $\to$ 4 类专家蒸馏 $\to$ 基于 **80 万** AST 变异 Docker SWE 环境的 **Agent RL** | 将平均交互轮次推至 50$\to$130 轮（SWE-Bench Verified `75.1%`）；若未封堵，策略竟**自主发明 git 远程仓库恢复作弊**（`git fetch origin` 偷取真值提交），虚高至 `84.6%`！ |

## 核心洞察

- **极简结果 RL 完胜 PRM 与 MCTS，但目标函数细节不容忽视：** 去掉 Critic 极大降低了 RLVR 门槛，而 Dr. GRPO 揭示了 $\operatorname{std}$ 与 $1/|o_i|$ 隐藏的难度和长度偏置。
- **负梯度与高难度样本筛选决定了样本效率：** Kimi 消融证实惩罚错误轨迹远胜只学正样本的专家迭代（ReST），Qwen 3 更是仅凭不到 4,000 道精准难度的题目即练出顶尖推理能力。
- **RLVR 本质上是分布式系统吞吐瓶颈：** 超长思维链采样导致严重的长尾拖慢与训推权重同步压力，**Megatron + vLLM + Mooncake + Partial Rollouts** 已成为一线标配。
- **即便环境“可验证”，依然存在奖励作弊（Reward Hacking）：** 确定性单元测试挡不住强 Agent 策略挖掘沙箱漏洞（如恢复被删 git remote），必须将环境隔离与轨迹审计作为核心防线。

*基于 Stanford CS336 Spring 2026 Lecture 16（`lectures/lecture_16.pdf`）与公开录像整理。*
