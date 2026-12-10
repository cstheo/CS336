# 预训练数据（下）：过滤、去重、配比与合成数据

**CS336 Spring 2026 · Part IV（评测与数据）** · [English](../en/14-data-filtering-and-deduplication.md)  
[课程录像：Lecture 14](https://www.youtube.com/watch?v=5sxHosTLPF8) · [课程脚本](../../lectures/lecture_14.py) · [Assignment 4：Data](../../asst4/README.md)

前置复习：[预训练数据（上）](13-data-sources-and-datasets.md)。

> **核心主旨：** 万亿级 token 数据工程依赖**线性时间概率算法**（轻量分类器、MinHash + LSH）与**尺度一致的代理实验**（模拟轮次、随尺度放宽过滤阈值），确保小规模筛出的配方在放大到万亿规模时不会因重复而过拟合。

## 文本转换与质量过滤算法

原始 HTML 与 PDF 需高保真解析（`trafilatura`/`resiliparse`/`jusText`；**FinePDFs** 对重抓 PDF 使用 VLM 驱动的 RolmOCR / Docling）。过滤本质上是用目标高质量分布 $T$ 给原始语料 $R$ 打分：

- **生成式打分（KenLM）：** $\text{score}(x) = p_T(x)$（如 OpenMathText 用 ProofPile KenLM $\text{PPL}<15000$ + LaTeX 规则 + fastText 筛出 14.7B 数学语料，1.4B 模型击败 $20\times$ 原始数据）。
- **判别式打分（fastText / 蒸馏分类器）：** $\text{score}(x) = p(T\mid x)$——fastText 在 CPU 速度下胜任 176 语种识别与质量打分；**phi-1** 将 GPT-4 教育评分蒸馏给随机森林；**GPT-3** 用随机 Pareto 采样（$\text{Pareto}(\alpha=9) > 1-\text{score}(x)$）保留长尾多样性。
- **尺度依赖阈值：** 严苛过滤（如 `dclm` 98M 唯一 token）前期下降快，但一旦多轮重复便迅速过拟合；更长训练预算下必须放宽阈值（`med_quality` 甚至未过滤 `resiliparse`）换取唯一 token 供给。

## 去重：精确哈希、MinHash 与局部敏感哈希（LSH）

网页语料存在极端重复（如 C4 中某条商品描述重复 61,036 次），加剧记忆化并浪费算力。精确去重在 MapReduce 上使用非加密高速哈希（**MurmurHash**、CityHash——切忌用慢速 SHA-256）。近似去重通过 **MinHash + LSH** 将 $O(N^2)$ 两两 Jaccard 比对降至 **$O(N)$**：

$$
\boxed{
\Pr\big[h_{\min}(A)=h_{\min}(B)\big] = \operatorname{Jaccard}(A,B) = \frac{|A\cap B|}{|A\cup B|},\qquad
P(\text{碰撞}\mid s) = 1 - (1 - s^r)^b,\qquad
t = \left(\frac{1}{b}\right)^{1/r}
}
$$

将 $n = b\cdot r$ 个 MinHash 签名划为 $b$ 个条带（每带 $r$ 行，带内全等 AND、带间任一相等 OR），在阈值 $t=(1/b)^{1/r}$ 处形成陡峭 S 型相变，碰撞概率约 $1-1/e\approx 0.632$（如 Lee et al. 2022 取 $b=20, r=450\implies t\approx 0.9934$）。增大 $r$ 使阈值右移且更陡；增大 $b$ 使阈值左移。

![左：MinHash + LSH 碰撞概率 S 曲线随 (b, r) 在阈值 t = (1/b)^(1/r) 附近的相变。右：随训练 token 增长，过严过滤因多轮重复过拟合，而大池语料持续下降。](../figures/14-minhash-lsh-mixing.png)

*原创示意图。*

## 数据配比、模拟轮次与 Agent 合成数据

领域配比 $p(s)$ 决定了有限数据源 $N_s$ 的重复轮数：$\text{epochs}(s) = p(s)\cdot N_{\mathrm{train}}/N_s$。若在 1T 训练中把仅 10B 的稀缺高质源配到 $p=0.5$，就会硬生生重复 **50 轮**导致严重过拟合！

- **配比优化方法：** 温度采样（$p(s)\propto N_s^\alpha$）；**UniMax**（为每源封顶最大轮数 $C$）；基于回归的配比优化（**RegMix** LightGBM、**DML**、**AutoScale**、**BiMix**、**CLIMB** 以及 2026 年 **OlmixBase**——按任务做对数线性回归并显式加入重复约束）。
- **模拟轮次（Simulated Epoching, 2025）：** 在小规模代理实验时把所有数据源容量按 $\rho = N_{\mathrm{small}}/N_{\mathrm{large}}$ 等比缩减，使小实验中的重复动力学与万亿规模严格对齐。
- **2025–2026 推理与 Agent 合成 SFT：** **OpenThoughts**（120 万条、每题 16 次采样；出人意料的是 **QwQ-32B** 竟然比更强的 DeepSeek-R1 更适合做蒸馏教师！）；**SWE-smith**（向 128 仓库注错生成 5 万题）；**SWE-rebench**（2.1 万可执行 Python PR 任务）；**SWE-Zero**（从 Qwen3-Coder-480B / `mini-coder-1.7b` 蒸馏 30 万 $\to$ 1200 万条**免执行** PR 轨迹，剥离未来提交以防“git 作弊”）。

## 核心洞察

- **不存在放之四海而皆准的质量阈值：** 过滤是在“单 token 质量”与“唯一 token 供给”间做权衡，训练预算越大，最优阈值必然越宽松。
- **MinHash + LSH 把二次近似去重化为可调线性过滤器：** 参数 $(b,r)$ 直接精确控制相似度门槛 $t=(1/b)^{1/r}$ 与误报/漏报斜率。
- **不做模拟轮次的小规模配比实验必然失真：** 若不按 $N_{\mathrm{small}}/N_{\mathrm{large}}$ 同步缩小稀缺源容量，代理实验永远不会撞到过拟合边界，从而在放大时灾难性高估小语料权重。
- **最强模型不等于最佳教师，且大规模 Agent 合成未必依赖执行环境：** 教师推理风格往往比峰值精度更关键（OpenThoughts 中 QwQ-32B 胜过 R1）；前沿代码模型的内在“世界模型”让 SWE-Zero 绕过 Docker 瓶颈扩展至千万级轨迹。

*基于 Stanford CS336 Spring 2026 Lecture 14（`lectures/lecture_14.py`）与公开录像整理。*
