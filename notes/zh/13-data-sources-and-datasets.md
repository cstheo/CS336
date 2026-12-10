# 预训练数据（上）：数据来源、演进史与版权合规

**CS336 Spring 2026 · Part IV（评测与数据）** · [English](../en/13-data-sources-and-datasets.md)  
[课程录像：Lecture 13](https://www.youtube.com/watch?v=-qm0ln33G24) · [课程脚本](../../lectures/lecture_13.py) · [Assignment 4：Data](../../asst4/README.md)

前置复习：[大模型评测](12-evaluation.md)。

> **核心主旨：** *数据不会从天上掉下来*——预训练质量建立在高度工程化且受法律严密约束的流水线（`实时网页 → 抓取转储 → HTML 抽取 → 质量过滤 → 去重`）之上，如今已是拉开前沿模型差距的头号护城河。

## 三阶段数据漏斗与核心原始数据源

现代大模型沿“**体量递减、质量递增**”的三阶段漏斗训练：**预训练**（$10\text{T–}36\text{T}$ tokens，如 Llama 3 15T、Qwen3 36T；OLMo 2）$\to$ **中训练**（退火阶段混入高质 STEM/代码/长文本；Dolmino）$\to$ **后训练**（SFT/RLHF/RLVR；Tülu 3）。因竞争与版权压力，开源权重模型越来越少放出 Base 模型（如 Qwen3.5-397B-A17B 仅发布 Instruct 版），且几乎不再披露完整训练语料。

- **四大核心原始源（2026 年快照）：**
  - **Common Crawl：** 累计 300B+ 网页（2026 年 4 月快照：2.19B 页、372.2 TB）。从原始 **WARC** HTML 自行抽取远胜官方有损 **WET** 文本：DCLM 消融中 `trafilatura`（`24.5` CORE）与 `resiliparse`（`24.1`）领先 WET（`20.7`）高达 $+3.4\text{–}3.8$ 分。
  - **Wikipedia**（67M 词条、361 语言；需防转储前数据投毒）、**GitHub & Software Heritage**（420M+ 仓库 / 28M 公开；GitHub Archive 小时级 PR 事件流）以及 **arXiv**（约 300 万篇论文含 LaTeX 源码）。
- **抓取壁垒与版权边界：** `robots.txt`、Cloudflare 与 ToS 限制持续收紧（“Decline of Consent”）。美国 1976 版权法规定作品一旦固定即自动受保护，训练主要依赖**协议授权**（CC 许可、Google–Reddit / OpenAI–StackExchange 等商业采买）或**合理使用（Fair Use §107）**。2025 年两起关键简易判决（*Bartz v. Anthropic*、*Kadrey v. Meta*）在特定记录下认定模型训练本身属合理使用，但**盗版获取**（LibGen、Books3 等影子图书馆）触发了毁灭性赔偿（Anthropic 15 亿美元和解）。

![左：从十万亿级预训练经中训练到后训练的三阶段数据漏斗。右：HTML 抽取器与模型质量过滤在 DCLM CORE 和 Nemotron-CC MMLU 上的实测收益。](../figures/13-pretraining-data-pipeline.png)

*原创示意图。*

## 预训练语料演进史（2019–2025）

| 时期 / 语料 | 规模 | 核心清洗范式跃迁 |
| --- | --- | --- |
| **BERT / GPT-2 WebText / C4（2019）** | 40 GB – 156B tok | 文档级语料、Reddit 高赞外链代理、手工 C4 规则（标点、敏感词、删 `{`） |
| **CCNet（2019）/ GPT-3（2020）** | 400B tok | Wikipedia KenLM 5-gram 困惑度过滤；线性质量分类器 `{WebText, Wiki, Books}` vs. CC |
| **The Pile（2021）/ LLaMA（2023）** | 275B – 1.2T tok | 22 个精配领域（`jusText`、arXiv、StackExchange、Books3）；开源复现 RedPajama / SlimPajama |
| **RefinedWeb（2023）/ FineWeb / Dolma（2024）** | 600B – 15T tok | “高质量网页足矣”：WARC + `trafilatura`、Gopher/C4 规则、MinHash/Bloom 去重与 PII 脱敏 |
| **DCLM（2024）** | 3.8T（筛自 240T） | 用 OpenHermes-2.5 + ELI5 为正样本、RefinedWeb 为负样本训练 **fastText 分类器**（`30.2` vs `27.5` CORE） |
| **Nemotron-CC（2024）** | 6.3T（1.1T HQ） | 破解 90% 过度丢弃：`jusText` 提产 + 分类器集成（Nemotron-340B + DCLM）+ **LLM 合成改写**（MMLU `59.0` vs FineWebEdu `42.9`） |
| **The Stack v2（2024）/ Common Pile（2025）** | 3.1TB+ / 8TB | 线性化 PR Diff + LLVM IR 配对（Stack v2）；纯宽松许可 **Comma v0.1-1T**（法律干净但 token 稀缺） |

## 核心洞察

- **务必从原始 WARC 抽取而非直接用 WET：** 有损 HTML 转纯文本会永久抹掉结构、代码与公式信号（`trafilatura`/`resiliparse` 领先 WET 近 4 个 CORE 点；超大规模时 `jusText` 可挽回更多有效 token）。
- **模型过滤大获全胜，但随即撞上 token 枯竭墙：** 指令数据引导的 fastText 分类器（DCLM）碾压手工规则，但筛掉 90% 网页会饿死 15T–36T 训练——倒逼 **Nemotron-CC** 走向“分类器集成 + LLM 合成改写”。
- **版权司法实践将“数据获取合法性”与“模型训练”严格剥离：** 2025 年判决把合理使用留给合规获取样本上的训练，却对盗版渠道施以天价罚单；而纯宽松许可语料（Common Pile）短期内仍受限于高质量 token 总量不足。

*基于 Stanford CS336 Spring 2026 Lecture 13（`lectures/lecture_13.py`）与公开录像整理。*
