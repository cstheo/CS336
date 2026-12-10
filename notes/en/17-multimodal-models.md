# Multimodal Language Models

**CS336 Spring 2026 · Part V (Post-Training & Alignment)** · [中文版](../zh/17-multimodal-models.md)  
[Recording: Lecture 17](https://www.youtube.com/watch?v=26FtD08ZpOU) · [Lecture script](../../lectures/lecture_17.py)

Review first: [Transformer architectures and hyperparameters](03-architectures-and-hyperparameters.md), [Post-training II: RLVR](16-post-training-rlvr.md).

> **Main idea:** Modern multimodal models extend Transformers into omni-modal systems by **tokenizing vision and video**, navigating a core design tension between **continuous semantic encoders** (strong OCR/understanding, no native pixel generation) and **discrete VQ tokenizers** (unified understanding + generation, weaker detail and modality-entropy instability).

## Contrastive vision-language encoders: CLIP vs. SigLIP

Training a vision encoder by predicting full captions is sample-inefficient; **contrastive alignment** projects normalized image and text embeddings ($I_e, T_e$) into a shared space with temperature $e^t$ and cosine similarity $S_{ij} = (I_e T_e^\top)_{ij} e^t$. **CLIP** (400M pairs, ViT-L/14@336px $\to 24\times 24 = 576$ patches) uses batch-wide symmetric softmax InfoNCE, whereas **SigLIP** (WebLI) replaces softmax with independent pairwise binary sigmoid loss ($y_{ij}=2\mathbb I[i=j]-1\in\{+1,-1\}$):

$$
\boxed{
\mathcal{L}_{\mathrm{CLIP}} = -\frac{1}{2n}\sum_{i=1}^n\!\left[\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ij}}} + \log\frac{e^{S_{ii}}}{\sum_j e^{S_{ji}}}\right]
\quad\text{vs.}\quad
\mathcal{L}_{\mathrm{SigLIP}} = \frac{1}{n}\sum_{i=1}^n\sum_{j=1}^n \log\!\Big(1+\exp(-y_{ij}(S_{ij}+b))\Big)
}
$$

- **Why SigLIP wins in systems and scale:** Removing global softmax eliminates cross-device batch synchronization, outperforms CLIP at smaller batches ($<16\text{K}$), scales up to $1\text{M}$ (32K suffices), and slashes training cost (**5 days on 32 TPUv4** vs. CLIP's **10 days on 256 TPUv3**).

![Left: CLIP batch-wide symmetric InfoNCE vs. SigLIP decoupled pairwise sigmoid loss. Right: continuous VLM adapter architecture (LLaVA / Qwen2-VL / Qwen3-VL) vs. discrete early-fusion omni model (Chameleon).](../figures/17-multimodal-vlm-architectures.png)

*Original illustration.*

## Continuous VLM adapters vs. discrete early-fusion omni models

| Model family | Vision tokenization & geometry | Training & capabilities |
| --- | --- | --- |
| **LLaVA** (2023) | CLIP ViT-L/14 + simple linear projection $W$ + Vicuna | 2-stage (align $W$ $\to$ train $W$+LLM) on 158K GPT-4 synthetic COCO pairs |
| **LLaVA-OneVision** (2024) | **SigLIP** + 2-layer MLP + Qwen-2 72B; **AnyRes** tiling ($a\times b$ crops + global view) | Fixes destructive `336×336` crop; balances tokens across image/multi-image/video; transfers to GUI agents |
| **Qwen2-VL** (2024) | Dynamic resolution + **$2\times 2$ spatial patch merge** ($224^2\to 256\to 64+2=66$ toks); **3D MRoPE** `(t,h,w)` | Video at 2 fps (up to 16K toks); preserves native aspect ratios |
| **Qwen3-VL** (235B-A22B, 2026) | **SigLIP-2** + **Interleaved MRoPE** `[t w h t w h…]` + **explicit video timestamp tokens** + **DeepStack** cross-layer injection | 4 stages (S0: 67B merger @8K $\to$ S1: 1T @8K $\to$ S2: 1T @32K $\to$ S3: 100B @**256K**); $\sqrt{\text{len}}$ per-token loss weighting; SOTA DocVQA (`97.1`), OCRBench (`920`), GUI agents |
| **Chameleon** (2024) | **Discrete VQ-VAE:** `512×512` $\to 32\times 32 = 1024$ discrete tokens ($|V_{\mathrm{img}}|=8192$) + BPE text | Unified early-fusion AR understanding **and** image generation; needed **QK-Norm + z-loss** to stop modality norm explosion |

## Core insights

- **SigLIP decouples contrastive pretraining from massive synchronized batches:** Switching from $n$-way softmax to pairwise binary logistic loss cuts compute by $>10\times$ and enables chunked multi-device training.
- **Resolution preservation and 3D positional design separate frontier VLMs from early adapters:** Replacing fixed `336×336` crops with dynamic resolution ($2\times 2$ patch merging), Interleaved MRoPE (giving `t, w, h` equal access to all frequency bands), explicit timestamps, and DeepStack drives DocVQA/OCR/GUI breakthroughs.
- **Modality entropy mismatch destabilizes joint multimodal training:** Low-entropy text tokens collide with high-entropy image/video tokens—triggering norm growth and logit drift (fixed by **QK-Norm + z-loss** in Chameleon) or long-video loss domination (fixed by **square-root per-token loss** in Qwen3-VL).
- **Understanding and generation pull visual representations in opposite directions:** Contrastive continuous encoders preserve fine-grained semantics/OCR but cannot natively synthesize pixels, whereas discrete VQ tokens unify generation at the cost of fine visual detail—making hybrid continuous-encoder + diffusion-head pipelines the pragmatic frontier default.

*Based on Stanford CS336 Spring 2026 Lecture 17 (`lectures/lecture_17.py`) and public Stanford Online recording.*
