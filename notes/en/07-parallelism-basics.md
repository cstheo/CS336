# Parallelism Basics: Collectives, Interconnects, and Primitives

**CS336 Spring 2026 · Part II (Systems & Parallelism)** · [中文版](../zh/07-parallelism-basics.md)  
[Recording: Lecture 7](https://www.youtube.com/watch?v=SzpOcwdIL0Y) · [Lecture script](../../lectures/lecture_07.py) · [Assignment 2: Systems](../../asst2/README.md)

Review first: [Kernels, Triton, and profiling](06-kernels-triton-and-xla.md).

> **Main idea:** Distributed training extends the single-GPU memory hierarchy outward across NVLink and InfiniBand; decomposing `All-Reduce` into `Reduce-Scatter + All-Gather` provides the exact communication primitive unifying Data, ZeRO, Tensor, Pipeline, and Expert parallelism.

## Datacenter interconnect hierarchy

Single-GPU optimization bridges SRAM and HBM; multi-GPU training bridges a second $100\times+$ bandwidth cliff across nodes and pods:

| Tier | Scope | Fabric / Interconnect | Bandwidth | Key systems property |
| --- | --- | --- | --- | --- |
| **Intra-GPU** | 1 GPU | HBM3e (B200) | $8.0\text{ TB/s}$ | GPU main memory |
| **Scale-up domain** | 1 Node (8 GPUs) or NVL72 rack (72 GPUs) | **NVLink 5.0 / NVSwitch** | $1.8\text{ TB/s}$ | High-BW all-to-all; required for blocking TP |
| **Commodity host bus** | 1 Node | PCIe 7.0 ($\times 16$) | $242\text{ GB/s}$ | Standard GPU-CPU/NIC bus |
| **Scale-out pod** | Up to 256 nodes | **InfiniBand / RoCE** | $\sim 50\text{ GB/s}$ | **RDMA** bypasses CPU & kernel TCP stack (Meta uses RoCE) |
| **Commodity LAN** | Multi-pod / home | Standard Ethernet | $\sim 0.2\text{ GB/s}$ | Copies via CPU sockets & OS TCP/IP |

*(NVIDIA GB200/GB300 NVL72 scales the NVLink domain to 9 trays $\times$ 8 GPUs $= 72$ GPUs in one coherent rack.)*

## Collective communication primitives and bus bandwidth

NCCL implements hardware-aware collectives (`torch.distributed` `nccl` backend on GPU; `gloo` on CPU). Beyond rooted primitives (`Broadcast`, `Scatter`, `Gather`, `Reduce`), four symmetric collectives power all LLM training:

- **All-Gather:** Each rank holds a shard; every rank ends with the concatenated full tensor (gathering weights in ZeRO-3 / TP).
- **Reduce-Scatter:** Sum tensors across ranks and keep only a $1/W$ shard per rank (gradient sync in ZeRO-1/2/3).
- **All-Reduce:** Sum across ranks and replicate the full result everywhere (standard DDP).
- **All-to-All:** Matrix-transpose-like exchange across ranks (token routing in MoE Expert Parallelism).

$$
\boxed{
\text{All-Reduce} = \text{Reduce-Scatter} + \text{All-Gather},\qquad
\text{BW}_{\mathrm{AR}} = \frac{2(W-1)S}{W\cdot t} \approx \frac{2S}{t},\qquad
\text{BW}_{\mathrm{RS}} = \frac{(W-1)S_{\mathrm{in}}}{W\cdot t}
}
$$

Because normalized bus bandwidth divides out $(W-1)/W$ (and the $2\times$ two-phase factor for All-Reduce), benchmarked `All-Reduce` and `Reduce-Scatter` bandwidths match raw link speed regardless of world size $W$ or ring vs. tree topology.

![Left: decomposing All-Reduce into Reduce-Scatter + All-Gather shows why ZeRO sharding adds zero extra bytes. Right: logarithmic bandwidth cliff from B200 HBM3e through NVLink 5.0, PCIe 7.0, InfiniBand, and Ethernet.](../figures/07-collectives-interconnects.png)

*Original illustration.*

## Minimal PyTorch implementations of DP, TP, and PP

On a deep MLP (the FLOP bottleneck of Transformers), the three foundational sharding axes map directly onto tensor dimensions:

| Axis | Dimension sharded | Per-rank storage | Communication primitive |
| --- | --- | --- | --- |
| **Data Parallelism (DP / DDP)** | Batch $B \to B/W$ | Full model replicated | `dist.all_reduce(grad, AVG)` per step |
| **Tensor Parallelism (TP)** | Width $D \to D/W$ | $W_{\mathrm{local}}\in\mathbb R^{D\times(D/W)}$ | `dist.all_gather` / `all_reduce` inside every layer |
| **Pipeline Parallelism (PP)** | Depth $L \to L/W$ | $L/W$ contiguous layers | Point-to-point `dist.send`/`recv` per micro-batch ($B/n_{\mathrm{micro}}$) |

## Core insights

- **Decomposing `All-Reduce` makes ZeRO memory sharding free:** Splitting `All-Reduce` into `Reduce-Scatter` (for gradients) + `All-Gather` (for updated weights) moves the exact same $2S$ bytes while eliminating duplicated optimizer states.
- **Interconnect speed dictates which axis lives where:** Blocking per-layer TP collectives require NVLink/NVSwitch scale-up domains, whereas PP sends tiny boundary activations over slower InfiniBand/RoCE links as long as micro-batching hides pipeline bubbles.
- **The universal systems triad:** Every intermediate tensor in distributed training must be either **(1) stored locally in HBM**, **(2) recomputed**, or **(3) stored on a peer GPU and communicated**—hardware scaling laws never remove this tradeoff because models outgrow single-chip memory.
- **Measure NCCL bus bandwidth with normalized formulas:** Reporting $\frac{2(W-1)S}{Wt}$ directly exposes whether your cluster is achieving hardware NVLink/IB line rate or suffering topology/straggler stalls.

*Based on Stanford CS336 Spring 2026 Lecture 7 (`lectures/lecture_07.py`) and public Stanford Online recording.*
