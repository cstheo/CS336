# 算子融合、Triton 编程与性能剖析

**CS336 Spring 2026 · Part II（系统与并行）** · [English](../en/06-kernels-triton-and-xla.md)  
[课程录像：Lecture 6](https://www.youtube.com/watch?v=xnDHaNUvHBg) · [课程脚本](../../lectures/lecture_06.py) · [Assignment 2：Systems](../../asst2/README.md)

前置复习：[GPU、TPU 架构与硬件性能模型](05-gpus-and-tpus.md)。

> **核心主旨：** 写出高速 GPU 内核的前提是用正确方式测量异步执行的核函数（`torch.cuda.Event` + Profiler 剖析），并在 Triton 的**线程块 / SRAM 分块抽象**上编程，将多算子链路坍缩为单次 HBM 读写。

## 加速器硬件规格与 SM 底层物理

沿 GPU 存储层级向下移动，B200 聚合带宽骤降 **$\sim 56\times$**（H100 / A100 亦超 $50\times$）：

| 硬件指标 | NVIDIA A100 | NVIDIA H100 | NVIDIA B200（`sm100`） |
| --- | --- | --- | --- |
| **流多处理器数量（SMs）** | 108 | 132 | 148 |
| **每 SM 寄存器 · L1+共享内存** | 256 KB · 192 KB | 256 KB · 256 KB | 256 KB · 256 KB（+ TMEM） |
| **L2 缓存 · HBM 容量** | 40 MB · 80 GB | 50 MB · 80 GB | 96–126 MB · 192 GB |
| **聚合带宽（寄存器 / SRAM / L2 / HBM）** | 116 / 19 / 5–8 / **2 TB/s** | 401 / 33 / 12 / **3.35 TB/s** | 447 / 40 / 17 / **8 TB/s** |

四项硬件物理直接左右核函数吞吐：
- **Warp 占用率（Occupancy）：** 每个 SM 含 $65{,}536$ 个寄存器、最多 $64$ 个 Warp。若每块 128 线程、每线程占 160 寄存器，则每 SM 仅驻留 $\lfloor 65536 / (128\times 160)\rfloor = 3$ 块（$12/64 = 18.75\%$ 占用率）。低占用率并不必然慢，只要**线程粗化（Thread Coarsening）**（如 PTX 显示单线程处理 8 元素）足以掩盖访存延迟。
- **共享内存 Bank 冲突：** SRAM 划为 32 个 4 字节 Bank；32 线程同时踩中同一 Bank 的不同地址会串行化 $32\times$，工程上用异或 **Swizzling**（`row ^ col`）打散。
- **HBM 合并访存：** 32 个连续 4 字节加载合并为 1 次 **128 字节**事务。
- **波次量化：** B200 拥有 148 个 SM，发射 160 个块时第 1 波满载 148 块，第 2 波仅跑 12 块（136 个 SM 空转）。

## 严谨的 GPU 基准测试与性能剖析

CUDA 内核启动相对 Python CPU 线程是**异步**的。准确测量必须做到：（1）预热（排除 JIT 编译、显存分配器与升频抖动）；（2）`torch.cuda.synchronize()` 或 `torch.cuda.Event(enable_timing=True)`；（3）用 `torch.profiler` / NVIDIA Nsight 查看真实核函数轨迹。内核名（如 `cutlass3x_sm100_simt_sgemm_..._64x64x16`）直接暴露架构代号（`sm100`=Blackwell）、精度与分块尺寸，揭示为何微小维度改动会落入慢速回退核。

![左：未融合 5 核 PyTorch Softmax（约 8MN 流量）对比单核融合 Triton Softmax（2MN）。右：朴素与融合 Softmax、GELU 的 HBM 读写对比。](../figures/06-triton-fusion-kernels.png)

*原创示意图。*

## 四类经典 Triton 内核模式

Triton 将编程抽象从 CUDA 单线程抬升至**块级（SRAM 分块）**，自动编译为 PTX 并接管合并访存与线程粗化：

$$
\boxed{
\text{Softmax HBM 流量（$M\times N$）：}\quad
\underbrace{(5MN+M)\text{ 读} + (3MN+2M)\text{ 写} \approx 8MN}_{\text{朴素 PyTorch（5 个核）}}
\;\longrightarrow\;
\underbrace{MN\text{ 读} + MN\text{ 写} = 2MN}_{\text{融合 Triton（4}\times\text{ 削减）}}
}
$$

| 模式 | 课程核函数 | 网格 Grid | 核心 Triton 机制 |
| --- | --- | --- | --- |
| **1. 一维逐元素** | `triton_gelu_kernel` | `(cdiv(N, 1024),)` | 连续 1D 偏移 + 边界 `mask`；性能与 `torch.compile` 持平 |
| **2. 单块行归约** | `triton_softmax_kernel` | `(M,)` | `BLOCK_SIZE = next_power_of_2(N)` 整行进 SRAM；`other=-inf`；省 $4\times$ 流量 |
| **3. 分块行归约** | `row_sum_kernel` | `(M,)` | 应对 $N > \text{BLOCK\_SIZE}$：分块循环累加到 FP32 `acc`，最后 `tl.sum(acc)` |
| **4. 二维分块 GEMM + 尾融合** | `matmul_relu_kernel` | `(cdiv(M,64), cdiv(N,64))` | 2D 步幅指针（`row*stride_r + col*stride_c`），沿 `K` 循环 `tl.dot` 入 FP32 `acc`，`tl.store` 前融合 ReLU |

## 核心洞察

- **Triton 的黄金定位是 SRAM 编排与尾融合：** 由开发者掌控 HBM$\leftrightarrow$SRAM 分块生命周期，把线程调度与粗化交给 Triton/PTX 编译器，30 行 Python 即可逼近手写 CUDA 性能。
- **纯逐元素链直接交给 `torch.compile`：** 对 GELU 等逐元素链路，`torch.compile` 已能自动生成匹敌手写的融合 Triton 核；把手写精力留给自定义分块归约与 FlashAttention-2（Assignment 2 核心）。
- **绝不轻信未同步的 Python CPU 计时器：** 不做预热与 `torch.cuda.synchronize()` 测到的只是 CPU 提交核函数队列的微秒级开销，而非真实 GPU 耗时。
- **读懂 PTX 与 Profiler 核名即可定位性能悬崖：** 直接检查发射的 CUTLASS/Triton 核名与 PTX，可一眼确认 Tensor Core、算子融合与预期分块是否真正生效。

*基于 Stanford CS336 Spring 2026 Lecture 6（`lectures/lecture_06.py`）与公开录像整理。*
