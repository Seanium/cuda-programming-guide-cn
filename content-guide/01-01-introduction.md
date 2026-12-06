本章是整部《CUDA Programming Guide》的体系结构第一性原理。后续几乎所有底层优化机制——包括 SIMT Warp 调度、合并访存（Memory Coalescing）、Shared Memory 分块（Tiling）、Tensor Core 矩阵指令以及 CUDA Streams 异步流水线——都直接源于一个根本事实：**CPU 是为低单线程延迟（Latency-Oriented）设计的处理器，而 GPU 是为高并行吞吐量（Throughput-Oriented）设计的处理器**。理解两者在硅片晶体管预算、延迟隐藏机制、Roofline 算力/带宽边界以及异构互联摊销上的定量差异，是写出高性能 CUDA 程序的前提。

## 1. 章节定位与技术演进脉络

从 1990 年代末到今天，GPU 经历了三次决定性的架构跃迁：

1. **固定功能图形管线阶段（Fixed-Function Pipeline）**：硬件仅实现顶点变换、光栅化与纹理贴图等不可编程的并行流水线，所有晶体管服务于 3D 像素/顶点吞吐。
2. **可编程着色器阶段（2003 年前后）**：顶点着色器与片元着色器开放可编程性，开发者开始通过图形 API（如 OpenGL/Direct3D）将数据伪装成纹理来执行早期 GPGPU（General-Purpose GPU）计算，但受限于图形管线的内存模型与控制流约束。
3. **统一通用并行计算架构阶段（2006 年 CUDA 发布至今）**：NVIDIA 推出 **CUDA（Compute Unified Device Architecture）**，将 GPU 抽象为脱离图形 API 的通用并行处理器，引入统一着色器/流多处理器（SM）、线性全局显存寻址、片上可编程 Shared Memory 以及 C/C++ 等高级语言工具链。在此基础上，从 Volta 架构起引入的 **Tensor Core** 与从 Hopper/Blackwell 演进出的 **TMA（Tensor Memory Accelerator）** 和 **NVLink Fabric**，使 GPU 成为科学计算与生成式 AI（Diffusion、LLM）的核心算力底座。

```
学习路径映射：
1.1 硬件第一性原理（本节）
  ├── 吞吐量硅片预算 ──▶ 1.2 SIMT/Tile 编程模型 & 2.3 高性能内核
  ├── HBM 延迟隐藏   ──▶ 2.3 合并访存 / 占用率 & 4.11–4.13 异步流水线 / TMA
  ├── 异构互联摊销   ──▶ 2.5 CUDA Streams 重叠 & 2.6/4.1 Unified Memory & 3.4 Multi-GPU
  └── 软件抽象选型   ──▶ 1.3 CUDA 平台生态（cuBLAS/cuDNN/CUTLASS/Triton/Warp）
```

## 2. CPU 与 GPU 的硅片预算与微架构本质

官方指南图 1 给出了 CPU 与 GPU 芯片资源分配的经典对比：

![图 1：GPU 将更多晶体管分配给数据处理单元，而 CPU 将大量芯片面积用于多级缓存与流控制逻辑](/assets/images/gpu-devotes-more-transistors-to-data-processing.png)

要真正读懂这张示意图背后的硬件工程取舍，必须打开芯片内部的微架构模块。在相同的芯片面积（Die Area，例如光罩极限 $\sim 800\,\text{mm}^2$）与功耗包络（TDP）下，CPU 与 GPU 将晶体管投入到了完全不同的子系统中：

```text
+--------------------------------------------------+   +------------------------------------------------------+
|          Latency-Oriented CPU Core               |   |     Throughput-Oriented GPU SM (x 100+ per Die)      |
+--------------------------------------------------+   +------------------------------------------------------+
| [ Control & Speculation (~30-40% Core Area) ]    |   | [ Warp Schedulers x4 ]  [ Instruction Cache ]        |
|  - Multi-level Branch Predictor (TAGE/BTB)       |   |  (In-order issue, ZERO branch speculation/ROB)       |
|  - Out-of-Order (OoO) Scheduler & Issue Queue    |   +------------------------------------------------------+
|  - Reorder Buffer (ROB, 500+ in-flight uOps)     |   | [ Massive Physical Register File: 256 KB / SM ]      |
|  - Register Alias Table (RAT) & Renaming         |   |  (Holds full state of 64 concurrent Warps = 2048 thd)|
+--------------------------------------------------+   +------------------------------------------------------+
| [ Execution Units (~15-20% Core Area) ]          |   | [ Dense Compute Datapaths (Dominant Die Share) ]     |
|  - 4-6 Scalar INT/FP ALUs + 2x AVX-512 SIMD      |   |  - 128x FP32 CUDA Cores   |  64x INT32 / FP64 Units  |
+--------------------------------------------------+   |  - 4x Tensor Cores (MMA / WGMMA / Matrix Datapath)   |
| [ Deep Cache Hierarchy (~40-50% Die Area) ]      |   +------------------------------------------------------+
|  - Private L1I / L1D (32-64 KB) + L2 (1-2 MB)    |   | [ Configurable L1 Cache / Shared Memory (256 KB) ]   |
|  - Huge Shared L3 Cache (100-384 MB)             |   | [ Load/Store Units + TMA Async Copy Engine ]         |
+------------------------+-------------------------+   +--------------------------+---------------------------+
                         | Narrow/Medium Bus                                      | Ultra-Wide Bus (5120-bit+)
                  [ DDR5 DRAM ]                                          [ Shared L2 (50-100 MB) -> HBM3/3e ]
               (~300-500 GB/s/socket)                                           (3.35 - 8.0 TB/s/GPU)
```

### 2.1 两种截然不同的内存延迟隐藏机制

片外主存访问延迟通常高达数十至数百纳秒（相当于数百个处理器时钟周期）。CPU 与 GPU 采用两种正交的微架构策略来应对这一“内存墙”：

1. **CPU：空间换时间（大缓存）+ 指令级并行（ILP）**
   - 通过超大容量的 L1/L2/L3 缓存捕获时间局部性与空间局部性，使绝大多数访存命中低延迟 SRAM（L1 仅需 $4\text{–}5$ 周期）。
   - 当发生缓存未命中或分支跳转时，依靠分支预测器、寄存器重命名与数百项容量的重排序缓冲区（ROB）动态乱序执行（Out-of-Order Execution）后续无依赖指令，压榨单线程内的 **ILP**。
   - **代价**：控制逻辑与缓存占据了绝大部分硅片面积和静态/动态功耗，导致单个芯片上只能集成数十至百余个核心，浮点计算单元（ALU/FMA）占比极低。

2. **GPU：线程级并行（TLP）+ 零开销上下文切换**
   - 取消复杂的分支预测器、乱序发射队列与 ROB，把节省出的海量晶体管直接用于堆叠 **SM（Streaming Multiprocessor）**、**CUDA Core**、**Tensor Core** 与**超大物理寄存器文件（Register File）**。
   - 单个 SM 常驻数十个活跃的 **Warp**（每 Warp 包含 $32$ 个线程），所有驻留线程的寄存器上下文全部物理常驻在片上 SRAM 寄存器文件中（例如 Hopper/Blackwell 单 SM 拥有 $256\,\text{KB}$ 寄存器文件）。
   - 当 Warp A 发出 HBM 访存指令陷入停顿（Stall）时，Warp Scheduler 在**下一个时钟周期（$0$ 切换开销）**直接发射已就绪的 Warp B 的指令。

### 2.2 用 Little's Law 定量推导 GPU 隐藏延迟所需的并发度

根据排队论中的 **Little's Law（利特尔法则）**，为了将高带宽显存（HBM）的通道完全打满，整个 GPU 在任意时刻处于“在途（In-Flight）”状态的访存数据总量 $V_{\text{in-flight}}$ 必须满足：

$$V_{\text{in-flight}} \ge BW_{\text{HBM}} \times L_{\text{mem}}$$

其中 $BW_{\text{HBM}}$ 是显存峰值带宽，$L_{\text{mem}}$ 是从 SM 发出访存请求到数据返回寄存器的往返延迟。

以 **NVIDIA H100 SXM** 为例进行数量级代入：
- 峰值显存带宽 $BW_{\text{HBM}} \approx 3.35\,\text{TB/s} = 3.35 \times 10^{12}\,\text{Bytes/s}$
- 典型 HBM 访存延迟 $L_{\text{mem}} \approx 350\,\text{ns} = 3.5 \times 10^{-7}\,\text{s}$（在 $1.8\,\text{GHz}$ 时钟下约 $630$ 周期）

代入得：

$$V_{\text{in-flight}} \ge 3.35 \times 10^{12} \times 3.5 \times 10^{-7} \approx 1.17 \times 10^{6}\,\text{Bytes} \approx 1.17\,\text{MB}$$

H100 拥有 $132$ 个 SM，平均分摊到每个 SM 需要同时维持约 $\frac{1.17\,\text{MB}}{132} \approx 8.88\,\text{KB}$ 的在途访存数据。若每个线程单次加载 $4\,\text{Bytes}$（一个 `float`），则每个 SM 至少需要 $\frac{8880}{4} \approx 2220$ 个未完成加载请求（或者通过向量化加载 `float4` / $16\,\text{Bytes}$ 降至约 $555$ 个活跃线程）。这从数学上严格解释了官方指南 1.1.2 中的核心论断：**GPU 必须同时运行数千乃至数万个线程，才能以高并发掩盖高延迟、换取极致的系统吞吐量**。

## 3. CPU、GPU 与 FPGA 的定量对比与 Roofline 模型

### 3.1 典型数据中心计算器件架构规格对照

下表以同代数据中心级处理器为例，定量对比 CPU、GPU 与 FPGA 在相同系统功耗/成本包络下的核心硬件指标：

| 对比维度 | 典型服务器 CPU（双路 2×64 核 DDR5） | NVIDIA H100 SXM（Hopper） | NVIDIA B200（Blackwell） | 高端数据中心 FPGA |
| :--- | :--- | :--- | :--- | :--- |
| **核心设计目标** | 最小化单线程延迟（Latency） | 最大化并行吞吐量（Throughput） | 极致 AI/HPC 机架级吞吐 | 定制位宽/流式低延迟能效 |
| **并发线程规模** | $128\text{–}256$ 硬件线程 | 数万至数十万驻留线程（132 SM） | 数十万驻留线程（双芯合封） | 空间并行流水线（无传统线程概念） |
| **FP32 峰值算力** | $\sim 5\text{–}10\,\text{TFLOP/s}$（AVX-512） | $67\,\text{TFLOP/s}$ | $\sim 80\,\text{TFLOP/s}$ | $\sim 10\text{–}30\,\text{TFLOP/s}$（受限于 DSP 块） |
| **BF16 稠密矩阵算力** | $\sim 50\text{–}100\,\text{TFLOP/s}$（AMX） | $989\,\text{TFLOP/s}$（Tensor Core） | $2250\,\text{TFLOP/s}$（Tensor Core） | 需定制逻辑实现，密度远低于 Tensor Core |
| **显存/内存峰值带宽** | $\sim 600\text{–}900\,\text{GB/s}$（双路 DDR5） | $3350\,\text{GB/s}$（HBM3） | $8000\,\text{GB/s}$（HBM3e） | $\sim 400\text{–}1600\,\text{GB/s}$（HBM2e/DDR5） |
| **典型功耗包络（TDP）** | $\sim 700\,\text{W}$（双路合计） | $700\,\text{W}$ | $1000\,\text{W}$ | $150\text{–}300\,\text{W}$ |
| **编程灵活性与开发周期** | 极高（标准 C++/Python，秒级编译） | 高（CUDA C++/Triton/库，秒级编译） | 高（统一 CUDA 生态与 PTX 兼容） | 低（RTL/HLS 综合布局布线需数小时） |

<div class="callout" markdown="1">
**为何原文特别对比了 FPGA？**  
FPGA 通过查找表（LUT）与可编程布线直接在硬件上构建定制数据流电路，无需取指、译码与通用寄存器调度开销，因此在特定固定协议（如高频交易网络包解析、定制低比特流式滤波）上能效比极高。然而，FPGA 的硬件综合与布局布线（Place & Route）耗时往往长达数小时，难以承载频繁迭代的动态算法（如迅速演进的 Transformer 变体与 MoE 路由）。GPU 则在**高硬件能效**与**软件级通用可编程性**之间取得了最佳工程平衡。
</div>

### 3.2 Roofline 模型：判断算子是算力受限还是带宽受限

GPU 相对于 CPU 同时具备**高算力**与**高带宽**两大优势，但不同应用受益于哪一项取决于其**算术强度（Arithmetic Intensity, $I$）**：

$$I = \frac{W_{\text{FLOPs}}}{V_{\text{Bytes}}} \quad \left[\text{FLOP/Byte}\right]$$

其中 $W_{\text{FLOPs}}$ 是算法执行的总浮点运算次数，$V_{\text{Bytes}}$ 是算法与主存（DRAM/HBM）之间发生的总数据读写字节数。

根据 **Roofline 模型**，硬件在该算法上可达到的理论性能上限 $P_{\text{attainable}}(I)$ 受限于峰值算力 $P_{\text{peak}}$ 与带宽支撑算力 $BW_{\text{mem}} \times I$ 两者中的较小值：

$$P_{\text{attainable}}(I) = \min\!\left(P_{\text{peak}},\; BW_{\text{mem}} \times I\right)$$

当两项相等时，定义硬件的**屋脊点（Ridge Point, $I^*$）**：

$$I^* = \frac{P_{\text{peak}}}{BW_{\text{mem}}}$$

- 当 $I < I^*$ 时，算法处于**内存带宽受限区（Memory-Bound）**，性能由 $BW_{\text{mem}}$ 决定；
- 当 $I \ge I^*$ 时，算法处于**计算受限区（Compute-Bound）**，性能由 $P_{\text{peak}}$ 决定。

代入上述硬件参数计算屋脊点 $I^*$：

1. **H100 SXM FP32 CUDA Core**：
   $$I^*_{\text{H100, FP32}} = \frac{67 \times 10^{12}\,\text{FLOP/s}}{3.35 \times 10^{12}\,\text{Byte/s}} = 20.0\,\text{FLOP/Byte}$$
2. **H100 SXM BF16 Tensor Core（稠密）**：
   $$I^*_{\text{H100, BF16}} = \frac{989 \times 10^{12}\,\text{FLOP/s}}{3.35 \times 10^{12}\,\text{Byte/s}} \approx 295.2\,\text{FLOP/Byte}$$
3. **典型双路服务器 CPU FP32（取 $8\,\text{TFLOP/s}$，$800\,\text{GB/s}$）**：
   $$I^*_{\text{CPU, FP32}} = \frac{8 \times 10^{12}}{0.8 \times 10^{12}} = 10.0\,\text{FLOP/Byte}$$

这一组数字揭示了 GPU 加速的两类典型工作负载特征：
- **逐元素操作 / LLM Decode 阶段**（例如向量加、LayerNorm、Batch=1 自回归解码）：算术强度通常只有 $I \approx 0.1\text{–}2\,\text{FLOP/Byte} \ll I^*$，完全处于 **Memory-Bound** 区域。此时 GPU 相比 CPU 的加速比近似等于 HBM 与 DDR5 的带宽比（约 $4\times\text{–}10\times$）。
- **大矩阵乘（GEMM） / LLM Prefill / 科学计算高阶有限元**：对于两个 $N \times N$ 矩阵乘法（BF16，每元素 $2\,\text{Bytes}$），总计算量 $2N^3$，最小读写量 $6N^2\,\text{Bytes}$，其算术强度为：
  $$I_{\text{GEMM}}(N) = \frac{2N^3}{6N^2} = \frac{N}{3}\,\text{FLOP/Byte}$$
  只要 $N \ge 1024$，就有 $I_{\text{GEMM}} \ge 341\,\text{FLOP/Byte} > I^*_{\text{H100, BF16}}$，完全进入 **Compute-Bound** 区域，此时 GPU 借助 Tensor Core 可实现相比 CPU 高达数十至数百倍的加速比。

## 4. 异构计算的数据搬运摊销数学模型

在独立 GPU（Discrete GPU）系统中，主机内存（Host RAM）与设备显存（Device HBM）物理分离，两者通过 **PCIe 总线**或 **NVLink-C2C** 互联。如果忽略主机与设备之间的数据拷贝时间，盲目将小任务卸载（Offload）到 GPU，往往会得到**负加速**。

### 4.1 端到端时间分解与系统外层 Roofline

一次完整的异构 GPU 计算端到端耗时由四部分构成：

$$T_{\text{GPU, total}} = T_{\text{launch}} + T_{\text{H2D}} + T_{\text{kernel}} + T_{\text{D2H}}$$

其中：
- $T_{\text{launch}}$ 为 CPU 驱动层发射内核的固定开销（典型值约 $3\text{–}10\,\mu\text{s}$，使用 CUDA Graphs 可降至 $\sim 1\,\mu\text{s}$ 以下）；
- $T_{\text{H2D}} = \frac{V_{\text{H2D}}}{BW_{\text{link}}}$ 与 $T_{\text{D2H}} = \frac{V_{\text{D2H}}}{BW_{\text{link}}}$ 分别为 Host-to-Device 与 Device-to-Host 数据传输耗时；
- $T_{\text{kernel}} = \frac{W_{\text{FLOPs}}}{P_{\text{GPU, eff}}}$ 为 GPU 内核实际执行耗时。

对比两种主流主机-设备互联带宽：

| 互联总线 | 理论单向带宽 | 实测有效单向带宽 $BW_{\text{link}}$（Pinned Memory） | 与 H100 HBM 带宽（$3350\,\text{GB/s}$）之比 |
| :--- | :--- | :--- | :--- |
| **PCIe Gen4 x16** | $31.5\,\text{GB/s}$ | $\sim 25\text{–}27\,\text{GB/s}$ | $\approx 1 : 130$ |
| **PCIe Gen5 x16** | $63.0\,\text{GB/s}$ | $\sim 52\text{–}56\,\text{GB/s}$ | $\approx 1 : 60$ |
| **Grace Hopper NVLink-C2C** | $450\,\text{GB/s}$（双向 $900\,\text{GB/s}$） | $\sim 380\text{–}420\,\text{GB/s}$ | $\approx 1 : 8.4$ |

令总跨总线传输量为 $V_{\text{xfer}} = V_{\text{H2D}} + V_{\text{D2H}}$，定义**跨总线算术强度（Link Arithmetic Intensity）**为 $I_{\text{link}} = \frac{W_{\text{FLOPs}}}{V_{\text{xfer}}}$。即使 GPU 本身算力无穷大（$T_{\text{kernel}} \to 0$），系统级有效吞吐量 $P_{\text{sys}}$ 也必然受限于互联总线的**外层 Roofline**：

$$P_{\text{sys}} = \frac{W_{\text{FLOPs}}}{T_{\text{GPU, total}}} \le \frac{W_{\text{FLOPs}}}{V_{\text{xfer}} / BW_{\text{link}}} = BW_{\text{link}} \times I_{\text{link}}$$

### 4.2 加速盈亏平衡条件与多步驻留摊销

只有当 $T_{\text{GPU, total}} < T_{\text{CPU}}$ 时，卸载到 GPU 才产生正收益。假设数据一次性搬入显存后，在 GPU 上连续复用执行 $K$ 轮迭代计算（每轮计算量 $W_{\text{iter}}$，数据始终常驻 HBM），最后仅将结果回传一次，则盈亏平衡条件为：

$$T_{\text{launch, total}} + \frac{V_{\text{xfer}}}{BW_{\text{link}}} + \frac{K \cdot W_{\text{iter}}}{P_{\text{GPU, eff}}} < \frac{K \cdot W_{\text{iter}}}{P_{\text{CPU, eff}}}$$

忽略微小发射延迟，整理可得最小有效复用次数 $K^*$（或最小单次计算量阈值）：

$$K > K^* = \frac{V_{\text{xfer}} / BW_{\text{link}}}{W_{\text{iter}} \cdot \left(\frac{1}{P_{\text{CPU, eff}}} - \frac{1}{P_{\text{GPU, eff}}}\right)}$$

当 $P_{\text{GPU, eff}} \gg P_{\text{CPU, eff}}$ 时，上式简化为非常直观的工程判据：

$$K \cdot W_{\text{iter}} > \frac{P_{\text{CPU, eff}}}{BW_{\text{link}}} \cdot V_{\text{xfer}} \iff K \cdot I_{\text{link, iter}} > \frac{P_{\text{CPU, eff}}}{BW_{\text{link}}}$$

<div class="callout" markdown="1">
**异构性能设计的三条铁律**  
1. **数据常驻显存（Maximize $K$）**：尽可能在 GPU 显存中完成完整的训练步、物理仿真时间步或推理层序列，严禁在每个算子之间把中间张量拷回 CPU。  
2. **算子融合（Kernel Fusion）**：将多个低算术强度算子合并为单个内核，不仅削减 HBM 往返流量，更避免触发额外的内核发射开销 $T_{\text{launch}}$。  
3. **计算与通信重叠（Overlap）**：当数据规模超过显存容量或属于流式输入时，必须采用页锁定主机内存（Pinned Memory）配合多 CUDA Streams 将 `cudaMemcpyAsync` 与内核执行流水线化（详见第 2.5 节），使总时间逼近 $\max(T_{\text{xfer}}, T_{\text{kernel}})$ 而非两者之和。
</div>

## 5. CUDA 软件生态选型：何时写库，何时写内核？

官方指南 1.1.3 指出，直接手写 CUDA C++ 内核并不是使用 GPU 的唯一甚至首选方式。现代 CUDA 软件栈呈清晰的分层结构，工程选型应遵循“**自顶向下优先，仅在性能瓶颈或算子缺失处下探**”的原则：

| 抽象层级 | 代表工具 / 库 | 核心优势 | 性能上限与可移植性 | 典型适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **L1：官方数学加速库** | `cuBLAS`、`cuFFT`、`cuDNN`、`CUTLASS`、`cuSPARSE` | 开发效率最高，直接调用专家级汇编/SASS 调优内核 | 逼近硬件理论极限（$>90\%$ 峰值），自动兼容新代架构（如 Hopper WGMMA / Blackwell Tensor Core） | 稠密/稀疏矩阵乘、卷积、Attention、FFT、线性方程组求解 |
| **L2：高层 AI/科学框架** | PyTorch、JAX、TensorFlow | 自动微分、分布式并行与图编译（如 `torch.compile`），底层自动分发至 L1 库 | 标准算子性能极高，但细碎自定义算子易产生访存与发射开销 | 神经网络训练与推理、端到端算法原型验证 |
| **L3：GPU 领域特定语言（DSL）** | **OpenAI Triton**、**NVIDIA Warp** | 屏蔽显式线程索引与 Bank Conflict 细节，按块（Tile/Block）或仿真粒子编写并行逻辑 | 常见融合算子可达手写 CUDA 的 $80\%\text{–}98\%$；Warp 极适合可微物理/几何仿真 | 自定义融合算子（Fused Softmax/RoPE/FlashAttention 变体）、物理仿真内核 |
| **L4：CUDA C++ / PTX** | `nvcc`、Cooperative Groups、CUDA Tile、Inline PTX | 对寄存器分配、Shared Memory 布局、异步屏障、TMA、Warp Shuffle 拥有 $100\%$ 控制权 | 触及硬件物理上限（$100\%$ 可控），但跨代架构需针对性调优 | 极致性能核心内核（推理引擎底层、CUTLASS 定制 Epilogue、通信-计算融合内核） |

## 6. 深度推导与自测思考题

{% details 思考题 1：基于 Little's Law 推导 HBM 带宽饱和所需的最小 Warp 占用率 %}
**题目**：某数据中心 GPU 拥有 $132$ 个 SM，HBM3 峰值带宽为 $3.35\,\text{TB/s}$，从 SM 发起全局显存加载指令到数据返回寄存器的平均延迟为 $360\,\text{ns}$。假设内核执行纯访存流式拷贝（每个线程发出一次 `float4` 即 $16\,\text{Bytes}$ 的合并加载请求），且每个 Warp 包含 $32$ 个线程、每个线程在单个访存周期内仅发起 $1$ 条独立加载指令（无 ILP 多发射）。请计算：
1. 整个 GPU 至少需要维持多少字节的在途（In-Flight）访存数据才能跑满 HBM 带宽？
2. 折算到每个 SM 上，至少需要多少个并发活跃的 Warp？
3. 如果某开发者误将每个 SM 只调度 $1$ 个线程块、且每个线程块仅包含 $1$ 个 Warp（$32$ 线程），实测显存带宽上限最高会跌落至峰值的百分之多少？

**解答**：

1. **全芯片最小在途数据量**：
   根据 Little's Law：
   $$V_{\text{in-flight}} = BW_{\text{HBM}} \times L_{\text{mem}} = 3.35 \times 10^{12}\,\text{Bytes/s} \times 360 \times 10^{-9}\,\text{s} = 1.206 \times 10^{6}\,\text{Bytes} \approx 1.206\,\text{MB}$$

2. **单 SM 所需最小活跃 Warp 数**：
   - 每个 SM 需要分摊的在途数据量为：
     $$V_{\text{SM}} = \frac{1.206 \times 10^{6}\,\text{Bytes}}{132} \approx 9136.4\,\text{Bytes}$$
   - 每个 Warp 发出 $1$ 条合并的 `float4` 加载指令所请求的字节数为：
     $$V_{\text{warp}} = 32\,\text{threads} \times 16\,\text{Bytes/thread} = 512\,\text{Bytes}$$
   - 因此每个 SM 至少需要的活跃 Warp 数为：
     $$N_{\text{warp, min}} = \left\lceil \frac{9136.4}{512} \right\rceil = \lceil 17.84 \rceil = 18\,\text{Warps/SM}$$
   （若仅使用 $4\,\text{Bytes}$ 的标量 `float` 加载，单 Warp 仅请求 $128\,\text{Bytes}$，所需 Warp 数将飙升至 $\lceil 9136.4 / 128 \rceil = 72\,\text{Warps/SM}$，甚至超出单 SM 最大驻留限制 $64\,\text{Warps/SM}$！这正是高性能带宽受限内核普遍使用 `float4` 向量化访存或循环展开增加每线程 ILP 的物理原因。）

3. **每 SM 仅调度 $1$ 个 Warp 时的带宽天花板**：
   此时每个 SM 在 $360\,\text{ns}$ 窗口内最多只能传输 $512\,\text{Bytes}$，全芯片带宽上限为：
   $$BW_{\text{1-warp}} = \frac{132 \times 512\,\text{Bytes}}{360 \times 10^{-9}\,\text{s}} \approx 187.7\,\text{GB/s}$$
   仅占峰值带宽 $3350\,\text{GB/s}$ 的：
   $$\frac{187.7}{3350} \approx 5.6\%$$
   可见：**没有足够并行线程数（TLP）或指令级并发（ILP）的 GPU 内核，连显存带宽的十分之一都无法发挥**。
{% enddetails %}

{% details 思考题 2：PCIe Gen5 x16 与 NVLink-C2C 下 SAXPY 与 GEMM 的异构盈亏平衡计算 %}
**题目**：现有一套异构计算节点，其参数如下：
- **CPU**：有效 DDR5 带宽 $BW_{\text{CPU}} = 400\,\text{GB/s}$，FP32 有效计算吞吐 $P_{\text{CPU}} = 4\,\text{TFLOP/s}$；
- **GPU**：有效 HBM 带宽 $BW_{\text{GPU}} = 3000\,\text{GB/s}$，FP32 有效计算吞吐 $P_{\text{GPU}} = 50\,\text{TFLOP/s}$；
- **两种互联方案**：方案 A 为 PCIe Gen5 x16（有效单向带宽 $BW_{\text{PCIe}} = 54\,\text{GB/s}$）；方案 B 为 NVLink-C2C（有效单向带宽 $BW_{\text{C2C}} = 400\,\text{GB/s}$）。忽略微秒级内核发射开销。

请分别定量分析以下两种场景（初始输入在主机内存，最终结果须返回主机内存）：
1. **单次 FP32 SAXPY（$y \leftarrow a x + y$，长度 $N = 10^8$）**：读入 $x, y$ 并写回 $y$。比较 CPU、方案 A 与方案 B 的总耗时，说明为何单次低算术强度任务在 PCIe GPU 上必然变慢；并求出在方案 A 下至少需要连续在 GPU 显存内迭代多少次 $K^*$ 才能反超 CPU？
2. **单次 $N \times N$ FP32 矩阵乘（$C = A \times B$）**：求方案 A（PCIe Gen5）与方案 B（NVLink-C2C）下 GPU 总耗时低于 CPU 的最小矩阵维度 $N^*$。

**解答**：

1. **单次 FP32 SAXPY（$N = 10^8$，每元素 $4\,\text{Bytes}$）**：
   - 每个向量大小 $400\,\text{MB}$。H2D 需传 $x, y$ 共 $V_{\text{H2D}} = 0.8\,\text{GB}$；D2H 需回传 $y$ 共 $V_{\text{D2H}} = 0.4\,\text{GB}$；总跨总线流量 $V_{\text{xfer}} = 1.2\,\text{GB}$。
   - 单次 SAXPY 的算术强度为 $I = \frac{2N}{12N} = \frac{1}{6}\,\text{FLOP/Byte}$，在 CPU 与 GPU 上均彻底处于 **Memory-Bound** 区域（总主存流量 $1.2\,\text{GB}$）。
   - **CPU 耗时**：
     $$T_{\text{CPU}} = \frac{1.2\,\text{GB}}{400\,\text{GB/s}} = 3.0\,\text{ms}$$
   - **GPU 内核耗时**：
     $$T_{\text{kernel}} = \frac{1.2\,\text{GB}}{3000\,\text{GB/s}} = 0.4\,\text{ms}$$
   - **方案 A（PCIe Gen5 x16）总耗时**：
     $$T_{\text{A}} = \frac{1.2\,\text{GB}}{54\,\text{GB/s}} + 0.4\,\text{ms} = 22.22\,\text{ms} + 0.4\,\text{ms} = 22.62\,\text{ms}$$
     不仅没有加速，反而比 CPU 慢了 **$7.5\times$**！瓶颈 $98\%$ 花在 PCIe 拷贝上。
   - **方案 B（NVLink-C2C）总耗时**：
     $$T_{\text{B}} = \frac{1.2\,\text{GB}}{400\,\text{GB/s}} + 0.4\,\text{ms} = 3.0\,\text{ms} + 0.4\,\text{ms} = 3.4\,\text{ms}$$
     即使互联带宽高达 $400\,\text{GB/s}$，单次搬运仍略慢于本地 CPU 内存执行。
   - **方案 A 显存常驻迭代盈亏平衡次数 $K^*$**：
     要求 $22.22 + 0.4 K < 3.0 K \implies 2.6 K > 22.22 \implies K > 8.55$。即数据搬上 GPU 后，至少需在 HBM 内连续复用计算 **$K^* = 9$ 次**，才能抵消 PCIe Gen5 的往返拷贝成本。

2. **单次 $N \times N$ FP32 GEMM（$C = A \times B$）**：
   - 计算量 $W = 2N^3\,\text{FLOPs}$；跨总线传输量 $V_{\text{xfer}} = V_{\text{H2D}}(A, B) + V_{\text{D2H}}(C) = 3 \times 4N^2 = 12N^2\,\text{Bytes}$。
   - 在 Compute-Bound 假设下（事后验证 $I = \frac{2N^3}{12N^2} = \frac{N}{6}$）：
     $$T_{\text{CPU}} = \frac{2N^3}{4 \times 10^{12}}, \qquad T_{\text{GPU, total}} = \frac{12N^2}{BW_{\text{link}}} + \frac{2N^3}{50 \times 10^{12}}$$
   - 令 $T_{\text{GPU, total}} < T_{\text{CPU}}$，两边同除以 $N^2$ 解出 $N^*$：
     $$\frac{12}{BW_{\text{link}}} < 2N \left(\frac{1}{4 \times 10^{12}} - \frac{1}{50 \times 10^{12}}\right) = 2N \times \frac{46}{200 \times 10^{12}} = \frac{46N}{10^{14}}$$
     $$N^* = \frac{12 \times 10^{14}}{46 \cdot BW_{\text{link}}}$$
   - **代入方案 A（$BW_{\text{PCIe}} = 54 \times 10^9\,\text{Bytes/s}$）**：
     $$N^*_{\text{PCIe}} = \frac{12 \times 10^{14}}{46 \times 54 \times 10^9} \approx 483$$
     验证此时算术强度 $I = \frac{483}{6} \approx 80.5\,\text{FLOP/Byte}$，远超 CPU 与 GPU 的 FP32 屋脊点（$10$ 与 $16.7\,\text{FLOP/Byte}$），Compute-Bound 假设完全成立。
   - **代入方案 B（$BW_{\text{C2C}} = 400 \times 10^9\,\text{Bytes/s}$）**：
     $$N^*_{\text{C2C}} = \frac{12 \times 10^{14}}{46 \times 400 \times 10^9} \approx 65.2 \implies N^* \approx 66$$
     （注：在 $N \approx 66$ 时，计算强度 $I \approx 11\,\text{FLOP/Byte}$，刚刚跨过 CPU 屋脊点且在 GPU 上受发射延迟与 SM 占用率影响，因此工程实际阈值会略高于理论值，通常在 $N \approx 128\text{–}256$ 左右；但这依然清晰证明了 **NVLink-C2C 将异构卸载的最小问题规模门槛降低了近一个数量级**。）
{% enddetails %}
