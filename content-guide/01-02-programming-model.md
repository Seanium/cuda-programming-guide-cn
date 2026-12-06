如果说第 1.1 节回答了“为什么现代计算需要面向吞吐量的 GPU”，那么第 1.2 节就是整个 CUDA 体系的**软硬件契约宪法**。它不依赖任何特定语言语法，而是直接确立了程序表达与物理硅片之间的三条核心边界：第一，逻辑执行层次（`Grid → Cluster → Block → Warp → Thread`）如何映射到物理芯片拓扑（`GPU → GPC → SM → Sub-core → ALU/Tensor Core`）；第二，除了经典的 **SIMT 逐线程编程模型**，NVIDIA 全新引入的 **CUDA Tile 块级编程模型**如何重构编译器与程序员的职责分工；第三，从寄存器、共享内存、分布式共享内存到 L2、HBM 与局部性域（Locality Domain）的**多级存储层次**如何决定核函数的可启动性与性能上限。

## 一、系统全局定位：逻辑执行层次与物理硅片的双向映射

理解 CUDA 编程模型最容易陷入的误区，是将软件抽象层次（Grid、Block、Warp）仅仅当作多维循环下标来记忆，而忽略了每一层背后对应的**物理硬件边界、通信带宽与调度契约**。

![图 2：异构系统的硬件拓扑抽象。CPU 与系统 DRAM 构成 Host 域，GPU 的多个 GPC（由若干 SM 组成）、共享 L2 缓存与高带宽 HBM 构成 Device 域，两者通过 PCIe 或 NVLink/NVLink-C2C 互连。](/assets/images/gpu-cpu-system-diagram.png)

### 1.1 逻辑抽象 ↔ 物理微架构双层映射图解

从 Blackwell / Hopper 级别的现代 GPU 架构出发，CUDA 的 5 级逻辑执行层次与物理硅片微架构、存储域及同步原语之间存在严格的对应关系：

```text
  逻辑编程抽象层次 (Software Hierarchy)         物理硬件硅片层级 (Physical Silicon)         默认存储与同步边界
 =======================================       =======================================       ===================================
  [ Grid ]                                      [ GPU Device / Locality Domain ]              Global Memory (HBM) + 共享 L2
   └─ 百万级并发工作单元的全局容器                   └─ 整颗 GPU（或多 Die 内的局部性域）             (不同 Block 间默认无同步保证)
         │                                             │
         ▼                                             ▼
  [ Thread Block Cluster ] (sm_90+ 可选)        [ GPC (Graphics Processing Cluster) ]         Distributed Shared Memory (DSMEM)
   └─ 1D/2D/3D 相邻 Block 组成的协作簇             └─ 一组物理相邻、由 SM-to-SM 网络直连的 SM       cluster.sync() / TMA Multicast
         │                                             │
         ▼                                             ▼
  [ Thread Block (CTA) ]                        [ SM (Streaming Multiprocessor) ]             Unified Data Cache (SMEM + L1)
   └─ 协同执行与数据复用的基本调度单元               └─ 独立计算核心：64K 寄存器 + 统一数据缓存        __syncthreads() / mbarrier
         │                                             │
         ▼                                             ▼
  [ Warp (32 Threads) ]                         [ SM Sub-core (Processing Block) ]            Warp Shuffle / Uniform Registers
   └─ 硬件发射与 SIMT 锁步执行粒度                 └─ Warp Scheduler + Dispatch Unit + RF 分区    __syncwarp() / 32-Lane 掩码执行
         │                                             │
         ▼                                             ▼
  [ Thread (Warp Lane 0..31) ]                  [ Execution Units (ALU / Tensor Core) ]       Per-Thread 32-bit Registers
   └─ 单一标量执行流与私有寄存器状态               └─ INT32 / FP32 / FP64 / SFU / LDST / TC       独立寄存器帧（溢出则入 Local）
```

下表总结了每一层级在工程设计中必须牢记的**硬件硬约束与调度契约**：

| 逻辑层级 | 物理映射目标 | 维度支持 | 驻留与调度保证 | 片上通信与存储作用域 | 典型上限（以 Hopper / Blackwell 为参考） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Grid** | 整颗 GPU（或指定 Locality Domain） | 1D / 2D / 3D | Block 按任意顺序在任意 SM 上串行或并行调度 | Global Memory (HBM) / L2 Cache | Grid 维度高达 $(2^{31}-1, 65535, 65535)$ |
| **Cluster** (`sm_90+`) | 单个 GPC 内的多个 SM | 1D / 2D / 3D | **同 Cluster 内所有 Block 保证同时调度**于同一 GPC | Distributed Shared Memory (DSMEM) | 架构相关（便携保证通常 $\le 8$，特定硬件可达 16） |
| **Thread Block (CTA)** | 单个 SM | 1D / 2D / 3D | 全生命周期驻留于同一 SM，运行至完成（除极少数 CDP 挂起外） | Shared Memory / L1 Cache | 单 Block 最多 1024 线程；单 SM 最多驻留 32 Blocks |
| **Warp** | SM 内的 1 个 Sub-core 调度槽 | 固定 32 线程 | 由 Warp Scheduler 逐周期选取就绪 Warp 发射指令 | Warp Shuffle 寄存器直传、投票原语 | 每 SM 最多驻留 64 Warps（2048 线程） |
| **Thread** | Sub-core 内的单条执行通道（Lane） | 标量（Lane 0–31） | 拥有独立 PC / 调用栈（Volta+ ITS）与私有寄存器 | 32-bit 私有寄存器文件（每线程最多 255 个） | 单 SM 共 65,536 个 32-bit 寄存器 |

### 1.2 透明可扩展性的基石：Block 独立性与无序调度

![图 3：线程块网格（Grid of Thread Blocks）。多维索引（1D/2D/3D）用于将逻辑线程直接映射到张量、图像或物理网格坐标。](/assets/images/grid-of-thread-blocks.png)

![图 4：网格中的线程块向多个 SM 动态分派。同一份二进制程序无需修改即可在 20 个 SM 的边缘 GPU 与 160 个 SM 的数据中心 GPU 上透明扩展。](/assets/images/thread-block-scheduling.png)

为什么 CUDA 强制规定“普通网格中不同 Thread Block 之间不能存在数据依赖或栅栏同步”？其底层原因在于**硬件死锁风险与跨代扩展性**：

1. **防死锁**：设某 GPU 有 $N_{\text{SM}}$ 个 SM，每个 SM 受寄存器与共享内存限制最多同时驻留 $B_{\text{active}}$ 个 Block，则全 GPU 同一时刻最多并发执行 $W = N_{\text{SM}} \times B_{\text{active}}$ 个 Block（称为一个 **Wave**）。若网格总块数 $G > W$，且前 $W$ 个正在执行的 Block 陷入自旋等待（spin-wait）尚未被调度的第 $W+1$ 个 Block 写入全局内存标志位，由于 GPU 默认**不抢占换出**正在运行的 Thread Block，整个 GPU 将陷入永久死锁。
2. **跨代透明扩展**：由于 Block 之间完全独立、可按任意顺序串行或并行执行，同一个核函数在 $N_{\text{SM}}=24$ 的芯片上会分多波次（Multi-wave）依次消化，在 $N_{\text{SM}}=144$ 的芯片上则能瞬间展开 $6\times$ 的硬件并行度，无需改动一行代码。

### 1.3 Hopper/Blackwell 架构破局：Thread Block Clusters 与 GPC 级协同

在传统两级结构（Grid → Block）下，跨 SM 共享数据必须写回 L2 缓存甚至 HBM，再由其他 SM 重新读取，这在现代大矩阵分块乘法（GEMM）或大卷积核计算中带来了显著的 L2 带宽压力。从计算能力 `sm_90`（Hopper）起，NVIDIA 在 Grid 与 Block 之间精准插入了 **Thread Block Cluster** 层级：

![图 5：线程块簇（Cluster）在不改变 Grid 维度和 Block 全局坐标的前提下，为相邻 Block 叠加了一层簇内局部拓扑。](/assets/images/grid-of-clusters.png)

![图 6：Cluster 内的所有 Block 被硬件调度器保证同时派发至单个 GPC 内部的多个 SM 上执行，从而打通 SM-to-SM 专用高速互联与分布式共享内存（DSMEM）。](/assets/images/thread-block-scheduling-with-clusters.png)

- **硬件支撑**：同一 GPC 内的 SM 之间存在专用的 **SM-to-SM 高速片上互联网络**。Cluster 强制要求其成员 Block **共调度（co-scheduled）**在同一 GPC 上，从而允许 SM A 上的线程直接通过访存指令（Load/Store/Atomic）或 TMA Multicast 访问 SM B 上的共享内存——即 **Distributed Shared Memory（DSMEM）**，完全绕开 L2 与 HBM。
- **不破坏全局扩展性**：Cluster 内部可以同步和互访，但**不同 Cluster 之间依然保持完全独立、无序调度**，因此大网格依然能跨多 GPC、跨代 GPU 透明扩展。

<div class="callout" markdown="1">
**工程洞察 · 局部性域（Locality Domains）的物理背景**：在早期单片（Monolithic）GPU 中，所有 SM 到所有 HBM 控制器的片上距离近似均匀，全卡只有 1 个 Locality Domain。但在超大规模多芯片封装（Multi-Die / Partitioned GPU，例如双 Die 互联的 Blackwell 架构）中，芯片内部存在多个相对独立的 SM 集群与本地 HBM 通道子集，跨 Die 访问需经过片间桥接总线。**非局部化分配（Unlocalized）**会默认将页面条带化（striping）分散到所有域以追求全局均匀带宽；而当负载可以被划分为若干独立子图时，使用 **局部化内存与计算（Locality Domain）**将核函数固定在与数据同域的 SM 上，可彻底消除跨 Die 流量与长尾延迟。
</div>

---

## 二、SIMT 执行机制、线程束分化与硬件资源边界推导

在 SM 内部，指令并不是以单个线程为单位发射的，而是以 **32 个连续线程组成的 Warp** 为基本硬件发射单位。

### 2.1 SIMD 与 SIMT 的微架构本质差异

很多初学者会将 GPU 的 32 宽 Warp 等同于 CPU 的 AVX-512（16 路 FP32 SIMD），但两者在编程模型和硬件实现上存在根本分野：

| 对比维度 | CPU SIMD（如 AVX-512 / SVE） | GPU SIMT（CUDA Warp） |
| :--- | :--- | :--- |
| **控制流模型** | **单一控制流**：硬件只有 1 个 PC，分支必须由软件显式转为掩码向量指令（Blend/Mask） | **每线程独立控制流**：程序员直接写标量 `if/else/while`；硬件通过活跃掩码（Active Mask）自动处理分支 |
| **数据宽度耦合** | **宽度硬编码进指令集/代码**：从 AVX2（256-bit）迁至 AVX-512（512-bit）需重写或重编向量宽代码 | **标量抽象解耦宽度**：源码按单线程标量逻辑编写，不绑定物理 SIMD 宽度（仅优化层感知 32-lane Warp） |
| **独立调度演进** | 无单通道独立前进能力 | Volta（`sm_70`）起引入**独立线程调度（ITS）**，每线程拥有独立 PC 与调用栈，支持细粒度交错与无锁原语 |
| **延迟掩盖机制** | 依赖大容量的乱序执行窗口（ROB）、分支预测器与多级大容量缓存 | 依赖**零开销 Warp 上下文切换**：每 SM 驻留数十个 Warp，遇到访存停顿立即在单周期内切换发射另一就绪 Warp |

### 2.2 线程束分化（Warp Divergence）的量化代价

![图 7：当同一个 Warp 内的 32 个线程在条件判断中走向不同路径（例如仅偶数索引线程满足 if 条件）时，硬件会通过执行掩码（Active Mask）关闭非活跃通道，分阶段串行执行各条分支路径。](/assets/images/active-warp-lanes.png)

设一段分支代码包含 $k$ 条互斥路径，每条路径执行时间均为 $T$：
- **Warp 内分化（Intra-warp Divergence）**：若同一 Warp 内的 32 个线程分别落入全部 $k$ 条路径（如 `switch (threadIdx.x % k)`），该 Warp 必须依次串行发射全部 $k$ 条路径，总耗时膨胀为 $k \cdot T$，有效算力利用率降至：
  $$\eta_{\text{div}} = \frac{1}{k}$$
- **Warp 间分化（Inter-warp Divergence）**：若分支条件按 Warp 边界对齐（如 `if ((threadIdx.x / 32) % 2 == 0)`），则偶数 Warp 全部走 `if` 路径、奇数 Warp 全部走 `else` 路径。每个 Warp 内部 32 条 Lane 的活跃掩码均为 `0xFFFFFFFF`，**分化串行代价为 0**！这正是高性能内核中 **Warp Specialization（线程束特化）**（例如让部分 Warp 专职发起 TMA 异步搬运、其余 Warp 专职驱动 Tensor Core 计算）能够保持近乎满载吞吐的微架构原理。

### 2.3 非 32 倍数线程块的通道损耗推导

由于硬件总是向上取整按 32 线程分配完整 Warp，若单个 Thread Block 指定的总线程数为 $T_{\text{block}}$，则实际占用的 Warp 数量为：

$$W_{\text{block}} = \left\lceil \frac{T_{\text{block}}}{32} \right\rceil$$

其中处于永久屏蔽状态的闲置通道（Unused Lanes）占比为：

$$\rho_{\text{waste}} = \frac{32 \cdot W_{\text{block}} - T_{\text{block}}}{32 \cdot W_{\text{block}}}$$

例如当 $T_{\text{block}} = 33$ 时，硬件必须分配 $W_{\text{block}} = 2$ 个 Warp（64 个硬件通道），其中 31 个通道永久闲置，导致 $\rho_{\text{waste}} = \frac{31}{64} \approx 48.4\%$ 的寄存器槽位与发射带宽白白浪费。

### 2.4 SM 可启动性（Launchability）与硬件占用率（Occupancy）精确公式

在 CUDA 中，SM 上的**寄存器文件**与**统一数据缓存（Shared Memory）**都是严格静态切分给常驻 Thread Block 的（不向外部换出，以保证零周期上下文切换）。设某 SM 的硬件规格为：
- 最大常驻线程块数：$B_{\text{max}}$（如 Hopper/Blackwell 为 32）
- 最大常驻线程数：$T_{\text{max}}$（通常为 2048，即 64 Warps）
- 32-bit 寄存器总量：$R_{\text{SM}}$（通常为 $65{,}536$ 个）
- 当前配置的共享内存上限：$S_{\text{SM}}$（如 164 KB 或 228 KB）

对于一个每线程消耗 $r$ 个 32-bit 寄存器、每块申请 $S_{\text{block}}$ 字节共享内存、包含 $T_{\text{block}}$ 个线程的核函数：

1. **单块可启动性硬条件（Launchability Check）**：
   $$\text{必须同时满足：}\quad T_{\text{block}} \le 1024,\qquad R_{\text{block}} \le R_{\text{SM}},\qquad S_{\text{block}} \le S_{\text{SM}}$$
   其中 $R_{\text{block}}$ 为单块实际占用的寄存器总数。近似估算为 $T_{\text{block}} \cdot r$，而在真实硬件上会先按 **Warp 寄存器分配粒度**（如 Ampere/Hopper 上每 Warp 向上对齐至 256 个寄存器倍数）计算：
   $$R_{\text{block}} = \left\lceil \frac{T_{\text{block}}}{32} \right\rceil \cdot \text{align}_{256}(32 \cdot r)$$
   一旦 $R_{\text{block}} > R_{\text{SM}}$，核函数将直接返回 `cudaErrorLaunchOutOfResources` 而**无法启动**，必须减少 $T_{\text{block}}$ 或借助 `--maxrregcount` / `__launch_bounds__` 限制单线程寄存器用量。

2. **单 SM 最大活跃块数与理论占用率（Theoretical Occupancy）**：
   $$B_{\text{active}} = \min\!\left(B_{\text{max}},\ \left\lfloor\frac{T_{\text{max}}}{T_{\text{block}}}\right\rfloor,\ \left\lfloor\frac{R_{\text{SM}}}{R_{\text{block}}}\right\rfloor,\ \left\lfloor\frac{S_{\text{SM}}}{S_{\text{block}}}\right\rfloor\right)$$
   $$\text{Occupancy} = \frac{B_{\text{active}} \cdot \lceil T_{\text{block}} / 32 \rceil}{T_{\text{max}} / 32}$$

<div class="callout" markdown="1">
**性能警示 · 高 Occupancy 不是目的，掩盖延迟才是目的**：占用率（Occupancy）决定了每个 SM 拥有多少备选 Warp 用来掩盖 HBM 访存（400–600 周期）和指令流水线延迟。但对于计算密集型核函数（如 FP16/FP8 GEMM），给单线程分配更多寄存器（例如 128–255 个寄存器）用于扩大累加器分块（Register Tiling），虽然会把 Occupancy 压低到 25%–50%，却能成倍提升算术强度并减少共享内存读写，最终获得远高于 100% Occupancy 的实测 TFLOPS。
</div>

---

## 三、范式跃迁：SIMT 线程级编程 vs NVIDIA 全新 CUDA Tile 块级抽象

新版 CUDA Programming Guide 最具里程碑意义的架构更新，是在经典的 SIMT 编程模型之外，正式确立了 **CUDA Tile 编程模型** 作为一等公民（First-Class Model）。

### 3.1 为什么现代 GPU 需要引入 CUDA Tile？

在 Volta 之前的时代，GPU 的主力计算单元是标量 CUDA Core，将“一个线程负责一个标量元素”映射到硬件上极其自然。然而从 Ampere、Hopper 到 Blackwell，GPU 算力的绝对主力已演变为**面向矩阵块的 Tensor Core**（如 WGMMA / Blackwell `tcgen05`）和**面向多维张量块的硬件异步搬运引擎 TMA**。在纯 SIMT 模式下驾驭这些块级硬件单元面临三大工程痛点：
1. **线程-张量映射极度脆弱**：为了满足 Tensor Core 的 fragment 布局、共享内存无 Bank Conflict 的 Swizzle 排布以及异步双缓冲流水线，开发者必须手动编写极其复杂的位运算索引；
2. **跨代不可移植**：一旦新一代 GPU 改变了 MMA 指令的 Warp 协作粒度（例如从 Warp 级 `mma.sync` 变为 Warp-Group 级 `wgmma`，再到 Blackwell 的 CTA/2-CTA 级 `tcgen05` + Tensor Memory），手写 SIMT 核函数几乎需要推倒重写；
3. **线程同步与别名分析困难**：可变指针与显式 `__syncthreads()` 让编译器难以自动重排内存布局和调度指令。

**CUDA Tile 的核心设计哲学**，就是将程序员的抽象视角从 **Thread（线程）** 整体上移一级至 **Thread Block（线程块）**，将操作对象从 **Scalar（标量）** 上移至 **Tile（不可变多维数据块）**。

![图 8：SIMT 与 CUDA Tile 两种编程视角的核心对比。左侧 SIMT 由开发者手动掌控每个线程的索引计算与访存；右侧 Tile 由开发者编写块级单控制流代码描述 Tile 变换，由编译器自动完成线程数选择、数据布局映射与底层指令下沉。](/assets/images/tile-simt.png)

### 3.2 SIMT 与 CUDA Tile 全维度工程对照表

| 对比维度 | SIMT 编程模型（线程级） | CUDA Tile 编程模型（块级） |
| :--- | :--- | :--- |
| **代码编写粒度** | **逐线程（Per-Thread）**：描述单个线程的标量行为 | **逐块（Per-Block）**：描述整个线程块对 Tile 的集合运算 |
| **执行配置指定** | 程序员同时指定 **Grid 维度 + Block 线程数** | 程序员**仅指定 Grid 维度**；Block 内线程数由编译器根据 Tile 运算自动推导 |
| **控制流与分化** | 每线程独立控制流，存在 **Warp Divergence** 风险 | 整个 Block 遵循**单一控制流**；标量逻辑由单线程执行，**无 Warp Divergence 概念** |
| **核心数据类型** | 原始指针、可变数组（Global / Shared / Local） | **Global Arrays（可变全局多维数组）** + **Tiles（块内局部、不可变多维值）** |
| **物理存储控制** | 程序员显式划分寄存器、`__shared__` 及 Swizzle 布局 | Tile **无强制内存表示**；编译器自动将其映射至寄存器、Shared Memory 或其他 SM 资源 |
| **维度与形状约束** | 运行时任意动态尺寸 | Tile 的**每个维度必须是 2 的幂**且为**编译期常量（Compile-time Constant）** |
| **边界越界处理** | 程序员在每个线程内手写 `if (row < M && col < N)` 边界检查 | 声明式 **Tile Space**：Load 越界自动填充（如填 0），Store 越界**静默丢弃** |
| **跨架构可移植性** | 高性能 SIMT 内核高度依赖特定代际的 MMA/SMEM/Warp 细节 | **源码级跨代可移植**：同一 Tile 核函数可由编译器针对不同代 GPU 重新下沉优化 |
| **不可替代场景** | 不规则图计算、稀疏索引、自定义 Warp 特化与极细粒度无锁并发 | 稠密张量算子、GEMM、FlashAttention、轴向归约与算子融合（Fused Ops） |

### 3.3 Tile 空间数学模型、不可变 SSA 语义与编译器下沉流

![图 9：Tile 空间（Tile Space）与声明式数据搬运。二维全局数组 $(M, N)$ 按 Tile 形状 $(t_m, t_n)$ 划分为规则不重叠网格，索引 $(i, j)$ 自动定位分块并在数组边缘完成零填充加载或越界丢弃写回。](/assets/images/tile-data-movement.png)

Tile 编程模型的两大硬约束——**不可变性（Immutability）**与**编译期 2 的幂维度**——并非随意限制，而是专门为编译器极限优化铺设的数学基础：

```text
 全局设备内存 (Mutable)                 SM 内部：编译器全权接管物理存储 (Registers / SMEM / Tensor Core)
+----------------------+               +----------------------------------------------------------------+
|  Global Array A      |  Tile Load    |  Immutable Tile tA (tm, tn)     Immutable Tile tB (tk, tn)     |
|  Shape: (M, N)       |  index (i, j) |  (SSA 值：无原地写入别名)          (自动广播 / 形状变换)            |
|  任意维度 (非 2 的幂) | =============>|                 \                      /                        |
|  边界外自动填 0       |  (硬件 TMA /  |                  ▼                    ▼                         |
+----------------------+   向量合并)    |           [ Built-in Tile Op: MatMul / Reduce / Elemwise ]       |
                                       |                               │                                |
+----------------------+  Tile Store   |                               ▼                                |
|  Global Array C      |  index (i, j) |                  Immutable Tile tC (tm, tn)                    |
|  越界写入静默丢弃     |<============= |           (编译器自动分配生命周期、消除多余屏障)                 |
+----------------------+               +----------------------------------------------------------------+
```

1. **Tile 空间索引与边界填充开销推导**：
   给定形状为 $(M, N)$ 的二维全局数组与编译期 Tile 形状 $(t_m, t_n)$（满足 $t_m = 2^a,\ t_n = 2^b$），其诱导出的 Tile 空间网格维度为：
   $$G_m = \left\lceil \frac{M}{t_m} \right\rceil,\qquad G_n = \left\lceil \frac{N}{t_n} \right\rceil$$
   Tile 空间中索引为 $(i, j)$（$0 \le i < G_m,\ 0 \le j < G_n$）的分块对应原数组的坐标区间：
   $$[i \cdot t_m,\ (i+1) \cdot t_m) \times [j \cdot t_n,\ (j+1) \cdot t_n)$$
   全数组在 Tile 空间中的总覆盖元素数为 $G_m t_m \cdot G_n t_n$，因而边界填充元素的比例为：
   $$\rho_{\text{pad}} = 1 - \frac{M \cdot N}{G_m t_m \cdot G_n t_n}$$
   **为什么强制 $t_m, t_n$ 为编译期 2 的幂？**
   - 地址映射中的除法与取模全部退化为单周期位运算（位移 `>>` 与掩码 `&`）；
   - 天然对齐于 GPU 的 32-thread Warp、32-bank Shared Memory、128-byte 缓存行以及 Tensor Core 的固定矩阵分片（如 $16\times 8$、$64\times 64$、$128\times 128$）；
   - 编译器可在编译期精确计算每个 Tile 所需的寄存器与共享内存字节数，从而静态决策最优的 Block 线程数与流水线阶段数。

2. **不可变性（Immutability）的编译器价值**：
   Tile 在形式上遵循**静态单赋值（SSA）值语义**——每次运算产生新 Tile 而非原地修改旧 Tile，且 Tile 不能作为核函数参数或取地址逃逸。这彻底消除了指针别名（Pointer Aliasing）难题：编译器可以精确分析每个 Tile 的活跃区间（Liveness），将中间 Tile 完全保留在寄存器中完成算子融合（Kernel Fusion），甚至仅在跨线程重排（如 Transpose 或 MatMul）时才自动落入共享内存并插入最精简的同步指令。

3. **共存而非替代**：
   Tile 核函数与 SIMT 核函数共享同一套设备显存（Global Memory）与硬件执行模型，选择粒度是**逐核函数（Per-Kernel）**的。现代 AI/HPC 系统往往采用混合模式：用 Tile 核函数高效编写 90% 的稠密张量与融合计算，同时保留 SIMT 核函数处理高度不规则的稀疏采样、自定义调度或极致微架构调优。

---

## 四、多级内存层次、交互图谱与三大核心概念辨析

现代 GPU 的计算吞吐增长速度远超 DRAM 显存带宽增长速度（例如 Blackwell B200 FP8 算力达数千 TFLOPS，而 HBM3e 带宽约 8 TB/s）。因此，能否将数据尽可能留在靠近计算单元的片上存储器中复用，直接决定了核函数是落在 Roofline 的算力天花板还是带宽斜坡上。

使用下方交互图谱，逐一点击对比 CUDA 6 层内存空间的**硬件作用域、访问延迟量级、带宽特征与典型编程接口**：

<div data-widget="cuda-memory-hierarchy"></div>

### 4.1 统一数据缓存（Unified Data Cache）与常量缓存的微架构角色

在每个 SM 内部，物理 SRAM 并非完全割裂，而是包含两项极具工程价值的微架构机制：
- **L1 Cache 与 Shared Memory 共用统一数据缓存**：两者共享同一块片上高速 SRAM（例如 Hopper/Blackwell 单 SM 共 256 KB 统一缓存，其中最高 228 KB 可配置为共享内存）。对于显式分块复用（如 GEMM Tile）的核函数，应调大 Shared Memory 占比；而对于不规则随机访存、难以手写分块的核函数，则应保留更大比例的 L1 缓存由硬件自动吸收局部性。
- **独立 Constant Cache 与核函数参数广播**：每个 SM 拥有独立于 L1 数据缓存的常量缓存。编译器会将核函数参数（`__global__ void foo(float* a, int N, ...)`）和 `__constant__` 数据放入常量内存。当同一个 Warp 的 32 个线程读取**同一个常量地址**（例如数组指针基址或维度标量 `N`）时，常量缓存可在**单周期内完成向全 Warp 32 条通道的硬件广播**，且完全不污染 L1 数据缓存。

### 4.2 扫清术语混淆：UVA vs Unified Memory vs Mapped Memory

这三组概念在 CUDA 工程实践中极易混淆，必须从**虚拟地址映射**与**物理数据驻留/访问路径**两个正交维度清晰区分：

| 机制 | 核心定义 | 物理数据位置 | GPU 访问路径与性能特征 | 典型适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **统一虚拟地址空间（UVA）** | CPU 与所有 GPU 共享单一 64 位虚拟地址表，指针值本身唯一标识归属设备 | 固定在分配时指定的某颗 GPU 或 CPU DRAM | 仅统一“地址语义”，**不自动迁移数据**；用于自动识别 `cudaMemcpyDefault` 方向与 P2P 访问 | 当前所有 64 位 CUDA 系统默认启用 |
| **统一内存（Unified Memory）** | 允许同一块内存被 CPU 和 GPU 共同访问，运行时/硬件按需迁移或启用一致性直访 | 动态迁移至活跃访问方的本地 DRAM（或在 Grace Hopper 上硬件一致性直访） | 首次跨设备访问触发缺页迁移或通过预取（Prefetch）掩盖；迁移完成后享全速本地 HBM 带宽 | 复杂数据结构、超大模型超卖（Oversubscription）、快速原型开发 |
| **映射内存（Mapped / Zero-Copy Memory）** | 带有特殊页表映射属性的固定（Pinned）主机内存，允许 GPU 核函数直接解引用 | **始终锁死在 CPU 主机 DRAM**，绝不迁移至 GPU 显存 | 每次访存都必须跨越 PCIe / NVLink 总线；带宽受限于互连且延迟极高，GPU 难以掩盖 | 仅适用于每字节仅读写一次的极小控制标志或集成 GPU（SoC 共享物理内存） |

<div class="callout" markdown="1">
**为什么 GPU 海量线程也掩盖不了 PCIe Mapped Memory 的性能崩塌？**
依据利特尔法则（Little's Law），硬件需要维持的在途访存并发字节数（Concurrency）为 $C = \text{Bandwidth} \times \text{Latency}$。对于本地 HBM（设带宽 $3\text{ TB/s}$、延迟 $500\text{ ns}$），需要约 $1.5\text{ MB}$ 的在途请求，全卡百余个 SM 的数千个 Warp 恰好能轻松填满。但若通过 PCIe Gen5（单向理论带宽仅 $\sim 64\text{ GB/s}$，往返延迟数微秒）访问 Mapped Memory，不仅**带宽天花板直接暴跌近 50 倍**（成为硬瓶颈，再多 Warp 也无法突破 PCIe 物理带宽上限），而且高延迟会迅速耗尽 SM 的未完成访存槽位（MSHR / Outstanding Load Slots），导致所有 Warp 集体停顿。
</div>

---

## 五、深度推导与工程自测

请独立完成以下三道硬件与模型推导题，再展开核对完整解答。

{% details 自测题 1：SM 寄存器预算、可启动性（Launchability）与占用率（Occupancy）精确推导 %}
**题目**：某 GPU 单个 SM 的硬件规格如下：
- 32-bit 寄存器文件总量：$R_{\text{SM}} = 65{,}536$（为简化手算，假设按单线程精确计算，暂不计 Warp 256 粒度取整）
- 最大常驻线程数：$T_{\text{max}} = 2{,}048$（64 Warps）
- 最大常驻线程块数：$B_{\text{max}} = 32$
- 当前配置的 Shared Memory 上限：$S_{\text{SM}} = 164\text{ KB}$（即 $167{,}936\text{ Bytes}$）

现有某核函数，编译报告显示：每线程使用 $r = 96$ 个 32-bit 寄存器，每个线程块静态申请 $S_{\text{block}} = 24\text{ KB}$ 共享内存。请分别计算当线程块大小 $T_{\text{block}}$ 设为 **1024**、**512** 和 **256** 时：
1. 该核函数是否满足可启动条件（Launchable）？
2. 若可启动，每个 SM 最多能同时驻留多少个活跃线程块 $B_{\text{active}}$？对应的理论占用率（Occupancy）是多少？瓶颈资源是什么？

---

**完整推导解答**：

1. **情形 A：$T_{\text{block}} = 1024$**
   - 单块所需寄存器数：$R_{\text{block}} = 1024 \times 96 = 98{,}304 > R_{\text{SM}} = 65{,}536$。
   - **结论**：违反单块寄存器上限，**核函数无法启动（Not Launchable）**！运行时将报错 `cudaErrorLaunchOutOfResources`。必须降低 $T_{\text{block}}$ 或使用 `__launch_bounds__` 压缩单线程寄存器数（若要启动 1024 线程，单线程寄存器必须 $\le 65{,}536 / 1024 = 64$）。

2. **情形 B：$T_{\text{block}} = 512$**
   - 单块所需寄存器数：$R_{\text{block}} = 512 \times 96 = 49{,}152 \le 65{,}536$，**可启动**。
   - 逐项计算四项资源的活跃块数上限：
     - 块数上限：$B_{\text{max}} = 32$
     - 线程上限：$\lfloor 2048 / 512 \rfloor = 4$
     - 寄存器上限：$\lfloor 65{,}536 / 49{,}152 \rfloor = 1$
     - 共享内存上限：$\lfloor 164 / 24 \rfloor = 6$
   - 取最小值：$B_{\text{active}} = \min(32, 4, 1, 6) = 1$ 个活跃块/SM。
   - 理论占用率：$\frac{1 \times 512}{2048} = 25\%$。
   - **瓶颈资源**：寄存器文件（注意：这里发生了严重的“寄存器阶梯断崖效应”——用了 49,152 个寄存器后剩余 16,384 个寄存器不够放第 2 个块，导致 25% 的寄存器闲置）。

3. **情形 C：$T_{\text{block}} = 256$**
   - 单块所需寄存器数：$R_{\text{block}} = 256 \times 96 = 24{,}576 \le 65{,}536$，**可启动**。
   - 逐项计算四项资源的活跃块数上限：
     - 块数上限：$B_{\text{max}} = 32$
     - 线程上限：$\lfloor 2048 / 256 \rfloor = 8$
     - 寄存器上限：$\lfloor 65{,}536 / 24{,}576 \rfloor = 2$
     - 共享内存上限：$\lfloor 164 / 24 \rfloor = 6$
   - 取最小值：$B_{\text{active}} = \min(32, 8, 2, 6) = 2$ 个活跃块/SM。
   - 理论占用率：$\frac{2 \times 256}{2048} = 25\%$（仍是 512 线程，但若将寄存器略微优化至 85 个/线程，则 $256 \times 85 = 21{,}760$，可放 $\lfloor 65{,}536 / 21{,}760 \rfloor = 3$ 块，占用率立刻跃升至 $37.5\%$，且共享内存仍远未达上限）。

**工程启示**：当单线程寄存器较高时，**缩小 Thread Block 尺寸（如 512 → 256 或 128）** 往往能减小寄存器整除取底带来的阶梯碎片，更容易在 SM 上塞入更多并发块。
{% enddetails %}

{% details 自测题 2：CUDA Tile 空间划分、边界填充开销与不可变 SSA 优势分析 %}
**题目**：某二维全局数组 $A$ 存储 FP16（2 字节）元素，形状为 $(M, N) = (1000, 1500)$。现编写一个 CUDA Tile 核函数对其执行 Tile 加载、变换与写回，选用的 Tile 形状为 $(t_m, t_n) = (64, 128)$。
1. 验证该 Tile 形状是否合法，并计算诱导出的 Tile 空间网格维度 $(G_m, G_n)$ 与总 Tile 数量。
2. 计算全网格加载时，因数组边界非 Tile 维度整数倍而触发零填充（Zero-padding）的无效元素数量与占比 $\rho_{\text{pad}}$；单个 Tile 占据多少字节存储？
3. 为什么 CUDA Tile 模型要求 Tile **不可变（Immutable）** 且 **不能作为核函数参数传递**？如果允许 Tile 可变并在全局可见，会破坏哪些硬件级优化？

---

**完整推导解答**：

1. **合法性与 Tile 空间网格维度**：
   - $t_m = 64 = 2^6$，$t_n = 128 = 2^7$，两者均为编译期可知的 2 的幂，**完全合法**。
   - 网格维度：
     $$G_m = \left\lceil \frac{1000}{64} \right\rceil = \lceil 15.625 \rceil = 16,\qquad G_n = \left\lceil \frac{1500}{128} \right\rceil = \lceil 11.71875 \rceil = 12$$
   - 总 Tile 数量：$G_m \times G_n = 16 \times 12 = 192$ 个 Tile。

2. **边界填充占比与单 Tile 字节数**：
   - 原数组有效元素总数：$1000 \times 1500 = 1{,}500{,}000$。
   - Tile 空间覆盖总元素数：$(16 \times 64) \times (12 \times 128) = 1024 \times 1536 = 1{,}572{,}864$。
   - 触发零填充（及 Store 时被静默丢弃）的越界元素数：$1{,}572{,}864 - 1{,}500{,}000 = 72{,}864$。
   - 填充开销占比：
     $$\rho_{\text{pad}} = \frac{72{,}864}{1{,}572{,}864} \approx 4.63\%$$
   - 单个 FP16 Tile 所需逻辑存储容量：$64 \times 128 \times 2\text{ B} = 16{,}384\text{ B} = 16\text{ KB}$（若一个 Block 同时活跃 2 个输入 Tile 与 1 个输出 Tile，逻辑数据量约 48 KB，编译器可轻松在 Hopper/Blackwell SM 的寄存器与共享内存间统筹分配，甚至流水线双缓冲）。

3. **不可变性与不可跨核传递的编译器架构动因**：
   - **彻底解耦物理表示**：正因为 Tile 不能作为指针/参数暴露到核函数外部，也不存在外部内存地址，编译器无需将其强行物化（materialize）在连续内存布局中——它可以把一个 Tile 拆散存放在 128 个线程的私有寄存器里，或是以 Swizzle 交错布局存放在 Shared Memory 中，甚至直接保留在 Tensor Core 累加器/Blackwell TMEM 中。
   - **消除别名分析与自动融合**：不可变 SSA 语义保证任何运算都无副作用地产生新值，编译器可以安全地重排计算图、合并相邻逐元素算子、精确回收已死亡 Tile 的寄存器/SRAM 空间，并自动决定何时需要块内同步，而无需担心程序员通过别名指针造成数据竞争。
{% enddetails %}

{% details 自测题 3：SIMT 线程束分化对比与非 32 倍数线程块利用率诊断 %}
**题目**：考察以下两段运行在 $T_{\text{block}} = 100$ 个线程的 1D 线程块上的 SIMT 分支伪代码（假设 `opA()` 与 `opB()` 执行时间相同，均为 $T$，且内部无额外分支）：

```cpp
// 版本 1
if (threadIdx.x % 2 == 0) {
    opA();
} else {
    opB();
}

// 版本 2
if ((threadIdx.x / 32) % 2 == 0) {
    opA();
} else {
    opB();
}
```

1. 对于 $T_{\text{block}} = 100$，硬件实际为该线程块分配了多少个 Warp？有多少条永久闲置的 Warp Lane？空闲通道比例是多少？
2. 分别计算版本 1 与版本 2 中，每个 Warp 完成该 `if-else` 块所需的指令执行时间（以 $T$ 为单位），并结合 Warp 调度器机制解释为何版本 2 的有效吞吐率接近版本 1 的 2 倍。
3. 如果某开发者试图将整个核函数的输入数组放在主机 CPU 内存中并开启 **Mapped Memory**（零拷贝）以“省去 `cudaMemcpy` 的拷贝时间”，请从系统瓶颈角度指出该方案在重度访存复用核函数上的致命缺陷。

---

**完整推导解答**：

1. **非 32 倍数线程块的硬件 Warp 分配**：
   - 实际分配 Warp 数：$W_{\text{block}} = \lceil 100 / 32 \rceil = 4$ 个 Warp（编号 Warp 0、1、2、3），总计 $4 \times 32 = 128$ 条硬件通道。
   - 其中 Warp 0、1、2 满载（各 32 线程），Warp 3 仅使用前 $100 - 96 = 4$ 条通道，其余 $32 - 4 = 28$ 条通道在核函数全生命周期内永久被屏蔽闲置。
   - 闲置通道比例：$\rho_{\text{waste}} = \frac{28}{128} = 21.875\%$。工程中应优先将块大小调整为 32 的整数倍（如 96 或 128）。

2. **版本 1（Warp 内分化）vs 版本 2（Warp 间分化）**：
   - **版本 1**：在每一个 Warp 内部，偶数 Lane（16 线程）满足 `if`，奇数 Lane（16 线程）走 `else`。硬件必须先屏蔽奇数 Lane 执行 `opA()`（耗时 $T$），再翻转掩码屏蔽偶数 Lane 执行 `opB()`（耗时 $T$）。每个 Warp 总执行时间为 **$2T$**，功能单元有效利用率最高仅 $50\%$。
   - **版本 2**：`threadIdx.x / 32` 恰好是每个线程的 **Warp ID**！
     - Warp 0（线程 0–31）与 Warp 2（线程 64–95）的所有活跃线程全部进入 `opA()`，耗时 **$T$**，零分化；
     - Warp 1（线程 32–63）与 Warp 3（线程 96–99）的所有活跃线程全部进入 `opB()`，耗时 **$T$**，零分化。
     每个 Warp 仅执行单一路径，总指令发射量减半，理论算力吞吐达到版本 1 的 **$2\times$**。

3. **Mapped Memory（零拷贝）在重度访存场景下的致命缺陷**：
   - 显式 `cudaMemcpy`（或 Unified Memory 迁移）只需跨越 PCIe 总线**一次**，随后核函数的所有反复读取均以本地 HBM（数 TB/s）和 L2 缓存带宽执行。
   - 而 Mapped Memory 将数据永久锁死在主机 DRAM 上，核函数每次未命中 GPU 缓存的访存都必须再次跨越 PCIe（仅数十 GB/s）并承担微秒级总线往返延迟。若数据被复用 $R$ 次，Mapped Memory 会将低速 PCIe 流量放大 $R$ 倍，且高延迟会迅速占满 SM 的在途访存队列，使 GPU 算力单元陷入严重饥饿。
{% enddetails %}
