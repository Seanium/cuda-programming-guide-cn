欢迎进入 **NVIDIA CUDA Programming Guide（Modern Edition）交互精学版**。本版本专为希望从“会调库/写通内核”跃迁至“**硬件微架构级性能调优与大规模 GPU 系统工程**”的开发者打造：在覆盖官方新版指南全部 **5 大部分、47 篇独立章节** 的基础上，逐章补充公式展开、微架构流水线 ASCII 图解、交互式硬件参数模拟器与生产级排障自测题；如需逐字核对官方原文，可随时点击右上角切换至 [完整译文版](../index.html)。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">Part 1 · CUDA 导论（1.1–1.3）</div>
    <p>建立吞吐量导向微架构、异构主机/设备协同、SIMT 与 Tile 双编程范式及平台软件栈全景心智模型。<br /><a href="./01-01-introduction/">进入 1.1 →</a></p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">Part 2 · CUDA 编程基础（2.1–2.7）</div>
    <p>掌握 C++ / Python 双栈开发、SIMT 合并访存与 SMEM 分块、CUDA Tile 块级抽象、异步流重叠、统一内存与 NVCC PTX/SASS 工具链。<br /><a href="./02-01-intro-to-cuda-cpp/">进入 2.1 →</a></p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Part 3 · 高级 CUDA（3.1–3.5）</div>
    <p>深入主机端高级调度、Thread Block Clusters / DSMEM 集群编程、Driver API 底层模块控制与多卡 NVLink/P2P 拓扑。<br /><a href="./03-01-advanced-host-programming/">进入 3.1 →</a></p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">Part 4 · CUDA 核心特性（4.1–4.23）</div>
    <p>23 项现代硬件与运行时特性深潜：Graphs、TMA、mbarrier、PDL、CLC、Green Contexts、L2 持久化、VMM、NVLink Fabric 与 EGM。<br /><a href="./04-01-unified-memory/">进入 4.1 →</a></p>
  </div>
  <div class="guide-card accent-blue">
    <div class="guide-card-title">Part 5 · 技术附录（5.1–5.9）</div>
    <p>从 sm_75 到 Blackwell sm_100/120 的全规格硬件上限表、环境变量、C++11–23 边界、IEEE 754 ULP 精度与形式化弱序内存/执行模型。<br /><a href="./05-01-compute-capabilities/">进入 5.1 →</a></p>
  </div>
</div>

## CUDA 全栈架构与硬件执行全景

理解现代 CUDA 性能工程的第一性原理，在于把上层代码中的每一行语句都精确映射到**编译产物、运行时队列、SM 调度器与各级存储控制器**上。下图浓缩了从用户代码到物理硅片的全栈数据流与控制流，并标注了各层对应的核心章节：

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 1 · 编程范式与语言前端 [Part 1.2, 2.1–2.4, 5.3–5.4]                     │
│   CUDA C++ / CUDA Python (cuda.core / Numba / CuPy) / libcu++ / Cooperative  │
│   ├─ SIMT 线程级抽象：Grid -> Cluster -> Thread Block (CTA) -> Warp -> Lane   │
│   └─ CUDA Tile 块级抽象：Tensor Tile Space -> 编译器自动布局/Swizzle/张量核    │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 2 · 编译与二进制虚拟化工具链 [Part 2.7, 3.3, 4.9, 5.5]                  │
│   NVCC / NVRTC (离线 & 运行时编译)                                            │
│   ├─ 虚拟 ISA：PTX (compute_80 / compute_90 / compute_100) -> 向前兼容 JIT    │
│   └─ 目标机器码：SASS (sm_80 / sm_90a / sm_100) -> Fatbin + Lazy Loading      │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 3 · 主机/设备运行时调度层 [Part 2.5, 3.1, 3.3, 4.2, 4.3, 4.7]           │
│   CUDA Runtime API  <──互操作──>  CUDA Driver API (CUcontext / CUmodule)     │
│   ├─ 执行通道：Streams / Events / CUDA Graphs (Stream Capture & Device Launch)│
│   ├─ 资源切分：Green Contexts (SM 分区隔离) / Locality Domains / Stream Alloc │
│   └─ 核间协同：Programmatic Dependent Launch (PDL) / Dynamic Parallelism      │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 4 · GPU 片上计算微架构 [Part 1.2, 3.2, 4.11–4.14, 5.1, 5.8–5.9]        │
│   GPC (Graphics Processing Cluster) ── 硬件级 Cluster 调度与 CLC 工作窃取      │
│   └─ SM (Streaming Multiprocessor) × N                                       │
│       ├─ Warp Scheduler (4×/SM) + Independent Thread Scheduling (ITS)        │
│       ├─ 计算管线：FP32/INT32/FP64/SFU + Tensor Core (WGMMA / TCGEN05)       │
│       ├─ 异步引擎：TMA (1D–5D Tensor Copy & Multicast) + 硬件 mbarrier        │
│       └─ 片上高速存储：Register File (64K×32b/SM) + Unified L1/SMEM (≤228KB) │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 5 · 多级存储与跨节点互联体系 [Part 2.6, 3.4, 4.1, 4.15–4.20]            │
│   Registers (~1 cyc) -> Shared Memory (~25 cyc) -> DSMEM (SM-to-SM, sm_90+)  │
│   -> L2 Cache (含持久化窗口 ~200 cyc) -> HBM3/HBM3e (~500 cyc, 2–8 TB/s)      │
│   -> PCIe / NVLink / NVSwitch / Compute Fabric (IMEX) / Unified & EGM 内存池  │
└──────────────────────────────────────────────────────────────────────────────┘
```

从物理硬件拓扑上看，CUDA 程序在 CPU（Host）与 GPU（Device）构成的双内存域或一致性内存域上并发推进；而在 Hopper（`sm_90`）与 Blackwell（`sm_100`）架构中，硬件在 Thread Block 之上正式引入 **Thread Block Cluster** 层级，使同 Cluster 内分布在不同 SM 上的多个 CTA 被同步调度至同一个 GPC 内，直接经由高速 SM-to-SM 网络读写彼此的 Distributed Shared Memory（DSMEM），彻底打破了传统 CUDA“块间通信必须绕行全局显存”的物理墙。

![CUDA 编程模型视角下的异构 CPU/GPU 系统架构：Host、PCIe/NVLink 互连、GPC、SM 与设备显存协同工作](/assets/images/gpu-cpu-system-diagram.png)

![Grid of Clusters 分层模型：相邻 Thread Block 组成 Cluster 并同驻单个 GPC，开启跨 SM 硬件同步与 DSMEM 访存](/assets/images/grid-of-clusters.png)

## 交互实验室：CUDA 多级存储体系与定量性能边界

在编写或优化任何 CUDA 内核之前，必须对各级存储的**硬件作用域、访问延迟、带宽量级与编程接口**建立精确的定量直觉。点击下方交互式存储层级面板切换观察从寄存器到跨节点统一内存的完整硬件特性：

<div data-widget="cuda-memory-hierarchy"></div>

将上述存储层级转化为可计算的工程优化指标，核心依赖三条贯穿全书的定量硬件准则：

1. **Roofline 算术强度拐点（Arithmetic Intensity Ridge Point）**：设硬件峰值算力为 $P_{\text{peak}}$（FLOP/s），显存有效带宽为 $B_{\text{mem}}$（Byte/s），内核的算术强度为 $I = \frac{\text{总浮点运算量}}{\text{全局显存读写字节数}}$（FLOP/Byte），则可达到的性能上界为：
   $$P_{\text{achievable}} = \min\!\Big(P_{\text{peak}},\; I \times B_{\text{mem}}\Big), \qquad I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{mem}}}$$
   当 $I < I_{\text{ridge}}$ 时内核处于 **Memory-Bound（访存受限）**，必须通过合并访存（[2.3](./02-03-writing-cuda-kernels/)）、Shared Memory / DSMEM 分块复用（[3.2](./03-02-advanced-kernel-programming/)）或 L2 持久化缓存（[4.15](./04-15-l2-cache-control/)）降低 HBM 流量；当 $I \ge I_{\text{ridge}}$ 时才进入 **Compute-Bound（算力受限）**。
2. **Little's Law 与延迟隐藏（Latency Hiding）**：为了打满带宽 $B_{\text{mem}}$ 并隐藏单次访存延迟 $L_{\text{mem}}$（秒），全 GPU 必须同时维持至少
   $$C_{\text{in-flight}} \ge B_{\text{mem}} \times L_{\text{mem}}$$
   字节的在途内存事务。这既可以通过提升 SM 活跃 Warp 数（Occupancy）实现，也可以通过单线程指令级并行（ILP）或 Hopper/Blackwell 的 TMA 异步多阶段流水线（[4.12](./04-12-pipelines/)、[4.13](./04-13-async-copies/)）达成。
3. **Host-Device 调度解耦**：当单个微内核 GPU 执行时间 $t_{\text{gpu}}$ 接近甚至小于单次 CPU Launch 开销 $t_{\text{cpu}}$（通常 $5\text{–}10\,\mu\text{s}$）时，流式逐个发射会导致 GPU 管线持续出现气泡，此时需转向 CUDA Graphs（[4.2](./04-02-cuda-graphs/)）与 PDL（[4.5](./04-05-programmatic-dependent-launch/)）消除控制面瓶颈。

## 47 章结构化精学大纲（全链接索引）

下表完整收录全书全部 **47 篇独立章节**，列出每章对应的核心软硬件抽象、关键 API / 指令集以及在精学版中重点展开的工程难点，可直接按需跳转。

### Part 1 · CUDA 导论（1.1–1.3）

| 章节与链接 | 核心软硬件抽象 | 关键概念与接口 | 精学版推导与实战重点 |
| :--- | :--- | :--- | :--- |
| [1.1 CUDA 简介](./01-01-introduction/) | 吞吐量处理器 vs 延迟处理器 | ALU 面积占比、加速库栈（cuBLAS/cuDNN/CUTLASS） | CPU/GPU 微架构硅片预算权衡与 Roofline 动机建立 |
| [1.2 CUDA 编程模型](./01-02-programming-model/) | 异构系统、Grid/Cluster/Block/Warp、SIMT & Tile | `__shared__`、SM/GPC 映射、Warp 掩码 | SIMT 分支发散代数量化、Cluster 跨 SM 调度边界与双范式对比 |
| [1.3 CUDA 平台全景](./01-03-cuda-platform/) | Driver/Runtime 分层栈与工具生态 | NVCC、NVRTC、Nsight Systems/Compute、NCCL | 完整软件栈分层图谱与性能剖析工具闭环工作流 |

### Part 2 · CUDA 编程基础（2.1–2.7）

| 章节与链接 | 核心软硬件抽象 | 关键概念与接口 | 精学版推导与实战重点 |
| :--- | :--- | :--- | :--- |
| [2.1 CUDA C++ 入门](./02-01-intro-to-cuda-cpp/) | 核函数启动与主机-设备内存生命周期 | `__global__`、`<<<grid, block>>>`、`cudaMalloc`、`cudaEventRecord` | 启动维度向上取整公式、同步/异步错误检查宏模板与准确计时陷阱 |
| [2.2 CUDA Python 入门](./02-02-intro-to-cuda-python/) | Python 原生 GPU 绑定与零拷贝互操作 | `cuda.core`、Numba、CuPy、DLPack、`__cuda_array_interface__` | 跨框架零拷贝张量描述符解剖与 Python 端启动开销实测对比 |
| [2.3 编写 SIMT 内核](./02-03-writing-cuda-kernels/) | 内存合并、SMEM 分块与 Warp 协作 | Grid-Stride Loop、32B Sector、`__shfl_sync`、Bank Padding | 32-Bank 冲突模运算推导、转置矩阵无冲突 Padding 与 SM 占用率模拟器 |
| [2.4 编写 Tile 内核](./02-04-writing-tile-kernels/) | 块级数据抽象与自动硬件映射 | CUDA Tile、Tile Space Indexing、自动 Swizzle/Tensor Core | SIMT 手工索引 vs Tile 声明式分块代码对照及编译器调度收益分析 |
| [2.5 异步执行模型](./02-05-asynchronous-execution/) | 多流并发与拷贝/计算流水重叠 | `cudaStream_t`、`cudaEvent_t`、PTDS、Pinned Memory | 隐式同步陷阱（Default Stream 0）剖析与双/三缓冲流水线时序图 |
| [2.6 理解统一与系统内存](./02-06-understanding-memory/) | 统一虚拟地址与硬件一致性访存 | `cudaMallocManaged`、Pinned/Zero-Copy、HMM/ATS、NVLink-C2C | 缺页迁移往返延迟拆解与 Grace Hopper 一致性访存选型决策树 |
| [2.7 NVCC 编译器架构](./02-07-nvcc/) | 分离编译、PTX 虚拟 ISA 与 SASS 机器码 | `-gencode arch=compute_XX,code=sm_XX`、Fatbin、JIT | `compute_XX` 与 `sm_XX` 组合矩阵解析及生产发布向前兼容最佳实践 |

### Part 3 · 高级 CUDA（3.1–3.5）

| 章节与链接 | 核心软硬件抽象 | 关键概念与接口 | 精学版推导与实战重点 |
| :--- | :--- | :--- | :--- |
| [3.1 高级主机端编程](./03-01-advanced-host-programming/) | 设备拓扑查询与细粒度流/上下文控制 | `cudaDeviceGetAttribute`、流优先级、拷贝引擎并发 | 动态适配不同架构 SM/SMEM 上限及避免上下文隐式初始化抖动 |
| [3.2 高级内核编程](./03-02-advanced-kernel-programming/) | Cluster/DSMEM、Warp 矩阵与高级同步 | `__cluster_dims__`、`cluster.map_shared_rank()`、ITS | Cluster 内 SMEM 跨 SM 广播/归约拓扑分析与独立线程调度收敛语义 |
| [3.3 CUDA Driver API](./03-03-driver-api/) | 底层上下文与动态模块掌控 | `cuCtx*`、`cuModuleLoadDataEx`、`cuLaunchKernelEx`、Primary Context | Runtime 与 Driver API 互操作生命周期图及 NVRTC 即时编译管线 |
| [3.4 多 GPU 系统编程](./03-04-multi-gpu-systems/) | 多卡拓扑、P2P 显存直访与集合协同 | `cudaDeviceCanAccessPeer`、`cudaMemcpyPeerAsync`、NVLink/NVSwitch | PCIe Root Complex 瓶颈 vs NVLink 全互联带宽模型与跨卡同步范式 |
| [3.5 CUDA 特性全景导览](./03-05-feature-survey/) | 23 项现代特性按瓶颈分类映射 | 执行调度 / 内存管理 / 硬件同步 / 跨节点互联四维矩阵 | 性能瓶颈到 Part 4 对应特性的速查路由图 |

### Part 4 · CUDA 核心特性（4.1–4.23）

| 章节与链接 | 核心软硬件抽象 | 关键概念与接口 | 精学版推导与实战重点 |
| :--- | :--- | :--- | :--- |
| [4.1 Unified Memory 深度解析](./04-01-unified-memory/) | 按需页迁移引擎与一致性提示 | `cudaMemAdvise`、`cudaMemPrefetchAsync`、Access Counters | Page Thrashing（页抖动）成因剖析与读多写少/超显存训练优化策略 |
| [4.2 CUDA Graphs](./04-02-cuda-graphs/) | 静态/条件任务图与设备端启动 | `cudaStreamBeginCapture`、`cudaGraphExecUpdate`、Conditional Nodes | Streams vs Graphs 延迟加速比交互模拟器与 LLM Decode 图捕获实践 |
| [4.3 流有序内存分配器](./04-03-stream-ordered-memory-allocation/) | 异步显存池与流依赖复用 | `cudaMallocAsync`、`cudaFreeAsync`、`cudaMemPool_t` | 消除 `cudaMalloc` 全局设备同步点与多流显存池物理页安全复用规则 |
| [4.4 Cooperative Groups](./04-04-cooperative-groups/) | 显式线程组抽象与硬件集合原语 | `tiled_partition`、`cluster_group`、`cg::reduce` | 取代脆弱隐式 Warp 同步、跨层级可组合并行算法接口设计 |
| [4.5 程序化依赖启动 (PDL)](./04-05-programmatic-dependent-launch/) | 依赖核 Epilogue / Prologue 硬件重叠 | `cudaTriggerProgrammaticLaunchCompletion`、`cudaGridDependencySynchronize` | Hopper/Blackwell 核间空泡消除时序图与次级核前导预取收益推导 |
| [4.6 细粒度同步原语](./04-06-fine-grained-synchronization/) | 作用域原子操作与无锁并发 | `cuda::atomic`、`thread_scope_block/device/system`、`acquire/release` | 作用域过大引发的 L2/系统级刷新代价与无锁生产者-消费者完整范式 |
| [4.7 Green Contexts](./04-07-green-contexts/) | SM 硬件切片与延迟隔离 | `cuDevSmResourceSplitByCount`、`cuGreenCtxCreate` | 通信核与计算核 SM 独占切分方案（如重叠 AllReduce 与 GEMM） |
| [4.8 局部性域 (Locality Domains)](./04-08-locality-domains/) | Multi-Die GPU 拓扑亲和调度 | Locality Domain 查询与绑定接口 | 多裸片/分区架构下跨 Die 流量惩罚量化与本地 L2/HBM 亲和策略 |
| [4.9 内核延迟加载](./04-09-lazy-loading/) | 按需加载设备函数与显存减负 | `CUDA_MODULE_LOADING=LAZY`、模块装载状态 | 大规模算子库进程冷启动耗时与常驻上下文显存占用实测对比 |
| [4.10 错误日志管理](./04-10-error-log-management/) | 异步错误结构化日志回调 | `cudaLogsRegisterCallback`、日志级别与过滤 | 生产推理/训练集群在线异常上下文无侵入采集架构 |
| [4.11 异步屏障 (mbarrier)](./04-11-async-barriers/) | Arrive-Wait 分离同步与 Phase 翻转 | `cuda::barrier`、`arrive_and_wait`、Transaction Bytes | 硬件 `mbarrier` 状态机（Arrival Count / Tx Count / Phase）逐拍推演 |
| [4.12 异步流水线 (Pipelines)](./04-12-pipelines/) | 多阶段生产者-消费者软件流水 | `cuda::pipeline`、`producer_acquire/commit`、`consumer_wait` | $N$-Stage 环形缓冲隐藏 HBM 延迟的深度计算公式与 Warp 分工模式 |
| [4.13 异步拷贝与 TMA](./04-13-async-copies/) | 硬件异步引擎与多维张量搬运 | `cp.async`、`CUtensorMap`、`cp.async.bulk.tensor`、Multicast | TMA 1D–5D 坐标越界零填充、Swizzle 消除 Bank 冲突与 Cluster 广播收益 |
| [4.14 Cluster Launch Control](./04-14-cluster-launch-control/) | Blackwell 硬件级动态工作窃取 | `clusterlaunchcontrol.try_cancel`、持久化动态调度 | 对比静态 Grid-Stride vs 原子队列 vs CLC 硬件取消在长尾负载下的负载均衡 |
| [4.15 L2 缓存持久化控制](./04-15-l2-cache-control/) | 片上 L2 持久化窗口保护 | `cudaAccessPolicyWindow`、`hitRatio`、`Persisting` vs `Streaming` | 持久化窗口字节预算与 `hitRatio` 定量配置，防止流式数据冲刷热点权重 |
| [4.16 内存同步域](./04-16-memory-sync-domains/) | 多并发内核 Fence 干扰隔离 | `cudaLaunchAttributeMemSyncDomain`、`default` vs `remote` | 独立域如何阻断无关远程核的 Memory Fence 排空延迟传导 |
| [4.17 进程间通信 (CUDA IPC)](./04-17-inter-process-communication/) | 跨 OS 进程零拷贝显存与事件共享 | `cudaIpcGetMemHandle`、`cudaIpcOpenMemHandle`、`cudaIpcEventHandle_t` | 多进程 Tensor Parallel 推理引擎显存句柄传递与生命周期安全约束 |
| [4.18 虚拟内存管理 (VMM)](./04-18-virtual-memory-management/) | 虚拟地址与物理显存块解耦 | `cuMemAddressReserve`、`cuMemCreate`、`cuMemMap`、`cuMemSetAccess` | 零拷贝动态扩容 KV Cache 与虚拟连续环形缓冲区（Ring Buffer）实现 |
| [4.19 计算织物传输 (Fabric)](./04-19-compute-fabric-transport/) | 机架级 NVLink Fabric 统一显存池 | `CU_MEM_HANDLE_TYPE_FABRIC`、IMEX Domain、Multicast Object | 跨机节点通过 NVSwitch 直接 Load/Store 远端 HBM 的地址映射机制 |
| [4.20 扩展 GPU 内存 (EGM)](./04-20-extended-gpu-memory/) | 跨节点全系统主机内存池直访 | Grace Hopper / Blackwell NVLink-C2C + EGM 分配属性 | GPU 突破本地 HBM 容量墙访问 TB 级系统内存的带宽层次与适用负载 |
| [4.21 动态并行 (CDP2)](./04-21-dynamic-parallelism/) | 设备端嵌套子网格启动 | Fire-and-Forget、Tail Launch、`cudaStreamTailLaunch` | CDP1 到 CDP2 废弃设备端显式同步后的尾启动（Tail Launch）递归范式 |
| [4.22 图形 API 互操作](./04-22-graphics-interop/) | 图形/计算零拷贝外部内存与信号量 | External Memory / Semaphore、OpenGL / D3D12 / Vulkan | 实时渲染与 AI 推理/物理仿真同帧零拷贝共享纹理与缓冲区的同步时序 |
| [4.23 驱动入口点访问](./04-23-driver-entry-point-access/) | 动态符号解析与跨版本 ABI 兼容 | `cudaGetDriverEntryPoint`、PTDS 变体解析 | 高版本库运行于低版本驱动时的优雅降级与特性探测工程范式 |

### Part 5 · 技术附录（5.1–5.9）

| 章节与链接 | 核心软硬件抽象 | 关键概念与接口 | 精学版推导与实战重点 |
| :--- | :--- | :--- | :--- |
| [5.1 计算能力规格表](./05-01-compute-capabilities/) | 历代 GPU 硬件参数与指令上限 | `sm_75` → `sm_80` → `sm_90` → `sm_100`/`sm_120` 完整对照 | SM 占用率四重硬件约束（Warp/Block/Reg/SMEM）推导与代际演进速查 |
| [5.2 CUDA 环境变量](./05-02-environment-variables/) | 运行时、JIT 与通信并发调参 | `CUDA_VISIBLE_DEVICES`、`CUDA_DEVICE_MAX_CONNECTIONS`、`CUDA_CACHE_PATH` | 分布式训练/推理集群中多流伪依赖（False Dependency）与冷启动排障清单 |
| [5.3 C++ 语言标准支持](./05-03-cpp-language-support/) | 现代 C++11–23 设备端编译边界 | Extended `__device__` Lambda、`constexpr`、`libcu++` | 主机/设备 Lambda 捕获规则与跨端模板元编程避坑指南 |
| [5.4 C/C++ 语言扩展规范](./05-04-cpp-language-extensions/) | 执行/存储修饰符与内联汇编 | `__launch_bounds__`、`__restrict__`、`float4`、Inline PTX | 利用 `__launch_bounds__` 精准控制寄存器上限与向量化 128-bit Load/Store |
| [5.5 编译时间优化](./05-05-compile-time/) | 大型 CUDA 代码库构建加速 | `--threads`、编译火焰图、RDC/LTO 代价、显式模板实例化 | CI/CD 多架构编译耗时拆解与削减数倍构建时间的可量化清单 |
| [5.6 浮点计算与数学精度](./05-06-mathematical-functions/) | IEEE 754 数值模型与低精度算术 | FMA 单次舍入、ULP 误差界、`--use_fast_math`、FP8/BF16/TF32 | 规避累加精度坍塌、理解次正规数性能惩罚与高精度/快速内建函数取舍 |
| [5.7 设备端 API 与内建函数](./05-07-device-callable-apis/) | 硬件级底层原语工具箱 | `__ballot_sync`、`__match_any_sync`、`__popc`、`clock64()` | Warp 级无共享内存归约、前缀和与指令级延迟微基准测量方法 |
| [5.8 CUDA C++ 内存模型](./05-08-cuda-cpp-memory-model/) | 形式化弱序内存一致性 | Scoped Synchronization、Happens-Before、DRF 契约 | 从硬件写缓冲/L1 非一致缓存视角理解为何必须配对 Release-Acquire 与 Scope |
| [5.9 CUDA C++ 执行模型](./05-09-cuda-cpp-execution-model/) | 独立线程调度与前向进展边界 | Independent Thread Scheduling、Forward Progress Guarantees | 彻底根治跨 Warp 锁死锁与块间忙等饥饿的形式化判定准则 |

## 三条工程角色学习路线

不同背景的工程师不必从第 1 章机械线性读到第 47 章。按你的当前目标选择对应路线，可最快形成完整工程闭环：

<div class="compare-grid">
  <div class="compare-card">
    <h4>Track A · CUDA 入门工程师（CUDA Beginner）</h4>
    <p><strong>目标</strong>：建立 GPU 异构编程模型与核心性能直觉，能够独立编写合并访存、无 Bank 冲突、流异步重叠的高质量 C++/Python 内核。</p>
    <p><strong>核心路径（11 章）</strong>：<a href="./01-01-introduction/">1.1</a> → <a href="./01-02-programming-model/">1.2</a> → <a href="./01-03-cuda-platform/">1.3</a> → <a href="./02-01-intro-to-cuda-cpp/">2.1</a> / <a href="./02-02-intro-to-cuda-python/">2.2</a> → <a href="./02-03-writing-cuda-kernels/">2.3</a> → <a href="./02-04-writing-tile-kernels/">2.4</a> → <a href="./02-05-asynchronous-execution/">2.5</a> → <a href="./02-06-understanding-memory/">2.6</a> → <a href="./02-07-nvcc/">2.7</a> → <a href="./05-01-compute-capabilities/">5.1</a>。</p>
  </div>
  <div class="compare-card">
    <h4>Track B · 生产级 GPU 系统工程师（Production Systems）</h4>
    <p><strong>目标</strong>：主导大模型推理引擎、分布式训练框架与多租户服务底层优化，彻底消除 CPU 发射瓶颈、显存碎片、多卡通信阻塞与编译膨胀。</p>
    <p><strong>核心路径（15 章）</strong>：<a href="./03-01-advanced-host-programming/">3.1</a> → <a href="./03-03-driver-api/">3.3</a> → <a href="./03-04-multi-gpu-systems/">3.4</a> → <a href="./04-02-cuda-graphs/">4.2</a> → <a href="./04-03-stream-ordered-memory-allocation/">4.3</a> → <a href="./04-07-green-contexts/">4.7</a> → <a href="./04-09-lazy-loading/">4.9</a> → <a href="./04-10-error-log-management/">4.10</a> → <a href="./04-15-l2-cache-control/">4.15</a> → <a href="./04-17-inter-process-communication/">4.17</a> → <a href="./04-18-virtual-memory-management/">4.18</a> → <a href="./04-23-driver-entry-point-access/">4.23</a> → <a href="./05-02-environment-variables/">5.2</a> → <a href="./05-05-compile-time/">5.5</a> → <a href="./05-06-mathematical-functions/">5.6</a>。</p>
  </div>
  <div class="compare-card">
    <h4>Track C · Hopper / Blackwell 架构专家（Arch Specialist）</h4>
    <p><strong>目标</strong>：手写逼近硅片极限的 FlashAttention / GEMM / MoE 算子与机架级多卡内核，驾驭 Cluster、TMA、mbarrier、PDL、CLC 与弱序内存模型。</p>
    <p><strong>核心路径（14 章）</strong>：<a href="./03-02-advanced-kernel-programming/">3.2</a> → <a href="./04-04-cooperative-groups/">4.4</a> → <a href="./04-05-programmatic-dependent-launch/">4.5</a> → <a href="./04-06-fine-grained-synchronization/">4.6</a> → <a href="./04-08-locality-domains/">4.8</a> → <a href="./04-11-async-barriers/">4.11</a> → <a href="./04-12-pipelines/">4.12</a> → <a href="./04-13-async-copies/">4.13</a> → <a href="./04-14-cluster-launch-control/">4.14</a> → <a href="./04-16-memory-sync-domains/">4.16</a> → <a href="./04-19-compute-fabric-transport/">4.19</a> → <a href="./04-20-extended-gpu-memory/">4.20</a> → <a href="./05-08-cuda-cpp-memory-model/">5.8</a> → <a href="./05-09-cuda-cpp-execution-model/">5.9</a>。</p>
  </div>
</div>

<div class="callout" markdown="1">

**现代 CUDA 性能工程的四条不变铁律**

1. **先定性瓶颈，再动手优化**：任何优化动作前必须先区分内核是 **Memory-Bound**、**Compute-Bound** 还是 **Latency/Launch-Bound**；给访存受限内核盲目替换低精度计算单元不会产生加速。
2. **用数据局部性与异步流水替代重复访存**：现代 GPU 算力增速远快于 HBM 带宽增速（H100 FP16 Tensor Core 拐点已接近 $300\text{ FLOP/Byte}$），核心战场在于 Register / SMEM / DSMEM / L2 的多级数据复用与 TMA 多阶段异步隐藏。
3. **显式管理硬件作用域与内存序**：切勿依赖过时的隐式 Warp 锁步执行或无作用域栅栏；在 Volta+ 独立线程调度与 Hopper/Blackwell 集群架构下，必须通过 Cooperative Groups、`cuda::barrier` 与带作用域的 `cuda::atomic` 保证跨代正确性。
4. **系统层优化与内核层优化同等重要**：在 LLM 推理与动态负载中，CUDA Graphs、Stream-Ordered MemPool、VMM 零拷贝扩容、Green Contexts 与 PDL 带来的端到端吞吐与 P99 延迟收益，常常超过单个内核 20% 的微架构调优。

</div>

## 深度工程诊断自测题

在进入具体章节前，尝试用定量架构思维解答以下三道覆盖 **Roofline 与延迟隐藏**、**控制面发射瓶颈与 PDL**、以及 **弱序内存模型与跨块同步** 的核心诊断题，展开查看完整推导与修复方案。

{% details 诊断题 1：H100 SXM 上基于 Little's Law 与 Roofline 的带宽饱和度定量推导 %}

**问题场景**：
某逐元素融合算子（Elementwise Fused Kernel）运行在 NVIDIA H100 SXM（`sm_90`）上。硬件关键参数如下：
- 共有 $N_{\text{SM}} = 132$ 个 SM，加速频率约 $f = 1.83\text{ GHz}$；
- HBM3 显存理论峰值带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$，单次 HBM 往返访问延迟约 $L_{\text{cyc}} = 500\text{ cycles}$；
- FP16 Tensor Core（稠密）峰值算力 $P_{\text{FP16}} = 989\text{ TFLOP/s}$，FP32 标量算力 $P_{\text{FP32}} = 67\text{ TFLOP/s}$。

请定量计算：
1. 为完全隐藏 HBM3 延迟并打满理论带宽，全芯片至少需要维持多少字节的在途内存请求（In-Flight Bytes）？平均到单个 SM 是多少字节？
2. 若每个 Warp 每次发出一条向量化 128-bit（16 Byte）全局加载指令 `LDG.E.128`（整个 32 线程 Warp 共请求 $32 \times 16 = 512\text{ B}$），且每线程指令级并行度 $\text{ILP} = 1$，单个 SM 至少需要多少个活跃 Warp 才能打满带宽？若改用标量 32-bit 加载 `LDG.E`（单 Warp $128\text{ B}$）又会怎样？
3. 若该算子每读取/写回 $1\text{ Byte}$ 全局显存仅执行 $4\text{ FLOP}$ 的 FP32 运算，提升计算指令吞吐量能否带来加速？

**完整推导与工程解答**：

1. **全芯片与单 SM 所需在途字节数（Little's Law）**：
   先将延迟换算为物理时间：
   $$L_{\text{sec}} = \frac{L_{\text{cyc}}}{f} = \frac{500}{1.83 \times 10^9\text{ Hz}} \approx 2.732 \times 10^{-7}\text{ s} \approx 273.2\text{ ns}$$
   根据 Little's Law，全芯片所需最小在途字节数为：
   $$C_{\text{total}} = B_{\text{HBM}} \times L_{\text{sec}} = 3.35 \times 10^{12}\text{ B/s} \times 2.732 \times 10^{-7}\text{ s} \approx 9.15 \times 10^5\text{ B} \approx 894\text{ KB}$$
   均摊至 132 个 SM，每个 SM 必须持续保持在途的内存请求量为：
   $$C_{\text{SM}} = \frac{9.15 \times 10^5}{132} \approx 6934\text{ B} \approx 6.77\text{ KB/SM}$$

2. **单 SM 最小活跃 Warp 数对比（向量化 vs 标量加载）**：
   - 使用 128-bit 向量化加载（`float4` / `LDG.E.128`）且 $\text{ILP}=1$ 时，单 Warp 贡献 $512\text{ B}$ 在途流量，所需最小活跃 Warp 数为：
     $$W_{\min}^{(128\text{b})} = \left\lceil \frac{6934}{512} \right\rceil = 14\text{ Warps/SM}$$
     H100 单 SM 最大支持 $64\text{ Warps}$，仅需约 $14 / 64 \approx 21.9\%$ 的理论占用率即可掩盖全部 HBM 延迟。
   - 若退化为标量 32-bit 加载（`LDG.E`）且 $\text{ILP}=1$，单 Warp 仅贡献 $128\text{ B}$，所需最小活跃 Warp 数暴增至：
     $$W_{\min}^{(32\text{b})} = \left\lceil \frac{6934}{128} \right\rceil = 55\text{ Warps/SM} \quad (\text{Occupancy} \ge 85.9\%)$$
     一旦内核寄存器用量稍高（例如每线程使用 64 个寄存器，导致单 SM 上限降至 32 Warps），标量加载将**无法打满 HBM 带宽**。工程上必须使用 `float4` 向量化访存或展开循环提升 $\text{ILP} \ge 2\text{–}4$（详见 [2.3 编写 SIMT 内核](./02-03-writing-cuda-kernels/) 与 [5.4 语言扩展](./05-04-cpp-language-extensions/)）。

3. **Roofline 瓶颈判定**：
   FP32 标量算术强度拐点为：
   $$I_{\text{ridge}}^{\text{FP32}} = \frac{67 \times 10^{12}}{3.35 \times 10^{12}} = 20\text{ FLOP/Byte}$$
   当前算子 $I = 4\text{ FLOP/Byte} \ll 20\text{ FLOP/Byte}$，处于严重的 **Memory-Bound** 区间。理论最高有效算力被显存带宽锁死在 $4 \times 3.35 = 13.4\text{ TFLOP/s}$（仅为 FP32 峰值的 20%）。此时优化算术指令完全无效，唯一有效手段是**算子融合（Kernel Fusion）**以减少中间张量往返 HBM 的总字节数。

{% enddetails %}

{% details 诊断题 2：小算子序列发射瓶颈（Streams vs CUDA Graphs）与 PDL 核间重叠收益分析 %}

**问题场景**：
在某 LLM 推理引擎的小 Batch Decode 阶段，单次前向推理包含连续依赖的 $N = 160$ 个轻量级内核。通过 Nsight Systems 测得：
- 每个内核在 GPU 上的纯计算/访存耗时为 $t_{\text{gpu}} = 3.5\,\mu\text{s}$；
- 主机端通过标准 CUDA Runtime API 逐个向 Stream 提交单个内核的 CPU 开销为 $t_{\text{cpu}} = 7.5\,\mu\text{s}$；
- 若将该 160 个内核捕获为单一 CUDA Graph，整图一次性提交的固定主机开销为 $T_{\text{graph\_launch}} = 12\,\mu\text{s}$，且 GPU 硬件命令处理器执行图内相邻依赖节点的栅栏切换开销约 $t_{\text{gap}} = 0.6\,\mu\text{s}$；
- 此外，每个内核最后 $t_{\text{epi}} = 0.7\,\mu\text{s}$ 是不依赖主干结果的 Epilogue 写回/清理，而下一内核开头有 $t_{\text{pro}} = 0.7\,\mu\text{s}$ 的参数/常量加载 Prologue（不依赖前驱核心输出）。

请定量推导：
1. 普通 Stream 逐个发射模式下的端到端延迟 $T_{\text{stream}}$；
2. 切换至 CUDA Graphs 后的端到端延迟 $T_{\text{graph}}$ 及加速比；
3. 在 Hopper/Blackwell 架构上为该 CUDA Graph 启用 **Programmatic Dependent Launch（PDL）** 后，理论上还能额外压低多少延迟？

**完整推导与工程解答**：

1. **普通 Stream 逐个发射的 CPU Launch-Bound 延迟**：
   由于 $t_{\text{cpu}} = 7.5\,\mu\text{s} > t_{\text{gpu}} = 3.5\,\mu\text{s}$，GPU 每执行完一个内核就被迫空闲等待 CPU 提交下一个内核（形成严重的 GPU 气泡）。第一个内核在 CPU 提交耗时后开始执行，最后一个内核在 CPU 完成第 $N$ 次提交后仍需执行 $t_{\text{gpu}}$，因此总端到端延迟为：
   $$T_{\text{stream}} = N \cdot t_{\text{cpu}} + t_{\text{gpu}} = 160 \times 7.5 + 3.5 = 1203.5\,\mu\text{s}$$
   此时 GPU 有效利用率仅为 $\frac{160 \times 3.5}{1203.5} \approx 46.5\%$，超过一半时间消耗在主机端控制面开销上。

2. **CUDA Graphs 批量提交延迟与加速比**：
   图实例只需一次性提交至 GPU 硬件队列，彻底消除了逐核 CPU 往返：
   $$T_{\text{graph}} = T_{\text{graph\_launch}} + N \cdot t_{\text{gpu}} + (N - 1) \cdot t_{\text{gap}} = 12 + 160 \times 3.5 + 159 \times 0.6 = 667.4\,\mu\text{s}$$
   相对普通 Stream 的端到端加速比为：
   $$S_{\text{graph}} = \frac{1203.5}{667.4} \approx 1.80\times$$
   （读者可在 [4.2 CUDA Graphs](./04-02-cuda-graphs/) 中使用内置的 `Streams vs Graphs` 交互计算器自由调节 $N$、$t_{\text{gpu}}$、$t_{\text{cpu}}$ 观察拐点变化。）

3. **结合 PDL（Programmatic Dependent Launch）的核间重叠收益**：
   在传统依赖边下，Secondary Kernel 必须等待 Primary Kernel 全部 CTA 彻底退出后才能启动；启用 PDL（[4.5 程序化依赖启动](./04-05-programmatic-dependent-launch/)）后，Primary Kernel 完成核心写回即调用 `cudaTriggerProgrammaticLaunchCompletion()`，允许 Secondary Kernel 提前发射并执行不依赖前驱数据的 Prologue，在真正读取前驱结果前调用 `cudaGridDependencySynchronize()` 完成精准硬件同步。
   每条相邻依赖边可重叠隐藏约 $\Delta t \approx \min(t_{\text{epi}}, t_{\text{pro}}) = 0.7\,\mu\text{s}$ 的尾/头执行及部分核间切换间隙：
   $$\Delta T_{\text{PDL}} \approx (N - 1) \cdot 0.7\,\mu\text{s} = 159 \times 0.7 = 111.3\,\mu\text{s}$$
   端到端延迟进一步压缩至约 $556\,\mu\text{s}$ 附近，相较原始 Stream 方案总加速比突破 $2.1\times$。

{% enddetails %}

{% details 诊断题 3：弱序内存模型下的跨块同步数据竞争诊断与正确修复 %}

**问题场景**：
某工程师试图编写一个单内核内的跨 Block 生产者-消费者同步逻辑（Block 0 写入全局缓冲区 `data[]` 后置位 `flag = 1`，Block 1 轮询等待 `flag == 1` 后读取 `data[]`）：

```cpp
// ❌ 存在严重并发缺陷的错误实现
__global__ void broken_producer_consumer(int* data, volatile int* flag) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        data[0] = 42;
        *flag = 1;
    } else if (blockIdx.x == 1 && threadIdx.x == 0) {
        while (*flag == 0) {}
        int val = data[0]; // 可能读到旧值！且整段代码存在死锁风险！
    }
}
```

请从 **CUDA C++ 内存一致性模型（5.8）** 与 **执行与前向进展模型（5.9）** 两个维度，指出上述代码隐藏的 **三类致命硬件缺陷**，并给出工程上正确的替代方案。

**完整推导与工程解答**：

上述代码至少违反了 CUDA 形式化规范中的三条红线：

1. **缺陷一（内存序重排与非一致 L1 缓存）**：
   CUDA 采用**弱序内存模型（Weak Memory Model）**，且各 SM 的 L1 数据缓存彼此不维护硬件写穿透一致性。`volatile` 仅阻止编译器把内存访问优化进寄存器，**既不生成硬件内存栅栏，也不保证跨 SM 可见性顺序**。SM 0 上对 `data[0] = 42` 与 `*flag = 1` 的写操作在写缓冲与 L2 路由中可能乱序到达；即使 `*flag = 1` 已对 SM 1 可见，SM 1 的 L1 缓存中仍可能命中 `data[0]` 的陈旧副本，导致读出未初始化旧值（Data Race / 未定义行为）。
2. **缺陷二（缺少显式作用域原子同步）**：
   跨 Block 通信跨越不同 SM，必须使用 **`cuda::thread_scope_device`** 作用域的原子操作配对 **`memory_order_release`**（生产者发布写入）与 **`memory_order_acquire`**（消费者获取同步），才能在两个线程之间建立形式化的 *Synchronizes-With* 与 *Happens-Before* 偏序关系（详见 [4.6 细粒度同步](./04-06-fine-grained-synchronization/) 与 [5.8 CUDA C++ 内存模型](./05-08-cuda-cpp-memory-model/)）。
3. **缺陷三（非协同启动下的块间调度死锁）**：
   根据 CUDA 执行模型（[5.9 CUDA C++ 执行模型](./05-09-cuda-cpp-execution-model/)），普通 `<<<grid, block>>>` 启动**不保证所有 Thread Block 同时驻留在 SM 上**。若 GPU 资源被占满，Block 1 先被调度上 SM 进入 `while` 忙等，而 Block 0 被阻塞在硬件等待队列中无法获得 SM 槽位，则系统发生永久死锁！

**正确修复方案（按硬件架构分层选择）**：

- **方案 A（通用架构 · Cooperative Launch + `cuda::atomic`）**：若必须跨任意 Block 实时同步，须使用 `cudaLaunchCooperativeKernel` 确保全 Grid 同时常驻 SM，并使用带 `device` 作用域的 `release/acquire` 原子同步：

```cpp
#include <cuda/atomic>

__global__ void fixed_producer_consumer(
    int* data,
    cuda::atomic<int, cuda::thread_scope_device>* flag)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        data[0] = 42;
        flag->store(1, cuda::memory_order_release); // 保证 data[0] 写入对全设备可见后才置位
    } else if (blockIdx.x == 1 && threadIdx.x == 0) {
        while (flag->load(cuda::memory_order_acquire) == 0) {} // 获取最新 L2 视图
        int val = data[0]; // 形式化保证必读到 42
    }
}
```

- **方案 B（Hopper/Blackwell 推荐 · Thread Block Cluster + DSMEM + `mbarrier`）**：若仅需相邻少量 Block 协同通信，直接通过 `__cluster_dims__(2, 1, 1)` 将 Block 0 与 Block 1 绑定为同一 **Cluster**（硬件保证同驻一个 GPC 且同步并发调度，彻底消除死锁），通过 Distributed Shared Memory（`cluster.map_shared_rank()`）与硬件异步屏障 `cuda::barrier<cuda::thread_scope_cluster>` 完成微秒级片上通信，完全绕过 HBM 与 L2（详见 [3.2 高级内核编程](./03-02-advanced-kernel-programming/) 与 [4.11 异步屏障](./04-11-async-barriers/)）。

{% enddetails %}

---

立即从 [1.1 CUDA 简介（交互精学版）](./01-01-introduction/) 启程，或按照上方角色学习路线直接切入你最关注的架构专题。
