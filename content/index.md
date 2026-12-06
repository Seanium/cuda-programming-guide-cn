本站点完整收录并系统化重构翻译了 **NVIDIA 官方新版《CUDA Programming Guide》（Modern Edition）** 的全部内容。相较于历史沿用十余年的旧版《CUDA C++ Programming Guide》，NVIDIA 在新版指南中对知识体系进行了彻底重塑：首次将 **SIMT 线程级编程模型** 与新一代 **Tile 块级编程模型（CUDA Tile）** 并列纳入核心主干，同步覆盖 **CUDA C++** 与 **CUDA Python** 双语言生态，并将 **Ampere（`sm_80`）→ Hopper（`sm_90`）→ Blackwell（`sm_100` / `sm_120`）** 的前沿硬件特性（Thread Block Clusters、Distributed Shared Memory、TMA 异步张量拷贝、Async Barriers、Programmatic Dependent Launch、Green Contexts、Cluster Launch Control、NVLink Compute Fabric 与 Extended GPU Memory）拆解为独立专题。

全书共 **5 大部分、47 篇独立章节**，并提供 **双版本对照阅读**：
- **完整译文版（当前版本）**：逐节忠实完整翻译官方文档的全部正文、架构图、代码清单、公式与规格表，保留零信息损耗的权威技术参考。
- **[交互精学版](./guide/)**：面向工程实战与底层架构掌握，包含五维体系全景图、交互式硬件模拟器（CUDA 内存层级、SM 占用率、Streams vs Graphs 延迟加速比）、公式逐行推导、硬件微架构 ASCII 图解、分角色学习路线及工程诊断自测题。

<div class="callout" markdown="1">

**阅读导航建议**

- 若你是首次系统学习现代 CUDA：建议从 [1.1 CUDA 简介](./01-01-introduction/) 与 [1.2 CUDA 编程模型](./01-02-programming-model/) 顺序切入，随后精读 Part 2 的 SIMT/Tile 内核编写与异步执行机制。
- 若你正在排查生产环境的 GPU 瓶颈或查阅特定硬件特性：可直接通过下方 **47 章完整目录** 跳转到 Part 4 对应特性或 Part 5 技术规格附录，亦可切换至 [交互精学版总览](./guide/) 按工程角色路线学习。

</div>

## 指南核心架构视角

GPU 与 CPU 在芯片级微架构设计目标上存在根本分歧：CPU 将大量晶体管投入大容量多级缓存（L1/L2/L3）、复杂分支预测与乱序执行控制逻辑，以最小化**单线程延迟（Latency）**；GPU 则将绝大多数硅片面积投入算术逻辑单元（ALU / FMA / Tensor Core）与高吞吐寄存器文件，依靠大规模线程级并行（TLP）与硬件零开销上下文切换来隐藏访存延迟，以最大化**系统整体吞吐量（Throughput）**。

![CPU 与 GPU 晶体管资源分配对比：GPU 将绝大多数硅片面积投入数据处理单元以最大化并行吞吐量，CPU 则将更多面积用于缓存与复杂控制流](/assets/images/gpu-devotes-more-transistors-to-data-processing.png)

在 CUDA 异构计算抽象中，应用程序始终从**主机端（Host，CPU + 系统内存）**启动，通过 PCIe 或 NVLink / NVLink-C2C 互连向**设备端（Device，GPU + 高带宽显存 HBM）**调度数据搬运与内核（Kernel）执行。GPU 内部由多个 **GPC（Graphics Processing Cluster）** 构成，每个 GPC 包含一组 **SM（Streaming Multiprocessor）**；每个 SM 内部拥有独立的寄存器文件、可动态切分为 Shared Memory 与 L1 Cache 的片上统一 SRAM，以及各类标量、向量与矩阵计算单元。

![CUDA 编程模型视角下的异构主机与设备系统架构：CPU 经由 PCIe 或 NVLink 连接至由多个 GPC、SM 与设备显存组成的 GPU](/assets/images/gpu-cpu-system-diagram.png)

## 全书五大部分与 47 章完整目录

### Part 1 · CUDA 导论（1.1–1.3）

Part 1 建立跨语言的 CUDA 顶层心智模型，涵盖 GPU 通用并行计算的硬件演进、异构系统执行模型、SIMT 与 Tile 双范式抽象，以及完整的 CUDA 平台软件栈生态。

| 章节 | 标题与直达链接 | 核心内容覆盖 |
| :--- | :--- | :--- |
| **1.1** | [CUDA 简介（Introduction）](./01-01-introduction/) | GPU 从图形管线到通用吞吐量处理器的演进、CPU/GPU 微架构权衡、加速库（cuBLAS/cuDNN/CUTLASS）与 DSL 生态入口 |
| **1.2** | [CUDA 编程模型（Programming Model）](./01-02-programming-model/) | 异构主机/设备模型、SM/GPC 硬件抽象、Grid/Block/Cluster 线程层次、Warp 与 SIMT 分支掩码、Tile 块级抽象与多级内存空间 |
| **1.3** | [CUDA 平台全景（The CUDA Platform）](./01-03-cuda-platform/) | CUDA Driver/Runtime 分层栈、工具链（NVCC/NVRTC/Nsight）、加速数学与通信库（NCCL/NVSHMEM）、C++/Python/Fortran 多语言支持 |

### Part 2 · CUDA 编程基础（2.1–2.7）

Part 2 从零构建可落地的 CUDA 工程开发能力，并行覆盖 C++ 与 Python 两种主流语言接口，系统讲授 SIMT 与 Tile 内核设计模式、异步流并发、统一与系统内存语义，以及 NVCC 编译链的 PTX/SASS 兼容机制。

| 章节 | 标题与直达链接 | 核心内容覆盖 |
| :--- | :--- | :--- |
| **2.1** | [CUDA C++ 编程入门（Intro to CUDA C++）](./02-01-intro-to-cuda-cpp/) | `__global__` 核函数定义、`<<<grid, block>>>` 执行配置、设备内存分配拷贝、`cudaError_t` 错误检查与 Event 精确计时 |
| **2.2** | [CUDA Python 编程入门（Intro to CUDA Python）](./02-02-intro-to-cuda-python/) | `cuda.core` / `cuda-python` 原生绑定、Numba / CuPy GPU 开发、DLPack 与 `__cuda_array_interface__` 零拷贝张量互操作 |
| **2.3** | [编写高性能 SIMT 内核（Writing SIMT Kernels）](./02-03-writing-cuda-kernels/) | 线程坐标映射、Grid-Stride 循环、全局内存 32B/128B 合并访存（Coalescing）、Shared Memory 分块与 Bank 冲突消除、Warp 级 Shuffle/Vote 原语 |
| **2.4** | [编写 Tile 内核（Writing Tile Kernels）](./02-04-writing-tile-kernels/) | NVIDIA 新一代 CUDA Tile 编程抽象：Tensor 分块空间索引、自动硬件内存布局与 Swizzle、编译器自动映射到 Tensor Core 与异步数据通路 |
| **2.5** | [异步执行模型（Asynchronous Execution）](./02-05-asynchronous-execution/) | CUDA Streams 并发队列、Events 跨流同步、Legacy 与 Per-Thread 默认流语义、计算与 H2D/D2H 拷贝流水重叠、主机回调函数 |
| **2.6** | [理解统一内存与系统内存（Unified & System Memory）](./02-06-understanding-memory/) | Unified Memory 统一地址空间、Pinned（页锁定）主机内存、Zero-Copy、HMM/ATS 页表共享及 Grace Hopper 一致性系统内存访问 |
| **2.7** | [NVCC：NVIDIA CUDA 编译器（NVCC）](./02-07-nvcc/) | 主机/设备代码分离编译流水线、虚拟架构（`compute_XX` / PTX）与真实架构（`sm_XX` / SASS）、Fatbin 封装与向前兼容的 JIT 编译机制 |

### Part 3 · 高级 CUDA（3.1–3.5）

Part 3 跨越基础编程边界，深入主机端高级调度与设备属性控制、Hopper/Blackwell 级联集群内核编程、底层 Driver API 掌控、多 GPU 互联拓扑编程，并给出 Part 4 全部高级特性的选型导览。

| 章节 | 标题与直达链接 | 核心内容覆盖 |
| :--- | :--- | :--- |
| **3.1** | [高级主机端 CUDA 编程（Advanced Host Programming）](./03-01-advanced-host-programming/) | 细粒度设备属性与计算能力查询、上下文初始化与生命周期控制、高优先级流调度、并发拷贝引擎与高级内存接口 |
| **3.2** | [高级内核编程（Advanced Kernel Programming）](./03-02-advanced-kernel-programming/) | Thread Block Clusters 与 Distributed Shared Memory（DSMEM）、独立线程调度（ITS）、Warp 矩阵与集合原语、异步数据预取与屏障协同 |
| **3.3** | [CUDA Driver API 底层接口（The CUDA Driver API）](./03-03-driver-api/) | `CUcontext` / `CUmodule` / `CUfunction` 显式管理、NVRTC/PTX 运行时动态加载、主上下文（Primary Context）及与 Runtime API 的互操作规范 |
| **3.4** | [多 GPU 系统编程（Multi-GPU Systems）](./03-04-multi-gpu-systems/) | 多设备枚举与切换、Peer-to-Peer（P2P）显存直访与拷贝、PCIe/NVLink/NVSwitch 拓扑查询、跨卡异步事件同步及与 NCCL 集合通信协同 |
| **3.5** | [CUDA 特性全景导览（A Tour of CUDA Features）](./03-05-feature-survey/) | 面向不同系统瓶颈的系统化选型索引：将 Part 4 的 23 项前沿特性按内存管理、执行调度、硬件同步、互联传输与生态互操作归类映射 |

### Part 4 · CUDA 核心特性（4.1–4.23）

Part 4 是现代 CUDA 系统工程与 Hopper/Blackwell 架构深度优化的核心参考库，涵盖 23 项独立的生产级硬件与运行时特性。

| 章节 | 标题与直达链接 | 核心内容覆盖 |
| :--- | :--- | :--- |
| **4.1** | [Unified Memory 深度解析](./04-01-unified-memory/) | 按需缺页迁移机制、硬件/软件一致性边界、`cudaMemAdvise` 访问提示、`cudaMemPrefetchAsync` 异步预取与多线程抖动规避 |
| **4.2** | [CUDA Graphs：任务图捕获、实例化与设备端启动](./04-02-cuda-graphs/) | 消除主机端核发射开销、显式建图与 Stream Capture、可执行图参数热更新、条件节点（If/While/Switch）及 Device-Side Graph Launch |
| **4.3** | [流有序内存分配器（Stream-Ordered Memory Allocator）](./04-03-stream-ordered-memory-allocation/) | `cudaMallocAsync` / `cudaFreeAsync` 异步分配语义、显存池（`cudaMemPool_t`）生命周期复用、跨流同步依赖与多卡/IPC 显存池共享 |
| **4.4** | [协作线程组（Cooperative Groups）](./04-04-cooperative-groups/) | 可组合显式线程分组对象（Tile/Warp/Block/Cluster/Grid）、避免隐式 Warp 假设的线程安全同步及硬件加速集合原语（Reduce/Scan） |
| **4.5** | [程序化依赖启动与同步（Programmatic Dependent Launch, PDL）](./04-05-programmatic-dependent-launch/) | Hopper/Blackwell 上通过 `cudaTriggerProgrammaticLaunchCompletion` 与 `cudaGridDependencySynchronize` 实现相邻依赖核的 Epilogue/Prologue 重叠 |
| **4.6** | [细粒度同步（Fine-Grained Synchronization）](./04-06-fine-grained-synchronization/) | 原生原子指令与 `cuda::atomic`、C++ 内存序（`relaxed`/`acquire`/`release`/`acq_rel`）及线程作用域（`thread`/`block`/`device`/`system`）无锁算法 |
| **4.7** | [Green Contexts：轻量级 SM 资源分区与延迟隔离](./04-07-green-contexts/) | 基于 `CUdevResource` 对 SM 进行软硬件资源切分、为通信/低延迟推理任务保留专用 SM 切片、消除高优先级任务尾部抖动 |
| **4.8** | [局部性域（Locality Domains）](./04-08-locality-domains/) | 面向多芯片封装（Multi-Die）与 NUMA-like GPU 分区的拓扑感知任务调度，保障计算单元与本地显存控制器/L2 切片的亲和性 |
| **4.9** | [内核延迟加载（Lazy Loading）](./04-09-lazy-loading/) | 按需将设备内核模块加载到 GPU 上下文，显著压缩大型深度学习框架的启动初始化耗时并降低未调用核函数的常驻显存占用 |
| **4.10** | [错误日志管理（Error Log Management）](./04-10-error-log-management/) | CUDA 异步错误日志回调注册机制、生产环境下结构化错误上下文捕获、诊断信息过滤与在线故障定位 |
| **4.11** | [异步屏障（Asynchronous Barriers / `mbarrier`）](./04-11-async-barriers/) | Arrive-Wait 分离式同步、单调翻转的 Phase 状态机、预期到达计数与字节事务计数（Transaction Count），支撑 Hopper 异步生产-消费流水线 |
| **4.12** | [异步流水线（`cuda::pipeline`）](./04-12-pipelines/) | 面向多阶段双缓冲/多缓冲软件流水线的标准 C++ 封装，支持 Thread 与 Block 作用域的 `producer_acquire`/`commit` 与 `consumer_wait`/`release` |
| **4.13** | [异步数据拷贝（`cp.async` 与 TMA Tensor Copy）](./04-13-async-copies/) | 绕过寄存器直达 Shared Memory 的 `cuda::memcpy_async`、Hopper/Blackwell Tensor Memory Accelerator（TMA）1D–5D 多维张量描述符、Swizzle 与 Cluster Multicast |
| **4.14** | [基于 Cluster Launch Control 的硬件工作窃取（CLC）](./04-14-cluster-launch-control/) | Blackwell 硬件支持的未发射 CTA/Cluster 异步取消原语，实现低开销动态负载均衡、非均匀工作集调度与可抢占持久化内核 |
| **4.15** | [L2 缓存持久化控制（L2 Cache Control）](./04-15-l2-cache-control/) | `cudaAccessPolicyWindow` 配置与流级/内核级属性绑定，区分 `cudaAccessPropertyPersisting` 与 `Streaming` 访问模式以保护片上热点数据 |
| **4.16** | [内存同步域（Memory Synchronization Domains）](./04-16-memory-sync-domains/) | Hopper/Blackwell 将不同并发任务的内存栅栏（Fence）隔离至独立同步域，避免全局 Fence 相互阻塞导致的尾延迟放大 |
| **4.17** | [进程间通信（Interprocess Communication, CUDA IPC）](./04-17-inter-process-communication/) | 跨独立 OS 进程导出/打开显存句柄（`cudaIpcMemHandle_t`）与同步事件句柄（`cudaIpcEventHandle_t`），支撑多进程推理引擎零拷贝通信 |
| **4.18** | [低级虚拟内存管理（Virtual Memory Management, VMM）](./04-18-virtual-memory-management/) | 虚拟地址预留（`cuMemAddressReserve`）与物理显存块分配/映射（`cuMemCreate` / `cuMemMap`）解耦，实现零拷贝动态扩容张量与无缝环形缓冲区 |
| **4.19** | [计算织物传输（Compute Fabric Transport / NVLink Fabric）](./04-19-compute-fabric-transport/) | 多节点 NVLink Fabric 句柄（`CU_MEM_HANDLE_TYPE_FABRIC`）、IMEX 域配置与机架级（GB200 NVL72）统一高带宽显存池跨机直访 |
| **4.20** | [扩展 GPU 内存（Extended GPU Memory, EGM）](./04-20-extended-gpu-memory/) | Grace Hopper / Grace Blackwell 架构中通过 NVLink-C2C 与多节点互联直接透明访问全集群主机内存池的编程接口与带宽模型 |
| **4.21** | [CUDA 动态并行（CUDA Dynamic Parallelism, CDP2）](./04-21-dynamic-parallelism/) | 设备端直接启动子网格、CDP2 执行模型下的 Fire-and-Forget 与 Tail Launch 语义、设备端流与递归树/自适应网格算法模式 |
| **4.22** | [CUDA 与图形 API 互操作（Graphics Interoperability）](./04-22-graphics-interop/) | 与 OpenGL、Direct3D 11/12、Vulkan 的外部显存对象（External Memory）及外部信号量（External Semaphore）零拷贝互操作管线 |
| **4.23** | [驱动入口点访问（Driver Entry Point Access）](./04-23-driver-entry-point-access/) | `cudaGetDriverEntryPoint` 动态符号解析、跨版本 Driver/Toolkit ABI 兼容保障及 Per-Thread Default Stream 版本接口选取 |

### Part 5 · 技术附录（5.1–5.9）

Part 5 提供编译器、硬件规格、数值精度与形式化语义的权威查表手册，是内核调优、跨架构移植与正确性证明的最终依据。

| 章节 | 标题与直达链接 | 核心内容覆盖 |
| :--- | :--- | :--- |
| **5.1** | [计算能力全规格表（Compute Capabilities）](./05-01-compute-capabilities/) | 从 Volta/Turing/Ampere/Ada/Hopper 到 Blackwell（`sm_100`/`sm_120`）每 SM 最大 Warp/Block/寄存器/Shared Memory 容量、指令吞吐与架构差异全表 |
| **5.2** | [CUDA 环境变量全手册（CUDA Environment Variables）](./05-02-environment-variables/) | `CUDA_VISIBLE_DEVICES`、`CUDA_DEVICE_MAX_CONNECTIONS`、`CUDA_MODULE_LOADING`、PTX JIT 缓存与调试控制开关完整规范 |
| **5.3** | [C++ 语言标准支持（C++11–23 Language Support）](./05-03-cpp-language-support/) | 主机/设备扩展 Lambda、`constexpr`、`if constexpr`、C++20/23 特性支持边界及设备端标准库（`libcu++`）兼容性说明 |
| **5.4** | [CUDA C/C++ 语言扩展（Language Extensions）](./05-04-cpp-language-extensions/) | 执行空间限定符（`__device__`/`__global__`/`__host__`）、内存限定符（`__shared__`/`__constant__`/`__managed__`）、向量类型、`__launch_bounds__` 与内联 PTX |
| **5.5** | [优化 CUDA 编译时间（Improving CUDA Compilation Time）](./05-05-compile-time/) | 编译火焰图定位瓶颈、`--threads` 并行多架构编译、分离编译（RDC）与 LTO 代价分析、模板膨胀削减与头文件解耦策略 |
| **5.6** | [浮点计算与数学函数（Floating-Point Computation）](./05-06-mathematical-functions/) | IEEE 754 编码与特殊值/次正规数、FMA 单次舍入精度优势、各精度数学函数 ULP 误差上界、快速内置函数（`--use_fast_math`）与 FP16/BF16/FP8/TF32 |
| **5.7** | [设备端可调用 API 与内建原语（Device-Callable APIs）](./05-07-device-callable-apis/) | Warp Vote/Match/Shuffle、位计数与字节置换、内存栅栏（`__threadfence*`）、硬件时钟计数器、设备端 `printf` 与动态堆分配 |
| **5.8** | [CUDA C++ 内存一致性模型（Memory Model）](./05-08-cuda-cpp-memory-model/) | 弱序内存模型（Weak Memory Model）、作用域同步（Scoped Synchronization）、Happens-Before 偏序关系与 Data-Race-Free 形式化契约 |
| **5.9** | [CUDA C++ 执行与前向进展模型（Execution Model）](./05-09-cuda-cpp-execution-model/) | 独立线程调度（Independent Thread Scheduling）、线程前向进展保证（Forward Progress Guarantees）与并发/非并发线程块的调度死锁边界 |

## 架构代际演进与章节映射速查

不同代际 NVIDIA GPU 架构引入了关键的硬件编程能力。下表汇总了从 Ampere 到 Blackwell 的核心架构特性及其在本指南中的精确定位：

| 架构代际 | 代表计算能力 | 关键硬件演进 | 对应指南核心章节 |
| :--- | :--- | :--- | :--- |
| **Ampere / Ada** | `sm_80` / `sm_86` / `sm_89` | `cp.async` 异步全局→共享内存拷贝、硬件异步屏障雏形、L2 持久化缓存窗口、BF16/TF32/FP8 Tensor Core | [4.11](./04-11-async-barriers/)、[4.12](./04-12-pipelines/)、[4.13](./04-13-async-copies/)、[4.15](./04-15-l2-cache-control/)、[5.1](./05-01-compute-capabilities/) |
| **Hopper** | `sm_90` / `sm_90a` | Thread Block Clusters、Distributed Shared Memory、TMA 多维张量异步拷贝与 Multicast、PDL 核间重叠、内存同步域、Grace Hopper 一致性内存与 EGM | [1.2](./01-02-programming-model/)、[3.2](./03-02-advanced-kernel-programming/)、[4.5](./04-05-programmatic-dependent-launch/)、[4.13](./04-13-async-copies/)、[4.16](./04-16-memory-sync-domains/)、[4.20](./04-20-extended-gpu-memory/) |
| **Blackwell** | `sm_100` / `sm_120` | Cluster Launch Control（CLC）硬件工作窃取、增强型 TMA 与 Tensor Memory、机架级 NVLink Compute Fabric（NVL72）、Green Contexts 与局部性域精细调度 | [4.7](./04-07-green-contexts/)、[4.8](./04-08-locality-domains/)、[4.14](./04-14-cluster-launch-control/)、[4.19](./04-19-compute-fabric-transport/)、[5.1](./05-01-compute-capabilities/) |

---

准备就绪后，请点击下方按钮进入 [1.1 CUDA 简介](./01-01-introduction/) 开始系统通读，或切换至 [交互精学版总览](./guide/) 开启带有硬件模拟器与公式推导的深度学习之旅。
