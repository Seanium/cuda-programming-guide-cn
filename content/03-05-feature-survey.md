本编程指南的前三部分已经从概念和基础代码示例两个层面系统介绍了 CUDA 与 GPU 编程的核心基础知识。本指南 [第 4 部分](../04-01-unified-memory/) 中介绍各项具体 CUDA 特性的章节，均默认读者已经掌握前三部分所涵盖的基础概念。

CUDA 提供了丰富多样的特性，分别针对不同类型的问题场景；并非每一项特性都适用于所有用例。本章旨在逐一介绍这些特性，阐明它们的设计目标及其所致力于解决的问题。各项特性按其旨在解决的问题类别进行了粗略归类，而部分特性（例如 CUDA Graphs）则可能同时归属于多个类别。

本指南的第 4 部分将对这些 CUDA 特性展开更为完整的深入阐述。

## 3.5.1 提升内核性能（Improving Kernel Performance）

本节概述的所有特性均旨在帮助内核开发者充分压榨硬件潜能，最大化内核（Kernel）的执行性能。

### 3.5.1.1 异步屏障（Asynchronous Barriers）

异步屏障已在 [第 3.2.4.2 节](../03-02-advanced-kernel-programming/) 中引入，用于对线程间的同步过程提供更加精细的控制。异步屏障将屏障的**到达（Arrival）**与**等待（Wait）**两个阶段解耦，使应用程序能够在等待其他线程到达屏障的同时，并发执行不依赖于该屏障的独立计算任务。异步屏障可针对不同的线程作用域（Thread Scope）进行指定。关于异步屏障的完整细节，请参见 [第 4.11 节：异步屏障](../04-11-async-barriers/)。

### 3.5.1.2 异步数据拷贝与张量内存加速器（Asynchronous Data Copies and the Tensor Memory Accelerator, TMA）

在 CUDA 内核代码的语境下，异步数据拷贝指的是在继续执行计算任务的同时，在共享内存（Shared Memory）与 GPU 显存（DRAM）之间搬运数据的能力。注意不要将其与 CPU 和 GPU 之间的异步内存拷贝相混淆。该特性底层依赖于异步屏障机制。关于异步数据拷贝及 TMA 的详细用法，请参见 [第 4.13 节：异步数据拷贝与 TMA](../04-13-async-copies/)。

### 3.5.1.3 流水线（Pipelines）

流水线是一种用于对工作任务进行分阶段编排（Staging）、并协调多缓冲区生产者–消费者（Multi-Buffer Producer–Consumer）模式的机制，通常用于将计算过程与异步数据拷贝相互重叠。关于在 CUDA 中使用流水线的详细说明与代码示例，请参见 [第 4.12 节：异步流水线](../04-12-pipelines/)。

### 3.5.1.4 基于 Cluster Launch Control 的工作窃取（Work Stealing with Cluster Launch Control）

工作窃取（Work Stealing）是一种在不均衡负载（Uneven Workloads）下维持硬件利用率的技术：已经完成自身任务的执行单元可以从其他执行单元处“窃取”尚未处理的任务。**集群启动控制（Cluster Launch Control，CLC）** 是计算能力 10.0（Blackwell）架构引入的一项特性，它赋予内核直接控制“在途（In-Flight）”线程块调度的能力，使其能够实时适应不均衡的工作负载。一个线程块可以取消另一个尚未开始执行的线程块或线程块集群（Cluster）的启动，认领其索引，并立即开始执行窃取而来的工作任务。这种工作窃取流程能够在数据分布不规则或运行时耗时波动的情况下保持 SM 持续繁忙并削减空闲时间——无需仅依赖硬件调度器即可实现更细粒度的动态负载均衡。

关于该特性的具体使用方法，请参见 [第 4.14 节：基于 Cluster Launch Control 的硬件工作窃取](../04-14-cluster-launch-control/)。

## 3.5.2 降低延迟（Improving Latencies）

本节概述的各项特性具有一个共同主题：均致力于降低某一类延迟，尽管不同特性所针对的延迟类型各不相同。总体而言，这些特性聚焦于内核启动（Kernel Launch）层级或更高层级的延迟，内核内部的 GPU 访存延迟不在本节讨论范围之内。

### 3.5.2.1 Green Contexts（绿色上下文 / 执行上下文）

Green Contexts（亦称*执行上下文*，Execution Contexts）是一项允许程序创建仅在 GPU 的部分 SM 子集上执行任务的 CUDA 上下文的特性。在默认情况下，一次内核启动所包含的线程块会被分派到 GPU 内任意能够满足该内核资源需求的 SM 上执行。影响哪些 SM 可以执行某个线程块的因素有很多，包括但不限于：共享内存用量、寄存器用量、线程块集群（Cluster）的使用情况以及线程块内的总线程数。

执行上下文允许将内核启动到一个专门创建的上下文中，从而进一步限定可用于执行该内核的 SM 数量。尤为关键的是，当程序创建了一个占用某组 SM 的 Green Context 后，GPU 上的其他上下文将不会把线程块调度到已分配给该 Green Context 的 SM 上——这同样包括 CUDA 运行时默认使用的主上下文（Primary Context）。借此机制，可以将特定 SM 预留给高优先级或对延迟敏感的工作负载。

关于 Green Contexts 的完整使用细节，请参见 [第 4.7 节：Green Contexts](../04-07-green-contexts/)。

### 3.5.2.2 局部性域（Locality Domains）

局部性域（Locality Domain）是指 GPU 显存与 SM 的一个局部子集。在拥有多个局部性域的 GPU 上，将内存分配在特定的局部性域内，随后在仅包含同一局部性域内 SM 的 Green Context 中执行访问该内存的内核，往往能带来显著的性能收益。

局部性域是一项纯粹的性能优化特性：未对内存或计算进行局部化绑定的 CUDA 代码仍能保证正确执行。

[第 1.2.3.2 节](../01-02-programming-model/) 介绍了局部性域背后的基本概念；关于如何查询 GPU 具备多少个局部性域、如何将内存分配至指定局部性域，以及如何创建仅包含该同一局部性域内 SM 的 Green Context，请参见 [第 4.8 节：局部性域](../04-08-locality-domains/)。

### 3.5.2.3 流有序内存分配（Stream-Ordered Memory Allocation）

流有序内存分配器（Stream-Ordered Memory Allocator）允许程序将 GPU 内存的分配与释放操作编排到 CUDA 流（Stream）的异步执行序列中。与立即同步执行的 `cudaMalloc` 和 `cudaFree` 不同，`cudaMallocAsync` 与 `cudaFreeAsync` 会将内存分配或释放操作插入到指定的 CUDA 流中按流顺序异步执行。关于这组 API 的全部细节，请参见 [第 4.3 节：流有序内存分配器](../04-03-stream-ordered-memory-allocation/)。

### 3.5.2.4 CUDA Graphs

CUDA Graphs 允许应用程序预先完整描述一系列 CUDA 操作（如内核启动、内存拷贝等）及其彼此间的依赖关系，从而使整个操作序列能够在 GPU 上高效执行。尽管使用 CUDA 流也可以实现类似行为——事实上，创建图的一种方式正是*流捕获*（Stream Capture），它可将流上提交的操作记录为一张 CUDA Graph——但开发者也可以直接通过 CUDA Graphs API 显式构建计算图。

图一旦创建完成，即可实例化（Instantiate）并重复执行多次，非常适合描述需要反复执行的工作负载。CUDA Graphs 的性能优势体现在两个方面：一是大幅降低由 CPU 逐次触发 CUDA 操作带来的启动开销，二是由于整个工作负载已提前完整定义，运行时得以实施流式逐次提交无法进行的全局优化。

关于 CUDA Graphs 的说明与用法示例，请参见 [第 4.2 节：CUDA Graphs](../04-02-cuda-graphs/)。

### 3.5.2.5 程序化依赖启动（Programmatic Dependent Launch）

程序化依赖启动（Programmatic Dependent Launch，PDL）是一项允许存在依赖关系的下游内核（Dependent Kernel，即依赖前驱内核输出的内核）在其所依赖的主内核（Primary Kernel）尚未完全结束前就提前启动执行的 CUDA 特性。下游内核可以先执行初始化准备代码及与前驱结果无关的工作，直到真正需要读取主内核产出的数据时再在此处阻塞等待。主内核可在下游内核所需数据就绪时主动发出信号，放行下游内核继续执行。这一机制使得相邻内核之间能够实现部分重叠执行，在保持高 GPU 利用率的同时压缩关键数据路径上的端到端延迟。详见 [第 4.5 节：程序化依赖启动与同步](../04-05-programmatic-dependent-launch/)。

### 3.5.2.6 细粒度同步（Fine-Grained Synchronization）

细粒度同步允许消费者内核（Consumer Kernel）通过检查数据本身是否仍为某个生产者永远不会写入的**哨兵值（Sentinel Value）**，来判断生产者内核（Producer Kernel）的数据是否已经就绪。在计算能力 10.7 的设备上，从全局内存到共享内存的批量异步拷贝（Bulk-Asynchronous Copy）可以在搬运数据的同时顺带执行哨兵检测。拷贝指令会通过一个以 `layout::v1` 格式初始化的共享内存屏障汇报检测结果：仅当未检测到哨兵值时，该屏障的条件阶段（Conditional Phase）才会完成。详见 [第 4.6 节：细粒度同步](../04-06-fine-grained-synchronization/)，其中阐述了该同步协议及其基于 TMA 数据有效性报告（TMA Data Validity Reporting）的具体实现。

承载数据的缓冲区会预先填充哨兵值；一旦其中某部分数据不再持有哨兵值，即意味着该部分数据已经就绪。因此，每个消费者线程块只要其所需的输入数据写入完成，便可立即使用这些输入，既无需额外的标志位（Flag），也不必等待整个生产者网格（Producer Grid）全部执行完毕。作为代价，缓冲区在每次使用前都必须重新以哨兵值初始化，且生产者必须遵循少量特定规则。该特性的性能收益取决于两个内核能够同时运行——例如结合程序化依赖启动（PDL）一起使用。当与 PDL 配合使用时，消费者内核仍需调用 `cudaGridDependencySynchronize()`，但可以将该调用推迟到已消费完其输入数据之后再执行。

### 3.5.2.7 延迟加载（Lazy Loading）

延迟加载（Lazy Loading）用于控制即时（JIT）编译器在应用程序启动阶段的行为。对于包含大量需要将 PTX 即时编译为 cubin 的内核的应用程序，如果在启动阶段一次性 JIT 编译所有内核，可能会导致极长的启动耗时。CUDA 的默认行为是按需延迟编译：仅当某个模块实际被使用时才会对其进行编译加载。这一行为可通过环境变量进行调整，详见 [第 4.9 节：内核延迟加载](../04-09-lazy-loading/)。

## 3.5.3 功能扩展特性（Functionality Features）

本节介绍的特性具有一个共同点：它们旨在为 CUDA 程序提供额外的功能扩展与系统级能力。

### 3.5.3.1 扩展 GPU 内存（Extended GPU Memory）

扩展 GPU 内存（Extended GPU Memory，EGM）是一项面向 NVLink-C2C 互联系统的特性，使 GPU 能够直接高效访问整个系统内的全部内存。关于 EGM 的详细介绍，请参见 [第 4.20 节：扩展 GPU 内存](../04-20-extended-gpu-memory/)。

### 3.5.3.2 动态并行（Dynamic Parallelism）

CUDA 应用程序最常见的模式是从运行在 CPU 上的代码启动内核；但实际上，也可以直接从正在 GPU 上运行的内核内部发起新的内核调用。这一特性称为 CUDA 动态并行（CUDA Dynamic Parallelism）。关于如何在 GPU 设备端代码中创建并启动新内核的详细内容，请参见 [第 4.21 节：CUDA 动态并行](../04-21-dynamic-parallelism/)。

## 3.5.4 CUDA 互操作性（CUDA Interoperability）

### 3.5.4.1 CUDA 与其他 API 的互操作（CUDA Interoperability with Other APIs）

除了 CUDA 之外，还有其他在 GPU 上执行代码的编程接口。GPU 最初是为加速计算机图形学而构建的，这一领域拥有 Direct3D、Vulkan 等专用 API。应用程序可能希望在进行 CUDA 通用计算的同时，借助某一图形 API 完成 3D 渲染。CUDA 提供了在 CUDA 上下文与 3D 图形 API 所用 GPU 上下文之间直接交换片上显存数据的机制。例如，应用程序可以使用 CUDA 执行物理仿真，再利用 3D API 对仿真结果进行实时可视化；这是通过使部分缓冲区对 CUDA 和图形 API 同时可读和/或可写来实现的。

支持与图形 API 共享缓冲区的这套底层机制，同样被用于与通信子系统共享缓冲区，从而在多节点集群环境中实现高速、直接的 GPU 到 GPU 通信。

关于 CUDA 如何与其他 GPU API 互操作以及如何在二者之间共享数据，请参见 [第 4.22 节：CUDA 与图形 API 互操作](../04-22-graphics-interop/)，其中提供了面向多种不同 API 的具体示例。

### 3.5.4.2 进程间通信（Interprocess Communication）

对于超大规模计算任务，通常需要协同使用多块 GPU，以汇集更大的显存容量与更强的计算资源共同求解问题。在单个系统（在集群计算术语中称为*节点*，Node）内部，可以在同一个主机进程中管理多块 GPU，相关内容已于 [第 3.4 节：多 GPU 系统编程](../03-04-multi-gpu-systems/) 中介绍。

在单台计算机或多台计算机上运行多个独立主机进程同样非常常见。当多个进程协同工作时，进程间的数据交换与协调称为**进程间通信（Interprocess Communication，IPC）**。CUDA 进程间通信（CUDA IPC）提供了在不同进程之间共享 GPU 显存缓冲区的机制。关于如何使用 CUDA IPC 在不同主机进程间实现协同与通信的详细说明及示例，请参见 [第 4.17 节：进程间通信](../04-17-inter-process-communication/)。

## 3.5.5 细粒度底层控制（Fine-Grained Control）

### 3.5.5.1 虚拟内存管理（Virtual Memory Management）

如 [第 2.6.1 节](../02-06-understanding-memory/) 所述，系统中的所有 GPU 与 CPU 内存共享同一个统一虚拟地址空间（Unified Virtual Address Space）。大多数应用程序直接使用 CUDA 提供的默认内存管理机制即可，无需更改其行为。然而，对于有特殊底层控制需求的开发者，CUDA Driver API 提供了针对该虚拟内存空间布局的高级细粒度控制能力。该特性尤其适用于精细控制单机多 GPU 以及跨多机系统间共享缓冲区的内存映射与访问行为。

关于 CUDA Driver API 提供的虚拟内存控制机制、其底层工作原理以及适用场景，请参见 [第 4.18 节：低级虚拟内存管理](../04-18-virtual-memory-management/)。

### 3.5.5.2 计算织物传输（Compute Fabric Transport）

[第 4.19 节：计算织物传输](../04-19-compute-fabric-transport/) 介绍了一种面向 NVLink 织物（NVLink Fabric）上由 GPU 主动发起数据搬运的**资源中心化（Resource-Centric）**模型。在该模型中，远端对等节点（Peer）通过**逻辑端点 ID（Logical Endpoint ID）与偏移量（Offset）**进行寻址，而非依赖映射后的虚拟内存地址。该特性主要面向底层通信原语的库开发者；对于普通应用程序，只要 **NCCL Device API** 或 **NVSHMEM** 符合其通信模式，均应优先选用这些高层通信库。

### 3.5.5.3 驱动入口点访问（Driver Entry Point Access）

驱动入口点访问（Driver Entry Point Access）是指自 CUDA 11.3 起支持的一项能力：允许程序在运行时动态获取 CUDA Driver API 与 CUDA Runtime API 的函数指针。它还支持开发者检索特定变体（Variants）的驱动函数指针，并访问当前所安装驱动程序中所包含的、比编译所用 CUDA Toolkit 更新版本新增的驱动函数。详见 [第 4.23 节：驱动入口点访问](../04-23-driver-entry-point-access/)。

### 3.5.5.4 错误日志管理（Error Log Management）

错误日志管理（Error Log Management）提供了一套用于处理和记录 CUDA API 错误信息的实用工具。仅需设置单个环境变量 `CUDA_LOG_FILE`，即可将 CUDA 错误直接捕获并输出至 `stderr`、`stdout` 或指定文件。错误日志管理还支持应用程序注册回调函数（Callback），在 CUDA 遇到错误时自动触发。更多细节请参见 [第 4.10 节：错误日志管理](../04-10-error-log-management/)。

<div class="callout" markdown="1">

**译注：Part 4 其余 4 项核心特性补充索引**

除上述 3.5 节正文逐一列举的 19 项特性外，本指南第 4 部分还包含以下 4 个独立专题章节（已在前三部分初步铺垫或与上述特性深度耦合），共同构成完整的 23 项 CUDA 核心特性：

- [第 4.1 节：Unified Memory 深度解析](../04-01-unified-memory/) — 统一内存的按需页迁移、访问提示（`cudaMemAdvise`）与异步预取机制。
- [第 4.4 节：协作线程组（Cooperative Groups）](../04-04-cooperative-groups/) — 显式线程分组对象、跨 Warp/Block/Cluster/Grid 的可组合同步与集合原语。
- [第 4.15 节：L2 缓存持久化控制（L2 Cache Control）](../04-15-l2-cache-control/) — 通过 `cudaAccessPolicyWindow` 区分持久化（Persisting）与流式（Streaming）访存，保护热点数据驻留片上 L2 缓存。
- [第 4.16 节：内存同步域（Memory Synchronization Domains）](../04-16-memory-sync-domains/) — 将并发任务的内存栅栏（Fence）隔离至独立同步域，消除多流/多任务间的 Fence 相互阻塞干扰。

</div>
