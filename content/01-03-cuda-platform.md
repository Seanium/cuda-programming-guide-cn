NVIDIA CUDA 平台由众多软件组件、硬件模块以及支撑异构系统计算的关键技术共同构成。本章旨在介绍应用开发者必须理解的 CUDA 平台基础概念与核心组成。与《编程模型》一章类似，本章内容不局限于任何特定编程语言，而是适用于所有基于 CUDA 平台的技术与软件栈。

## 1.3.1 计算能力与流多处理器版本（Compute Capability & SM Versions）

每一款 NVIDIA GPU 都拥有一个**计算能力（Compute Capability，简称 CC）**编号，用于标识该 GPU 支持的硬件特性并规定其部分硬件参数规格。完整规格详见附录第 5.1 节，所有 NVIDIA GPU 及其对应计算能力的最新列表维护在官方 *CUDA GPU Compute Capability* 页面中。

计算能力采用 `X.Y` 格式的主版本号与次版本号表示，其中 `X` 为主版本号（major version），`Y` 为次版本号（minor version）。例如，计算能力 `12.0` 的主版本号为 `12`，次版本号为 `0`。计算能力直接对应流多处理器（Streaming Multiprocessor，SM）的版本号：例如，CC `12.0` GPU 内部的 SM 版本号为 `sm_120`。该版本号用于标记编译生成的 GPU 二进制文件。

第 5.1.1 节演示了如何在运行时查询并确定系统中各块 GPU 的计算能力。

## 1.3.2 CUDA Toolkit 与 NVIDIA 驱动

**NVIDIA 驱动（NVIDIA Driver）**可以理解为 GPU 的操作系统。它必须安装在宿主机的操作系统上，是驱动 GPU 执行一切任务（包括显示与图形功能）的必备基础软件组件。NVIDIA 驱动构成了 CUDA 平台的底层基石；除 CUDA 外，它还提供所有其他访问 GPU 的接口（例如 Vulkan 与 Direct3D）。NVIDIA 驱动使用诸如 `r580` 这样的版本号进行标识。

**CUDA Toolkit（CUDA 工具包）**是一套用于编写、构建与分析 GPU 计算软件的库、头文件和工具集合。CUDA Toolkit 是独立于 NVIDIA 驱动的软件产品。

**CUDA 运行时（CUDA Runtime）**是 CUDA Toolkit 提供的一个特殊核心库。CUDA 运行时同时提供了一套 API 以及若干语言扩展，用于处理常见任务，例如分配显存、在 GPU 之间或 GPU 与 CPU 之间拷贝数据，以及启动核函数（kernel）。其中由 CUDA 运行时暴露的编程接口统称为 **CUDA 运行时 API（CUDA Runtime API）**。

关于不同 GPU 架构、NVIDIA 驱动版本与 CUDA Toolkit 版本之间的完整兼容规则，请参阅官方 *CUDA Compatibility* 文档。

### 1.3.2.1 CUDA 运行时 API 与 CUDA 驱动 API

CUDA 运行时 API 构建在一个更底层的接口之上，该底层接口称为 **CUDA 驱动 API（CUDA Driver API）**，由 NVIDIA 驱动直接暴露。本指南主要聚焦于 CUDA 运行时 API；如有需要，开发者也完全可以仅使用驱动 API 实现相同的全部功能。部分高级特性仅通过驱动 API 提供。应用程序可以单独使用其中任一 API，也可以将两者互操作混用（关于运行时 API 与驱动 API 的互操作机制，详见“CUDA 驱动 API”一节）。

- CUDA 运行时 API 完整参考见 *CUDA Runtime API Documentation*。
- CUDA 驱动 API 完整参考见 *CUDA Driver API Documentation*。

<div class="callout" markdown="1">
**平台生态补充：CUDA 兼容性模型、CUDA-X 加速库与性能分析工具链**

为便于结合实际工程理解 CUDA Toolkit 与 NVIDIA 驱动的协作边界，以下对官方 *CUDA Compatibility* 文档及 Toolkit 核心组件作要点汇总：

1. **Toolkit 与驱动兼容性模型**：
   - **向后兼容（Backward Compatibility）**：新版 NVIDIA 驱动向下兼容基于旧版 CUDA Toolkit 编译的应用程序（用户态与内核态驱动 ABI 保持向后稳定）。
   - **次版本兼容（Minor Version Compatibility，MVC）**：在同一 CUDA 主版本号内（如 CUDA 12.x 或 13.x 系列），使用较新次版本 Toolkit 编译的程序，无需升级主机驱动，即可运行在满足最低基准版本的同主版本驱动上。
   - **前向兼容（CUDA Forward Compatibility）**：针对数据中心级 GPU，在企业级长期支持（LTS）旧版内核驱动无法立刻升级时，可通过部署独立的 `cuda-compat` 用户态驱动兼容包，使新版 CUDA Toolkit 构建的容器或应用直接运行在旧内核驱动宿主机上。
2. **CUDA-X 领域加速库生态**：
   - **cuBLAS / cuBLASLt**：面向稠密线性代数与 GEMM 的高度优化库，深度适配 Tensor Core 与低精度格式（FP16/BF16/FP8/FP4）。
   - **cuDNN**：面向深度学习算子（卷积、注意力机制、归一化、激活等）与计算图融合的高性能后端库。
   - **CUTLASS / CuTe**：开源 C++ 模板库，提供模块化的分层分块（Tiling）、Tensor Core 指令封装与 CuTe 布局代数，用于编写定制化融合矩阵与注意力核函数。
   - **CCCL（CUDA Core Compute Libraries）**：整合了 **Thrust**（类似 STL 的高层并行算法）、**CUB**（Warp/Block/Device 级高效并行原语，如归约、前缀和、排序）与 **libcudacxx**（CUDA 异构 C++ 标准库扩展）。
   - **NCCL**：面向多 GPU 与多节点集群的高带宽集合通信库（AllReduce、AllGather、ReduceScatter、AllToAll），自动感知 NVLink、PCIe 与 InfiniBand/RoCE 拓扑。
   - **cuFFT**：高性能一维至三维快速傅里叶变换库（另配套 cuSPARSE、cuSOLVER、cuRAND 等科学计算库）。
3. **性能剖析与正确性调试工具**：
   - **NVIDIA Nsight Systems（`nsys`）**：系统级全链路时间线剖析工具，定位 CPU 线程调度、CUDA API 发射延迟、流并发、主机-设备数据拷贝重叠及 GPU 空闲气泡。
   - **NVIDIA Nsight Compute（`ncu`）**：单核函数微架构级剖析工具，提供 Roofline 算术强度分析、SM 计算/显存吞吐利用率、Warp 停顿原因（Stall Reasons）、Bank 冲突与合并访存效率诊断。
   - **Compute Sanitizer（`compute-sanitizer`）**：GPU 运行时正确性检查套件，内置 `memcheck`（越界与非法访存）、`racecheck`（共享内存数据竞争）、`initcheck`（未初始化显存读取）和 `synccheck`（线程同步原语误用）。
</div>

## 1.3.3 并行线程执行虚拟指令集（PTX）

CUDA 平台中一个极为关键、却常常隐于幕后的层级是**并行线程执行（Parallel Thread Execution，简称 PTX）**虚拟指令集架构（Virtual ISA）。PTX 是面向 NVIDIA GPU 的一种高层汇编语言，它在真实 GPU 硬件的物理指令集架构（ISA）之上提供了一层稳定的抽象。与其他计算平台类似，开发者可以直接使用该汇编语言编写程序，但这通常会为软件开发引入不必要的复杂度与维护难度。

领域特定语言（DSL）以及各类高级语言的编译器可以将 PTX 作为中间表示（Intermediate Representation，IR）来生成代码，随后借助 NVIDIA 提供的离线编译工具或即时编译（JIT）工具生成可执行的 GPU 二进制代码。这一机制使 CUDA 平台能够支持除 NVIDIA 官方工具链（如 NVIDIA CUDA 编译器 `nvcc`）之外的多种编程语言与编译器生态。

由于 GPU 的硬件能力随代际不断演进和扩展，PTX 虚拟 ISA 规范也采用版本化管理。与 SM 版本号一样，PTX 版本直接对应某个计算能力。例如，完整支持计算能力 `8.0` 所有特性的 PTX 虚拟架构称为 `compute_80`。

关于 PTX 的完整规范详见官方 *PTX ISA* 文档。

## 1.3.4 Cubin 与 Fatbin 二进制容器

CUDA 应用程序和加速库通常使用高级语言（如 C++）编写。高级语言源码先被编译为 PTX，随后 PTX 再被编译为面向特定物理 GPU 的真实机器码二进制文件，称为 **CUDA 二进制（CUDA binary）**，简称 **cubin**。每一个 cubin 都采用针对特定 SM 版本（例如 `sm_120`）的专用二进制格式。

使用 GPU 计算的可执行文件和库二进制中同时包含 CPU 代码与 GPU 代码。其中 GPU 代码存放在一个名为 **fatbin** 的容器中。一个 fatbin 可以容纳面向多个不同目标架构的 cubin 以及 PTX 代码。例如，一个应用程序在构建时可以嵌入多种不同 GPU 架构（即不同 SM 版本）的二进制代码；当应用程序运行时，系统会将其 GPU 代码加载到当前物理 GPU 上，并自动从 fatbin 中挑选最适配该 GPU 的二进制版本执行。

![图 10：可执行文件或库二进制包含 CPU 二进制代码与存放 GPU 代码的 fatbin 容器。fatbin 可同时封装多个 SM 版本的 cubin（如 SM_80、SM_86、SM_100）以及用于面向未来目标架构进行 JIT 编译的 PTX 虚拟 ISA 代码（如 COMPUTE_120 PTX）。](/assets/images/fatbin.png)

fatbin 还可以包含一个或多个版本的 PTX GPU 代码，其用途详见下文“PTX 兼容性”一节。图 10 展示了一个可执行文件或库二进制的典型结构示例：其中既包含多个 SM 版本的 cubin 代码，也包含一份 PTX 代码。

### 1.3.4.1 二进制兼容性（Binary Compatibility）

NVIDIA GPU 在特定条件下提供二进制兼容性保证。具体而言：**在同一计算能力主版本号内部，只要目标 GPU 的次版本号大于或等于 cubin 编译时指定的次版本号，该 GPU 即可加载并执行该 cubin。** 例如，如果应用程序中包含面向计算能力 `8.6` 编译的 cubin，则该 cubin 可以在计算能力 `8.6` 或 `8.9` 的 GPU 上直接加载并运行；但它无法在计算能力 `8.0` 的 GPU 上加载，因为该 GPU 的次版本号 `0` 低于代码目标次版本号 `6`。

NVIDIA GPU **不保证跨主版本号的二进制兼容性**。也就是说，面向计算能力 `8.6` 编译的 cubin 无法加载到计算能力 `9.0` 的 GPU 上运行。

在讨论 GPU 二进制代码时，通常用类似 `sm_86` 这样的代号来指代其版本，它等价于“面向计算能力 `8.6` 构建的二进制文件”。这种简写之所以被广泛采用，是因为它正是开发者向 NVIDIA CUDA 编译器 `nvcc` 指定二进制构建目标的写法。

<div class="callout" markdown="1">
**注意（Note）**

二进制兼容性承诺**仅适用于**由 NVIDIA 官方工具（如 `nvcc`）生成的二进制文件。NVIDIA 不支持手动编辑或自行生成针对 NVIDIA GPU 的机器码二进制文件；一旦对二进制文件进行任何形式的修改，上述兼容性承诺即刻失效。
</div>

### 1.3.4.2 PTX 兼容性（PTX Compatibility）

如“Cubin 与 Fatbin”一节所述，可执行文件中既可以以二进制（cubin）形式、也可以以 PTX 形式存储 GPU 代码。当应用程序在 fatbin 中保留了 PTX 版本的 GPU 代码时，该 PTX 可以在应用程序运行时通过**即时编译（JIT）**转换为**任何计算能力等于或高于该 PTX 版本的目标 GPU** 的机器码。例如，若应用程序包含针对 `compute_80` 生成的 PTX 代码，则该 PTX 可在运行时被 JIT 编译为后续架构（如 `sm_120`）的本地机器码。这一机制实现了面向未来 GPU 架构的前向兼容，无需重新编译应用程序或库。

### 1.3.4.3 即时编译（Just-in-Time Compilation，JIT）

应用程序在运行时加载的 PTX 代码会由设备驱动编译为物理 GPU 二进制代码，这一过程称为**即时编译（JIT compilation）**。即时编译会增加应用程序的加载耗时，但它使程序能够自动受益于每一次新版设备驱动所引入的编译器优化改进，同时也允许已有二进制程序运行在编译时尚未问世的新一代 GPU 上。

当设备驱动为某个应用程序完成 PTX 即时编译后，会自动将生成的二进制代码缓存一份副本，以避免后续再次启动同一应用时重复编译。该缓存称为**计算缓存（Compute Cache）**。当设备驱动升级时，计算缓存会自动失效，从而确保应用程序能够充分利用新驱动内置 JIT 编译器带来的性能改进。

相较于早期版本的 CUDA，运行时触发 PTX JIT 编译的时机与方式已经大幅放宽，开发者可以更灵活地控制何时、以及是否对部分或全部核函数执行 JIT 编译。关于可用选项与控制方式，详见“延迟加载（Lazy Loading）”一节；此外还存在若干用于调控 JIT 行为的环境变量，详见“CUDA 环境变量”一节。

除使用 `nvcc` 离线编译 CUDA C++ 设备代码外，开发者还可以使用 **NVRTC** 在运行时将 CUDA C++ 设备源码直接编译为 PTX。NVRTC 是面向 CUDA C++ 的运行时编译库，更多详情请参阅 *NVRTC User Guide*。

### 1.3.4.4 二进制最终化（Binary Finalization）

自**计算能力 `10.0`** 起，同一架构家族内部的二进制兼容性改为由 NVIDIA 驱动以软件方式进行管理。面向 CC `10.0` 及后续架构生成的 cubin 采用了一种扩展的二进制表示格式，以支持同家族内的二进制兼容。针对某一特定目标架构生成（完成最终化，finalized）的二进制文件，既可以直接在该目标架构上原生运行，也可以在运行时被重新最终化（re-finalized）以适配任何保证具备二进制兼容性的同家族 GPU。计算能力 `9.x` 及更早架构的 cubin 不支持运行时重新最终化。

当一个为某一目标架构生成的 CC `10.0` 及以上 cubin 被加载到同一 GPU 家族中另一款兼容架构上时，驱动会执行即时最终化（just-in-time finalization），将该 cubin 绑定至当前目标 GPU 的物理架构。这一过程称为**异目标最终化（off-target finalization）**。

异目标最终化支撑了**异目标执行（off-target execution）**——即面向某一架构最终化的 cubin 能够在同一 GPU 家族的另一款兼容架构上运行。相对地，当 cubin 被加载到其构建时指定的同一架构上运行时，称为**同目标执行（on-target execution）**；同目标执行无需额外的最终化步骤。

用于异目标执行的即时最终化不应与 PTX 即时编译（PTX JIT compilation）相混淆：
- **PTX JIT 编译**：将虚拟指令集 PTX 从头编译为已针对目标架构完成最终化的 GPU 机器码二进制。
- **cubin 异目标最终化**：对已有的 cubin 二进制进行重新最终化，使其适配另一款同家族兼容架构。

异目标最终化的开销显著低于 PTX JIT 编译，但与同目标原生执行相比，它仍可能增加模块的加载耗时。

异目标最终化的具体开销取决于待最终化的代码规模、模块加载期间可用的宿主机 CPU 资源，以及源架构与目标架构之间的关系。加载大型模块或大量模块的应用程序在发生异目标最终化时，可能会观察到启动时间变长。

与 PTX JIT 编译类似，NVIDIA 驱动可以缓存 cubin 异目标最终化的结果，以避免后续重复启动应用时再次执行最终化工作。该缓存由第 5.2.2 节所述的同一组 CUDA 缓存环境变量进行控制。

#### 1.3.4.4.1 延迟函数最终化（Lazy Function Finalization，LFF）

在进行异目标最终化时，**延迟函数最终化（Lazy Function Finalization，简称 LFF）**默认处于启用状态。启用 LFF 后，驱动不会在模块加载阶段一次性最终化整个 cubin，而是推迟到某个核函数实际被启动时，才对该核函数及其可能调用的设备函数执行最终化。

当应用程序加载了一个体积庞大的模块、但实际仅调用其中一小部分核函数时，LFF 可以显著缩短模块加载时间。例如，应用程序链接了一个大型加速库，却只启动了库中的少数几个核函数。

反之，当应用程序几乎会用到模块中的所有函数时，LFF 可能并无收益。**急切最终化（Eager Finalization）**可以利用多个宿主机 CPU 线程并行处理，并且其最终化结果可以写入计算缓存；而在 LFF 激活状态下，**并行最终化与结果缓存均被禁用**。如需对比 LFF 与多线程急切最终化的性能表现，可设置如下环境变量：

```bash
CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION=1
CUDA_BINARY_LOADER_THREAD_COUNT=<N>
```

在 CUDA 驱动 API 中，用于设置二进制加载器线程数的等价选项为 `CU_JIT_BINARY_LOADER_THREAD_COUNT`。更多调控开关请参阅“CUDA 环境变量”一节。
