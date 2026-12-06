本节介绍图形处理器（GPU）从专用 3D 渲染硬件演进为通用高吞吐量并行计算平台的发展历程，阐述 GPU 相对于 CPU 与 FPGA 等计算设备在吞吐量、内存带宽与可编程性方面的核心优势，并概述开发者快速利用 GPU 算力的多种软件生态途径。

## 1.1.1 图形处理器（The Graphics Processing Unit）

*图形处理器*（Graphics Processing Unit，GPU）诞生之初是一种面向 3D 图形的专用处理器，最初以固定功能硬件（Fixed-Function Hardware）的形式出现，用于加速实时 3D 渲染中的并行操作。随着多代架构的持续演进，GPU 的可编程性不断增强。到 2003 年，图形管线中的部分阶段已经实现完全可编程，能够针对 3D 场景或图像中的每个组成元素并行运行自定义代码。

2006 年，NVIDIA 推出了*计算统一设备架构*（Compute Unified Device Architecture，CUDA），使任意计算工作负载都可以脱离图形 API，直接调用 GPU 的高吞吐量计算能力。

自此以来，CUDA 与 GPU 计算已被广泛应用于几乎所有类型的计算负载加速，涵盖流体力学、能量输运等科学计算仿真，以及数据库、数据分析等企业级业务应用。此外，GPU 强大的算力与可编程性已成为众多新型算法与技术突破的基石，覆盖从图像分类到扩散模型（Diffusion）与大语言模型（Large Language Models）等生成式人工智能（Generative AI）前沿领域。

## 1.1.2 使用 GPU 的优势（The Benefits of Using GPUs）

在相近的价格与功耗包络（Price and Power Envelope）下，GPU 能够提供远高于 CPU 的指令吞吐量（Instruction Throughput）与内存带宽（Memory Bandwidth）。大量应用程序借助这些硬件特性，在 GPU 上的运行速度显著快于在 CPU 上的执行速度（参见 NVIDIA GPU Applications 案例目录）。其他计算设备（例如 FPGA）同样具备很高的能效比，但在编程灵活性方面远不如 GPU。

GPU 与 CPU 在设计目标上存在根本差异。CPU 的设计目标是以尽可能快的速度执行单个串行操作序列（称为*线程*，Thread），并可同时并行执行数十个此类线程；而 GPU 的设计目标则是高效并行执行数千个线程，通过牺牲部分单线程执行性能来换取高得多的总吞吐量（Total Throughput）。

GPU 专为高度并行计算而优化，将更多晶体管分配给数据处理单元（Data Processing Units）；相比之下，CPU 则将更多晶体管分配给数据缓存（Data Caching）与流控制（Flow Control）逻辑。图 1 展示了 CPU 与 GPU 芯片资源分配的典型示例。

![图 1：GPU 将更多晶体管分配给数据处理（The GPU Devotes More Transistors to Data Processing）](/assets/images/gpu-devotes-more-transistors-to-data-processing.png)

## 1.1.3 快速入门途径（Getting Started Quickly）

利用 GPU 提供的强大算力有多种途径。本指南重点介绍如何使用 C++ 等高级编程语言面向 CUDA GPU 平台进行开发。不过，在实际应用中，开发者也有许多无需直接编写底层 GPU 代码即可利用 GPU 加速的方式。

覆盖各类计算领域的专用算法与例程库正在持续壮大。当某个算法已经有现成的库实现（尤其是 NVIDIA 官方提供的加速库）时，直接调用这些库通常比从零重新实现兼具更高的开发效率与运行性能。例如 **cuBLAS**、**cuFFT**、**cuDNN** 与 **CUTLASS** 等库，能够让开发者避免重复实现成熟的经典算法。这些库的另一大优势在于它们针对每一代 GPU 架构均进行了深度优化，在开发效率、计算性能与跨代可移植性之间提供了理想平衡。

此外，各类计算框架（尤其是人工智能领域的深度学习框架）也内置了大量 GPU 加速的基础构建模块。其中许多框架正是通过底层调用上述 GPU 加速库来实现高效计算的。

同时，领域特定语言（Domain-Specific Languages，DSLs）——例如 NVIDIA 的 **Warp** 或 OpenAI 的 **Triton**——可以直接编译并在 CUDA 平台上运行。这种方式为开发者提供了比本指南所涵盖的高级编程语言更高抽象层级的 GPU 编程接口。

如需系统学习 GPU 与 CUDA 计算，可访问 **NVIDIA Accelerated Computing Hub**，其中汇集了丰富的学习资料、代码示例与实践教程。
