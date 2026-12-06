多 GPU（Multi-GPU）编程使应用程序能够突破单块 GPU 的限制，通过聚合多 GPU 系统所提供的更大总算力、更高总显存容量以及更高总显存带宽，求解更大规模的问题并达到单卡无法企及的性能水平。

CUDA 通过主机端 API、驱动程序基础设施以及底层 GPU 硬件技术为多 GPU 编程提供支持：

- 主机线程的 CUDA 上下文（Context）管理；
- 面向系统中所有处理器的统一内存寻址（Unified Memory Addressing）；
- GPU 之间的点对点（Peer-to-Peer，P2P）大块内存传输；
- GPU 之间的细粒度点对点内存加载/存储（Load/Store）访问；
- 高层抽象与支撑系统软件，例如 CUDA 进程间通信（CUDA IPC）、基于 NCCL 的并行归约（Parallel Reductions），以及结合 NVLink 和/或 GPUDirect RDMA 使用 NVSHMEM、MPI 等 API 进行通信。

在最基础的层面上，多 GPU 编程要求应用程序同时管理多个活跃的 CUDA 上下文，将数据分发至各块 GPU，在各 GPU 上启动内核（Kernel）以完成计算任务，并在 GPU 之间通信或汇总计算结果以供应用程序后续处理。具体实现细节取决于如何最有效地将应用程序的算法、可用并行性及现有代码结构映射到合适的多 GPU 编程模式。最常见的多 GPU 编程模式包括：

- 单个主机线程驱动多块 GPU；
- 多个主机线程，每个线程各自驱动一块 GPU；
- 多个单线程主机进程，每个进程各自驱动一块 GPU；
- 多个多线程主机进程，每个线程各自驱动一块 GPU；
- 基于 NVLink 互联的多节点集群，由跨集群节点多个操作系统实例中运行的线程和进程共同驱动集群内的 GPU。

在上述每一种多设备任务分发模式中，GPU 之间均可通过内存传输与设备显存间的点对点访问进行通信。通过查询并启用点对点 GPU 内存访问，并利用 NVLink 在设备间实现高带宽批量传输与更细粒度的加载/存储操作，可获得高性能、低延迟的 GPU 间通信能力。

CUDA 统一虚拟寻址（Unified Virtual Addressing，UVA）允许同一主机进程内的多块 GPU 以极少的额外步骤完成通信——只需查询并启用高性能点对点内存访问与传输（例如经由 NVLink）即可。

由不同主机进程管理的多块 GPU 之间的通信，则通过进程间通信（Interprocess Communication，IPC）与虚拟内存管理（Virtual Memory Management，VMM）API 实现。关于高层 IPC 概念及节点内 CUDA IPC API 的介绍见“进程间通信（Interprocess Communication）”一节。高级虚拟内存管理（VMM）API 同时支持节点内与多节点 IPC，适用于 Linux 和 Windows 操作系统，并允许以单次内存分配（Per-Allocation）为粒度精确控制内存缓冲区的 IPC 共享，详见“虚拟内存管理（Virtual Memory Management）”一节。

对于位于 NVLink 互联织物（NVLink Fabric）上的 GPU，计算互联织物传输（Compute Fabric Transport）采用了截然不同的思路：它不再像上述方法那样通过已映射的虚拟地址来访问对端显存，而是使用逻辑端点 ID（Logical Endpoint ID）标识一组资源、使用偏移量（Offset）定位该组内的特定资源，并通过显式的异步织物操作（Explicit, Asynchronous Fabric Operations）访问该资源。详见下文“计算互联织物传输”一节。

CUDA 本身提供了在一组 GPU（亦可包含主机）内部实现集合通信操作（Collective Operations）所需的底层 API，但 CUDA 运行时自身并不直接提供高层多 GPU 集合通信 API。多 GPU 集合通信原语由更高抽象层级的 CUDA 通信库（如 NCCL 与 NVSHMEM）提供。

## 3.4.1. 多设备上下文与执行管理

应用程序要使用多块 GPU，首先必须枚举系统中可用的 GPU 设备，根据设备的硬件属性、CPU 亲和性（CPU Affinity）以及与对端设备的互联拓扑选择合适的设备，并为应用程序将要使用的每块设备创建 CUDA 上下文。

### 3.4.1.1. 设备枚举

下面的代码示例展示了如何查询支持 CUDA 的设备数量、遍历每个设备并查询其硬件属性。

```cpp
int deviceCount;
cudaGetDeviceCount(&deviceCount);
int device;
for (device = 0; device < deviceCount; ++device) {
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, device);
    printf("Device %d has compute capability %d.%d.\n",
           device, deviceProp.major, deviceProp.minor);
}
```

### 3.4.1.2. 设备选择

主机线程可以随时调用 `cudaSetDevice()` 来设置其当前操作的设备。后续的设备显存分配与内核启动均会在当前设备上执行；所创建的流（Stream）和事件（Event）也会与当前设置的设备相关联。在主机线程首次调用 `cudaSetDevice()` 之前，当前设备默认为设备 `0`。

下面的代码示例演示了切换当前设备如何影响后续的显存分配和内核执行操作。

```cpp
size_t size = 1024 * sizeof(float);
cudaSetDevice(0);            // Set device 0 as current
float* p0;
cudaMalloc(&p0, size);       // Allocate memory on device 0
MyKernel<<<1000, 128>>>(p0); // Launch kernel on device 0

cudaSetDevice(1);            // Set device 1 as current
float* p1;
cudaMalloc(&p1, size);       // Allocate memory on device 1
MyKernel<<<1000, 128>>>(p1); // Launch kernel on device 1
```

### 3.4.1.3. 多设备下的流、事件与内存拷贝行为

如果将内核启动发射到一个未与当前设备关联的流中，该内核启动将会失败，如下面的代码示例所示。

```cpp
cudaSetDevice(0);               // Set device 0 as current
cudaStream_t s0;
cudaStreamCreate(&s0);          // Create stream s0 on device 0
MyKernel<<<100, 64, 0, s0>>>(); // Launch kernel on device 0 in s0

cudaSetDevice(1);               // Set device 1 as current
cudaStream_t s1;
cudaStreamCreate(&s1);          // Create stream s1 on device 1
MyKernel<<<100, 64, 0, s1>>>(); // Launch kernel on device 1 in s1

// This kernel launch will fail, since stream s0 is not associated to device 1:
MyKernel<<<100, 64, 0, s0>>>(); // Launch kernel on device 1 in s0
```

在多设备环境下，流、事件与内存拷贝遵循以下规则：

- 即使内存拷贝（Memory Copy）被发射到一个未与当前设备关联的流中，该拷贝操作仍会成功执行。
- 如果输入的事件（Event）与输入的流（Stream）关联到不同的设备，`cudaEventRecord()` 调用将会失败。
- 如果输入的两个事件关联到不同的设备，`cudaEventElapsedTime()` 调用将会失败。
- 即使输入的事件关联到与当前设备不同的设备，`cudaEventSynchronize()` 和 `cudaEventQuery()` 仍会成功执行。
- 即使输入的流与输入的事件关联到不同的设备，`cudaStreamWaitEvent()` 仍会成功执行。因此，可以使用 `cudaStreamWaitEvent()` 来实现多块设备之间的同步。
- 每块设备都有各自独立的默认流（Default Stream）；因此，发射到某块设备默认流中的命令，相对于发射到其他任意设备默认流中的命令，可能会乱序执行或并发执行。

## 3.4.2. 多设备点对点传输与内存访问

### 3.4.2.1. 点对点内存传输

CUDA 支持在不同设备之间执行内存传输；当硬件支持点对点内存访问时，CUDA 将自动利用专用拷贝引擎（Copy Engine）与 NVLink 硬件以最大化传输性能。

在支持统一虚拟寻址的场景下，可以直接使用 `cudaMemcpy` 并指定拷贝类型为 `cudaMemcpyDeviceToDevice` 或 `cudaMemcpyDefault`。

否则，必须使用 `cudaMemcpyPeer()`、`cudaMemcpyPeerAsync()`、`cudaMemcpy3DPeer()` 或 `cudaMemcpy3DPeerAsync()` 执行跨设备拷贝，如下面的代码示例所示。

```cpp
cudaSetDevice(0);                   // Set device 0 as current
float* p0;
size_t size = 1024 * sizeof(float);
cudaMalloc(&p0, size);              // Allocate memory on device 0

cudaSetDevice(1);                   // Set device 1 as current
float* p1;
cudaMalloc(&p1, size);              // Allocate memory on device 1

cudaSetDevice(0);                   // Set device 0 as current
MyKernel<<<1000, 128>>>(p0);        // Launch kernel on device 0

cudaSetDevice(1);                   // Set device 1 as current
cudaMemcpyPeer(p1, 1, p0, 0, size); // Copy p0 to p1
MyKernel<<<1000, 128>>>(p1);        // Launch kernel on device 1
```

在隐式 *NULL* 流（默认流）中执行的跨两个不同设备显存的拷贝操作具有如下同步语义：

- 必须等待此前发射到**任一设备**的所有命令全部完成后，该拷贝才会开始；
- 必须等待该拷贝完全执行完毕后，之后发射到**任一设备**的任何命令（参见“异步执行”章节）才允许开始执行。

与流的常规行为一致，发射在非默认流中的跨设备异步拷贝可以与其他流中的拷贝操作或内核计算重叠执行。

如果两块设备之间已启用点对点访问（例如按“点对点内存访问”一节所述方式启用），则这两块设备之间的点对点内存拷贝不再需要经由主机内存中转（Staged through the Host），因而速度更快。

### 3.4.2.2. 点对点内存访问

取决于系统的硬件特性——具体而言是 PCIe 和/或 NVLink 拓扑结构——不同设备之间可以直接互相寻址对方的显存（即在一块设备上执行的内核可以直接解引用指向另一块设备显存的指针）。如果 `cudaDeviceCanAccessPeer()` 对指定的两块设备返回 `true`（非零值），则表明这两块设备支持点对点内存访问。

在两块设备之间使用点对点内存访问之前，必须先调用 `cudaDeviceEnablePeerAccess()` 将其启用，如下面的代码示例所示。在未配备 NVSwitch 的系统上，每块设备在全系统范围内最多支持 **8** 条点对点连接。

由于两块设备共用同一个统一虚拟地址空间（参见“统一虚拟地址空间”章节），因此可以在两块设备上使用完全相同的指针来寻址同一块显存，如下方代码所示。

```cpp
cudaSetDevice(0);                   // Set device 0 as current
float* p0;
size_t size = 1024 * sizeof(float);
cudaMalloc(&p0, size);              // Allocate memory on device 0
MyKernel<<<1000, 128>>>(p0);        // Launch kernel on device 0

cudaSetDevice(1);                   // Set device 1 as current
cudaDeviceEnablePeerAccess(0, 0);   // Enable peer-to-peer access
                                    // with device 0

// Launch kernel on device 1
// This kernel launch can access memory on device 0 at address p0
MyKernel<<<1000, 128>>>(p0);
```

<div class="callout" markdown="1">

**注意（Note）**

调用 `cudaDeviceEnablePeerAccess()` 启用点对点内存访问，会**全局作用于对端设备上所有先前及后续的 GPU 显存分配**。通过 `cudaDeviceEnablePeerAccess()` 启用对某设备的点对点访问后，该对端设备上的每一次显存分配操作都会产生额外的运行时开销——因为系统必须立即将这些新分配的显存映射到当前设备以及所有其他同样拥有访问权限的对端设备中，从而引入随对端设备数量呈乘法级增长的开销。

相较于为所有设备显存分配全局启用点对点内存访问，更具可扩展性的替代方案是使用 **CUDA 虚拟内存管理（CUDA Virtual Memory Management，VMM）API**，仅在分配时按需显式地为需要共享的内存区域赋予对端访问权限。通过在分配阶段显式请求对端可访问性，不对端共享的普通显存分配不会承受任何额外运行时开销，且对端可访问的数据结构作用域划分得更加清晰，有助于提升软件调试效率与系统可靠性（参见虚拟内存管理章节）。

</div>

### 3.4.2.3. 点对点内存一致性

当分布在多块设备上的线程网格（Grid）并发执行时，必须使用同步操作来强制保证跨设备内存访问的执行顺序与正确性。跨设备同步的线程作用于 `thread_scope_system` 同步作用域（Synchronization Scope）；相应地，其内存操作属于 `thread_scope_system` 内存同步域（Memory Synchronization Domain）。

当仅有单个 GPU 正在访问对端设备显存中的某个对象时，CUDA 原子函数（CUDA Atomic Functions）可以对该对象执行读-改-写（Read-Modify-Write）操作。关于点对点原子操作的具体要求与限制，详见“CUDA 内存模型原子性要求”讨论。

### 3.4.2.4. 多设备托管内存

在支持点对点访问的多 GPU 系统上，可以使用托管内存（Managed Memory）。关于多设备并发访问托管内存的详细要求，以及用于设置 GPU 独占访问托管内存的 API，详见“统一内存——多 GPU（Multi-GPU）”相关章节。

### 3.4.2.5. 主机 IOMMU 硬件、PCI 访问控制服务（ACS）与虚拟机

在 **Linux** 平台上，CUDA 与显示驱动不支持在裸机（Bare-Metal）开启 IOMMU 的情况下执行 PCIe 点对点内存传输；但 CUDA 与显示驱动支持在虚拟机（Virtual Machine）直通（Pass-Through）场景下使用 IOMMU。因此：

- 在**裸机 Linux 系统**上运行时，必须禁用 IOMMU，以防止发生静默的设备显存数据损坏（Silent Device Memory Corruption）；
- 相反，在**虚拟机 PCIe 直通**场景下，应当启用 IOMMU 并配合 VFIO 驱动程序使用。

在 **Windows** 平台上，不存在上述 IOMMU 限制。另可参考“在 64 位平台上分配 DMA 缓冲区（Allocating DMA Buffers on 64-bit Platforms）”。

此外，在支持 IOMMU 的系统上可能会启用 **PCI 访问控制服务（PCI Access Control Services，ACS）**。PCI ACS 特性会将所有 PCI 点对点流量强制重定向并绕经 CPU 根复合体（CPU Root Complex），这会大幅降低系统的整体对分带宽（Bisection Bandwidth），从而造成严重的性能损失。

### 3.4.2.6. 计算互联织物传输

传统的点对点内存访问是通过发起进程所预留并映射的虚拟地址来访问对端显存分配的。对于大规模 NVLink 互联织物（Large NVLink Fabrics），**计算互联织物传输（Compute Fabric Transport）**提供了另一种替代机制：它不再依赖已映射的虚拟地址，而是通过**逻辑端点 ID（Logical Endpoint ID）**标识对端节点，并通过**偏移量（Offset）**定位所访问的资源。该机制主要面向通信库与高级应用程序，详见“计算互联织物传输（Compute Fabric Transport）”章节。
