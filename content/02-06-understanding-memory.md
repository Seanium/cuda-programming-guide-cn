异构计算系统包含多个可用于存储数据的物理内存空间：主机 CPU 连接着主机 DRAM，系统中的每块 GPU 也都拥有各自独立的设备 DRAM。当数据常驻在访问它的处理器所直连的物理内存中时，程序能够获得最佳性能。CUDA 提供了显式管理内存放置与搬运的 API，但手动管理往往代码冗长，并会显著增加软件架构的复杂度。为此，CUDA 提供了一系列机制与特性，旨在简化数据在不同物理内存之间的分配、放置与迁移。

本章将系统介绍并阐释这些内存特性，剖析它们对应用程序功能语义和运行性能的影响。统一内存（Unified Memory）在不同的操作系统、驱动版本和 GPU 硬件平台上具有多种不同的实现形态。本章将演示如何检测当前系统所处的统一内存范式，并说明统一内存的各项特性在不同范式下的具体行为；更深入的机制细节将在后续“统一内存”专题章节（第 4.1 节）中进一步展开。

本章将定义并讲解以下核心概念：

- **统一虚拟地址空间（Unified Virtual Address Space, UVA）**：CPU 内存以及系统中每块 GPU 的全局内存，均在同一个虚拟地址空间内各自占据互不重叠的地址区间。
- **统一内存（Unified Memory）**：CUDA 提供的一项内存特性，支持创建可在 CPU 与各 GPU 之间自动迁移的**托管内存（Managed Memory）**。
  - **受限统一内存（Limited Unified Memory）**：存在若干功能与行为限制的统一内存范式。
  - **完整统一内存（Full Unified Memory）**：完整支持全部统一内存特性的范式。
  - **具备硬件一致性的完整统一内存（Full Unified Memory with Hardware Coherency）**：借助底层硬件能力实现完整统一内存支持的范式。
  - **统一内存提示（Unified Memory Hints）**：用于针对特定内存分配引导统一内存放置与迁移行为的 API。
- **页锁定主机内存（Page-locked Host Memory）**：不可换页的系统内存（亦称锁页内存或固定内存，Pinned Memory），是执行部分 CUDA 操作的必要前提。
  - **映射内存（Mapped Memory）**：一种（不同于统一内存的）允许 GPU 核函数直接访问主机内存的机制。

此外，在讨论统一内存与系统内存时，本章还将引入以下两个关键术语：

- **异构内存管理（Heterogeneous Managed Memory / Heterogeneous Memory Management, HMM）**：Linux 内核提供的一项特性，用于在软件层面维持一致性以实现完整统一内存支持。
- **地址转换服务（Address Translation Services, ATS）**：当 GPU 通过 NVLink 芯片间互联（NVLink Chip-to-Chip, C2C）连接到 CPU 时可用的硬件特性，可为完整统一内存提供硬件级缓存与页表一致性。

## 2.6.1. 统一虚拟地址空间（Unified Virtual Address Space）

在单个操作系统进程内，所有主机内存以及系统中全部 GPU 上的全局内存共享**单一的虚拟地址空间（Unified Virtual Address Space, UVA）**。无论是通过 CUDA API（例如 `cudaMalloc`、`cudaMallocHost`）分配的内存，还是通过系统内存分配 API（例如 `new`、`malloc`、`mmap`）分配的内存，全部都位于这一统一的虚拟地址空间之中。CPU 以及每一块 GPU 都在该统一虚拟地址空间中拥有唯一且互不重叠的地址范围。

这一设计带来以下直接特性：

- 仅凭指针数值即可通过 `cudaPointerGetAttributes()` 查询任意内存的物理位置（即该内存位于 CPU 还是具体哪一块 GPU 上）。
- 调用 `cudaMemcpy*()` 系列函数时，可以将 `cudaMemcpyKind` 参数设为 `cudaMemcpyDefault`，由 CUDA 运行时根据源指针和目的指针的值自动推断拷贝方向与类型。

## 2.6.2. 统一内存（Unified Memory）

**统一内存（Unified Memory）**是一项 CUDA 内存特性，它允许被称为**托管内存（Managed Memory）**的内存分配同时被运行在 CPU 或 GPU 上的代码直接访问。前文《CUDA C++ 编程入门》已初步展示过统一内存的用法。统一内存可在所有受 CUDA 支持的系统上使用。

在部分系统上，托管内存必须通过显式方式分配。CUDA 提供了以下几种显式分配托管内存的途径：

- 调用 CUDA API `cudaMallocManaged`。
- 调用 CUDA API `cudaMallocFromPoolAsync`，并传入一个创建时将 `allocType` 设为 `cudaMemAllocationTypeManaged` 的内存池。
- 使用 `__managed__` 修饰符声明全局变量（参见“内存空间修饰符”一节）。

而在支持 HMM 或 ATS 的系统上，**所有系统内存无论通过何种方式分配，均隐式成为托管内存**，无需任何特殊的分配调用。

### 2.6.2.1. 统一内存范式（Unified Memory Paradigms）

统一内存的具体特性与运行时行为取决于操作系统、Linux 内核版本、GPU 硬件架构以及 GPU-CPU 互联方式。开发者可以通过 `cudaDeviceGetAttribute` 查询以下三个设备属性，从而精确判定当前系统可用的统一内存形态：

- `cudaDevAttrConcurrentManagedAccess`：为 `1` 表示支持完整统一内存；为 `0` 表示仅提供受限支持。
- `cudaDevAttrPageableMemoryAccess`：为 `1` 表示所有系统内存均具备完整的统一内存支持；为 `0` 表示仅通过 CUDA 显式分配的托管内存具备完整的统一内存支持。
- `cudaDevAttrPageableMemoryAccessUsesHostPageTables`：指示 CPU 与 GPU 之间维持一致性的机制——`1` 表示硬件一致性，`0` 表示软件一致性。

图 21 以流程图的形式直观展示了判定统一内存范式的逻辑，随后给出了实现相同判定逻辑的代码示例。

统一内存的运行模式可划分为以下四种范式：

- **仅针对显式托管内存分配的完整支持（Full support for explicit managed memory allocations）**
- **具备软件一致性的全部分配完整支持（Full support for all allocations with software coherence）**
- **具备硬件一致性的全部分配完整支持（Full support for all allocations with hardware coherence）**
- **受限统一内存支持（Limited unified memory support）**

当系统具备完整支持时，它可能要求显式分配托管内存，也可能将全部系统内存隐式纳入统一内存管理；当全部内存隐式成为统一内存时，一致性机制既可以是软件一致性，也可以是硬件一致性。Windows 平台及部分 Tegra 设备仅提供受限统一内存支持。

![图 21：统一内存范式判定流程图。当前所有 GPU 均采用统一虚拟地址空间并支持统一内存。当 `cudaDevAttrConcurrentManagedAccess` 为 1 时具备完整统一内存支持，否则为受限支持；在具备完整支持的前提下，若 `cudaDevAttrPageableMemoryAccess` 也为 1，则全部系统内存均为统一内存，否则仅通过 CUDA API（如 `cudaMallocManaged`）分配的内存为统一内存；当全部系统内存均为统一内存时，`cudaDevAttrPageableMemoryAccessUsesHostPageTables` 为 1 表示硬件一致性，为 0 表示软件一致性。](/assets/images/unified-memory-explainer.png)

表 3 以表格形式汇总了与图 21 等价的判定条件，并列出了本章对应小节以及后续指南完整文档的索引参考。

| 统一内存范式 | 设备属性组合 | 完整专题文档参考 |
| --- | --- | --- |
| 受限统一内存支持（Limited unified memory support） | `cudaDevAttrConcurrentManagedAccess` 为 `0` | Windows、WSL 与 Tegra 平台统一内存；CUDA for Tegra 内存管理；Tegra 统一内存 |
| 仅针对显式托管分配的完整支持（Full support for explicit managed memory allocations） | `cudaDevAttrPageableMemoryAccess` 为 `0` 且 `cudaDevAttrConcurrentManagedAccess` 为 `1` | 仅支持 CUDA 托管内存的设备上的统一内存（第 4.1 节） |
| 具备软件一致性的全部分配完整支持（Full support for all allocations with software coherence） | `cudaDevAttrPageableMemoryAccessUsesHostPageTables` 为 `0`，`cudaDevAttrPageableMemoryAccess` 为 `1` 且 `cudaDevAttrConcurrentManagedAccess` 为 `1` | 完整支持 CUDA 统一内存的设备上的统一内存（第 4.1 节） |
| 具备硬件一致性的全部分配完整支持（Full support for all allocations with hardware coherence） | `cudaDevAttrPageableMemoryAccessUsesHostPageTables` 为 `1`，`cudaDevAttrPageableMemoryAccess` 为 `1` 且 `cudaDevAttrConcurrentManagedAccess` 为 `1` | 完整支持 CUDA 统一内存的设备上的统一内存（第 4.1 节） |

#### 2.6.2.1.1. 统一内存范式判定代码示例

以下代码示例遵循图 21 的判定流程，遍历系统中的每一块 GPU，查询设备属性并输出对应的统一内存范式：

```cpp
void queryDevices()
{
    int numDevices = 0;
    cudaGetDeviceCount(&numDevices);
    for(int i=0; i<numDevices; i++)
    {
        cudaSetDevice(i);
        cudaInitDevice(0, 0, 0);
        int deviceId = i;

        int concurrentManagedAccess = -1;     
        cudaDeviceGetAttribute (&concurrentManagedAccess, cudaDevAttrConcurrentManagedAccess, deviceId);    
        int pageableMemoryAccess = -1;
        cudaDeviceGetAttribute (&pageableMemoryAccess, cudaDevAttrPageableMemoryAccess, deviceId);
        int pageableMemoryAccessUsesHostPageTables = -1;
        cudaDeviceGetAttribute (&pageableMemoryAccessUsesHostPageTables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, deviceId);

        printf("Device %d has ", deviceId);
        if(concurrentManagedAccess){
            if(pageableMemoryAccess){
                printf("full unified memory support");
                if( pageableMemoryAccessUsesHostPageTables)
                    { printf(" with hardware coherency\n");  }
                else
                    { printf(" with software coherency\n"); }
            }
            else
                { printf("full unified memory support for CUDA-made managed allocations\n"); }
        }
        else
        {   printf("limited unified memory support: Windows, WSL, or Tegra\n");  }
    }
}
```

### 2.6.2.2. 完整统一内存特性支持（Full Unified Memory Feature Support）

大多数 Linux 系统都具备完整统一内存支持。如果设备属性 `cudaDevAttrPageableMemoryAccess` 为 `1`，则所有系统内存——无论是由 CUDA API 分配还是由系统 API 分配——都将作为具备完整特性支持的统一内存运行，这甚至包括通过 `mmap` 创建的文件映射内存（file-backed memory allocations）。

如果 `cudaDevAttrPageableMemoryAccess` 为 `0`，则只有通过 CUDA 分配为托管内存的区域才表现出统一内存行为；通过系统 API 分配的内存不受托管，也未必能从 GPU 核函数中直接访问。

通常情况下，对于具备完整支持的统一内存分配，其核心运行时行为如下：

- **首次触碰分配（First-Touch Allocation）**：托管内存通常分配在首次访问它的处理器对应的物理内存空间中。
- **按需迁移（On-Demand Migration）**：当托管内存被当前常驻位置之外的另一处理器访问时，数据通常会自动迁移至该处理器。
- **迁移与访问粒度**：软件一致性模式下以**内存页（Memory Page）**为粒度进行迁移或访问；硬件一致性模式下则可以细化到**缓存行（Cache Line）**粒度。
- **支持超额订阅（Oversubscription）**：应用程序可以分配总量超出 GPU 物理显存容量的托管内存。

需要指出的是，实际的分配与迁移行为可能会偏离上述默认规律，开发者可以通过内存提示（hints）与预取（prefetches）对其进行主动引导。关于完整统一内存支持的全面细节，请参阅“完整支持 CUDA 统一内存的设备上的统一内存”专题（第 4.1 节）。

#### 2.6.2.2.1. 具备硬件一致性的完整统一内存（ATS）

在 Grace Hopper 与 Grace Blackwell 等采用 NVIDIA CPU 并通过 **NVLink 芯片间互联（NVLink Chip-to-Chip, C2C）**连接 CPU 与 GPU 的硬件平台上，**地址转换服务（Address Translation Services, ATS）**处于可用状态。当 ATS 可用时，`cudaDevAttrPageableMemoryAccessUsesHostPageTables` 的值为 `1`。

启用 ATS 后，除了所有主机分配均获得完整统一内存支持之外，系统还提供以下增强能力：

- 常驻在 GPU 上的托管分配（例如由 `cudaMallocManaged` 分配的内存）可由 CPU 直接访问而无需触发页迁移（此时 `cudaDevAttrDirectManagedMemAccessFromHost` 为 `1`）。
- CPU 与 GPU 之间的互联链路支持原生原子操作（此时 `cudaDevAttrHostNativeAtomicSupported` 为 `1`）。
- 与软件一致性相比，硬件提供的一致性支持能够带来更优的访存与并发性能。

ATS 涵盖了 HMM 的全部能力。当系统支持 ATS 时，HMM 会被自动禁用。关于硬件一致性与软件一致性的更深入对比，请参见“CPU 与 GPU 页表：硬件一致性 vs. 软件一致性”一节（第 4.1 节）。

<div class="callout" markdown="1">
**注意（Note）**

硬件一致性**并不会**赋予主机 CPU 直接访问纯 GPU 专属分配（例如通过 `cudaMalloc` 分配的设备内存）的权限。
</div>

#### 2.6.2.2.2. HMM —— 具备软件一致性的完整统一内存

**异构内存管理（Heterogeneous Memory Management, HMM）**是 Linux 操作系统（需配合相应版本的内核）提供的一项特性，它以软件一致性方式启用完整统一内存支持，从而将 ATS 所提供的部分核心能力与编程便利性带到了通过 PCIe 连接的独立 GPU 平台上。

在运行 Linux Kernel 6.1.24、6.2.11 或 6.3 及以上版本的 Linux 系统中，HMM 可能处于可用状态。可以使用以下命令检查当前寻址模式是否为 `HMM`：

```bash
$ nvidia-smi -q | grep Addressing
Addressing Mode : HMM
```

当 HMM 可用时，系统支持完整统一内存，所有系统内存分配均隐式成为统一内存。如果系统同时具备 ATS，则会自动禁用 HMM 并启用 ATS，因为 ATS 不仅具备 HMM 的全部功能，还提供更强的硬件能力。

### 2.6.2.3. 受限统一内存支持（Limited Unified Memory Support）

在 Windows（包括 Windows Subsystem for Linux, WSL）以及部分 Tegra 系统上，仅提供统一内存功能的受限子集。在这些平台上，托管内存依然可用，但数据在 CPU 与 GPU 之间的迁移表现出显著不同的特征：

- 托管内存首先分配在 CPU 的物理内存中。
- 托管内存的迁移粒度大于虚拟内存页粒度。
- 当 GPU 开始执行时，托管内存被迁移至 GPU。
- **在 GPU 处于活动执行状态期间，CPU 不得访问托管内存**。
- 当 GPU 完成同步（synchronized）时，托管内存被迁回 CPU。
- **不允许 GPU 显存超额订阅（Oversubscription）**。
- 只有通过 CUDA 显式分配为托管内存的区域才属于统一内存。

关于该范式的完整细节，请参见“Windows、WSL 与 Tegra 上的统一内存”专题（第 4.1 节）。

### 2.6.2.4. 内存建议与预取（Memory Advise and Prefetch）

开发者可以向管理统一内存的 NVIDIA 驱动提供提示（hints），以帮助系统最大化应用程序性能。

- **`cudaMemAdvise`**：允许开发者为特定内存分配指定属性，从而影响其物理放置位置，以及在被其他设备访问时是否触发迁移。
- **`cudaMemPrefetchAsync`**：允许开发者建议系统异步启动特定内存分配向目标位置的迁移。一种常见用法是在核函数启动之前，提前触发该核函数所需数据的迁移，从而使数据搬运能够与其他正在执行的 GPU 核函数并发重叠。

关于可传递给 `cudaMemAdvise` 的各类提示参数以及 `cudaMemPrefetchAsync` 的完整示例，请参见第 4.1 节中的“性能提示（Performance Hints）”部分。

## 2.6.3. 页锁定主机内存（Page-Locked Host Memory）

在入门代码示例中，我们曾使用 `cudaMallocHost` 在 CPU 端分配内存。该 API 会在主机上分配**页锁定内存（Page-Locked Memory，又称固定内存 / 锁页内存，Pinned Memory）**。而通过 `malloc`、`new` 或 `mmap` 等传统方式分配的主机内存并非页锁定内存，这意味着操作系统随时可能将其换出（swap）到磁盘，或更改其物理页帧位置。

页锁定主机内存具有以下关键作用：

- 它是执行 CPU 与 GPU 之间**异步拷贝（Asynchronous Copies）**的必要前提。
- 它还能显著提升**同步拷贝（Synchronous Copies）**的传输性能。
- 页锁定内存可以映射到 GPU 地址空间，供 GPU 核函数直接访问。

CUDA 运行时提供了以下 API，用于分配页锁定主机内存或将已有内存锁定为页锁定内存：

- `cudaMallocHost`：分配页锁定主机内存。
- `cudaHostAlloc`：默认行为与 `cudaMallocHost` 相同，但支持传入标志位（flags）以指定额外的内存属性。
- `cudaFreeHost`：释放由 `cudaMallocHost` 或 `cudaHostAlloc` 分配的内存。
- `cudaHostRegister`：将一段由 CUDA API 之外的方式（如 `malloc` 或 `mmap`）预先分配的现有内存区域锁定为页锁定内存。

借助 `cudaHostRegister`，即便主机内存是由第三方库或其他不受开发者直接控制的代码分配的，依然可以将其页锁定，从而用于异步传输或直接映射。

<div class="callout" markdown="1">
**注意（Note）**

- 页锁定主机内存可供系统中的**所有 GPU** 用于异步拷贝和映射内存访问。
- 在非 I/O 一致性（non I/O coherent）的 Tegra 设备上，页锁定主机内存不会被缓存；同时，非 I/O 一致性的 Tegra 设备不支持 `cudaHostRegister()`。
</div>

### 2.6.3.1. 映射内存（Mapped Memory）

在支持 HMM 或 ATS 的系统上，GPU 可直接通过主机指针访问所有主机内存。而在不支持 ATS 或 HMM 的系统上，可以通过将主机分配**映射（Mapping）**到 GPU 内存空间的方式，使其能够被 GPU 直接访问。**映射内存必然是页锁定内存**。

接下来的三个代码示例均会使用以下数组拷贝核函数，直接在映射主机内存上执行读写操作：

```cpp
__global__ void copyKernel(float* a, float* b)
{
        int idx = threadIdx.x + blockDim.x * blockIdx.x;
        a[idx] = b[idx];
}
```

尽管在少数场景下——例如核函数只需偶尔访问某些未拷贝至显存的数据——映射内存能够发挥作用，但核函数对映射内存的每一次访问都必须跨越 CPU-GPU 互联总线（PCIe 或 NVLink C2C）发起事务。与访问本地设备显存相比，跨互联访问延迟更高、带宽更低。因此，对于核函数绝大多数的内存访问需求而言，**不应将映射内存视为统一内存或显式内存管理的高性能替代方案**。

#### 2.6.3.1.1. `cudaMallocHost` 与 `cudaHostAlloc`

通过 `cudaMallocHost` 或 `cudaHostAlloc` 分配的主机内存会自动完成映射。这些 API 返回的指针可以直接传入核函数，用于在 GPU 代码中访问主机内存，底层的读写操作将通过 CPU-GPU 互联总线完成。

**使用 `cudaMallocHost` 的示例：**

```cpp
void usingMallocHost() {
  float* a = nullptr;
  float* b = nullptr;
  
  CUDA_CHECK(cudaMallocHost(&a, vLen*sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&b, vLen*sizeof(float)));

  initVector(b, vLen);
  memset(a, 0, vLen*sizeof(float));

  int threads = 256;
  int blocks = vLen/threads;
  copyKernel<<<blocks, threads>>>(a, b);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  printf("Using cudaMallocHost: ");
  checkAnswer(a,b);
}
```

**使用 `cudaHostAlloc` 的示例：**

```cpp
void usingCudaHostAlloc() {
  float* a = nullptr;
  float* b = nullptr;

  CUDA_CHECK(cudaHostAlloc(&a, vLen*sizeof(float), cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc(&b, vLen*sizeof(float), cudaHostAllocMapped));

  initVector(b, vLen);
  memset(a, 0, vLen*sizeof(float));

  int threads = 256;
  int blocks = vLen/threads;
  copyKernel<<<blocks, threads>>>(a, b);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  printf("Using cudaHostAlloc: ");
  checkAnswer(a, b);
}
```

#### 2.6.3.1.2. `cudaHostRegister`

在不支持 ATS 和 HMM 的系统上，由系统分配器创建的内存仍然可以借助 `cudaHostRegister` 完成映射，从而允许 GPU 核函数直接访问。不过，与 CUDA API 分配的页锁定内存不同，这类内存**不能直接在核函数中使用主机指针访问**，而必须先调用 `cudaHostGetDevicePointer()` 获取位于设备内存地址区间内的对应指针，并在核函数代码中使用该设备指针发起访问：

```cpp
void usingRegister() {
  float* a = nullptr;
  float* b = nullptr;
  float* devA = nullptr;
  float* devB = nullptr;

  a = (float*)malloc(vLen*sizeof(float));
  b = (float*)malloc(vLen*sizeof(float));
  CUDA_CHECK(cudaHostRegister(a, vLen*sizeof(float), 0 ));
  CUDA_CHECK(cudaHostRegister(b, vLen*sizeof(float), 0  ));

  CUDA_CHECK(cudaHostGetDevicePointer((void**)&devA, (void*)a, 0));
  CUDA_CHECK(cudaHostGetDevicePointer((void**)&devB, (void*)b, 0));

  initVector(b, vLen);
  memset(a, 0, vLen*sizeof(float));

  int threads = 256;
  int blocks = vLen/threads;
  copyKernel<<<blocks, threads>>>(devA, devB);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  printf("Using cudaHostRegister: ");
  checkAnswer(a, b);
}
```

#### 2.6.3.1.3. 统一内存与映射内存的对比

虽然映射内存使 GPU 能够访问 CPU 内存，但它**并不保证所有访问类型（例如原子操作）在所有系统上都受支持**；相比之下，统一内存保证了全部访问类型的可用性。

此外，映射内存始终常驻在 CPU 物理内存中，这意味着 GPU 的每一次访存都必须经过 CPU-GPU 互联通道（PCIe 或 NVLink）。跨越这些链路的访问延迟远高于访问 GPU 本地显存，且总可用带宽也显著更低。因此，若核函数的所有访存均依赖映射内存，GPU 的计算资源几乎不可能得到充分利用。

而统一内存通常会将数据迁移至正在访问它的处理器的物理内存中。完成首次迁移后，核函数对同一内存页或缓存行的重复访问即可充分跑满 GPU 本地显存带宽。

<div class="callout" markdown="1">
**注意（Note）**

- 在早期的技术文档中，映射内存也常被称为**零拷贝内存（Zero-Copy Memory）**。
- 在所有 CUDA 应用全面采用统一虚拟地址空间（UVA）之前，启用内存映射需要额外调用 `cudaSetDeviceFlags` 并传入 `cudaDeviceMapHost` 标志；如今这些旧式 API 已不再需要。
- 针对映射主机内存执行的原子函数（参见“原子函数”一节），**从主机或其他 GPU 的视角来看并不具备原子性**。
- CUDA 运行时要求：由设备端向主机内存发起的自然对齐（naturally aligned）的 **1 字节、2 字节、4 字节、8 字节及 16 字节**加载与存储操作，从主机及其他设备的视角看必须保持为单次完整访问。在部分硬件平台上，硬件可能会将针对内存的原子操作拆分为独立的加载（load）与存储（store）操作，这些拆分后的组件加载与存储操作同样受上述自然对齐完整性约束的保护。CUDA 运行时不支持会拆分 8 字节自然对齐操作的 PCI Express 总线拓扑；同时，NVIDIA 尚未发现任何会拆分 16 字节自然对齐操作的拓扑结构。
</div>

## 2.6.4. 本章小结

- 在支持**异构内存管理（HMM）**或**地址转换服务（ATS）**的 Linux 平台上，所有由系统分配的内存均隐式成为托管内存。
- 在不支持 HMM 或 ATS 的 Linux 平台、Tegra 处理器以及所有 Windows 平台上，必须通过 CUDA 显式分配托管内存：
  - 使用 `cudaMallocManaged`；
  - 使用 `cudaMallocFromPoolAsync`，并指定创建时 `allocType=cudaMemAllocationTypeManaged` 的内存池；
  - 使用 `__managed__` 修饰符声明全局变量。
- 在 Windows 平台和 Tegra 处理器上，统一内存的功能存在若干限制。
- 在通过 NVLink C2C 互联且支持 ATS 的系统上，使用 `cudaMallocManaged` 分配并常驻于设备的内存，可直接由 CPU 或其他 GPU 访问而无需迁移。
