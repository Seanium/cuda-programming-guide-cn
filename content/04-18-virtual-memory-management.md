在 CUDA 编程模型中，诸如 `cudaMalloc()` 等传统内存分配调用会直接返回一段位于 GPU 显存中的内存地址，该地址可用于任何 CUDA API 或设备核函数内部。本节完整译介 NVIDIA CUDA 编程指南第 4.18 节——**虚拟内存管理（Virtual Memory Management，VMM）**，涵盖虚拟地址预留、物理内存创建与粒度对齐、映射与权限控制、单节点与跨节点 Fabric/IMEX 内存共享、基于 NVLink SHARP 的组播内存（Multicast）以及可压缩内存与虚拟别名（Virtual Aliasing）等底层机制。

在传统模式下，开发者可以通过调用 `cudaEnablePeerAccess` 为显存分配开启对等设备访问（Peer Device Access），从而使不同 GPU 设备上的核函数能够访问同一份数据。然而，这一机制会将**所有历史以及未来**由用户分配的显存全部映射到目标对等设备上。这往往导致用户无意中为将所有 `cudaMalloc` 分配映射到对等设备而支付额外的运行时开销。在绝大多数实际场景中，应用程序仅需与另一台设备共享极少数显存分配来进行通信，根本没有必要将全部显存映射到所有设备。此外，将这种机制扩展到多节点（Multi-Node）环境在本质上也极其困难。

为此，CUDA 提供了**虚拟内存管理（Virtual Memory Management，VMM）**API，赋予开发者对该过程的显式底层控制能力。

在传统计算机系统中，虚拟内存分配是由操作系统与内存管理单元（MMU）协同管理的复杂过程，分为两个核心阶段：首先，操作系统为程序**预留（Reserve）**一段连续的虚拟地址范围，而不为其分配任何物理内存；随后，当程序首次尝试使用该内存时，操作系统再**提交（Commit）**这些虚拟地址，按需将物理存储空间分配给相应的虚拟页。

CUDA 的 VMM API 将类似的设计理念引入了 GPU 显存管理中：允许开发者显式预留一段虚拟地址范围，随后再将其映射到物理 GPU 显存上。借助 VMM，应用程序可以精确指定仅让特定的显存分配对其他设备可见。

VMM API 使复杂应用能够在多块 GPU（以及 CPU 核心）之间更高效地管理内存。通过提供对地址预留、物理映射和访问权限的手动控制，VMM 支撑了细粒度数据共享、零拷贝传输以及自定义内存分配器等高级技术，将细粒度的 GPU 显存控制权直接暴露给开发者。

开发者可以从 VMM API 中获得以下几项核心收益：

- **精细控制虚拟与物理显存映射，显著降低显存碎片**：允许将物理上**不连续**的显存块映射到**连续**的虚拟地址空间中，从而有效降低 GPU 显存碎片率并提升显存利用率，这一点对于深度神经网络训练等超大显存负载尤为关键。
- **解耦地址预留与物理分配，提升动态数据结构效率**：将虚拟地址空间的预留与物理显存的分配彻底分离。开发者可以先预留大块虚拟地址区域，再按需映射物理显存，无需付出昂贵的内存拷贝或重新分配代价，从而大幅提升动态数据结构与变长显存分配的性能。
- **无需拷贝即可动态扩容（零拷贝 `realloc` / `std::vector` 语义）**：支持动态增长 GPU 显存分配的容量，而无需像传统方式那样重新分配并拷贝全部已有数据——类似于 CPU 内存管理中 `realloc` 或 `std::vector` 的扩容能力，但省去了数据搬运开销，支持更加灵活高效的 GPU 内存使用模式。
- **赋能高性能自定义分配器与大模型 KV Cache 管理**：通过底层原语大幅提升开发效率与应用性能，使开发者能够构建复杂的内存分配器与缓存管理系统（例如动态管理大语言模型中的键值缓存 KV Cache），从而同时优化吞吐量与延迟。
- **面向分布式多 GPU 的高效内存共享与统一视图**：在分布式多 GPU 环境中价值极高。通过解耦虚拟地址与物理显存，开发者能够构建统一的虚拟地址空间，将数据动态映射到不同 GPU 上，优化显存占用并降低数据传输开销。例如，NVIDIA 的 **NCCL** 与 **NVSHMEM** 等底层通信库均深度使用了 VMM。

总而言之，CUDA VMM API 为开发者提供了一套超越传统 `malloc` 抽象的高级工具集，实现了精细调优、高效、灵活且可扩展的 GPU 显存管理，对高性能计算与大显存应用至关重要。

<div class="callout" markdown="1">
**注**：本节介绍的一整套 API 要求系统支持统一虚拟寻址（Unified Virtual Addressing，UVA）。具体 API 签名请参阅《The Virtual Memory Management APIs》文档。
</div>

## 4.18.1. 预备知识（Preliminaries）

### 4.18.1.1. 核心术语定义（Definitions）

**互联结构内存（Fabric Memory）**：指可通过高速互联结构（如 NVIDIA 的 NVLink 和 NVSwitch）访问的内存。这种互联结构在多块 GPU 或多个计算节点之间提供内存一致性与高带宽通信层，使它们能够高效共享内存，仿佛内存挂载在统一的互联织网（Fabric）上，而非孤立于单台设备内部。

CUDA 12.4 及更高版本引入了 VMM 分配句柄类型 `CU_MEM_HANDLE_TYPE_FABRIC`。在受支持的硬件平台上且运行有 NVIDIA IMEX 守护进程（Daemon）的前提下，该句柄类型不仅支持在单节点内通过任意通信机制（例如 MPI）共享内存分配，还支持**跨节点（Inter-Node）**共享。这使得多节点 NVLink 系统中的 GPU 能够直接映射同一 NVLink Fabric 内所有其他 GPU 的显存，即使这些 GPU 位于不同的物理节点上。

<div class="callout" markdown="1">
**注**：此处描述的 Fabric 内存属于**以地址为中心（Address-Centric）**的模型：对端设备的物理显存被映射到本地虚拟地址空间中，并通过普通的加载（Load）和存储（Store）指令直接访问。作为补充，计算互联传输（Compute Fabric Transport）在同一套 NVLink Fabric 上提供了**以资源为中心（Resource-Centric）**的模型：它针对具名的**逻辑端点（Logical Endpoint）**而非映射地址，通过异步 Put、Get 和归约（Reduction）操作搬运数据，并为每次操作报告显式的完成状态，因此更适合对 Fabric 故障恢复有严格要求的大规模互联集群。
</div>

**内存句柄（Memory Handles）**：在 VMM 中，句柄是代表物理内存分配的不透明标识符（Opaque Identifier）。这些句柄是底层 CUDA VMM API 管理内存的核心，提供了对可映射到虚拟地址空间中的物理内存对象的灵活控制。每个句柄唯一标识一段物理内存分配，充当内存资源的抽象引用而不直接暴露内存指针。借助句柄，应用程序能够跨进程或跨设备执行内存的导出（Export）与导入（Import），从而实现内存共享与虚拟化。

**IMEX 通道（IMEX Channels）**：IMEX 是**跨节点内存交换（Internode Memory Exchange）**的缩写，是 NVIDIA 跨节点 GPU 间通信解决方案的重要组成部分。IMEX 通道是一项 GPU 驱动级特性，用于在 IMEX 域（IMEX Domain）内的多用户或多节点环境中提供基于用户的内存隔离，充当安全与隔离机制。

IMEX 通道与 Fabric 句柄直接关联，在多节点 GPU 通信中必须启用。当一块 GPU 分配了显存并希望将其暴露给另一节点上的 GPU 访问时，必须先导出该显存的句柄。在导出过程中，系统会利用 IMEX 通道生成一个安全的 Fabric 句柄，只有具备相应通道访问权限的远端进程才能成功导入该句柄。

**单播内存访问（Unicast Memory Access）**：在 VMM API 语境下，单播内存访问指由特定设备或进程将一段物理内存受控地直接映射到唯一的虚拟地址范围并进行访问。与向多台设备广播访问权限不同，单播内存访问意味着仅为指定的某块 GPU 设备显式授予对某段已映射虚拟地址范围的读/写权限。

**组播内存访问（Multicast Memory Access）**：在 VMM API 语境下，组播内存访问指通过组播机制将同一组播内存对象同时映射到多块设备的虚拟地址空间中。这允许数据在多块 GPU 之间以“一对多”的方式高效共享，减少冗余数据传输并提升通信效率。NVIDIA 的 CUDA VMM API 支持创建一个组播对象（Multicast Object），将来自多块设备的物理内存分配绑定在一起。

### 4.18.1.2. 特性支持查询（Query for Support）

由于各项 VMM 能力的可用性取决于 GPU 架构、驱动版本以及具体软件库，应用程序在尝试使用任何特性之前都应当先进行编程探测。下文详细说明如何查询各项必要支持。

**VMM 支持查询**：在使用 VMM API 之前，应用程序必须确认目标设备支持 CUDA 虚拟内存管理。以下代码示例展示了如何查询 VMM 支持情况：

```cpp
int deviceSupportsVmm;
CUresult result = cuDeviceGetAttribute(&deviceSupportsVmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device);
if (deviceSupportsVmm != 0) {
    // `device` supports Virtual Memory Management
}
```

**Fabric 内存支持查询**：在使用 Fabric 内存之前，应用程序必须确认目标设备支持 Fabric 句柄类型。以下代码示例展示了如何查询 Fabric 内存支持情况：

```cpp
int deviceSupportsFabricMem;
CUresult result = cuDeviceGetAttribute(&deviceSupportsFabricMem, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, device);
if (deviceSupportsFabricMem != 0) {
    // `device` supports Fabric Memory
}
```

除了将句柄类型指定为 `CU_MEM_HANDLE_TYPE_FABRIC` 且无需依赖操作系统原生进程间通信（IPC）机制来传递可共享句柄之外，Fabric 内存的使用方式与其他分配句柄类型完全一致。

**IMEX 通道支持查询**：在 IMEX 域内，IMEX 通道为多用户环境提供安全的内存共享保障。NVIDIA 驱动程序通过创建字符设备 `nvidia-caps-imex-channels` 来实现这一机制。要使用基于 Fabric 句柄的共享，用户需验证以下两项条件：

- 首先，应用程序必须验证 `/proc/devices` 中存在该字符设备：

```cpp
# cat /proc/devices | grep nvidia
195 nvidia
195 nvidiactl
234 nvidia-caps-imex-channels
509 nvidia-nvswitch

The nvidia-caps-imex-channels device should have a major number (e.g., 234).
```

- 其次，两个 CUDA 进程（导出方 Exporter 与导入方 Importer）若要共享内存，必须同时拥有对同一个 IMEX 通道文件的访问权限。诸如 `/dev/nvidia-caps-imex-channels/channel0` 的设备节点文件分别代表独立的 IMEX 通道，系统管理员需通过类似 `mknod()` 的命令创建这些节点文件：

```cpp
# mknod /dev/nvidia-caps-imex-channels/channelN c <major_number> 0

This command creates channelN using the major number obtained from
/proc/devices.
```

<div class="callout" markdown="1">
**注**：如果加载驱动模块时指定了 `NVreg_CreateImexChannel0` 模块参数，驱动程序默认会自动创建 `channel0`。
</div>

**组播对象支持查询**：在使用组播对象之前，应用程序必须确认目标设备支持组播特性。以下代码示例展示了如何查询组播对象支持情况：

```cpp
int deviceSupportsMultiCast;
CUresult result = cuDeviceGetAttribute(&deviceSupportsMultiCast, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, device);
if (deviceSupportsMultiCast != 0) {
    // `device` supports Multicast Objects
}
```

## 4.18.2. API 概览（API Overview）

VMM API 为开发者提供了细粒度的虚拟内存管理能力。由于 VMM 属于极底层的接口，**必须直接使用 CUDA 驱动 API（CUDA Driver API）**。这套通用 API 可同时应用于单节点和多节点环境。

为了高效地驾驭 VMM，开发者需要扎实掌握以下几个内存管理核心概念：

- 操作系统虚拟内存基础原理，包括页（Page）与地址空间（Address Space）的管理方式；
- 内存层次结构与底层硬件特性；
- 进程间通信（IPC）方法，例如套接字（Sockets）或消息传递（Message Passing）；
- 内存访问权限相关的基础安全知识。

![图 55：VMM 使用流程总览图。流程从评估运行环境出发，首先决定是否采用 Fabric 句柄：若选用 Fabric 句柄且 IMEX 通道可用，则走右侧路径依次完成物理内存分配、Fabric 句柄导出、Fabric IPC 共享与 Fabric 句柄导入；若不使用 Fabric 句柄（或 IMEX 通道不可用）且处于单节点环境，则走左侧路径执行 OS 特定句柄的导出、OS 特定 IPC 共享与导入（跨节点且无 Fabric/IMEX 支持则为 N/A）；两条分支最终汇合至完全相同的底层映射流程——预留虚拟地址与映射内存，最后配置访问权限。](/assets/images/vmm-overview-diagram.png)

*图 55：VMM 使用总览（VMM Usage Overview）。该图概括了使用 VMM 所需的完整步骤序列。流程始于对环境配置的评估，据此用户必须做出关键的初始抉择：采用 Fabric 内存句柄还是操作系统特定（OS-Specific）句柄。依据所选句柄类型，后续需执行各自对应的导出、共享与导入步骤；但无论最初选择了哪种句柄，最终的内存管理操作——即预留虚拟地址空间、建立内存映射以及设置内存访问权限——都是完全一致的。*

VMM API 的典型工作流围绕“在不同设备或进程之间共享内存”展开，包含一系列有序步骤。首先，开发者在源设备上分配物理显存。为支持跨进程或跨设备共享，VMM API 借助句柄向目标设备或进程传递必要的内存元数据。用户必须将物理内存导出为可共享句柄——既可以是操作系统特定句柄（OS-Specific Handle），也可以是 Fabric 特定句柄（Fabric-Specific Handle）。其中，OS 特定句柄仅限于单节点内的进程间通信，而 Fabric 特定句柄通用性更强，可同时用于单节点与多节点环境；但须注意，使用 Fabric 句柄的前提是系统已启用 IMEX 通道。

句柄导出后，必须通过进程间通信协议将其发送给一个或多个接收进程，具体通信方式由开发者自行选择。接收进程随后调用 VMM API 导入该句柄。完成句柄的导出、共享与导入之后，源进程与目标进程均需各自预留用于映射该物理内存的虚拟地址空间并建立映射。最后一步则是为每块需要访问该区域的设备显式设置访问权限，确保权限配置正确无误。图 55 完整展示了上述涵盖两种句柄分支的全流程。

## 4.18.3. 单播内存共享（Unicast Memory Sharing）

无论是在单台多卡机器内部还是跨多台机器的网络集群中，GPU 显存的单播共享均遵循以下五个标准阶段：

1. **分配与导出（Allocate and Export）**：某块 GPU 上的 CUDA 程序分配物理显存，并为其导出一个可共享句柄。
2. **共享与导入（Share and Import）**：通过 IPC、MPI 或 NCCL 等通信方式将该句柄发送给节点内或集群中的其他程序；接收端 GPU 所在的 CUDA 驱动导入该句柄并创建对应的内存对象。
3. **预留与映射（Reserve and Map）**：驱动建立从进程虚拟地址（VA）到 GPU 物理地址（PA），再到网络 Fabric 地址（FA）的完整映射链路。
4. **设置访问权限（Access Rights）**：为该段已映射显存显式授予目标设备的访问权限。
5. **释放内存（Releasing the Memory）**：在程序结束或不再需要该显存时，按规范顺序释放映射、物理分配与虚拟地址空间。

![图 56：单播内存共享示例。左侧为 Node1 的 GPU 1，右侧为 Node1 的 GPU 2。GPU 1 上进程的连续虚拟地址空间（绿色块）被映射到本卡三块离散的物理显存块（粉色块），同时这三块物理显存也暴露在统一地址空间或 Fabric 地址空间（灰色块）中；GPU 2 上进程的连续虚拟地址空间（绿色块）通过映射至 GPU 1 的统一/Fabric 地址空间，实现了对远端离散物理显存块的连续视图直访。](/assets/images/unicast-memory-sharing.png)

*图 56：单播内存共享示例（Unicast Memory Sharing Example）。*

### 4.18.3.1. 分配与导出（Allocate and Export）

**分配物理内存（Allocating Physical Memory）**：使用 VMM API 进行内存分配的第一步，是创建用于承载数据的物理内存块。应用程序必须调用 `cuMemCreate` 来分配物理内存。该函数创建的物理分配尚不具备任何设备或主机虚拟地址映射。输入结构体 `CUmemAllocationProp`（用于生成 `CUmemGenericAllocationHandle`）描述了待分配物理内存的属性，例如内存所在物理位置、是否准备共享给其他进程（或图形 API），以及物理内存的特殊属性。用户必须确保请求的分配大小满足相应的粒度对齐要求，具体的粒度约束可通过 `cuMemGetAllocationGranularity` 查询。

**OS 特定句柄（Linux）**：

```cpp
CUmemGenericAllocationHandle allocatePhysicalMemory(int device, size_t size) {
    CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop.requestedHandleType = handleType;

    size_t granularity = 0;
    cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);

    // Ensure size matches granularity requirements for the allocation
    size_t padded_size = ROUND_UP(size, granularity);

    // Allocate physical memory
    CUmemGenericAllocationHandle allocHandle;
    cuMemCreate(&allocHandle, padded_size, &prop, 0);

    return allocHandle;
}
```

**Fabric 句柄**：

```cpp
CUmemGenericAllocationHandle allocatePhysicalMemory(int device, size_t size) {
    CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_FABRIC;
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop.requestedHandleType = handleType;

    size_t granularity = 0;
    cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);

    // Ensure size matches granularity requirements for the allocation
    size_t padded_size = ROUND_UP(size, granularity);

    // Allocate physical memory
    CUmemGenericAllocationHandle allocHandle;
    cuMemCreate(&allocHandle, padded_size, &prop, 0);

    return allocHandle;
}
```

<div class="callout" markdown="1">
**注**：由 `cuMemCreate` 分配的物理内存通过其返回的 `CUmemGenericAllocationHandle` 引用。请注意，该句柄**不是指针**，此时这块物理内存也尚不可被访问。可通过 `cuMemGetAllocationPropertiesFromHandle` 查询任意分配句柄对应的属性信息。（译注：实际 CUDA 头文件中对应字段名为复数 `prop.requestedHandleTypes`，编译上述官方示例代码时需注意拼写。）
</div>

**在局部性域中分配设备内存（Allocating Device Memory in a Locality Domain）**：

若需在特定的局部性域（Locality Domain）内分配设备物理内存，可将 `CUmemAllocationProp::location.type` 设置为 `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`，并同时配置 `CUmemAllocationProp::location.localized` 的两个成员：其中 `deviceId` 标识目标 GPU，`localityDomainId` 标识该 GPU 上有效的局部性域编号。设备所拥有的有效局部性域数量可通过调用 `cuDeviceGetAttribute` 并传入 `CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT` 查询。

请求的分配大小同样必须是该局部性分配属性所返回最小粒度的整数倍：

```cpp
CUmemAllocationProp prop {};
prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
prop.location.localized.deviceId = device;
prop.location.localized.localityDomainId = localityDomainId;

size_t granularity = 0;
cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
size_t alignedSize = ((size + granularity - 1) / granularity) * granularity;

CUmemGenericAllocationHandle allocationHandle {};
cuMemCreate(&allocationHandle, alignedSize, &prop, 0);
```

返回的句柄可像其他普通 VMM 分配一样，直接用于后续的预留、映射、访问控制和释放 API。

在仅包含单个局部性域的设备上，请求局部性域 `0` 等价于使用 `CU_MEM_LOCATION_TYPE_DEVICE` 创建的整卡分配，所得分配句柄报告的位置类型也将为 `CU_MEM_LOCATION_TYPE_DEVICE`。有关整体编程模型，请参阅《Locality Domains》一节。

**导出内存句柄（Exporting Memory Handle）**：CUDA VMM API 提供了一套基于句柄的新型跨进程通信（IPC）机制，用于在进程间交换物理内存分配及物理地址空间的必要信息。开发者既可导出用于 OS 特定 IPC 的句柄，也可导出用于 Fabric 特定 IPC 的句柄。OS 特定 IPC 句柄仅限单节点环境使用，而 Fabric 特定句柄则同时支持单节点与多节点集群。

**OS 特定句柄（Linux）**：

```cpp
CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
CUmemGenericAllocationHandle handle = allocatePhysicalMemory(0, 1<<21);
int fd;
cuMemExportToShareableHandle(&fd, handle, handleType, 0);
```

**Fabric 句柄**：

```cpp
CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_FABRIC;
CUmemGenericAllocationHandle handle = allocatePhysicalMemory(0, 1<<21);
CUmemFabricHandle fh;
cuMemExportToShareableHandle(&fh, handle, handleType, 0);
```

<div class="callout" markdown="1">
**注**：
- OS 特定句柄要求所有参与共享的进程必须运行在同一个操作系统实例内。
- Fabric 特定句柄要求系统管理员预先启用并配置好 IMEX 通道。
- 可参考官方示例 `memMapIpcDrv` 了解结合 VMM 分配使用 IPC 的完整代码。
</div>

### 4.18.3.2. 共享与导入（Share and Import）

**共享内存句柄（Sharing Memory Handle）**：句柄导出之后，必须借助某种进程间通信协议将其传递给一个或多个接收进程，具体方式由开发者自主决定，通常取决于应用架构与运行环境。常见手段包括操作系统原生的进程间套接字（如 Unix Domain Socket）与分布式消息传递库（如 MPI）。OS 特定 IPC 提供高效的本地句柄传递，但局限于单机且跨平台移植性较差；Fabric 特定 IPC 的编程模型则更简洁、可移植性更好，但依赖于系统级基础设施（NVLink Fabric 与 IMEX）的支持。无论选择哪种通道，都必须安全、可靠地将句柄数据送达目标进程，以便其顺利导入内存并建立有效映射。这种解耦传输方式的设计使 VMM API 能够无缝融入从单机多卡到大规模分布式多节点的各类系统架构。以下代码分别展示了通过操作系统原生机制（Linux 套接字、Windows 句柄复制/邮槽）以及 MPI 发送和接收句柄的实现方式。

**发送端：OS 特定 IPC（Linux）**：

```cpp
int ipcSendShareableHandle(int socket, int fd, pid_t process) {
    struct msghdr msg;
    struct iovec iov[1];

    union {
        struct cmsghdr cm;
        char* control;
    } control_un;

    size_t sizeof_control = CMSG_SPACE(sizeof(int)) * sizeof(char);
    control_un.control = (char*) malloc(sizeof_control);

    struct cmsghdr *cmptr;
    ssize_t readResult;
    struct sockaddr_un cliaddr;
    socklen_t len = sizeof(cliaddr);

    // Construct client address to send this SHareable handle to
    memset(&cliaddr, 0, sizeof(cliaddr));
    cliaddr.sun_family = AF_UNIX;
    char temp[20];
    sprintf(temp, "%s%u", "/tmp/", process);
    strcpy(cliaddr.sun_path, temp);
    len = sizeof(cliaddr);

    // Send corresponding shareable handle to the client
    int sendfd = fd;

    msg.msg_control = control_un.control;
    msg.msg_controllen = sizeof_control;

    cmptr = CMSG_FIRSTHDR(&msg);
    cmptr->cmsg_len = CMSG_LEN(sizeof(int));
    cmptr->cmsg_level = SOL_SOCKET;
    cmptr->cmsg_type = SCM_RIGHTS;

    memmove(CMSG_DATA(cmptr), &sendfd, sizeof(sendfd));

    msg.msg_name = (void *)&cliaddr;
    msg.msg_namelen = sizeof(struct sockaddr_un);

    iov[0].iov_base = (void *)"";
    iov[0].iov_len = 1;
    msg.msg_iov = iov;
    msg.msg_iovlen = 1;

    ssize_t sendResult = sendmsg(socket, &msg, 0);
    if (sendResult <= 0) {
        perror("IPC failure: Sending data over socket failed");
        free(control_un.control);
        return -1;
    }

    free(control_un.control);
    return 0;
}
```

**发送端：OS 特定 IPC（Windows）**：

```cpp
int ipcSendShareableHandle(HANDLE *handle, HANDLE &shareableHandle, PROCESS_INFORMATION process) {
    HANDLE hProcess = OpenProcess(PROCESS_DUP_HANDLE, FALSE, process.dwProcessId);
    HANDLE hDup = INVALID_HANDLE_VALUE;
    DuplicateHandle(GetCurrentProcess(), shareableHandle, hProcess, &hDup, 0, FALSE, DUPLICATE_SAME_ACCESS);
    DWORD cbWritten;
    WriteFile(handle->hMailslot[i], &hDup, (DWORD)sizeof(hDup), &cbWritten, (LPOVERLAPPED)NULL);
    CloseHandle(hProcess);
    return 0;
}
```

**发送端：Fabric IPC**：

```cpp
MPI_Send(&fh, sizeof(CUmemFabricHandle), MPI_BYTE, 1, 0, MPI_COMM_WORLD);
```

**接收端：OS 特定 IPC（Linux）**：

```cpp
int ipcRecvShareableHandle(int socket, int* fd) {
    struct msghdr msg = {0};
    struct iovec iov[1];
    struct cmsghdr cm;

    // Union to guarantee alignment requirements for control array
    union {
        struct cmsghdr cm;
        // This will not work on QNX as QNX CMSG_SPACE calls __cmsg_alignbytes
        // And __cmsg_alignbytes is a runtime function instead of compile-time macros
        // char control[CMSG_SPACE(sizeof(int))]
        char* control;
    } control_un;

    size_t sizeof_control = CMSG_SPACE(sizeof(int)) * sizeof(char);
    control_un.control = (char*) malloc(sizeof_control);
    struct cmsghdr *cmptr;
    ssize_t n;
    int receivedfd;
    char dummy_buffer[1];
    ssize_t sendResult;
    msg.msg_control = control_un.control;
    msg.msg_controllen = sizeof_control;

    iov[0].iov_base = (void *)dummy_buffer;
    iov[0].iov_len = sizeof(dummy_buffer);

    msg.msg_iov = iov;
    msg.msg_iovlen = 1;
    if ((n = recvmsg(socket, &msg, 0)) <= 0) {
        perror("IPC failure: Receiving data over socket failed");
        free(control_un.control);
        return -1;
    }

    if (((cmptr = CMSG_FIRSTHDR(&msg)) != NULL) &&
        (cmptr->cmsg_len == CMSG_LEN(sizeof(int)))) {
        if ((cmptr->cmsg_level != SOL_SOCKET) || (cmptr->cmsg_type != SCM_RIGHTS)) {
        free(control_un.control);
        return -1;
        }

        memmove(&receivedfd, CMSG_DATA(cmptr), sizeof(receivedfd));
        *fd = receivedfd;
    } else {
        free(control_un.control);
        return -1;
    }

    free(control_un.control);
    return 0;
}
```

**接收端：OS 特定 IPC（Windows）**：

```cpp
int ipcRecvShareableHandle(HANDLE &handle, HANDLE *shareableHandle) {
    DWORD cbRead;
    ReadFile(handle, shareableHandle, (DWORD)sizeof(*shareableHandles), &cbRead, NULL);
    return 0;
}
```

**接收端：Fabric IPC**：

```cpp
MPI_Recv(&fh, sizeof(CUmemFabricHandle), MPI_BYTE, 1, 0, MPI_COMM_WORLD);
```

**导入内存句柄（Importing Memory Handle）**：同样地，接收进程可按需导入 OS 特定 IPC 句柄（仅限单节点）或 Fabric 特定 IPC 句柄（支持单节点与多节点）。

**OS 特定句柄（Linux）**：

```cpp
CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
cuMemImportFromShareableHandle(handle, (void*) &fd, handleType);
```

**Fabric 句柄**：

```cpp
CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_FABRIC;
cuMemImportFromShareableHandle(handle, (void*) &fh, handleType);
```

### 4.18.3.3. 预留与映射（Reserve and Map）

**预留虚拟地址范围（Reserving a Virtual Address Range）**：

由于 VMM 将“地址”与“物理内存”解耦为两个独立概念，应用程序必须先划出一段虚拟地址范围，用来容纳由 `cuMemCreate` 创建的物理内存分配。预留的虚拟地址区间大小必须至少大于或等于用户计划映射进该区间的所有物理内存块大小之和。

应用程序可通过向 `cuMemAddressReserve` 传入合适参数来预留一段虚拟地址范围。刚获得的虚拟地址范围尚未关联任何设备或主机物理内存。这段预留的虚拟地址区间可以映射到系统中任意设备上的物理内存块，从而为应用程序提供一个**由不同设备物理显存共同支撑的连续虚拟地址（VA）视图**。使用完毕后，应用程序应调用 `cuMemAddressFree` 将虚拟地址范围归还给 CUDA；在调用 `cuMemAddressFree` 之前，用户必须确保整段 VA 范围已全部解除映射。这组函数在概念上与 Linux 的 `mmap`/`munmap` 或 Windows 的 `VirtualAlloc`/`VirtualFree` 十分相似。以下代码示例展示了 `cuMemAddressReserve` 的基本用法：

```cpp
CUdeviceptr ptr;
// `ptr` holds the returned start of virtual address range reserved.
CUresult result = cuMemAddressReserve(&ptr, size, 0, 0, 0); // alignment = 0 for default alignment
```

**映射内存（Mapping Memory）**：

前两步得到的物理内存分配与预留虚拟地址空间，正是 VMM API 将“内存”与“地址”彻底分离的直接体现。为了使已分配的物理内存变得可用，用户必须将其映射到地址空间中：调用 `cuMemMap`，将 `cuMemAddressReserve` 返回的虚拟地址范围与 `cuMemCreate` 或 `cuMemImportFromShareableHandle` 获得的物理分配句柄关联起来。

只要预留的虚拟地址空间足够大，用户就可以将来自多块设备的物理分配依次映射至相邻的连续虚拟地址区间中。若要解除物理分配与虚拟地址范围之间的绑定，需调用 `cuMemUnmap` 取消映射。用户可以在同一段预留 VA 范围内反复执行映射与取消映射操作，唯一约束是不得在**已经被映射**的 VA 区间上重复创建映射。以下代码示例展示了 `cuMemMap` 的用法：

```cpp
CUdeviceptr ptr;
// `ptr`: address in the address range previously reserved by cuMemAddressReserve.
// `allocHandle`: CUmemGenericAllocationHandle obtained by a previous call to cuMemCreate.
CUresult result = cuMemMap(ptr, size, 0, allocHandle, 0);
```

### 4.18.3.4. 访问权限控制（Access Rights）

CUDA VMM API 允许应用程序通过显式访问控制机制保护虚拟地址范围。需要特别注意：**仅通过 `cuMemMap` 将物理内存映射到某段 VA 范围，并不会使该地址立即变为可访问状态**；若直接由 CUDA 核函数访问尚未授权的映射地址，将直接导致程序崩溃（非法访存异常）。用户必须在源设备及所有需要访问该内存的设备上，显式调用 `cuMemSetAccess` 配置访问控制，从而对指定设备开放或限制该段已映射地址范围的访问权限。以下代码示例展示了 `cuMemSetAccess` 的用法：

```cpp
void setAccessOnDevice(int device, CUdeviceptr ptr, size_t size) {
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    // Make the address accessible
    cuMemSetAccess(ptr, size, &accessDesc, 1);
}
```

VMM 暴露的访问控制机制使开发者能够精确声明希望与对等设备共享哪些分配。如前所述，传统的 `cudaEnablePeerAccess` 会强制将所有历史与未来的 `cudaMalloc` 分配全部映射到目标对等设备——虽然在很多场景下省去了手动跟踪每块内存映射状态的麻烦，但会带来显著的性能与页表维护开销。借助分配粒度的细粒度访问控制，VMM 能够以极低开销实现按需对等映射。

可参考官方示例 `vectorAddMMAP` 进一步了解 VMM API 的完整用法。

### 4.18.3.5. 释放内存（Releasing the Memory）

要正确释放已分配的物理显存与虚拟地址空间，源进程和目标进程均应严格按照以下顺序依次调用 `cuMemUnmap`、`cuMemRelease` 和 `cuMemAddressFree`：

1. `cuMemUnmap`：将先前映射的内存区域从虚拟地址范围中解除映射，切断物理内存与预留虚拟地址空间之间的关联；
2. `cuMemRelease`：释放先前创建的物理内存分配句柄（当所有引用计数归零时将物理显存归还系统）；
3. `cuMemAddressFree`：释放先前预留的虚拟地址范围，使其可供后续重新预留使用。

严格遵循上述顺序可确保物理内存与虚拟地址空间均得到干净、彻底的回收：

```cpp
cuMemUnmap(ptr, size);
cuMemRelease(handle);
cuMemAddressFree(ptr, size);
```

<div class="callout" markdown="1">
**注**：在 OS 特定句柄场景下，导出的句柄必须显式关闭（原文注为调用 `fclose`；在 Linux POSIX 文件描述符场景下实际对应 `close(fd)`，Windows 句柄对应 `CloseHandle`）。对于基于 Fabric 句柄的场景，则无需执行此步骤。
</div>

## 4.18.4. 组播内存共享（Multicast Memory Sharing）

组播对象管理 API（Multicast Object Management API）允许应用程序创建组播对象，并与上述 VMM API 协同工作，在通过 NVSwitch 互联且支持该特性的 NVLink GPU 上充分发挥 **NVLink SHARP** 的硬件能力。NVLink SHARP 允许 CUDA 应用程序利用**网内计算（In-Fabric Computing）**来加速 NVSwitch 互联 GPU 之间的广播（Broadcast）与归约（Reduction）等集合通信操作。

其工作原理是：多块经由 NVLink 互联的 GPU 组成一个**组播组（Multicast Team）**，组内每一块 GPU 各自用本地物理显存为同一个组播对象提供后端存储。因此，由 $N$ 块 GPU 组成的组播组拥有同一组播对象的 $N$ 份物理副本（Replica），分别驻留在各参与 GPU 的本地显存中。随后，使用组播映射地址的 `multimem` PTX 指令即可直接对组播对象的全部物理副本执行网内广播或归约操作。

使用组播对象时，应用程序需遵循以下步骤：

1. 查询设备对组播特性的支持情况（`CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED`）。
2. 调用 `cuMulticastCreate` 创建组播对象句柄。
3. 使用前文介绍的 `cuMemExportToShareableHandle` 将该组播句柄共享给所有管理参与 GPU 的进程。
4. 调用 `cuMulticastAddDevice` 将所有参与组播组的 GPU 加入该组播对象。
5. 为每一块参与 GPU 分别使用 `cuMemCreate` 分配物理内存，并将其绑定至该组播句柄。**注意：必须在任何设备开始绑定物理内存之前，先将所有参与设备全部添加到组播组中。**
6. 与常规单播映射一样，预留虚拟地址范围、映射组播句柄并设置访问权限。同一份物理内存允许同时存在单播映射与组播映射；关于如何确保指向同一物理内存的多个映射之间的一致性，请参阅第 4.18.5.3 节《虚拟别名支持》。
7. 针对组播映射地址使用 `multimem` PTX 指令执行网内集合操作。

GitHub 上的 *Multi GPU Programming Models* 仓库中的 `multi_node_p2p` 示例包含了使用 Fabric 内存及组播对象以发挥 NVLink SHARP 性能的完整代码。需要说明的是，该示例主要面向 **NCCL** 或 **NVSHMEM** 等底层通信库开发者，展示了诸如 NVSHMEM 等高层编程模型在（多节点）NVLink 域内部的底层实现方式；一般应用开发者通常应当直接使用更高层的 MPI、NCCL 或 NVSHMEM 接口，而非直接手写这套底层 API。

<div class="callout" markdown="1">
**注**：此处描述的组播共享将组播对象映射到各设备的虚拟地址空间，并通过 `multimem` 指令对其进行操作——这属于**以地址为中心（Address-Centric）**的模型。计算互联传输（Compute Fabric Transport）则提供了**以资源为中心（Resource-Centric）**的对应机制，即组播**逻辑端点（Logical Endpoint）**：它在不将对象映射到本地虚拟地址空间的情况下，直接通过 NVLink Fabric 服务整个组播组，并为每次操作提供显式完成状态，因而更适用于关注大规模 Fabric 故障恢复的场景。
</div>

### 4.18.4.1. 分配组播对象（Allocating Multicast Objects）

组播对象通过 `cuMulticastCreate` 创建：

```cpp
CUmemGenericAllocationHandle createMCHandle(int numDevices, size_t size) {
    CUmemAllocationProp mcProp = {};
    mcProp.numDevices = numDevices;
    mcProp.handleTypes = CU_MEM_HANDLE_TYPE_FABRIC; // or on single node CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

    size_t granularity = 0;
    cuMulticastGetGranularity(&granularity, &mcProp, CU_MEM_ALLOC_GRANULARITY_MINIMUM);

    // Ensure size matches granularity requirements for the allocation
    size_t padded_size = ROUND_UP(size, granularity);

    mcProp.size = padded_size;

    // Create Multicast Object this has no devices and no physical memory associated yet
    CUmemGenericAllocationHandle mcHandle;
    cuMulticastCreate(&mcHandle, &mcProp);

    return mcHandle;
}
```

<div class="callout" markdown="1">
**译注**：上述代码严格保留自官方指南原文；在实际使用 CUDA 驱动 API 头文件（`cuda.h`）编译时，`cuMulticastCreate` 与 `cuMulticastGetGranularity` 接受的属性结构体类型为 `CUmulticastObjectProp`（其成员包含 `numDevices`、`size`、`handleTypes` 等），而非 `CUmemAllocationProp`。
</div>

### 4.18.4.2. 向组播对象添加设备（Add Devices to Multicast Objects）

通过 `cuMulticastAddDevice` 将设备加入组播组：

```cpp
cuMulticastAddDevice(&mcHandle, device);
```

在任何设备将物理内存绑定到该组播对象之前，必须在所有管理参与设备的进程上完成此添加步骤。

### 4.18.4.3. 将物理内存绑定到组播对象（Bind Memory to Multicast Objects）

在组播对象创建完成且所有参与设备均已加入组播对象之后，需要为每块设备调用 `cuMulticastBindMem`，将通过 `cuMemCreate` 分配的本地物理显存绑定为组播对象的后端存储：

```cpp
cuMulticastBindMem(mcHandle, mcOffset, memHandle, memOffset, size, 0 /*flags*/);
```

### 4.18.4.4. 使用组播映射（Use Multicast Mappings）

要在 CUDA C++ 中使用组播映射，需要通过内联 PTX 或 `cuda::ptx` 封装调用 `multimem` PTX 指令：

```cpp
__global__ void all_reduce_norm_barrier_kernel(float* l2_norm,
                                               float* partial_l2_norm_mc,
                                               unsigned int* arrival_counter_uc, unsigned int* arrival_counter_mc,
                                               const unsigned int expected_count) {
    assert( 1 == blockDim.x * blockDim.y * blockDim.z * gridDim.x * gridDim.y * gridDim.z );
    float l2_norm_sum = 0.0;
#if __CUDA_ARCH__ >= 900

    // atomic reduction to all replicas
    // this can be conceptually thought of as __threadfence_system(); atomicAdd_system(arrival_counter_mc, 1);
    cuda::ptx::multimem_red(cuda::ptx::release_t, cuda::ptx::scope_sys_t, cuda::ptx::op_add_t, arrival_counter_mc, n);

    // Need a fence between Multicast (mc) and Unicast (uc) access to the same memory `arrival_counter_uc` and `arrival_counter_mc`:
    // - fence.proxy instructions establish an ordering between memory accesses that may happen through different proxies
    // - Value .alias of the .proxykind qualifier refers to memory accesses performed using virtually aliased addresses to the same memory location.
    // from https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-membar
    cuda::ptx::fence_proxy_alias();

    // spin wait with acquire ordering on UC mapping till all peers have arrived in this iteration
    // Note: all ranks need to reach another barrier after this kernel, such that it is not possible for the barrier to be unblocked by an
    // arrival of a rank for the next iteration if some other rank is slow.
    cuda::atomic_ref<unsigned int,cuda::thread_scope_system> ac(arrival_counter_uc);
    while (expected_count > ac.load(cuda::memory_order_acquire));

    // Atomic load reduction from all replicas. It does not provide ordering so it can be relaxed.
    asm volatile ("multimem.ld_reduce.relaxed.sys.global.add.f32 %0, [%1];" : "=f"(l2_norm_sum) : "l"(partial_l2_norm_mc) : "memory");

#else
    #error "ERROR: multimem instructions require compute capability 9.0 or larger."
#endif

    *l2_norm = std::sqrt(l2_norm_sum);
}
```

## 4.18.5. 高级配置（Advanced Configuration）

### 4.18.5.1. 内存类型（Memory Type）

VMM 还提供了一种机制，允许应用程序申请特定设备支持的特殊类型物理内存。在调用 `cuMemCreate` 时，应用程序可以通过配置 `CUmemAllocationProp::allocFlags` 来显式开启（Opt-in）特定的硬件内存特性。应用程序必须先确认目标设备支持所请求的特殊内存类型。

### 4.18.5.2. 可压缩内存（Compressible Memory）

可压缩内存（Compressible Memory）可用于加速访问具有非结构化稀疏性（Unstructured Sparsity）或其他可压缩数据模式的数据。依据具体数据分布特征，硬件压缩能够节省 DRAM 带宽、L2 缓存读取带宽以及 L2 缓存容量。在支持计算数据压缩（Compute Data Compression）的设备上，应用程序可将 `CUmemAllocationProp::allocFlags::compressionType` 设置为 `CU_MEM_ALLOCATION_COMP_GENERIC` 来申请可压缩内存。使用前必须通过属性 `CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED` 查询设备支持状态，如下所示：

```cpp
int compressionSupported = 0;
cuDeviceGetAttribute(&compressionSupported, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, device);
```

在支持计算数据压缩的设备上，必须在分配物理内存时显式开启该选项：

```cpp
prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
```

受限于硬件压缩元数据资源等各种因素，最终获得的物理分配可能并未真正启用压缩属性。为了确认压缩标志是否实际生效，用户应当在分配完成后调用 `cuMemGetAllocationPropertiesFromHandle` 回查所分配句柄的实际属性：

```cpp
CUmemAllocationProp allocationProp = {};
cuMemGetAllocationPropertiesFromHandle(&allocationProp, allocationHandle);

if (allocationProp.allocFlags.compressionType == CU_MEM_ALLOCATION_COMP_GENERIC)
{
    // Obtained compressible memory allocation
}
```

### 4.18.5.3. 虚拟别名支持（Virtual Aliasing Support）

VMM API 允许通过针对不同虚拟地址多次调用 `cuMemMap`，为**同一份物理内存分配**创建多个虚拟内存映射（即多个“代理”，Proxies），这一机制称为**虚拟别名（Virtual Aliasing）**。除非 PTX ISA 另有明确规定，否则对同一物理内存的某个代理（虚拟地址）发起的写操作，在发起该写入的设备操作（如网格启动 Grid Launch、`memcpy`、`memset` 等）彻底完成之前，相对于同一内存的其他任何代理均被视为**不一致且不连贯（Inconsistent and Incoherent）**。同样地，若某个网格在写操作发生前就已在 GPU 上驻留运行，即便它在该写操作完成之后才执行读取，其通过另一代理看到的数据仍然被视为不一致且不连贯。

例如，假设设备指针 `A` 与 `B` 是指向同一物理内存分配的虚拟别名，则以下核函数代码属于**未定义行为（Undefined Behavior）**：

```cpp
__global__ void foo(char *A, char *B) {
  *A = 0x1;
  printf("%d\n", *B);    // Undefined behavior!  *B can take on either
// the previous value or some value in-between.
}
```

相反，如果两个核函数之间通过流（Stream）或事件（Event）建立了严格的单调先后顺序，则以下代码具有良定义行为（Defined Behavior）：

```cpp
__global__ void foo1(char *A) {
  *A = 0x1;
}

__global__ void foo2(char *B) {
  printf("%d\n", *B);    // *B == *A == 0x1 assuming foo2 waits for foo1
// to complete before launching
}

cudaMemcpyAsync(B, input, size, stream1);    // Aliases are allowed at
// operation boundaries
foo1<<<1,1,0,stream1>>>(A);                  // allowing foo1 to access A.
cudaEventRecord(event, stream1);
cudaStreamWaitEvent(stream2, event);
foo2<<<1,1,0,stream2>>>(B);
cudaStreamWaitEvent(stream3, event);
cudaMemcpyAsync(output, B, size, stream3);  // Both launches of foo2 and
                                            // cudaMemcpy (which both
                                            // read) wait for foo1 (which writes)
                                            // to complete before proceeding
```

如果确实需要在**同一个核函数内部**通过不同的虚拟别名代理访问同一份物理内存，则必须在两次访存之间插入 `fence.proxy.alias` 代理栅栏指令。借助 `cuda::ptx::fence_proxy_alias()`（或对应内联 PTX 汇编），前述示例可修改为完全合法的代码：

```cpp
__global__ void foo(char *A, char *B) {
  *A = 0x1;
  cuda::ptx::fence_proxy_alias();
  printf("%d\n", *B);    // *B == *A == 0x1
}
```

### 4.18.5.4. 跨进程通信中 OS 特定句柄的细节（OS-Specific Handle Details for IPC）

调用 `cuMemCreate` 时，用户可以在分配阶段提前声明该物理内存将用于进程间通信（IPC）或图形 API 互操作（Graphics Interop），具体做法是将 `CUmemAllocationProp::requestedHandleTypes` 设置为对应平台的句柄类型位掩码。在 Windows 平台上，当 `CUmemAllocationProp::requestedHandleTypes` 设置为 `CU_MEM_HANDLE_TYPE_WIN32` 时，应用程序还必须在 `CUmemAllocationProp::win32HandleMetaData` 中提供一个 `LPSECURITYATTRIBUTES` 安全属性结构体，用以限定导出后的句柄可传递至哪些进程的作用域。

在尝试导出由 `cuMemCreate` 分配的内存之前，用户必须先按目标平台查询设备是否支持相应的句柄类型。以下代码示例展示了跨平台的句柄支持探测方式：

```cpp
int deviceSupportsIpcHandle;
#if defined(__linux__)
    cuDeviceGetAttribute(&deviceSupportsIpcHandle, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, device));
#else
    cuDeviceGetAttribute(&deviceSupportsIpcHandle, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED, device));
#endif
```

确认支持后，按对应平台正确配置 `CUmemAllocationProp::requestedHandleTypes` 字段：

```cpp
#if defined(__linux__)
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
#else
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_WIN32;
    prop.win32HandleMetaData = // Windows specific LPSECURITYATTRIBUTES attribute.
#endif
```
