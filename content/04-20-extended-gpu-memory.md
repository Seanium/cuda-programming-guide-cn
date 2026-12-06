**扩展 GPU 内存（Extended GPU Memory，EGM）**特性利用高带宽的 NVLink-C2C 互联，使单节点与多节点系统中的 GPU 均能高效访问全部系统内存。EGM 适用于集成式 CPU-GPU NVIDIA 系统（如 Grace Hopper 与 Grace Blackwell 架构），允许分配可供系统配置内任意 GPU 线程直接访问的物理内存。EGM 确保所有 GPU 都能以 GPU-GPU NVLink 或 NVLink-C2C 的高速速率访问这些内存资源。

![扩展 GPU 内存（EGM）与 NVLink-C2C / NVLink 跨节点系统内存访问架构：展示左节点 Hopper GPU 经由本地 NVLink-C2C 访问本地 Grace CPU LPDDR5X（Local CPU ← GPU）、经由 NVIDIA NVLink 织物访问对端 Hopper GPU HBM3（GPU → Peer GPU），以及经由 NVIDIA NVLink 织物与远端 NVLink-C2C 访问远端 Grace CPU LPDDR5X（GPU → Peer CPU）的三条硬件数据通路](/assets/images/egm-c2c-intro.png)

在这种架构配置中，本地主机内存访问通过本地高带宽 NVLink-C2C 完成；而对于远端内存访问，则会经由 GPU NVLink，且在访问远端 CPU 内存等场景下同时经过远端 NVLink-C2C。借助 EGM，GPU 线程获得了通过 NVSwitch 织物（NVSwitch Fabric）访问全部可用内存资源的能力，涵盖 CPU 直连内存（如 LPDDR5X）以及各卡的 HBM3 显存。

## 4.20.1. 预备知识（Preliminaries）

在深入介绍 EGM 相关的 API 变更之前，本节首先说明当前支持的系统拓扑、节点标识符分配方式、虚拟内存管理（VMM）的前置条件，以及专用于 EGM 的 CUDA 数据类型。

### 4.20.1.1. EGM 平台：系统拓扑（EGM Platforms: System topology）

目前，EGM 可在以下三类平台上启用：

1. **单节点单 GPU（Single-Node, Single-GPU）**：由一颗基于 Arm 架构的 CPU、CPU 直连内存以及一块 GPU 组成。CPU 与 GPU 之间通过高带宽 C2C（Chip-to-Chip，芯片间）互联直连。
2. **单节点多 GPU（Single-Node, Multi-GPU）**：由多颗各自配有直连内存的 Arm 架构 CPU，以及多块通过基于 NVLink 的网络相互连接的 GPU 组成。
3. **多节点多 GPU（Multi-Node, Multi-GPU）**：由两个或多个单节点系统（每个节点均符合上述 (1) 或 (2) 拓扑）通过基于 NVLink 的网络互联而成。

<div class="callout" markdown="1">
**注**：使用 `cgroups` 限制可用设备将会阻断经由 EGM 的路由，并引发严重的性能问题。请改用 `CUDA_VISIBLE_DEVICES` 环境变量控制设备可见性。
</div>

### 4.20.1.2. 节点插槽标识符：是什么？如何获取？（Socket Identifiers: What are they? How to access them?）

NUMA（Non-Uniform Memory Access，非统一内存访问）是一种用于多处理器计算机系统的内存架构，它将系统内存划分为多个节点，每个节点均拥有独立的处理器和本地内存。在此类系统中，NUMA 将整机划分为若干节点，并为每个节点分配唯一的标识符（`numaID`）。

EGM 直接使用操作系统分配的 NUMA 节点标识符。需要注意的是，**该标识符与 GPU 的设备序号（Device Ordinal）并不相同**，它关联的是距离该 GPU 最近的主机节点（Closest Host Node）。除操作系统既有查询方式外，用户还可以调用 `cuDeviceGetAttribute` 并传入 `CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID` 属性类型来获取对应主机节点的标识符（`numaID`），如下所示：

```cpp
int numaId;
cuDeviceGetAttribute(&numaId, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, deviceOrdinal);
```

### 4.20.1.3. 分配器与 EGM 支持（Allocators and EGM support）

将系统内存映射为 EGM 不会引发任何性能损失。事实上，访问被映射为 EGM 的远端插槽（Remote Socket）系统内存速度会更快，因为在 EGM 模式下，访存流量会被硬件保证经由 NVLink 链路路由。目前，`cuMemCreate` 与 `cudaMemPoolCreate` 两类分配器均已支持 EGM，只需在配置时传入对应的位置类型（Location Type）和 NUMA 标识符即可。

### 4.20.1.4. 现有 API 的内存管理扩展（Memory management extensions to current APIs）

目前，EGM 内存既可以通过虚拟内存管理（Virtual Memory，即 `cuMemCreate`）API 进行映射，也可以通过流有序内存分配器（Stream Ordered Memory，即 `cudaMemPoolCreate`）进行管理。用户需要自行负责物理内存的分配，并将其映射到所有插槽（Sockets）的虚拟内存地址空间中。

<div class="callout" markdown="1">
**注**：多节点多 GPU 平台需要借助进程间通信（IPC）完成句柄交换，因此建议读者参阅第 4.17 节（Interprocess Communication）。
</div>

<div class="callout" markdown="1">
**注**：为了更全面地理解相关底层机制，建议读者同时阅读本指南第 4.18 节（Virtual Memory Management）与第 4.3 节（Stream-Ordered Memory Allocation）。
</div>

为了使上述分配接口能够使用类 NUMA 节点标识符来指定内存分配位置，CUDA 新增了如下属性类型：

| CUDA 类型（CUDA Type） | 适用接口（Used with） |
| --- | --- |
| `CU_MEM_LOCATION_TYPE_HOST_NUMA` | 用于 `cuMemCreate` 的 `CUmemAllocationProp` |
| `cudaMemLocationTypeHostNuma` | 用于 `cudaMemPoolCreate` 的 `cudaMemPoolProps` |

<div class="callout" markdown="1">
**注**：有关 NUMA 相关的更多 CUDA 类型定义，请参阅《CUDA Driver API》与《CUDA Runtime Data Types》文档。
</div>

## 4.20.2. 使用 EGM 接口（Using the EGM Interface）

### 4.20.2.1. 单节点单 GPU（Single-Node, Single-GPU）

在单节点单 GPU 拓扑中，现有的任意 CUDA 主机内存分配器以及操作系统常规分配的系统内存，均可直接受益于高带宽 C2C 互联。对于用户而言，本地 EGM 访问在编程模型上与现有的主机内存分配完全一致。

<div class="callout" markdown="1">
**注**：有关内存分配器选择及页大小（Page Sizes）的更多调优建议，请参阅《NVIDIA 架构调优指南》（Tuning Guide）。
</div>

### 4.20.2.2. 单节点多 GPU（Single-Node, Multi-GPU）

在多 GPU 系统中，用户必须显式提供用于内存放置（Placement）的主机拓扑信息。如前所述，使用 NUMA 节点 ID 来表达主机位置是最自然的方式，EGM 正是遵循这一设计。因此，用户应先调用 `cuDeviceGetAttribute` 获取距离目标 GPU 最近的 NUMA 节点 ID（参见第 4.20.1.2 节），随后即可通过 VMM（虚拟内存管理）API 或 CUDA 内存池（CUDA Memory Pool）分配并管理 EGM 内存。

#### 4.20.2.2.1. 使用 VMM API（Using VMM APIs）

使用虚拟内存管理（VMM）API 分配内存的第一步，是创建作为底层支撑的物理内存块（详情参阅本指南“虚拟内存管理”一节）。在 EGM 分配中，用户必须显式将位置类型（`location.type`）指定为 `CU_MEM_LOCATION_TYPE_HOST_NUMA`，并将位置标识符（`location.id`）设为 `numaId`。此外，EGM 内存分配的大小必须对齐到当前平台要求的分配粒度（Granularity）。以下代码展示了如何使用 `cuMemCreate` 分配 EGM 物理内存：

```cpp
CUmemAllocationProp prop{};
prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
prop.location.id = numaId;
size_t granularity = 0;
cuMemGetAllocationGranularity(&granularity, &prop, MEM_ALLOC_GRANULARITY_MINIMUM);
size_t padded_size = ROUND_UP(size, granularity);
CUmemGenericAllocationHandle allocHandle;
cuMemCreate(&allocHandle, padded_size, &prop, 0);
```

物理内存分配完成后，需要预留一段虚拟地址空间并将其映射到设备指针。这两个步骤与普通 VMM 用法一致，没有 EGM 专属的接口变动：

```cpp
CUdeviceptr dptr;
cuMemAddressReserve(&dptr, padded_size, 0, 0, 0);
cuMemMap(dptr, padded_size, 0, allocHandle, 0);
```

最后，用户必须显式设置已映射虚拟地址范围的访问保护权限；否则，访问该映射空间将直接导致程序崩溃。与物理内存分配类似，用户需要将主机端访问描述符的位置类型设为 `CU_MEM_LOCATION_TYPE_HOST_NUMA`，并将位置 ID 设为 `numaId`。以下代码段分别为主机 NUMA 节点和当前 GPU 创建访问描述符，从而赋予两者对该映射内存的读写权限：

```cpp
CUmemAccessDesc accessDesc[2]{{}};
accessDesc[0].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
accessDesc[0].location.id = numaId;
accessDesc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
accessDesc[1].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
accessDesc[1].location.id = currentDev;
accessDesc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
cuMemSetAccess(dptr, size, accessDesc, 2);
```

#### 4.20.2.2.2. 使用 CUDA 内存池（Using CUDA Memory Pool）

要通过内存池定义 EGM，用户可以在指定的 NUMA 节点上创建内存池，并向对端设备授予访问权限。在此情形下，用户必须显式将 `location.type` 设为 `cudaMemLocationTypeHostNuma`，并将 `location.id` 设为 `numaId`。以下代码段展示了如何调用 `cudaMemPoolCreate` 创建 EGM 内存池：

```cpp
cudaSetDevice(homeDevice);
cudaMemPoolProps props{};
props.allocType = cudaMemAllocationTypePinned;
props.location.type = cudaMemLocationTypeHostNuma;
props.location.id = numaId;
cudaMemPoolCreate(&memPool, &props);
```

此外，对于直连的对端访问（Direct Connect Peer Access），可以直接使用现有的对端授权 API `cudaMemPoolSetAccess`。以下示例向 `accessingDevice` 授予该内存池的读写访问权限：

```cpp
cudaMemAccessDesc desc{};
desc.flags = cudaMemAccessFlagsProtReadWrite;
desc.location.type = cudaMemLocationTypeDevice;
desc.location.id = accessingDevice;
cudaMemPoolSetAccess(memPool, &desc, 1);
```

完成内存池创建并配置好访问权限后，用户即可将该内存池绑定至 `residentDevice`，并通过 `cudaMallocAsync` 启动流有序异步内存分配：

```cpp
cudaDeviceSetMemPool(residentDevice, memPool);
cudaMallocAsync(&ptr, size, memPool, stream);
```

<div class="callout" markdown="1">
**注**：EGM 采用 **2 MB 页（2MB Pages）**进行映射。因此，当应用程序访问极大规模的 EGM 内存分配时，可能会遭遇更多的 TLB 缺失（TLB Misses）。
</div>

### 4.20.2.3. 多节点多 GPU（Multi-Node, Multi-GPU）

除物理内存分配本身的位置属性外，多节点场景下的远端对端访问没有 EGM 专属的协议改动，完全遵循标准 CUDA 进程间通信（IPC）协议（有关 IPC 的完整细节请参阅本指南 IPC 章节）。

用户应通过 `cuMemCreate` 分配物理内存，同样需显式指定 `CU_MEM_LOCATION_TYPE_HOST_NUMA` 作为位置类型及 `numaId` 作为位置标识符；同时，必须在 `requestedHandleTypes` 中额外指定 `CU_MEM_HANDLE_TYPE_FABRIC` 作为所请求的跨节点可共享句柄类型。以下代码段展示了在 **节点 A（Node A）** 上分配可跨织物共享的 EGM 物理内存：

```cpp
CUmemAllocationProp prop{};
prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
prop.location.id = numaId;
size_t granularity = 0;
cuMemGetAllocationGranularity(&granularity, &prop,
                              MEM_ALLOC_GRANULARITY_MINIMUM);
size_t padded_size = ROUND_UP(size, granularity);
size_t page_size = ...;
assert(padded_size % page_size == 0);
CUmemGenericAllocationHandle allocHandle;
cuMemCreate(&allocHandle, padded_size, &prop, 0);
```

使用 `cuMemCreate` 创建物理分配句柄后，用户可以调用 `cuMemExportToShareableHandle` 将该句柄导出，并准备发送给另一节点 **节点 B（Node B）**：

```cpp
cuMemExportToShareableHandle(&fabricHandle, allocHandle,
                             CU_MEM_HANDLE_TYPE_FABRIC, 0);
// At this point, fabricHandle should be sent to Node B via TCP/IP.
```

在 **节点 B** 上，可通过 `cuMemImportFromShareableHandle` 导入该织物句柄，此后将其视为标准的织物内存句柄（Fabric Handle）处理：

```cpp
// At this point, fabricHandle should be received from Node A via TCP/IP.
CUmemGenericAllocationHandle allocHandle;
cuMemImportFromShareableHandle(&allocHandle, &fabricHandle,
                               CU_MEM_HANDLE_TYPE_FABRIC);
```

句柄在节点 B 完成导入后，用户即可按照常规 VMM 流程在本地预留虚拟地址空间并执行映射：

```cpp
size_t granularity = 0;
cuMemGetAllocationGranularity(&granularity, &prop,
                              MEM_ALLOC_GRANULARITY_MINIMUM);
size_t padded_size = ROUND_UP(size, granularity);
size_t page_size = ...;
assert(padded_size % page_size == 0);
CUdeviceptr dptr;
cuMemAddressReserve(&dptr, padded_size, 0, 0, 0);
cuMemMap(dptr, padded_size, 0, allocHandle, 0);
```

作为最后一步，用户应为节点 B 上的每一块本地 GPU 授予相应的访问权限。以下代码示例向节点 B 上的全部 8 块本地 GPU 授予读写权限：

```cpp
// Give all 8 local GPUs access to exported EGM memory located on Node A.
CUmemAccessDesc accessDesc[8];
for (int i = 0; i < 8; i++) {
   accessDesc[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
   accessDesc[i].location.id = i;
   accessDesc[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
}
cuMemSetAccess(dptr, size, accessDesc, 8);
```

<div class="callout" markdown="1">
**注**：此处展示的跨节点共享模型属于**以地址为中心（Address-Centric）**的范式：导入的内存分配被直接映射到本地虚拟地址空间，GPU 线程通过普通的 Load/Store 指令即可访问。对于通过 NVLink 织物互联的 GPU，**计算织物传输（Compute Fabric Transport）**提供了一种**以资源为中心（Resource-Centric）**的替代方案——它不再依赖映射后的虚拟地址，而是针对具名的**逻辑端点（Logical Endpoint）**发起异步织物传输操作。该方案会为每次操作报告显式的完成状态（Explicit Per-Operation Completion Status），因此特别适合关注织物级故障恢复（Fabric-Error Recovery）的超大规模织物集群。
</div>
