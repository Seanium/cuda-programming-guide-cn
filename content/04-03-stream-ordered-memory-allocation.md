使用传统的 `cudaMalloc` 和 `cudaFree` 管理显存分配会导致 GPU 在所有正在执行的 CUDA 流（Stream）之间强制同步。本节完整译介 NVIDIA CUDA 编程指南第 4.3 节——**流有序内存分配器（Stream-Ordered Memory Allocator）**，涵盖 `cudaMallocAsync` / `cudaFreeAsync` 异步生命周期语义、显式与默认内存池（`cudaMemPool_t`）、多 GPU 跨卡访问控制、跨进程 IPC 安全共享、物理页缓存阈值（`cudaMemPoolAttrReleaseThreshold`）、跨流复用策略以及若干关键补充规范。

## 4.3.1. 简介（Introduction）

使用 `cudaMalloc` 和 `cudaFree` 管理内存分配会导致 GPU 在所有正在执行的 CUDA 流之间执行同步。流有序内存分配器使应用程序能够将内存的分配和释放操作与提交到 CUDA 流中的其他工作（例如核函数启动和异步内存拷贝）按流顺序编排。通过利用流有序语义来复用内存分配，应用程序的内存利用率得以显著提升。该分配器还允许应用程序控制其内存缓存行为：当设置了合适的释放阈值（Release Threshold）后，若应用程序愿意接受更大的显存占用，缓存机制便能避免分配器向操作系统发起开销高昂的系统调用。此外，该分配器还支持在进程之间简单且安全地共享显存分配。

流有序内存分配器具有以下核心优势：

- 减少编写自定义内存管理抽象的需求，并使确有需要的应用更容易构建高性能的自定义内存管理方案。
- 支持多个函数库共享由驱动程序统一管理的公共内存池，从而降低冗余的内存消耗。
- 允许驱动程序基于对分配器及其他流管理 API 的全局感知执行底层优化。

<div class="callout" markdown="1">
**注**：自 CUDA 11.3 起，Nsight Compute 和新一代 CUDA 调试器（Next-Gen CUDA Debugger）均已原生感知流有序内存分配器。
</div>

## 4.3.2. 内存管理（Memory Management）

`cudaMallocAsync` 和 `cudaFreeAsync` 是实现流有序内存管理的核心 API。`cudaMallocAsync` 返回一段显存分配，`cudaFreeAsync` 则释放一段显存分配。两个 API 均接受流参数（Stream Argument），用于定义该内存分配何时变为可用以及何时停止可用。这些函数使内存操作能够绑定到特定的 CUDA 流上，从而在不阻塞主机（Host）或其他流的前提下完成执行。通过避免 `cudaMalloc` 和 `cudaFree` 带来的高开销同步，应用程序的整体性能可以得到明显提升。

进一步地，这些 API 可与内存池（Memory Pools）结合使用以获得更高的性能收益。内存池负责管理和复用大块内存，以实现更高效的分配与释放；在内存分配操作频繁的场景下，内存池有助于降低分配开销、减少内存碎片并提升系统吞吐。

### 4.3.2.1. 分配内存（Allocating Memory）

`cudaMallocAsync` 函数会在 GPU 上触发与特定 CUDA 流绑定的异步内存分配。它允许内存分配在不阻塞主机或其他流的情况下进行，从而消除代价高昂的同步操作。

<div class="callout" markdown="1">
**注**：在决定内存分配驻留在哪台设备时，`cudaMallocAsync` 会忽略当前线程绑定的设备或上下文（Current Device/Context）；相反，`cudaMallocAsync` 依据显式指定的内存池或传入的 CUDA 流来确定目标设备。
</div>

以下代码清单展示了一个最基本的使用模式：在同一 CUDA 流中分配内存、使用该内存，随后将其异步释放回同一流中。

```cpp
void *ptr;
size_t size = 512;
cudaMallocAsync(&ptr, size, cudaStreamPerThread);
// do work using the allocation
kernel<<<..., cudaStreamPerThread>>>(ptr, ...);
// An asynchronous free can be specified without synchronizing the cpu and GPU
cudaFreeAsync(ptr, cudaStreamPerThread);
```

<div class="callout" markdown="1">
**注**：当从执行分配操作之外的其他 CUDA 流访问该内存分配时，用户必须保证访问发生在分配操作完成之后，否则将导致未定义行为（Undefined Behavior）。
</div>

### 4.3.2.2. 释放内存（Freeing Memory）

`cudaFreeAsync()` 以流有序的方式异步释放设备内存，即释放操作被指派到指定的 CUDA 流中执行，不会阻塞主机或其他流。

用户必须确保释放操作发生在分配操作以及对该内存的一切使用完成之后。在释放操作启动后再访问该内存，将导致未定义行为。

应当使用事件（Events）和/或流同步操作来保证其他流对该内存的所有访问均在释放操作启动前完成，如下例所示：

```cpp
cudaMallocAsync(&ptr, size, stream1);
cudaEventRecord(event1, stream1);
//stream2 must wait for the allocation to be ready before accessing
cudaStreamWaitEvent(stream2, event1);
kernel<<<..., stream2>>>(ptr, ...);
cudaEventRecord(event2, stream2);
// stream3 must wait for stream2 to finish accessing the allocation before
// freeing the allocation
cudaStreamWaitEvent(stream3, event2);
cudaFreeAsync(ptr, stream3);
```

通过 `cudaMalloc()` 分配的内存可以使用 `cudaFreeAsync()` 释放。与上述规则相同，在释放操作开始前，所有对该内存的访问都必须已经完成。

```cpp
cudaMalloc(&ptr, size);
kernel<<<..., stream>>>(ptr, ...);
cudaFreeAsync(ptr, stream);
```

同样地，通过 `cudaMallocAsync` 分配的内存也可以使用 `cudaFree()` 释放。当通过 `cudaFree()` API 释放此类内存分配时，**驱动程序会假设所有对该分配的访问均已完成，且不会执行任何额外的同步操作**。用户可以通过 `cudaStreamQuery`、`cudaStreamSynchronize`、`cudaEventQuery`、`cudaEventSynchronize` 或 `cudaDeviceSynchronize` 来确保相关的异步工作已经完成，避免 GPU 在内存释放后继续访问该区域。

```cpp
cudaMallocAsync(&ptr, size,stream);
kernel<<<..., stream>>>(ptr, ...);
// synchronize is needed to avoid prematurely freeing the memory
cudaStreamSynchronize(stream);
cudaFree(ptr);
```

## 4.3.3. 内存池（Memory Pools）

内存池封装了虚拟地址（Virtual Address）与物理内存（Physical Memory）资源，并依据池的属性与配置对其进行分配和管理。内存池最核心的特征在于其所管理内存的类型（Kind）和物理驻留位置（Location）。

所有对 `cudaMallocAsync` 的调用均从某个内存池中获取资源。若未显式指定内存池，`cudaMallocAsync` 将使用传入流所属设备的**当前内存池（Current Memory Pool）**。设备的当前内存池可通过 `cudaDeviceSetMempool` 设置，并通过 `cudaDeviceGetMempool` 查询。每台设备都拥有一个默认内存池（Default Memory Pool），在未调用 `cudaDeviceSetMempool` 时处于激活状态。

`cudaMallocFromPoolAsync` 以及 `cudaMallocAsync` 的 C++ 重载版本允许用户在不修改设备当前内存池的情况下，为单次分配显式指定目标内存池。`cudaDeviceGetDefaultMempool` 和 `cudaMemPoolCreate` 返回内存池句柄；`cudaMemPoolSetAttribute` 和 `cudaMemPoolGetAttribute` 用于控制和查询内存池属性。

<div class="callout" markdown="1">
**注**：设备的当前内存池必定位于该设备本地。因此，在不显式指定内存池的情况下调用分配接口，所得到的内存分配始终驻留在传入流所属的设备上。
</div>

### 4.3.3.1. 默认/隐式内存池（Default/Implicit Pools）

调用 `cudaDeviceGetDefaultMempool` 可以获取指定设备的默认内存池。从设备默认内存池中分配得到的内存，是驻留在该设备上的不可迁移设备内存（Non-migratable Device Allocation），且始终可从该设备直接访问。默认内存池的跨设备可访问性可以通过 `cudaMemPoolSetAccess` 修改，并通过 `cudaMemPoolGetAccess` 查询。由于默认内存池无需显式创建，有时也被称为**隐式内存池（Implicit Pools）**。设备的默认内存池**不支持 IPC（进程间通信）**。

### 4.3.3.2. 显式内存池（Explicit Pools）

`cudaMemPoolCreate` 用于创建显式内存池。这使应用程序能够为其内存分配请求超出默认/隐式内存池范围的特性，例如 IPC 共享能力、最大池容量限制，或在受支持平台上将内存驻留在特定的 CPU NUMA 节点等。

```cpp
// create a pool similar to the implicit pool on device 0
int device = 0;
cudaMemPoolProps poolProps = { };
poolProps.allocType = cudaMemAllocationTypePinned;
poolProps.location.id = device;
poolProps.location.type = cudaMemLocationTypeDevice;

cudaMemPoolCreate(&memPool, &poolProps));
```

以下代码片段演示了如何在有效的 CPU NUMA 节点上创建一个支持 IPC 共享的内存池：

```cpp
// create a pool resident on a CPU NUMA node that is capable of IPC sharing (via a file descriptor).
int cpu_numa_id = 0;
cudaMemPoolProps poolProps = { };
poolProps.allocType = cudaMemAllocationTypePinned;
poolProps.location.id = cpu_numa_id;
poolProps.location.type = cudaMemLocationTypeHostNuma;
poolProps.handleType = cudaMemHandleTypePosixFileDescriptor;

cudaMemPoolCreate(&ipcMemPool, &poolProps));
```

> **译注（官方代码勘误）**：上述两段官方原版示例中末尾多出一个右括号 `));`，且第二段结构体成员字段名在 CUDA 头文件中为 `poolProps.handleTypes`（复数形式，参见 4.3.3.4.1 节）。实际编译时应修正为 `cudaMemPoolCreate(&memPool, &poolProps);` 及 `poolProps.handleTypes = cudaMemHandleTypePosixFileDescriptor;`。

### 4.3.3.3. 多 GPU 支持下的设备可访问性（Device Accessibility for Multi-GPU Support）

与虚拟内存管理（VMM）API 所控制的内存访问权限类似，内存池分配的设备可访问性**并不遵循** `cudaDeviceEnablePeerAccess` 或 `cuCtxEnablePeerAccess` 的设置。对于内存池而言，必须通过 `cudaMemPoolSetAccess` API 来修改哪些设备可以访问该池中的内存分配。默认情况下，内存分配仅可被其物理驻留设备访问，且该驻留设备的访问权限无法撤销。要启用其他设备对该内存池的访问，访问方设备必须具备与内存池驻留设备之间的点对点（Peer-to-Peer）访问能力，这一点可通过 `cudaDeviceCanAccessPeer` 进行验证。若未检查点对点能力直接调用 `cudaMemPoolSetAccess`，该调用可能会返回 `cudaErrorInvalidDevice`。但需特别注意：**如果该内存池尚未进行过任何分配，即使两台设备不支持 Peer 访问，`cudaMemPoolSetAccess` 也可能返回成功，并在下一次从该池分配内存时触发失败**。

值得注意的是，`cudaMemPoolSetAccess` 会作用于该内存池中的**所有**内存分配（包括已存在的和未来分配的），而不仅仅影响后续分配。同理，`cudaMemPoolGetAccess` 返回的访问权限也适用于池内所有分配。官方不建议针对某台 GPU 频繁变更内存池的可访问性设置——一旦某个内存池对某台 GPU 开放了访问权限，理想做法是在该内存池的整个生命周期内保持该访问权限不变。

```cpp
// snippet showing usage of cudaMemPoolSetAccess:
cudaError_t setAccessOnDevice(cudaMemPool_t memPool, int residentDevice,
              int accessingDevice) {
    cudaMemAccessDesc accessDesc = {};
    accessDesc.location.type = cudaMemLocationTypeDevice;
    accessDesc.location.id = accessingDevice;
    accessDesc.flags = cudaMemAccessFlagsProtReadWrite;

    int canAccess = 0;
    cudaError_t error = cudaDeviceCanAccessPeer(&canAccess, accessingDevice,
              residentDevice);
    if (error != cudaSuccess) {
        return error;
    } else if (canAccess == 0) {
        return cudaErrorPeerAccessUnsupported;
    }

    // Make the address accessible
    return cudaMemPoolSetAccess(memPool, &accessDesc, 1);
}
```

### 4.3.3.4. 为内存池启用 IPC（Enabling Memory Pools for IPC）

内存池可以启用进程间通信（IPC），从而实现进程之间简单、高效且安全的 GPU 显存共享。CUDA 的 IPC 内存池提供与 CUDA 虚拟内存管理（VMM）API 同等级别的安全保障。

通过内存池在进程间共享显存包含两个步骤：第一步，进程之间首先共享对**内存池本身**的访问权限；第二步，共享来自该内存池的**具体内存分配**。第一步用于建立并强制执行安全边界；第二步用于协调各进程中所使用的虚拟地址以及映射在导入进程中何时生效。

#### 4.3.3.4.1. 创建与共享 IPC 内存池（Creating and Sharing IPC Memory Pools）

共享内存池访问权限的流程如下：通过 `cudaMemPoolExportToShareableHandle()` 获取指向该内存池的操作系统原生句柄（OS-native Handle），利用操作系统原生的 IPC 机制（如 Unix Domain Socket 的 `SCM_RIGHTS`）将该句柄传递至导入进程，再由导入进程调用 `cudaMemPoolImportFromShareableHandle()` 创建导入内存池。要使 `cudaMemPoolExportToShareableHandle` 成功执行，内存池在创建时必须在其属性结构体中指定所需的句柄类型。

关于如何在进程间传递 OS 原生句柄，请参考官方 CUDA Samples。其余核心流程见如下代码片段：

```cpp
// in exporting process
// create an exportable IPC capable pool on device 0
cudaMemPoolProps poolProps = { };
poolProps.allocType = cudaMemAllocationTypePinned;
poolProps.location.id = 0;
poolProps.location.type = cudaMemLocationTypeDevice;

// Setting handleTypes to a non zero value will make the pool exportable (IPC capable)
poolProps.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

cudaMemPoolCreate(&memPool, &poolProps));

// FD based handles are integer types
int fdHandle = 0;

// Retrieve an OS native handle to the pool.
// Note that a pointer to the handle memory is passed in here.
cudaMemPoolExportToShareableHandle(&fdHandle,
             memPool,
             CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
             0);

// The handle must be sent to the importing process with the appropriate
// OS-specific APIs.
```

```cpp
// in importing process
 int fdHandle;
// The handle needs to be retrieved from the exporting process with the
// appropriate OS-specific APIs.
// Create an imported pool from the shareable handle.
// Note that the handle is passed by value here.
cudaMemPoolImportFromShareableHandle(&importedMemPool,
          (void*)fdHandle,
          CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
          0);
```

> **译注（官方代码勘误）**：Runtime API 中对应的枚举常量为 `cudaMemHandleTypePosixFileDescriptor`（与 Driver API 的 `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR` 数值等价），且导入时将 `int` 强转为 `void*` 建议使用 `(void*)(uintptr_t)fdHandle` 以避免 64 位编译器告警。

#### 4.3.3.4.2. 在导入进程中设置访问权限（Set Access in the Importing Process）

导入内存池初始时仅可从其物理驻留设备访问，**不会继承**导出进程设置的任何跨设备访问权限。因此，导入进程必须针对计划访问该显存的每一台 GPU 调用 `cudaMemPoolSetAccess` 以启用访问。

如果导入的内存池归属于一台对导入进程不可见的设备（例如被 `CUDA_VISIBLE_DEVICES` 屏蔽），用户同样必须调用 `cudaMemPoolSetAccess` 来开启目标可见 GPU 对该池中内存分配的访问权限（参见 4.3.3.3 节）。

#### 4.3.3.4.3. 从导出池创建与共享内存分配（Creating and Sharing Allocations from an Exported Pool）

一旦内存池完成共享，导出进程通过 `cudaMallocAsync()` 在该池上创建的分配即可共享给所有已导入该池的进程。由于安全策略已在内存池层面建立并验证，操作系统无需为单个池内分配执行额外的安全账本维护。换言之，导入单次分配所需的不透明数据结构 `cudaMemPoolPtrExportData` 可通过**任意机制**（如普通共享内存、管道或套接字）发送给导入进程。

尽管导出和导入内存分配的操作本身无需与执行分配的流进行任何同步，导入进程在访问该内存分配时仍必须遵守与导出进程相同的流有序规则——具体而言，对内存分配的访问必须发生在导出进程分配流中的分配操作执行之后。下面两段代码演示了如何使用 `cudaMemPoolExportPointer()` 与 `cudaMemPoolImportPointer()` 共享内存分配，并借助 CUDA IPC 事件确保导入进程在分配就绪之前不会访问该显存：

```cpp
// preparing an allocation in the exporting process
cudaMemPoolPtrExportData exportData;
cudaEvent_t readyIpcEvent;
cudaIpcEventHandle_t readyIpcEventHandle;

// ipc event for coordinating between processes
// cudaEventInterprocess flag makes the event an ipc event
// cudaEventDisableTiming  is set for performance reasons

cudaEventCreate(&readyIpcEvent, cudaEventDisableTiming | cudaEventInterprocess)

// allocate from the exporting mem pool
cudaMallocAsync(&ptr, size,exportMemPool, stream);

// event for sharing when the allocation is ready.
cudaEventRecord(readyIpcEvent, stream);
cudaMemPoolExportPointer(&exportData, ptr);
cudaIpcGetEventHandle(&readyIpcEventHandle, readyIpcEvent);

// Share IPC event and pointer export data with the importing process using
//  any mechanism. Here we copy the data into shared memory
shmem->ptrData = exportData;
shmem->readyIpcEventHandle = readyIpcEventHandle;
// signal consumers data is ready
```

```cpp
// Importing an allocation
cudaMemPoolPtrExportData *importData = &shmem->prtData;
cudaEvent_t readyIpcEvent;
cudaIpcEventHandle_t *readyIpcEventHandle = &shmem->readyIpcEventHandle;

// Need to retrieve the ipc event handle and the export data from the
// exporting process using any mechanism.  Here we are using shmem and just
// need synchronization to make sure the shared memory is filled in.

cudaIpcOpenEventHandle(&readyIpcEvent, readyIpcEventHandle);

// import the allocation. The operation does not block on the allocation being ready.
cudaMemPoolImportPointer(&ptr, importedMemPool, importData);

// Wait for the prior stream operations in the allocating stream to complete before
// using the allocation in the importing process.
cudaStreamWaitEvent(stream, readyIpcEvent);
kernel<<<..., stream>>>(ptr, ...);
```

释放跨进程共享的内存分配时，**必须在导出进程释放之前，先在导入进程中将其释放**。以下代码演示了如何使用 CUDA IPC 事件来协调两个进程中 `cudaFreeAsync` 操作之间的先后顺序。显然，一旦导入进程执行了释放操作，导入进程便不再允许访问该分配。需要注意的是，两个进程中也同样可以使用 `cudaFree` 释放该分配，且除了 CUDA IPC 事件之外也可以使用其他流同步 API 来保证顺序。

```cpp
// The free must happen in importing process before the exporting process
kernel<<<..., stream>>>(ptr, ...);

// Last access in importing process
cudaFreeAsync(ptr, stream);

// Access not allowed in the importing process after the free
cudaIpcEventRecord(finishedIpcEvent, stream);
```

```cpp
// Exporting process
// The exporting process needs to coordinate its free with the stream order
// of the importing process’s free.
cudaStreamWaitEvent(stream, finishedIpcEvent);
kernel<<<..., stream>>>(ptrInExportingProcess, ...);

// The free in the importing process doesn’t stop the exporting process
// from using the allocation.
cudFreeAsync(ptrInExportingProcess,stream);
```

> **译注（官方代码勘误）**：上面四段官方原版代码中存在几处拼写小瑕疵：`cudaEventCreate(...)` 末尾缺少分号、`cudaMallocFromPoolAsync(&ptr, size, exportMemPool, stream)` 在 C++ 中通过重载也可写作 `cudaMallocAsync`、`shmem->prtData` 应为 `shmem->ptrData`、`cudaIpcOpenEventHandle` 第二参数应按值传入 `*readyIpcEventHandle`、`cudaIpcEventRecord` 实际 API 名称为 `cudaEventRecord`、`cudFreeAsync` 应为 `cudaFreeAsync`。

#### 4.3.3.4.4. IPC 导出池限制（IPC Export Pool Limitations）

IPC 内存池当前不支持将物理内存块归还给操作系统。因此，`cudaMemPoolTrimTo` API 对 IPC 导出池不产生任何效果，且 `cudaMemPoolAttrReleaseThreshold` 实际上会被忽略。该行为由驱动程序而非运行时（Runtime）控制，未来驱动更新可能会改变此限制。

#### 4.3.3.4.5. IPC 导入池限制（IPC Import Pool Limitations）

禁止直接从导入内存池进行分配：具体而言，导入内存池不能被设为设备当前内存池，也不能传入 `cudaMallocFromPoolAsync` API。因此，内存分配复用策略属性对导入内存池没有意义。

与 IPC 导出池一样，IPC 导入池当前也不支持将物理内存块归还给操作系统。

此外，针对导入内存池的资源使用统计属性查询，仅反映当前进程所导入的分配及其关联的物理内存。

## 4.3.4. 最佳实践与调优（Best Practices and Tuning）

### 4.3.4.1. 查询支持情况（Query for Support）

应用程序可以通过调用 `cudaDeviceGetAttribute()` 并传入设备属性 `cudaDevAttrMemoryPoolsSupported` 来查询目标设备是否支持流有序内存分配器。

IPC 内存池支持情况可通过 `cudaDevAttrMemoryPoolSupportedHandleTypes` 设备属性查询。该属性于 CUDA 11.3 引入，旧版本驱动在查询该属性时会返回 `cudaErrorInvalidValue`。

```cpp
int driverVersion = 0;
int deviceSupportsMemoryPools = 0;
int poolSupportedHandleTypes = 0;
cudaDriverGetVersion(&driverVersion);
if (driverVersion >= 11020) {
    cudaDeviceGetAttribute(&deviceSupportsMemoryPools,
                           cudaDevAttrMemoryPoolsSupported, device);
}
if (deviceSupportsMemoryPools != 0) {
    // `device` supports the Stream-Ordered Memory Allocator
}

if (driverVersion >= 11030) {
    cudaDeviceGetAttribute(&poolSupportedHandleTypes,
              cudaDevAttrMemoryPoolSupportedHandleTypes, device);
}
if (poolSupportedHandleTypes & cudaMemHandleTypePosixFileDescriptor) {
   // Pools on the specified device can be created with posix file descriptor-based IPC
}
```

在查询前先检查驱动版本号可以避免在尚未定义该属性的旧驱动上触发 `cudaErrorInvalidValue` 错误；若不提前检查，也可通过调用 `cudaGetLastError` 清除该错误状态。

### 4.3.4.2. 物理页缓存行为（Physical Page Caching Behavior）

默认情况下，流有序分配器会尽量最小化内存池所持有的物理内存总量（即默认释放阈值为 0）。为了尽量减少向操作系统申请和释放物理内存的系统调用，应用程序必须为每个内存池配置合适的常驻内存占用，这通过释放阈值属性 **`cudaMemPoolAttrReleaseThreshold`** 来实现。

释放阈值定义了内存池在尝试将内存归还给操作系统之前所允许保留的内存字节数。当内存池持有的空闲物理内存超过该阈值时，分配器将在下一次调用流同步（Stream Synchronize）、事件同步（Event Synchronize）或设备同步（Device Synchronize）时尝试将超出部分的物理内存释放回操作系统。将释放阈值设置为 `UINT64_MAX` 可以防止驱动程序在每次同步后尝试缩减内存池。

```cpp
Cuuint64_t setVal = UINT64_MAX;
cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, &setVal);
```

对于将 `cudaMemPoolAttrReleaseThreshold` 设得足够高（以致基本禁用自动收缩）的应用程序，如果希望在阶段切换时主动缩减内存池的物理占用，可以调用 **`cudaMemPoolTrimTo`**。在缩减内存池占用时，`minBytesToKeep` 参数允许应用指定需要继续保留的最小内存字节数（例如下一执行阶段预计仍需使用的显存容量）。

```cpp
Cuuint64_t setVal = UINT64_MAX;
cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, &setVal);

// application phase needing a lot of memory from the stream-ordered allocator
for (i=0; i<10; i++) {
    for (j=0; j<10; j++) {
        cudaMallocAsync(&ptrs[j],size[j], stream);
    }
    kernel<<<...,stream>>>(ptrs,...);
    for (j=0; j<10; j++) {
        cudaFreeAsync(ptrs[j], stream);
    }
}

// Process does not need as much memory for the next phase.
// Synchronize so that the trim operation will know that the allocations are no
// longer in use.
cudaStreamSynchronize(stream);
cudaMemPoolTrimTo(mempool, 0);

// Some other process/allocation mechanism can now use the physical memory
// released by the trimming operation.
```

> **译注（官方代码勘误）**：上述两段官方原版代码中的类型名 `Cuuint64_t` 应为 `uint64_t`（或 `cuuint64_t`），且第二段变量名 `mempool` 应与上文 `memPool` 保持大小写一致。

### 4.3.4.3. 资源使用统计（Resource Usage Statistics）

查询内存池的 `cudaMemPoolAttrReservedMemCurrent` 属性可获取该内存池当前占用的**物理 GPU 内存总字节数**。查询 `cudaMemPoolAttrUsedMemCurrent` 属性则返回当前已从池中分配出去、且**尚不可被复用**的内存总大小。

以 `cudaMemPoolAttr*MemHigh` 命名的属性是高水位线（Watermarks），记录自上次重置以来对应 `cudaMemPoolAttr*MemCurrent` 属性达到的峰值。通过调用 `cudaMemPoolSetAttribute` API 将其设为 0，可将这些高水位线重置为当前值。

```cpp
// sample helper functions for getting the usage statistics in bulk
struct usageStatistics {
    cuuint64_t reserved;
    cuuint64_t reservedHigh;
    cuuint64_t used;
    cuuint64_t usedHigh;
};

void getUsageStatistics(cudaMemoryPool_t memPool, struct usageStatistics *statistics)
{
    cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrReservedMemCurrent, statistics->reserved);
    cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrReservedMemHigh, statistics->reservedHigh);
    cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrUsedMemCurrent, statistics->used);
    cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrUsedMemHigh, statistics->usedHigh);
}

// resetting the watermarks will make them take on the current value.
void resetStatistics(cudaMemoryPool_t memPool)
{
    cuuint64_t value = 0;
    cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReservedMemHigh, &value);
    cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrUsedMemHigh, &value);
}
```

> **译注（官方代码勘误）**：官方原版示例中的句柄类型应为 `cudaMemPool_t`，且 `cudaMemPoolGetAttribute` 第三参数需传入输出变量的指针，即 `&statistics->reserved`、`&statistics->reservedHigh`、`&statistics->used`、`&statistics->usedHigh`。

### 4.3.4.4. 内存复用策略（Memory Reuse Policies）

在响应一次新的内存分配请求时，驱动程序会优先尝试复用先前通过 `cudaFreeAsync()` 释放的内存，而非立刻向操作系统申请新的物理内存。例如，在某条 CUDA 流中被释放的内存，可以立即被同一条流上的后续分配请求复用；而当某条流与 CPU 完成同步后，该流先前释放的内存将可供**任意 CUDA 流**上的分配请求复用。复用策略同时适用于默认内存池和显式内存池。

流有序分配器提供了若干可控的分配复用策略，分别由以下三个内存池属性控制：`cudaMemPoolReuseFollowEventDependencies`、`cudaMemPoolReuseAllowOpportunistic` 以及 `cudaMemPoolReuseAllowInternalDependencies`。这些策略均可通过 `cudaMemPoolSetAttribute` 开启或关闭。请注意，升级至更新版本的 CUDA 驱动程序可能会更改、增强、扩充或重新排列复用策略的尝试优先级顺序。

#### 4.3.4.4.1. `cudaMemPoolReuseFollowEventDependencies`

在向操作系统申请更多物理 GPU 内存之前，分配器会检查由 CUDA 事件建立的流间依赖图，并尝试复用在其他流中已释放且存在前置事件依赖的内存块。

```cpp
cudaMallocAsync(&ptr, size, originalStream);
kernel<<<..., originalStream>>>(ptr, ...);
cudaFreeAsync(ptr, originalStream);
cudaEventRecord(event,originalStream);

// waiting on the event that captures the free in another stream
// allows the allocator to reuse the memory to satisfy
// a new allocation request in the other stream when
// cudaMemPoolReuseFollowEventDependencies is enabled.
cudaStreamWaitEvent(otherStream, event);
cudaMallocAsync(&ptr2, size, otherStream);
```

#### 4.3.4.4.2. `cudaMemPoolReuseAllowOpportunistic`

当开启 `cudaMemPoolReuseAllowOpportunistic` 策略时，分配器会检查已提交释放操作的内存块，判断其流有序释放语义是否已在 GPU 上实际满足（例如原流在硬件上的执行进度是否已经越过了该释放操作点）。当该策略被禁用时，分配器依然会复用在流与 CPU 同步后变为可用的内存；此外，禁用本策略不会阻止 `cudaMemPoolReuseFollowEventDependencies` 策略生效。

```cpp
cudaMallocAsync(&ptr, size, originalStream);
kernel<<<..., originalStream>>>(ptr, ...);
cudaFreeAsync(ptr, originalStream);

// after some time, the kernel finishes running
wait(10);

// When cudaMemPoolReuseAllowOpportunistic is enabled this allocation request
// can be fulfilled with the prior allocation based on the progress of originalStream.
cudaMallocAsync(&ptr2, size, otherStream);
```

#### 4.3.4.4.3. `cudaMemPoolReuseAllowInternalDependencies`

当向操作系统申请并映射更多物理内存失败（例如显存即将耗尽）时，驱动程序会查找那些可用性依赖于其他流尚未完成工作的已释放内存块。如果找到此类内存，驱动程序会自动在当前分配流中插入必要的内部依赖（等效于隐式插入流等待），然后复用该内存块。

```cpp
cudaMallocAsync(&ptr, size, originalStream);
kernel<<<..., originalStream>>>(ptr, ...);
cudaFreeAsync(ptr, originalStream);

// When cudaMemPoolReuseAllowInternalDependencies is enabled
// and the driver fails to allocate more physical memory, the driver may
// effectively perform a cudaStreamWaitEvent in the allocating stream
// to make sure that future work in ‘otherStream’ happens after the work
// in the original stream that would be allowed to access the original allocation.
cudaMallocAsync(&ptr2, size, otherStream);
```

#### 4.3.4.4.4. 禁用复用策略（Disabling Reuse Policies）

尽管上述可控复用策略能够显著提升显存复用率，用户在某些场景下仍可能希望将其关闭。开启机会主义复用（`cudaMemPoolReuseAllowOpportunistic`）会依据 CPU 与 GPU 执行的实时交错时序，在多次运行之间引入内存分配模式的非确定性波动（Run-to-Run Variance）；而内部依赖注入（`cudaMemPoolReuseAllowInternalDependencies`）可能会以非预期、非确定性的方式将原本并行的流串行化，某些用户则更倾向于在分配失败时自行显式同步特定事件或流。

### 4.3.4.5. 同步 API 的联动行为（Synchronization API Actions）

将内存分配器直接集成在 CUDA 驱动程序内部带来的一项核心优化，是它与各类同步 API 的深度联动。当用户调用 CUDA 同步接口时，驱动会等待相应的异步工作完成；而在同步函数返回之前，驱动还会判定哪些 `cudaFreeAsync` 操作已由此次同步确保执行完毕。这些已彻底完成的释放块会立即对**所有流**开放复用——无论当时目标流是什么，也无论上述跨流复用策略是否已被禁用。与此同时，驱动还会在此刻检查 `cudaMemPoolAttrReleaseThreshold`，并尽可能将超出阈值的空闲物理内存归还给操作系统。

## 4.3.5. 补充说明（Addendums）

### 4.3.5.1. `cudaMemcpyAsync` 对当前上下文/设备的敏感性（Current Context/Device Sensitivity）

在当前版本的 CUDA 驱动中，凡涉及由 `cudaMallocAsync` 分配的内存的异步拷贝（`cudaMemcpyAsync`），调用线程的当前上下文应当设置为与目标流所属上下文一致。这一要求不适用于 `cudaMemcpyPeerAsync`，因为该接口直接引用参数中显式指定的设备主上下文（Primary Contexts），而非调用线程的当前上下文。

### 4.3.5.2. `cudaPointerGetAttributes` 查询限制（Query）

在某块内存上调用 `cudaFreeAsync` 之后再对其调用 `cudaPointerGetAttributes` 会导致未定义行为。特别地，无论该分配在逻辑上是否仍处于某条流的访问窗口内，只要主机端已经提交了 `cudaFreeAsync`，后续调用 `cudaPointerGetAttributes` 即属未定义行为。

### 4.3.5.3. `cudaGraphAddMemsetNode`

`cudaGraphAddMemsetNode` 不支持直接操作由流有序内存分配器分配的内存。不过，针对此类内存的 `cudaMemsetAsync` 操作可以通过流捕获（Stream Capture）方式纳入 CUDA Graph。

### 4.3.5.4. 指针属性（Pointer Attributes）

`cudaPointerGetAttributes` 支持查询流有序内存分配的指针属性。由于流有序内存分配并不绑定于特定 CUDA 上下文，查询 `CU_POINTER_ATTRIBUTE_CONTEXT` 会返回成功，但输出指针 `*data` 为 `NULL`。若需确定该分配的驻留设备，应查询 `CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL`——这在使用 `cudaMemcpyPeerAsync` 执行设备到主机再到设备（p2h2p）拷贝并选择上下文时非常有用。自 CUDA 11.3 起新增的 `CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE` 属性可用于调试，或在执行 IPC 共享前确认指针确切归属于哪个内存池。

### 4.3.5.5. CPU 虚拟内存限制（CPU Virtual Memory）

使用 CUDA 流有序内存分配器 API 时，请勿通过 `ulimit -v` 设置虚拟地址空间上限，CUDA 流有序分配器不支持该限制机制。
