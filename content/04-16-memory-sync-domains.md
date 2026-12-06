内存同步域（Memory Synchronization Domains）是自计算能力（Compute Capability）9.0（Hopper 架构）GPU 与 CUDA 12.0 起引入的硬件与编程模型特性。通过允许开发者显式划分并发核函数的内存同步范围，GPU 能够在严格保证 CUDA 内存一致性模型的前提下，大幅降低内存栅栏（Memory Fence）与缓存刷新（Flush）操作所等待的无关在途内存事务数量，从而消除并发本地计算核函数与远程通信核函数之间的尾延迟干扰。

## 4.16.1 内存栅栏干扰（Memory Fence Interference）

某些 CUDA 应用程序可能会出现性能下降，其根源在于内存栅栏（Memory Fence）或刷新（Flush）操作所等待的访存事务数量，超出了 CUDA 内存一致性模型所严格要求的范围。

```cpp
__managed__ int x = 0;
__device__  cuda::atomic<int, cuda::thread_scope_device> a(0);
__managed__ cuda::atomic<int, cuda::thread_scope_system> b(0);
```

以下三段代码分别在 SM 上的线程 1、SM 上的线程 2 以及 CPU 上的线程 3 中并发执行：

**Thread 1 (SM)**：

```cpp
x = 1;
a = 1;
```

**Thread 2 (SM)**：

```cpp
while (a != 1) ;
assert(x == 1);
b = 1;
```

**Thread 3 (CPU)**：

```cpp
while (b != 1) ;
assert(x == 1);
```

| 线程 1（SM） | 线程 2（SM） | 线程 3（CPU） |
| --- | --- | --- |
| Thread 1 (SM) | Thread 2 (SM) | Thread 3 (CPU) |

考察上述示例。CUDA 内存一致性模型保证断言条件必定为真，因此线程 1 对 `x` 的写入必须在线程 2 对 `b` 的写入之前对线程 3 可见。

由于对 `a` 的释放（Release）与获取（Acquire）操作属于设备作用域（Device-Scope）操作，其提供的内存序仅足以使 `x` 对线程 2 可见，而不足以使其对线程 3 可见。因此，对 `b` 的释放与获取所提供的系统作用域（System-Scope）内存序不仅需要确保线程 2 自身发起的写入对线程 3 可见，还必须确保其他线程发起的、已经对线程 2 可见的写入同样对线程 3 可见。这一性质称为**累积性（Cumulativity）**。由于 GPU 在执行时刻无法获知哪些写入是在源码层面通过同步被严格保证可见的，而哪些写入仅仅是因巧合的时序碰巧可见，硬件必须对在途（In-Flight）内存操作撒下一张保守的宽网（Conservatively Wide Net）。

这有时会导致**干扰（Interference）**：由于 GPU 正在等待源码层面实际上并不需要等待的内存操作，内存栅栏或刷新操作的耗时可能比必要时间更长。

需要注意的是，内存栅栏既可能像上述示例那样以代码中的内建函数（Intrinsics）或原子操作（Atomics）的形式显式出现，也可能在任务边界处隐式发生，以实现*同步于（synchronizes-with）*关系。

一个常见场景是：某个核函数正在本地 GPU 内存中执行计算，而另一个并行核函数（例如来自 NCCL 的通信核函数）正在与对等设备（Peer）执行通信。当本地核函数执行完成时，它会隐式刷新自身的写入操作，以满足面向下游工作的*同步于*关系。这一过程可能会不必要地完全或部分等待通信核函数那些更慢的 NVLink 或 PCIe 写入操作完成。

## 4.16.2 使用同步域隔离流量（Isolating Traffic with Domains）

自计算能力 9.0（Hopper 架构）GPU 与 CUDA 12.0 开始，**内存同步域（Memory Synchronization Domains）**特性提供了一种缓解此类干扰的机制。作为代码提供显式辅助信息的回报，GPU 可以缩小内存栅栏操作所撒下的范围网。每次核函数启动都会被分配一个域 ID（Domain ID）；所有写入操作与内存栅栏都会被标记上该 ID，而一个内存栅栏只会对其所属域相匹配的写入操作进行排序。在上述并发计算与通信的示例中，可以将通信核函数放置到一个不同的域中。

在使用同步域时，代码必须遵守以下规则：**同一 GPU 上不同同步域之间的内存排序或同步必须使用系统作用域栅栏（System-Scope Fencing）**。在同一同步域内部，设备作用域栅栏（Device-Scope Fencing）仍然足够。这是满足累积性（Cumulativity）所必需的，因为一个核函数的写入操作不会被另一个同步域中的核函数所发起的栅栏覆盖。从本质上讲，累积性是通过确保跨同步域的流量预先刷新至系统作用域来满足的。

请注意，这一机制修改了 `thread_scope_device` 的语义定义。但由于下文所述核函数默认会被分配到物理域 0（Domain 0），因此依然保持了向后兼容性。

## 4.16.3 在 CUDA 中使用同步域（Using Domains in CUDA）

同步域可通过新的启动属性（Launch Attributes）`cudaLaunchAttributeMemSyncDomain` 和 `cudaLaunchAttributeMemSyncDomainMap` 进行访问。前者用于在逻辑域 `cudaLaunchMemSyncDomainDefault` 与 `cudaLaunchMemSyncDomainRemote` 之间进行选择，后者则提供从逻辑域到物理域（Physical Domains）的映射。远程域（Remote Domain）专为执行远程内存访问的核函数设计，旨在将其内存流量与本地核函数隔离开来。不过需要注意的是，选择某个特定同步域并不会影响核函数可以合法执行哪些类型的内存访问。

可通过设备属性 `cudaDevAttrMemSyncDomainCount` 查询设备支持的物理域数量。计算能力 9.0（Hopper）的设备拥有 4 个物理同步域。为了便于编写可移植代码，同步域功能可以在所有设备上使用；对于计算能力低于 9.0 的设备，CUDA 将报告域数量为 1。

引入逻辑域（Logical Domains）简化了应用程序的组合与集成。软件栈底层的单次核函数启动（例如由 NCCL 发起的启动）可以直接选择具备语义含义的逻辑域，而无需关心外层应用程序的整体架构；上层框架或应用程序则可以通过映射表来调控逻辑域的去向。如果未显式设置，逻辑域的默认值为默认域（`cudaLaunchMemSyncDomainDefault`）；而在拥有超过 1 个物理域的 GPU 上，默认映射会将默认逻辑域映射到物理域 0，并将远程逻辑域映射到物理域 1。特定计算库可以在 CUDA 12.0 及更高版本中为核函数启动标记远程域——例如，NCCL 2.16 即采用了这一做法。两者结合，使得常见应用程序无需修改其他组件、框架或应用层代码，即可开箱即用地获得性能收益。作为另一种使用模式（例如在使用 NVSHMEM 的应用程序中，或者当核函数类型之间没有清晰边界划分时），也可以按并行 CUDA 流（Parallel Streams）进行分区：例如让流 A 将两个逻辑域都映射到物理域 0，让流 B 将两个逻辑域都映射到物理域 1，依此类推。

```cpp
// Example of launching a kernel with the remote logical domain
cudaLaunchAttribute domainAttr;
domainAttr.id = cudaLaunchAttrMemSyncDomain;
domainAttr.val = cudaLaunchMemSyncDomainRemote;
cudaLaunchConfig_t config;
// Fill out other config fields
config.attrs = &domainAttr;
config.numAttrs = 1;
cudaLaunchKernelEx(&config, myKernel, kernelArg1, kernelArg2...);
```

```cpp
// Example of setting a mapping for a stream
// (This mapping is the default for streams starting on compute capability 9.0 (Hopper) or later if not
// explicitly set, and provided for illustration)
cudaLaunchAttributeValue mapAttr;
mapAttr.memSyncDomainMap.default_ = 0;
mapAttr.memSyncDomainMap.remote = 1;
cudaStreamSetAttribute(stream, cudaLaunchAttributeMemSyncDomainMap, &mapAttr);
```

```cpp
// Example of mapping different streams to different physical domains, ignoring
// logical domain settings
cudaLaunchAttributeValue mapAttr;
mapAttr.memSyncDomainMap.default_ = 0;
mapAttr.memSyncDomainMap.remote = 0;
cudaStreamSetAttribute(streamA, cudaLaunchAttributeMemSyncDomainMap, &mapAttr);
mapAttr.memSyncDomainMap.default_ = 1;
mapAttr.memSyncDomainMap.remote = 1;
cudaStreamSetAttribute(streamB, cudaLaunchAttributeMemSyncDomainMap, &mapAttr);
```

与其他启动属性一样，这两个属性统一暴露在 CUDA 流（CUDA Streams）、使用 `cudaLaunchKernelEx` 发起的单次核函数启动以及 CUDA 图（CUDA Graphs）的核函数节点之上。如前所述，一种典型用法是在流级别设置域映射表，而在核函数启动级别（或在流的某一段使用区间前后）设置逻辑域。

在流捕获（Stream Capture）期间，这两个属性都会被复制到生成的图节点（Graph Nodes）中。CUDA 图在执行时会直接采用节点自身保存的这两个属性，本质上相当于一种间接指定物理域的方式。启动 CUDA 图时所在的目标流上设置的域相关属性，不会被用于该图的执行过程。
