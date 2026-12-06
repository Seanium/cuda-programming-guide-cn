*编程式依赖启动*（Programmatic Dependent Launch，PDL）机制允许处于同一 CUDA 流（CUDA Stream）中的依赖型*次级核函数*（Secondary Kernel），在其所依赖的*主核函数*（Primary Kernel）尚未执行完毕时便提前启动。该特性自计算能力（Compute Capability）9.0 的设备起提供支持；当*次级核函数*中存在大量不依赖于*主核函数*计算结果的工作时，该技术能够带来显著的性能收益。

## 4.5.1 背景（Background）

CUDA 应用程序通过在 GPU 上启动并执行多个核函数（Kernel）来利用 GPU 算力。典型的 GPU 活动时间线如图 42 所示。

![图 42：GPU 活动时间线，展示 primary kernel、secondary kernel 与 other kernel 在同一流中按顺序串行执行，且核函数之间存在启动间隙](/assets/images/gpu-activity.png)

*图 42：GPU 活动时间线*

在图 42 中，`secondary_kernel` 是在 `primary_kernel` 执行完成之后才启动的。通常需要这种串行化执行，是因为 `secondary_kernel` 依赖于 `primary_kernel` 所产生的结果数据。如果 `secondary_kernel` 与 `primary_kernel` 之间不存在依赖关系，则可以借助 CUDA 流（CUDA Streams）将两者并发启动。然而，即便 `secondary_kernel` 依赖于 `primary_kernel`，两者之间仍存在一定的并发执行潜力。例如，几乎所有核函数都包含某种形式的*前导*（Preamble）阶段，在该阶段内会执行诸如缓冲区清零（Zeroing Buffers）或加载常量值（Loading Constant Values）等准备工作。

![图 43：secondary_kernel 的前导（preamble）阶段，绿色竖纹阴影区域标出了次级核函数中不依赖主核函数结果、具备并发执行潜力的准备阶段](/assets/images/secondary-kernel-preamble.png)

*图 43：`secondary_kernel` 的前导阶段*

图 43 展示了 `secondary_kernel` 中可以在不影响应用程序正确性的前提下并发执行的部分。需要注意的是，并发启动还允许将 `secondary_kernel` 的启动延迟（Launch Latency）隐藏在 `primary_kernel` 的执行过程背后。

![图 44：primary_kernel 与 secondary_kernel 的并发执行，借助编程式依赖启动将次级核函数的启动与前导阶段重叠到主核函数尾部执行，从而提前完成整个序列](/assets/images/preamble-overlap.png)

*图 44：`primary_kernel` 与 `secondary_kernel` 的并发执行*

图 44 所示的 `secondary_kernel` 并发启动与执行，正是通过*编程式依赖启动*（Programmatic Dependent Launch）实现的。

*编程式依赖启动*对 CUDA 核函数启动 API 引入了如下一节所述的扩展。这些 API 至少需要计算能力 9.0 的设备才能提供重叠执行（Overlapping Execution）能力。

## 4.5.2 API 说明（API Description）

在编程式依赖启动中，主核函数与次级核函数在同一个 CUDA 流中启动。当主核函数已就绪、允许次级核函数启动时，主核函数应让所有线程块（Thread Blocks）执行 `cudaTriggerProgrammaticLaunchCompletion`。次级核函数则必须使用如下所示的可扩展启动 API（Extensible Launch API，`cudaLaunchKernelEx`）进行启动。

```cpp
__global__ void primary_kernel() {
   // Initial work that should finish before starting secondary kernel

   // Trigger the secondary kernel
   cudaTriggerProgrammaticLaunchCompletion();

   // Work that can coincide with the secondary kernel
}

__global__ void secondary_kernel()
{
   // Independent work

   // Will block until all primary kernels the secondary kernel is dependent on have completed and flushed results to global memory
   cudaGridDependencySynchronize();

   // Dependent work
}

cudaLaunchAttribute attribute[1];
attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attribute[0].val.programmaticStreamSerializationAllowed = 1;
configSecondary.attrs = attribute;
configSecondary.numAttrs = 1;

primary_kernel<<<grid_dim, block_dim, 0, stream>>>();
cudaLaunchKernelEx(&configSecondary, secondary_kernel);
```

当次级核函数使用 `cudaLaunchAttributeProgrammaticStreamSerialization` 属性启动时，CUDA 驱动程序即可安全地提前启动该次级核函数，而无需在启动之前等待主核函数执行完毕并完成内存刷新（Memory Flush）。

一旦主核函数的所有线程块均已启动并执行了 `cudaTriggerProgrammaticLaunchCompletion`，CUDA 驱动程序便可以启动次级核函数。如果主核函数未显式执行该触发调用，则在主核函数的所有线程块全部退出后，该触发行为将隐式发生。

无论在哪种情况下，次级核函数的线程块都可能在主核函数写入的数据尚未可见之前便已启动。因此，当次级核函数配置为使用*编程式依赖启动*时，必须始终调用 `cudaGridDependencySynchronize` 或采用其他手段来验证主核函数的结果数据已可用。当采用细粒度同步（Fine-Grained Synchronization）来实现这一目标时，次级核函数仍以*编程式依赖启动*方式启动，且仍会调用 `cudaGridDependencySynchronize`，但会在该调用之前通过检查生成数据中的哨兵值（Sentinel Value）来判断局部数据是否就绪。由此，次级核函数可以在每个数据片段刚写入时即刻消费，位于调用 `cudaGridDependencySynchronize` 之前，而无需等待整个主网格（Primary Grid）全部执行完成。

请注意，这些机制仅为主核函数与次级核函数提供了并发执行的*机会*（Opportunistic），但**并不保证**一定会发生并发核函数执行。以依赖并发执行为前提的编程方式是不安全的，可能会导致死锁（Deadlock）。

## 4.5.3 在 CUDA 图中的使用（Use in CUDA Graphs）

编程式依赖启动可通过流捕获（Stream Capture）或直接通过边数据（Edge Data）在 CUDA 图（CUDA Graphs）中使用。若要借助边数据在 CUDA 图中显式编程该特性，需在连接两个核函数节点的边上，将 `cudaGraphDependencyType` 设置为 `cudaGraphDependencyTypeProgrammatic`。该边类型可使上游核函数对下游核函数中的 `cudaGridDependencySynchronize()` 可见。此边类型必须配合 `cudaGraphKernelNodePortLaunchCompletion` 或 `cudaGraphKernelNodePortProgrammatic` 两种出端口（Outgoing Port）之一共同使用。

流捕获（Stream Capture）所对应的等效图边（Resulting Graph Edge）映射关系如下表与各组代码所示：

| 流启动属性（Stream Code 简述） | 对应生成的图边配置（Resulting Graph Edge） | 触发语义 |
| --- | --- | --- |
| `cudaLaunchAttributeProgrammaticStreamSerialization`（`programmaticStreamSerializationAllowed = 1`） | `type = cudaGraphDependencyTypeProgrammatic`<br>`from_port = cudaGraphKernelNodePortProgrammatic` | 上游所有线程块执行 `cudaTriggerProgrammaticLaunchCompletion()`（或全部退出）后触发下游启动 |
| `cudaLaunchAttributeProgrammaticEvent`（`triggerAtBlockStart = 0`） | `type = cudaGraphDependencyTypeProgrammatic`<br>`from_port = cudaGraphKernelNodePortProgrammatic` | 上游所有线程块执行显式编程式触发点后触发下游启动 |
| `cudaLaunchAttributeProgrammaticEvent`（`triggerAtBlockStart = 1`） | `type = cudaGraphDependencyTypeProgrammatic`<br>`from_port = cudaGraphKernelNodePortLaunchCompletion` | 上游所有线程块完成启动派发（Launch Completion）即触发下游启动 |

**映射 1：流串行化属性（`cudaLaunchAttributeProgrammaticStreamSerialization`）**

流代码（简写）：

```cpp
cudaLaunchAttribute attribute;
attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
attribute.val.programmaticStreamSerializationAllowed = 1;
```

对应生成的图边：

```cpp
cudaGraphEdgeData edgeData;
edgeData.type = cudaGraphDependencyTypeProgrammatic;
edgeData.from_port = cudaGraphKernelNodePortProgrammatic;
```

**映射 2：编程式事件属性（`triggerAtBlockStart = 0`）**

流代码（简写）：

```cpp
cudaLaunchAttribute attribute;
attribute.id = cudaLaunchAttributeProgrammaticEvent;
attribute.val.programmaticEvent.triggerAtBlockStart = 0;
```

对应生成的图边：

```cpp
cudaGraphEdgeData edgeData;
edgeData.type = cudaGraphDependencyTypeProgrammatic;
edgeData.from_port = cudaGraphKernelNodePortProgrammatic;
```

**映射 3：编程式事件属性（`triggerAtBlockStart = 1`）**

流代码（简写）：

```cpp
cudaLaunchAttribute attribute;
attribute.id = cudaLaunchAttributeProgrammaticEvent;
attribute.val.programmaticEvent.triggerAtBlockStart = 1;
```

对应生成的图边：

```cpp
cudaGraphEdgeData edgeData;
edgeData.type = cudaGraphDependencyTypeProgrammatic;
edgeData.from_port = cudaGraphKernelNodePortLaunchCompletion;
```
