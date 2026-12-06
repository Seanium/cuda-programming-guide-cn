本节介绍更高级的 CUDA API 与特性。这些主题所涵盖的技术或功能通常无需修改 CUDA 核函数（Kernel），但仍然能够从主机端（Host-Side）影响应用程序级别的行为，其影响同时涵盖 GPU 任务执行与性能以及 CPU 端性能。

## 3.1.1 `cudaLaunchKernelEx`

在早期版本的 CUDA 首次引入三尖括号（Triple Chevron，`<<<...>>>`）语法时，核函数的执行配置（Kernel Configuration）仅包含四个可编程参数：

- 线程块维度（Thread Block Dimensions）
- 网格维度（Grid Dimensions）
- 动态共享内存大小（Dynamic Shared-Memory，可选，未指定时默认为 0）
- 流（Stream，未指定时默认使用默认流）

部分 CUDA 特性可以借助核函数启动时附带的额外属性（Attributes）与提示（Hints）获得收益。`cudaLaunchKernelEx` 允许程序通过 `cudaLaunchConfig_t` 结构体来设置上述执行配置参数。此外，`cudaLaunchConfig_t` 结构体还支持传入零个或多个 `cudaLaunchAttribute`（核函数启动属性），用以控制或建议核函数启动的其他参数。例如，后文（参见“配置 L1/共享内存比例（Configuring L1/Shared Memory Balance）”）将讨论的 `cudaLaunchAttributePreferredSharedMemoryCarveout` 便是通过 `cudaLaunchKernelEx` 指定的；后文还将讨论用于指定期望 Cluster 尺寸的 `cudaLaunchAttributeClusterDimension` 属性。

受支持属性及其语义的完整列表收录于《CUDA Runtime API Reference Documentation》。

## 3.1.2 启动线程块簇（Launching Clusters）

前文已经介绍过，*线程块簇*（Thread Block Clusters）是计算能力（Compute Capability）9.0 及以上架构提供的可选线程块组织层级，它允许应用程序保证同一 Cluster 内的所有线程块同时调度并执行在单个图形处理簇（GPC，Graphics Processing Cluster）上。这使得规模超过单个 SM 容纳上限的线程群组也能够彼此交换数据并进行同步。

第 2.1.10.1 节展示了如何使用三尖括号语法定义并启动使用 Cluster 的核函数。在该节中，通过 `__cluster_dims__` 注解在编译期指定启动该核函数必须使用的 Cluster 维度；使用三尖括号语法启动时，网格中的 Cluster 数量是隐式确定的。

### 3.1.2.1 使用 `cudaLaunchKernelEx` 启动 Cluster

与使用三尖括号语法启动 Cluster 核函数不同，借助 `cudaLaunchKernelEx`，开发者可以针对每一次启动单独配置线程块簇的尺寸（Per-Launch Basis）。下面的代码示例展示了如何使用 `cudaLaunchKernelEx` 启动一个 Cluster 核函数：

```cpp
// Kernel definition
// No compile time attribute attached to the kernel
__global__ void cluster_kernel(float *input, float* output)
{

}

int main()
{
    float *input, *output;
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks(N / threadsPerBlock.x, N / threadsPerBlock.y);

    // Kernel invocation with runtime cluster size
    {
        cudaLaunchConfig_t config = {0};
        // The grid dimension is not affected by cluster launch, and is still enumerated
        // using number of blocks.
        // The grid dimension should be a multiple of cluster size.
        config.gridDim = numBlocks;
        config.blockDim = threadsPerBlock;

        cudaLaunchAttribute attribute[1];
        attribute[0].id = cudaLaunchAttributeClusterDimension;
        attribute[0].val.clusterDim.x = 2; // Cluster size in X-dimension
        attribute[0].val.clusterDim.y = 1;
        attribute[0].val.clusterDim.z = 1;
        config.attrs = attribute;
        config.numAttrs = 1;

        cudaLaunchKernelEx(&config, cluster_kernel, input, output);
    }
}
```

与线程块簇相关的 `cudaLaunchAttribute` 类型共有两种：`cudaLaunchAttributeClusterDimension` 与 `cudaLaunchAttributePreferredClusterDimension`。

属性 ID `cudaLaunchAttributeClusterDimension` 用于指定执行该 Cluster 所需的强制维度。该属性的值 `clusterDim` 是一个三维数值。网格在各个维度（x、y 和 z）上的尺寸必须分别能被所指定 Cluster 维度的对应分量整除。设置该属性的效果类似于编译期在核函数定义处添加 `__cluster_dims__` 属性（参见“使用三尖括号语法启动 Cluster”），但优势在于可以在运行时针对同一核函数的不同次启动灵活更改 Cluster 维度。

在计算能力 10.0 及以上的 GPU 上，另一项属性 ID `cudaLaunchAttributePreferredClusterDimension` 允许应用程序额外指定一个*首选*（Preferred）Cluster 维度。首选维度必须是最小 Cluster 维度（通过核函数上的 `__cluster_dims__` 属性或 `cudaLaunchKernelEx` 中的 `cudaLaunchAttributeClusterDimension` 属性指定）的整数倍。也就是说，在指定首选 Cluster 维度的同时，**必须**同时指定一个最小 Cluster 维度。网格在 x、y 和 z 方向上的对应维度也必须分别能被所指定的首选 Cluster 维度整除。

所有线程块都将在至少达到最小 Cluster 维度的 Cluster 中执行。在硬件资源允许的情况下，运行时会尽可能采用首选维度来组织 Cluster，但并不保证网格中所有 Cluster 都以首选维度执行。所有线程块最终要么以最小 Cluster 维度执行，要么以首选 Cluster 维度执行。因此，使用首选 Cluster 维度的核函数必须编写为在最小维度与首选维度两种情况下均能正确运行。

### 3.1.2.2 将块视为簇（Blocks as Clusters）

当核函数使用 `__cluster_dims__` 注解定义时，网格中的 Cluster 数量是隐式确定的，等于网格尺寸除以所指定的 Cluster 尺寸：

```cpp
__cluster_dims__((2, 2, 2)) __global__ void foo();

// 8x8x8 clusters each with 2x2x2 thread blocks.
foo<<<dim3(16, 16, 16), dim3(1024, 1, 1)>>>();
```

在上面的示例中，核函数以 $16 \times 16 \times 16$ 个线程块的网格启动，这意味着实际使用的是一个 $8 \times 8 \times 8$ 的 Cluster 网格。

作为替代方案，核函数也可以使用 `__block_size__` 注解，在定义核函数时同时指定所需的线程块尺寸与 Cluster 尺寸。当使用该注解时，三尖括号启动配置中的网格维度将以 **Cluster 数量** 而非线程块数量来解释，如下所示：

```cpp
// Implementation detail of how many threads per block and blocks per cluster
// is handled as an attribute of the kernel.
__block_size__((1024, 1, 1), (2, 2, 2)) __global__ void foo();

// 8x8x8 clusters.
foo<<<dim3(8, 8, 8)>>>();
```

`__block_size__` 需要两个字段，每个字段均为包含 3 个元素的元组（Tuple）：第一个元组表示线程块维度（Block Dimension），第二个元组表示 Cluster 尺寸（Cluster Size）。如果省略第二个元组，则默认将其视为 `(1, 1, 1)`。在使用该语法并在核函数启动时指定动态共享内存大小和/或流参数时，`<<<>>>` 中的第二个参数**必须**填写占位值 `1`；传入任何其他值都将导致未定义行为（Undefined Behavior）。

请注意，同时指定 `__block_size__` 的第二个元组与 `__cluster_dims__` 是非法的；将 `__block_size__` 与空的 `__cluster_dims__` 搭配使用同样非法。只要指定了 `__block_size__` 的第二个元组，就意味着启用了“将块视为簇（Blocks as Clusters）”模式，编译器会将 `<<<>>>` 中的第一个参数识别为 Cluster 的数量，而不是线程块的数量。

## 3.1.3 深入理解流与事件（More on Streams and Events）

前文“CUDA Streams”一节已介绍了 CUDA 流的基础概念。默认情况下，提交到同一个 CUDA 流中的操作是串行执行的：在前一个操作完成之前，后一个操作无法开始执行。唯一的例外是近期新增的*程序化依赖启动与同步*（Programmatic Dependent Launch and Synchronization，PDL）特性。使用多个 CUDA 流是实现并发执行的一种途径，另一种途径则是使用 CUDA Graphs，且这两种方法还可以结合使用。

在满足特定条件时——例如不存在事件依赖（Event Dependencies）、不存在隐式同步（Implicit Synchronization）且具备充足的硬件资源等——提交到不同 CUDA 流中的任务便可能并发执行。

如果在不同 CUDA 流的独立操作之间，向 NULL 流（默认流）提交了任意 CUDA 操作，那么这些独立操作将无法并发执行——除非这些流是*非阻塞 CUDA 流*（Non-Blocking CUDA Streams）。非阻塞流通过运行时 API `cudaStreamCreateWithFlags()` 并传入 `cudaStreamNonBlocking` 标志创建。为了提升 GPU 任务并发执行的潜力，建议用户创建非阻塞 CUDA 流。

同时，建议用户选择能够满足当前问题需求的**最窄粒度（Least General）**同步方式。例如，如果需求仅是让 CPU 阻塞等待某个特定 CUDA 流上的全部任务完成，那么针对该流调用 `cudaStreamSynchronize()` 优于调用 `cudaDeviceSynchronize()`，因为后者会不必要地等待该设备上所有 CUDA 流中的全部 GPU 任务完成。而如果需求是让 CPU 在不阻塞的情况下等待，则在轮询循环（Polling Loop）中调用 `cudaStreamQuery()` 并检查其返回值往往更为合适。

借助 CUDA 事件（CUDA Events）同样可以实现类似的同步效果：例如在目标流上记录一个事件，然后调用 `cudaEventSynchronize()` 以阻塞方式等待该事件所捕获的先前任务完成。同样地，这种方式比 `cudaDeviceSynchronize()` 更加聚焦、开销更可控；若需要非阻塞替代方案，则可以在轮询循环中调用 `cudaEventQuery()` 并检查其返回值。

当显式同步位于应用程序的关键路径（Critical Path）上时，同步方式的选择尤为关键。表 4 对主机端的各类显式同步选项进行了高层级汇总。

表 4：主机端各类显式同步选项汇总

| 同步模式 | 等待特定流（Wait for specific stream） | 等待特定事件（Wait for specific event） | 等待设备上的全部任务（Wait for everything on the device） |
| --- | --- | --- | --- |
| 非阻塞（需要配合轮询循环） | `cudaStreamQuery()` | `cudaEventQuery()` | 不适用（N/A） |
| 阻塞 | `cudaStreamSynchronize()` | `cudaEventSynchronize()` | `cudaDeviceSynchronize()` |

对于 CUDA 流之间的同步（即表达跨流依赖关系），如“CUDA Events”一节所述，推荐使用**禁用计时功能的 CUDA 事件**（Non-Timing CUDA Events）。用户可以调用 `cudaStreamWaitEvent()`，强制此后提交到指定流上的操作等待某个先前已记录的事件（例如在另一条流上记录的事件）完成。请注意，对于任何等待或查询事件的 CUDA API，用户必须自行确保此前已经调用过 `cudaEventRecord()`，因为针对尚未记录（Non-Recorded）的事件进行等待或查询将始终直接返回成功。

默认情况下，CUDA 事件会携带计时信息，以便用于 `cudaEventElapsedTime()` API 调用。然而，仅用于表达跨流依赖关系的 CUDA 事件并不需要计时信息。在这类场景下，建议禁用事件的计时信息以获得更佳性能——可通过 `cudaEventCreateWithFlags()` API 并传入 `cudaEventDisableTiming` 标志来创建无计时事件。

### 3.1.3.1 流优先级（Stream Priorities）

流的相对优先级可以在创建时通过 `cudaStreamCreateWithPriority()` 指定。当前设备允许的优先级取值范围按 `[greatest priority, least priority]`（最高优先级到最低优先级）排序，可通过 `cudaDeviceGetStreamPriorityRange()` 函数查询。在运行时，GPU 调度器会利用流优先级来决定任务的执行顺序，但这些优先级仅作为调度**提示（Hints）**而非强保证（Guarantees）。当选择待启动任务时，高优先级流中的待执行任务将优先于低优先级流中的任务被调度。高优先级任务**不会抢占**（Do Not Preempt）已经在运行的低优先级任务。GPU 在任务执行期间不会重新评估工作队列，提高流的优先级也不会中断正在进行的工作。流优先级在不强制严格排序的前提下影响任务执行，因此用户可以利用流优先级引导调度倾向，而不应依赖它提供严格的顺序保证。

以下代码示例查询当前设备允许的优先级范围，并分别以最高可用优先级与最低可用优先级创建两条非阻塞 CUDA 流：

```cpp
// get the range of stream priorities for this device
int leastPriority, greatestPriority;
cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority);

// create streams with highest and lowest available priorities
cudaStream_t st_high, st_low;
cudaStreamCreateWithPriority(&st_high, cudaStreamNonBlocking, greatestPriority));
cudaStreamCreateWithPriority(&st_low, cudaStreamNonBlocking, leastPriority);
```

### 3.1.3.2 显式同步（Explicit Synchronization）

如前所述，流与其他流或主机之间存在多种显式同步方式。以下按不同粒度总结常用接口：

- `cudaDeviceSynchronize()`：等待所有主机线程在所有流中先前提交的全部命令执行完成。
- `cudaStreamSynchronize()`：接收一个流作为参数，等待该指定流中先前提交的全部命令执行完成。它可用于使主机仅与特定流同步，同时允许其他流继续在设备上执行。
- `cudaStreamWaitEvent()`：接收一个流和一个事件作为参数（事件说明参见“CUDA Events”一节），使调用 `cudaStreamWaitEvent()` **之后**添加到该流中的所有命令推迟执行，直到指定事件完成为止。
- `cudaStreamQuery()`：为应用程序提供一种非阻塞查询手段，以判断指定流中先前提交的所有命令是否已全部完成。

### 3.1.3.3 隐式同步（Implicit Synchronization）

如果在主机线程向不同流提交的两条命令之间，发起了以下任意一种操作，则这两条来自不同流的命令将无法并发执行：

- 页锁定主机内存分配（Page-Locked Host Memory Allocation）
- 设备内存分配（Device Memory Allocation）
- 设备内存置值（Device Memory Set）
- 同一设备内存上两个地址之间的内存拷贝（Memory Copy Between Two Addresses to the Same Device Memory）
- 提交到 NULL 流的任意 CUDA 命令（Any CUDA Command to the NULL Stream）
- 切换 L1 缓存与共享内存的配比配置（A Switch Between the L1/Shared Memory Configurations）

需要触发依赖检查的操作包括：与被检查启动操作处于同一流中的任何其他命令，以及对该流调用的任意 `cudaStreamQuery()`。因此，应用程序应遵循以下准则以提高核函数并发执行的潜力：

- 应先发射所有相互独立的操作，再发射存在依赖关系的操作；
- 应尽可能推迟任何形式的同步操作。

## 3.1.4 程序化依赖核函数启动（Programmatic Dependent Kernel Launch）

如前文所述，CUDA 流的默认语义要求核函数按顺序执行。这样一来，当存在两个连续核函数且第二个核函数依赖第一个核函数的计算结果时，程序员可以确信：在第二个核函数开始执行之时，其所依赖的数据已经准备就绪。然而在实际应用中，第一个核函数可能早已将后续核函数所需的数据写入全局内存（Global Memory），但自身仍有其他收尾计算尚未完成；类似地，存在依赖关系的第二个核函数在真正用到第一个核函数的数据之前，也可能有一段独立的前置初始化或计算任务。在这种情况下（假设硬件资源充足），完全可以将两个核函数的执行过程部分重叠（Partially Overlap），同时还可以隐藏第二个核函数的启动开销（Launch Overheads）。除硬件资源可用性之外，能够实现的重叠程度取决于两个核函数的具体结构，例如：

- 第一个核函数在其执行过程的哪个时刻完成第二个核函数所依赖的数据生成？
- 第二个核函数在其执行过程的哪个时刻开始读取并使用来自第一个核函数的数据？

由于这两个时机高度依赖于具体核函数的算法逻辑，很难完全由硬件或编译器自动推断，因此 CUDA 提供了一种由应用开发者显式指定两个核函数之间同步点的机制，称为*程序化依赖核函数启动*（Programmatic Dependent Kernel Launch，简称 **PDL**）。下图直观展示了这一执行模式。

![图 1：程序化依赖核函数启动（PDL）时间线对比。左侧为未启用 PDL 的串行执行：Kernel 1 在红色三角处完成 HBM 数据写入，但 Dependent Kernel 必须等待 Kernel 1 彻底结束后才能启动并在黄色三角处读取 HBM；右侧为启用 PDL 后的重叠执行：Kernel 1 在写完关键数据后调用 cudaTriggerProgrammaticLaunchCompletion() 立即触发 Dependent Kernel 提前启动并执行前置独立工作，Dependent Kernel 在黄色三角处通过 cudaGridDependencySynchronize() 等待全局内存数据落盘后再消费 HBM 数据，从而显著缩短总执行耗时](/assets/images/pdl.png)

PDL 由三个核心组件构成：

- 第一个核函数（称为*主核函数*，Primary Kernel）需要调用专用函数 `cudaTriggerProgrammaticLaunchCompletion()`，以宣告它已经完成后续依赖核函数（称为*次核函数*，Secondary Kernel）所需的一切前置工作。
- 相应地，存在依赖关系的次核函数需要标明其独立于主核函数的前置工作已执行完毕、现在必须等待主核函数完成所依赖的数据产出。这一同步点通过调用函数 `cudaGridDependencySynchronize()` 来声明。
- 次核函数在启动时必须附带专用属性 `cudaLaunchAttributeProgrammaticStreamSerialization`，并将其 `programmaticStreamSerializationAllowed` 字段设为 `1`。

下面的代码片段展示了如何将上述三个组件结合使用。

**代码清单 3：两个核函数使用程序化依赖启动（PDL）的示例**

```c
__global__ void primary_kernel() {
    // Initial work that should finish before starting secondary kernel

    // Trigger the secondary kernel
    cudaTriggerProgrammaticLaunchCompletion();

    // Work that can coincide with the secondary kernel
}

__global__ void secondary_kernel()
{
    // Initialization, Independent work, etc.

    // Will block until all primary kernels the secondary kernel is dependent on have
    // completed and flushed results to global memory
    cudaGridDependencySynchronize();

    // Dependent work
}

// Launch the secondary kernel with the special attribute

// Set Up the attribute
cudaLaunchAttribute attribute[1];
attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attribute[0].val.programmaticStreamSerializationAllowed = 1;

// Set the attribute in a kernel launch configuration
 cudaLaunchConfig_t config = {0};

// Base launch configuration
config.gridDim = grid_dim;
config.blockDim = block_dim;
config.dynamicSmemBytes= 0;
config.stream = stream;

// Add special attribute for PDL
config.attrs = attribute;
config.numAttrs = 1;

// Launch primary kernel
primary_kernel<<<grid_dim, block_dim, 0, stream>>>();

// Launch secondary (dependent) kernel using the configuration with
// the attribute
cudaLaunchKernelEx(&config, secondary_kernel);
```

## 3.1.5 批量内存传输（Batched Memory Transfers）

在 CUDA 开发中，*批处理*（Batching）是一种非常常见的优化模式。广义上讲，批处理是指将若干个（通常较小的）独立任务组合打包为单个（通常规模更大的）操作统一提交。批次中的各个子任务并不一定完全相同，尽管它们在很多场景下具有相同形态——cuBLAS 提供的批量矩阵乘法（Batched GEMM）正是这一思想的典型代表。

与 CUDA Graphs 和 PDL 的核心目标一致，批处理旨在降低逐个派发单个子任务所带来的发射开销。具体到内存传输场景，每次发起一次内存拷贝都会引入一定的 CPU 与驱动程序开销。此外，现有形态的常规 `cudaMemcpyAsync()` 函数并未向驱动提供足够丰富的上下文信息（例如关于源端与目的端物理位置的提示），从而限制了驱动对传输过程的进一步优化。例如，在 Tegra 平台上，系统既可以选择使用 SM（流多处理器），也可以选择使用拷贝引擎（Copy Engines，CEs）来执行内存传输，目前由驱动内部的启发式策略决定采用哪一种引擎。这一选择至关重要：使用 SM 可能带来更快的单次传输速率，但会占用一部分宝贵的计算资源；反之，使用 CE 可能导致单次传输略慢，但由于释放了 SM 使其得以并行执行其他计算任务，反而能带来更高的整体应用性能。

上述考量催生了 `cudaMemcpyBatchAsync()`（及其三维变体 `cudaMemcpyBatch3DAsync()`）的设计。这类函数使批量内存传输能够得到深度优化：除了源指针列表与目的指针列表之外，该 API 还通过*内存拷贝属性*（Memory Copy Attributes）来指定访问顺序预期、提供源与目的地的物理位置提示，并声明是否倾向于将传输与计算重叠执行（目前仅在配备 CE 的 Tegra 平台上支持该重叠提示）。

首先考察最简单的情形：将一批同构（Homogeneous）数据从页锁定主机内存（Pinned Host Memory）批量传输到页锁定设备内存（Pinned Device Memory）。

**代码清单 4：从页锁定主机内存到页锁定设备内存的同构批量传输示例**

```cpp
std::vector<void *> srcs(batch_size);
std::vector<void *> dsts(batch_size);
std::vector<size_t> sizes(batch_size);

// Allocate the source and destination buffers
// initialize with the stream number
for (size_t i = 0; i < batch_size; i++) {
    cudaMallocHost(&srcs[i], sizes[i]);
    cudaMalloc(&dsts[i], sizes[i]);
    cudaMemsetAsync(srcs[i], sizes[i], stream);
}

// Setup attributes for this batch of copies
cudaMemcpyAttributes attrs = {};
attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;

// All copies in the batch have same copy attributes.
size_t attrsIdxs = 0;  // Index of the attributes

// Launch the batched memory transfer
cudaMemcpyBatchAsync(&dsts[0], &srcs[0], &sizes[0], batch_size,
    &attrs, &attrsIdxs, 1 /*numAttrs*/, nullptr /*failIdx*/, stream);
```

`cudaMemcpyBatchAsync()` 的前几个参数直观明了：分别是指向目的指针数组、源指针数组以及传输字节大小数组的指针，每个数组都必须包含 `batch_size` 个元素。新增的关键信息来源于属性参数：函数需要传入一个属性数组指针以及一个与之对应的属性索引数组指针。此外，原则上还可以传入一个指向 `size_t` 的指针（`failIdx`）用于记录任何失败传输的索引；不过在此处传入 `nullptr` 也是安全的，此时将不记录失败项的索引。

具体来看属性配置：在本例中，批次内的所有传输都是同构的，因此只需定义一个属性并将其应用于全部传输。这一映射由 `attrsIdxs` 参数控制。一般而言，`attrsIdxs` 是一个数组，其第 $i$ 个元素表示属性数组中第 $i$ 个元素所适用的**首个**传输项的索引。在本例中，`attrsIdxs` 作为单元素数组传入，其值为 `0`，表示 `attrs[0]` 将应用于索引从 `0` 开始的所有传输——即整个批次中的全部传输。

最后，注意到我们将 `srcAccessOrder` 属性设置为了 `cudaMemcpySrcAccessOrderStream`。这意味着源数据将按常规的流顺序（Stream Order）被访问——换言之，该批量拷贝会等待流中先前操作这些源指针或目的指针的核函数全部完成后再读取源数据。

下一个示例考察更复杂的异构（Heterogeneous）批量传输场景。

**代码清单 5：结合临时主机内存到页锁定设备内存的异构批量传输示例**

```c
std::vector<void *> srcs(batch_size);
std::vector<void *> dsts(batch_size);
std::vector<size_t> sizes(batch_size);

// Allocate the src and dst buffers
for (size_t i = 0; i < batch_size - 10; i++) {
    cudaMallocHost(&srcs[i], sizes[i]);
    cudaMalloc(&dsts[i], sizes[i]);
}

int buffer[10];

for (size_t i = batch_size - 10; i < batch_size; i++) {
    srcs[i] = &buffer[10 - (batch_size - i];
    cudaMalloc(&dsts[i], sizes[i]);
}

// Setup attributes for this batch of copies
cudaMemcpyAttributes attrs[2] = {};
attrs[0].srcAccessOrder = cudaMemcpySrcAccessOrderStream;
attrs[1].srcAccessOrder = cudaMemcpySrcAccessOrderDuringApiCall;

size_t attrsIdxs[2];
attrsIdxs[0] = 0;
attrsIdxs[1] = batch_size - 10;

// Launch the batched memory transfer
cudaMemcpyBatchAsync(&dsts[0], &srcs[0], &sizes[0], batch_size,
    &attrs, &attrsIdxs, 2 /*numAttrs*/, nullptr /*failIdx*/, stream);
```

该示例包含两种不同类型的传输：前 `batch_size - 10` 项是从页锁定主机内存到页锁定设备内存的传输，后 10 项则是从一个主机栈数组到页锁定设备内存的传输。更关键的是，数组 `buffer` 不仅位于主机端，而且其生命周期仅限于当前作用域——它的地址属于所谓的*临时指针*（Ephemeral Pointer）。由于 `cudaMemcpyBatchAsync()` 是异步调用，在该 API 调用返回之后，此类指针可能已经失效。为了对这类临时指针安全地执行拷贝，必须将其属性中的 `srcAccessOrder` 设置为 `cudaMemcpySrcAccessOrderDuringApiCall`（确保驱动在 API 调用返回前即完成对源数据的读取或暂存）。

此时我们配置了两个属性：第一个属性适用于索引从 `0` 开始且小于 `batch_size - 10` 的所有传输；第二个属性适用于索引从 `batch_size - 10` 开始且小于 `batch_size` 的所有传输。

如果 `buffer` 数组并非在栈上分配，而是通过 `malloc` 从堆上分配，那么该数据就不再是临时的，其指针在被显式释放之前始终有效。在这种情形下，最优的拷贝暂存策略取决于底层硬件能力：如果系统支持硬件托管内存（Hardware Managed Memory）或支持 GPU 通过地址转换（Address Translation）对主机内存进行一致性访问，则采用流顺序（Stream Ordering）最为理想；反之，如果系统不具备这些能力，则立即暂存（Staging）传输数据最为合理。针对此类场景，应将属性的 `srcAccessOrder` 设为 `cudaMemcpyAccessOrderAny`，交由运行时根据平台架构自动择优。

`cudaMemcpyBatchAsync` 还允许程序员为源端和目的端提供物理位置提示（Location Hints），具体通过设置 `cudaMemcpyAttributes` 结构体中的源位置提示与目的位置提示字段来实现。这两个字段的类型均为 `cudaMemLocation`——该结构体包含位置类型与位置 ID，与使用 `cudaMemPrefetchAsync()` 向运行时提供预取提示时所采用的结构体完全一致。下面的代码示例展示了如何为“从指定 GPU 设备传输到主机特定 NUMA 节点”的批量拷贝配置位置提示：

**代码清单 6：设置源端与目的端位置提示的示例**

```c
// Allocate the source and destination buffers
std::vector<void *> srcs(batch_size);
std::vector<void *> dsts(batch_size);
std::vector<size_t> sizes(batch_size);

// cudaMemLocation structures we will use tp provide location hints
// Device device_id
cudaMemLocation srcLoc = {cudaMemLocationTypeDevice, dev_id};

// Host with numa Node numa_id
cudaMemLocation dstLoc = {cudaMemLocationTypeHostNuma, numa_id};

// Allocate the src and dst buffers
for (size_t i = 0; i < batch_size; i++) {
    cudaMallocManaged(&srcs[i], sizes[i]);
    cudaMallocManaged(&dsts[i], sizes[i]);

    cudaMemPrefetchAsync(srcs[i], sizes[i], srcLoc, 0, stream);
    cudaMemPrefetchAsync(dsts[i], sizes[i], dstLoc, 0, stream);
    cudaMemsetAsync(srcs[i], sizes[i], stream);
}

// Setup attributes for this batch of copies
cudaMemcpyAttributes attrs = {};

// These are managed memory pointers so Stream Order is appropriate
attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;

// Now we can specify the location hints here.
attrs.srcLocHint = srcLoc;
attrs.dstlocHint = dstLoc;

// All copies in the batch have same copy attributes.
size_t attrsIdxs = 0;

// Launch the batched memory transfer
cudaMemcpyBatchAsync(&dsts[0], &srcs[0], &sizes[0], batch_size,
    &attrs, &attrsIdxs, 1 /*numAttrs*/, nullptr /*failIdx*/, stream);
```

最后一项需要说明的是用于提示倾向使用 SM 还是拷贝引擎（CE）来执行传输的标志字段（`cudaMemcpyAttributes::flags`，原文写作 `cudaMemcpyAttributesflags::flags`），其可选取值如下：

- `cudaMemcpyFlagDefault`：默认行为。
- `cudaMemcpyFlagPreferOverlapWithCompute`：提示系统优先使用拷贝引擎（CE）执行内存传输，以实现传输与计算的并发重叠。

综上所述，关于 `cudaMemcpyBatchAsync` 的核心要点可以总结如下：

- `cudaMemcpyBatchAsync`（及其三维变体 `cudaMemcpyBatch3DAsync`）允许程序员一次性指定一批内存传输，从而分摊每次传输的建立与派发开销。
- 除了源指针、目的指针与传输大小之外，该函数还可以接收一个或多个内存拷贝属性，向运行时传达待传输内存的类型与源指针对应的流序访问约束、源端与目的地的物理位置提示，以及是否优先将传输与计算重叠（优先使用 CE 而非 SM）的调度提示。
- 借助上述上下文信息，运行时能够最大限度地优化整批内存传输的执行效率。

## 3.1.6 环境变量（Environment Variables）

CUDA 提供了多种环境变量（参见第 5.2 节），能够在不重新编译代码的情况下影响程序执行行为与性能表现。若未显式设置，CUDA 会为这些环境变量采用合理的默认值；但在特定场景下——例如排查问题或追求极致性能时——往往需要根据具体应用进行针对性调整。

例如，增大 `CUDA_DEVICE_MAX_CONNECTIONS` 环境变量的取值，有时是消除不同 CUDA 流中独立任务因*伪依赖*（False Dependencies）而被迫串行化的必要手段。当不同流共享相同的底层硬件资源（工作队列/连接通道）时，便可能引入此类伪依赖。建议开发者先使用默认值运行，仅在观察到明确的性能问题（例如不同 CUDA 流中的独立任务出现意外串行化，且无法归因于可用 SM 资源不足等其他因素）时，再探索调整该环境变量的影响。值得注意的是，在启用 MPS（Multi-Process Service）的情况下，该环境变量具有不同的（更低的）默认值。

类似地，对于延迟敏感型应用（Latency-Sensitive Applications），将 `CUDA_MODULE_LOADING` 环境变量设置为 `EAGER` 通常更为理想，这样可以将模块加载（Module Loading）产生的全部开销前移至应用初始化阶段，避免其落入关键路径（Critical Phase）。当前的默认模式为延迟加载（Lazy Module Loading）。在默认模式下，也可以通过在应用初始化阶段添加各核函数的“预热（Warm-Up）”调用，强制模块提前加载，从而达到与 `EAGER` 模式相近的效果。

有关各类 CUDA 环境变量的更多细节，请参阅“CUDA 环境变量（CUDA Environment Variables）”一节。强烈建议在**启动应用程序之前**设置新的环境变量值；试图在应用程序进程内部动态修改它们可能不会生效。
