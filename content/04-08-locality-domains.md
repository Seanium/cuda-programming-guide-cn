**局部性域（Locality Domain）**是 GPU 中包含一组流式多处理器（Streaming Multiprocessor，SM）及设备显存的逻辑/物理分区。应用程序可以在某个局部性域中分配设备显存，并在同一个局部性域内创建包含相应 SM 资源的绿色上下文（Green Context）。在拥有多个局部性域的设备上，将计算任务调度到其所访问显存所在的同一区域附近执行，能够显著提升性能。计算资源的局部化 API 详见第 4.8.2 节（计算资源局部化），显存资源的局部化 API 详见第 4.8.3 节（分配局部化设备显存）。

CUDA 使用从零开始编号的**局部性域 ID（Locality Domain ID）**来标识设备上的各个局部性域。局部性域 ID 仅在与所属设备 ID 结合使用时才有意义。对 SM 资源和设备显存进行局部化时使用同一套 ID，从而使应用程序能够为二者请求相互匹配的物理放置位置。

## 4.8.1 发现局部性域（Discovering Locality Domains）

使用 `cudaDeviceGetAttribute` 并传入以下 `cudaDeviceAttr` 属性值即可查询设备的局部性域信息：

- `cudaDevAttrLocalityDomainCount`：返回设备上局部性域的总数。合法的局部性域 ID 取值范围为 `[0, cudaDevAttrLocalityDomainCount - 1]`。
- `cudaDevAttrLocalityDomainMultiprocessorCount`：返回每个局部性域中可用的**稳定 SM 数量（Stable Number of SMs）**。该数值是设备上每一个局部性域都保证至少包含的 SM 数量。

应用程序应当通过查询上述属性来获取拓扑信息，而不是预先假设某种固定拓扑。一台设备上可用的局部性域数量会受到系统配置的影响；同款型号的 GPU 在不同运行场景下可能会呈现出不同数量的局部性域（参见第 4.8.5.3 节）。所有设备——包括仅提供单个局部性域的设备——均支持局部性域 API。在仅有单个局部性域的设备上，调用这些 API 的效果等同于以整张设备作为目标。可通过如下代码以编程方式查询设备的局部性域属性：

```cpp
int localityDomainCount = 0;
int smsPerLocalityDomain = 0;

cudaDeviceGetAttribute(&localityDomainCount, cudaDevAttrLocalityDomainCount, device);
cudaDeviceGetAttribute(&smsPerLocalityDomain, cudaDevAttrLocalityDomainMultiprocessorCount, device);
```

## 4.8.2 计算资源局部化（Localizing Compute Resources）

要将 SM 资源局部化到指定的局部性域，需使用 CUDA 绿色上下文（Green Context）API。SM 的物理放置约束通过第 4.7 节介绍的绿色上下文资源 API 来表达。构建局部化 SM 分区的主要步骤如下：

- 使用 `cudaDeviceGetDevResource` 获取设备的 `cudaDevResourceTypeSm` 资源。
- 使用 `cudaDevSmResourceGroupParams` 描述一个局部化的 SM 分组。
- 将该分组参数传入 `cudaDevSmResourceSplit` 执行资源切分。
- 通过 `cudaDevResourceGenerateDesc` 生成资源描述符，通过 `cudaGreenCtxCreate` 创建绿色上下文，并最终通过 `cudaExecutionCtxStreamCreate` 创建流（Stream）。
- 在该流上启动核函数。

常规绿色上下文的创建流程详见第 4.7.2 节。下例展示了为实现 SM 资源局部化所需增加的配置：

要描述一个局部化的 SM 分组，需在 `flags` 中设置 `cudaDevSmResourceGroupLocalityDomainId`，并在 `localityDomainId` 中填入目标 ID。合法 ID 的范围为 `0` 到 `cudaDevAttrLocalityDomainCount - 1`。

```cpp
cudaDevResource smResource;
cudaDeviceGetDevResource(device, &smResource, cudaDevResourceTypeSm);

{
    cudaDevSmResourceGroupParams params = {};
    // all fields in params must be zero-initialized
    params.flags = cudaDevSmResourceGroupLocalityDomainId;
    params.localityDomainId = localityDomainId;

    cudaDevResource result;
    cudaDevSmResourceSplit(&result, 1, &smResource, nullptr, 0, &params);
}
```

### 4.8.2.1 发现模式（Discovery Mode）

当无法预先确定满足某组约束条件的 SM 数量时，可以使用 `cudaDevSmResourceSplit` 的**发现模式（Discovery Mode）**。将 `smCount` 设为 `0` 即可启用发现模式，此时 API 会把探测到的可用 SM 数量回写至 `params.smCount`。若同时向 `result` 传入 `nullptr`，该调用将执行一次空跑（Dry Run），仅探测数量而不实际创建设备资源：

```cpp
cudaDevSmResourceGroupParams params {};
params.flags = cudaDevSmResourceGroupLocalityDomainId;
params.localityDomainId = localityDomainId;
params.smCount = 0;

cudaDevSmResourceSplit(nullptr, 1, &smResource, nullptr, 0, &params);
unsigned int availableSms = params.smCount;
```

如果 `result` 非空，同一次调用将同时探测可用数量并返回包含该数量 SM 的资源对象。

### 4.8.2.2 补充 SM（Supplemental SMs）

除了 `cudaDevAttrLocalityDomainMultiprocessorCount` 所报告的稳定 SM 之外，设备还可以将额外的**补充 SM（Supplemental SMs）**关联到某个局部性域。局部性域中的补充 SM 能够提供与稳定 SM 相同的内存邻近性（Memory-Proximity）优势，但它们的数量在不同的局部性域之间以及不同设备个体之间可能存在差异。一个局部性域实际关联的 SM 集合，是其稳定 SM 与补充 SM 的并集。

若要探测某个局部性域所关联的稳定 SM 与补充 SM 总数，可在发现约束中加入 `cudaDevSmResourceGroupLocalityDomainSupplementalSms` 标志位：

```cpp
cudaDevSmResourceGroupParams supplementalParams {};
supplementalParams.flags =
    cudaDevSmResourceGroupLocalityDomainId |
    cudaDevSmResourceGroupLocalityDomainSupplementalSms;
supplementalParams.localityDomainId = localityDomainId;
supplementalParams.smCount = 0;

cudaDevSmResourceSplit(nullptr, 1, &smResource, nullptr, 0,
                       &supplementalParams);
unsigned int totalLocalizedSms = supplementalParams.smCount;
unsigned int supplementalSms = totalLocalizedSms - smsPerLocalityDomain;
```

### 4.8.2.3 SM 切分约束（SM Split Constraints）

在请求指定局部性域的同时，可以在 `params` 中组合指定多项约束条件。例如：

将 `smCount` 设为正整数以请求指定数量的 SM，或者设为 `0` 以启用前述发现模式。若未启用补充 SM 或回填（Backfill），请求超过 `cudaDevAttrLocalityDomainMultiprocessorCount` 数量的 SM 将会失败。若希望纳入补充 SM，则需添加 `cudaDevSmResourceGroupLocalityDomainSupplementalSms` 标志位。

当 `coscheduledSmCount` 为 `0` 时，API 不会按协同调度（Coscheduled）能力对 SM 进行限制，从而可获得最大数量的局部化 SM；所得分区的线程块簇（Cluster）能力可在之后通过 `cudaOccupancyMaxPotentialClusterSize` 动态查询。当 `coscheduledSmCount` 为非零值时，API 将仅选择满足所请求 `coscheduledSmCount` 要求的局部化 SM。

若希望从输入资源中的**任意**局部性域选取 SM，可在 `flags` 中保留 `cudaDevSmResourceGroupLocalityDomainId`，并将 `localityDomainId` 设置为 `cudaDevSmResourceGroupLocalityDomainIdAny`。该取值允许切分操作从所有可用局部性域的并集中抽取 SM，同时排除补充 SM：

```cpp
group.flags = cudaDevSmResourceGroupLocalityDomainId;
group.localityDomainId = cudaDevSmResourceGroupLocalityDomainIdAny;
```

所有未被返回至 `result` 中的剩余未使用 SM，均会通过该 API 的 `remainder` 参数返回。

### 4.8.2.4 回填机制（Backfill）

`cudaDevSmResourceGroupBackfill` 标志位用于放宽切分约束，使得当严格约束下无法凑齐所请求的 `smCount` 时，CUDA 能够自动补足 SM 分组。在按局部性域执行切分时，回填机制遵循如下优先级行为：

- 添加 `cudaDevSmResourceGroupBackfill` 后，分组将**首先**使用所请求局部性域中的非补充（稳定）SM 进行填充；若仍不足，**其次**使用该局部性域中的补充 SM；**最后**再从其他局部性域中借调 SM 进行填充。如果在所请求的局部性域中连一个可用 SM 都无法找到，则该调用会返回 `cudaErrorInvalidResourceConfiguration` 并失败。

### 4.8.2.5 检查切分结果（Inspecting Split Results）

输出参数 `result` 中的 `cudaDevResource.sm.flags` 与 `cudaDevResource.sm.localityDomainId` 会报告该资源所对应的约束属性。仅当 `flags` 中包含 `cudaDevSmResourceGroupLocalityDomainId` 时，`localityDomainId` 才标识所请求的局部性域；否则该字段的值无意义。由于启用回填创建的资源中可能混入了来自其他局部性域的 SM，因此 `localityDomainId` 仅反映**最初请求**的局部性域，而不代表该资源实际包含的所有局部性域。

当需要将多个 SM 资源合并到同一个资源描述符（Resource Descriptor）中时，这些资源必须具备完全匹配的约束条件，包括一致的 `flags` 与 `localityDomainId` 取值。

### 4.8.2.6 创建局部化流（Creating Localized Streams）

以下代码查询设备的局部性域总数，并为每一个局部性域构建一条独立的局部化流：

```cpp
std::vector<cudaExecutionContext_t> contexts(localityDomainCount);
std::vector<cudaStream_t> streams(localityDomainCount);

{
    std::vector<cudaDevSmResourceGroupParams> params(localityDomainCount);
    std::vector<cudaDevResource> result(localityDomainCount);

    for (int i = 0; i < localityDomainCount; i++) {
        params[i] = {};
        params[i].flags = cudaDevSmResourceGroupLocalityDomainId;
        params[i].localityDomainId = i;
    }

    // A single split produces non-overlapping resources for all domains.
    cudaDevSmResourceSplit(result.data(), localityDomainCount, &smResource, nullptr, 0, params.data());

    for (int i = 0; i < localityDomainCount; i++) {
        cudaDevResourceDesc_t desc;
        cudaDevResourceGenerateDesc(&desc, &result[i], 1);
        cudaGreenCtxCreate(&contexts[i], desc, device, 0);
        cudaExecutionCtxStreamCreate(&streams[i], contexts[i], cudaStreamDefault, 0);
    }
}
```

`streams` 数组中的每一条流都会在与自身索引相对应的局部性域的 SM 上执行任务。当不再需要这些资源时，应先调用 `cudaStreamDestroy` 销毁所有流，随后再调用 `cudaExecutionCtxDestroy` 销毁对应的执行上下文。

## 4.8.3 分配局部化设备显存（Allocating Localized Device Memory）

CUDA 通过将 `cudaMemLocation` 结构体的 `type` 字段设置为 `cudaMemLocationTypeDeviceLocalityDomain` 来表示一个局部化显存位置。使用该位置类型时，必须同时初始化联合体成员 `cudaMemLocation.localized` 中的两个字段：

- `deviceId`：标识目标 GPU 设备。
- `localityDomainId`：标识该 GPU 上的具体局部性域。

CUDA Runtime API 将该位置描述符配合**流定序内存池（Stream-Ordered Memory Pools）**使用（参见第 4.3 节）。CUDA Driver API 则额外将对应的 `CUmemLocation` 配合**虚拟内存管理（Virtual Memory Management，VMM）**分配使用（参见第 4.18 节）。

通过其他机制（例如 `cudaMalloc` 或统一内存 Unified Memory）创建的显存分配**无法**被局部化。对于依赖 `cudaMalloc` 的现有应用程序，可以使用处于 **MLOPart 模式**的 MPS（Multi-Process Service，多进程服务）来透明地实现局部化。

### 4.8.3.1 创建局部化内存池（Creating a Localized Memory Pool）

要创建局部化内存池，只需在 `cudaMemPoolProps` 中设置好局部化位置，然后调用 `cudaMemPoolCreate`：

```cpp
cudaMemPool_t pool {};
cudaMemPoolProps props {};

props.allocType = cudaMemAllocationTypePinned;
props.location.type = cudaMemLocationTypeDeviceLocalityDomain;
props.location.localized.deviceId = device;
props.location.localized.localityDomainId = localityDomainId;

cudaMemPoolCreate(&pool, &props);
```

随后可使用 `cudaMallocFromPoolAsync` 从该内存池中异步分配显存，并使用 `cudaFreeAsync` 释放显存。该局部化位置描述符同样可以传递给 `cudaMemGetDefaultMemPool`、`cudaMemGetMemPool` 与 `cudaMemSetMemPool`，用于查询或设置指定局部性域的默认或当前页锁定（Pinned）内存池。关于内存池的通用编程模型，请参见第 4.3 节（流定序内存分配与内存池）。

### 4.8.3.2 创建局部化 VMM 分配（Creating a Localized VMM Allocation）

CUDA Driver API 支持将 `cuMemCreate` 创建的物理显存句柄放置到指定的局部性域中：将 `CUmemAllocationProp::location.type` 设为 `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`，并初始化 `location.localized.deviceId` 与 `location.localized.localityDomainId`。由此产生的物理显存分配与普通 VMM 分配一样，依次执行虚拟地址预留、映射及访问权限授予操作。需要注意的是，通过 `cuMemSetAccess` 配置的访问控制仍然以**整张设备**为粒度生效，而非针对单个局部性域进行独立权限控制。完整的分配步骤与粒度对齐要求参见局部化 VMM 分配相关章节（第 4.18 节）。

托管内存（Managed Memory）无法被局部化：将 `cudaMemAllocationTypeManaged` 与 `cudaMemLocationTypeDeviceLocalityDomain` 组合请求会返回 `CUDA_ERROR_NOT_SUPPORTED`。同样地，`cudaMemPrefetchAsync` 与 `cudaMemAdvise` 也不接受设备局部性域作为位置参数，并会返回 `CUDA_ERROR_NOT_SUPPORTED`。

关于局部性域与统一内存之间关系的进一步说明，请参阅“局部性域与统一内存（Locality Domains and Unified Memory）”相关章节。

## 4.8.4 查询显存放置位置（Querying Memory Placement）

可使用 `cudaMemPoolGetAttribute` 搭配属性 `cudaMemPoolAttrLocalityDomainId` 来查询内存池的局部化状态：对于局部化内存池，它返回对应的局部性域 ID；对于非局部化内存池，则返回 `-1`。

若要通过设备指针反查某块显存分配的放置位置，可调用 `cudaPointerGetAttributes`。返回结构体中的 `cudaPointerAttributes.localityDomainOrdinal` 字段会给出该分配所属的局部性域序号；如果该分配未被局部化，则返回 `-1`：

```cpp
cudaPointerAttributes attributes {};
cudaPointerGetAttributes(&attributes, ptr);
int localityDomainId = attributes.localityDomainOrdinal;
```

## 4.8.5 编程指导（Programming Guidance）

为了有效实现工作负载的局部化，应当使用与其所访问显存位于**同一个局部性域**的计算资源来启动核函数。

仅对计算资源进行局部化、或者仅对显存进行局部化，通常**无法**带来性能提升。

如果某个核函数必须同时访问分布在多个局部性域中的显存，则应当通过实测评估对计算资源实施局部化是否确实具有收益。

### 4.8.5.1 采用分叉/汇合模式的局部化核函数（Localized Kernels With Fork/Join Pattern）

**分叉/汇合模式（Fork/Join Pattern）**利用事件（Event）和流等待（Stream Wait）来表达一个并行执行区域。应用程序通过 `cudaExecutionCtxStreamCreate` 为每个局部化绿色上下文各创建一条流，并额外使用一条主（父）流来协调这些局部化流。使用 `cudaEventCreateWithFlags` 为主流创建一个分叉事件（Fork Event），并为每条局部化流各创建一个汇合事件（Join Event）；当这些事件仅用于表达执行顺序时，应当禁用计时功能。

在**分叉（Fork）**阶段，在父流上记录分叉事件，并让每一条局部化流等待该事件。这样就能保证此前提交到父流上的任务严格先于所有局部化任务执行。随后，向各条局部化流提交彼此独立的计算任务，并确保每条流访问其对应局部性域中的显存。

在**汇合（Join）**阶段，在每条局部化流完成其工作后各自记录对应的汇合事件，并让父流等待所有这些汇合事件。由此，随后提交到父流上的任务便被严格定序在全部局部化任务完成之后。

```cpp
produceInputs<<<grid, block, 0, parentStream>>>(...);
cudaEventRecord(forkEvent, parentStream);

// localizedStreams[i] belongs to the green context for locality domain i.
for (int i = 0; i < localityDomainCount; i++) {
    cudaStreamWaitEvent(localizedStreams[i], forkEvent);
    processPartition<<<grid, block, 0, localizedStreams[i]>>>(...);
    cudaEventRecord(joinEvents[i], localizedStreams[i]);
}

for (int i = 0; i < localityDomainCount; i++) {
    cudaStreamWaitEvent(parentStream, joinEvents[i]);
}
consumeResults<<<grid, block, 0, parentStream>>>(...);
```

### 4.8.5.2 CUDA 图（CUDA Graphs）

CUDA 图（参见第 4.2 节）通过流捕获（Stream Capture）和显式图构建（Manual Graph Construction）两种方式支持局部性域。对于部分应用程序而言，使用 CUDA 图相比基于流的传统编程方式能够带来更优的性能表现。

#### 4.8.5.2.1 流捕获（Stream Capture）

上述分叉/汇合模式可以直接被捕获为一个 CUDA 图。在父流上启动流捕获，记录分叉事件，并让每一条局部化流等待该分叉事件。等待分叉事件的动作会自动将各条局部化流纳入与父流相同的捕获图中；提交至各局部化流的操作将转化为图中的并行分支。在所有局部化流提交完各自任务后，分别记录汇合事件，并让父流等待全部汇合事件，从而把所有并行分支重新汇合到父流上。在调用 `cudaStreamEndCapture` 之前，每一条参与捕获的子流都必须已汇合回起始流（Origin Stream）。

```cpp
cudaStreamBeginCapture(parentStream, cudaStreamCaptureModeGlobal);

// Record forkEvent, submit work to each localized stream, record the
// joinEvents, and make parentStream wait as in the fork/join example above.

cudaGraph_t graph;
cudaStreamEndCapture(parentStream, &graph);
```

每条子流的局部性约束都会被保留在其捕获生成的核函数节点中。即便后续将实例化后的可执行图（Executable Graph）提交到另一条不同的流上回放（Replay），图中的节点依然会在原本绑定的局部化 SM 上执行。用于启动图的流仅提供执行顺序语义，而不会替换节点内已记录的执行资源约束。

#### 4.8.5.2.2 显式图构建（Graph Construction）

同样的图拓扑也可以通过显式 API 手动构建：为每个局部性域添加一个核函数节点，并在 `cudaKernelNodeParamsV2.ctx` 中指定对应的局部化执行上下文。

```cpp
cudaGraph_t graph = nullptr;
cudaGraphCreate(&graph, 0);

std::vector<cudaGraphNode_t> localizedNodes(localityDomainCount);
for (int i = 0; i < localityDomainCount; i++) {
    cudaGraphNodeParams params = { CU_GRAPH_NODE_TYPE_KERNEL };
    params.kernel.kern = kernel;
    params.kernel.gridDim = grid;
    params.kernel.blockDim = block;
    params.kernel.kernelParams = kernelArgs[i];
    params.kernel.ctx = localizedContexts[i];

    cudaGraphAddNode(&localizedNodes[i], graph, nullptr, nullptr, 0, &params);
}
```

### 4.8.5.3 兼容性说明（Compatibility Notes）

- **vGPU、MIG 与 NUMA 模式设备**：不支持局部性域局部化，且只会报告 `1` 个局部性域。
- **Windows 平台上的 CUDA**：不支持局部性域局部化，且只会报告 `1` 个局部性域。
- **CUDA 检查点（CUDA Checkpoint）**：当局部化的绿色上下文被恢复（Restore）到另一台不同的设备上时，不保证保留原有的局部化属性；应用程序在恢复之后可能会出现性能下降。
- **MPS（Multi-Process Service）**：处于 **MLOPart 模式**的 MPS 会将每个 MLOPart 分区呈现为一个仅包含单个局部性域的独立 CUDA 设备；而 MPS 静态分区（Static Partitioning）则将整张设备视为单个局部性域。
