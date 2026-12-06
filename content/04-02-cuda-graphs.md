CUDA 图（CUDA Graphs）为 CUDA 提供了一种不同于流（Streams）的工作提交模型。一张图是由一系列操作（例如核函数启动、数据搬运等）及其相互之间的依赖关系连接而成的有向无环图。图的定义与其执行是完全分离的，这使得开发者可以定义一次图并反复启动执行。将图的定义与执行解耦能够带来两方面的重要优化：首先，与流相比，CPU 端的启动开销显著降低，因为大量准备工作已提前完成；其次，将整个工作流完整地呈现给 CUDA 运行时与驱动，使得系统能够执行在流这种逐段（piecewise）提交机制下无法实现的全局优化。

为了直观理解图所带来的优化，不妨观察流中发生的过程：每当你向一个流中提交一个核函数时，主机端驱动（host driver）都必须执行一系列操作来为该核函数在 GPU 上的执行做好准备。这些用于配置与启动核函数的准备工作构成了一笔固定开销，且每派发一个核函数都必须支付一次。对于执行时间很短的 GPU 核函数而言，这笔启动开销可能占到端到端总执行时间的相当大一部分。通过创建一张包含整个重复性工作流的 CUDA 图，这些配置与启动开销只需在图的实例化阶段一次性支付，此后图本身便可以极低的开销被反复启动。

## 4.2.1. 图结构（Graph Structure）

每个操作构成图中的一个**节点（node）**，操作之间的依赖关系构成图中的**边（edge）**。这些依赖关系约束了各操作的执行顺序。

一旦某个操作所依赖的全部前置节点都已完成，该操作即可在任意时刻被调度执行。具体调度决策完全交由 CUDA 系统负责。

### 4.2.1.1. 节点类型（Node Types）

图节点可以是以下任意一种类型：

- 核函数（kernel）
- CPU 函数调用（CPU function call）
- 内存拷贝（memory copy）
- 内存填充（memset）
- 空节点（empty node）
- 等待 CUDA 事件（waiting on a CUDA Event）
- 记录 CUDA 事件（recording a CUDA Event）
- 触发外部信号量（signalling an external semaphore）
- 等待外部信号量（waiting on an external semaphore）
- 条件节点（conditional node）
- 内存节点（memory node）
- 子图（child graph）：用于执行一张独立的嵌套图，如下图所示。

![图 24：子图节点示例（Child Graph Example），展示主图中嵌套一个独立子图的层级结构](/assets/images/child-graph.png)

*图 24：子图示例（Child Graph Example）。*

### 4.2.1.2. 边数据（Edge Data）

CUDA 12.3 在 CUDA 图中引入了**边数据（edge data）**。目前，非默认边数据的唯一用途是启用**编程式依赖启动（Programmatic Dependent Launch，PDL）**。

一般而言，边数据用于修饰某条边所表示的依赖关系，它由三个部分组成：**出端口（outgoing port）**、**入端口（incoming port）**以及**类型（type）**。出端口指定关联边在何时被触发；入端口指定目标节点的哪一部分依赖于该关联边；类型则用于修饰边两端节点之间的依赖关系语义。

端口取值与具体的节点类型和方向相关，边类型也可能仅限于特定节点类型。在所有情况下，零初始化（zero-initialized）的边数据都代表默认行为：出端口 `0` 表示等待整个上游任务完成，入端口 `0` 表示阻塞整个下游任务，边类型 `0` 表示具备内存同步语义的完整依赖关系。

在各类图 API 中，边数据通过与关联节点数组并行的数组作为可选参数传入。如果作为输入参数被省略，系统将使用零初始化的默认边数据；如果作为输出（查询）参数被省略，当被忽略的边数据全为零初始化值时 API 将正常接受，否则若调用会丢失非默认边数据信息，API 将返回 `cudaErrorLossyQuery`。

部分流捕获 API 也支持边数据，包括 `cudaStreamBeginCaptureToGraph()`、`cudaStreamGetCaptureInfo()` 和 `cudaStreamUpdateCaptureDependencies()`。在这些场景下，下游节点尚未存在，边数据关联在一条**悬空边（dangling edge / half edge）**上，该边要么在后续连接到新捕获的节点，要么在流捕获结束时被丢弃。需要注意的是，某些边类型并不等待上游节点的完全结束；在判断流捕获是否已完全汇合回源流（origin stream）时，这类边会被忽略，且不能在捕获结束时被直接丢弃（参见“流捕获”一节）。

目前没有任何节点类型定义了额外的入端口，仅核函数节点定义了额外的出端口。目前存在一种非默认依赖类型 `cudaGraphDependencyTypeProgrammatic`，用于在两个核函数节点之间启用编程式依赖启动。

## 4.2.2. 构建与运行图（Building and Running Graphs）

使用图提交工作分为三个截然不同的阶段：**定义（definition）**、**实例化（instantiation）**和**执行（execution）**。

- 在**定义（definition）**或**创建（creation）**阶段，程序创建对图中各项操作及其相互依赖关系的描述。
- **实例化（instantiation）**阶段对图模板拍摄一份快照，执行合法性校验，并提前完成大量工作配置与初始化，旨在最大限度减少启动时的开销。实例化后得到的对象称为**可执行图（executable graph）**。
- **可执行图（executable graph）**可以像其他任何 CUDA 工作一样被启动到某个流中，且无需重复实例化即可被反复启动任意多次。

### 4.2.2.1. 图的创建（Graph Creation）

图可以通过两种机制创建：使用显式图 API（Graph API）以及通过流捕获（stream capture）。

#### 4.2.2.1.1. 显式图 API（Graph APIs）

以下示例（省略了声明与其他样板代码）展示了如何创建下图所示的图结构。请注意其中使用 `cudaGraphCreate()` 创建空图，并使用 `cudaGraphAddNode()` 添加核函数节点及其依赖关系。CUDA Runtime API 文档列出了所有可用于添加节点和依赖的函数。

![图 25：使用显式图 API 创建包含四个核函数节点的菱形依赖图示例](/assets/images/create-a-graph.png)

*图 25：使用图 API 创建图示例（Creating a Graph Using Graph APIs Example）。*

```cpp
// Create the graph - it starts out empty
cudaGraphCreate(&graph, 0);

// Create the nodes and their dependencies
cudaGraphNode_t nodes[4];
cudaGraphNodeParams kParams = { cudaGraphNodeTypeKernel };
kParams.kernel.func         = (void *)kernelName;
kParams.kernel.gridDim.x    = kParams.kernel.gridDim.y  = kParams.kernel.gridDim.z  = 1;
kParams.kernel.blockDim.x   = kParams.kernel.blockDim.y = kParams.kernel.blockDim.z = 1;

cudaGraphAddNode(&nodes[0], graph, NULL, NULL, 0, &kParams);
cudaGraphAddNode(&nodes[1], graph, &nodes[0], NULL, 1, &kParams);
cudaGraphAddNode(&nodes[2], graph, &nodes[0], NULL, 1, &kParams);
cudaGraphAddNode(&nodes[3], graph, &nodes[1], NULL, 2, &kParams);
```

上述示例通过四个带有依赖关系的核函数节点演示了一张极简图的创建过程。在实际应用中，通常还会添加内存拷贝（memcpy）和内存填充（memset）等内存操作节点。关于所有用于添加节点的图 API 完整参考，请参阅《CUDA Runtime API 文档》。

> **注意**：CUDA 图 API 最初为每种节点类型都提供了独立的添加函数，例如 `cudaGraphAddKernelNode()` 或 `cudaGraphAddMemcpyNode()`。这些接口现已被单一的多态函数 `cudaGraphAddNode()` 所取代——该函数通过节点参数结构体的 `.type` 字段来判断正在添加的节点类型。非多态 API 将在未来被弃用，使用图 API 添加节点时推荐使用 `cudaGraphAddNode()`。

#### 4.2.2.1.2. 流捕获（Stream Capture）

流捕获提供了一种从现有基于流的 API 直接创建图的机制。只需用 `cudaStreamBeginCapture()` 和 `cudaStreamEndCapture()` 将一段向流提交工作的代码（包括既有代码）包裹起来即可，如下所示：

```cpp
cudaGraph_t graph;

cudaStreamBeginCapture(stream);

kernel_A<<< ..., stream >>>(...);
kernel_B<<< ..., stream >>>(...);
libraryCall(stream);
kernel_C<<< ..., stream >>>(...);

cudaStreamEndCapture(stream, &graph);
```

调用 `cudaStreamBeginCapture()` 会将目标流置于**捕获模式（capture mode）**。当一个流处于捕获模式时，提交到该流的工作并不会真正入队执行，而是会被逐步追加到一张正在构建的内部图中。随后调用 `cudaStreamEndCapture()` 即可返回这张图，同时结束该流的捕获模式。这种正由流捕获动态构建中的图称为**捕获图（capture graph）**。

流捕获可以用于除 `cudaStreamLegacy`（即“NULL 流”）之外的任何 CUDA 流。注意，流捕获**可以**用于 `cudaStreamPerThread`。如果程序原本使用的是传统默认流（legacy stream），通常可以在不改变程序功能的前提下将流 0 重新定义为每线程默认流（per-thread stream），详见“阻塞流、非阻塞流与默认流”一节。

可以调用 `cudaStreamIsCapturing()` 查询某个流当前是否正处于捕获模式。

此外，还可以调用 `cudaStreamBeginCaptureToGraph()` 将工作捕获到一张已存在的图中——此时工作不再捕获到内部新建的图，而是直接捕获到用户提供的目标图中。

##### 4.2.2.1.2.1. 跨流依赖与事件（Cross-stream Dependencies and Events）

流捕获能够处理通过 `cudaEventRecord()` 和 `cudaStreamWaitEvent()` 表达的跨流依赖，前提是被等待的事件是在同一张捕获图中记录的。

当事件在处于捕获模式的流中被记录时，会产生一个**捕获事件（captured event）**。捕获事件在语义上代表捕获图中的一组节点。

当另一个流等待某个捕获事件时，如果该流尚未处于捕获模式，它会被自动拉入捕获模式，并且该流中提交的下一个操作将额外依赖于该捕获事件所代表的节点集合。至此，这两条流都向同一张捕获图进行捕获。

当流捕获中存在跨流依赖时，`cudaStreamEndCapture()` 仍然必须在最初调用 `cudaStreamBeginCapture()` 的那条流上调用；这条流称为**源流（origin stream）**。所有因事件依赖而被拉入同一张捕获图的其他流，最终都必须通过事件重新汇合（join）回源流，如下图所示代码。调用 `cudaStreamEndCapture()` 后，所有正在向该捕获图进行捕获的流都会退出捕获模式。如果有任何分支流未能汇合回源流，整个捕获操作将会失败。

```cpp
// stream1 is the origin stream
cudaStreamBeginCapture(stream1);

kernel_A<<< ..., stream1 >>>(...);

// Fork into stream2
cudaEventRecord(event1, stream1);
cudaStreamWaitEvent(stream2, event1);

kernel_B<<< ..., stream1 >>>(...);
kernel_C<<< ..., stream2 >>>(...);

// Join stream2 back to origin stream (stream1)
cudaEventRecord(event2, stream2);
cudaStreamWaitEvent(stream1, event2);

kernel_D<<< ..., stream1 >>>(...);

// End capture in the origin stream
cudaStreamEndCapture(stream1, &graph);

// stream1 and stream2 no longer in capture mode
```

上述代码最终返回的图结构与图 25 所示完全一致。

> **注意**：当一条流退出捕获模式后，尽管中间被捕获的操作并未真正入队到该流执行，但后续提交到该流的下一个非捕获操作（如果有）依然会对进入捕获模式之前最近一次的非捕获操作保持依赖关系。

##### 4.2.2.1.2.2. 禁止与未支持的操作（Prohibited and Unhandled Operations）

对正在被捕获的流或捕获事件进行同步或查询其执行状态都是非法的，因为它们并不代表已调度执行的工作。同样，当某个设备或上下文中存在任意一条处于捕获模式的流时，对涵盖该流的更宽泛句柄（例如设备句柄或上下文句柄）进行执行状态查询或同步也是非法的。

当同一上下文中存在任意一条正在被捕获、且创建时未指定 `cudaStreamNonBlocking` 标志的流时，任何尝试使用传统默认流（legacy stream）的操作都是非法的。原因在于传统默认流在语义上始终涵盖这些阻塞流：向传统默认流提交工作会在其与被捕获流之间建立依赖关系，而查询或同步传统默认流则等价于查询或同步正在被捕获的流。

因此，在这种情况下调用同步 API 同样是非法的。例如 `cudaMemcpy()` 会将工作提交到传统默认流并在返回前对其进行同步，因而在捕获期间调用会导致错误。

> **注意**：作为一项通用规则，当某个依赖关系会把“被捕获的操作”与“未被捕获而是直接入队执行的操作”连接在一起时，CUDA 宁可返回错误，也不会静默忽略该依赖。唯一的例外是流进入或退出捕获模式的时刻：这一模式切换会切断紧邻切换前后的流中操作之间的依赖关系。

在正处于捕获模式的流中等待属于另一张捕获图的捕获事件（即试图合并两张独立的捕获图）是非法的。在正处于捕获模式的流中等待一个非捕获事件且未指定 `cudaEventWaitExternal` 标志同样是非法的。

还有少数向流中提交异步操作的 API 目前尚未被图支持，若对正在捕获的流调用这些 API（例如 `cudaStreamAttachMemAsync()`），将直接返回错误。

##### 4.2.2.1.2.3. 失效机制（Invalidation）

在流捕获期间一旦尝试执行非法操作，所有与之关联的捕获图都会被标记为**已失效（invalidated）**。当捕获图失效后，继续使用任何正在向该图捕获的流或与之关联的捕获事件都是非法的且会返回错误，直到调用 `cudaStreamEndCapture()` 结束捕获。该调用会将所有相关流退出捕获模式，同时返回一个错误码和一个 `NULL` 图句柄。

##### 4.2.2.1.2.4. 捕获内省（Capture Introspection）

可以使用 `cudaStreamGetCaptureInfo()` 对正在进行的流捕获操作进行内省检查。该函数允许用户获取当前捕获状态、该次捕获的进程内唯一 ID、底层的图对象，以及该流中下一个将被捕获节点的依赖列表与边数据。借助这些依赖信息，开发者可以获取该流中最近一次被捕获节点的句柄。

#### 4.2.2.1.3. 综合示例（Putting It All Together）

图 25 的示例经过简化，仅用于从概念上展示一张小型图。在实际使用 CUDA 图的应用程序中，无论是采用显式图 API 还是流捕获，实现都会更加完整和复杂。下面的代码并排对比了使用显式图 API 与流捕获两种方式来构建执行两阶段归约（two stage reduction）算法的 CUDA 图。

图 26 展示了该 CUDA 图的结构，它通过对下方代码调用 `cudaGraphDebugDotPrint` 导出并在做少量可读性微调后使用 Graphviz 渲染而成。

![图 26：两阶段归约核函数的 CUDA 图示例，包含 H2D 拷贝、一级归约、最终归约、D2H 拷贝与主机回调五个串行节点](/assets/images/cuda_graph_reduction.png)

*图 26：使用两阶段归约核函数的 CUDA 图示例（CUDA graph example using two stage reduction kernel）。*

**显式图 API（Graph API）版本**：

```cpp
void cudaGraphsManual(float  *inputVec_h,
                      float  *inputVec_d,
                      double *outputVec_d,
                      double *result_d,
                      size_t  inputSize,
                      size_t  numOfBlocks)
{
    cudaStream_t                 streamForGraph;
    cudaGraph_t                  graph;
    std::vector<cudaGraphNode_t> nodeDependencies;
    cudaGraphNode_t              memcpyNode, kernelNode;
    double                       result_h = 0.0;

    cudaStreamCreate(&streamForGraph);

    // cudaGraphAddNode is the unified node-creation API: one call for every node type,
    // driven by a cudaGraphNodeParams struct (a .type tag + a union of per-type params).
    // It replaces the previously used cudaGraphAddMemcpyNode/cudaGraphAddKernelNode calls. The struct
    // has reserved fields that must be zero, so it is re-zeroed with "= {}" before each node below.
    cudaGraphNodeParams nodeParams   = {};
    cudaMemcpy3DParms   memcpyParams = {0};

    memcpyParams.srcArray = NULL;
    memcpyParams.srcPos   = make_cudaPos(0, 0, 0);
    memcpyParams.srcPtr   = make_cudaPitchedPtr(inputVec_h, sizeof(float) * inputSize, inputSize, 1);
    memcpyParams.dstArray = NULL;
    memcpyParams.dstPos   = make_cudaPos(0, 0, 0);
    memcpyParams.dstPtr   = make_cudaPitchedPtr(inputVec_d, sizeof(float) * inputSize, inputSize, 1);
    memcpyParams.extent   = make_cudaExtent(sizeof(float) * inputSize, 1, 1);
    memcpyParams.kind     = cudaMemcpyHostToDevice;

    // Create an empty graph; nodes and edges will be added below.
    cudaGraphCreate(&graph, 0);

    // Node 1: H2D memcpy — no dependencies (NULL, 0), so it can start immediately.
    // For a memcpy node the cudaMemcpy3DParms goes into nodeParams.memcpy.copyParams
    // (the .memcpy union member is a wrapper struct, so the copy descriptor nests one level deeper).
    nodeParams                   = {};
    nodeParams.type              = cudaGraphNodeTypeMemcpy;
    nodeParams.memcpy.copyParams = memcpyParams;
    cudaGraphAddNode(&memcpyNode, graph, NULL, /*dependencyData=*/NULL, 0, &nodeParams);

    // Make the next node wait for this memcpy to finish before starting.
    nodeDependencies.push_back(memcpyNode);

    void *kernelArgs[4] = {(void *)&inputVec_d, (void *)&outputVec_d, &inputSize, &numOfBlocks};

    // Node 2: first reduction kernel — depends on the H2D memcpy completing.
    // Kernel params are set directly on the .kernel union member.
    nodeParams                       = {};
    nodeParams.type                  = cudaGraphNodeTypeKernel;
    nodeParams.kernel.func           = (void *)reduce;
    nodeParams.kernel.gridDim        = dim3(numOfBlocks, 1, 1);
    nodeParams.kernel.blockDim       = dim3(THREADS_PER_BLOCK, 1, 1);
    nodeParams.kernel.sharedMemBytes = 0;
    nodeParams.kernel.kernelParams   = (void **)kernelArgs;
    nodeParams.kernel.extra          = NULL;
    cudaGraphAddNode(
        &kernelNode, graph, nodeDependencies.data(), /*dependencyData=*/NULL, nodeDependencies.size(), &nodeParams);

    // Move dependency forward: the next node waits for this kernel.
    nodeDependencies.clear();
    nodeDependencies.push_back(kernelNode);

    void *kernelArgs2[3] = {(void *)&outputVec_d, (void *)&result_d, &numOfBlocks};

    // Node 3: final reduction kernel — depends on Node 2.
    nodeParams                       = {};
    nodeParams.type                  = cudaGraphNodeTypeKernel;
    nodeParams.kernel.func           = (void *)reduceFinal;
    nodeParams.kernel.gridDim        = dim3(1, 1, 1);
    nodeParams.kernel.blockDim       = dim3(THREADS_PER_BLOCK, 1, 1);
    nodeParams.kernel.sharedMemBytes = 0;
    nodeParams.kernel.kernelParams   = kernelArgs2;
    nodeParams.kernel.extra          = NULL;
    cudaGraphAddNode(
        &kernelNode, graph, nodeDependencies.data(), /*dependencyData=*/NULL, nodeDependencies.size(), &nodeParams);
    nodeDependencies.clear();
    nodeDependencies.push_back(kernelNode);

    memset(&memcpyParams, 0, sizeof(memcpyParams));

    memcpyParams.srcArray = NULL;
    memcpyParams.srcPos   = make_cudaPos(0, 0, 0);
    memcpyParams.srcPtr   = make_cudaPitchedPtr(result_d, sizeof(double), 1, 1);
    memcpyParams.dstArray = NULL;
    memcpyParams.dstPos   = make_cudaPos(0, 0, 0);
    memcpyParams.dstPtr   = make_cudaPitchedPtr(&result_h, sizeof(double), 1, 1);
    memcpyParams.extent   = make_cudaExtent(sizeof(double), 1, 1);
    memcpyParams.kind     = cudaMemcpyDeviceToHost;

    // Node 4: D2H memcpy — copies the scalar result back to the host.
    // Again the copy descriptor nests in nodeParams.memcpy.copyParams.
    nodeParams                   = {};
    nodeParams.type              = cudaGraphNodeTypeMemcpy;
    nodeParams.memcpy.copyParams = memcpyParams;
    cudaGraphAddNode(&memcpyNode, graph, nodeDependencies.data(), /*dependencyData=*/NULL, nodeDependencies.size(), &nodeParams);
    nodeDependencies.clear();
    nodeDependencies.push_back(memcpyNode);

    cudaGraphNode_t hostNode;
    callBackData_t  hostFnData;
    hostFnData.data    = &result_h;
    hostFnData.fn_name = "cudaGraphsManual";

    // Node 5: host callback — runs on the CPU after the D2H copy completes.
    // The .host member is cudaHostNodeParamsV2 (fn + userData, plus a syncMode field
    // left at 0 by the zero-init above).
    nodeParams               = {};
    nodeParams.type          = cudaGraphNodeTypeHost;
    nodeParams.host.fn       = myHostNodeCallback;
    nodeParams.host.userData = &hostFnData;
    cudaGraphAddNode(&hostNode, graph, nodeDependencies.data(), /*dependencyData=*/NULL, nodeDependencies.size(), &nodeParams);

    size_t numNodes = 0;
    cudaGraphGetNodes(graph, NULL, &numNodes);
    printf("Graph node count: %zu\n", numNodes);

    // Instantiate: compile the graph into an executable form (one-time cost).
    // This is where CUDA optimizes the schedule; repeated launches reuse this.
    cudaGraphExec_t graphExec;
    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

    // Demonstrates cudaGraphClone — in practice, cloning is useful when multiple CPU
    // threads need to launch the same graph concurrently, each with its own independent graphExec.
    cudaGraph_t     clonedGraph;
    cudaGraphExec_t clonedGraphExec;
    cudaGraphClone(&clonedGraph, graph);
    cudaGraphInstantiate(&clonedGraphExec, clonedGraph, NULL, NULL, 0);

    // Refill the host input before each launch so the graph's H2D copy processes
    // new data every time — one instantiated graph reused for different data.
    // The per-iteration sync ensures that copy finishes before we overwrite the buffer.
    for (int i = 0; i < GRAPH_LAUNCH_ITERATIONS; i++) {
        init_input(inputVec_h, inputSize);
        cudaGraphLaunch(graphExec, streamForGraph);
        cudaStreamSynchronize(streamForGraph);
    }

    printf("\nCloned graph:\n");
    for (int i = 0; i < GRAPH_LAUNCH_ITERATIONS; i++) {
        init_input(inputVec_h, inputSize);
        cudaGraphLaunch(clonedGraphExec, streamForGraph);
        cudaStreamSynchronize(streamForGraph);
    }

    cudaGraphExecDestroy(graphExec);
    cudaGraphExecDestroy(clonedGraphExec);
    cudaGraphDestroy(graph);
    cudaGraphDestroy(clonedGraph);
    cudaStreamDestroy(streamForGraph);
}
```

**流捕获（Stream Capture）版本**：

```cpp
void cudaGraphsUsingStreamCapture(float  *inputVec_h,
                                  float  *inputVec_d,
                                  double *outputVec_d,
                                  double *result_d,
                                  size_t  inputSize,
                                  size_t  numOfBlocks)
{
    cudaStream_t stream1, streamForGraph;
    cudaGraph_t  graph;
    double       result_h = 0.0;

    cudaStreamCreate(&stream1);
    cudaStreamCreate(&streamForGraph);

    // Begin capture: operations issued to stream1 are recorded, not executed.
    cudaStreamBeginCapture(stream1, cudaStreamCaptureModeGlobal);

    cudaMemcpyAsync(inputVec_d, inputVec_h, sizeof(float) * inputSize, cudaMemcpyDefault, stream1);

    reduce<<<numOfBlocks, THREADS_PER_BLOCK, 0, stream1>>>(inputVec_d, outputVec_d, inputSize, numOfBlocks);

    reduceFinal<<<1, THREADS_PER_BLOCK, 0, stream1>>>(outputVec_d, result_d, numOfBlocks);
    cudaMemcpyAsync(&result_h, result_d, sizeof(double), cudaMemcpyDefault, stream1);

    callBackData_t hostFnData = {0};
    hostFnData.data           = &result_h;
    hostFnData.fn_name        = "cudaGraphsUsingStreamCapture";
    cudaLaunchHostFunc(stream1, myHostNodeCallback, &hostFnData);

    // End capture: the runtime builds a graph from everything recorded above.
    // The resulting graph is structurally identical to the one built manually.
    cudaStreamEndCapture(stream1, &graph);

    size_t numNodes = 0;
    cudaGraphGetNodes(graph, NULL, &numNodes);
    printf("Graph node count: %zu\n", numNodes);

    // Instantiate the captured graph into an executable form.
    cudaGraphExec_t graphExec;
    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

    // Demonstrates cudaGraphClone — in practice, cloning is useful when multiple CPU
    // threads need to launch the same graph concurrently, each with its own independent graphExec.
    cudaGraph_t     clonedGraph;
    cudaGraphExec_t clonedGraphExec;
    cudaGraphClone(&clonedGraph, graph);
    cudaGraphInstantiate(&clonedGraphExec, clonedGraph, NULL, NULL, 0);

    // Refill the host input before each launch so the graph's H2D copy processes
    // new data every time — one instantiated graph reused for different data.
    // The per-iteration sync ensures that copy finishes before we overwrite the buffer.
    for (int i = 0; i < GRAPH_LAUNCH_ITERATIONS; i++) {
        init_input(inputVec_h, inputSize);
        cudaGraphLaunch(graphExec, streamForGraph);
        cudaStreamSynchronize(streamForGraph);
    }

    printf("\nCloned graph:\n");
    for (int i = 0; i < GRAPH_LAUNCH_ITERATIONS; i++) {
        init_input(inputVec_h, inputSize);
        cudaGraphLaunch(clonedGraphExec, streamForGraph);
        cudaStreamSynchronize(streamForGraph);
    }

    cudaGraphExecDestroy(graphExec);
    cudaGraphExecDestroy(clonedGraphExec);
    cudaGraphDestroy(graph);
    cudaGraphDestroy(clonedGraph);
    cudaStreamDestroy(stream1);
    cudaStreamDestroy(streamForGraph);
}
```

### 4.2.2.2. 图的实例化（Graph Instantiation）

无论图是通过显式图 API 还是流捕获创建的，在启动之前都必须先进行实例化以生成可执行图。假设 `cudaGraph_t graph` 已经成功创建，以下代码会将其图模板实例化为可执行图 `cudaGraphExec_t graphExec`：

```cpp
cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, 0);
```

### 4.2.2.3. 图的执行（Graph Execution）

图在创建并实例化为可执行图后即可被启动执行。假设 `cudaGraphExec_t graphExec` 已成功创建，以下代码片段会将其启动到指定流中：

```cpp
cudaGraphLaunch(graphExec, stream);
```

将上述流程串联起来，沿用 4.2.2.1.2 节的流捕获示例，完整地创建、实例化并启动一张图的代码如下：

```cpp
cudaGraph_t graph;

cudaStreamBeginCapture(stream);

kernel_A<<< ..., stream >>>(...);
kernel_B<<< ..., stream >>>(...);
libraryCall(stream);
kernel_C<<< ..., stream >>>(...);

cudaStreamEndCapture(stream, &graph);

cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, 0);
cudaGraphLaunch(graphExec, stream);
```

## 4.2.3. 更新已实例化的图（Updating Instantiated Graphs）

当工作流发生变化时，原先实例化的图就会过时，需要加以修改。对图结构的重大变更（例如拓扑结构或节点类型的改变）必须重新实例化，因为与拓扑相关的优化需要重新执行。然而，在许多常见场景中，图的拓扑保持不变，仅有个别节点参数（如核函数参数、显存地址等）发生变化。针对这种情况，CUDA 提供了轻量级的**图更新（Graph Update）**机制，允许在不重建整张图的前提下原地修改部分节点参数，其效率远高于重新实例化。

更新会在该图**下一次启动**时生效，因此不会影响此前已经发起的图执行——即便先前的图启动在调用更新时仍在 GPU 上运行。一张可执行图可以被反复更新并重新启动，因此同一个流中可以连续排队多次“更新—启动”序列。

CUDA 提供了两种更新已实例化图参数的机制：**整图更新（whole graph update）**与**单节点更新（individual node update）**。整图更新允许用户提供一个拓扑完全一致、但节点携带新参数的 `cudaGraph_t` 对象；单节点更新则允许用户显式地逐个修改指定节点的参数。当需要更新的节点数量很大，或者调用方并不掌握图的内部拓扑（例如图是通过对第三方库调用做流捕获生成的）时，使用更新后的 `cudaGraph_t` 更为便捷；而当需要改动的节点很少且用户持有目标节点的句柄时，单节点更新更为可取——它跳过了拓扑结构校验以及对未改动节点的逐一比对，因此在多数情况下效率更高。

此外，CUDA 还提供了单独启用（enable）或禁用（disable）各个节点的机制，且不影响这些节点当前保存的参数。

下文将逐一详细介绍每种方法。

### 4.2.3.1. 整图更新（Whole Graph Update）

`cudaGraphExecUpdate()` 允许用一张拓扑完全一致的图（“更新图”，updating graph）中的参数来更新已实例化的图（“原始图”，original graph）。更新图的拓扑必须与用于实例化该 `cudaGraphExec_t` 的原始图完全相同；此外，指定依赖关系的顺序也必须一致；最后，CUDA 需要对汇节点（sink nodes，即没有出边/下游依赖节点的终端节点）保持一致的排序，CUDA 依赖特定 API 的调用顺序来确保汇节点排序一致。

更明确地说，遵循以下规则即可确保 `cudaGraphExecUpdate()` 确定性地将原始图与更新图中的节点一一配对：

- 对于任意正在捕获的流，作用于该流的 API 调用必须按相同顺序执行，包括事件等待及其他不直接对应节点创建的 API 调用。
- 直接操作某个图节点入边的 API 调用（包括被捕获的流 API、节点添加 API 以及边添加/删除 API）必须按相同顺序执行；此外，通过数组向这些 API 传入依赖时，依赖在数组内部的排列顺序也必须一致。
- 汇节点必须保持一致的排序。汇节点是指在调用 `cudaGraphExecUpdate()` 时，最终图中不存在下游依赖节点/出边的节点。以下操作（若存在）会影响汇节点排序，且作为一个整体集合必须以相同的顺序执行：
  - 会产生汇节点的节点添加 API；
  - 会使某个节点变为汇节点的边删除操作；
  - 会将某个汇节点从正在捕获流的依赖集合中移除的 `cudaStreamUpdateCaptureDependencies()` 调用；
  - `cudaStreamEndCapture()`。

以下示例展示了如何使用该 API 更新已实例化的图：

```cpp
cudaGraphExec_t graphExec = NULL;

for (int i = 0; i < 10; i++) {
    cudaGraph_t graph;
    cudaGraphExecUpdateResult updateResult;
    cudaGraphNode_t errorNode;

    // In this example we use stream capture to create the graph.
    // You can also use the Graph API to produce a graph.
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

    // Call a user-defined, stream based workload, for example
    do_cuda_work(stream);

    cudaStreamEndCapture(stream, &graph);

    // If we've already instantiated the graph, try to update it directly
    // and avoid the instantiation overhead
    if (graphExec != NULL) {
        // If the graph fails to update, errorNode will be set to the
        // node causing the failure and updateResult will be set to a
        // reason code.
        cudaGraphExecUpdate(graphExec, graph, &errorNode, &updateResult);
    }

    // Instantiate during the first iteration or whenever the update
    // fails for any reason
    if (graphExec == NULL || updateResult != cudaGraphExecUpdateSuccess) {

        // If a previous update failed, destroy the cudaGraphExec_t
        // before re-instantiating it
        if (graphExec != NULL) {
            cudaGraphExecDestroy(graphExec);
        }
        // Instantiate graphExec from graph. The error node and
        // error message parameters are unused here.
        cudaGraphInstantiate(&graphExec, graph, 0);
    }

    cudaGraphDestroy(graph);
    cudaGraphLaunch(graphExec, stream);
    cudaStreamSynchronize(stream);
}
```

典型的工作流是：先通过流捕获或显式图 API 创建初始的 `cudaGraph_t`，然后正常实例化并启动。完成首次启动后，再以相同方式构建一张新的 `cudaGraph_t` 并调用 `cudaGraphExecUpdate()`。如果更新成功（由上例中的 `updateResult` 参数指示），则直接启动更新后的 `cudaGraphExec_t`；如果因任何原因更新失败，则调用 `cudaGraphExecDestroy()` 销毁原有 `cudaGraphExec_t`，并调用 `cudaGraphInstantiate()` 重新实例化。

你也可以直接修改原 `cudaGraph_t` 中的节点参数（例如调用 `cudaGraphKernelNodeSetParams()`）后再对 `cudaGraphExec_t` 执行整图更新，不过使用下一节介绍的显式单节点更新 API 往往更加高效。

条件句柄（conditional handle）的标志位和默认值也会作为整图更新的一部分一并更新。

更多用法与当前限制请参阅 Graph API 文档。

### 4.2.3.2. 单节点更新（Individual Node Update）

已实例化图中各个节点的参数可以直接更新。这既省去了重新实例化的开销，也免去了构建新 `cudaGraph_t` 的成本。如果与图的总节点数相比需要修改的节点寥寥无几，采用单节点更新效果最佳。下表列出了可用于更新 `cudaGraphExec_t` 节点的方法：

| API | 节点类型 |
| --- | --- |
| `cudaGraphExecKernelNodeSetParams()` | 核函数节点（Kernel node） |
| `cudaGraphExecMemcpyNodeSetParams()` | 内存拷贝节点（Memory copy node） |
| `cudaGraphExecMemsetNodeSetParams()` | 内存填充节点（Memory set node） |
| `cudaGraphExecHostNodeSetParams()` | 主机回调节点（Host node） |
| `cudaGraphExecChildGraphNodeSetParams()` | 子图节点（Child graph node） |
| `cudaGraphExecEventRecordNodeSetEvent()` | 事件记录节点（Event record node） |
| `cudaGraphExecEventWaitNodeSetEvent()` | 事件等待节点（Event wait node） |
| `cudaGraphExecExternalSemaphoresSignalNodeSetParams()` | 外部信号量触发节点（External semaphore signal node） |
| `cudaGraphExecExternalSemaphoresWaitNodeSetParams()` | 外部信号量等待节点（External semaphore wait node） |

更多用法与当前限制请参阅 Graph API 文档。

### 4.2.3.3. 单节点启用与禁用（Individual Node Enable）

已实例化图中的核函数（kernel）、内存填充（memset）和内存拷贝（memcpy）节点可以通过 `cudaGraphNodeSetEnabled()` API 动态启用或禁用。这允许开发者构建一张包含所需功能超集的图，并在每次启动前按需定制实际生效的节点。节点的启用状态可通过 `cudaGraphNodeGetEnabled()` 查询。

被禁用的节点在被重新启用之前，其功能等价于一个空节点（empty node）。启用或禁用操作不会影响节点保存的参数；节点的启用状态也不受单节点更新或 `cudaGraphExecUpdate()` 整图更新的影响。当节点处于禁用状态时对其进行的参数更新，会在该节点重新启用后生效。

更多用法与当前限制请参阅 Graph API 文档。

### 4.2.3.4. 图更新限制（Graph Update Limitations）

**核函数节点（Kernel nodes）**：

- 核函数所属的上下文（context）不能改变。
- 如果节点原本的核函数未使用 CUDA 动态并行（CUDA dynamic parallelism），则不能将其更新为使用了 CUDA 动态并行的核函数。

**`cudaMemset` 与 `cudaMemcpy` 节点**：

- 操作数所分配或映射到的 CUDA 设备不能改变。
- 源/目标内存必须与原源/目标内存分配自同一个上下文。
- 仅支持更新一维（1D）的 `cudaMemset`/`cudaMemcpy` 节点。

**`memcpy` 节点的额外限制**：

- 不支持更改源或目标的内存类型（例如 `cudaPitchedPtr`、`cudaArray_t` 等），也不支持更改传输方向/类型（即 `cudaMemcpyKind`）。

**外部信号量等待节点与触发节点**：

- 不支持更改信号量的数量。

**条件节点（Conditional nodes）**：

- 条件句柄的创建与赋值顺序在两张图之间必须保持一致。
- 不支持更改条件节点本身的参数（例如条件节点内的体图数量、节点上下文等）。
- 修改条件体图内部节点的参数仍需遵守上述各类型节点的更新规则。

**内存节点（Memory nodes）**：

- 如果某个 `cudaGraph_t` 当前已经被实例化为另一个 `cudaGraphExec_t`，则不能用该 `cudaGraph_t` 去更新其他 `cudaGraphExec_t`。

**无限制节点**：主机节点（host nodes）、事件记录节点（event record nodes）和事件等待节点（event wait nodes）的更新没有任何限制。

## 4.2.4. 条件图节点（Conditional Graph Nodes）

条件节点允许对包含在条件节点内部的图进行条件执行与循环执行。这使得动态与迭代工作流能够完全在图内部表达，从而将主机 CPU 解放出来并行处理其他任务。

当条件节点的所有前置依赖满足时，条件值的求值直接在设备端（GPU）完成。条件节点可以是以下三种类型之一：

- **条件 `IF` 节点**：在节点执行时，如果条件值非零，则执行其体图（body graph）一次。还可以提供一个可选的第二体图（`else` 分支），在节点执行时若条件值为零，则执行该第二体图一次。
- **条件 `WHILE` 节点**：在节点执行时，如果条件值非零，则执行其体图，并持续循环执行该体图直至条件值变为零。
- **条件 `SWITCH` 节点**：在节点执行时，如果条件值等于 $n$（从 0 开始索引），则执行第 $n$ 个体图一次；如果条件值不对应任何体图，则不启动任何体图。

条件值通过**条件句柄（conditional handle）**访问，该句柄必须在创建条件节点之前先行创建。设备端代码可以通过 `cudaGraphSetConditional()` 设置条件值。在创建句柄时还可以指定一个默认值，该默认值会在每次图启动时自动生效。

创建条件节点时，系统会自动生成空的体图并将句柄返回给用户以便填充。条件体图既可以使用显式图 API 填充，也可以通过 `cudaStreamBeginCaptureToGraph()` 进行流捕获填充。

条件节点支持嵌套。

### 4.2.4.1. 条件句柄（Conditional Handles）

条件值由 `cudaGraphConditionalHandle` 表示，通过 `cudaGraphConditionalHandleCreate()` 创建。

每个句柄必须且只能关联到一个条件节点。句柄无法显式销毁，因此用户无需对其生命周期进行额外追踪。

如果在创建句柄时指定了 `cudaGraphCondAssignDefault` 标志，那么在每次图执行开始时，条件值都会被自动初始化为指定的默认值。如果未提供该标志，则每次图执行开始时条件值是未定义的，代码不应假设条件值会在多次执行之间保留。

句柄关联的默认值与标志位会在整图更新时同步更新。

### 4.2.4.2. 条件节点体图要求（Conditional Node Body Graph Requirements）

**通用要求**：

- 体图中的所有节点必须驻留在同一台设备上。
- 体图只能包含核函数节点、空节点、内存拷贝节点、内存填充节点、子图节点以及条件节点。

**核函数节点要求**：

- 体图中的核函数不允许使用 CUDA 动态并行（CUDA Dynamic Parallelism）或设备端图启动（Device Graph Launch）。
- 只要未启用 MPS，允许使用协作核函数启动（Cooperative launches）。

**内存拷贝/填充（Memcpy/Memset）节点要求**：

- 仅允许涉及设备内存和/或锁页设备映射主机内存（pinned device-mapped host memory）的拷贝与填充操作。
- 不允许涉及 CUDA 数组（CUDA arrays）的拷贝与填充操作。
- 两个操作数在图实例化时都必须可被当前设备访问。注意，即使目标内存位于另一台设备上，拷贝操作仍由该图所驻留的设备执行。

### 4.2.4.3. 条件 IF 节点（Conditional IF Nodes）

当 `IF` 节点执行时，若条件值为非零，其体图将被执行一次。下图描绘了一张包含 3 个节点的图，其中间节点 `B` 即为一个条件 `IF` 节点：

![图 27：条件 IF 节点示意图，节点 B 根据条件句柄非零与否决定是否执行内部体图 D→E→F](/assets/images/conditional-if-node.png)

*图 27：条件 IF 节点（Conditional IF Node）。*

以下代码演示了如何创建包含 `IF` 条件节点的图。其中通过上游核函数设置条件值，并使用显式图 API 填充条件体图：

```cpp
__global__ void setHandle(cudaGraphConditionalHandle handle, int value)
{
    ...
    // Set the condition value to the value passed to the kernel
    cudaGraphSetConditional(handle, value);
    ...
}

void graphSetup() {
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t node;
    void *kernelArgs[2];
    int value = 1;

    // Create the graph
    cudaGraphCreate(&graph, 0);

    // Create the conditional handle; because no default value is provided, the condition value is undefined at the start of each graph execution
    cudaGraphConditionalHandle handle;
    cudaGraphConditionalHandleCreate(&handle, graph);

    // Use a kernel upstream of the conditional to set the handle value
    cudaGraphNodeParams params = { cudaGraphNodeTypeKernel };
    params.kernel.func = (void *)setHandle;
    params.kernel.gridDim.x = params.kernel.gridDim.y = params.kernel.gridDim.z = 1;
    params.kernel.blockDim.x = params.kernel.blockDim.y = params.kernel.blockDim.z = 1;
    params.kernel.kernelParams = kernelArgs;
    kernelArgs[0] = &handle;
    kernelArgs[1] = &value;
    cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &params);

    // Create and add the conditional node
    cudaGraphNodeParams cParams = { cudaGraphNodeTypeConditional };
    cParams.conditional.handle = handle;
    cParams.conditional.type   = cudaGraphCondTypeIf;
    cParams.conditional.size   = 1; // There is only an "if" body graph
    cudaGraphAddNode(&node, graph, &node, nullptr, 1, &cParams);

    // Get the body graph of the conditional node
    cudaGraph_t bodyGraph = cParams.conditional.phGraph_out[0];

    // Populate the body graph of the IF conditional node
    ...
    cudaGraphAddNode(&node, bodyGraph, nullptr, nullptr, 0, &params);

    // Instantiate and launch the graph
    cudaGraphInstantiate(&graphExec, graph, 0);
    cudaGraphLaunch(graphExec, 0);
    cudaDeviceSynchronize();

    // Clean up
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
}
```

`IF` 节点还可以拥有一个可选的第二体图（`else` 体图）；当节点执行且条件值为零时，该第二体图将被执行一次：

```cpp
void graphSetup() {
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t node;
    void *kernelArgs[2];
    int value = 1;

    // Create the graph
    cudaGraphCreate(&graph, 0);

    // Create the conditional handle; because no default value is provided, the condition value is undefined at the start of each graph execution
    cudaGraphConditionalHandle handle;
    cudaGraphConditionalHandleCreate(&handle, graph);

    // Use a kernel upstream of the conditional to set the handle value
    cudaGraphNodeParams params = { cudaGraphNodeTypeKernel };
    params.kernel.func = (void *)setHandle;
    params.kernel.gridDim.x = params.kernel.gridDim.y = params.kernel.gridDim.z = 1;
    params.kernel.blockDim.x = params.kernel.blockDim.y = params.kernel.blockDim.z = 1;
    params.kernel.kernelParams = kernelArgs;
    kernelArgs[0] = &handle;
    kernelArgs[1] = &value;
    cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &params);

    // Create and add the IF conditional node
    cudaGraphNodeParams cParams = { cudaGraphNodeTypeConditional };
    cParams.conditional.handle = handle;
    cParams.conditional.type   = cudaGraphCondTypeIf;
    cParams.conditional.size   = 2; // There is both an "if" and an "else" body graph
    cudaGraphAddNode(&node, graph, &node, nullptr, 1, &cParams);

    // Get the body graphs of the conditional node
    cudaGraph_t ifBodyGraph = cParams.conditional.phGraph_out[0];
    cudaGraph_t elseBodyGraph = cParams.conditional.phGraph_out[1];

    // Populate the body graphs of the IF conditional node
    ...
    cudaGraphAddNode(&node, ifBodyGraph, nullptr, nullptr, 0, &params);
    ...
    cudaGraphAddNode(&node, elseBodyGraph, nullptr, nullptr, 0, &params);

    // Instantiate and launch the graph
    cudaGraphInstantiate(&graphExec, graph, 0);
    cudaGraphLaunch(graphExec, 0);
    cudaDeviceSynchronize();

    // Clean up
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
}
```

### 4.2.4.4. 条件 WHILE 节点（Conditional WHILE Nodes）

只要条件值保持非零，`WHILE` 节点的体图就会被持续执行。条件值会在节点开始执行时以及每次体图执行完毕后被求值。下图描绘了一张包含 3 个节点的图，其中间节点 `B` 为条件 `WHILE` 节点：

![图 28：条件 WHILE 节点示意图，节点 B 在条件非零期间循环执行内部体图直至条件归零](/assets/images/conditional-while-node.png)

*图 28：条件 WHILE 节点（Conditional WHILE Node）。*

以下代码展示了创建包含 `WHILE` 条件节点的图。句柄使用 `cudaGraphCondAssignDefault` 创建默认值 `1`，从而省去了额外的上游初始化核函数；条件体图使用显式图 API 填充：

```cpp
__global__ void loopKernel(cudaGraphConditionalHandle handle, char *dPtr)
{
   // Decrement the value of dPtr and set the condition value to 0 once dPtr is 0
   if (--(*dPtr) == 0) {
      cudaGraphSetConditional(handle, 0);
   }
}

void graphSetup() {
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t node;
    void *kernelArgs[2];

    // Allocate a byte of device memory to use as input
    char *dPtr;
    cudaMalloc((void **)&dPtr, 1);

    // Create the graph
    cudaGraphCreate(&graph, 0);

    // Create the conditional handle with a default value of 1
    cudaGraphConditionalHandle handle;
    cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault);

    // Create and add the WHILE conditional node
    cudaGraphNodeParams cParams = { cudaGraphNodeTypeConditional };
    cParams.conditional.handle = handle;
    cParams.conditional.type   = cudaGraphCondTypeWhile;
    cParams.conditional.size   = 1;
    cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &cParams);

    // Get the body graph of the conditional node
    cudaGraph_t bodyGraph = cParams.conditional.phGraph_out[0];

    // Populate the body graph of the conditional node
    cudaGraphNodeParams params = { cudaGraphNodeTypeKernel };
    params.kernel.func = (void *)loopKernel;
    params.kernel.gridDim.x = params.kernel.gridDim.y = params.kernel.gridDim.z = 1;
    params.kernel.blockDim.x = params.kernel.blockDim.y = params.kernel.blockDim.z = 1;
    params.kernel.kernelParams = kernelArgs;
    kernelArgs[0] = &handle;
    kernelArgs[1] = &dPtr;
    cudaGraphAddNode(&node, bodyGraph, nullptr, nullptr, 0, &params);

    // Initialize device memory, instantiate, and launch the graph
    cudaMemset(dPtr, 10, 1); // Set dPtr to 10; the loop will run until dPtr is 0
    cudaGraphInstantiate(&graphExec, graph, 0);
    cudaGraphLaunch(graphExec, 0);
    cudaDeviceSynchronize();

    // Clean up
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
    cudaFree(dPtr);
}
```

### 4.2.4.5. 条件 SWITCH 节点（Conditional SWITCH Nodes）

当 `SWITCH` 节点执行时，如果条件值等于 $n$（从 0 开始索引），则执行其第 $n$ 个体图一次。下图描绘了一张包含 3 个节点的图，其中间节点 `B` 为条件 `SWITCH` 节点：

![图 29：条件 SWITCH 节点示意图，节点 B 根据条件句柄的整数索引选择执行对应的体图分支](/assets/images/conditional-switch-node.png)

*图 29：条件 SWITCH 节点（Conditional SWITCH Node）。*

以下代码演示了如何创建包含 `SWITCH` 条件节点的图。条件值由上游核函数设置，各个分支体图通过显式图 API 填充：

```cpp
__global__ void setHandle(cudaGraphConditionalHandle handle, int value)
{
    ...
    // Set the condition value to the value passed to the kernel
    cudaGraphSetConditional(handle, value);
    ...
}

void graphSetup() {
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t node;
    void *kernelArgs[2];
    int value = 1;

    // Create the graph
    cudaGraphCreate(&graph, 0);

    // Create the conditional handle; because no default value is provided, the condition value is undefined at the start of each graph execution
    cudaGraphConditionalHandle handle;
    cudaGraphConditionalHandleCreate(&handle, graph);

    // Use a kernel upstream of the conditional to set the handle value
    cudaGraphNodeParams params = { cudaGraphNodeTypeKernel };
    params.kernel.func = (void *)setHandle;
    params.kernel.gridDim.x = params.kernel.gridDim.y = params.kernel.gridDim.z = 1;
    params.kernel.blockDim.x = params.kernel.blockDim.y = params.kernel.blockDim.z = 1;
    params.kernel.kernelParams = kernelArgs;
    kernelArgs[0] = &handle;
    kernelArgs[1] = &value;
    cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &params);

    // Create and add the conditional SWITCH node
    cudaGraphNodeParams cParams = { cudaGraphNodeTypeConditional };
    cParams.conditional.handle = handle;
    cParams.conditional.type   = cudaGraphCondTypeSwitch;
    cParams.conditional.size   = 5;
    cudaGraphAddNode(&node, graph, &node, nullptr, 1, &cParams);

    // Get the body graphs of the conditional node
    cudaGraph_t *bodyGraphs = cParams.conditional.phGraph_out;

    // Populate the body graphs of the SWITCH conditional node
    ...
    cudaGraphAddNode(&node, bodyGraphs[0], nullptr, nullptr, 0, &params);
    ...
    cudaGraphAddNode(&node, bodyGraphs[4], NULL, 0, &params);

    // Instantiate and launch the graph
    cudaGraphInstantiate(&graphExec, graph, 0);
    cudaGraphLaunch(graphExec, 0);
    cudaDeviceSynchronize();

    // Clean up
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
}
```

## 4.2.5. 图内存节点（Graph Memory Nodes）

### 4.2.5.1. 简介（Introduction）

图内存节点（Graph memory nodes）允许图自身创建并拥有显存分配。图内存节点遵循 **GPU 序生命周期语义（GPU ordered lifetime semantics）**，该语义精确规定了设备端在何时允许访问这块内存。借助这种 GPU 序生命周期语义，驱动能够自动管理内存复用；其语义与流序分配 API `cudaMallocAsync` 和 `cudaFreeAsync` 保持一致——这两个 API 也可以在创建图时通过流捕获直接录制为图内存节点。

图分配在整张图的生命周期内（包括反复实例化与反复启动）拥有**固定的虚拟地址**。因此，图中的其他操作可以直接引用该虚拟地址而无需执行图更新，即便 CUDA 底层更换了其对应的物理显存页也不受影响。在同一张图内部，图序生命周期互不重叠的不同分配可以复用相同的底层物理内存。

此外，CUDA 还可以依据 GPU 序生命周期语义，通过虚拟地址别名映射（aliasing virtual address mappings）在多张图之间复用同一块物理内存。例如，当不同的图被依次启动到同一条流中时，CUDA 可以将同一份物理内存以虚拟别名的方式映射到各张图的独立虚拟地址上，以满足单图生命周期的分配需求。

### 4.2.5.2. API 基础（API Fundamentals）

图内存节点既可以表示内存分配动作，也可以表示内存释放动作。简称上，分配内存的节点称为**分配节点（allocation nodes）**，释放内存的节点称为**释放节点（free nodes）**，由分配节点创建的内存分配称为**图分配（graph allocations）**。CUDA 在创建分配节点时即为其分配虚拟地址。虽然该虚拟地址在分配节点的整个生命周期内固定不变，但内存中的内容不会在释放操作之后持续保留，可能会被指向其他分配的访存操作覆盖。

每当图运行一次，图分配都会被视作重新创建。与节点的生命周期不同，**图分配的生命周期**始于 GPU 执行到达该分配节点之时，止于以下任一事件发生之时：

- GPU 执行到达对应的释放图节点；
- GPU 执行到达对应的流序释放调用 `cudaFreeAsync()`；
- 主机端立即执行同步释放调用 `cudaFree()`。

> **注意**：销毁图（`cudaGraphDestroy` / `cudaGraphExecDestroy`）并不会自动释放任何仍然存活的图分配内存，即便它结束了分配节点本身的生命周期。这类分配必须在后续通过另一张图、或调用 `cudaFreeAsync()` / `cudaFree()` 显式释放。

与图中的其他结构一样，图内存节点在图内通过依赖边排序。程序必须保证所有访问图内存的操作满足：

- 在依赖序上晚于分配节点；
- 在依赖序上早于释放该内存的操作。

图分配的生命周期通常按照 GPU 实际执行顺序（而非主机 API 调用顺序）开始与结束。**GPU 序（GPU ordering）**指的是工作在 GPU 上真正运行的顺序，而不是工作被入队或描述的顺序。因此，图分配被称为“GPU 序（GPU ordered）”分配。

#### 4.2.5.2.1. 图节点 API（Graph Node APIs）

图内存节点可以使用统一的节点创建 API `cudaGraphAddNode` 显式创建。添加 `cudaGraphNodeTypeMemAlloc` 类型节点时，分配得到的设备虚拟地址会通过传入的 `cudaGraphNodeParams` 结构体中的 `alloc::dptr` 字段返回给用户。分配图内部所有使用该图分配的操作，在依赖关系上都必须排在分配节点之后；同样，任何释放节点都必须排在图内所有对该分配的访问之后。释放节点使用 `cudaGraphAddNode` 并指定节点类型 `cudaGraphNodeTypeMemFree` 创建。

下图给出了一张包含分配节点与释放节点的示例图：核函数节点 **a**、**b** 和 **c** 均排在分配节点之后、释放节点之前，因此它们可以安全访问该分配；核函数节点 **e** 未排在分配节点之后，故无法安全访问该内存；核函数节点 **d** 未排在释放节点之前，同样无法安全访问该内存。

![图 30：包含分配节点与释放节点的依赖图示例，展示合法访问区（a、b、c）与越界访问节点（d、e）](/assets/images/kernel-nodes.png)

*图 30：核函数节点与图内存节点依赖关系示例（Kernel Nodes）。*

以下代码片段构建了上图所示的图结构：

```cpp
// Create the graph - it starts out empty
cudaGraphCreate(&graph, 0);

// parameters for a basic allocation
cudaGraphNodeParams params = { cudaGraphNodeTypeMemAlloc };
params.alloc.poolProps.allocType = cudaMemAllocationTypePinned;
params.alloc.poolProps.location.type = cudaMemLocationTypeDevice;
// specify device 0 as the resident device
params.alloc.poolProps.location.id = 0;
params.alloc.bytesize = size;

cudaGraphAddNode(&allocNode, graph, NULL, NULL, 0, &params);

// create a kernel node that uses the graph allocation
cudaGraphNodeParams nodeParams = { cudaGraphNodeTypeKernel };
nodeParams.kernel.kernelParams[0] = params.alloc.dptr;
// ...set other kernel node parameters...

// add the kernel node to the graph
cudaGraphAddNode(&a, graph, &allocNode, NULL, 1, &nodeParams);
cudaGraphAddNode(&b, graph, &a, NULL, 1, &nodeParams);
cudaGraphAddNode(&c, graph, &a, NULL, 1, &nodeParams);
cudaGraphNode_t dependencies[2];
// kernel nodes b and c are using the graph allocation, so the freeing node must depend on them.  Since the dependency of node b on node a establishes an indirect dependency, the free node does not need to explicitly depend on node a.
dependencies[0] = b;
dependencies[1] = c;
cudaGraphNodeParams freeNodeParams = { cudaGraphNodeTypeMemFree };
freeNodeParams.free.dptr = params.alloc.dptr;
cudaGraphAddNode(&freeNode, graph, dependencies, NULL, 2, freeNodeParams);
// free node does not depend on kernel node d, so it must not access the freed graph allocation.
cudaGraphAddNode(&d, graph, &c, NULL, 1, &nodeParams);

// node e does not depend on the allocation node, so it must not access the allocation.  This would be true even if the freeNode depended on kernel node e.
cudaGraphAddNode(&e, graph, NULL, NULL, 0, &nodeParams);
```

#### 4.2.5.2.2. 流捕获（Stream Capture）

图内存节点也可以通过捕获流序分配与释放调用 `cudaMallocAsync` 和 `cudaFreeAsync` 自动生成。在这种情况下，被捕获的分配 API 返回的虚拟地址可以直接被图内其他操作使用。由于流序依赖会被完整捕获为图依赖，只要原始流代码本身符合流序分配 API 的顺序要求，生成的图内存节点就自然满足相对于图内其他操作的正确排序约束。

为清晰起见，忽略核函数节点 **d** 和 **e**，以下代码片段演示了如何通过流捕获构建与上图等价的图：

```cpp
cudaMallocAsync(&dptr, size, stream1);
kernel_A<<< ..., stream1 >>>(dptr, ...);

// Fork into stream2
cudaEventRecord(event1, stream1);
cudaStreamWaitEvent(stream2, event1);

kernel_B<<< ..., stream1 >>>(dptr, ...);
// event dependencies translated into graph dependencies, so the kernel node created by the capture of kernel C will depend on the allocation node created by capturing the cudaMallocAsync call.
kernel_C<<< ..., stream2 >>>(dptr, ...);

// Join stream2 back to origin stream (stream1)
cudaEventRecord(event2, stream2);
cudaStreamWaitEvent(stream1, event2);

// Free depends on all work accessing the memory.
cudaFreeAsync(dptr, stream1);

// End capture in the origin stream
cudaStreamEndCapture(stream1, &graph);
```

#### 4.2.5.2.3. 在分配图之外访问与释放图内存（Accessing and Freeing Graph Memory Outside of the Allocating Graph）

图分配不必非得由分配图自身释放。当一张图没有释放某项分配时，该分配在图执行结束后仍然存活，并可被后续的 CUDA 操作继续访问。只要访问操作通过 CUDA 事件或其他流排序机制被严格排在分配操作之后，就可以在另一张图中或直接通过流操作访问该分配。随后，该分配可以通过常规的 `cudaFree`、`cudaFreeAsync`，或者通过启动另一张包含对应释放节点的图来释放，亦可在再次启动原分配图时释放（前提是该分配图在实例化时启用了 `cudaGraphInstantiateFlagAutoFreeOnLaunch` 标志）。在内存释放后再访问它是非法的——释放操作必须通过图依赖、CUDA 事件或其他流排序机制严格排在所有访问该内存的操作之后。

> **注意**：由于图分配可能共享底层物理内存，释放操作必须在所有设备操作彻底完成后才能执行。带外同步（out-of-band synchronization，例如计算核函数内部基于全局内存标志位的自旋同步）不足以建立内存写入与释放操作之间的合法排序。更多一致性（consistency）与相干性（coherency）规则，请参阅“虚拟别名支持（Virtual Aliasing Support）”。

以下三段代码分别展示了在分配图之外访问图分配时正确建立顺序关系的三种模式：使用单条流、使用跨流 CUDA 事件，以及使用内嵌在分配图与释放图中的外部事件节点。

第一种，通过单条流建立顺序：

```cpp
// Contents of allocating graph
void *dptr;
cudaGraphNodeParams params = { cudaGraphNodeTypeMemAlloc };
params.alloc.poolProps.allocType = cudaMemAllocationTypePinned;
params.alloc.poolProps.location.type = cudaMemLocationTypeDevice;
params.alloc.bytesize = size;
cudaGraphAddNode(&allocNode, allocGraph, NULL, NULL, 0, &params);
dptr = params.alloc.dptr;

cudaGraphInstantiate(&allocGraphExec, allocGraph, 0);

cudaGraphLaunch(allocGraphExec, stream);
kernel<<< ..., stream >>>(dptr, ...);
cudaFreeAsync(dptr, stream);
```

第二种，通过在流间记录与等待 CUDA 事件建立顺序：

```cpp
// Contents of allocating graph
void *dptr;

// Contents of allocating graph
cudaGraphAddNode(&allocNode, allocGraph, NULL, NULL, 0, &allocNodeParams);
dptr = allocNodeParams.alloc.dptr;

// contents of consuming/freeing graph
kernelNodeParams.kernel.kernelParams[0] = allocNodeParams.alloc.dptr;
cudaGraphAddNode(&freeNode, freeGraph, NULL, NULL, 1, dptr);

cudaGraphInstantiate(&allocGraphExec, allocGraph, 0);
cudaGraphInstantiate(&freeGraphExec, freeGraph, 0);

cudaGraphLaunch(allocGraphExec, allocStream);

// establish the dependency of stream2 on the allocation node
// note: the dependency could also have been established with a stream synchronize operation
cudaEventRecord(allocEvent, allocStream);
cudaStreamWaitEvent(stream2, allocEvent);

kernel<<< ..., stream2 >>> (dptr, ...);

// establish the dependency between the stream 3 and the allocation use
cudaStreamRecordEvent(streamUseDoneEvent, stream2);
cudaStreamWaitEvent(stream3, streamUseDoneEvent);

// it is now safe to launch the freeing graph, which may also access the memory
cudaGraphLaunch(freeGraphExec, stream3);
```

第三种，通过使用嵌入图中的外部事件节点建立顺序：

```cpp
// Contents of allocating graph
void *dptr;
cudaEvent_t allocEvent; // event indicating when the allocation will be ready for use.
cudaEvent_t streamUseDoneEvent; // event indicating when the stream operations are done with the allocation.

// Contents of allocating graph with event record node
cudaGraphAddNode(&allocNode, allocGraph, NULL, NULL, 0, &allocNodeParams);
dptr = allocNodeParams.alloc.dptr;
// note: this event record node depends on the alloc node

cudaGraphNodeParams allocEventNodeParams = { cudaGraphNodeTypeEventRecord };
allocEventNodeParams.eventRecord.event = allocEvent;
cudaGraphAddNode(&recordNode, allocGraph, &allocNode, NULL, 1, allocEventNodeParams);
cudaGraphInstantiate(&allocGraphExec, allocGraph, 0);

// contents of consuming/freeing graph with event wait nodes
cudaGraphNodeParams streamWaitEventNodeParams = { cudaGraphNodeTypeEventWait };
streamWaitEventNodeParams.eventWait.event = streamUseDoneEvent;
cudaGraphAddNode(&streamUseDoneEventNode, waitAndFreeGraph, NULL, NULL, 0, streamWaitEventNodeParams);

cudaGraphNodeParams allocWaitEventNodeParams = { cudaGraphNodeTypeEventWait };
allocWaitEventNodeParams.eventWait.event = allocEvent;
cudaGraphAddNode(&allocReadyEventNode, waitAndFreeGraph, NULL, NULL, 0, allocWaitEventNodeParams);

kernelNodeParams->kernelParams[0] = allocNodeParams.alloc.dptr;

// The allocReadyEventNode provides ordering with the alloc node for use in a consuming graph.
cudaGraphAddNode(&kernelNode, waitAndFreeGraph, &allocReadyEventNode, NULL, 1, &kernelNodeParams);

// The free node has to be ordered after both external and internal users.
// Thus the node must depend on both the kernelNode and the streamUseDoneEventNode.
dependencies[0] = kernelNode;
dependencies[1] = streamUseDoneEventNode;

cudaGraphNodeParams freeNodeParams = { cudaGraphNodeTypeMemFree };
freeNodeParams.free.dptr = dptr;
cudaGraphAddNode(&freeNode, waitAndFreeGraph, &dependencies, NULL, 2, freeNodeParams);
cudaGraphInstantiate(&waitAndFreeGraphExec, waitAndFreeGraph, 0);

cudaGraphLaunch(allocGraphExec, allocStream);

// establish the dependency of stream2 on the event node satisfies the ordering requirement
cudaStreamWaitEvent(stream2, allocEvent);
kernel<<< ..., stream2 >>> (dptr, ...);
cudaStreamRecordEvent(streamUseDoneEvent, stream2);

// the event wait node in the waitAndFreeGraphExec establishes the dependency on the "readyForFreeEvent" that is needed to prevent the kernel running in stream two from accessing the allocation after the free node in execution order.
cudaGraphLaunch(waitAndFreeGraphExec, stream3);
```

#### 4.2.5.2.4. `cudaGraphInstantiateFlagAutoFreeOnLaunch`

通常情况下，如果一张图仍有未释放的内存分配，CUDA 会禁止再次启动该图，因为在同一地址上重复分配会导致内存泄漏。在实例化图时传入 `cudaGraphInstantiateFlagAutoFreeOnLaunch` 标志，即可允许该图在尚存未释放分配的情况下被重新启动——此时，新一轮启动会自动为其未释放的分配插入异步释放操作。

“启动时自动释放”非常适用于**单生产者—多消费者（single-producer multiple-consumer）**算法。在每次迭代中，生产者图创建若干内存分配，而根据运行时条件，一组动态变化的消费者会访问这些分配。由于执行序列动态可变，任意单个消费者都无法擅自释放这些分配（因为后续可能还有其他消费者需要访问）。启用 `cudaGraphInstantiateFlagAutoFreeOnLaunch` 后，启动循环无需手动追踪生产者的各项分配，相关内存管理信息得以封装隔离在生产者的创建与销毁逻辑内部。总体而言，该标志大幅简化了那些原本不得不在每次重新启动前逐一释放图所拥有内存的算法。

> **注意**：`cudaGraphInstantiateFlagAutoFreeOnLaunch` 标志并不会改变图销毁时的行为。即便图是用该标志实例化的，应用程序在销毁图前仍必须显式释放任何未释放的内存，以避免内存泄漏。以下代码展示了如何使用 `cudaGraphInstantiateFlagAutoFreeOnLaunch` 来简化单生产者—多消费者算法：

```cpp
// Create producer graph which allocates memory and populates it with data
cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
cudaMallocAsync(&data1, blocks * threads, cudaStreamPerThread);
cudaMallocAsync(&data2, blocks * threads, cudaStreamPerThread);
produce<<<blocks, threads, 0, cudaStreamPerThread>>>(data1, data2);
...
cudaStreamEndCapture(cudaStreamPerThread, &graph);
cudaGraphInstantiateWithFlags(&producer,
                              graph,
                              cudaGraphInstantiateFlagAutoFreeOnLaunch);
cudaGraphDestroy(graph);

// Create first consumer graph by capturing an asynchronous library call
cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
consumerFromLibrary(data1, cudaStreamPerThread);
cudaStreamEndCapture(cudaStreamPerThread, &graph);
cudaGraphInstantiateWithFlags(&consumer1, graph, 0); //regular instantiation
cudaGraphDestroy(graph);

// Create second consumer graph
cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
consume2<<<blocks, threads, 0, cudaStreamPerThread>>>(data2);
...
cudaStreamEndCapture(cudaStreamPerThread, &graph);
cudaGraphInstantiateWithFlags(&consumer2, graph, 0);
cudaGraphDestroy(graph);

// Launch in a loop
bool launchConsumer2 = false;
do {
    cudaGraphLaunch(producer, myStream);
    cudaGraphLaunch(consumer1, myStream);
    if (launchConsumer2) {
        cudaGraphLaunch(consumer2, myStream);
    }
} while (determineAction(&launchConsumer2));

cudaFreeAsync(data1, myStream);
cudaFreeAsync(data2, myStream);

cudaGraphExecDestroy(producer);
cudaGraphExecDestroy(consumer1);
cudaGraphExecDestroy(consumer2);
```

#### 4.2.5.2.5. 子图中的内存节点（Memory Nodes in Child Graphs）

CUDA 12.9 引入了将子图所有权转移（move）给父图的能力。所有权已转移给父图的子图允许包含内存分配节点和内存释放节点。这使得包含分配或释放节点的子图可以在添加到父图之前独立构造。

子图所有权被转移后，需遵守以下限制：

- 不能被单独实例化或单独销毁；
- 不能再作为另一张独立父图的子图被添加；
- 不能作为参数传给 `cuGraphExecUpdate`；
- 不能再向其添加额外的内存分配或释放节点。

```cpp
// Create the child graph
cudaGraphCreate(&child, 0);

// parameters for a basic allocation
cudaGraphNodeParams allocNodeParams = { cudaGraphNodeTypeMemAlloc };
allocNodeParams.alloc.poolProps.allocType = cudaMemAllocationTypePinned;
allocNodeParams.alloc.poolProps.location.type = cudaMemLocationTypeDevice;
// specify device 0 as the resident device
allocNodeParams.alloc.poolProps.location.id = 0;
allocNodeParams.alloc.bytesize = size;

cudaGraphAddNode(&allocNode, child, NULL, NULL, 0, &allocNodeParams);
// Additional nodes using the allocation could be added here
cudaGraphNodeParams freeNodeParams = { cudaGraphNodeTypeMemFree };
freeNodeParams.free.dptr = allocNodeParams.alloc.dptr;
cudaGraphAddNode(&freeNode, child, &allocNode, NULL, 1, freeNodeParams);

// Create the parent graph
cudaGraphCreate(&parent, 0);

// Move the child graph to the parent graph
cudaGraphNodeParams childNodeParams = { cudaGraphNodeTypeGraph };
childNodeParams.graph.graph = child;
childNodeParams.graph.ownership = cudaGraphChildGraphOwnershipMove;
cudaGraphAddNode(&parentNode, parent, NULL, NULL, 0, &childNodeParams);
```

### 4.2.5.3. 优化的内存复用（Optimized Memory Reuse）

CUDA 通过两种方式复用图内存：

- **图内虚拟与物理内存复用**：基于虚拟地址分配实现，与流序分配器的机制类似。
- **跨图物理内存复用**：通过虚拟别名（virtual aliasing）实现——不同的图可以将同一块物理内存映射到各自唯一的虚拟地址上。

#### 4.2.5.3.1. 图内地址复用（Address Reuse within a Graph）

在同一张图内部，CUDA 可以将相同的虚拟地址范围分配给生命周期互不重叠的不同分配节点以实现内存复用。由于虚拟地址可能被复用，生命周期不相交的不同分配所对应的指针并不保证唯一。

下图展示了添加一个新的分配节点（2），由于它依赖于释放节点（1），因此可以直接复用由释放节点（1）释放的虚拟地址：

![图 31：添加新分配节点 2，因其依赖于释放节点 1，可复用分配节点 1 释放的地址空间](/assets/images/new-alloc-node.png)

*图 31：添加新分配节点 2（Adding New Alloc Node 2）。*

下图展示了继续添加一个新的分配节点（4 / 3）。该新分配节点并不依赖于释放节点（2），因此无法复用与分配节点（2）关联的地址。由于分配节点（2）已经复用了释放节点（1）释放的地址，这个新的分配节点就必须分配一段全新的地址空间：

![图 32：添加新分配节点 3，因不依赖于释放节点 2 且地址 1 已被节点 2 占用，必须获得新地址](/assets/images/adding-new-alloc-nodes.png)

*图 32：添加新分配节点 3（Adding New Alloc Node 3）。*

#### 4.2.5.3.2. 物理内存管理与共享（Physical Memory Management and Sharing）

CUDA 负责在 GPU 执行序到达分配节点之前，将物理内存映射到对应的虚拟地址。作为降低显存占用与页表映射开销的一项优化，只要多张图不会同时执行，它们就可以为各自的独立分配共享同一块物理内存；不过，若物理页在同一时间被绑定给多张正在执行的图，或者绑定给某个尚未释放的图分配，则该物理页不能被复用。

CUDA 可以在图实例化、启动或执行期间的任意时刻更新物理内存映射；同时，CUDA 也可能在后续的图启动之间引入隐式同步，以防止两个存活的图分配同时指向同一块物理内存。与任何“分配—释放—再分配”模式一样，如果程序在某个分配的生命周期之外访问其指针，该错误访问可能会静默读取或破坏属于另一项分配的活跃数据（即便该分配拥有独立的虚拟地址）。使用 Compute Sanitizer 工具可以捕获此类越界或悬垂访问错误。

下图展示了在同一条流中按顺序启动多张图的情形。在此例中，每张图都会释放其内部分配的全部内存；由于同一流中的各张图永不并发执行，CUDA 能够且应当使用同一块物理内存来满足所有这些图的分配需求。

![图 33：在同一条流中顺序启动的多张图通过虚拟别名共享同一底层物理内存](/assets/images/sequentially-launched-graphs.png)

*图 33：顺序启动的图共享物理内存（Sequentially Launched Graphs）。*

### 4.2.5.4. 性能考量（Performance Considerations）

当多张图被启动到同一条流中时，由于它们的执行不可能重叠，CUDA 会尝试为它们分配同一块物理内存。作为一项优化，图在多次启动之间会保留其物理映射，以避免重复映射开销。如果稍后其中某张图以可能与其他图重叠执行的方式启动（例如被启动到了另一条不同的流中），CUDA 就必须执行重新映射（remapping），因为并发运行的图必须拥有彼此独立的物理内存以避免数据损坏。

一般而言，以下操作很可能触发 CUDA 对图内存的重映射：

- 更改启动某张图所用的流；
- 对图内存池执行裁剪（trim）操作，显式释放未使用的物理内存（见下文“物理内存占用”一节）；
- 在另一张图的未释放分配仍映射到同一物理内存时重新启动本图，这将导致重新启动前发生内存重映射。

重映射必须按执行顺序进行，且必须等待该图此前的所有执行全部完成后才能进行（否则可能把仍在使用的内存解除映射）。由于存在这种顺序依赖，加之页表映射本身涉及操作系统调用，重映射操作的开销可能相对昂贵。应用程序可以通过始终将包含分配内存节点的图启动到同一条流中来规避这一开销。

#### 4.2.5.4.1. 首次启动与 `cudaGraphUpload`（First Launch / `cudaGraphUpload`）

在图实例化阶段，由于尚不清楚该图将在哪条流中执行，物理内存无法提前分配或映射，因此映射工作被推迟到图启动阶段执行。调用 `cudaGraphUpload` 可以将分配与映射开销从首次启动中剥离出来——它会立即完成该图所需的全部映射并将该图与上传流（upload stream）关联起来。若随后将该图启动到同一条流中，启动过程便不会产生任何额外的重映射开销。

如果在 `cudaGraphUpload` 和 `cudaGraphLaunch` 时使用了不同的流，其效果类似于切换流，很可能会触发重映射操作。此外，不相关的内存池管理操作也可能会从空闲流中回收内存，从而抵消预上传的效果。

### 4.2.5.5. 物理内存占用（Physical Memory Footprint）

异步分配的内存池管理机制意味着：销毁包含内存节点的图（即便这些节点的分配已经释放）并不会立即将物理内存归还给操作系统供其他进程使用。要显式将内存归还给操作系统，应用程序应当调用 `cudaDeviceGraphMemTrim` API。

`cudaDeviceGraphMemTrim` 会解除映射并释放图内存节点所保留的全部未处于活跃使用状态的物理内存。尚未释放的分配以及已调度或正在运行的图会被视作正在活跃使用物理内存，不会受到影响。调用裁剪 API 会使物理内存重新可供其他分配 API、其他应用程序或进程使用，但在被裁剪的图下次启动时，CUDA 需要重新分配并映射物理内存。需要注意，`cudaDeviceGraphMemTrim` 操作的内存池与 `cudaMemPoolTrimTo()` 不同；图内存池并未直接暴露给流序内存分配器。CUDA 允许应用程序通过 `cudaDeviceGetGraphMemAttribute` API 查询自身的图内存占用：查询 `cudaGraphMemAttrReservedMemCurrent` 属性返回驱动为当前进程中图分配所保留的物理内存总量；查询 `cudaGraphMemAttrUsedMemCurrent` 属性返回当前至少被一张图映射的物理内存总量。这两个属性都可用于追踪 CUDA 何时为分配图向系统申请了新的物理内存，也可用于衡量物理内存共享机制实际节省了多少显存。

### 4.2.5.6. 对等访问（Peer Access）

图分配可以配置为支持多块 GPU 之间的对等访问（Peer Access），此时 CUDA 会按需将该分配映射到各对等 GPU 上。CUDA 允许具有不同对等映射需求的图分配复用同一段虚拟地址；发生这种情况时，该虚拟地址范围会被映射到所有相关分配所需的全部 GPU 上。这意味着某项分配有时可能实际具备比其创建时请求的范围更广的对等访问权限，但依赖这些额外映射依然属于编程错误。

#### 4.2.5.6.1. 使用图节点 API 配置对等访问（Peer Access with Graph Node APIs）

`cudaGraphAddNode` API 通过分配节点参数结构体中的 `accessDescs` 数组字段接收对等映射请求。内嵌的 `poolProps.location` 结构体指定该分配的驻留设备（resident device）。系统默认该驻留 GPU 本身必然需要访问权限，因此应用程序无需在 `accessDescs` 数组中为驻留设备重复添加条目。

```cpp
cudaGraphNodeParams allocNodeParams = { cudaGraphNodeTypeMemAlloc };
allocNodeParams.alloc.poolProps.allocType = cudaMemAllocationTypePinned;
allocNodeParams.alloc.poolProps.location.type = cudaMemLocationTypeDevice;
// specify device 1 as the resident device
allocNodeParams.alloc.poolProps.location.id = 1;
allocNodeParams.alloc.bytesize = size;

// allocate an allocation resident on device 1 accessible from device 1
cudaGraphAddNode(&allocNode, graph, NULL, NULL, 0, &allocNodeParams);

cudaMemAccessDesc accessDescs[2];
// boilerplate for the access descs (only ReadWrite and Device access supported by the add node api)
accessDescs[0].flags = cudaMemAccessFlagsProtReadWrite;
accessDescs[0].location.type = cudaMemLocationTypeDevice;
accessDescs[1].flags = cudaMemAccessFlagsProtReadWrite;
accessDescs[1].location.type = cudaMemLocationTypeDevice;

// access being requested for device 0 & 2.  Device 1 access requirement left implicit.
accessDescs[0].location.id = 0;
accessDescs[1].location.id = 2;

// access request array has 2 entries.
allocNodeParams.accessDescCount = 2;
allocNodeParams.accessDescs = accessDescs;

// allocate an allocation resident on device 1 accessible from devices 0, 1 and 2. (0 & 2 from the descriptors, 1 from it being the resident device).
cudaGraphAddNode(&allocNode, graph, NULL, NULL, 0, &allocNodeParams);
```

#### 4.2.5.6.2. 使用流捕获配置对等访问（Peer Access with Stream Capture）

对于流捕获而言，分配节点会记录在**捕获发生时刻**对应内存池的对等访问权限。在捕获 `cudaMallocFromPoolAsync` 调用之后再去修改内存池的对等访问属性，并不会影响该图已记录的分配映射。

```cpp
// boilerplate for the access descs (only ReadWrite and Device access supported by the add node api)
accessDesc.flags = cudaMemAccessFlagsProtReadWrite;
accessDesc.location.type = cudaMemLocationTypeDevice;
accessDesc.location.id = 1;

// let memPool be resident and accessible on device 0

cudaStreamBeginCapture(stream);
cudaMallocFromPoolAsync(&dptr1, size, memPool, stream);
cudaStreamEndCapture(stream, &graph1);

cudaMemPoolSetAccess(memPool, &accessDesc, 1);

cudaStreamBeginCapture(stream);
cudaMallocFromPoolAsync(&dptr2, size, memPool, stream);
cudaStreamEndCapture(stream, &graph2);

//The graph node allocating dptr1 would only have the device 0 accessibility even though memPool now has device 1 accessibility.
//The graph node allocating dptr2 will have device 0 and device 1 accessibility, since that was the pool accessibility at the time of the cudaMallocFromPoolAsync call.
```

## 4.2.6. 设备端图启动（Device Graph Launch）

许多工作流需要在运行时做出数据相关的动态决策，并根据决策结果执行不同的操作。与其将决策过程卸载回主机 CPU（这往往需要一次代价高昂的设备到主机往返通信），开发者往往更希望直接在设备端完成控制流决策。为此，CUDA 提供了直接从设备端（GPU 核函数内部）启动图的机制。

设备端图启动为在设备端实现动态控制流提供了一种便捷手段，无论是简单的循环，还是复杂的设备端工作调度器均可胜任。

在下文中，能够从设备端启动的图称为**设备图（device graphs）**，不能从设备端启动的图称为**主机图（host graphs）**。

设备图既可以从主机端启动，也可以从设备端启动；而主机图只能从主机端启动。与主机端启动不同，当一张设备图的前一次启动仍在运行时，如果再次从设备端启动同一张设备图，将会报错并返回 `cudaErrorInvalidValue`；因此，同一张设备图不能同时从设备端被并行启动两次。此外，同时从主机端和设备端启动同一张设备图会导致未定义行为（undefined behavior）。

### 4.2.6.1. 设备图创建（Device Graph Creation）

要使一张图能够从设备端启动，必须在实例化时显式声明其用于设备端启动——具体做法是在调用 `cudaGraphInstantiate()` 时传入 `cudaGraphInstantiateFlagDeviceLaunch` 标志。与主机图相同，设备图的结构在实例化时即被固定，不重新实例化无法修改拓扑，且实例化操作只能在主机端执行。要成功实例化为设备图，图还必须满足以下各项要求。

#### 4.2.6.1.1. 设备图要求（Device Graph Requirements）

**通用要求**：

- 图中的所有节点必须驻留在同一台设备上。
- 图只能包含核函数节点、内存拷贝节点、内存填充节点和子图节点。

**核函数节点要求**：

- 图中的核函数不允许使用 CUDA 动态并行（CUDA Dynamic Parallelism）。
- 只要未启用 MPS，允许使用协作核函数启动（Cooperative launches）。

**内存拷贝（Memcpy）节点要求**：

- 仅允许涉及设备内存和/或锁页设备映射主机内存（pinned device-mapped host memory）的拷贝。
- 不允许涉及 CUDA 数组（CUDA arrays）的拷贝。
- 两个操作数在图实例化时都必须可被当前设备访问。注意，即使目标内存位于另一台设备上，拷贝操作仍由该图所驻留的设备执行。

#### 4.2.6.1.2. 设备图上传（Device Graph Upload）

在设备端真正启动一张设备图之前，必须先将其上传（upload）到设备以填充必要的设备端资源。上传可通过以下两种方式之一完成：

首先，可以显式上传：要么在实例化之后单独调用 `cudaGraphUpload()`，要么通过 `cudaGraphInstantiateWithParams()` 在实例化时一并请求上传。

其次，也可以先从主机端启动一次该设备图，主机端启动会在执行前隐式完成上传步骤。

以下示例展示了全部三种上传方式：

```cpp
// Explicit upload after instantiation
cudaGraphInstantiate(&deviceGraphExec1, deviceGraph1, cudaGraphInstantiateFlagDeviceLaunch);
cudaGraphUpload(deviceGraphExec1, stream);

// Explicit upload as part of instantiation
cudaGraphInstantiateParams instantiateParams = {0};
instantiateParams.flags = cudaGraphInstantiateFlagDeviceLaunch | cudaGraphInstantiateFlagUpload;
instantiateParams.uploadStream = stream;
cudaGraphInstantiateWithParams(&deviceGraphExec2, deviceGraph2, &instantiateParams);

// Implicit upload via host launch
cudaGraphInstantiate(&deviceGraphExec3, deviceGraph3, cudaGraphInstantiateFlagDeviceLaunch);
cudaGraphLaunch(deviceGraphExec3, stream);
```

#### 4.2.6.1.3. 设备图更新（Device Graph Update）

设备图只能在主机端进行更新，并且在更新可执行图之后必须重新上传到设备，变更才会真正生效。重新上传可采用上文“设备图上传”一节中的任意方法。与主机图不同，在更新正在应用期间从设备端启动该设备图会导致未定义行为。

### 4.2.6.2. 设备端启动（Device Launch）

设备图既可以从主机端也可以从设备端通过 `cudaGraphLaunch()` 启动，该函数在设备端与主机端具有完全相同的函数签名，且主机端与设备端使用同一个 `cudaGraphExec_t` 句柄。当从设备端启动设备图时，启动方核函数本身必须位于另一张图之内。

设备端图启动是**按线程（per-thread）**进行的，多个不同线程可能同时发起多次启动，因此用户需要显式选定单个线程（例如 `if (threadIdx.x == 0)`）来启动指定的图。

与主机端启动不同，设备图不能启动到普通的 CUDA 流中，而只能启动到若干特定的**具名流（named streams）**中，每个具名流分别对应一种特定的启动模式。下表列出了所有可用的设备端启动模式：

| 具名流（Stream） | 启动模式（Launch Mode） |
| --- | --- |
| `cudaStreamGraphFireAndForget` | 即发即弃启动（Fire and forget launch） |
| `cudaStreamGraphTailLaunch` | 尾部启动（Tail launch） |
| `cudaStreamGraphFireAndForgetAsSibling` | 兄弟启动（Sibling launch） |

#### 4.2.6.2.1. 即发即弃启动（Fire and Forget Launch）

顾名思义，**即发即弃启动（fire and forget launch）**会立即将目标图提交到 GPU 执行，且其执行独立于发起启动的图。在即发即弃场景中，发起启动的图是父图（parent），被启动的图是子图（child）。

![图 34：即发即弃启动（Fire and forget launch），主图核函数立即异步派发设备图并发执行](/assets/images/fire-and-forget-simple.png)

*图 34：即发即弃启动（Fire and forget launch）。*

上图所示的流程可由以下示例代码生成：

```cpp
__global__ void launchFireAndForgetGraph(cudaGraphExec_t graph) {
    cudaGraphLaunch(graph, cudaStreamGraphFireAndForget);
}

void graphSetup() {
    cudaGraphExec_t gExec1, gExec2;
    cudaGraph_t g1, g2;

    // Create, instantiate, and upload the device graph.
    create_graph(&g2);
    cudaGraphInstantiate(&gExec2, g2, cudaGraphInstantiateFlagDeviceLaunch);
    cudaGraphUpload(gExec2, stream);

    // Create and instantiate the launching graph.
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    launchFireAndForgetGraph<<<1, 1, 0, stream>>>(gExec2);
    cudaStreamEndCapture(stream, &g1);
    cudaGraphInstantiate(&gExec1, g1, 0);

    // Launch the host graph, which will in turn launch the device graph.
    cudaGraphLaunch(gExec1, stream);
}
```

一张图在其单次执行过程中最多可以发起 120 次即发即弃启动。这一配额在父图下一次重新启动时会重置。

##### 4.2.6.2.1.1. 图执行环境（Graph Execution Environments）

为了透彻理解设备端同步模型，首先需要理解**执行环境（execution environment）**这一概念。

当一张图从设备端被启动时，它会进入其专属的执行环境。某张图的执行环境封装了该图自身的全部工作，以及该图通过即发即弃方式生成的所有子工作。只有当图自身执行完毕且其生成的所有子工作均全部完成时，该图才被视为完成。

下图展示了上一节即发即弃示例代码所生成的执行环境封装关系：

![图 35：带执行环境封装的即发即弃启动，父图环境包含自身工作与子图执行环境](/assets/images/fire-and-forget-environments.png)

*图 35：带执行环境的即发即弃启动（Fire and forget launch, with execution environments）。*

执行环境也是层级化的（hierarchical），因此一张图的执行环境可以嵌套包含来自多级即发即弃启动的子执行环境：

![图 36：多级嵌套的即发即弃执行环境层级结构](/assets/images/fire-and-forget-nested-environments.png)

*图 36：嵌套的即发即弃执行环境（Nested fire and forget environments）。*

当一张图从主机端启动到流中时，存在一个**流环境（stream environment）**作为该被启动图执行环境的父环境。流环境封装了本次总体启动所生成的全部工作；只有当整个流环境被标记为完成时，这次流启动才算结束（即流中后续依赖它的下游工作此时才允许开始运行）。

![图 37：流环境可视化，主机流环境作为顶层容器封装整棵设备图执行环境树](/assets/images/device-graph-stream-environment.png)

*图 37：流环境可视化（The stream environment, visualized）。*

#### 4.2.6.2.2. 尾部启动（Tail Launch）

与主机端不同，在 GPU 设备端无法通过传统方法（如 `cudaDeviceSynchronize()` 或 `cudaStreamSynchronize()`）等待设备图执行完毕。为了在设备端表达串行工作依赖，CUDA 提供了另一种启动模式——**尾部启动（tail launch）**——来提供等价的同步衔接能力。

尾部启动会在当前图的**执行环境被视为完成**时（即当前图及其全部即发即弃子图全部完成时）才开始执行。当当前图完成后，尾部启动列表中的下一张图的执行环境将取代已完成的环境，成为父环境的新子环境。与即发即弃启动一样，一张图也可以连续入队多张尾部启动图。

![图 38：简单尾部启动，目标设备图等待发起图的执行环境彻底完成后接续执行](/assets/images/tail-launch-simple.png)

*图 38：简单尾部启动（A simple tail launch）。*

上述执行流可由以下代码生成：

```cpp
__global__ void launchTailGraph(cudaGraphExec_t graph) {
    cudaGraphLaunch(graph, cudaStreamGraphTailLaunch);
}

void graphSetup() {
    cudaGraphExec_t gExec1, gExec2;
    cudaGraph_t g1, g2;

    // Create, instantiate, and upload the device graph.
    create_graph(&g2);
    cudaGraphInstantiate(&gExec2, g2, cudaGraphInstantiateFlagDeviceLaunch);
    cudaGraphUpload(gExec2, stream);

    // Create and instantiate the launching graph.
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    launchTailGraph<<<1, 1, 0, stream>>>(gExec2);
    cudaStreamEndCapture(stream, &g1);
    cudaGraphInstantiate(&gExec1, g1, 0);

    // Launch the host graph, which will in turn launch the device graph.
    cudaGraphLaunch(gExec1, stream);
}
```

同一张图所入队的多个尾部启动将严格按照入队顺序逐一串行执行：先入队的图先执行，随后执行第二张，依此类推。

![图 39：单图入队多个尾部启动时的先进先出串行执行顺序](/assets/images/tail-launch-ordering-simple.png)

*图 39：尾部启动执行顺序（Tail launch ordering）。*

如果某张尾部启动图在运行期间又入队了新的尾部启动，那么这些新入队的尾部启动将**优先于**此前排在尾部启动列表中的旧图执行（即按深度优先栈序插入队首，同一张图内新入队的多个尾部启动彼此仍按入队先后顺序执行）。

![图 40：多张图嵌套入队尾部启动时的执行顺序（子级尾部启动优先于前序图排队的剩余尾部启动）](/assets/images/tail-launch-ordering-complex.png)

*图 40：多图入队时的尾部启动顺序（Tail launch ordering when enqueued from multiple graphs）。*

一张图最多可以拥有 255 个待执行的尾部启动。

##### 4.2.6.2.2.1. 尾部自启动（Tail Self-launch）

设备图可以将**自身**入队为尾部启动（不过同一张图在任意时刻最多只能有一个待执行的自启动）。为了让设备端核函数能够查询当前正在运行的设备图句柄以便重新启动自己，CUDA 新增了以下设备端函数：

```cpp
cudaGraphExec_t cudaGetCurrentGraphExec();
```

如果当前执行的核函数位于一张设备图中，该函数返回当前正在运行图的句柄；如果当前核函数并非设备图中的节点，该函数返回 `NULL`。

以下示例代码展示了如何利用该函数构建纯设备端的自循环（relaunch loop）：

```cpp
__device__ int relaunchCount = 0;

__global__ void relaunchSelf() {
    int relaunchMax = 100;

    if (threadIdx.x == 0) {
        if (relaunchCount < relaunchMax) {
            cudaGraphLaunch(cudaGetCurrentGraphExec(), cudaStreamGraphTailLaunch);
        }

        relaunchCount++;
    }
}
```

#### 4.2.6.2.3. 兄弟启动（Sibling Launch）

**兄弟启动（sibling launch）**是即发即弃启动的一种变体：被启动的图不再作为发起图执行环境的子环境，而是直接作为**发起图父环境的子环境**启动。换言之，兄弟启动等价于由发起图的父环境发起一次即发即弃启动。

![图 41：简单兄弟启动，被启动设备图归属于发起图的父环境而非发起图自身环境](/assets/images/sibling-launch-simple.png)

*图 41：简单兄弟启动（A simple sibling launch）。*

上述流程可由以下示例代码生成：

```cpp
__global__ void launchSiblingGraph(cudaGraphExec_t graph) {
    cudaGraphLaunch(graph, cudaStreamGraphFireAndForgetAsSibling);
}

void graphSetup() {
    cudaGraphExec_t gExec1, gExec2;
    cudaGraph_t g1, g2;

    // Create, instantiate, and upload the device graph.
    create_graph(&g2);
    cudaGraphInstantiate(&gExec2, g2, cudaGraphInstantiateFlagDeviceLaunch);
    cudaGraphUpload(gExec2, stream);

    // Create and instantiate the launching graph.
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    launchSiblingGraph<<<1, 1, 0, stream>>>(gExec2);
    cudaStreamEndCapture(stream, &g1);
    cudaGraphInstantiate(&gExec1, g1, 0);

    // Launch the host graph, which will in turn launch the device graph.
    cudaGraphLaunch(gExec1, stream);
}
```

由于兄弟启动并未进入发起图自身的执行环境，因此它们**不会阻塞**（gate）由发起图入队的尾部启动。

## 4.2.7. 图 API 使用注意事项（Using Graph APIs）

- `cudaGraph_t` 对象**不是线程安全的（not thread-safe）**。用户有责任确保多个 CPU 线程不会并发访问同一个 `cudaGraph_t` 对象。
- 同一个 `cudaGraphExec_t` **不能与自身并发执行**。对同一张可执行图的再次启动会自动排在该可执行图此前启动的后面串行执行。
- 图是在流中执行的，目的是为了与其他异步工作保持先后顺序关系。但流在这里**仅用于外部排序**：它既不会限制图内部各分支的并行度，也不会影响图节点实际在何处执行。

更多接口细节请参阅 Graph API 文档。

## 4.2.8. CUDA 用户对象（CUDA User Objects）

**CUDA 用户对象（CUDA User Objects）**用于辅助管理 CUDA 异步工作所使用资源的生命周期，这一特性对于 CUDA 图和流捕获尤为实用。

许多传统的资源管理方案并不兼容 CUDA 图。例如下面展示的基于事件池的临时资源管理方案，或“同步创建、异步销毁”方案：

```cpp
// Library API with pool allocation
void libraryWork(cudaStream_t stream) {
    auto &resource = pool.claimTemporaryResource();
    resource.waitOnReadyEventInStream(stream);
    launchWork(stream, resource);
    resource.recordReadyEvent(stream);
}
```

```cpp
// Library API with asynchronous resource deletion
void libraryWork(cudaStream_t stream) {
    Resource *resource = new Resource(...);
    launchWork(stream, resource);
    cudaLaunchHostFunc(
        stream,
        [](void *resource) {
            delete static_cast<Resource *>(resource);
        },
        resource,
        0);
    // Error handling considerations not shown
}
```

这些方案在 CUDA 图中难以成立，因为资源指针或句柄不固定（需要额外的间接寻址或图更新），且每次提交工作都需要同步执行 CPU 端逻辑。如果这些内部细节对库调用方不可见，并且内部调用了捕获期间不允许的 API，它们同样无法配合流捕获工作。尽管可以通过向调用方暴露资源等手段解决，但 CUDA 用户对象提供了一种更优雅的原生方案。

一个 CUDA 用户对象将用户指定的**析构回调函数（destructor callback）**与一个**内部引用计数（internal refcount）**绑定在一起，语义上类似于 C++ 的 `shared_ptr`。引用既可以由 CPU 上的用户代码持有，也可以由 CUDA 图持有。需要注意：对于用户代码持有的引用，与 C++ 智能指针不同，并不存在一个 RAII 包装对象来代表该引用，用户必须手动追踪自己持有的引用计数。一个典型用法是：在创建用户对象后，立即将其唯一的用户引用转移（move）给一张 CUDA 图。

一旦引用与某张 CUDA 图关联起来，CUDA 便会自动管理图操作期间的引用生命周期：克隆得到的 `cudaGraph_t` 会以相同多重度保留源 `cudaGraph_t` 所拥有的每一份引用；实例化得到的 `cudaGraphExec_t` 也会保留源 `cudaGraph_t` 中每一份引用的副本；当一个 `cudaGraphExec_t` 在未完成同步的情况下被销毁时，这些引用会被延迟保留，直到该可执行图的在途执行彻底完成后才释放。

以下是一个完整的使用示例：

```cpp
cudaGraph_t graph;  // Preexisting graph

Object *object = new Object;  // C++ object with possibly nontrivial destructor
cudaUserObject_t cuObject;
cudaUserObjectCreate(
    &cuObject,
    object,  // Here we use a CUDA-provided template wrapper for this API,
             // which supplies a callback to delete the C++ object pointer
    1,  // Initial refcount
    cudaUserObjectNoDestructorSync  // Acknowledge that the callback cannot be
                                    // waited on via CUDA
);
cudaGraphRetainUserObject(
    graph,
    cuObject,
    1,  // Number of references
    cudaGraphUserObjectMove  // Transfer a reference owned by the caller (do
                             // not modify the total reference count)
);
// No more references owned by this thread; no need to call release API
cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, 0);  // Will retain a
                                                               // new reference
cudaGraphDestroy(graph);  // graphExec still owns a reference
cudaGraphLaunch(graphExec, 0);  // Async launch has access to the user objects
cudaGraphExecDestroy(graphExec);  // Launch is not synchronized; the release
                                  // will be deferred if needed
cudaStreamSynchronize(0);  // After the launch is synchronized, the remaining
                           // reference is released and the destructor will
                           // execute. Note this happens asynchronously.
// If the destructor callback had signaled a synchronization object, it would
// be safe to wait on it at this point.
```

子图节点中由子图持有的引用归属于该子图，而非父图。当子图被更新或删除时，引用计数会相应变化。如果通过 `cudaGraphExecUpdate` 或 `cudaGraphExecChildGraphNodeSetParams` 更新可执行图或子图，新源图中的引用会被克隆并替换目标图原有的引用。无论在哪种情况下，如果先前的图启动尚未同步完成，任何待释放的引用都会被一直持有，直到这些在途启动执行完毕。

目前尚无通过 CUDA API 直接等待用户对象析构函数执行完毕的机制；如有需要，用户可在析构函数代码中手动触发某个同步对象。此外，与 `cudaLaunchHostFunc` 的限制类似，**严禁在析构回调函数中调用任何 CUDA API**，以避免阻塞 CUDA 内部共享线程并导致前向进展（forward progress）死锁。不过，只要依赖方向是单向的且执行调用的线程不会阻塞 CUDA 工作的前向进展，允许在析构函数中通知另一个线程去执行 CUDA API 调用。

用户对象通过 `cudaUserObjectCreate` 创建，开发者可从该接口入手查阅相关 API 文档。
