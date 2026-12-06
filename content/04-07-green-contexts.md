**绿色上下文（Green Context，简称 GC）** 是一种轻量级执行上下文，自创建起即与一组特定的 GPU 硬件资源绑定。用户可以在创建绿色上下文时对 GPU 资源进行静态划分——目前支持划分的资源类型为**流式多处理器（Streaming Multiprocessor，SM）**与**工作队列（Work Queue，WQ）**——从而确保提交到该绿色上下文的 GPU 任务只能使用其预分配到的 SM 与工作队列。这种机制有助于显著降低、或更精细地控制因共享底层硬件资源而引发的相互干扰。单个应用程序可以同时拥有多个绿色上下文。

使用绿色上下文无需修改任何 GPU 端设备代码（核函数），只需在主机端（Host）做少量改动（例如创建绿色上下文，并为该绿色上下文创建对应的 CUDA 流）。绿色上下文在多种工程场景下都极为实用：例如，在没有其他约束的前提下，它可以确保始终有一批空闲 SM 可供延迟敏感型核函数立即启动执行；也可以在不改动任何核函数代码的情况下，快速评估核函数在更少 SM 数量下的扩展性与性能表现。

绿色上下文最早通过 **CUDA Driver API** 提供支持。从 **CUDA 13.1** 开始，上下文概念通过**执行上下文（Execution Context，简称 EC）**这一抽象暴露到了 **CUDA Runtime API** 中。目前，一个执行上下文既可以对应**主上下文（Primary Context）**（即 Runtime API 用户此前一直隐式交互的上下文），也可以对应一个绿色上下文。本节在指代绿色上下文时，将交替使用“执行上下文（execution context）”与“绿色上下文（green context）”两个术语。

随着绿色上下文在 Runtime 层的开放，官方强烈建议直接使用 CUDA Runtime API。本节所有代码示例也均完全采用 CUDA Runtime API 编写。

<div class="callout" markdown="1">
**Runtime API（CUDA 13.1+）与 Driver API（CUDA 12.4+）核心符号对照**

在 CUDA 12.4–13.0 或直接对接驱动层的代码库中，绿色上下文通过 CUDA Driver API 操作。其核心类型与函数和本节介绍的 CUDA 13.1+ Runtime API 存在一一对应关系：

- 资源结构体与描述符：`CUdevResource` ↔ `cudaDevResource`，`CUdevResourceDesc` ↔ `cudaDevResourceDesc_t`
- 获取设备资源：`cuDeviceGetDevResource` ↔ `cudaDeviceGetDevResource`
- SM 资源切分：`cuDevSmResourceSplitByCount` ↔ `cudaDevSmResourceSplitByCount`，`cuDevSmResourceSplit` ↔ `cudaDevSmResourceSplit`
- 生成资源描述符：`cuDevResourceGenerateDesc` ↔ `cudaDevResourceGenerateDesc`
- 创建绿色上下文：`cuGreenCtxCreate` ↔ `cudaGreenCtxCreate`（返回句柄 `CUgreenCtx` ↔ `cudaExecutionContext_t`）
- 创建绑定流：`cuGreenCtxStreamCreate` ↔ `cudaExecutionCtxStreamCreate`
</div>

本节其余内容组织如下：4.7.1 节给出核心动机与适用场景；4.7.2 节展示绿色上下文的易用性；4.7.3 节介绍设备资源（Device Resource）与资源描述符（Resource Descriptor）结构体；4.7.4 节分步骤讲解如何创建绿色上下文；4.7.5 节说明如何向绿色上下文提交并启动任务；4.7.6 节补充介绍其他执行上下文 API；最后，4.7.7 节通过一个完整的 Nsight Systems 实测案例进行总结。

## 4.7.1. 动机与适用场景

在常规模式下启动 CUDA 核函数时，用户无法直接控制该核函数能够占用多少个 SM，只能通过修改核函数的启动网格尺寸（launch geometry）或调整影响单 SM 最大活跃线程块数量的因素来间接施加影响。此外，当多个核函数在 GPU 上并发执行时（例如运行在不同的 CUDA 流上，或作为同一个 CUDA Graph 的独立节点），它们也会彼此争抢同一批 SM 资源。

然而，在许多实际应用场景中，用户需要确保 GPU 上**始终保留有可用资源**，使延迟敏感型（latency-sensitive）任务能够第一时间启动并尽快完成。绿色上下文通过对 SM 资源进行静态划分，使特定绿色上下文只能使用其创建时被分配到的那组 SM，从而为这一需求提供了直接的硬件级手段。

图 45 展示了这样一个典型场景。假设应用程序中有两个相互独立的核函数 A 和 B，分别运行在两个不同的非阻塞 CUDA 流（non-blocking CUDA stream）上。核函数 A 率先启动，并迅速占满了整张 GPU 的所有可用 SM。随后，延迟敏感型核函数 B 被提交执行，但此时 GPU 上已没有任何空闲 SM。因此，核函数 B 必须一直等到核函数 A 进入收尾阶段（ramp down）——即核函数 A 的部分线程块陆续执行完毕释放 SM 后——才能开始执行。图 45 中的上方子图刻画了这种情形：关键任务 B 的启动被明显推迟。图中纵轴表示被占用的 SM 百分比，横轴表示时间。

![绿色上下文核心动机：静态资源划分让延迟敏感任务 B 避免排队等待](/assets/images/green_contexts_motivation.png)

*图 45 动机示意：绿色上下文的静态资源划分使延迟敏感型任务 B 得以更早启动并提前完成。*

借助绿色上下文，用户可以将 GPU 的 SM 划分为两部分：核函数 A 所在的绿色上下文 A 仅能访问 GPU 的一部分 SM，而核函数 B 所在的绿色上下文 B 则独占其余 SM。在此配置下，无论核函数 A 的启动网格规模有多大，它都只能使用分配给绿色上下文 A 的那批 SM。因此，只要关键核函数 B 被提交，在不存在其他资源约束的前提下，GPU 必然存在空闲 SM 供其立即启动执行。如图 45 的下方子图所示，尽管核函数 A 自身的执行耗时可能因可用 SM 变少而有所增加，但延迟敏感型任务 B 不再因 SM 资源耗尽而发生排队阻塞。图中为演示起见，将绿色上下文 A 配置为占用整张 GPU 80% 的 SM 数量。

实现上述行为**完全不需要修改核函数 A 和核函数 B 的任何设备端代码**，只需将它们提交到隶属于对应绿色上下文的 CUDA 流即可。每个绿色上下文应当分配多少个 SM，需要用户根据具体业务场景在创建绿色上下文时自行权衡决定。

### 工作队列（Work Queues）

流式多处理器（SM）是可为绿色上下文预分配的资源类型之一，另一种可预分配的资源类型则是**工作队列（Work Queue，WQ）**。可以将工作队列理解为一种底层黑盒资源抽象，它与其他硬件因素共同决定 GPU 任务的实际并发度。如果相互独立的 GPU 任务（例如提交在不同 CUDA 流上的核函数）被映射到了同一个底层工作队列中，这些任务之间就可能被引入**伪依赖（false dependence）**，进而退化为串行执行。用户可以通过环境变量 `CUDA_DEVICE_MAX_CONNECTIONS` 影响 GPU 上硬件工作队列数量的上限（参见 5.2 节与 3.1 节）。

沿用前文的双核函数案例，假设任务 B 与任务 A 恰好被映射到了同一个工作队列上。在这种情况下，即使通过绿色上下文为任务 B 预留了充足的空闲 SM，任务 B 依然可能被迫等待任务 A 全部执行完毕后才能启动。与 SM 类似，用户无法直接指定底层究竟使用哪几条物理工作队列；但借助绿色上下文，用户可以向驱动显式声明自己期望的最大并发度（即预期并发执行的流有序工作负载数量）。CUDA 驱动会将该数值作为调度提示（hint），尽量避免将来自不同执行上下文的任务映射到相同的工作队列上，从而消除跨执行上下文的非预期串行干扰。

<div class="callout" markdown="1">
**注意（Attention）**

即便为不同的绿色上下文分别分配了互不重叠的 SM 资源与工作队列，独立 GPU 任务的**并发执行也并非绝对保证**。更准确的理解是：绿色上下文这一节所介绍的所有机制，本质上都是在**消除可能阻碍并发执行的底层瓶颈因素**（即尽可能降低潜在的资源争用与干扰）。
</div>

### 绿色上下文 vs. MIG 与 MPS

为使系统视角更加完整，本小节将绿色上下文与另外两种经典的 GPU 资源划分机制——**MIG（Multi-Instance GPU，多实例 GPU）**与 **MPS（Multi-Process Service，多进程服务）**——进行简要对比。

- **MIG（多实例 GPU）**：MIG 在硬件层面将支持 MIG 的 GPU 静态切分为多个独立的 MIG 实例（可视为多张“更小的物理 GPU”）。这种切分必须在应用程序启动之前完成，不同应用程序可以分别运行在不同的 MIG 实例上。当用户的单个应用持续无法跑满整卡资源时（随着新一代 GPU 规模越来越大，这种算力闲置问题愈发突出），使用 MIG 将多个应用隔离运行在不同实例上可以显著提升整卡利用率。对于云服务提供商（CSP）而言，MIG 不仅能提高硬件利用率，还能为运行在不同 MIG 实例上的多租户提供严格的**服务质量（QoS）**与硬件级故障/内存带宽隔离。
  - 然而，MIG **无法解决**前文提到的痛点——即同一应用程序内部，某个关键任务 B 因为同进程其他任务占满全部 SM 而被迫排队延迟。即便该应用运行在单个 MIG 实例内，这一争用问题依然存在。要解决这一问题，可以将**绿色上下文与 MIG 组合使用**：此时可供绿色上下文进一步切分的初始 SM 资源池，就是该应用所在 MIG 实例的全部 SM 资源。

- **MPS（多进程服务）**：MPS 主要面向**多进程场景**（例如 MPI 分布式程序），允许多个独立进程在同一张 GPU 上真正并行执行，而无需经历高开销的上下文时间片轮转（time-slicing）。使用 MPS 需要在应用启动前先运行一个 MPS 控制守护进程（MPS daemon）。默认情况下，所有 MPS 客户端进程会共同竞争整张 GPU（或当前 MIG 实例）上的全部可用 SM。在多客户端进程环境中，MPS 支持通过 **Active Thread Percentage（活跃线程百分比）** 选项实现 SM 资源的动态限额划分，为每个 MPS 客户端进程设定可使用的 SM 百分比上限。与绿色上下文不同，MPS 的活跃线程百分比划分作用在**进程粒度**，且通常需要在启动应用前通过环境变量设定。此外，MPS 的活跃线程百分比仅约束某客户端最多使用 GPU 总 SM 数的 $x\%$（记为 $N$ 个 SM），但这 $N$ 个 SM 可以是 GPU 上的**任意** $N$ 个 SM，并且会随时间动态漂移；而绿色上下文在创建时被分配了 $N$ 个 SM 后，在其整个生命周期内就**严格锁定只能使用这特定的 $N$ 个物理 SM**。
  - **CUDA 13.1 的 MPS 静态分区**：自 CUDA 13.1 起，如果在启动 MPS 控制守护进程时显式开启静态分区模式，MPS 也支持静态资源切分。在此模式下，用户必须在启动客户端应用时指定其所属的静态分区，此时原有的 Active Thread Percentage 动态共享机制不再适用。静态分区模式下的 MPS 与绿色上下文之间存在两个关键差异：第一，MPS 面向**跨进程**隔离，而绿色上下文同样适用于**单进程内部**的细粒度划分；第二，与绿色上下文不同，静态分区模式下的 MPS **不允许 SM 资源超额订阅（oversubscription）**。
  - **MPS 执行亲和性（Execution Affinity）**：在 MPS 环境下，用户也可以通过 Driver API `cuCtxCreate` 结合执行亲和性（execution affinity）参数，以编程方式对 CUDA 上下文进行 SM 数量限额划分，使来自一个或多个进程的不同客户端 CUDA 上下文各自最多使用指定数量的 SM。但与 Active Thread Percentage 一样，这些 SM 依然是 GPU 上的任意 SM 且会随时间变化，不同于绿色上下文的物理绑定语义（该特性即使在启用静态 MPS 分区时依然可用）。此外需要特别指出的是，创建绿色上下文的开销远低于创建常规 MPS 上下文，因为大量底层上下文状态与页表等结构都归属于**主上下文（Primary Context）**并由绿色上下文直接共享。

## 4.7.2. Green Contexts 的易用性

为了直观展示绿色上下文的接入成本有多低，先看下面这段传统 CUDA 代码：它创建了两个非阻塞 CUDA 流，随后调用业务函数通过 `<<<>>>` 语法在这两个流上启动核函数。如前所述，除了改动核函数的启动网格尺寸之外，用户无法控制这两个流上的核函数各自能使用多少个 SM。

```cpp
int gpu_device_index = 0; // GPU ordinal
CUDA_CHECK(cudaSetDevice(gpu_device_index));

cudaStream_t strm1, strm2;
CUDA_CHECK(cudaStreamCreateWithFlags(&strm1, cudaStreamNonBlocking));
CUDA_CHECK(cudaStreamCreateWithFlags(&strm2, cudaStreamNonBlocking));

// No control over how many SMs kernel(s) running on each stream can use
code_that_launches_kernels_on_streams(strm1, strm2); // what is abstracted in this function + the kernels is the vast majority of your code

// cleanup code not shown
```

从 CUDA 13.1 开始，借助绿色上下文，用户只需增加短短十几行主机端代码、**完全无需修改任何核函数或业务启动封装函数**，就能精确限制不同流上的核函数分别可访问的 SM 数量：

```cpp
int gpu_device_index = 0; // GPU ordinal
CUDA_CHECK(cudaSetDevice(gpu_device_index));

/* ------------------ Code required to create green contexts --------------------------- */

// Get all available GPU SM resources
cudaDevResource initial_GPU_SM_resources {};
CUDA_CHECK(cudaDeviceGetDevResource(gpu_device_index, &initial_GPU_SM_resources, cudaDevResourceTypeSm));

// Split SM resources. This example creates one group with 16 SMs and one with 8. Assuming your GPU has >= 24 SMs
cudaDevSmResource result[2] {{}, {}};
cudaDevSmResourceGroupParams group_params[2] =  {
        {.smCount=16, .coscheduledSmCount=0, .preferredCoscheduledSmCount=0, .flags=0},
        {.smCount=8,  .coscheduledSmCount=0, .preferredCoscheduledSmCount=0, .flags=0}};
CUDA_CHECK(cudaDevSmResourceSplit(&result[0], 2, &initial_GPU_SM_resources, nullptr, 0, &group_params[0]));

// Generate resource descriptors for each resource
cudaDevResourceDesc_t resource_desc1 {};
cudaDevResourceDesc_t resource_desc2 {};
CUDA_CHECK(cudaDevResourceGenerateDesc(&resource_desc1, &result[0], 1));
CUDA_CHECK(cudaDevResourceGenerateDesc(&resource_desc2, &result[1], 1));

// Create green contexts
cudaExecutionContext_t my_green_ctx1 {};
cudaExecutionContext_t my_green_ctx2 {};
CUDA_CHECK(cudaGreenCtxCreate(&my_green_ctx1, resource_desc1, gpu_device_index, 0));
CUDA_CHECK(cudaGreenCtxCreate(&my_green_ctx2, resource_desc2, gpu_device_index, 0));

/* ------------------ Modified code --------------------------- */

// You just need to use a different CUDA API to create the streams
cudaStream_t strm1, strm2;
CUDA_CHECK(cudaExecutionCtxStreamCreate(&strm1, my_green_ctx1, cudaStreamDefault, 0));
CUDA_CHECK(cudaExecutionCtxStreamCreate(&strm2, my_green_ctx2, cudaStreamDefault, 0));

/* ------------------ Unchanged code --------------------------- */

// No need to modify any code in this function or in your kernel(s).
// Reminder: what is abstracted in this function + kernels is the vast majority of your code
// Now kernel(s) running on stream strm1 will use at most 16 SMs and kernel(s) on strm2 at most 8 SMs.
code_that_launches_kernels_on_streams(strm1, strm2);

// cleanup code not shown
```

可以看到，上述示例中展示的多个执行上下文 API 都显式接收一个 `cudaExecutionContext_t` 句柄参数，因而**会忽略当前调用线程上隐式绑定的上下文**。在此之前，仅使用 CUDA Runtime API（不接触 Driver API）的开发者默认只能与通过 `cudaSetDevice()` 隐式设为当前线程上下文的主上下文进行交互。向**显式上下文（explicit context-based）**编程范式的演进，不仅带来了更清晰直观的代码语义，相比过去依赖线程局部存储状态（TLS，Thread-Local State）的隐式上下文模式，在多线程与复杂库组合场景下也具备诸多工程优势。

接下来的各个小节将逐一详述上述示例中的每一个步骤。

## 4.7.3. 设备资源与资源描述符

绿色上下文的核心概念是绑定于特定 GPU 设备的**设备资源（Device Resource，`cudaDevResource`）**。多个设备资源可以按需组合并封装为一个**资源描述符（Resource Descriptor，`cudaDevResourceDesc_t`）**。一个绿色上下文在运行期间只能访问其创建时所传入资源描述符中封装的那部分硬件资源。

目前 `cudaDevResource` 数据结构定义如下：

```cpp
struct {
     enum cudaDevResourceType type;
     union {
         struct cudaDevSmResource sm;
         struct cudaDevWorkqueueConfigResource wqConfig;
         struct cudaDevWorkqueueResource wq;
     };
 };
```

当前支持的有效资源类型包括：`cudaDevResourceTypeSm`、`cudaDevResourceTypeWorkqueueConfig` 与 `cudaDevResourceTypeWorkqueue`；而 `cudaDevResourceTypeInvalid` 用于标识无效的资源类型。

因此，一个有效的设备资源对象可以关联以下三者之一：

- 一组特定的流式多处理器（SM）（资源类型 `cudaDevResourceTypeSm`）；
- 一项特定的工作队列配置（资源类型 `cudaDevResourceTypeWorkqueueConfig`）；
- 一个已存在的工作队列资源（资源类型 `cudaDevResourceTypeWorkqueue`）。

用户可以分别调用 `cudaExecutionCtxGetDevResource` 和 `cudaStreamGetDevResource` API，查询某个执行上下文或某条 CUDA 流是否关联了特定类型的 `cudaDevResource`。一个执行上下文可以同时关联多种类型的设备资源（例如同时关联 SM 资源与工作队列资源），而一条 CUDA 流仅能查询其关联的 SM 类型资源。

默认情况下，每张 GPU 设备都完整拥有全部三种设备资源：涵盖整张 GPU 所有 SM 的 SM 类型资源、涵盖所有可用工作队列的工作队列配置资源，以及与之对应的预存在工作队列资源。这三类初始资源均可通过 `cudaDeviceGetDevResource` API 获取。

### 核心设备资源结构体字段详解

不同资源类型的结构体字段，有的需要由用户显式赋值，有的则由对应的 CUDA API 自动填充。官方建议对所有设备资源结构体**一律进行零初始化（zero-initialize）**。

- **SM 类型设备资源（`cudaDevSmResource`）** 包含以下关键字段：
  - `unsigned int smCount`：该资源中包含的可用 SM 数量；
  - `unsigned int minSmPartitionSize`：对该资源执行切分时所需的最小 SM 分区大小；
  - `unsigned int smCoscheduledAlignment`：该资源中保证能够在同一个 GPU 处理集群（GPC，GPU Processing Cluster）内**协同调度（co-scheduled）**的 SM 数量，该属性直接关系到线程块簇（Thread Block Clusters）的发射能力。当 `flags` 为 0 时，`smCount` 必须是该值的整数倍；
  - `unsigned int flags`：当前支持的标志位为 `0`（默认）、`cudaDevSmResourceGroupBackfill` 以及 `cudaDevSmResourceGroupLocalityDomainId`（参见 `cudaDevSmResourceGroup` 标志说明）。
  - 以上字段均通过对应的切分 API（`cudaDevSmResourceSplitByCount` 或 `cudaDevSmResourceSplit`）在生成 SM 资源时自动设置，或者通过 `cudaDeviceGetDevResource` 获取 GPU 初始 SM 资源时自动填充。**用户绝不应直接手动修改这些字段**。详情参见下一小节。

- **工作队列配置设备资源（`cudaDevWorkqueueConfigResource`）** 包含以下关键字段：
  - `int device`：工作队列资源所在的 GPU 设备序号；
  - `unsigned int wqConcurrencyLimit`：期望避免伪依赖的流有序（stream-ordered）并发工作负载数量；
  - `enum cudaDevWorkqueueConfigScope sharingScope`：工作队列资源的共享作用域。支持两个取值：`cudaDevWorkqueueConfigScopeDeviceCtx`（默认）和 `cudaDevWorkqueueConfigScopeGreenCtxBalanced`。采用默认选项时，所有上下文共享同一套工作队列资源；采用平衡（balanced）选项时，驱动会以用户指定的 `wqConcurrencyLimit` 作为提示，尽可能为不同的绿色上下文分配互不重叠的工作队列资源。
  - 这些字段需要由**用户手动设置**。与 SM 资源不同，目前没有类似 split API 的接口用来切分生成工作队列配置资源，唯一能由 API 填充的是通过 `cudaDeviceGetDevResource` 查询得到的设备默认工作队列配置资源。

- **预存在工作队列资源（`cudaDevResourceTypeWorkqueue`）** 没有任何可供用户设置的字段。与其他资源类型一致，可以通过 `cudaDeviceGetDevResource`（注：原文笔误作 `cudaDevGetDevResource`）获取指定 GPU 设备的预存在工作队列资源。

## 4.7.4. Green Context 创建示例

创建一个绿色上下文主要包含以下四个核心步骤：

1. **步骤 1**：获取初始资源集合，通常是从目标 GPU 设备抓取全部可用资源；
2. **步骤 2**：使用切分 API 将 SM 资源划分为一个或多个分区（如有需要，同时构造工作队列配置资源）；
3. **步骤 3**：创建资源描述符，将所需的一组（或多种类型）资源封装到一起；
4. **步骤 4**：基于该资源描述符创建绿色上下文，完成底层硬件资源的预留与绑定。

绿色上下文创建完成后，即可为其创建专属的 CUDA 流。此后提交到该流上的 GPU 任务（例如通过 `<<< >>>` 启动的核函数）都将严格受限于该绿色上下文预分配到的硬件资源。第三方加速库（如 cuBLAS、cuDNN 等）也可以无缝受益于绿色上下文——用户只需将归属于该绿色上下文的 CUDA 流传递给库函数接口即可（详见 4.7.5 节）。

### 4.7.4.1. 步骤 1：获取可用 GPU 资源

创建绿色上下文的第一步是获取可用的设备资源并填充 `cudaDevResource` 结构体。目前支持三种起始来源：**GPU 设备**、**已有执行上下文**以及 **CUDA 流**。

对应的 CUDA Runtime API 函数签名如下：

- 从**设备**获取：`cudaError_t cudaDeviceGetDevResource(int device, cudaDevResource* resource, cudaDevResourceType type)`
- 从**执行上下文**获取：`cudaError_t cudaExecutionCtxGetDevResource(cudaExecutionContext_t ctx, cudaDevResource* resource, cudaDevResourceType type)`
- 从**流**获取：`cudaError_t cudaStreamGetDevResource(cudaStream_t hStream, cudaDevResource* resource, cudaDevResourceType type)`

上述三个接口均支持所有合法的 `cudaDevResourceType` 枚举值，唯一例外是 `cudaStreamGetDevResource` **仅支持**获取 SM 类型的资源（`cudaDevResourceTypeSm`）。

通常情况下，我们会从 GPU 设备出发获取初始资源。以下代码演示了如何读取指定 GPU 的全部可用 SM 资源，并在调用成功后查看 SM 总数以及与后续切分相关的对齐约束参数：

```cpp
int current_device = 0; // assume device ordinal of 0
CUDA_CHECK(cudaSetDevice(current_device));

cudaDevResource initial_SM_resources = {};
CUDA_CHECK(cudaDeviceGetDevResource(current_device /* GPU device */,
                                   &initial_SM_resources /* device resource to populate */,
                                   cudaDevResourceTypeSm /* resource type*/));

std::cout << "Initial SM resources: " << initial_SM_resources.sm.smCount << " SMs" << std::endl; // number of available SMs

// Special fields relevant for partitioning (see Step 3 below)
std::cout << "Min. SM partition size: " <<  initial_SM_resources.sm.minSmPartitionSize << " SMs" << std::endl;
std::cout << "SM co-scheduled alignment: " <<  initial_SM_resources.sm.smCoscheduledAlignment << " SMs" << std::endl;
```

同理，也可以通过如下方式获取设备当前的工作队列配置资源：

```cpp
int current_device = 0; // assume device ordinal of 0
CUDA_CHECK(cudaSetDevice(current_device));

cudaDevResource initial_WQ_config_resources = {};
CUDA_CHECK(cudaDeviceGetDevResource(current_device /* GPU device */,
                                   &initial_WQ_config_resources /* device resource to populate */,
                                   cudaDevResourceTypeWorkqueueConfig /* resource type*/));

std::cout << "Initial WQ config. resources: " << std::endl;
std::cout << "  - WQ concurrency limit: " << initial_WQ_config_resources.wqConfig.wqConcurrencyLimit << std::endl;
std::cout << "  - WQ sharing scope: " << initial_WQ_config_resources.wqConfig.sharingScope << std::endl;
```

当 `cudaDeviceGetDevResource` 成功返回后，用户可以检查 `wqConcurrencyLimit` 字段。当起点为 GPU 设备时，该值将与环境变量 `CUDA_DEVICE_MAX_CONNECTIONS` 的设定值（或其系统默认值）保持一致。

### 4.7.4.2. 步骤 2：划分 SM 资源

第二步是将获取到的 SM 类型 `cudaDevResource` 静态切分为一个或多个分区，并可选地将未分配完的零头 SM 收纳到一个**剩余分区（remaining partition）**中。CUDA 提供了两个专用切分接口：`cudaDevSmResourceSplitByCount()` 与 `cudaDevSmResourceSplit()`。其中，`cudaDevSmResourceSplitByCount()` 只能切分出一个或多个**同构（homogeneous，每组 SM 数完全相同）**分区外加一个可选剩余分区；而 `cudaDevSmResourceSplit()` 则支持单次调用直接切分出**异构（heterogeneous，各组 SM 数各不相同）**分区外加一个可选剩余分区。这两个 API 均仅适用于 SM 类型的设备资源。

#### `cudaDevSmResourceSplitByCount` API

`cudaDevSmResourceSplitByCount` 的 Runtime API 函数签名如下：

```cpp
cudaError_t cudaDevSmResourceSplitByCount(
    cudaDevResource* result,
    unsigned int* nbGroups,
    const cudaDevResource* input,
    cudaDevResource* remaining,
    unsigned int useFlags,
    unsigned int minCount);
```

如图 46 所示，用户请求将输入 SM 资源 `input` 切分为 `*nbGroups` 个同构分组，且每组至少包含 `minCount` 个 SM。然而，实际返回的结果可能包含一个被更新后的 `*nbGroups` 值，每组实际分得的 SM 数量记为 `N`。其中，更新后的 `*nbGroups` 会小于或等于最初请求的组数，而每组的实际 SM 数 `N` 会大于或等于 `minCount`。产生这种向上/向下修正的原因在于不同 GPU 架构自带特定的**划分粒度（granularity）与对齐（alignment）约束**。

![使用 cudaDevSmResourceSplitByCount API 进行同构 SM 资源划分](/assets/images/green_contexts_resource_split_by_count.png)

*图 46 使用 `cudaDevSmResourceSplitByCount` API 切分同构 SM 资源分组与剩余分区示意图。*

表 33（参见第 5.1 节计算能力附录）列出了当前所有受支持计算能力在默认 `useFlags = 0` 条件下的最小 SM 分区大小（`minSmPartitionSize`）与 SM 协同调度对齐值（`smCoscheduledAlignment`）。如步骤 1 所示，用户也可以在运行时直接从 `cudaDevSmResource` 的对应字段读取这两个值。通过传入非零 `useFlags`，可以放宽部分对齐要求。表 17 以计算能力 9.0（Hopper，拥有 132 个 SM 的 GH200）为例——在 `useFlags = 0` 时其单分区最小 SM 数为 8 且 SM 数量必须为 8 的倍数——具体展示了请求参数与实际切分结果之间的差异及原因：

| 请求 `*nbGroups` | 请求 `minCount` | 请求 `useFlags` | 实际结果（GH200，132 SMs） | 剩余分区 SM 数 | 调整原因 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2 | 72 | `0` | 1 组，每组 72 SMs | 60 | 总量不能超过 132 SMs |
| 6 | 11 | `0` | 6 组，每组 16 SMs | 36 | 满足 8 的倍数对齐约束 |
| 6 | 11 | `CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING` | 6 组，每组 12 SMs | 60 | 放宽至 2 的倍数对齐约束 |
| 2 | 1 | `0` | 2 组，每组 8 SMs | 116 | 满足单分区最小 8 SMs 约束 |

下面的代码片段演示了如何请求将可用 SM 资源切分为 5 个同构分组，每组至少包含 8 个 SM：

```cpp
cudaDevResource avail_resources = {};
// Code that has populated avail_resources not shown

unsigned int min_SM_count = 8;
unsigned int actual_split_groups = 5; // may be updated

cudaDevResource actual_split_result[5] = {{}, {}, {}, {}, {}};
cudaDevResource remaining_partition = {};

CUDA_CHECK(cudaDevSmResourceSplitByCount(&actual_split_result[0],
                                         &actual_split_groups,
                                         &avail_resources,
                                         &remaining_partition,
                                         0 /*useFlags */,
                                         min_SM_count));

std::cout << "Split " << avail_resources.sm.smCount << " SMs into " << actual_split_groups << " groups " \
          << "with " << actual_split_result[0].sm.smCount << " each " \
          << "and a remaining group with " << remaining_partition.sm.smCount << " SMs" << std::endl;
```

使用该接口时需要注意以下五点：

- 可以传入 `result = nullptr`，在不实际分配结果数组的情况下预先探测（query）本次参数最多可创建出多少个分组；
- 如果不关心剩余的零头 SM，可以将 `remaining` 设为 `nullptr`；
- **剩余分区（remaining partition）不享有与 `result` 中同构分组同等的功能或性能保证**（例如在 GPC 拓扑连续性与线程块簇协同调度能力方面）；
- `useFlags` 在默认情况下应设为 `0`，同时还支持 `cudaDevSmResourceSplitIgnoreSmCoscheduling` 与 `cudaDevSmResourceSplitMaxPotentialClusterSize` 两种标志；
- 任何切分得到的 `cudaDevResource` 都**不能直接被再次切分**——若要进行二次划分，必须先经过步骤 3 和步骤 4 将其封装为资源描述符并创建出绿色上下文，再从该绿色上下文重新获取资源进行划分。

更多细节请参阅 CUDA Runtime API 手册中关于 `cudaDevSmResourceSplitByCount` 的说明。

#### `cudaDevSmResourceSplit` API

如前所述，单次调用 `cudaDevSmResourceSplitByCount` 只能得到多个 SM 数量完全相等的同构分区（外加一个剩余分区）。对于不同绿色上下文需要不同算力配比的**异构工作负载（heterogeneous workloads）**，这一限制颇为不便。若仅靠 `SplitByCount` 实现异构划分，通常不得不反复执行步骤 1–4 对已有资源进行多轮嵌套切分；或者在某些情况下，先按各目标分区 SM 数的最大公约数（GCD）切出一批细粒度同构小块，再在步骤 3 中将若干小块重新合并。然而，**官方并不推荐这种“先按 GCD 切碎再合并”的做法**，因为如果一开始就向驱动声明所需的较大分区规模，CUDA 驱动往往能在物理拓扑上分配出局部性更优的 SM 集合。

`cudaDevSmResourceSplit` API 正是为了彻底解决这一局限而设计的，它允许用户在**单次调用中直接创建多个互不重叠的异构 SM 分区**。其函数签名如下：

```cpp
cudaError_t cudaDevSmResourceSplit(
    cudaDevResource* result,
    unsigned int nbGroups,
    const cudaDevResource* input,
    cudaDevResource* remainder,
    unsigned int flags,
    cudaDevSmResourceGroupParams* groupParams);
```

该接口依据 `groupParams` 数组中为每一组分别指定的参数要求，尝试将输入资源 `input` 切分为 `nbGroups` 个有效设备资源并写入 `result` 数组，同时可选地生成一个 `remainder` 剩余分区。如图 47 所示，在一次成功的切分中，`result` 内的每个资源组都可以拥有彼此不同的 SM 数量，但任何有效分组的 SM 数都绝不会为 0。

![使用 cudaDevSmResourceSplit API 进行异构 SM 资源划分](/assets/images/green_contexts_resource_split.png)

*图 47 使用 `cudaDevSmResourceSplit` API 单次切分异构 SM 资源分组示意图。*

在请求异构切分时，用户需要为 `result` 中的每一组指定 `groupParams[i].smCount`，且该值必须始终为 **2 的倍数**（例如图 47 中 `groupParams[0].smCount = X`，`groupParams[1].smCount = Y`）。不过，如果应用程序使用了**线程块簇（Thread Block Clusters）**，仅仅指定 SM 数量是不够的：由于一个簇内的所有线程块必须保证被硬件协同调度（co-scheduled），用户还需要通过 `groupParams[i].coscheduledSmCount` 显式声明该资源组需要支持的最大协同调度簇规模。对于计算能力 10.0 及以上（CC 10.0+，如 Blackwell）的 GPU，线程块簇还引入了**首选簇维度（preferred cluster dimension）**特性——它是默认簇维度的整数倍，单次核函数启动期间硬件会尽可能采用更大的首选簇维度，无法满足时再回退至默认簇维度；用户可以通过 `groupParams[i].preferredCoscheduledSmCount` 字段向驱动传递这一首选簇维度提示。最后，如果用户希望放宽对齐约束、向某一分组中尽可能回填更多可用 SM，可以将对应项的 `flags` 字段设为非默认回填标志。

该 API 还支持将某个分组定向绑定至特定的**局部性域（Locality Domain）**：在 `cudaDevSmResourceGroupParams.flags` 中设置 `cudaDevSmResourceGroupLocalityDomainId`，并将 `cudaDevSmResourceGroupParams.localityDomainId` 设为该资源下合法的局部性域 ID 后，`cudaDevSmResourceSplit` 会优先从该局部性域中选取 SM。若同时设置了 `cudaDevSmResourceGroupBackfill`，则当目标局部性域的 SM 用尽后，CUDA 驱动可以从目标域之外回填剩余所需的 SM（整体编程模型详见局部性域相关章节）。

为了提供更高的灵活性，`cudaDevSmResourceSplit` 还内置了**探索模式（discovery mode）**，适用于用户事先无法确定某一个或多个分组具体可获得多少 SM 的场景——例如，用户希望在满足“支持大小为 4 的线程块簇”的前提下，为某个分组分配尽可能多的 SM。启用探索模式的方法非常简单：只需将对应 `groupParams` 项中的 `smCount` 设为 `0`。在 `cudaDevSmResourceSplit` 成功返回后，驱动会自动将该项的 `smCount` 字段回填为一个合法的非零值，称为**实际 `smCount`（actual `smCount`）**；如果传入的 `result` 不为 `nullptr`（即并非预演试运行），则 `result` 中对应分组的 `smCount` 也会被同步设为该数值。需要特别注意：**`groupParams` 数组中 `nbGroups` 个条目的排列顺序至关重要**，驱动会严格按照从左到右（索引 `0` 到 `nbGroups - 1`）的顺序依次求值与分配。

表 18 概括了 `cudaDevSmResourceSplit` 各核心参数及 `groupParams[i]`（$i \in [0, \text{nbGroups})$）字段的合法取值：

| 参数 / 字段 | 归属 | 说明与合法取值 |
| :--- | :--- | :--- |
| `result` | API 参数 | 传入 `nullptr` 表示探索性试运行（dry run）；否则为接收切分结果的非空数组指针 |
| `nbGroups` | API 参数 | 请求切分的分组数量 |
| `input` | API 参数 | 待切分的输入 SM 资源 |
| `remainder` | API 参数 | 接收剩余 SM 的资源指针；不需要剩余分区时传入 `nullptr` |
| `flags` | API 参数 | `0` |
| `smCount` | `groupParams[i]` | `0`（探索模式）或合法的非零 SM 数量 |
| `coscheduledSmCount` | `groupParams[i]` | `0`（架构默认值）或合法的协同调度 SM 数量 |
| `preferredCoscheduledSmCount` | `groupParams[i]` | `0`（架构默认值）或合法的首选协同调度 SM 数量提示（hint） |
| `flags` | `groupParams[i]` | `0`（默认）、`cudaDevSmResourceGroupBackfill` 或 `cudaDevSmResourceGroupLocalityDomainId` |

**使用注意事项（Notes）**：

1. **`cudaDevSmResourceSplit` 的返回值语义取决于 `result` 是否为空**：
   - 当 `result != nullptr` 时：仅当切分完全成功、且成功构建出全部 `nbGroups` 个满足要求的有效 `cudaDevResource` 分组时，API 才返回 `cudaSuccess`；否则返回错误码。由于多种不同的配置错误都可能返回同一个错误码（例如 `cudaErrorInvalidResourceConfiguration`），开发调试期间强烈建议设置环境变量 `CUDA_LOG_FILE`，以获取更详尽的底层错误诊断日志。
   - 当 `result == nullptr` 时：即便某个分组最终算出的 `smCount` 为 0（这种情形在 `result != nullptr` 时会报错），API 也可能返回 `cudaSuccess`。可以将此模式视为探索系统支持能力（尤其是配合探索模式时）的 **dry-run 试运行模式**。

2. **当 `result != nullptr` 且调用成功时**，对于任意 $i \in [0, \text{nbGroups})$，生成的 `result[i]` 资源类型为 `cudaDevResourceTypeSm`，且其 `result[i].sm.smCount`（无论是用户显式指定的非零值还是探索模式回填的值）必然同时满足以下三条约束：
   - 是 **2 的整数倍**；
   - 落在区间 $[2, \text{input.sm.smCount}]$ 之内；
   - 未设置 `cudaDevSmResourceGroupBackfill` 时，必须是实际 `groupParams[i].coscheduledSmCount` 的整数倍；若设置了回填标志，则必须大于或等于该值。

3. **默认值查询技巧**：将 `coscheduledSmCount` 或 `preferredCoscheduledSmCount` 设为 `0` 表示采用当前 GPU 的架构默认值。这两个默认值均等于通过 `cudaDeviceGetDevResource` 从**整张设备**（而非某个子资源）获取到的 SM 资源的 `smCoscheduledAlignment` 字段。也可以将二者初始化为 `0` 后执行一次 `result = nullptr` 的 dry-run 切分，直接读取驱动回填后的结构体值（如下例所示）：

```cpp
int gpu_device_index = 0;
cudaDevResource initial_GPU_SM_resources {};
CUDA_CHECK(cudaDeviceGetDevResource(gpu_device_index, &initial_GPU_SM_resources, cudaDevResourceTypeSm));
std::cout << "Default value will be equal to " << initial_GPU_SM_resources.sm.smCoscheduledAlignment << std::endl;

int default_split_flags = 0;
cudaDevSmResourceGroupParams group_params_tmp = {.smCount=0, .coscheduledSmCount=0, .preferredCoscheduledSmCount=0, .flags=0};
CUDA_CHECK(cudaDevSmResourceSplit(nullptr, 1, &initial_GPU_SM_resources, nullptr /*remainder*/, default_split_flags, &group_params_tmp));
std::cout << "coscheduledSmcount default value: " << group_params.coscheduledSmCount << std::endl;
std::cout << "preferredCoscheduledSmcount default value: " << group_params.preferredCoscheduledSmCount << std::endl;
```

*(注：上述官方示例代码最后两行中的 `group_params` 在实际编译时应对应前文声明的 `group_params_tmp`。)*

4. **剩余分区无结构约束**：如果传入了非空的 `remainder`，生成的剩余分区对其 SM 数量与协同调度能力不作任何保证，需要用户自行探测该分区实际可支持的集群规模。

在深入逐字段剖析 `cudaDevSmResourceGroupParams` 之前，表 19 给出了一组典型的实战切分用例。假设 `initial_GPU_SM_resources` 已按上文方式从设备获取完毕，各用例均可直接套用如下模板代码：

```cpp
int nbGroups = 2; // update as needed
unsigned int default_split_flags = 0;
cudaDevResource remainder {}; // update as needed
cudaDevResource result_use_case[2] = {{}, {}}; // Update depending on number of groups planned. Increase size if you plan to also use a workqueue resource
cudaDevSmResourceGroupParams group_params_use_case[2] = {{.smCount = X, .coscheduledSmCount=0, .preferredCoscheduledSmCount = 0, .flags = 0},
                                                         {.smCount = Y, .coscheduledSmCount=0, .preferredCoscheduledSmCount = 0, .flags = 0}}
CUDA_CHECK(cudaDevSmResourceSplit(&result_use_case[0], nbGroups, &initial_GPU_SM_resources, remainder, default_split_flags, &group_params_use_case[0]));
```

**表 19：`cudaDevSmResourceSplit` 典型切分用例对照表**

| 用例编号 | 目标与场景描述 | `nbGroups` | `remainder` | `i` | `smCount` | `coscheduledSmCount` | `preferredCoscheduledSmCount` | `flags` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | 获取 1 个 16-SM 资源，不关心剩余 SM，可能使用线程块簇 | `1` | `nullptr` | `0` | `16` | `0` | `0` | `0` |
| **2a** | 获取 1 个 16-SM 资源 + 1 个容纳其余全部 SM 的资源，不使用簇（方案 2a：第二组直接取 `remainder`） | `1` | 非空 | `0` | `16` | `2` | `2` | `0` |
| **2b** | 同 2a，不使用簇（方案 2b：第二组作为正式分组 `result_use_case[1]`，通过探索模式+回填吸纳全部剩余 SM） | `2` | `nullptr` | `0` | `16` | `2` | `2` | `0` |
| **2b（续）** | （同上，`groupParams[1]`） | `2` | `nullptr` | `1` | `0` | `2` | `2` | `cudaDevSmResourceGroupBackfill` |
| **3** | 获取两个分别为 28 SM 与 32 SM 的异构资源，均需支持大小为 4 的线程块簇 | `2` | `nullptr` | `0` | `28` | `4` | `4` | `0` |
| **3（续）** | （同上，`groupParams[1]`） | `2` | `nullptr` | `1` | `32` | `4` | `4` | `0` |
| **4** | 获取 1 个尽可能大且支持 8-block 簇的资源 + 1 个剩余分区 | `1` | 非空 | `0` | `0` | `8` | `8` | `0` |
| **5** | 获取 1 个尽可能大且支持 4-block 簇的资源，以及 1 个 8-SM 资源（**注意顺序**：必须先分配 8-SM 固定组，否则探索组可能耗尽全部 SM） | `2` | `nullptr` | `0` | `8` | `2` | `2` | `0` |
| **5（续）** | （同上，`groupParams[1]`） | `2` | `nullptr` | `1` | `0` | `4` | `4` | `0` |

#### `cudaDevSmResourceGroupParams` 各字段详细说明

- **`smCount`**：
  - 控制 `result` 中对应分组的 SM 数量。
  - **合法取值**：`0`（探索模式）或满足以下条件的非零值（非探索模式）：
    - 必须为 2 的倍数，且处于 $[2, \text{input->sm.smCount}]$ 范围内；
    - 当 `flags == 0` 时必须是实际 `coscheduledSmCount` 的倍数；当启用回填标志时必须大于或等于 `coscheduledSmCount`。
  - **适用场景**：事先不知道或不想写死 SM 数量时使用探索模式；需要精确配额时使用非探索模式。
  - **说明**：探索模式下，当传入非空 `result` 且调用成功后，实际回填的 SM 数量同样严格满足上述非零取值约束。

- **`coscheduledSmCount`**：
  - 控制在计算能力 9.0+ 设备上被绑定到一起（协同调度）以支撑线程块簇启动的 SM 数量，直接影响最终分组的 SM 数量和该分组能够支持的簇大小。
  - **合法取值**：`0`（当前架构默认值）或非零值（必须是 2 的倍数，且不超过架构上限）。
  - **适用场景**：使用线程块簇时，选用架构默认值或结合当前架构的最大可移植簇大小手动指定；若代码完全不使用线程块簇，可直接指定最小支持值 `2` 或默认值 `0`。
  - **说明**：使用默认值 `0` 时，切分成功后实际生效的 `coscheduledSmCount` 同样满足合法非零约束。当 `flags` 非零时，最终 `smCount >= coscheduledSmCount`。可以将 `coscheduledSmCount` 理解为赋予有效分组的底层“拓扑结构保证”（最坏情况下该分组也至少能运行一个大小为 `coscheduledSmCount` 的线程块簇）。但剩余分区不具备此类结构保证，用户必须自行探测其可启动的簇大小。

- **`preferredCoscheduledSmCount`**：
  - 作为向驱动提供的提示（hint），指示驱动在条件允许时尽量将多个大小为实际 `coscheduledSmCount` 的小组进一步合并为更大的 `preferredCoscheduledSmCount` 协同组，以便在计算能力 10.0（Blackwell）及更高版本设备上发挥首选簇维度（`cudaLaunchAttributeValue::preferredClusterDim`）优势。
  - **合法取值**：`0`（当前架构默认值）或非零值（必须是实际 `coscheduledSmCount` 的整数倍）。
  - **适用场景**：在 CC 10.0+ 设备上且确实用到首选簇维度时，手动设置大于 2 的合适值；若不使用簇，则设为与 `coscheduledSmCount` 相同的值（同设为 `2` 或同设为 `0`）。
  - **说明**：设为 `0` 时，切分成功后的实际值同样满足上述约束。

- **`flags`**：
  - 控制最终分组的 SM 数量是严格按实际 `coscheduledSmCount` 的整数倍对齐（默认），还是允许向该分组回填额外 SM（backfill）。在回填模式下，实际得到的 `result[i].sm.smCount` 将大于或等于指定的 `groupParams[i].smCount`。
  - **合法取值**：`0`（默认）、`cudaDevSmResourceGroupBackfill`（或配合局部性域标志 `cudaDevSmResourceGroupLocalityDomainId`）。
  - **适用场景**：设为 `0` 可保证该分组能够规整地并发运行多个大小为 `coscheduledSmCount` 的线程块簇；设为回填标志则用于“尽可能多拿 SM”，其中额外回填进来的零头 SM 不提供协同调度保证。
  - **说明**：启用回填标志创建的分组依然可以支持线程块簇（例如至少保证能够运行一个大小为 `coscheduledSmCount` 的簇）。

### 4.7.4.3. 步骤 2（续）：添加工作队列资源

如果用户还希望为绿色上下文显式配置工作队列资源，需要手动构造一个工作队列配置资源项。下面的代码展示了如何在数组末尾追加一个针对 0 号 GPU、采用平衡共享作用域（balanced sharing scope）且并发度上限提示为 4 的工作队列配置资源：

```cpp
cudaDevResource split_result[2] = {{}, {}};
// code to populate split_result[0] not shown; used split API with nbGroups=1

// The last resource will be a workqueue resource.
split_result[1].type = cudaDevResourceTypeWorkqueueConfig;
split_result[1].wqConfig.device = 0; // assume device ordinal of 0
split_result[1].wqConfig.sharingScope = cudaDevWorkqueueConfigScopeGreenCtxBalanced;
split_result[1].wqConfig.wqConcurrencyLimit = 4;
```

将 `wqConcurrencyLimit` 设为 `4`，意味着向驱动传达“预期最多同时有 4 条流有序工作负载并发执行”的提示，驱动在分配底层工作队列时会尽可能满足这一并发提示。

### 4.7.4.4. 步骤 3：创建资源描述符

完成资源切分后，下一步是调用 `cudaDevResourceGenerateDesc` API，将期望赋予某一个绿色上下文的全部资源打包生成一个资源描述符。

函数签名如下：

```cpp
cudaError_t cudaDevResourceGenerateDesc(
    cudaDevResourceDesc_t *phDesc,
    cudaDevResource *resources,
    unsigned int nbResources);
```

该接口支持将多个 `cudaDevResource` 组合到同一个描述符中。例如，下面的代码将数组切片 `actual_split_result[2]` 到 `actual_split_result[4]` 共 3 组资源合并封装为一个资源描述符——只需确保这些资源在 `resources` 数组中是连续存放的即可：

```cpp
cudaDevResource actual_split_result[5] = {};
// code to populate actual_split_result not shown

// Generate resource desc. to encapsulate 3 resources: actual_split_result[2] to [4]
cudaDevResourceDesc_t resource_desc;
CUDA_CHECK(cudaDevResourceGenerateDesc(&resource_desc, &actual_split_result[2], 3));
```

同样，该接口也支持组合**不同类型**的资源——例如将 SM 资源与工作队列配置资源放入同一个连续数组中一并封装。

要使 `cudaDevResourceGenerateDesc` 调用成功，必须同时满足以下三个前提条件：

- 传入的全部 `nbResources` 个资源必须属于同一张 GPU 设备；
- 如果组合了多个 SM 类型资源，它们必须来自**同一次**切分 API 调用，并且（对于非剩余分区而言）具有相同的 `coscheduledSmCount` 值；
- 单个描述符中最多只能包含**一个**工作队列配置资源（`cudaDevResourceTypeWorkqueueConfig`）或预存在工作队列资源（`cudaDevResourceTypeWorkqueue`）。

### 4.7.4.5. 步骤 4：创建 Green Context

最后一步是调用 `cudaGreenCtxCreate` API，基于资源描述符正式创建绿色上下文。该绿色上下文在创建完成后即预留并绑定了描述符所封装的全部资源（如 SM、工作队列），且只能访问这部分资源。

函数签名如下：

```cpp
cudaError_t cudaGreenCtxCreate(
    cudaExecutionContext_t *phCtx,
    cudaDevResourceDesc_t desc,
    int device,
    unsigned int flags);
```

当前 `flags` 参数必须设为 `0`。此外，官方建议在创建绿色上下文之前，先通过 `cudaInitDevice` 或 `cudaSetDevice`（后者还会把主上下文设为当前线程的当前上下文）**显式初始化目标设备的主上下文（Primary Context）**，以避免在首次创建绿色上下文时掺入主上下文的惰性初始化开销。

示例代码如下：

```cpp
int current_device = 0; // assume single GPU
CUDA_CHECK(cudaSetDevice(current_device)); // Or cudaInitDevice

cudaDevResourceDesc_t resource_desc {};
// Code to generate resource_desc not shown

// Create a green_ctx on GPU with current_device ID with access to resources from resource_desc
cudaExecutionContext_t green_ctx {};
CUDA_CHECK(cudaGreenCtxCreate(&green_ctx, resource_desc, current_device, 0));
```

绿色上下文创建成功后，可以针对每种资源类型调用 `cudaExecutionCtxGetDevResource` 进行回查验证。

#### 创建多个 Green Context

单个应用程序可以按需创建多个绿色上下文（重复上述部分步骤即可）。在绝大多数场景下，各个绿色上下文会被分配**互不重叠（non-overlapping）**的 SM 集合：例如针对前文切分出的 5 组同构资源 `actual_split_result[0..4]`，绿色上下文 A 的描述符封装 `actual_split_result[2..4]`，而绿色上下文 B 的描述符封装 `actual_split_result[0..1]`。此时，任意物理 SM 最多只归属于其中一个绿色上下文。

不过，绿色上下文同样支持 **SM 超额订阅（SM oversubscription）**，在特定业务场景下也会派上用场。例如，可以让第二个绿色上下文的描述符封装 `actual_split_result[0..2]`，这样 `actual_split_result[2]` 中的 SM 就会同时被两个绿色上下文共享（超额订阅），而 `[0..1]` 与 `[3..4]` 仍分别由两个绿色上下文独占。是否启用 SM 超额订阅需要根据具体负载特征审慎评估。

## 4.7.5. Green Contexts：提交与启动计算任务

要将核函数定向提交到上述步骤创建的绿色上下文上执行，首先需要调用 `cudaExecutionCtxStreamCreate` API 为该绿色上下文创建专属的 CUDA 流。此后，凡是在该流上通过 `<<< >>>` 或 `cudaLaunchKernel` 启动的核函数，都将严格受限于该流所属执行上下文所预分配的硬件资源（SM 与工作队列）：

```cpp
// Create green_ctx_stream CUDA stream for previously created green_ctx green context
cudaStream_t green_ctx_stream;
int priority = 0;
CUDA_CHECK(cudaExecutionCtxStreamCreate(&green_ctx_stream,
                                        green_ctx,
                                        cudaStreamDefault,
                                        priority));

// Kernel my_kernel will only use the resources (SMs, work queues, as applicable) available to green_ctx_stream's execution context
my_kernel<<<grid_dim, block_dim, 0, green_ctx_stream>>>();
CUDA_CHECK(cudaGetLastError());
```

需要指出的是，当 `green_ctx` 是一个绿色上下文时，向 `cudaExecutionCtxStreamCreate` 传入的默认标志 `cudaStreamDefault` 在语义上等价于 `cudaStreamNonBlocking`（即不会与默认流 `0` 产生隐式同步阻塞）。

### CUDA Graphs 中的绿色上下文

当核函数作为 **CUDA Graph**（参见 CUDA Graphs 章节）的节点执行时，存在几处极易踩坑的细节：**与直接启动单个核函数不同，调用 `cudaGraphLaunch` 时所传入的 CUDA 流并不决定图内核函数节点实际使用的 SM 资源**——该启动流仅仅用于维护图与其他流操作之间的执行依赖关系。

核函数节点（以及其他适用节点类型）究竟在哪个执行上下文中运行，完全是在**图节点创建阶段**决定的：

- **流捕获模式（Stream Capture）**：通过流捕获构建 CUDA Graph 时，参与捕获的 CUDA 流所归属的执行上下文会自动决定对应生成图节点的执行上下文；
- **显式 Graph API 模式**：通过图 API 手动构造节点时，用户必须为每个相关节点显式指定执行上下文。例如，添加核函数节点时应使用多态接口 `cudaGraphAddNode`（节点类型设为 `cudaGraphNodeTypeKernel`），并在 `.kernel` 对应的 `cudaKernelNodeParamsV2` 结构体中显式设置 `.ctx` 字段。由于旧接口 `cudaGraphAddKernelNode` 不支持指定执行上下文，在此场景下应当避免使用。此外，**同一个 CUDA Graph 内的不同节点完全可以隶属于不同的执行上下文**。

若需验证 CUDA Graph 节点的执行上下文归属，可以使用 Nsight Systems 并开启节点级追踪模式（`--cuda-graph-trace node`），以观察每个具体图节点分别落在哪一行绿色上下文时间线上。注意：在默认的 *graph* 级追踪模式下，整张图只会笼统地显示在启动该图的流所属的绿色上下文中，无法反映图内部各节点的真实执行上下文。

若需在程序运行时通过代码验证，可以借助 CUDA Driver API `cuGraphKernelNodeGetParams(graph_node, &node_params)`，比对 `node_params.ctx` 字段与预期上下文句柄是否一致。由于 `CUgraphNode` 与 `cudaGraphNode_t` 类型可直接互换，该方式完全可行，但需要引入 `cuda.h` 头文件并直接链接驱动库（`-lcuda`）。

### 线程块簇（Thread Block Clusters）

使用线程块簇的核函数（参见 1.2.2.1.1 节）同样可以像普通核函数一样提交到绿色上下文流上运行，并使用该绿色上下文预分配到的资源。4.7.4.2 节已经介绍了如何在 SM 切分阶段指定协同调度 SM 数量以支撑簇发射。但与任何使用线程块簇的核函数一样，用户仍应借助占用率查询 API 确定核函数在目标上下文下的最大潜在簇大小（`cudaOccupancyMaxPotentialClusterSize`）以及（如有需要）最大活跃簇数量（`cudaOccupancyMaxActiveClusters`）。只要将绿色上下文流赋值给 `cudaLaunchConfig_t` 结构体的 `.stream` 字段，这些占用率 API 就会自动以该绿色上下文所拥有的 SM 资源为边界进行计算。这一做法对于接收外部传入绿色上下文流的加速库代码，以及基于**剩余分区**创建的绿色上下文尤为关键。

示例代码如下：

```cpp
// Assume cudaStream_t gc_stream  has already been created and a __global__ void cluster_kernel exists.

// Uncomment to support non portable cluster size, if possible
// CUDA_CHECK(cudaFuncSetAttribute(cluster_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1))

cudaLaunchConfig_t config = {0};
config.gridDim          = grid_dim; // has to be a multiple of cluster dim.
config.blockDim         = block_dim;
config.dynamicSmemBytes = expected_dynamic_shared_mem;

cudaLaunchAttribute attribute[1];
attribute[0].id = cudaLaunchAttributeClusterDimension;
attribute[0].val.clusterDim.x = 1;
attribute[0].val.clusterDim.y = 1;
attribute[0].val.clusterDim.z = 1;
config.attrs = attribute;
config.numAttrs = 1;

config.stream=gc_stream; // Need to pass the CUDA stream that will be used for that kernel

int max_potential_cluster_size = 0;
// the next call will ignore cluster dims in launch config
CUDA_CHECK(cudaOccupancyMaxPotentialClusterSize(&max_potential_cluster_size, cluster_kernel, &config));
std::cout << "max potential cluster size is " << max_potential_cluster_size << " for CUDA stream gc_stream" << std::endl;

// Could choose to update launch config's clusterDim with max_potential_cluster_size.
// Doing so would result in a successful cudaLaunchKernelEx call for the same kernel and launch config.

int num_clusters= 0;
CUDA_CHECK(cudaOccupancyMaxActiveClusters(&num_clusters, cluster_kernel, &config));
std::cout << "Potential max. active clusters count is " << num_clusters << std::endl;
```

### 验证绿色上下文是否生效

除了通过观测核函数执行时间变化进行经验性验证外，用户还可以借助 **Nsight Systems** 与 **Nsight Compute** 两款官方性能分析工具直观核验绿色上下文的配置是否准确生效：

- 在 **Nsight Systems** 报告的 `CUDA HW` 时间线区域中，提交到不同绿色上下文流上的核函数会清晰地呈现在彼此独立的 `Green Context` 行下；
- 在 **Nsight Compute** 中，`Session` 概览页提供了 **Green Context Resources** 可视化视图，而 `Details` 面板的 `Launch Statistics` 区域也会显示更新后的 `# SMs` 数值。其中，Session 页的视图以物理 SM 位掩码（bitmask）网格的方式展示了各个绿色上下文实际预分配到的 SM 位置——当应用同时创建了多个绿色上下文时，借此可以一目了然地确认各上下文之间是否存在重叠（严格零重叠，或符合预期的受控超额订阅）。

图 48 展示了一个在 Nsight Compute 中的典型视图：两个绿色上下文分别被分配了 112 个 SM 与 16 个 SM，且二者完全没有 SM 重叠。通过该视图不仅可以核对每个绿色上下文的 SM 总数，还能直观确认没有任何一个 SM 方格在两个绿色上下文中同时被标绿（即零超额订阅）。

![Nsight Compute 中的绿色上下文 SM 资源位掩码视图](/assets/images/green_contexts_ncu_mask.png)

*图 48 Nsight Compute 中的 Green Context Resources 位掩码视图：两个绿色上下文分别独占 112 个 SM 与 16 个 SM，无任何重叠。*

同时，`Launch Statistics` 面板也会明确列出分配给当前绿色上下文、因而可供该核函数使用的 SM 数量。需要特别注意：**无论是 Launch Statistics 中的 `# SMs` 还是 Session 页的位掩码，展示的都是该核函数被允许访问的 SM 上限，而非该核函数实际跑满的 SM 数量**。核函数实际运行用到了多少个 SM，仍取决于核函数自身配置（如网格维度、单 SM 活跃块数）以及同一时刻 GPU 上运行的其他并发负载等因素。

## 4.7.6. 其他执行上下文 API

本小节简要介绍若干常用的辅助执行上下文 API（完整列表请参阅 CUDA Runtime API 参考手册）：

- **基于 CUDA Event 的上下文级同步**：
  - `cudaError_t cudaExecutionCtxRecordEvent(cudaExecutionContext_t ctx, cudaEvent_t event)`
  - `cudaError_t cudaExecutionCtxWaitEvent(cudaExecutionContext_t ctx, cudaEvent_t event)`
  - 其中，`cudaExecutionCtxRecordEvent` 会记录一个 CUDA 事件，捕获调用时刻该执行上下文内**全部流上的所有工作/活动**；`cudaExecutionCtxWaitEvent` 则使后续提交到该执行上下文的**所有未来任务**都等待指定事件完成。
  - 当一个执行上下文下挂载了多条 CUDA 流时，这两个接口比传统的流级接口简洁得多：若不使用 `cudaExecutionCtxRecordEvent`，用户不得不在该上下文的每一条流上逐一调用 `cudaEventRecord` 并让下游任务分别等待所有事件；同理，若不使用 `cudaExecutionCtxWaitEvent`，则必须对该上下文内的每一条流逐一调用 `cudaStreamWaitEvent`。

- **CPU 端阻塞同步**：
  - `cudaError_t cudaExecutionCtxSynchronize(cudaExecutionContext_t ctx)`
  - 该调用会阻塞调用线程，直到指定执行上下文内的所有任务全部执行完毕。**需要特别留意**：如果传入的 `ctx` 并非由 `cudaGreenCtxCreate` 创建，而是通过 `cudaDeviceGetExecutionCtx` 获取到的**设备主上下文（Primary Context）**，调用 `cudaExecutionCtxSynchronize` 将同时同步同一张 GPU 设备上创建的所有绿色上下文。

- **属性查询与资源销毁**：
  - 使用 `cudaExecutionCtxGetDevice` 查询执行上下文关联的 GPU 设备序号；
  - 使用 `cudaExecutionCtxGetId` 获取该执行上下文的全局唯一标识符；
  - 使用 `cudaError_t cudaExecutionCtxDestroy(cudaExecutionContext_t ctx)` 销毁由用户显式创建的执行上下文。

## 4.7.7. Green Contexts 端到端实战示例

本小节通过一个在真实 H100 GPU 上采集的 Nsight Systems 案例，直观演示绿色上下文如何让关键任务更早启动并显著提前完成。与 4.7.1 节的动机模型类似，应用程序包含两个运行在不同非阻塞 CUDA 流上的核函数。CPU 端发射时间线如下：首先在流 `strm1` 上启动一个长耗时核函数（`delay_kernel_us`），该核函数需要占满整张 GPU 运行多个波次（multiple waves）；经过一段短暂等待（短于长核函数的总运行时间）后，在流 `strm2` 上启动一个短耗时但延迟极其敏感的关键核函数（`critical_kernel`）。实验同时测量了两个核函数的 GPU 纯执行时长，以及从 CPU 发射到 GPU 完成的端到端耗时。

作为长耗时核函数的负载代理，实验中的 `delay_kernel_us` 让每个线程块固定执行若干微秒，且总线程块数远大于整张 GPU 的可用 SM 数。

**基线对照组（无绿色上下文，仅使用流优先级）**：首先不启用绿色上下文，但为关键核函数所在的 CUDA 流配置了高于长耗时核函数流的**流优先级（stream priority）**。凭借高流优先级，一旦长耗时核函数的部分线程块执行结束释放出 SM，关键核函数即可插队抢占启动。然而，由于 GPU 硬件不会抢占正在 SM 上执行中的线程块，关键核函数依然不得不苦等当前波次中耗时较长的线程块自然退出，从而导致启动明显滞后。

图 49 展示了这一对照组在 Nsight Systems 中的时间线报告：长耗时核函数运行在 Stream 13 上，而短耗时关键核函数运行在更高优先级的 Stream 14 上。如图所示，关键核函数从发射到真正开始执行被迫空等了 **0.9 ms**（如果两条流优先级相同，关键核函数的等待时间还会长得多）。

![无绿色上下文（仅靠高优先级流）时的 Nsight Systems 时间线：关键核函数仍排队等待 0.9ms](/assets/images/green_contexts_nsys_example_no_GCs_with_prio.png)

*图 49 未使用绿色上下文（仅启用流优先级）时的 Nsight Systems 时间线：高优先级流 Stream 14 上的关键核函数仍被迫等待 0.9 ms 才得以启动。*

**实验组（启用绿色上下文静态划分）**：接下来创建两个分配有互不重叠 SM 集合的绿色上下文。在拥有 132 个 SM 的 H100 GPU 上，本例为演示起见将 16 个 SM 分配给承载关键核函数的绿色上下文（Green Context 3），将 112 个 SM 分配给承载长耗时核函数的绿色上下文（Green Context 2）。如图 50 所示，由于 Green Context 3 独占的 16 个 SM 始终空闲待命，关键核函数在发射后几乎实现了**零等待瞬时启动**。

与独立运行在整卡上相比，短耗时关键核函数自身的 GPU 纯执行时长可能会略有拉长（因为其可用 SM 上限被约束为 16 个）；长耗时核函数亦然（从最多 132 个 SM 降至 112 个 SM）。然而，最核心的收益在于：**关键核函数得以大幅提前启动并显著提前完成端到端交付**（当然，如前文反复强调，前提是未受其他共享瓶颈限制，绿色上下文无法绝对保证所有场景下的并发执行）。

![启用绿色上下文后的 Nsight Systems 时间线：关键核函数几乎瞬时启动并提前完成](/assets/images/green_contexts_nsys_example_w_GCs.png)

*图 50 启用绿色上下文后的 Nsight Systems 时间线：Green Context 3（16 SMs）独占资源使关键核函数近乎零延迟启动。*

在所有实际生产系统中，最优的 SM 切分比例都不存在统一公式，必须结合具体工作负载特征通过基准测试与剖析实验逐案确定。
