在现代 GPU 加速系统中，尤其是大语言模型自回归解码（LLM Decode）、高频物理仿真和图神经网络训练中，系统瓶颈往往不再是 GPU 的浮点算力或 HBM 带宽，而是 **CPU 端核函数派发开销导致的 GPU 算力气泡（CPU Launch-Bound Bubbles）**。**CUDA 图（CUDA Graphs）**通过将工作流的“定义（Definition）”、“实例化编译（Instantiation）”与“执行（Execution）”彻底解耦，把成百上千次逐个下发的驱动调用压缩为一次硬件级命令缓冲提交，并在 CUDA 12.x 中进一步引入了**条件节点（Conditional Nodes）**、**设备端图启动（Device-Side Graph Launch）**、**编程式依赖启动边数据（Edge Data / PDL）**以及**图序虚拟别名内存节点（Graph Memory Nodes）**，使 GPU 具备了零 CPU 往返的自主控制流与显存复用能力。

## 1. 系统栈定位：为什么 CUDA Streams 会陷入 CPU Launch-Bound？

在经典的 CUDA Stream 模型中，每执行一次 `kernel<<<grid, block, smem, stream>>>(...)`，主机 CPU 都必须完整穿越如下软件与硬件路径：

1. **框架与语言层（Python / PyTorch Dispatcher）**：解析张量形状、数据类型、设备检查、动态分发到 C++ ATen 算子（约 $5\text{–}20\,\mu\text{s}$）。
2. **CUDA Runtime 与 Driver 层**：参数打包（Kernel Args Marshalling）、上下文校验、网格维度与共享内存合法性检查、在主机锁页内存中构造 **QMD（Queue Meta Data）** 与 **Pushbuffer（命令推送缓冲区）** 指令包（约 $3\text{–}8\,\mu\text{s}$）。
3. **PCIe Doorbell 通知**：CPU 通过 MMIO 写入 GPU 的门铃寄存器（Doorbell Register），触发 GPU 前端命令处理器（Host Interface / Command Processor）通过 PCIe DMA 拉取命令并向 SM 分发 Thread Block。

设单次核函数在主机端的提交耗时为 $T_{\text{cpu}}$，在 GPU 上的实际执行耗时为 $T_{\text{gpu}}$。当一段工作流连续提交 $N$ 个短小核函数时，理想流水线下的总耗时为：

$$T_{\text{stream}} \approx \max\!\left(\sum_{i=1}^{N} T_{\text{cpu},i},\; T_{\text{cpu},1} + \sum_{i=1}^{N} T_{\text{gpu},i}\right)$$

当满足 **$T_{\text{cpu},i} > T_{\text{gpu},i}$** 时，GPU 命令队列持续处于“饥饿（Starvation）”状态：上一个核函数早已在 SM 上执行完毕，硬件却不得不空转等待 CPU 驱动完成下一个核函数的配置与门铃写入。此时 GPU 有效算力利用率急剧恶化为：

$$\eta_{\text{GPU}} = \frac{\sum_{i=1}^{N} T_{\text{gpu},i}}{\sum_{i=1}^{N} T_{\text{cpu},i}} < 1$$

<div data-widget="cuda-stream-graph-sim"></div>

### 1.1 架构全链路：从 Stream Capture 到 GPU Command Processor

CUDA Graphs 的核心思想是将 $N$ 次重复的主机驱动准备工作前移到一次性编译阶段（`cudaGraphInstantiate`），生成已预编译、已校验、指令包已固化排列的 **`cudaGraphExec_t`**。此后每次 `cudaGraphLaunch()` 仅需触发极轻量的单次提交（通常 $1\text{–}3\,\mu\text{s}$），由 GPU 命令处理器按拓扑依赖自动连续驱动所有节点：

```text
[Stage 1: Definition]                [Stage 2: Instantiation (One-Time)]         [Stage 3: Repeated Execution]
  Explicit API (cudaGraphAddNode)      cudaGraphInstantiate(&graphExec, graph)     cudaGraphLaunch(graphExec, stream)
  OR Stream Capture:                     ├─ 拓扑合法性校验 & 死锁/环检查              │
    cudaStreamBeginCapture(s)            ├─ 依赖边裁剪 (Transitive Reduction)         ├─ CPU: 单次极轻量 Doorbell (~1-3 us)
    kernel_A / B / C / memcpy            ├─ 预打包全部节点 QMD / Copy 描述符           │
    cudaStreamEndCapture(s, &g)          └─ 编译为硬件可执行 Pushbuffer 模板           ▼
         │                                            │                   +----------------------------------------+
         ▼                                            ▼                   | GPU Front-End / Command Processor      |
  +--------------+                           +-----------------+          |  ├─ 按 DAG 边依赖硬件自动调度节点        |
  | cudaGraph_t  |  ====== Snapshot ======>  | cudaGraphExec_t | =======> |  ├─ 无缝背靠背派发至 GigaThread Engine   |
  | (CPU 模板DAG) |                           | (已编译可执行图)  |          |  ├─ 节点间延迟 ~0.5-1.5 us (零CPU介入)   |
  +--------------+                           +-----------------+          |  └─ 自动并发执行无依赖分支 (如 B || C)    |
                                                                          +----------------------------------------+
```

### 1.2 LLM Decode 生产实战：vLLM / SGLang 的分桶 CUDA Graph 捕获机制

在现代大语言模型推理（例如 Llama-3-70B，80 层 Transformer，TP=8）的 **Decode（自回归逐 Token 生成）** 阶段，CUDA Graphs 是决定 TPOT（Time Per Output Token）延迟生死的必选优化：

- **算子碎片化极度严重**：单层 Transformer Decode 包含 RMSNorm、QKV GEMV/Small-GEMM、RoPE、KV-Cache Append、PagedAttention、Output Proj、TP AllReduce、Residual Add、Gate/Up Proj、SiLU×Mul、Down Proj、二次 AllReduce 等 $10\text{–}14$ 个细粒度核函数。80 层单步 Decode 需要启动 **$800\text{–}1100$ 个核函数**！
- **极短的核函数执行时间**：当 Batch Size $B \in [1, 16]$ 时，Decode 是典型的 Memory-Bandwidth-Bound 负载，在 H100（3.35 TB/s）或 B200（8 TB/s）上，单个小算子的 GPU 执行时间往往只有 **$3\text{–}15\,\mu\text{s}$**，而 Python + PyTorch Eager 模式每次派发耗时 **$15\text{–}30\,\mu\text{s}$**。如果不使用 CUDA Graphs，端到端 Decode 延迟的 **60% 以上都是纯 CPU 气泡**。
- **vLLM / SGLang 如何克服 CUDA Graph 的“静态形状与静态地址”约束？**
  1. **静态输入/输出与元数据缓冲区（Static Buffers）**：在启动前预分配固定虚拟地址的 `input_ids`、`positions`、`slot_mapping`、`block_tables`、`seq_lens` 与 `hidden_states` 张量。每次 Decode 迭代仅需把动态 Batch 的真实数据通过一次小规模原地拷贝（`copy_()`）写入静态缓冲区的前 $B_{\text{actual}}$ 行，无需更改任何核函数指针参数。
  2. **分桶 Batch Size 预捕获（Bucketed Batch-Size Capture）**：在引擎初始化 Warmup 阶段，预先为一组离散的 Batch Size 桶（例如 $B_{\text{bucket}} \in \{1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512\}$）分别通过 Stream Capture 捕获并实例化独立的 `cudaGraphExec_t`。运行时遇到任意实际 Batch Size $B_{\text{actual}}$（如 13），向上对齐到最小桶 $B_{\text{bucket}} = 16$，用虚拟 Padding 填充后 3 个槽位，直接重放 `graphExec[16]`，最后截断前 13 个输出。
  3. **Piecewise CUDA Graphs（分段图捕获，vLLM V1）**：当混合 Prefill + Decode（Chunked Prefill）中 Attention 核函数因变长序列难以统一静态捕获时，系统在 Attention 边界处将整网切分为若干段（Linear/Norm/MLP/MoE 段使用 CUDA Graph 捕获，动态 Attention 段在图外动态调度），兼顾零气泡与动态灵活性。

<div class="callout" markdown="1">
<strong>工程铁律：CUDA Graph 捕获内存膨胀的权衡</strong><br>
每个分桶 <code>cudaGraphExec_t</code> 都会在设备端占用独立的命令缓冲与临时显存池（若捕获了分配节点或库内部工作空间）。在 vLLM/SGLang 生产部署中，必须使用共享内存池（<code>cudaGraphCapture</code> 绑定统一 <code>graph_pool_handle</code>），让所有分桶图（它们在同一条流上永不并发执行）通过**虚拟别名**复用同一份物理显存页，避免 30 个分桶导致数十 GB 的显存浪费。
</div>

---

## 2. 图结构、显式 API、流捕获与边数据（PDL）

### 2.1 12 种节点类型与嵌套子图（Child Graph）

CUDA 图的节点覆盖了计算（Kernel）、主机逻辑（CPU Host Callback）、数据搬运（Memcpy/Memset）、同步原语（Event Record/Wait、External Semaphore Signal/Wait）、空依赖汇合点（Empty Node）、动态控制流（Conditional Node）、GPU 序显存管理（Memory Node）以及模块化嵌套（Child Graph）：

![图 24：子图节点示例（Child Graph Example），展示主图中嵌入独立子图的层次化模块化结构](/assets/images/child-graph.png)

子图允许将一个已经验证好的复合算子块（例如一个 Transformer Block 或 FFT 阶段）封装为单一节点嵌入父图。需要注意：**实例化父图时会把子图深拷贝并展平/链接进可执行图**；后续修改原 `childGraph` 不会自动影响父图，必须通过 `cudaGraphExecChildGraphNodeSetParams()` 显式更新。

### 2.2 边数据（Edge Data）与编程式依赖启动（PDL）

CUDA 12.3 引入的 **Edge Data** 为原本单一的“全完成同步边”赋予了精细语义，每条边由三元组 `(outgoingPort, incomingPort, type)` 描述：

- **默认行为（全零初始化）**：`outgoingPort = 0`（等待上游节点彻底结束）、`incomingPort = 0`（阻塞下游节点启动）、`type = 0`（带完整内存栅栏同步语义）。
- **编程式依赖启动（Programmatic Dependent Launch，`cudaGraphDependencyTypeProgrammatic`）**：在 Hopper（SM90）及更新架构上，如果核函数 A 在结束前的尾声阶段（Epilogue，例如将结果写回全局内存或清理状态）已经不再影响核函数 B 的前序准备阶段（Prologue，例如加载常量、初始化 Shared Memory），核函数 A 可在设备端提前调用 `cudaTriggerProgrammaticLaunchCompletion()` 触发非默认出端口，硬件随即启动核函数 B 的 Prologue，直到核函数 B 调用 `cudaGridDependencySynchronize()` 才等待核函数 A 彻底完成。这在图内直接消除了核函数之间的微秒级启动/收尾空隙。
- **查询安全保护（`cudaErrorLossyQuery`）**：当调用旧式不带 `edgeData` 输出参数的图查询 API 时，若图中存在非默认（非全零）边数据，CUDA 会拒绝静默丢弃信息并返回 `cudaErrorLossyQuery`。

### 2.3 显式图 API vs 流捕获（Stream Capture）的工程选型

下图对比了同一张 4 节点菱形图和 5 节点两阶段归约图（由 `cudaGraphDebugDotPrint` 导出）的构建方式：

![图 25：显式图 API 创建的 4 节点菱形依赖图，节点 0 完成后节点 1 与节点 2 并行执行，最后汇合至节点 3](/assets/images/create-a-graph.png)

![图 26：两阶段归约工作流的 CUDA 图结构，由 cudaGraphDebugDotPrint 导出并经 Graphviz 渲染](/assets/images/cuda_graph_reduction.png)

| 维度 | 显式图 API（`cudaGraphAddNode`） | 流捕获（`cudaStreamBeginCapture`） |
| --- | --- | --- |
| **API 形态** | 单一多态接口 `cudaGraphAddNode()` + `cudaGraphNodeParams`（取代即将弃用的 `cudaGraphAddKernelNode` 等专用接口） | 包裹现有流代码：`BeginCapture` → 常规 `<<<>>>` / 库调用 → `EndCapture` |
| **第三方库兼容性** | 差（无法得知 cuBLAS/cuDNN/NCCL 内部启动了哪些核函数） | **极佳**（自动递归捕获 cuBLAS、cuDNN、FlashAttention、NCCL 内部的所有操作与跨流事件） |
| **节点句柄可控性** | **极佳**（直接持有每个节点的 `cudaGraphNode_t`，便于精准单节点参数更新与启停） | 较弱（需配合 `cudaStreamGetCaptureInfo()` 内省或捕获后遍历拓扑获取句柄） |
| **跨流分支与汇合** | 显式传递依赖节点数组即可 | 通过 `cudaEventRecord` + `cudaStreamWaitEvent` 派生（Fork）分支流，且**所有分支流最终必须通过事件汇合（Join）回源流（Origin Stream）**，否则 `EndCapture` 失败 |
| **高频踩坑点** | 每次复用 `cudaGraphNodeParams` 结构体前**必须清零**（`= {}`），否则保留字段非零会触发报错 | 捕获期间严禁调用 `cudaDeviceSynchronize()`、同步 `cudaMemcpy()`、查询流/事件状态，以及在存在阻塞流捕获时误触传统默认流（`cudaStreamLegacy`）；任何违规都会导致整张捕获图进入 **Invalidated** 状态 |

<div class="callout" markdown="1">
<strong>调试利器：<code>cudaGraphDebugDotPrint()</code></strong><br>
在 PyTorch/C++ 捕获复杂模型时，若怀疑意外引入了冗余串行依赖或未预期的 <code>H2D</code> 同步节点，可调用 <code>cudaGraphDebugDotPrint(graph, "debug.dot", cudaGraphDebugDotFlagsVerbose)</code> 将整张图（含核函数名、Grid/Block 维度、内存拷贝方向与边类型）导出为 Graphviz <code>.dot</code> 文件进行可视化拓扑审计。
</div>

---

## 3. 图更新深度剖析：整图更新 vs 单节点更新 vs 节点启停

实际生产工作流往往需要反复运行同一拓扑但微调参数（如更改动态指针偏移、修改 Grid 维度、开关某个调试/残差算子）。重新调用 `cudaGraphInstantiate()` 需要重新执行全图验证、内存池分析与 Pushbuffer 重编译，开销高达 **数百微秒至数毫秒**。为此，CUDA 提供了三级轻量级更新机制：

### 3.1 四种修改策略的底层开销与适用场景对比

| 更新机制 | 核心 API | 典型主机端延迟（参考量级） | 底层硬件与驱动动作 | 适用场景 |
| --- | --- | --- | --- | --- |
| **1. 单节点启停** | `cudaGraphNodeSetEnabled()` | **$\sim 1\text{–}3\,\mu\text{s}$** | 仅翻转对应节点描述符中的 Enable 标志位（禁用时等价于 Empty Node，保留参数） | 超集图（Superset Graph）按需裁剪分支，例如动态开关某层 Adapter/LoRA 或 Profiler 节点 |
| **2. 单节点参数更新** | `cudaGraphExecKernelNodeSetParams()` 等 9 个 API | **$\sim 2\text{–}10\,\mu\text{s}$ / 节点** | 跳过全图遍历与拓扑比对，直接原地修补该节点对应的 QMD / Copy 参数槽 | **少量节点参数变化**（如仅修改输入指针、迭代步号、1D 拷贝字节数）且持有 `cudaGraphNode_t` 句柄 |
| **3. 整图更新** | `cudaGraphExecUpdate(exec, newGraph, ...)` | **$\sim 20\text{–}300\,\mu\text{s}$**（随 $V+E$ 线性增长） | 完整构建新 `cudaGraph_t` → $O(V+E)$ 确定性节点配对与拓扑/汇节点一致性校验 → 差分修补变更节点的 QMD | **大量节点同时变更**，或图由第三方库流捕获生成、调用方不掌握内部节点句柄 |
| **4. 销毁重建实例化** | `cudaGraphExecDestroy()` + `cudaGraphInstantiate()` | **$0.5\text{–}10+\,\text{ms}$** | 彻底释放旧设备命令缓冲，重新校验并全量编译新可执行图 | 拓扑结构变化、节点类型变化、或触发 `cudaGraphExecUpdate` 不可更新限制时的兜底路径 |

### 3.2 `cudaGraphExecUpdate()` 确定性配对的三条铁律

许多工程师在使用 `cudaGraphExecUpdate()` 时，明明逻辑上拓扑完全一样，却屡屡收到 `cudaGraphExecUpdateErrorTopologyChanged`。根因在于 CUDA 为了避免图同构（Graph Isomorphism，NP 难问题），采用的是**基于 API 调用顺序的确定性线性配对算法**，必须严格满足：

1. **流内调用序一致**：同一条被捕获流上所有 API 调用（包括 `cudaStreamWaitEvent` 等不产生节点的调用）必须按完全相同的先后顺序发生。
2. **入边与依赖数组序一致**：添加节点/边时传入的 `dependencies[]` 数组中，依赖节点的排列顺序必须完全一致（即使在数学集合意义上 `{A, B}` 与 `{B, A}` 等价，顺序颠倒也会导致配对失败）。
3. **汇节点（Sink Nodes）形成顺序一致**：没有出边的终端节点，其成为汇节点的 API 顺序（节点添加、删边、`cudaStreamUpdateCaptureDependencies`、`cudaStreamEndCapture`）必须完全一致。

### 3.3 图更新的硬性限制清单（踩坑高发区）

- **核函数节点**：不能切换 Context；原本未启用动态并行（CDP）的核函数节点，不能更新为启用 CDP 的核函数。
- **Memcpy / Memset 节点**：仅支持更新 **1D** 操作；不能更换设备、不能更换内存分配上下文、不能更改内存类型（如 `cudaPitchedPtr` ↔ `cudaArray_t`）或传输方向（`cudaMemcpyKind`）。
- **外部信号量节点**：不能更改信号量数量。
- **条件节点**：条件句柄创建与赋值顺序必须严格一致；不能更改条件节点体图数量或上下文。
- **内存节点**：不能用一张当前已被实例化为其他 `cudaGraphExec_t` 的 `cudaGraph_t` 去执行整图更新。
- **异步语义保证**：所有更新均在**下一次 `cudaGraphLaunch()`** 时生效，**不会破坏**当前正在 GPU 上运行的前一次图启动；主机端可安全地将“更新 A → 启动 A → 更新 B → 启动 B”连续入队到同一条流中。

---

## 4. 零 CPU 往返动态控制流：条件节点 vs 设备端图启动

传统静态 CUDA 图最大的痛点是**无法表达数据依赖的条件分支与变长循环**。在引入条件节点与设备端图启动之前，每次循环迭代（例如共轭梯度法 CG 判断残差 $\|r_k\|_2 < \epsilon$、或大模型投机解码 Speculative Decoding 验证草稿 Token 接受数）都必须走完以下昂贵路径：

$$\text{GPU 写标志位} \xrightarrow{\text{PCIe D2H}} \text{CPU 同步阻塞} \xrightarrow{\text{OS 唤醒 + 分支判断}} \text{CPU 重新 Launch 下一轮 Graph}$$

单次 PCIe 往返 + 同步唤醒延迟高达 **$15\text{–}50\,\mu\text{s}$**，彻底抵消了 CUDA Graph 省下的启动时间。CUDA 12.x 通过**条件图节点（Conditional Graph Nodes）**与**设备端图启动（Device Graph Launch）**两套互补机制，将控制流判断完全下沉至 GPU 硬件前端。

### 4.1 条件图节点（`IF` / `WHILE` / `SWITCH`）工作原理

条件节点通过设备端句柄 `cudaGraphConditionalHandle` 持有条件状态。上游或体图内部核函数调用设备内联函数 `cudaGraphSetConditional(handle, value)` 将结果写入 GPU 可见的条件槽；当依赖满足时，**GPU 命令处理器直接读取该槽位并决定是否跳转执行内嵌体图，全程零 CPU 介入**：

![图 27：条件 IF 节点结构，节点 B 根据条件句柄是否非零决定执行 if 体图（及可选 else 体图）](/assets/images/conditional-if-node.png)

![图 28：条件 WHILE 节点结构，节点 B 在入口与每次体图结束后由 GPU 硬件前端求值，实现零 CPU 往返循环](/assets/images/conditional-while-node.png)

![图 29：条件 SWITCH 节点结构，节点 B 根据条件句柄的 0-based 整数值多路路由至对应分支体图](/assets/images/conditional-switch-node.png)

#### 工程细节与关键约束：
1. **默认值重置（`cudaGraphCondAssignDefault`）**：对于 `WHILE` 循环，强烈建议在 `cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault)` 中指定默认值 `1`。这样每次图重新启动时，硬件会自动复位条件为 `1`，既省去了一个专用的上游初始化核函数，也杜绝了跨启动残留未定义状态导致的死循环或跳过循环 Bug。
2. **体图填充方式**：不仅支持显式 `cudaGraphAddNode`，更支持通过 `cudaStreamBeginCaptureToGraph(stream, bodyGraph, ...)` 直接用流捕获填充 `IF`/`WHILE`/`SWITCH` 体图，无缝兼容 cuBLAS/FlashAttention 等库调用！
3. **体图节点限制**：所有节点必须在同一块 GPU 上；仅允许 Kernel、Empty、Memcpy、Memset、Child Graph 以及**嵌套的 Conditional Node**；体图内核函数禁止使用 CDP 或 Device Graph Launch，允许在非 MPS 下使用 Cooperative Launch；Memcpy/Memset 仅限设备内存或锁页设备映射主机内存（禁止 CUDA Array）。

### 4.2 设备端图启动（Device-Side Graph Launch）与执行环境模型

当控制流需要**非结构化的动态调度**（例如一个 GPU 任务调度器根据队列动态派发不同的预处理/计算子图，或实现流水线式自循环）时，可以使用**设备端图启动**。其前置条件是：目标图必须使用 `cudaGraphInstantiateFlagDeviceLaunch` 实例化，且**必须先上传到设备（`cudaGraphUpload`、带 `cudaGraphInstantiateFlagUpload` 的实例化、或首次主机启动隐式上传）**。

设备端核函数通过与主机端完全同名的 `cudaGraphLaunch(graphExec, namedStream)` 发起启动（**注意**：因为它是按线程生效的，务必用 `if (threadIdx.x == 0 && blockIdx.x == 0)` 保护单线程发起！），并只能传入三种**具名流（Named Streams）**：

#### 模式一：即发即弃启动（`cudaStreamGraphFireAndForget`）与层级执行环境

父图核函数立即异步派发子设备图并发运行（单次父图执行上限 **120** 次）。核心抽象是**执行环境（Execution Environment）**：父图的执行环境完整包裹父图自身工作及其所有即发即弃子环境；顶层主机流则提供**流环境（Stream Environment）**，只有整棵环境树彻底完工，主机流上的后续下游操作才会放行：

![图 34：即发即弃启动，发起图核函数立即提交子设备图并行执行](/assets/images/fire-and-forget-simple.png)

![图 35：执行环境封装示意图，父图环境包含自身与子图环境，两者全部结束才算父图完成](/assets/images/fire-and-forget-environments.png)

![图 36：多级嵌套的即发即弃执行环境树](/assets/images/fire-and-forget-nested-environments.png)

![图 37：主机流环境作为根节点封装整个设备端图执行树，保证主机流外部依赖语义不被破坏](/assets/images/device-graph-stream-environment.png)

#### 模式二：尾部启动（`cudaStreamGraphTailLaunch`）与尾部自启动（Tail Self-Launch）

设备端无法调用 `cudaDeviceSynchronize()` 等待子图结束。为了表达严格的**串行依赖**，CUDA 提供尾部启动：目标图等待当前图的**整个执行环境（含自身与全部 Fire-and-Forget 子图）彻底完成**后，取代当前环境成为父环境的新子环境并开始执行（单图上限 **255** 个待执行尾部启动）：

![图 38：简单尾部启动，目标设备图严格等待当前图及其全部子环境完成后才接续运行](/assets/images/tail-launch-simple.png)

尾部启动的排队顺序遵循**“同图 FIFO + 嵌套尾部深度优先插队（Prepend）”**原则——这与函数调用栈中的尾调用展开完全一致：

![图 39：单张图连续入队多个尾部启动时，严格按入队先后顺序（FIFO）逐一串行执行](/assets/images/tail-launch-ordering-simple.png)

![图 40：多图嵌套尾部启动排序：若尾部图 A 运行期间又入队了尾部图 X、Y，则 X、Y 会优先于早先排队的尾部图 B 执行](/assets/images/tail-launch-ordering-complex.png)

结合 `cudaGetCurrentGraphExec()`，设备图可以将**自身**作为尾部启动入队（同一时刻最多 1 个待执行自启动），从而以零主机干预构造任意步数的设备端循环。

#### 模式三：兄弟启动（`cudaStreamGraphFireAndForgetAsSibling`）

兄弟启动将目标图直接挂载到**发起图的父环境**而非发起图自身环境中：

![图 41：兄弟启动示意图，目标设备图与发起图平级挂载在父环境下，因此不会阻塞发起图的尾部启动](/assets/images/sibling-launch-simple.png)

**核心工程意义**：假设图 A 既要异步触发一个耗时很长的后处理/日志导出图 S，又要尽快接续执行下一轮计算尾部图 T。若用普通 Fire-and-Forget 启动 S，则 T 必须等 S 跑完才能开始；改用 **Sibling Launch** 启动 S 后，S 脱离了 A 的执行环境，**不会阻塞（gate）A 的尾部启动 T**，而主机流环境仍然会等待 S 和 T 全部结束后才宣告完成！

### 4.3 深度对比：Conditional Nodes vs Device-Side Graph Launch（以投机解码为例）

| 维度 | 条件图节点（`IF` / `WHILE` / `SWITCH`） | 设备端图启动（`FireAndForget` / `TailLaunch` / `Sibling`） |
| --- | --- | --- |
| **控制流模型** | 结构化控制流（块级分支、多路选择、条件循环） | 非结构化动态派发、异步并发派生、尾调用链与自循环 |
| **并发重入限制** | 随父图生命周期自然管理 | 同一 `cudaGraphExec_t` **严禁设备端并发启动两次**（返回 `cudaErrorInvalidValue`），**严禁主机与设备同时启动**（UB） |
| **更新流程** | 支持主机端整图/单节点更新 | 仅限主机端更新，且**更新后必须重新 `cudaGraphUpload()`**；更新期间设备端启动为 UB |
| **设备端延迟** | **最低**（纯硬件前端直接求值跳转，无额外线程发起与队列管理开销） | 极低（需核函数单线程调用 `cudaGraphLaunch` 写入设备端队列） |
| **投机解码 / 迭代求解器最佳实践** | **首选 `WHILE` + `IF`**：将“Draft 模型连续生成 $K$ 个草稿 Token”封装为 `WHILE` 节点，或将“Draft → Target Verify → 接受/提前终止判定”全部合入单张图；遇到 EOS 或达到最大步数直接由 Verify 核函数调用 `cudaGraphSetConditional(handle, 0)` 跳出循环，全程零 CPU 同步 | 当每轮迭代结束后还需要异步派生与下一轮**并行重叠**的后台任务（如 Sibling Launch 异步 KV-Cache 压缩/回写或动态调度完全异构的专家子图）时，使用 `TailLaunch` + `Sibling` 组合 |

---

## 5. 图内存节点、虚拟别名复用与用户对象生命周期

### 5.1 GPU 序生命周期与图内/跨图两级内存复用

图内存节点（`cudaGraphNodeTypeMemAlloc` / `cudaGraphNodeTypeMemFree`，或通过流捕获 `cudaMallocAsync` / `cudaFreeAsync` 生成）彻底解耦了**虚拟地址固定性**与**物理显存按需映射**：

- **虚拟地址在节点创建时即永久固定**：图中所有核函数直接硬编码该 `dptr`，即便反复启动、底层物理页切换，也**无需任何图更新**。
- **合法访问区间由依赖边严格界定（GPU 序）**：如下图所示，只有严格位于 `allocNode` 下游且位于 `freeNode` 上游的节点（**a**、**b**、**c**）才能安全访问该分配；未依赖 `allocNode` 的 **e** 与未在 `freeNode` 之前的 **d** 均属于非法越界访问（即使图内核函数内部自己写了全局内存自旋锁也不合法，因为虚拟别名下的物理页重映射依赖显式图边/事件序！）：

![图 30：图内存节点合法访问区间示意图，只有处于 alloc 与 free 依赖路径之间的节点 a、b、c 可安全访问该显存](/assets/images/kernel-nodes.png)

CUDA 对图内存节点实施两级自动复用优化：

1. **图内虚拟地址复用**：同一张图内，若分配节点 2 依赖释放节点 1（生命周期不相交），驱动直接把节点 1 释放的同一段虚拟地址复用给节点 2（图 31）；反之，若新分配节点与未释放区间并发（不依赖释放节点 2），则必须分配全新虚拟地址（图 32）：

![图 31：图内地址复用——分配节点 2 依赖释放节点 1，因此可直接复用原虚拟与物理地址](/assets/images/new-alloc-node.png)

![图 32：并发分配隔离——新分配节点不依赖释放节点 2 且地址 1 已被占用，必须分配独立新地址](/assets/images/adding-new-alloc-nodes.png)

2. **跨图物理显存共享（Virtual Aliasing）**：多张图顺序启动到**同一条流**且各自释放内部内存时，它们在时间上绝不重叠。CUDA 保留各图自己固定的虚拟地址，但在底层 GPU 页表中将它们**虚拟别名映射到同一块物理显存页**（图 33）：

![图 33：同一流中顺序启动的多张图，各自保持固定虚拟地址并通过页表虚拟别名共享同一物理显存](/assets/images/sequentially-launched-graphs.png)

### 5.2 内存节点性能陷阱与工程最佳实践

- **严禁频繁跨流切换启动同一张含内存节点的图**：图在首次启动（或 `cudaGraphUpload(graphExec, stream)`）时完成物理页映射并与目标流绑定。如果下次将其启动到**另一条不同流**，由于两流可能并发，驱动被迫通过昂贵的 OS 页表调用执行**物理内存重映射（Remapping）**，甚至插入隐式同步，彻底毁掉低延迟优势。
- **单生产者—多消费者模式善用 `cudaGraphInstantiateFlagAutoFreeOnLaunch`**：当生产者图分配的张量被动态数量的消费者图读取、无法固定由某个消费者释放时，启用该标志可让生产者每次重新启动时自动异步释放上一轮遗留的未释放分配（但程序退出销毁图前仍必须显式 `cudaFreeAsync`，因为销毁图不会自动释放存活分配！）。
- **显存水位监控与归还操作系统**：销毁含内存节点的图不会立即把物理显存归还 OS，而是留在驱动专属的图内存池中（独立于 `cudaMemPoolTrimTo` 管理的流内存池）。多进程共享 GPU 或 OOM 边缘时，需使用 `cudaDeviceGetGraphMemAttribute()` 监控 `cudaGraphMemAttrReservedMemCurrent` 与 `cudaGraphMemAttrUsedMemCurrent`，并按需调用 `cudaDeviceGraphMemTrim()` 显式裁剪归还物理页。
- **CUDA 12.9 子图内存节点所有权转移**：设置 `childNodeParams.graph.ownership = cudaGraphChildGraphOwnershipMove` 后，允许独立构造包含 `MemAlloc`/`MemFree` 的子图并将其所有权移交父图，实现更干净的模块封装。
- **对等访问（Peer Access）快照语义**：流捕获 `cudaMallocFromPoolAsync` 时，分配节点会冻结**捕获当下**内存池的 Peer Access 配置，后续修改内存池权限不会追溯影响已捕获的图。

### 5.3 CUDA 用户对象（`cudaUserObject_t`）解决异步库资源管理难题

第三方 C++ 库在普通流模式下常依赖“每次调用动态 `new Resource` + `cudaLaunchHostFunc` 异步 `delete`”或“基于事件的临时资源池”。这些模式在 CUDA Graph 下全部失效：要么引入非固定指针，要么在重复重放图时触发二次 `delete`（Double-Free）！

**CUDA User Objects** 提供了类似内核级 `std::shared_ptr` 的解决方案：
- 将 C++ 对象指针与析构回调绑定为引用计数对象 `cudaUserObject_t`。
- 通过 `cudaGraphRetainUserObject(graph, cuObject, 1, cudaGraphUserObjectMove)` 将所有权移交给图；克隆图、实例化 `cudaGraphExec_t`、整图更新都会自动增减引用计数。
- 即使在异步执行尚未完成时调用 `cudaGraphExecDestroy(graphExec)`，CUDA 也会自动延迟释放引用，直至在途 GPU 执行彻底完毕才在后台异步触发析构回调。
- **致命禁区**：与 `cudaLaunchHostFunc` 一样，**严禁在 User Object 的析构回调中调用任何 CUDA API**，否则极易阻塞 CUDA 内部共享回调线程引发全局死锁。

---

## 6. 深度推导与自测思考题

{% details 思考题 1：定量计算 LLM Decode 的 CPU Launch-Bound 气泡与分桶 CUDA Graph 收益 %}
**问题**：某 70B 模型在 8×H100 上采用 TP=8 运行 Decode，单步 Decode 包含 $N = 900$ 个核函数（含 160 次 AllReduce）。在 Batch Size $B = 4$ 时，平均每个核函数的 GPU 实际执行时间为 $T_{\text{gpu}} = 6\,\mu\text{s}$，PyTorch Eager 模式单次主机端启动开销为 $T_{\text{cpu}} = 18\,\mu\text{s}$。
1. 在普通 CUDA Stream（Eager）模式下，单步 Decode 的端到端时间（ITL/TPOT）与 GPU 有效利用率分别是多少？
2. 改用分桶 CUDA Graph（启动开销 $T_{\text{graph\_launch}} = 5\,\mu\text{s}$，图内节点硬件切换间隔 $T_{\text{node\_gap}} = 0.8\,\mu\text{s}$）后，单步延迟变为多少？加速比是多少？
3. 若当前实际 Batch Size $B_{\text{actual}} = 9$，而预捕获的分桶集合为 $\{1, 2, 4, 8, 16, 32\}$，对齐到桶 $B_{\text{bucket}} = 16$ 会带来显著的计算延迟膨胀吗？请从 Roofline 模型解释原因。

**参考解析**：
1. **Eager Stream 模式**：
   由于 $T_{\text{cpu}} = 18\,\mu\text{s} > T_{\text{gpu}} = 6\,\mu\text{s}$，系统完全处于 CPU Launch-Bound 状态。主机端总派发耗时为：
   $$T_{\text{eager}} \approx N \cdot T_{\text{cpu}} + T_{\text{gpu}} = 900 \times 18\,\mu\text{s} + 6\,\mu\text{s} = 16.206\,\text{ms}$$
   其中 GPU 实际干活的时间仅为 $900 \times 6\,\mu\text{s} = 5.4\,\text{ms}$，因此 GPU 有效利用率仅为：
   $$\eta_{\text{GPU}} = \frac{5.4}{16.206} \approx 33.3\%$$
   高达 **66.7%** 的时间花在了等待 CPU 派发的气泡上！
2. **CUDA Graph 模式**：
   整张图只需单次启动与 899 次片上硬件节点切换：
   $$T_{\text{graph}} = T_{\text{graph\_launch}} + N \cdot T_{\text{gpu}} + (N - 1) \cdot T_{\text{node\_gap}} = 5 + 5400 + 899 \times 0.8 \approx 6.124\,\text{ms}$$
   端到端加速比达到：
   $$\text{Speedup} = \frac{16.206}{6.124} \approx \mathbf{2.65\times}$$
   GPU 有效利用率跃升至 $5.4 / 6.124 \approx 88.2\%$。
3. **Padding 到 $B=16$ 的 Roofline 影响分析**：
   在 H100 上，FP16 Tensor Core 峰值算力约 $989\,\text{TFLOPS}$，HBM3 带宽约 $3.35\,\text{TB/s}$，算力/带宽脊点（Ridge Point）为：
   $$I_{\text{ridge}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\,\text{FLOP/Byte}$$
   对于 Decode 阶段的线性层 GEMM（权重 FP16，每参数 2 字节），Batch Size 为 $B$ 时的算术强度约为 $I(B) \approx B\,\text{FLOP/Byte}$。无论 $B=9$ 还是 $B=16$，均远低于 $I_{\text{ridge}} \approx 295$，**执行时间完全由读取静态权重矩阵的 HBM 带宽决定，几乎不随 $B$ 线性增长**（多出的 7 个 Padding 槽位几乎免费搭乘同一批权重访存完成矩阵乘，仅 KV-Cache 访问略有增加且可通过元数据 Mask 跳过无效 Token 的 Attention 计算）。因此，分桶 Padding 的代价极微，远小于省下的 $10\,\text{ms}$ CPU 气泡！
{% enddetails %}

{% details 思考题 2：诊断 cudaGraphExecUpdate() 失败与选择最优参数更新方案 %}
**问题**：某高性能计算流水线使用流捕获构建了一张包含 400 个核函数节点的图。每次迭代仅需更新第 1 个核函数的输入缓冲区指针 `float *d_in` 和第 400 个核函数的输出指针 `float *d_out`，且图内部包含两个独立分支流（`streamA` 跑分支 1，`streamB` 跑分支 2，均作为汇节点未重新汇合到同一个额外节点，而是通过 `cudaStreamWaitEvent` 在 `originStream` 汇合结束）。工程师采用如下逻辑：
- 偶数轮先在 `streamA` 发射分支 1，再在 `streamB` 发射分支 2；
- 奇数轮先在 `streamB` 发射分支 2，再在 `streamA` 发射分支 1。
结果每次奇数轮调用 `cudaGraphExecUpdate()` 都返回 `cudaGraphExecUpdateErrorTopologyChanged`，触发长达 $3\,\text{ms}$ 的重新实例化。请问：
1. 为什么从 DAG 数学结构上看完全等价的两张图会导致 `cudaGraphExecUpdate()` 失败？
2. 针对该场景（400 个节点仅变动 2 个节点指针），给出性能最优的改造方案，并对比改造前后的主机端更新开销。

**参考解析**：
1. **失败根因**：`cudaGraphExecUpdate()` 不执行图同构搜索，而是依赖 **API 调用顺序实现确定性节点配对**。奇数轮调换了分支 1 与分支 2 的发射顺序，同时改变了 `originStream` 等待两个分支事件（`cudaStreamWaitEvent`）的顺序以及汇节点的形成顺序，违反了 4.2.3.1 节的确定性配对规则，因此驱动判定拓扑不匹配。
2. **最优改造方案**：
   - **第一步（彻底跳过整图重建与拓扑校验）**：在首次流捕获完成后，无需每轮重新捕获构建新 `cudaGraph_t`！直接通过 `cudaStreamGetCaptureInfo()`（或在捕获结束后通过 `cudaGraphGetNodes()` / 拓扑遍历）保存第 1 个和第 400 个节点的句柄 `nodeFirst` 和 `nodeLast`。
   - **第二步（使用单节点原地参数更新）**：每轮迭代直接调用两次 `cudaGraphExecKernelNodeSetParams(graphExec, nodeFirst, &paramsFirst)` 和 `cudaGraphExecKernelNodeSetParams(graphExec, nodeLast, &paramsLast)`，随后直接 `cudaGraphLaunch(graphExec, stream)`。
   - **收益对比**：原来每轮都需要“400 个节点的流捕获 + $O(400)$ 整图比对（失败时还退化为 $3\,\text{ms}$ 重实例化）”；改造后每轮仅需两次单节点 QMD 修补（总计约 **$4\text{–}10\,\mu\text{s}$**），降低 2 个数量级以上的主机更新延迟，且完全规避了拓扑配对敏感性问题。
{% enddetails %}

{% details 思考题 3：追踪复杂尾部启动顺序与零 CPU 往返投机解码图架构设计 %}
**问题**：
1. 假设主机端启动了设备图 `G0`。`G0` 在运行期间依次执行了：
   - `cudaGraphLaunch(G_sib, cudaStreamGraphFireAndForgetAsSibling)`
   - `cudaGraphLaunch(G_child, cudaStreamGraphFireAndForget)`
   - `cudaGraphLaunch(G_tail1, cudaStreamGraphTailLaunch)`
   - `cudaGraphLaunch(G_tail2, cudaStreamGraphTailLaunch)`
   并且当 `G_tail1` 运行时，它又执行了 `cudaGraphLaunch(G_tail1_sub, cudaStreamGraphTailLaunch)`。请精确写出各图之间的**先后执行与并发关系**，以及主机流何时认为本次提交彻底完成。
2. 如果要实现一个零 CPU 往返的 **Speculative Decoding（投机解码）循环**：每轮先让 Draft 模型连续自回归生成 $K=4$ 个草稿 Token，再由 Target 模型单次前向验证并更新接受长度与 KV-Cache，直到生成满 $M=32$ 个 Token 或遇到 `<EOS>` 才返回 CPU。请说明如何用 **嵌套 Conditional Nodes** 设计该图，并指出在条件句柄初始化上必须注意的一个关键细节。

**参考解析**：
1. **设备端执行环境与尾部启动时序追踪**：
   - `G_sib`（兄弟启动）直接挂载在**主机流环境**下，与 `G0` 并发运行，且**不会阻塞** `G_tail1`。
   - `G_child`（即发即弃）挂载在 **`G0` 的执行环境**下，与 `G0` 剩余节点并发运行，但 **`G_tail1` 必须等待 `G0` 和 `G_child` 两者全部完成**后才能启动。
   - `G_tail1` 启动并执行期间入队了 `G_tail1_sub`。根据尾部启动的深度优先插队规则，当 `G_tail1` 完成后，**`G_tail1_sub` 会优先于 `G_tail2` 执行**！
   - 只有当 `G_tail1_sub` 彻底完成后，`G_tail2` 才开始执行。
   - 串行主链为：`[G0 || G_child] ──▶ G_tail1 ──▶ G_tail1_sub ──▶ G_tail2`，而 `G_sib` 与整条主链并发执行。
   - **主机流完成条件**：只有当顶层主机流环境内的所有子环境（即 `G_sib` **以及** 整条尾部链末尾的 `G_tail2`）全部执行完毕时，主机流上的后续操作或 `cudaStreamSynchronize()` 才会被放行。
2. **嵌套 Conditional Nodes 实现零 CPU 往返投机解码**：
   - **外层 `WHILE` 节点（`handle_outer`）**：创建时使用 `cudaGraphCondAssignDefault` 默认值设为 `1`，代表“尚未达到目标长度 $M$ 且未遇到 `<EOS>`”。
   - **外层体图内部包含三个串联阶段**：
     1. **内层 `WHILE` 节点（`handle_draft`）**：封装单步 Draft 模型前向 + 采样核函数；体图末尾核函数递减设备端计数器 `draft_steps_left`，归零时调用 `cudaGraphSetConditional(handle_draft, 0)` 退出内层循环。
     2. **Target Verify 核函数子图**：对 $K+1$ 个位置并行执行 Target 模型前向与 Rejection Sampling 校验，原地更新共享 KV-Cache 与已生成 Token 缓冲区。
     3. **终止判定核函数**：检查 `generated_tokens >= M || hit_eos`。若满足则调用 `cudaGraphSetConditional(handle_outer, 0)` 终止外层循环；若未满足，则**重置 `draft_steps_left = K` 并显式调用 `cudaGraphSetConditional(handle_draft, 1)`**！
   - **关键易错细节**：`cudaGraphCondAssignDefault` 只在**顶层图每次由主机启动时**重置一次，**不会**在外层 `WHILE` 的每一轮迭代中自动重置内层 `handle_draft`！因此必须在每次进入内层 `WHILE` 之前（例如在 Target Verify 结束后的判定核函数中）由设备代码显式将 `handle_draft` 重新设为 `1`，否则从外层第 2 轮起内层 Draft 循环将直接被跳过！
{% enddetails %}
