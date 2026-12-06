本节列出了所有 CUDA 环境变量及其有效取值、默认值与运行时行为说明。与多进程服务（Multi-Process Service，MPS）相关的环境变量请参见《GPU Deployment and Management Guide》（GPU 部署与管理指南）。

## 5.2.1 设备枚举与属性（Device Enumeration and Properties）

### 5.2.1.1 `CUDA_VISIBLE_DEVICES`

该环境变量用于控制哪些 GPU 设备对 CUDA 应用程序可见，以及它们的枚举顺序。

- 如果未设置该变量，所有 GPU 设备均可见。
- 如果将该变量设置为空字符串，则没有任何 GPU 设备可见。

**可选值（Possible Values）**：以逗号分隔的 GPU 标识符序列。

GPU 标识符可以通过以下形式提供：

- **整数索引（Integer indices）**：对应于系统中由 `nvidia-smi` 确定的 GPU 序号（ordinal number），从 `0` 开始编号。例如，设置 `CUDA_VISIBLE_DEVICES=2,1` 会使设备 `0` 不可见，并在枚举设备 `1` 之前先枚举设备 `2`。
  - 如果列表中遇到无效索引，则仅在该无效索引之前出现的设备可见。例如，设置 `CUDA_VISIBLE_DEVICES=0,2,-1,1` 时，设备 `0` 和设备 `2` 可见，而设备 `1` 因为位于无效索引 `-1` 之后，因此不可见。
- **GPU UUID 字符串（GPU UUID strings）**：应遵循 `nvidia-smi -L` 输出的相同格式，例如 `GPU-8932f937-d72c-4106-c12f-20bd9faed9f6`。为方便使用，支持缩写形式：只需从 GPU UUID 开头指定足够多的字符，使其能够在目标系统中唯一标识该 GPU 即可。例如，假设系统中没有其他 GPU 共享此前缀，则 `CUDA_VISIBLE_DEVICES=GPU-8932f937` 可作为上述 GPU UUID 的有效引用方式。
- **多实例 GPU（Multi-Instance GPU，MIG）支持**：格式为 `MIG-<GPU-UUID>/<GPU instance ID>/<compute instance ID>`，例如 `MIG-GPU-8932f937-d72c-4106-c12f-20bd9faed9f6/1/2`。目前仅支持枚举单个 MIG 实例。

`cudaGetDeviceCount()` API 返回的设备数量仅包含可见设备，因此使用整数设备标识符的 CUDA API 仅支持范围在 `[0, visible device count - 1]` 内的设备序号。GPU 设备的枚举顺序决定了对应的序号值。例如，当设置 `CUDA_VISIBLE_DEVICES=2,1` 时，调用 `cudaSetDevice(0)` 会将物理设备 `2` 设为当前设备，因为它在枚举中排在第一位并被分配了序号 `0`；随后调用 `cudaGetDevice(&device_ordinal)` 同样会将 `device_ordinal` 设为 `0`（对应物理设备 `2`）。

**示例（Examples）**：

```bash
nvidia-smi -L # 获取 GPU UUID 列表
CUDA_VISIBLE_DEVICES=0,1
CUDA_VISIBLE_DEVICES=GPU-8932f937-d72c-4106-c12f-20bd9faed9f6
CUDA_VISIBLE_DEVICES=MIG-GPU-8932f937-d72c-4106-c12f-20bd9faed9f6/1/2
```

### 5.2.1.2 `CUDA_DEVICE_ORDER`

该环境变量用于控制 CUDA 枚举可用设备的顺序。

**可选值（Possible Values）**：

- `FASTEST_FIRST`：基于简单的启发式规则，将可用设备按性能从最快到最慢的顺序枚举（默认值）。
- `PCI_BUS_ID`：按 PCI 总线 ID（PCI bus ID）升序枚举可用设备。可通过 `nvidia-smi --query-gpu=name,pci.bus_id` 获取各设备的 PCI 总线 ID。

**示例（Examples）**：

```bash
CUDA_DEVICE_ORDER=FASTEST_FIRST
CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=name,pci.bus_id # 获取 PCI 总线 ID 列表
```

### 5.2.1.3 `CUDA_MANAGED_FORCE_DEVICE_ALLOC`

该环境变量用于改变多 GPU 系统中统一内存（Unified Memory）的物理存储方式。

**可选值（Possible Values）**：数值类型，取零或非零值。

- **非零值（Non-zero value）**：强制驱动程序使用设备显存（device memory）作为物理存储。进程中所有支持托管内存（managed memory）且被使用的设备必须具备点对点（peer-to-peer，P2P）访问兼容性；否则将返回 `cudaErrorInvalidDevice`。
- `0`：默认行为。

**示例（Examples）**：

```bash
CUDA_MANAGED_FORCE_DEVICE_ALLOC=0
CUDA_MANAGED_FORCE_DEVICE_ALLOC=1 # 强制使用设备显存
```

## 5.2.2 即时编译（JIT Compilation）

### 5.2.2.1 `CUDA_CACHE_DISABLE`

该环境变量用于控制磁盘上的即时编译（Just-In-Time，JIT）缓存行为。禁用 JIT 缓存后，除非二进制文件中已包含适用于当前运行架构的 CUBIN 代码，否则每次执行 CUDA 应用程序时都会强制执行从 PTX 到 CUBIN 的编译。该缓存同时也用于存储已完成最终化（finalized）的 CUBIN，因此设置该环境变量也会在必要时强制重新执行 CUBIN 最终化（finalization）。

禁用 JIT 缓存会增加应用程序初次执行时的加载时间，但有助于减少应用程序占用的磁盘空间，并便于诊断不同驱动版本或编译标志之间的行为差异。

**可选值（Possible Values）**：

- `1`：禁用 PTX JIT 编译缓存以及二进制最终化（binary finalization）缓存。
- `0`：启用 PTX JIT 缓存（默认值）。

**示例（Examples）**：

```bash
CUDA_CACHE_DISABLE=1 # 禁用缓存
CUDA_CACHE_DISABLE=0 # 启用缓存
```

### 5.2.2.2 `CUDA_CACHE_PATH`

该环境变量用于指定即时编译（JIT）缓存的目录路径。该缓存同时也用于存储已完成最终化的 CUBIN。

**可选值（Possible Values）**：缓存目录的绝对路径（需具备相应的访问权限）。默认值如下：

- 在 Windows 平台上为 `%APPDATA%\NVIDIA\ComputeCache`
- 在 Linux 平台上为 `~/.nv/ComputeCache`

**示例（Example）**：

```bash
CUDA_CACHE_PATH=~/tmp
```

### 5.2.2.3 `CUDA_CACHE_MAXSIZE`

该环境变量用于指定即时编译（JIT）缓存的最大容量（单位：字节）。体积超过此上限的二进制文件将不会被缓存。当空间不足时，较旧的二进制文件会被从缓存中逐出，以便为新文件腾出空间。该缓存同时也用于存储已完成最终化的 CUBIN。

**可选值（Possible Values）**：字节数（Number of bytes）。默认值如下：

- 在桌面端/服务器端平台上为 `1073741824`（1 GiB）
- 在嵌入式平台上为 `268435456`（256 MiB）

允许配置的最大容量上限为 `4294967296`（4 GiB）。

**示例（Example）**：

```bash
CUDA_CACHE_MAXSIZE=268435456 # 256 MiB
```

### 5.2.2.4 `CUDA_FORCE_PTX_JIT` 与 `CUDA_FORCE_JIT`

这两个环境变量用于指示 CUDA 驱动程序忽略应用程序中嵌入的所有 CUBIN，改为对嵌入的 PTX 代码执行即时编译（JIT）。

强制执行 JIT 编译会增加应用程序初次执行时的加载时间，但可用于验证应用程序中确实嵌入了 PTX 代码，且其 JIT 编译流程能够正常工作，从而确保面向未来 GPU 架构的前向兼容性（forward compatibility）。

当两者同时设置时，`CUDA_FORCE_PTX_JIT` 会覆盖 `CUDA_FORCE_JIT`。

**可选值（Possible Values）**：

- `1`：强制执行 PTX JIT 编译。
- `0`：默认行为。

**示例（Example）**：

```bash
CUDA_FORCE_PTX_JIT=1
```

### 5.2.2.5 `CUDA_DISABLE_PTX_JIT` 与 `CUDA_DISABLE_JIT`

这两个环境变量用于禁用嵌入 PTX 代码的即时编译（JIT），仅使用应用程序中嵌入的兼容 CUBIN。

如果某个核函数（kernel）没有嵌入二进制代码，或者其嵌入的二进制代码是为不兼容的架构编译的，则该核函数将加载失败。这两个环境变量可用于验证应用程序是否为每一个核函数都生成了兼容的 CUBIN 代码。更多细节请参见《Binary Compatibility》（二进制兼容性）一节。

当两者同时设置时，`CUDA_DISABLE_PTX_JIT` 会覆盖 `CUDA_DISABLE_JIT`。

**可选值（Possible Values）**：

- `1`：禁用 PTX JIT 编译。
- `0`：默认行为。

**示例（Example）**：

```bash
CUDA_DISABLE_PTX_JIT=1
```

### 5.2.2.6 `CUDA_FORCE_PRELOAD_LIBRARIES`

该环境变量用于控制 NVVM 与即时编译（JIT）所需动态库的预加载行为。

**可选值（Possible Values）**：

- `1`：强制驱动程序在初始化阶段预加载 NVVM 与即时编译（JIT）所需的库。这会增加内存占用以及 CUDA 驱动初始化所需的时间。在涉及多线程的特定场景下，设置该环境变量是避免某些死锁（deadlock）情况所必需的。
- `0`：默认行为。

**示例（Example）**：

```bash
CUDA_FORCE_PRELOAD_LIBRARIES=1
```

## 5.2.3 执行控制（Execution）

### 5.2.3.1 `CUDA_LAUNCH_BLOCKING`

该环境变量用于指定禁用还是启用核函数的异步启动（asynchronous kernel launches）。

禁用异步执行会导致程序运行速度变慢，但非常适用于调试。从 CPU 视角来看，它会强制 GPU 任务以同步方式运行，从而使 CUDA API 错误能够在触发该错误的精确 API 调用处立即暴露，而不是在后续执行过程中才被延迟报告。同步执行对于调试定位极为有用。

**可选值（Possible Values）**：

- `1`：禁用异步执行。
- `0`：异步执行（默认值）。

**示例（Example）**：

```bash
CUDA_LAUNCH_BLOCKING=1
```

### 5.2.3.2 `CUDA_DEVICE_MAX_CONNECTIONS`

该环境变量用于控制并发计算引擎和拷贝引擎连接（即硬件工作队列，work queues）的数量，并将两者同时设置为指定值。如果来自不同 CUDA 流（CUDA streams）的相互独立的 GPU 任务（即核函数或拷贝操作）被映射到同一个硬件工作队列中，就会产生**伪依赖（false dependency）**，由于它们复用了相同的底层队列资源，进而可能导致原本独立的 GPU 工作被串行化执行。为降低此类伪依赖发生的概率，建议通过该环境变量将工作队列数量设置为**大于或等于每个上下文（context）中活跃 CUDA 流的数量**。

除非通过 `CUDA_DEVICE_MAX_COPY_CONNECTIONS` 环境变量显式指定，否则设置该环境变量也会同时修改拷贝连接（copy connections）的数量。

**可选值（Possible Values）**：`1` 到 `32` 个连接，默认值为 `8`（假设未启用 MPS）。

**示例（Example）**：

```bash
CUDA_DEVICE_MAX_CONNECTIONS=16
```

### 5.2.3.3 `CUDA_DEVICE_MAX_COPY_CONNECTIONS`

该环境变量用于控制参与拷贝操作的并发拷贝连接（工作队列）数量。它仅对计算能力（compute capability）`8.0` 及以上的设备生效。

如果同时设置了 `CUDA_DEVICE_MAX_CONNECTIONS` 和 `CUDA_DEVICE_MAX_COPY_CONNECTIONS`，则 `CUDA_DEVICE_MAX_COPY_CONNECTIONS` 会覆盖前者所设定的拷贝连接数。

**可选值（Possible Values）**：`1` 到 `32` 个连接，默认值为 `8`（假设未启用 MPS）。

**示例（Example）**：

```bash
CUDA_DEVICE_MAX_COPY_CONNECTIONS=16
```

### 5.2.3.4 `CUDA_SCALE_LAUNCH_QUEUES`

该环境变量用于指定任务启动队列（命令缓冲区，command buffer）大小的缩放因子，即单个设备上能够排队的待执行核函数或主机/设备拷贝操作的总容量。

**可选值（Possible Values）**：`0.25x`、`0.5x`、`2x`、`4x`

- 除 `0.25x`、`0.5x`、`2x`、`4x` 之外的任何其他值都会被解释为 `1x`。

**示例（Example）**：

```bash
CUDA_SCALE_LAUNCH_QUEUES=2x
```

### 5.2.3.5 `CUDA_GRAPHS_USE_NODE_PRIORITY`

该环境变量用于控制 CUDA 图（CUDA Graph）的执行优先级是采用图内各节点自身的优先级，还是继承其启动所在 CUDA 流的优先级。

`CUDA_GRAPHS_USE_NODE_PRIORITY` 会覆盖图实例化时指定的 `cudaGraphInstantiateFlagUseNodePriority` 标志位。

**可选值（Possible Values）**：

- `0`：继承图被启动到的 CUDA 流的优先级（默认值）。
- `1`：遵循每个节点的启动优先级（per-node launch priorities）。CUDA 运行时会将节点级优先级作为调度提示（scheduling hint），用于调度处于就绪状态（ready-to-run）的图节点。

**示例（Example）**：

```bash
CUDA_GRAPHS_USE_NODE_PRIORITY=1
```

### 5.2.3.6 `CUDA_DEVICE_WAITS_ON_EXCEPTION`

该环境变量用于控制发生异常（错误）时 CUDA 应用程序的行为。

启用该选项后，一旦发生设备端异常（device-side exception），CUDA 应用程序将暂停并等待，以便调试器（如 `cuda-gdb`）能够在进程退出或继续执行之前附加（attach）到进程，检查实时的 GPU 硬件状态。

**可选值（Possible Values）**：

- `0`：默认行为。
- `1`：当发生设备端异常时挂起等待。

**示例（Example）**：

```bash
CUDA_DEVICE_WAITS_ON_EXCEPTION=1
```

### 5.2.3.7 `CUDA_DEVICE_DEFAULT_PERSISTING_L2_CACHE_PERCENTAGE_LIMIT`

该环境变量用于控制 GPU L2 缓存中默认为持久化访问（persisting accesses）预留的“留出（set-aside）”区域比例，以 L2 缓存总容量的百分比表示。

该变量适用于支持持久化 L2 缓存的 GPU（具体而言是计算能力 `8.0` 及以上的设备）且配合 CUDA 多进程服务（MPS）使用的场景。必须在启动 CUDA MPS 控制守护进程之前（即运行 `nvidia-cuda-mps-control -d` 命令之前）设置此环境变量。

**可选值（Possible Values）**：`0` 到 `100` 之间的百分比值，默认值为 `0`。

**示例（Example）**：

```bash
CUDA_DEVICE_DEFAULT_PERSISTING_L2_CACHE_PERCENTAGE_LIMIT=25 # 25%
```

### 5.2.3.8 `CUDA_DISABLE_PERF_BOOST`

在 Linux 主机上，将该环境变量设为 `1` 可阻止驱动程序提升设备的性能状态（performance state），转而根据多种启发式策略隐式选择性能状态（pstate）。该选项可能有助于降低功耗，但在某些场景下，由于动态切换性能状态，可能会导致更高的执行延迟。

**示例（Example）**：

```bash
CUDA_DISABLE_PERF_BOOST=1 # 禁用性能提升（仅限 Linux）
CUDA_DISABLE_PERF_BOOST=0 # 默认行为
```

### 5.2.3.9 `CUDA_PREFER_SPINLOCKS_ON_HOST`

该环境变量向 CUDA 驱动程序与运行时提供一个提示，使其在某些内部主机侧同步路径上优先采用基于自旋（spin-based）的锁模式。在此模式下，内部锁可能会主动轮询（actively poll）等待锁变为可用，而不是阻塞并让出（yield）CPU。通过避免内核态切换（kernel transitions）与线程唤醒开销，该模式能够降低短时持有锁的同步延迟，从而在低至中度锁竞争场景下（例如多个主机线程竞争同一个 CUDA 对象或执行上下文时）提升快速路径（fast-path）性能。需要注意的是，自旋锁不提供由操作系统调度器辅助的公平性保证或优先级继承（priority inheritance）；在发生主机线程抢占（preemption）、CPU 线程超订（oversubscription）或混合工作负载的情况下，启用自旋锁可能会增加优先级反转（priority inversion）、线程饥饿（starvation）或系统响应能力下降的风险。

**可选值（Possible Values）**：

- `0`：默认行为。
- `1`：在内部同步路径上优先使用自旋锁。

**示例（Example）**：

```bash
CUDA_PREFER_SPINLOCKS_ON_HOST=1
```

### 5.2.3.10 `CUDA_NSIGHT_PERF_FORCE_DISABLE_CUDA_TRACING`

该环境变量通过阻止驱动程序在初始化期间打开与 `nvidia-nsight-perf` 守护进程的连接，强制禁止驱动内部的 Nsight Perf CUDA Provider 对 CUDA 程序进行追踪（tracing）。有关此特性及其对应守护进程的更多信息，请参阅《Nsight Perf Always-on AI profiling》文档。

**可选值（Possible Values）**：

- `0`：默认行为——在驱动初始化期间尝试打开与 `nvidia-nsight-perf` 守护进程的连接；如果该守护进程正在运行，则继续执行追踪初始化。
- `1`：在驱动初始化期间不尝试打开与 `nvidia-nsight-perf` 守护进程的连接。

**示例（Example）**：

```bash
CUDA_NSIGHT_PERF_FORCE_DISABLE_CUDA_TRACING=1
```

### 5.2.3.11 `CUDA_AUTO_BOOST` [[已弃用 / deprecated]]

该环境变量用于影响 GPU 时钟的“自动升频（auto boost）”行为，即动态时钟频率提升。它会覆盖 `nvidia-smi` 工具中的自动升频选项（即 `nvidia-smi --auto-boost-default=0`）。

> **注意（Note）**：该环境变量已弃用（deprecated）。强烈建议使用 `nvidia-smi --applications-clocks=<memory,graphics>` 或 NVML API 来替代 `CUDA_AUTO_BOOST` 环境变量。

## 5.2.4 模块加载（Module Loading）

### 5.2.4.1 `CUDA_MODULE_LOADING`

该环境变量用于控制 CUDA 运行时加载模块（modules）的方式，具体而言是控制其初始化设备代码（device code）的时机。

**可选值（Possible Values）**：

- `DEFAULT`：默认行为，等同于 `LAZY`。
- `LAZY`：延迟特定核函数的加载，直到通过 `cuModuleGetFunction()` 或 `cuKernelGetFunction()` API 调用提取 CUDA 函数句柄 `CUfunc` 时才执行加载。在此模式下，CUBIN 中的数据会在该 CUBIN 中第一个核函数被加载时，或第一个变量被访问时加载。
  - 驱动程序在首次调用某个核函数时加载所需代码，后续调用不会产生额外开销。这能够缩短程序启动时间并降低 GPU 显存占用。
- `EAGER`：在程序初始化阶段完整加载 CUDA 模块与核函数。当调用对应的 `cuModuleLoad*` 和 `cuLibraryLoad*` 驱动 API 时，会立即完整加载 CUBIN、FATBIN 或 PTX 文件中的所有核函数与数据。
  - 启动时间更长、GPU 显存占用更高，但核函数启动延迟具有可预测性（无首次调用加载抖动）。
  - 除非将 `CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION` 设为 `1`，否则即时模块加载（`EAGER`）也会同时禁用延迟函数最终化（Lazy Function Finalization，LFF）。

**示例（Examples）**：

```bash
CUDA_MODULE_LOADING=EAGER
CUDA_MODULE_LOADING=LAZY
```

### 5.2.4.2 `CUDA_MODULE_DATA_LOADING`

该环境变量用于控制 CUDA 运行时加载与模块关联的数据的方式。

这是对 `CUDA_MODULE_LOADING` 中以核函数为核心的加载设置的补充。该环境变量不影响核函数的 `LAZY` 或 `EAGER` 加载行为。如果未设置该环境变量，则模块数据的加载行为默认继承自 `CUDA_MODULE_LOADING`。

**可选值（Possible Values）**：

- `DEFAULT`：默认行为，等同于 `LAZY`。
- `LAZY`：将模块数据的加载推迟到需要 CUDA 函数句柄 `CUfunc` 时。在此模式下，CUBIN 中的数据会在该 CUBIN 中第一个核函数被加载时或第一个变量被访问时加载。
  - 延迟数据加载可能需要执行上下文同步（context synchronization），这可能会拖慢并发执行速度。
- `EAGER`：在调用对应的 `cuModuleLoad*` 和 `cuLibraryLoad*` API 时，立即完整加载 CUBIN、FATBIN 或 PTX 文件中的所有数据。

**示例（Example）**：

```bash
CUDA_MODULE_DATA_LOADING=EAGER
```

### 5.2.4.3 `CUDA_BINARY_LOADER_THREAD_COUNT`

用于设置加载设备二进制文件时所使用的 CPU 线程数。设置为 `0` 时，所使用的 CPU 线程数采用默认值 `1`。

并行最终化（Parallel finalization）仅在使用即时最终化（eager finalization）时可用。此设置不会影响延迟函数最终化（LFF）。

**可选值（Possible Values）**：

- 表示所用 CPU 线程数的整数。默认值为 `0`，即使用 `1` 个线程。

**示例（Example）**：

```bash
CUDA_BINARY_LOADER_THREAD_COUNT=4
```

### 5.2.4.4 `CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION`

该环境变量用于强制开启延迟函数最终化（Lazy Function Finalization，LFF）。LFF 默认处于启用状态。

**可选值（Possible Values）**：

- `0` 或未设置：使用默认的 LFF 行为。
- `1`：强制启用 LFF，即使在 `CUDA_MODULE_LOADING` 设为 `EAGER` 时也会启用。在 LFF 处于激活状态时，不会使用并行最终化（parallel finalization）。

将此变量设置为 `0` **不会**禁用 LFF。如需禁用 LFF，请将 `CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION` 设置为 `1`。

**示例（Example）**：

```bash
CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION=1
```

### 5.2.4.5 `CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION`

该环境变量用于禁用延迟函数最终化（Lazy Function Finalization，LFF），恢复为即时、整模块粒度的最终化（eager, whole-module finalization）。

**可选值（Possible Values）**：

- `0` 或未设置：使用默认的 LFF 行为。
- `1`：禁用 LFF。即时最终化可以使用多个 CPU 线程并行执行，并且其最终化结果有资格存入计算缓存（compute cache）。

**示例（Example）**：

```bash
CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION=1
```

### 5.2.4.6 `CUDA_DEVICE_DEFAULT_STACK_SIZE_MAX`

当该环境变量设为 `1` 时，驱动程序会在执行对应的 `cuModuleLoad*` 调用期间，根据该模块中所有函数的最大栈需求，预先分配最坏情况下的单线程栈内存（per-thread stack memory）。默认情况下，CUDA 驱动程序按需分配单线程栈内存：当某次核函数启动所需的栈空间超过当前已分配容量时，驱动程序会在执行该核函数之前动态扩展栈内存分配。

**可选值（Possible Values）**：

- `0` 或未设置：在核函数启动时按需扩展栈内存（默认值）。
- `1`：在模块加载阶段预先分配最大单线程栈内存。

**示例（Example）**：

```bash
CUDA_DEVICE_DEFAULT_STACK_SIZE_MAX=1
```

## 5.2.5 CUDA 错误日志管理（CUDA Error Log Management）

### 5.2.5.1 `CUDA_LOG_FILE`

该环境变量用于指定一个输出位置，当受支持的 CUDA API 调用返回错误时，系统将在错误发生时即时打印描述性的错误日志信息。

例如，如果尝试使用无效的网格/线程块配置启动核函数（如 `kernel<<<1, dim3(1,1,128)>>>(...)`），该核函数将启动失败，且 `cudaGetLastError()` 仅会返回一个宽泛的 `invalid configuration argument` 错误。若设置了 `CUDA_LOG_FILE` 环境变量，用户即可在日志中看到如下描述性错误信息：`[CUDA][E] Block Dimensions (1,1,128) include one or more values that exceed the device limit of (1024,1024,64)`，从而轻松定位出是线程块指定的 `z` 维度超出了设备限制。更多详情请参见《Error Log Management》（错误日志管理）一节。

**可选值（Possible Values）**：`stdout`、`stderr`，或有效的文件路径（需具备相应的访问权限）。

**示例（Examples）**：

```bash
CUDA_LOG_FILE=stdout
CUDA_LOG_FILE=/tmp/dbg_cuda_log
```

## 5.2.6 环境变量总览速查表（Quick Reference）

> **译注**：下表汇总了 5.2 节中全部官方 CUDA 环境变量的类别、有效值与默认行为，便于工程排查时快速检索。如需配置多进程服务（MPS）或 CUDA 异常核心转储（如 `CUDA_ENABLE_COREDUMP_ON_EXCEPTION`、`CUDA_COREDUMP_FILE` 等），请分别参阅《GPU Deployment and Management Guide》与《CUDA-GDB》官方文档。

| 类别 | 环境变量 | 有效取值 | 默认值 | 核心作用域 / 行为要点 |
| :--- | :--- | :--- | :--- | :--- |
| **设备枚举与属性** | `CUDA_VISIBLE_DEVICES` | 逗号分隔的整数索引、GPU UUID（支持唯一前缀）、单 MIG UUID 或空字符串 | 未设置（全部可见） | 过滤可见设备并重排逻辑序号 `[0, N-1]`；遇无效索引截断后续项；MIG 仅支持单实例 |
| **设备枚举与属性** | `CUDA_DEVICE_ORDER` | `FASTEST_FIRST`、`PCI_BUS_ID` | `FASTEST_FIRST` | 控制设备枚举排序策略；多卡固定拓扑推荐使用 `PCI_BUS_ID` |
| **设备枚举与属性** | `CUDA_MANAGED_FORCE_DEVICE_ALLOC` | `0` 或非零整数 | `0` | 非零时强制统一内存以设备显存为物理后端；要求参与 GPU 全连通 P2P |
| **JIT 编译** | `CUDA_CACHE_DISABLE` | `0`、`1` | `0` | 设为 `1` 时禁用 PTX JIT 与 finalized CUBIN 的磁盘缓存 |
| **JIT 编译** | `CUDA_CACHE_PATH` | 绝对路径 | Linux: `~/.nv/ComputeCache`<br>Windows: `%APPDATA%\NVIDIA\ComputeCache` | 指定 JIT 编译缓存与 finalized CUBIN 缓存目录 |
| **JIT 编译** | `CUDA_CACHE_MAXSIZE` | 字节数（上限 `4294967296` 即 4 GiB） | 桌面/服务器: `1073741824` (1 GiB)<br>嵌入式: `268435456` (256 MiB) | 超过上限的二进制不入缓存；满容时淘汰旧条目 |
| **JIT 编译** | `CUDA_FORCE_PTX_JIT` / `CUDA_FORCE_JIT` | `0`、`1` | `0` | 忽略内嵌 CUBIN，强制 JIT 编译 PTX 以验证前向兼容性；前者覆盖后者 |
| **JIT 编译** | `CUDA_DISABLE_PTX_JIT` / `CUDA_DISABLE_JIT` | `0`、`1` | `0` | 禁止 PTX JIT，仅允许加载兼容内嵌 CUBIN；前者覆盖后者 |
| **JIT 编译** | `CUDA_FORCE_PRELOAD_LIBRARIES` | `0`、`1` | `0` | 驱动初始化时预加载 NVVM 与 JIT 库，规避特定多线程死锁 |
| **执行控制** | `CUDA_LAUNCH_BLOCKING` | `0`、`1` | `0` | 设为 `1` 强制核函数同步启动，错误即时归因于精确 API 调用 |
| **执行控制** | `CUDA_DEVICE_MAX_CONNECTIONS` | `1`–`32` | `8`（无 MPS） | 同时设置并发计算与拷贝硬件工作队列数（后者可被下一项覆盖） |
| **执行控制** | `CUDA_DEVICE_MAX_COPY_CONNECTIONS` | `1`–`32` | `8`（无 MPS） | 单独控制拷贝硬件工作队列数（仅 CC 8.0+ 生效），覆盖上一项拷贝队列设置 |
| **执行控制** | `CUDA_SCALE_LAUNCH_QUEUES` | `0.25x`、`0.5x`、`2x`、`4x`（其余视为 `1x`） | `1x` | 缩放设备级任务启动命令缓冲区容量 |
| **执行控制** | `CUDA_GRAPHS_USE_NODE_PRIORITY` | `0`、`1` | `0` | 覆盖 `cudaGraphInstantiateFlagUseNodePriority`，决定图节点是否采用自身优先级 |
| **执行控制** | `CUDA_DEVICE_WAITS_ON_EXCEPTION` | `0`、`1` | `0` | 设备端异常发生时挂起进程等待调试器（如 `cuda-gdb`）附加 |
| **执行控制** | `CUDA_DEVICE_DEFAULT_PERSISTING_L2_CACHE_PERCENTAGE_LIMIT` | `0`–`100` | `0` | CC 8.0+ 配合 MPS 时设置默认持久化 L2 预留百分比（须在 MPS 守护进程启动前配置） |
| **执行控制** | `CUDA_DISABLE_PERF_BOOST` | `0`、`1` | `0` | 仅 Linux；设为 `1` 禁止强制性能状态提升，改由启发式动态选择 pstate |
| **执行控制** | `CUDA_PREFER_SPINLOCKS_ON_HOST` | `0`、`1` | `0` | 提示驱动/运行时在内部主机侧短锁路径优先使用自旋锁 |
| **执行控制** | `CUDA_NSIGHT_PERF_FORCE_DISABLE_CUDA_TRACING` | `0`、`1` | `0` | 设为 `1` 禁止驱动初始化时连接 `nvidia-nsight-perf` 守护进程 |
| **执行控制** | `CUDA_AUTO_BOOST` | 已弃用 | — | 覆盖 `nvidia-smi --auto-boost-default=0`；请改用 `--applications-clocks` 或 NVML |
| **模块加载** | `CUDA_MODULE_LOADING` | `DEFAULT`、`LAZY`、`EAGER` | `DEFAULT`（即 `LAZY`） | 控制核函数及模块（默认连带数据）的延迟或即时加载；`EAGER` 默认关闭 LFF |
| **模块加载** | `CUDA_MODULE_DATA_LOADING` | `DEFAULT`、`LAZY`、`EAGER` | 继承 `CUDA_MODULE_LOADING` | 独立控制模块数据的加载策略，不影响核函数加载模式 |
| **模块加载** | `CUDA_BINARY_LOADER_THREAD_COUNT` | 整数（`0` 等价于 `1` 线程） | `0`（1 线程） | 设置设备二进制并行最终化的 CPU 线程数（仅即时最终化生效，不影响 LFF） |
| **模块加载** | `CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION` | `0`/未设置、`1` | 默认启用 LFF | 设为 `1` 时即便在 `EAGER` 模式下也强制启用 LFF；设 `0` 不会禁用 LFF |
| **模块加载** | `CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION` | `0`/未设置、`1` | `0` | 设为 `1` 禁用 LFF，恢复整模块即时最终化（支持多线程与 ComputeCache 缓存） |
| **模块加载** | `CUDA_DEVICE_DEFAULT_STACK_SIZE_MAX` | `0`/未设置、`1` | `0` | 设为 `1` 时在 `cuModuleLoad*` 阶段预分配模块内最坏情况单线程栈内存 |
| **错误日志** | `CUDA_LOG_FILE` | `stdout`、`stderr` 或文件路径 | 未设置 | 将受支持 CUDA API 的详细错误诊断日志输出至指定位置 |
