*细粒度同步*（Fine-Grained Synchronization）允许消费者通过直接检查数据本身来判断其输入的每一个分块（Tile）是否已经就绪，而无需等待标志位（Flag）或整个生产者网格（Producer Grid）执行完成。在本章中，*分块*（Tile）指消费者线程块作为一个整体单元加载并使用的输入数据子集。因此，每个消费者线程块只要其所需分块一经就绪即可立即投入计算，与此同时生产者可以继续处理其余分块。这种机制能够有效降低由多个短依赖核函数组成的执行链中的核间交接延迟（Handoff Latency）。

该协议使用一种被称为*哨兵*（Sentinel）的保留位模式（Reserved Bit Pattern）来标记尚未被写入的数据。缓冲区首先会被初始化为该哨兵值；随后生产者用最终输出值将其覆盖，且这些输出值的位模式绝不会与哨兵匹配；消费者则在加载输入分块时同步检查是否存在哨兵。生产者还必须遵守第 4.6.4.3 节规定的存储规则，从而确保检查未发现哨兵的分块可以被安全地视为已完成写入。

本章阐述基于 *TMA 数据有效性报告*（TMA Data Validity Reporting）的实现方式，该特性适用于计算能力（Compute Capability）10.7 的设备。批量异步拷贝（Bulk-Asynchronous Copy）在将数据从全局内存传输到共享内存的过程中，能够实时检查数据是否包含哨兵，并通过采用 `layout::v1` 格式初始化的共享内存屏障（Shared Memory Barrier）上报检查结果，从而将“拷贝完成”与“数据就绪”区分开来。如果拷贝上报发现了哨兵，消费者必须重新发起该拷贝；硬件不会自动执行重试。

只要生产者在消费者等待期间能够持续取得前向进展（Make Progress），该协议既可用于协调相互独立的核函数，也可用于协调融合核函数（Fused Kernel）或持久化核函数（Persistent Kernel）内部的线程块。当生产者使用作用域覆盖两张 GPU 的内存操作（参见第 3.2.3 节）向消费者 GPU 显存中的缓冲区写入数据时，该协议同样适用于跨 GPU 场景。本章聚焦于位于同一张 GPU 上的生产者与消费者。本章示例在同一 GPU 上依次运行初始化核函数、生产者核函数与消费者核函数，并借助程序化依赖启动（Programmatic Dependent Launch，PDL）让后两者重叠执行。该方案的性能收益依赖于这种重叠执行，但其正确性并不依赖于此（参见第 4.6.5 节）。

## 4.6.1 定义（Definitions）

本章通篇使用以下术语。

**分块（Tile）：** 分块是输入数据的一个子集（例如矩阵中的一个子块），由消费者线程块作为一个整体单元加载并使用。此处的通用含义不同于 CUDA Tile 编程模型中的 Tile 概念（参见第 1.2.2.3.1 节）。

**哨兵（Sentinel）：** 哨兵是一种保留位模式，用于标记生产者尚未写入的数据。缓冲区会预先以哨兵值初始化，而生产者绝不会将哨兵作为计算结果写入缓冲区。具体的哨兵值由报告机制决定（参见第 4.6.4.1 节）。

**报告机制（Report Mechanism）：** 报告机制决定了从全局内存到共享内存的批量异步拷贝是否以及如何检查其所拷贝的数据。拷贝操作在 PTX 中通过限定符、或在 `cuda::ptx` 中通过函数参数指定报告机制。除 `.mbarrier::report::disabled` 之外的所有报告机制均属于有效性报告机制（Validity Report Mechanism），它同时规定了哨兵位模式以及拷贝检查源数据的粒度（参见表 15）。

**v1 布局（Layout v1）：** Layout v1 是 PTX `mbarrier` 对象的 `layout::v1` 格式。采用该格式的屏障会存储一份载荷报告（Payload Report），并允许其主阶段（Primary Phase）与条件阶段（Conditional Phase）相互独立地推进。启用有效性报告机制的拷贝操作必须由 `layout::v1` 屏障进行跟踪。

**触发报告操作（Report-On Operation）：** 触发报告操作用于在共享内存屏障的载荷报告中记录信息。当启用有效性报告机制的拷贝所检查的某个元素与哨兵匹配时，硬件会对跟踪该拷贝的屏障执行一次触发报告操作。

**载荷报告（Payload Report）：** 载荷报告是 `layout::v1` 屏障为每个主阶段存储的信息，由报告谓词（Report Predicate）和报告值（Report Value）组成。在每个阶段开始时，载荷报告为零；当该阶段所跟踪的某个操作执行了触发报告操作后，载荷报告变为非零。

**主阶段与条件阶段（Primary Phase and Conditional Phase）：** 无论采用何种布局，每个 PTX `mbarrier` 对象都拥有一个主阶段和一个条件阶段。当待到达计数（Pending Arrival Count）与事务字节计数（Transaction Count）均降为零时，主阶段向前推进。在 `layout::v1` 屏障中，仅当载荷报告为零时，条件阶段才会随主阶段一同推进（参见第 4.6.3.1 节）。

**报告谓词（Report Predicate）：** 报告谓词是载荷报告的组成部分，由针对主阶段的等待操作返回，且仅当等待返回 `true` 时才有意义。此时若返回值为 `true`，则表明该已完成阶段所跟踪的至少一个操作执行了触发报告操作（例如某次拷贝检测到了哨兵）。

## 4.6.2 背景（Background）

在典型的生产者-消费者流水线中，生产者核函数将数据（例如张量）写入全局内存，消费者核函数再将其读出。表 14 总结了用于对这两个核函数进行定序的几种机制。

在普通的**流定序（Stream Ordering）**下，消费者直到生产者完全结束且其全部写操作对外可见后才会启动。这是最简单、同时也是粒度最粗的同步方式：消费者必须等待最后一个生产者线程块执行完毕，且消费者的启动延迟与初始化准备工作会完全暴露在关键路径上。

**程序化依赖启动（Programmatic Dependent Launch，PDL）**允许消费者提前启动，在生产者仍在运行期间先行执行其初始化准备工作。然而，数据依赖仍然是在整个网格（Grid）的粒度上解析的：消费者中的 `cudaGridDependencySynchronize()` 只有在整个生产者网格执行完毕且其所有内存操作均已对外可见后才会返回。

**标志位协议（Flag Protocol）**能够在两个核函数并发运行的同时，在单个线程块之间解析数据依赖。生产者先写入一个分块，执行一次设备作用域（Device-Scope）的释放栅栏（Release Fence）以确保分块数据在标志位之前对外可见（参见第 3.2.3 节），随后写入标志位；消费者以获取语义（Acquire Semantics）轮询该标志位，待标志位就绪后再加载分块数据。因此，其关键路径包含一次内存栅栏以及两次串行依赖的内存往返（Memory Round Trips）。

**细粒度同步（Fine-Grained Synchronization）**保留了标志位协议的分块级（Per-Tile）粒度，同时彻底消除了内存栅栏与标志位本身。消费者那次未检测到哨兵的数据加载操作本身就是交付有效数据的加载操作，因此核间交接仅需一次内存往返而非两次。作为交换，缓冲区在每次复用前都必须预先填充哨兵值，且生产者必须遵守一组简洁的写入规则（参见第 4.6.4.3 节）。

**表 14：生产者-消费者核函数定序机制对比**

| 机制（Mechanism） | 消费者等待的条件（Consumer Waits For） | 同步粒度（Granularity） | 前置要求（Requirements） |
| --- | --- | --- | --- |
| 流定序（Stream ordering） | 生产者网格执行完成并刷出内存，随后再启动消费者网格 | 网格（Grid） | 无 |
| 程序化依赖启动（Programmatic dependent launch） | 整个生产者网格完成且其写入对外可见，在消费者中通过 `cudaGridDependencySynchronize()` 观测 | 网格（Grid） | 消费者以程序化流串行化（Programmatic Stream Serialization）属性启动 |
| 标志位协议（Flag protocol） | 生产者在释放栅栏之后写入的标志位 | 分块（Tile） | 生产者在消费者等待时能够取得前向进展；每个分块配有一个标志位 |
| 细粒度同步（Fine-grained synchronization） | 数据本身不再持有哨兵位模式 | 分块（Tile） | 生产者在消费者等待时能够取得前向进展；缓冲区已用哨兵初始化；生产者遵守第 4.6.4.3 节规则 |

## 4.6.3 TMA 数据有效性报告（TMA Data Validity Reporting）

为了使用细粒度同步，消费者需要通过指定有效性报告机制的批量异步拷贝，将每个分块从全局内存加载到共享内存。该拷贝既可以是一维的 `cp.async.bulk`，也可以是使用张量映射（Tensor Map）的 `cp.async.bulk.tensor`（参见第 4.13.2.2 节）。如果拷贝所检查的任一元素匹配哨兵位模式，硬件就会对跟踪该拷贝的共享内存屏障执行一次触发报告操作。屏障将该事件记录在载荷报告中，使等待中的线程能够在得知拷贝完成的同时观测到有效性结果。注意，数据仍然会被写入共享内存；报告仅仅告知核函数此时不得使用这些数据。

`.report_mechanism` 限定符仅支持从全局内存到共享内存的拷贝方向。它要求 PTX ISA 9.4 或更高版本，以及计算能力 10.7 的家族特定编译目标 `sm_107f`、架构特定编译目标 `sm_107a`，或同一家族的后续目标（参见第 5.1.2.2 节）。libcu++ 的 `cuda::ptx` 命名空间通过接受报告机制参数的 `cuda::ptx::cp_async_bulk` 与 `cuda::ptx::cp_async_bulk_tensor` 额外重载暴露了该特性。表 15 列出了全部可用的报告机制。

**表 15：TMA 数据有效性报告机制列表**

| PTX 限定符（PTX Qualifier） | `cuda::ptx` 常量（`cuda::ptx` Constant） | 哨兵值（Sentinel） | 检查粒度（Inspection） |
| --- | --- | --- | --- |
| `.mbarrier::report::disabled`（默认） | `mbarrier_report_disabled`（仅限 `cp_async_bulk_tensor`） | 无 | 无 |
| `.mbarrier::report::validity::per_16bytes::80000000` | `mbarrier_report_valid_per_16bytes_80000000` | `0x80000000`（32 位 `-0.0`） | 每个对齐的 16 字节块采样一个元素 |
| `.mbarrier::report::validity::per_16bytes::8000` | `mbarrier_report_valid_per_16bytes_8000` | `0x8000`（16 位 `-0.0`） | 每个对齐的 16 字节块采样一个元素 |
| `.mbarrier::report::validity::per_16bytes::80` | `mbarrier_report_valid_per_16bytes_80` | `0x80`（8 位 `-0.0`） | 每个对齐的 16 字节块采样一个元素 |
| `.mbarrier::report::validity::per_16bytes::8` | `mbarrier_report_valid_per_16bytes_8` | `0x8`（4 位 `-0.0`） | 每个对齐的 16 字节块采样一个元素 |
| `.mbarrier::report::validity::per_element::ff` | `mbarrier_report_valid_per_element_ff` | `0xFF`（8 位 NaN）或 `0xF`（4 位全 1） | 检查每一个元素 |

在每 16 字节（per-16-byte）报告机制下，拷贝会对源数据中每一个对齐的 16 字节块（Chunk）采样一个元素并与哨兵模式进行比较。因此，生产者必须将每个 16 字节块作为一个整体单元写入（参见第 4.6.4.3 节）。相比之下，`per_element::ff` 机制会逐一检查每一个元素，因此不依赖生产者以完整 16 字节块为单位执行写入。

### 4.6.3.1 屏障布局与阶段（Barrier Layout and Phases）

任何使用有效性报告机制的拷贝操作，都必须由采用 PTX `mbarrier` 对象 `layout::v1` 格式初始化的共享内存屏障来跟踪。每个屏障都具备主阶段与条件阶段。默认格式 `layout::v0` 仅跟踪第 4.11.6 节所述的待到达计数与事务字节计数，其两个阶段始终同步推进。`layout::v1` 在此基础上为每个主阶段额外存储一份载荷报告，并允许两个阶段分离推进：

- 当待到达计数与事务字节计数同时归零时，**主阶段**向前推进。对于由该屏障跟踪的拷贝而言，主阶段完成意味着全部字节已经落地至共享内存。
- 仅当即将完成的这一主阶段的载荷报告为零——即该阶段所跟踪的所有操作均未执行触发报告操作——**条件阶段**才会与主阶段一同推进。如果某次拷贝上报了哨兵，则主阶段推进而条件阶段保持不推进。每个新的主阶段启动时，其载荷报告均归零。

`mbarrier.test_wait` 与 `mbarrier.try_wait` 指令通过 `.phase_type::primary` 或 `.phase_type::conditional` 限定符选择所要观测的阶段。等待主阶段还会额外返回一个报告谓词，当载荷报告非零时该谓词为 `true`。需要注意，该谓词仅表明该阶段所跟踪的至少一次拷贝匹配了哨兵模式，而不会指明具体是哪一次拷贝触发了报告。因此，如果需要区分多次拷贝各自的结果，应当使用独立的屏障分别跟踪它们。

这两个阶段天然对应消费者线程块中的两类角色：

- **负责重发拷贝的线程**等待主阶段。若返回的报告谓词被置位，说明数据尚未就绪；该线程随即用预期字节数重新武装（Arm）屏障、重新发起拷贝，并以翻转后的奇偶相位（Parity）等待下一个主阶段。
- **负责对数据执行计算的线程**等待条件阶段。由于拷贝上报哨兵时条件阶段的奇偶相位不会发生变化，无论拷贝被重发多少次，这些计算线程都始终等待同一个奇偶相位，并仅在某次拷贝带回全部有效数据时被一次性释放。

在 libcu++ 中，这类屏障通过 `cuda::ptx::mbarrier_init(cuda::ptx::layout_v1, ...)` 创建（参见 libcu++ 的 `mbarrier_init` 文档）。封装接口 `cuda::ptx::mbarrier_try_wait_parity` 与 `cuda::ptx::mbarrier_test_wait_parity` 既可以传入 `cuda::ptx::mbarrier_phase_primary`（配合一个用于接收报告谓词的 `bool&` 参数），也可以传入 `cuda::ptx::mbarrier_phase_conditional`（不带报告谓词参数）。`cuda::barrier` 对象底层采用的是 `layout::v0`，因此不能与有效性报告机制配合使用。

> **注意（Note）：** `layout::v1` 屏障每个阶段最多接受 511（$2^9 - 1$）次预期到达，而 `layout::v0` 最多支持 $2^{20} - 1$ 次。该布局与载荷报告同时也是计算织物传输（Compute Fabric Transport）操作用来上报错误的底层机制。如果程序将织物传输操作与启用有效性报告机制的拷贝混用于同一屏障，程序行为是未定义的（Undefined Behavior）。

## 4.6.4 协议规范（Protocol）

本节阐述在计算能力 10.7 设备上基于 TMA 数据有效性报告实现的细粒度同步协议。整个协议包含五个步骤，由负责管理缓冲区、生产者与消费者的代码协同完成：

1. 选择一个有效数据永远不会包含的哨兵值。
2. 在消费者开始加载缓冲区之前，使用该哨兵值初始化缓冲区。
3. 生产者生成数据时绝不写入哨兵值，且每个位置仅写入一次。若采用每 16 字节报告机制，须将每个对齐的 16 字节块作为一个整体单元写入。
4. 消费者使用启用有效性报告的批量异步拷贝加载每个分块，只要上报了哨兵就持续重发该拷贝。
5. 在缓冲区承载下一轮数据之前，对其进行重新初始化。

### 4.6.4.1 哨兵值（Sentinel Value）

具体采用的哨兵值由所选报告机制决定（参见表 15）。对于表 15 中带有符号位的浮点格式，每 16 字节报告机制均使用负零（`-0.0`）。由于在浮点语义中负零与正零相等，生产者可以将负零替换为正零；只有显式检查零值符号的操作才能察觉这一替换。`per_element::ff` 机制使用全 1 位模式，该模式对应无符号 8 位缩放因子格式 `ue8m0` 与 `ue5m3` 中的 NaN 编码——这两种格式不含符号位，因而不存在负零。

硬件检查直接比对原始位模式，与具体的数据类型无关，因此 `0x80000000` 可用于任意 32 位类型，而 `0xFF` 可用于任意 8 位类型。对于整数数据，所选哨兵必须是能够证明生产者绝不会输出的位模式。在 `per_element::ff` 机制下，4 位元素的哨兵模式为 `0xF`，且每一个元素都会与之比对；因此 4 位元数据缓冲区应以完整的 `0xFF` 字节进行初始化，以确保每个字节内的两个 4 位元素均持有哨兵模式。表 16 列出了各类元素对应的哨兵值。

**表 16：各元素类型对应的哨兵值与位模式**

| 元素类型（Element Type） | 哨兵值（Sentinel Value） | 位模式（Bit Pattern） | 元素位宽（Element Width） |
| --- | --- | --- | --- |
| 32 位浮点（`float`） | `-0.0` | `0x80000000` | 32 位 |
| 16 位浮点（`half`、`bfloat16`） | `-0.0` | `0x8000` | 16 位 |
| 8 位浮点（`e4m3`、`e5m2`） | `-0.0` | `0x80` | 8 位 |
| 4 位浮点（`e2m1`） | `-0.0` | `0x8` | 4 位 |
| 无符号位 8 位缩放因子（`ue8m0`、`ue5m3`）及永不出现 `0xFF` 的其他 8 位数据 | NaN / 全 1 | `0xFF` | 8 位 |
| 永不出现 `0xF` 的 4 位元数据（例如稀疏元数据） | 全 1 | `0xF`（缓冲区按 `0xFF` 字节初始化） | 4 位 |
| 整数数据（Integer data） | 生产者绝不会输出的值 | `0x80000000`、`0x8000`、`0x80` 或 `0xFF` | 32、16 或 8 位 |

### 4.6.4.2 缓冲区初始化（Buffer Initialization）

消费者所等待的每一个内存位置，都必须在生产者写入之前完成哨兵初始化，且该初始化结果必须在消费者加载该位置之前对消费者可见。初始化本质上是一组普通的存储操作，随后在初始化代码与消费者之间建立定序关系。首次初始化通常放置在独立核函数中或生产者核函数内部。

**在独立核函数中初始化（In a separate kernel）：** 在同一 CUDA 流中更早启动的独立核函数，或 CUDA 图中更早的前驱节点负责写入哨兵，由流定序或图依赖保证其内存可见性。这种方式使初始化逻辑与生产者、消费者解耦，且单个初始化核函数可以同时清空多个缓冲区，但会增加一次核函数启动，并需要上层框架负责调度清理操作。

**在生产者内部初始化（In the producer）：** 生产者在触发程序化依赖启动之前，自行向输出区域写入哨兵。生产者线程块内的所有线程先将哨兵写入本块负责的输出分块并同步，随后由其中一个线程执行释放栅栏并调用 `cudaTriggerProgrammaticLaunchCompletion()`：

```cpp
// Every thread of the block writes the sentinel to the block's output tile.
write_sentinel_to_output_tile();
__syncthreads();   // all sentinel stores of the block precede the fence and the trigger
if (threadIdx.x == 0) {
    cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_device);
    cudaTriggerProgrammaticLaunchCompletion();
}
// Compute and store the results; they replace the sentinel.
```

在程序顺序上先于 `griddepcontrol.launch_dependents` 执行的释放栅栏，会与依赖网格（Dependent Grid）的启动形成同步关系（Synchronizes-With）。该保证要求两个核函数运行在相同的内存同步域（Memory Synchronization Domain）中且栅栏为设备作用域（Device Scope），或者栅栏具备系统作用域（System Scope）。由于该触发指令在线程块内首次执行时即对整个线程块生效，所有写入哨兵的线程必须在触发之前完成块内同步，从而保证全部哨兵存储都定序在释放栅栏之前。

需要注意，哨兵存储、释放栅栏以及触发操作都会推迟消费者的启动时机；除非由原本处于空闲状态的 Warp 来承担这些工作，否则它们也会延迟生产者自身的计算任务。当某一个 Warp 负责写入哨兵而其他 Warp 同步计算用于覆盖哨兵的输出值时，这些 Warp 之间必须进行同步，确保对同一内存位置的每次输出写入都严格晚于哨兵写入。若采用独立初始化核函数，生产者则可以在启动之初立刻触发依赖启动（如第 4.6.6 节示例所示）。

如果改用批量异步存储（Bulk-Asynchronous Stores）来写入哨兵，发起这些存储的线程必须在线程块同步之前，先通过 `cp.async.bulk.commit_group` 提交该组操作，再通过 `cp.async.bulk.wait_group` 等待其完全落盘。该指令的 `.read` 变体仅等待源数据读取完成，并不足以满足可见性要求。

如果使用普通存储（Ordinary Stores）写入哨兵，而使用批量异步存储写入最终结果，那么这两种存储经过了不同的代理（Proxy）。此时，每个线程在完成哨兵存储之后、线程块同步之前，还必须执行一次代理栅栏（`cuda::ptx::fence_proxy_async`，参见异步代理 async proxy 相关章节）。

持久化生产者（Persistent Producer）中的每个线程块可能会承担多个逻辑线程块索引的工作（例如在网格跨步循环 Grid-Stride Loop 中）。它必须先向所有这些索引对应的输出分块写入哨兵，再执行块内同步、释放栅栏并仅触发一次依赖启动，而不是每个索引触发一次。如果线程块在触发之后才获取新的逻辑索引（例如通过集群启动控制 Cluster Launch Control），那么这些新索引对应的输出分块必须在此之前就已经持有哨兵值（例如由独立初始化核函数预先填充）。

### 4.6.4.3 生产者规则（Producer Rules）

生产者必须遵守三条规则：绝不写入哨兵值、每个位置仅写入一次，以及在使用每 16 字节报告机制时将每个对齐的 16 字节块作为一个整体单元写入。第一条规则避免消费者陷入无限等待；后两条规则共同确保只要检查未发现哨兵，整个分块即可安全地视为已完整就绪。

**规范化（Canonicalization）：** 如果生产者将哨兵作为合法计算结果写入，消费者就会陷入永久等待，因此所有输出在存储之前都必须经过*规范化*处理。当以负零作为哨兵时，任何负零结果都必须替换为正零。如第 4.6.6 节示例所示，使用 `__fadd_rn()` 加上正零即可实现这一点，因为在向最近偶数舍入（Round-to-Nearest）模式下，`-0.0 + (+0.0)` 的结果为 `+0.0`。先与 `0.0f` 做相等比较再执行条件选择（Select）同样可以将负零替换为正零，因为该比较对正零和负零均成立。针对 `sm_107f` 与 `sm_107a` 编译目标，PTX `cvt` 指令支持 `.pzo`（Positive Zero Only）限定符，能够在窄化浮点类型转换（例如从 `float` 转换为 `half` 或 8 位浮点格式）的过程中直接完成上述正零规范化。

当以 NaN 位模式作为哨兵时，生产者同样绝不能向缓冲区写入 NaN。利用 `fmaxf` 与 `fminf` 对数值进行钳位（Clamp）可以消除 NaN，因为当其中一个操作数为 NaN 时，这两个函数会返回另一个有效数值操作数。当采用整数哨兵时，生产者必须确保永不写出该值（例如通过饱和截断将其规避）。

**单次写入（Write once）：** 每个内存位置只能写入一次，且写入的必须是最终值。如果某个位置先写入部分中间结果、随后再被更新（例如借助原子加实现的 Split-K 规约），则无法使用该协议，因为消费者可能会直接采纳尚未累加完毕的部分结果。

**整块写入（Whole chunks）：** 生产者应使用单条 128 位存储指令写入每一个对齐的 16 字节块，例如示例中通过轻量级辅助函数封装的 PTX 指令 `st.relaxed.gpu.global.b128`。带有 `.relaxed.gpu` 限定符与 `.b128` 类型的批量异步存储同样能以单次 128 位操作写入每个对齐块。在使用每 16 字节报告机制时，整块写入是一项强制要求：硬件检查可能只采样每个 16 字节块中的单个元素，如果一个块是由多条更窄的存储指令拼装而成，硬件就可能在该块的部分元素仍为哨兵时误判其为有效。

### 4.6.4.4 消费者检查（Consumer Check）

消费者通过启用有效性报告机制的批量异步拷贝加载每个分块，并在报告谓词为 `true` 时持续重发该拷贝（参见第 4.6.3.1 节）。如第 4.6.6 节示例所示，以获取语义（Acquire Semantics）等待条件阶段的线程在条件阶段完成后即可直接使用该分块数据，无需额外的内存栅栏。但请注意，这一可见性保证**仅覆盖该拷贝所加载的数据**。如果消费者还依赖生产者写入的其他数据，这些额外数据仍需使用常规同步手段（例如 `cudaGridDependencySynchronize()` 或一对 Release-Acquire 同步）。

### 4.6.4.5 缓冲区复用（Buffer Reuse）

在缓冲区承载下一轮数据之前，必须将其重新初始化为哨兵，且重新初始化不得与仍在读取上一轮数据的消费者产生数据竞争。在两个或三个缓冲区之间轮转（双缓冲或三缓冲）可以将清理操作移出关键路径，因为当其他缓冲区正在被读写时，空闲的缓冲区可以并行完成哨兵重置。

在持久化核函数或迭代型核函数中，消费者也可以在消费完一个分块后自行将该分块重新初始化为哨兵。这种方式仅在没有其他消费者线程块仍在读取同一分块时才安全（例如每个分块仅由唯一一个消费者线程块消费）。同时，该重新初始化操作必须定序在下一轮生产者的写入之前，并在下一轮消费者加载该分块之前变得可见，这可能需要插入代理栅栏（参见异步代理 async proxy 相关章节）。

### 4.6.4.6 部分分块与填充区域（Partial Tiles and Padding）

启用有效性报告机制的拷贝所读取的每一个元素最终都必须持有非哨兵值，否则消费者将陷入无限等待。对于生产者永不写入的元素——例如最后一个分块中超出有效数据范围的部分，或为满足对齐要求插入的填充（Padding）区域——可通过以下三种方式处理：

- 将这些元素初始化为非哨兵值。
- 由生产者向这些位置写入规范值（例如 `+0.0`）。
- 将拷贝范围严格限制在有效数据之内（例如借助张量映射的边界裁剪机制）。

当有效数据结束在某个对齐的 16 字节块内部时（例如张量的行长度不是 16 字节的整数倍），该块剩余部分的字节需要格外小心。即使张量映射边界已经将这些尾部字节排除在拷贝范围之外，它们最终也必须持有非哨兵值。最简洁安全的做法是由生产者将整个 16 字节块作为一个整体写入，并在有效数据之后填充规范值。对于每 16 字节报告机制而言，仅仅在初始化阶段将这些尾部字节设为非哨兵值是不充分的，因为这会导致该 16 字节块在其有效数据尚未写入前就被误判为有效。

带有 `.ignore_oob` 限定符的一维拷贝无法使用有效性报告机制（参见 `cp.async.bulk`）。

## 4.6.5 生产者与消费者的并发执行（Producer and Consumer Concurrency）

正在等待分块的消费者线程块，在生产者完成该分块写入之前无法向前推进。因此，必须确保生产者在消费者线程块等待期间能够持续取得前向进展；同时，该技术的性能收益也只有在两个核函数重叠执行时才能显现。本章将细粒度同步与程序化依赖启动（PDL）相结合，既保证了生产者的前向进展，又允许两个核函数重叠运行：

- 生产者在满足自身初始化策略的前提下尽早调用 `cudaTriggerProgrammaticLaunchCompletion()`（参见第 4.6.4.2 节），以便消费者在生产者仍在计算时即可被调度运行。
- 消费者以 `cudaLaunchAttributeProgrammaticStreamSerialization` 启动属性发射，或在 CUDA 图中通过源自 `cudaGraphKernelNodePortProgrammatic` 端口的程序化依赖边发射（参见第 4.5.3 节）。
- 消费者在调用 `cudaGridDependencySynchronize()` 之前就加载生产者生成的数据。该调用会等待整个生产者网格完成，而这正是细粒度同步针对已加载数据所要替代的粗粒度依赖。不过消费者仍必须调用它——例如放在消费完已加载数据之后——从而把等待开销移出核间交接的关键路径。

**前向进展保证（Progress guarantee）：** 只有当每一个生产者线程块都已经执行了触发操作或已退出时，消费者网格才会被发射。因此，当第一个消费者线程块开始加载数据时，所有生产者线程块要么已经常驻在 SM 上执行，要么已经执行完毕。消费者线程块绝不会阻碍任何生产者线程块的调度。

**跨流场景（Separate streams）：** 当生产者与消费者位于不同的 CUDA 流中时，程序化事件（Programmatic Event）可以提供相同的前向进展保证。生产者启动时配置 `cudaLaunchAttributeProgrammaticEvent` 属性，记录一个以 `cudaEventDisableTiming` 创建的事件，而消费者所在的流等待该事件。当这两个流被捕获为 CUDA 图时，这种依赖关系会自动转化为两个核函数节点之间的程序化边（参见第 4.5.3 节）。如果该属性的 `triggerAtBlockStart` 字段非零，那么只要所有生产者线程块一经启动，该事件即可触发；此时哨兵必须在生产者启动之前就已写入（例如由独立初始化核函数完成）。消费者在消费完数据后仍须调用 `cudaGridDependencySynchronize()`。如果缺少上述依赖约束，两次核函数发射将处于无序状态，抢先占满 GPU 的消费者可能会饿死生产者（参见第 5.9.3.1 节）。

**重叠执行（Overlap）：** 与一般意义上的程序化依赖启动相同，两个核函数是否真正发生重叠执行本质上是机会主义（Opportunistic）的。即便没有发生重叠，该协议依然保持正确，因为消费者会不断重发拷贝直到数据就绪。重叠通常发生在生产者尾波（Last Wave）留下的空闲 SM 上，或发生在仍有剩余资源同时容纳两个核函数线程块的 SM 上。本章示例额外采取了两项措施，以显著提高重叠发生的概率：

- 在发射核函数序列之前，先通过 `cudaFuncGetAttributes()` 预加载全部三个核函数（遵循第 4.9.5 节的建议）。由于默认开启了延迟加载（Lazy Loading），若不预加载，核函数将在首次发射时临时加载，这可能导致核函数执行串行化。
- 为生产者与消费者设置相同的 `cudaFuncAttributePreferredSharedMemoryCarveout`（参见第 3.2.6 节）。SM 的 L1 缓存与共享内存共用同一块统一数据缓存（Unified Data Cache），其切分比例按核函数配置；如果两个核函数的共享内存切分配置不同，它们可能会因等待缓存重配置而被迫串行化。驱动程序将该切分比例视为提示（Hint）。

## 4.6.6 完整示例（Example）

以下示例在同一条 CUDA 流中使用三个核函数实现了针对 `float` 数据的细粒度同步协议：初始化核函数向中间缓冲区填充哨兵；生产者核函数将输入数组元素翻倍并写入该缓冲区；消费者核函数则将结果中每个 1024 元素的分块逆序输出。每个生产者线程写入一个 16 字节块，每个消费者线程块则通过启用有效性报告机制的一维批量异步拷贝将一个分块加载到共享内存中。

哨兵定义、结果规范化函数以及初始化核函数如下所示：

```cpp
// The sentinel is negative zero. Its bit pattern is 0x80000000 for a 32-bit
// float; valid producer output never contains this pattern (see canonicalize()).
constexpr uint32_t SENTINEL_BITS = 0x80000000u;

// The producer must never emit the sentinel. __fadd_rn() adds positive zero in
// round-to-nearest mode, which turns a negative-zero result into positive zero.
// No other value becomes the sentinel, and a NaN stays a NaN.
__device__ __forceinline__ float canonicalize(float v)
{
    return __fadd_rn(v, 0.0f);
}

// Fill a buffer with the sentinel, using 16-byte stores.
__global__ void init_sentinel_kernel(float4 *buf, int num_chunks)
{
    const float  s        = __uint_as_float(SENTINEL_BITS);
    const float4 sentinel = make_float4(s, s, s, s);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_chunks; i += gridDim.x * blockDim.x)
    {
        buf[i] = sentinel;
    }
}
```

由于哨兵由独立的初始化核函数写入（参见第 4.6.4.2 节），生产者触发依赖启动之前无需等待任何前置操作，因此可以在核函数起始处立即触发。随后，生产者对计算结果执行规范化，并以单条设备作用域的松弛（Relaxed）128 位存储指令将每个块一次性写入：

```cpp
// Relaxed, device-scope 128-bit store of one aligned 16-byte chunk.
__device__ __forceinline__ void store_chunk_relaxed_gpu(float4 *p, const float4 &v)
{
    __int128 bits;
    memcpy(&bits, &v, sizeof(bits));
    asm volatile("st.relaxed.gpu.global.b128 [%0], %1;" : : "l"(p), "q"(bits) : "memory");
}

__global__ void producer_kernel(const float4 *__restrict__ in, float4 *__restrict__ out)
{
    // Allow the consumer to launch as early as possible. The sentinel was
    // written by a separate kernel, so nothing has to precede the trigger here.
    cudaTriggerProgrammaticLaunchCompletion();

    const int chunk = blockIdx.x * blockDim.x + threadIdx.x;
    float4 v = in[chunk];
    v.x = canonicalize(2.0f * v.x);
    v.y = canonicalize(2.0f * v.y);
    v.z = canonicalize(2.0f * v.z);
    v.w = canonicalize(2.0f * v.w);

    // Each aligned 16-byte chunk is written once, with a single 128-bit store,
    // as the per-16-byte validity check requires.
    store_chunk_relaxed_gpu(&out[chunk], v);
}
```

消费者的拷贝通过带有 `.relaxed.gpu` 限定符与 `.b128` 类型的内联 PTX 实现，屏障操作则调用 libcu++ 的 `cuda::ptx` 封装接口。与生产者的存储相呼应，该拷贝同样以设备作用域的强（Strong）、自然对齐 128 位操作访问全局内存。当两者均处于设备作用域时，经由通用代理（Generic Proxy）执行的强写操作最终会变得可被经由异步代理（Async Proxy）针对同一位置执行的强访问观测到。松弛（Relaxed）操作属于既不带释放（Release）语义也不带获取（Acquire）语义的强操作。

在消费者核函数中，线程 0 负责初始化 `layout::v1` 屏障、发起带有 32 位负零报告机制的拷贝，并在报告谓词指示分块未就绪时不断重发拷贝。所有线程在读取分块前等待奇偶相位为 0 的条件阶段，并在写回自身结果后调用 `cudaGridDependencySynchronize()`：

```cpp
// Relaxed, device-scope bulk-asynchronous copy from global to shared memory
// that compares a sampled element of each aligned 16-byte chunk with the
// 32-bit negative-zero sentinel and reports whether any matched. The copy
// accesses global memory with 128-bit operations and completes on the
// layout v1 barrier `bar`.
__device__ __forceinline__ void copy_tile_report_validity(void *smem_dst, const void *gmem_src, uint32_t bytes,
                                                          uint64_t *bar)
{
    asm volatile("cp.async.bulk.relaxed.gpu.shared::cta.global.mbarrier::complete_tx::bytes"
                 ".mbarrier::report::validity::per_16bytes::80000000.b128 [%0], [%1], %2, [%3];"
                 :
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst))), "l"(gmem_src), "r"(bytes),
                   "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar)))
                 : "memory");
}

__global__ void consumer_kernel(const float *produced, float *__restrict__ result)
{
    // Source and destination of a one-dimensional bulk copy must be 16-byte
    // aligned and the size a multiple of 16 bytes.
    __shared__ alignas(128) float tile[TILE_ELEMS];
    // A copy with a validity report mechanism must be tracked by a layout v1
    // barrier, which stores the payload report.
    __shared__ alignas(8) uint64_t bar;

    if (threadIdx.x == 0)
    {
        ptx::mbarrier_init(ptx::layout_v1, &bar, 1);   // one arrival per phase: the issuing thread
    }
    __syncthreads();

    const float *src = produced + blockIdx.x * TILE_ELEMS;

    if (threadIdx.x == 0)
    {
        uint32_t primary_parity = 0;
        for (;;)
        {
            // Arm the current primary phase with the expected byte count, then
            // issue the copy with validity reporting enabled.
            ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, &bar, sizeof(tile));
            copy_tile_report_validity(tile, src, sizeof(tile), &bar);

            // Wait for the *primary* phase, which completes once all bytes have
            // landed. The report predicate tells whether a sampled element still
            // held the sentinel.
            bool sentinel_seen = false;
            while (!ptx::mbarrier_try_wait_parity(ptx::mbarrier_phase_primary, ptx::sem_acquire, ptx::scope_cta,
                                                  sentinel_seen, &bar, primary_parity))
            {
            }
            if (!sentinel_seen)
            {
                break;   // valid data: the conditional phase has advanced as well
            }
            // Not ready: some of the producer's stores to this tile were not yet
            // visible to the copy. The primary phase completed anyway, so the next
            // copy is tracked by the following primary phase.
            primary_parity ^= 1;
        }
    }

    // Every thread waits for the *conditional* phase. It advances only when a
    // copy completes with no sentinel reported, so the threads wait for parity 0
    // however many times the copy is re-issued.
    while (!ptx::mbarrier_try_wait_parity(ptx::mbarrier_phase_conditional, ptx::sem_acquire, ptx::scope_cta, &bar, 0))
    {
    }

    // The tile in shared memory is complete and valid. Consume it: each thread
    // writes four elements of the reversed tile.
    float *out = result + blockIdx.x * TILE_ELEMS;
    for (int i = 4 * threadIdx.x; i < 4 * threadIdx.x + 4; ++i)
    {
        out[i] = tile[TILE_ELEMS - 1 - i];
    }

    // A dependent grid must still call cudaGridDependencySynchronize(). Calling
    // it here, after the loaded data has been consumed, keeps the wait off the
    // critical path of the handoff.
    cudaGridDependencySynchronize();
}
```

**到达计数（Arrival count）：** 屏障的预期到达计数为 1——只有发起拷贝的线程会通过 `mbarrier_arrive_expect_tx` 到达该屏障，且在每一个主阶段（包括每一次重发拷贝对应的主阶段）都到达一次。

在主机端，首先预加载全部三个核函数，并为生产者与消费者配置相同的共享内存切分比例（参见第 4.6.5 节），随后将三个核函数依次发射到同一条 CUDA 流中。流定序保证了哨兵值在生产者启动前对外可见，而仅对消费者启用程序化流串行化属性，使其能够在生产者仍在执行时启动：

```cpp
    // Load all three kernels before the sequence is launched. With lazy module
    // loading (the default), a kernel is otherwise loaded at its first launch,
    // which can serialize kernel execution and keep the producer and the
    // consumer from overlapping.
    cudaFuncAttributes func_attr;
    CUDA_CHECK(cudaFuncGetAttributes(&func_attr, init_sentinel_kernel));
    CUDA_CHECK(cudaFuncGetAttributes(&func_attr, producer_kernel));
    CUDA_CHECK(cudaFuncGetAttributes(&func_attr, consumer_kernel));

    // The L1 cache and the shared memory of an SM share one unified data cache,
    // and the driver configures the split per kernel. Kernels with different
    // shared memory configurations can serialize behind the reconfiguration.
    // The producer uses no shared memory and the consumer does, so both request
    // the same carveout.
    CUDA_CHECK(cudaFuncSetAttribute(producer_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(consumer_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));

    // 1. Initialize the intermediate buffer with the sentinel. Stream order
    //    guarantees this completes, and is visible, before the producer starts.
    init_sentinel_kernel<<<NUM_TILES, THREADS, 0, stream>>>(d_mid, NUM_ELEMS / 4);

    // 2. Launch the producer normally.
    producer_kernel<<<NUM_TILES, THREADS, 0, stream>>>(d_in, d_mid);

    // 3. Launch the consumer with programmatic dependent launch so that it can
    //    start while the producer is still running.
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t config = {};
    config.gridDim  = NUM_TILES;
    config.blockDim = THREADS;
    config.stream   = stream;
    config.attrs    = attribute;
    config.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, consumer_kernel, (const float *)d_mid, d_out));
```

## 4.6.7 Warp 特化核函数（Warp-Specialized Kernels）

在上述示例中，单个线程同时承担了发起拷贝、等待主阶段以及在检测到哨兵时重发拷贝的全部职责。而在采用多阶段流水线的 Warp 特化核函数（Warp-Specialized Kernel，参见第 4.11.7 节）中，可以改为引入一个专门的*重试 Warp*（Retry Warp）：

- **加载 Warp（Load Warp）**按常规方式为每个流水线阶段发起拷贝，与未启用细粒度同步时一致。
- **重试 Warp（Retry Warp）**等待各个阶段的主阶段，并为每个阶段维护独立的奇偶相位。当某个阶段的报告谓词被置位时，重试 Warp 重新发起该阶段的全部拷贝。
- **计算 Warp（Compute Warps）**仅等待条件阶段。只有负责发起或重发拷贝的 Warp 才到达跟踪该拷贝的屏障。
- 当某个阶段的报告谓词未被置位时，重试 Warp 还必须到达用于宣告该阶段可重新填充的屏障（即 `consumer_release` 操作，参见第 4.12 节）。如果缺少此次到达，加载 Warp 可能会在重试 Warp 完成对前一轮拷贝结果的检查之前就重新填充该阶段，从而导致重试 Warp 漏掉某次哨兵报告。

在使用 `cp.async.bulk.tensor` 的 `.cta_group::2` 限定符时，单个屏障可以同时跟踪发往集群（Cluster）内一对线程块（CTA Pair）的拷贝，但只有持有该屏障的那个线程块能够直接等待它。如果另一个线程块需要重发自身的拷贝或消费数据，就必须通过其他途径（例如分布式共享内存 Distributed Shared Memory）获悉拷贝是否完成以及是否上报了哨兵。

## 4.6.8 实践指南（Guidelines）

以下要点概括了该技术的适用边界与常见错误来源。

**适用场景（Applicability）：** 细粒度同步可以缩短核函数之间的交接延迟，特别适用于短核函数依赖链——此时消费者线程块可以在生产者尾波线程块仍在执行时提前启动。对于耗时较长、受限于算力或带宽吞吐量（Throughput-Bound）的核函数，该技术带来的收益微乎其微，却依然需要付出缓冲区初始化的额外开销。

**哨兵泄漏（Leaked sentinels）：** 如果消费者拷贝所依赖的任意位置始终残留哨兵值——例如未被写入的填充区域（参见第 4.6.4.6 节），或者在以 NaN 作为哨兵时写出了 NaN 结果（参见第 4.6.4.3 节）——消费者将会陷入死锁挂起（Hang）。在调试阶段，可在重试循环中设置一个足够宽松的最大重发次数并在超限时触发陷阱（Trap），从而将静默挂起转化为可被主机端观测的运行时错误。

**缺失初始化（Missing initialization）：** 如果缓冲区在每次使用前未重新初始化为哨兵值，程序往往不会挂起，而是直接产生错误结果——拷贝面对残留的旧数据不会触发任何报告，消费者会将其误判为已就绪的新数据。
