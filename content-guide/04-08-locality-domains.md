在单裸片（Monolithic Die）GPU 时代，程序员通常将一张 GPU 视为**均匀内存访问（Uniform Memory Access，UMA）**设备：任意 SM 访问全局显存中任意地址的带宽与延迟近似一致。然而，当芯片面积触及光刻机曝光极限（Reticle Limit，约 $858\text{ mm}^2$）后，以 **NVIDIA Blackwell（B200 / GB200）** 为代表的新一代数据中心 GPU 转向了**双裸片/芯粒（Dual-Die / Chiplet）封装架构**——两颗满尺寸计算裸片通过超高带宽封装内互连（如 10 TB/s 的 NV-HBI）拼接为单一逻辑 CUDA 设备。硬件层面由此在单张 GPU 内部演化出了 **片上 NUMA（NUMA-on-GPU）** 拓扑特征。

**局部性域（Locality Domains）**正是 CUDA 面向多裸片/分区架构引入的一等编程抽象：它通过统一的零基 `localityDomainId`，将**绿色上下文（Green Contexts）的 SM 划分能力**与**流定序内存池（Stream-Ordered Memory Pools）/ Driver VMM 的显存物理放置能力**锚定在同一个硬件域内，使计算与数据驻留在同一颗裸片的 L2 与 HBM 通道上，从而消除跨裸片互连瓶颈并收敛核函数尾延迟。

## 1. 硬件根源：双裸片 GPU 的片上 NUMA 与互连不对称性

理解 Locality Domains 为何必要，必须先看清多裸片 GPU（以双 Die Blackwell GPU 为典型参考）的物理微架构拓扑。尽管对驱动和程序员暴露为单个 `deviceId` 与统一的 64 位虚拟地址空间，物理上两颗 Die 各自拥有独立的 GPC/SM 阵列、独立的 L2 缓存分区（L2 Slice / Partition）以及直连的 HBM 堆叠与内存控制器：

```text
+======================================================================================+
|                    Single Logical CUDA Device (e.g., Dual-Die GPU)                   |
|                                                                                      |
|  +------------------------------------+      +------------------------------------+  |
|  |      Locality Domain 0 (Die 0)     |      |      Locality Domain 1 (Die 1)     |  |
|  |                                    |      |                                    |  |
|  |  +------------------------------+  |      |  +------------------------------+  |  |
|  |  |  SM Array (GPC 0..K)         |  |      |  |  SM Array (GPC K+1..2K)      |  |  |
|  |  |  - Stable SMs (guaranteed)   |  |      |  |  - Stable SMs (guaranteed)   |  |  |
|  |  |  - Supplemental SMs (opt.)   |  |      |  |  - Supplemental SMs (opt.)   |  |  |
|  |  +--------------+---------------+  |      |  +--------------+---------------+  |  |
|  |                 | Local Crossbar   |      |                 | Local Crossbar   |  |
|  |                 v                  |      |                 v                  |  |
|  |  +------------------------------+  | NV-  |  +------------------------------+  |  |
|  |  |  Local L2 Cache Partitions   |<=| HBI  |=>|  Local L2 Cache Partitions   |  |  |
|  |  |  (Low Latency, Full BW)      |  |Bridge|  |  (Low Latency, Full BW)      |  |  |
|  |  +--------------+---------------+  |      |  +--------------+---------------+  |  |
|  |                 | Local Memory Ctl |      |                 | Local Memory Ctl |  |
|  |                 v                  |      |                 v                  |  |
|  |  +------------------------------+  |      |  +------------------------------+  |  |
|  |  |  Local HBM Stacks (Die 0)    |  |      |  |  Local HBM Stacks (Die 1)    |  |  |
|  |  |  e.g., 4x HBM3e (~4 TB/s)    |  |      |  |  e.g., 4x HBM3e (~4 TB/s)    |  |  |
|  |  +------------------------------+  |      |  +------------------------------+  |  |
|  +------------------------------------+      +------------------------------------+  |
+======================================================================================+
   Local Hit Path  : SM(Die 0) -> Local L2(Die 0) -> Local HBM(Die 0)   [最低延迟, 无跨 Die 跳]
   Remote Miss Path: SM(Die 0) -> Local Crossbar -> NV-HBI Bridge -> Remote L2/HBM(Die 1)
                     [额外跨 Die 延迟 + 消耗双向桥接带宽 + 触发跨 Die 一致性流量]
```

尽管 NV-HBI（NV High-Bandwidth Interface）等片间互连在封装级提供了极高的硬件带宽并维持全局缓存一致性，但在物理电路层面仍然存在不可消除的**三重不对称性**：

1. **访问延迟不对称（Latency Asymmetry）**：Die 0 上的 SM 访问本地 L2/HBM 仅经过片内交叉开关（Crossbar）；一旦访存地址映射在 Die 1 的 HBM 上，请求必须穿越跨 Die 桥接链路（NV-HBI）并经由远端 L2 分区及内存控制器往返，引入额外的跨 Die 往返延迟 $\Delta L_{\text{bridge}}$。
2. **带宽争用与桥接瓶颈（Bandwidth & Congestion Asymmetry）**：设每颗 Die 的本地 HBM 聚合带宽为 $B_{\text{local}}$，跨 Die 互连单向有效带宽为 $B_{\text{x-die}}$。当大量带宽受限（Memory-Bound）核函数同时产生跨 Die 访存时，不仅跨 Die 链路可能率先饱和，还会与另一颗 Die 的本地流量争抢远端 L2 切片端口与 HBM 控制器队列。
3. **尾延迟放大（Tail Latency Inflation）**：即使平均延迟仅上升 $15\%\text{–}30\%$，在流式或同步密集型核函数（如 FlashAttention、GEMV、AllReduce 融合核）中，如果部分线程块（CTA）恰好被调度到远端 Die，这些 CTA 的执行时间会拖长整个 Grid 或 Barrier 的完成时间，形成显著的**长尾效应（Straggler Effect）**。

### 1.1 定量性能模型：为什么“只局部化一端”通常无效？

设某带宽受限工作负载需要从全局显存读取总数据量 $V$，均匀切分到双 Die GPU 的两颗裸片并行执行（每颗 Die 承担 $V/2$）。记单颗 Die 的访存请求中，命中本 Die 本地 HBM 的比例为局部命中率 $\alpha \in [0, 1]$，跨 Die 远端访问比例为 $1 - \alpha$。

则单颗 Die 产生的本地访存量为 $\alpha (V/2)$，跨 Die 发出/接收的远端访存量为 $(1-\alpha)(V/2)$。在对称负载下，单颗 Die 的有效访存受限于两个硬件瓶颈：

1. **本地 HBM 端口总吞吐**：每颗 Die 的 HBM 既要服务本 Die 的本地请求 $\alpha (V/2)$，也要服务对端 Die 经由桥接发来的远端请求 $(1-\alpha)(V/2)$，总量为 $V/2$，耗时下界为 $\frac{V/2}{B_{\text{local}}}$。
2. **跨 Die 互连单向带宽**：单方向穿越 NV-HBI 的流量为 $(1-\alpha)(V/2)$，耗时下界为 $\frac{(1-\alpha)V/2}{B_{\text{x-die}}}$。

同时，平均单次全局内存访问延迟为：

$$\bar{L}(\alpha) = \alpha L_{\text{local}} + (1 - \alpha)\bigl(L_{\text{local}} + \Delta L_{\text{bridge}}\bigr) = L_{\text{local}} + (1 - \alpha)\Delta L_{\text{bridge}}$$

根据 **利特尔定律（Little's Law）**，为将硬件带宽 $B_{\text{eff}}$ 跑满，SM 上必须维持的最小在途访存字节数（In-Flight Bytes）满足：

$$\text{Bytes}_{\text{in-flight}} \ge B_{\text{eff}} \times \bar{L}(\alpha)$$

由此可以清晰推导出**三种常见部署策略的本质差异**：

| 放置策略 | 本地命中率 $\alpha$ | 跨 Die 流量占比 $1-\alpha$ | 平均访问延迟 $\bar{L}$ | 工程表现与根因 |
| --- | --- | --- | --- | --- |
| **默认无局部化**（全卡分配 + 默认上下文） | 约 $0.5$（地址交错/随机分布） | 约 $50\%$ | $L_{\text{local}} + 0.5\Delta L_{\text{bridge}}$ | 一半流量穿越 NV-HBI；需更高占用率掩盖延迟，且 CTA 间完成时间方差大 |
| **仅局部化计算**（或仅局部化显存） | $0.5$（甚至最差 $0.0$） | $50\%$（甚至 $100\%$） | $L_{\text{local}} + (0.5 \sim 1.0)\Delta L_{\text{bridge}}$ | 若只绑 SM 到 Die 0 但数据用 `cudaMalloc` 交错分布，仍有 $50\%$ 远端访问；若数据恰落在 Die 1，则退化为 $100\%$ 远端访问，**反而比默认更慢** |
| **计算 + 显存协同局部化**（同 ID 绑定） | $\approx 1.0$ | $\approx 0\%$ | $L_{\text{local}}$ | 全部请求止步于本 Die L2/HBM，零跨 Die 桥接拥塞，所需在途字节数最小、尾延迟最紧 |

<div class="callout" markdown="1">
<strong>核心工程定律（Co-Location Principle）</strong>：官方第 4.8.5 节明确指出“仅局部化计算或仅局部化显存通常无法带来性能收益”。在双 Die GPU 上，只有当 <strong>Green Context 的 SM 集合</strong>与<strong>Memory Pool / VMM 的物理显存</strong>绑定到<strong>相同的 `localityDomainId`</strong> 时，$\alpha \to 1$ 才成立。若核函数必须跨越多个局部性域访问共享大张量，则跨 Die 流量本质上不可消除，必须通过 Nsight Compute 实测 `L2 / HBM` 延迟与跨 Die 吞吐，评估计算局部化是否真正有收益。
</div>

## 2. 计算局部化机制深剖：Floorsweeping、补充 SM 与切分优先级

CUDA 并没有为局部性域发明一套孤立的调度机制，而是将其精准复用在 **4.7 节绿色上下文（Green Contexts）** 的 `cudaDevSmResourceSplit` 资源切分体系中。理解这一层 API 的关键，在于理解芯片制造工艺中的 **晶圆缺陷屏蔽（Floorsweeping / Binning）** 如何映射到软件抽象。

### 2.1 为什么存在“稳定 SM（Stable SMs）”与“补充 SM（Supplemental SMs）”？

在超大面积双裸片芯片的量产中，由于晶圆随机缺陷，Die 0 与 Die 1 上实际完好且被启用的 SM 数量未必完全对称（例如：物理设计每 Die 80 个 SM，某颗良品芯片经 Floorsweeping 后 Die 0 剩余 74 个完好 SM，Die 1 剩余 76 个完好 SM；或者跨不同批次/同型号 GPU 存在轻微差异）。

CUDA 通过两层概念优雅地解决了“确定性负载均衡”与“榨干全部硅片算力”之间的矛盾：

- **稳定 SM 数（`cudaDevAttrLocalityDomainMultiprocessorCount`）**：整张卡上**每一个**局部性域都保证至少拥有的 SM 数量下界（例如上例中的 `74`）。只要请求不超过该值，跨不同 Domain 切分即可得到严格对称的算力分区，避免同构并行任务出现负载倾斜。
- **补充 SM（Supplemental SMs）**：某个局部性域在稳定 SM 之外多出来的本地 SM（例如上例中 Die 1 额外的 `2` 个 SM）。它们与稳定 SM **物理位于同一颗 Die，享有完全相同的本地 HBM 邻近性优势**，只是数量在各 Domain 之间、甚至不同机器的同款 GPU 之间可能不同。

### 2.2 `cudaDevSmResourceSplit` 标志位与约束矩阵

在调用 `cudaDevSmResourceSplit` 切分局部化 SM 分组时，`cudaDevSmResourceGroupParams` 的字段组合决定了硬件分配器的精确行为。下表汇总了所有关键约束与边界陷阱：

| 配置组合 | `smCount` | 行为与分配策略 | 常见陷阱与注意事项 |
| --- | --- | --- | --- |
| `flags = LocalityDomainId`<br>`localityDomainId = i` | `0`（发现模式） | 探测 Domain `i` 中**稳定 SM** 的可用数量并回写 `params.smCount`；若 `result == nullptr` 则仅 Dry Run 不创建资源 | 必须对整个 `params` 结构体执行**零初始化**（`params = {}`），否则未初始化字段会触发无效参数错误 |
| `flags = LocalityDomainId \| SupplementalSms`<br>`localityDomainId = i` | `0` 或正整数 | 计入 Domain `i` 的**稳定 SM + 补充 SM** 并集；可一次性拿满该 Die 全部本地算力 | 各 Domain 拿到的 SM 数量可能不相等；对需要按 SM 数量静态划分 Grid 的持久化核函数，应分别记录每个 Domain 的 `totalLocalizedSms` |
| `flags = LocalityDomainId`<br>`localityDomainId = LocalityDomainIdAny` | 正整数或 `0` | 从输入资源覆盖的**任意**局部性域的并集中抽取 SM，但**明确排除补充 SM** | 适用于不在乎落在哪颗 Die、仅希望保证对称稳定 SM 池的场景 |
| `flags = LocalityDomainId \| Backfill`<br>`localityDomainId = i` | 正整数 $N$ | **三级瀑布回填**：<br>1. 优先用 Domain `i` 稳定 SM<br>2. 不足则用 Domain `i` 补充 SM<br>3. 仍不足则从**其他 Domain** 借调 SM | **隐蔽陷阱**：若 Domain `i` 一个 SM 都没有，返回 `cudaErrorInvalidResourceConfiguration`；若借调了跨 Die SM，输出资源的 `result.sm.localityDomainId` **仍然只报告最初请求的 `i`**，不会标明混入了跨 Die SM！ |
| `coscheduledSmCount > 0` | 任意合法值 | 仅挑选满足指定线程块簇（Cluster）协同调度能力的局部化 SM | 当 `coscheduledSmCount == 0` 时不加限制以获取最大 SM 数，后续可用 `cudaOccupancyMaxPotentialClusterSize` 查询实际簇上限 |

<div class="callout" markdown="1">
<strong>工程排错要点（Descriptor 合并与 Backfill 审计）</strong>：<br>
1. **合并限制**：使用 `cudaDevResourceGenerateDesc` 将多个 `cudaDevResource` 合并进同一个描述符时，各 SM 资源的 `flags` 与 `localityDomainId` 必须**完全一致**，否则描述符生成失败。<br>
2. **禁止静默跨 Die 泄漏**：对性能极其敏感的局部化工作负载（例如双 Die 分片推理或本地缓存敏感算子），建议在构建阶段**关闭 `Backfill`**，改用发现模式先探测 `availableSms`（或含 `SupplementalSms` 的 `totalLocalizedSms`），显式按实测数量切分，防止静默借调远端 SM 导致难以定位的尾延迟抖动。
</div>

### 2.3 一次切分（Single Split）保证域间 SM 严格不重叠

在 4.8.2.6 节的官方范式中，构建所有局部性域的流时，不是在循环里反复调用 `cudaDevSmResourceSplit`，而是将 `params[0..D-1]` 数组**一次性传入单次 `cudaDevSmResourceSplit` 调用**：

```text
Input: smResource (Full Device SM Pool)
         │
         ▼  Single call: cudaDevSmResourceSplit(result.data(), D, &smResource, &remainder, 0, params.data())
         ├──► result[0] (Domain 0 SMs, non-overlapping) ──► Desc 0 ──► GreenCtx 0 ──► localizedStreams[0]
         ├──► result[1] (Domain 1 SMs, non-overlapping) ──► Desc 1 ──► GreenCtx 1 ──► localizedStreams[1]
         └──► remainder (Optional: unused / supplemental SMs for auxiliary background work)
```

这样做有两个工程价值：一是单次调用在驱动内部原子化完成资源分区，严格保证 `result[0..D-1]` 彼此完全互斥、零 SM 重叠；二是任何未分配的剩余 SM（例如未启用 `SupplementalSms` 时多出的补充 SM，或刻意预留的 SM）都会被干净地收集到 `remainder` 参数中，可用于创建独立的后台通信或预处理 Green Context。

## 3. 显存局部化体系：Memory Pools vs Driver VMM vs 传统分配器

在显存侧，CUDA 用 `cudaMemLocationTypeDeviceLocalityDomain`（Driver API 为 `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`）加上二元组 `(deviceId, localityDomainId)` 来指明物理页必须分配在目标 Die 直连的 HBM 上。

### 3.1 各类显存分配机制的局部化支持矩阵

| 分配机制 | API 入口 | 是否支持局部化 | 访问控制粒度 | 适用工程场景 |
| --- | --- | --- | --- | --- |
| **流定序内存池**（Runtime API） | `cudaMemPoolCreate` + `cudaMallocFromPoolAsync` | **支持**（`cudaMemAllocationTypePinned` + `cudaMemLocationTypeDeviceLocalityDomain`） | 随内存池访问设置与流上下文 | 绝大多数应用与深度学习框架的动态张量分配、局部化 Scratchpad 缓冲 |
| **虚拟内存管理 VMM**（Driver API） | `cuMemCreate` + `cuMemAddressReserve` + `cuMemMap` | **支持**（`CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`） | `cuMemSetAccess` 为**整张设备粒度**（非单 Domain 隔离） | 框架自定义显存分配器（如 PyTorch/vLLM 显存池）、超大规模连续虚拟地址映射跨双 Die 分段物理页 |
| **传统 `cudaMalloc`** | `cudaMalloc` / `cudaMallocPitch` | **不支持** | 全设备 | 遗留代码若无法迁移，可通过 **MPS MLOPart 模式**透明局部化 |
| **统一内存（Managed Memory）** | `cudaMallocManaged`、`cudaMemPrefetchAsync`、`cudaMemAdvise` | **不支持**（传入局部性域位置将直接返回 `CUDA_ERROR_NOT_SUPPORTED`） | 全设备/主机统一页迁移 | 与显式 Locality Domains 互斥，不可混用局部性域定位提示 |

### 3.2 VMM 的“整卡访问权限 + 分域物理放置”妙用

仔细阅读 4.8.3.2 节中一个极具系统设计深意的技术细节：

> 通过 `cuMemSetAccess` 设置的访问权限以**整张设备（Full Device）**为粒度生效，而非单个局部性域。

这意味着在硬件页表与 MMU 层面，**局部性域实现的是物理页放置（Placement / Affinity），而不是地址空间隔离（Isolation）**！这一特性在 HPC 与大模型系统中非常有用：

- **常规热路径**：Domain 0 的核函数读写映射在 Domain 0 物理页上的分片数据，Domain 1 的核函数读写 Domain 1 物理页上的分片数据，双方均享有 $100\%$ 本地 HBM 带宽与最低延迟。
- **边界交换 / Halo Exchange / 跨 Die 归约**：借助 VMM，框架甚至可以将 Domain 0 的物理块和 Domain 1 的物理块分别 `cuMemMap` 到一段**连续的设备虚拟地址空间** `[base, base + S)` 与 `[base + S, base + 2S)` 中。当需要执行跨 Die 的边界数据交换或最终 Reduce 时，Domain 0 的 SM 无需任何显式 `cudaMemcpy` 或额外权限申请，即可直接通过统一指针经由 NV-HBI 读取 Domain 1 的少量边界数据。

### 3.3 运行时放置审计（Placement Verification）

在复杂的多库协同（如自研核函数 + cuBLAS + 自定义 Allocator）环境中，务必在调试与性能回归测试中验证指针确实落在了预期的局部性域上，避免因传入默认内存池而退化为非局部化分配：

- **查内存池**：`cudaMemPoolGetAttribute(pool, cudaMemPoolAttrLocalityDomainId, &domainId)`（未局部化返回 `-1`）。
- **查任意设备指针**：`cudaPointerGetAttributes(&attrs, ptr)`，检查 `attrs.localityDomainOrdinal`（未局部化返回 `-1`）。

## 4. 并发编排范式：Fork/Join 与 CUDA Graphs 的执行绑定语义

将单卡双 Die 当作对称并行工作单元使用时，最经典的软件编排架构是 **Fork/Join 并行区**，并可进一步升级为 **CUDA Graph** 以消除主机端发射延迟。

### 4.1 Fork/Join 执行拓扑与关键工程细节

```text
parentStream (Primary / Coordinating Stream)
  │
  ├── [produceInputs]  (全卡数据准备 / 划分偏移计算)
  ├── cudaEventRecord(forkEvent)  <-- 使用 cudaEventDisableTiming 消除时间戳回写开销
  │
  ├─────────────────────────┬─────────────────────────┐
  │ (wait forkEvent)        │ (wait forkEvent)        │
  ▼                         ▼                         ▼
localizedStreams[0]       localizedStreams[1]       ... (Domain i)
[GreenCtx: Domain 0 SMs]  [GreenCtx: Domain 1 SMs]
  │                         │
  ├── [processPartition 0]  ├── [processPartition 1]
  │    (读写 Pool 0 显存)    │    (读写 Pool 1 显存)
  ├── record(joinEvents[0]) ├── record(joinEvents[1])
  │                         │
  ├─────────────────────────┘
  │ (parentStream waits on joinEvents[0..D-1])
  ▼
parentStream
  ├── [consumeResults] (跨 Die 汇总 / 最终规约)
```

在实现该模式时，有三条必须严格遵守的工程规范：

1. **禁用事件计时**：创建 `forkEvent` 与 `joinEvents[i]` 时，务必使用 `cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)`。默认创建的 CUDA Event 会强制 GPU 命令处理器在执行到该点时向系统内存写入高精度硬件时间戳，引入不必要的微秒级同步气泡；关闭计时后，事件退化为纯硬件依赖信号量。
2. **严格遵守销毁顺序（Lifetime Ordering）**：回收资源时必须按“**先释放异步显存与同步 -> 再销毁局部化流（`cudaStreamDestroy`） -> 最后销毁绿色上下文（`cudaExecutionCtxDestroy`）与内存池（`cudaMemPoolDestroy`）**”的逆序执行，防止销毁上下文时仍有隶属流存活导致悬空句柄或未定义行为。
3. **CUDA Graph 的节点级上下文固化特性**：
   - **流捕获模式（Stream Capture）**：只要在 `parentStream` 上开启捕获，并让 `localizedStreams[i]` 通过 `cudaStreamWaitEvent(localizedStreams[i], forkEvent)` 建立依赖，这些局部化子流就会自动并入同一张捕获图；**结束捕获前，所有参与的子流必须通过 `joinEvents[i]` 重新汇合回 `parentStream`**，否则 `cudaStreamEndCapture` 会返回错误（悬空分支）。
   - **显式构图模式（Manual Graph Construction）**：通过 `cudaGraphAddNode` 填充 `cudaGraphNodeParams`（`type = CU_GRAPH_NODE_TYPE_KERNEL`），并将 `params.kernel.ctx = localizedContexts[i]` 显式绑定到核函数节点。
   - **关键执行语义**：无论采用流捕获还是显式构图，**绿色上下文的 SM 局部性限制是永久固化在 Graph Kernel Node 内部的**。当后续调用 `cudaGraphLaunch(graphExec, launchStream)` 在任意一条普通流（例如默认流或另一条高优先级流）上回放该图时，`launchStream` **只决定该图与前后任务的时序先后，绝不会覆盖或稀释图内各节点原本绑定的局部化 SM 集合**！

## 5. 部署兼容性矩阵：何时报告 `localityDomainCount == 1`？

官方文档明确强调：**绝不能按 GPU 型号硬编码局部性域数量**。即便同一块双 Die Blackwell GPU，在不同的虚拟化、容器与调度配置下，驱动暴露的 `cudaDevAttrLocalityDomainCount` 也会动态变化：

| 运行环境 / 系统配置 | `cudaDevAttrLocalityDomainCount` 报告值 | 底层机理与工程应对策略 |
| --- | --- | --- |
| **Linux 裸金属 / 容器直通（多 Die GPU）** | 等于物理裸片/分区数（如双 Die GPU 为 `2`） | 完整支持 Locality Domains API，建议结合 Green Contexts + Localized Memory Pools 协同局部化 |
| **单裸片 GPU（如 H100 / A100）** | `1` | Locality Domains API **完全兼容可用**，无需写两套分支代码；针对 Domain `0` 操作等价于整卡执行 |
| **vGPU / MIG / NUMA 模式设备** | `1` | 硬件资源已在更低层级被虚拟化切分或按 NUMA 节点暴露，设备内部不再细分局部性域 |
| **Windows 平台（WDDM / TCC）** | `1` | 当前 Windows CUDA 驱动不支持显式局部性域划分，统一回退为单域 |
| **MPS 静态分区（Static Partitioning）** | `1` | MPS 静态分区将整张设备作为单一局部性域暴露给客户端进程 |
| **MPS MLOPart 模式** | 每个暴露出的逻辑设备均报告 `1` | **重要区分**：MLOPart 在驱动/服务层直接将每个局部性域切分为独立的逻辑 CUDA 设备呈现给进程！因此依赖传统 `cudaMalloc` 无法修改源码的遗留应用，可以通过开启 MPS MLOPart + 多进程（MPI/多卡模式）**零代码改动**获得单 Die 局部化收益 |
| **CUDA Checkpoint / Restore** | 恢复后可能失去原局部化保证 | 若检查点被恢复到另一台物理拓扑或状态不同的 GPU 设备上，局部化绿色上下文的亲和性不被保证，可能导致恢复后吞吐下降；长期训练/推理框架需考虑恢复后的拓扑重探测或重建策略 |

<div class="callout" markdown="1">
<strong>架构选型决策：显式 Locality Domains vs MPS MLOPart</strong><br>
- 如果你的系统是<strong>单进程细粒度协同架构</strong>（例如需要共享统一虚拟地址空间、频繁低延迟 Fork/Join 或局部归约、动态调节 SM 配额），选择<strong>显式 Locality Domains + Green Contexts + Localized Memory Pool / VMM</strong>。<br>
- 如果你的系统是<strong>传统多进程数据并行或依赖第三方闭源库（内部硬编码 `cudaMalloc`）</strong>，无法替换分配器，则直接部署 <strong>MPS MLOPart 模式</strong>，把双 Die GPU 当作两张独立的单域设备运行进程级并行，是投入产出比最高的工程路径。
</div>

---

## 6. 深度推导与工程实战自测

{% details 深度推导 1：双 Die GPU 的跨 Die 带宽上限、平均延迟与 Little's Law 驻留字节数计算 %}

### 题目描述

考虑一颗理想化的双裸片（Dual-Die）GPU，包含 `localityDomainCount = 2` 个对称局部性域（Die 0 与 Die 1），硬件参数如下：
- 每颗 Die 的本地 HBM3e 有效带宽：$B_{\text{local}} = 4.0\text{ TB/s}$（整卡聚合 $8.0\text{ TB/s}$）。
- 跨 Die 互连桥接（NV-HBI）单方向持续有效数据载荷带宽：$B_{\text{x-die}} = 2.0\text{ TB/s}$（双向合计 $4.0\text{ TB/s}$）。
- 本地 HBM 访存平均往返延迟：$L_{\text{local}} = 450\text{ ns}$。
- 跨 Die 远端访存额外桥接往返延迟：$\Delta L_{\text{bridge}} = 180\text{ ns}$（即远端访存总延迟 $630\text{ ns}$）。

现有一个纯带宽受限的流式核函数（例如逐元素向量变换 $y_i = f(x_i)$），整卡总访存量 $V = 16\text{ GB}$，计算任务均分到两颗 Die 上同时执行（每颗 Die 负责处理 $8\text{ GB}$ 访存量）。请定量对比以下三种部署场景的**整卡有效带宽**、**理论最小执行时间**、**平均访存延迟**以及**单颗 Die 为跑满带宽所需的最小在途字节数（Little's Law）**：

1. **场景 A（协同局部化）**：Die 0 仅访问本地 Pool 0，Die 1 仅访问本地 Pool 1（$\alpha = 1.0$）。
2. **场景 B（默认无局部化）**：使用 `cudaMalloc` 跨双 Die 均匀交错分配，SM 自由调度（$\alpha = 0.5$）。
3. **场景 C（错误局部化——只绑一端且错位）**：通过 Green Context 将计算固定在 Die 0，但误将全部工作集分配在 Die 1 的本地内存池中（$\alpha = 0.0$，且单 Die 承担本应属于该 Die 的 $8\text{ GB}$ 流量）。

---

### 逐步解答与推导

#### 1. 场景 A：完全协同局部化（$\alpha = 1.0$）

- **跨 Die 流量**：每颗 Die 的跨 Die 流量为 $(1 - 1.0) \times 8\text{ GB} = 0\text{ GB}$。
- **单 Die 最小耗时**：仅受本地 HBM 带宽限制：
  $$T_A = \frac{8\text{ GB}}{4.0\text{ TB/s}} = \frac{8\text{ GB}}{4000\text{ GB/s}} = 2.0\text{ ms}$$
- **整卡有效带宽**：
  $$B_{\text{eff}, A} = \frac{16\text{ GB}}{2.0\text{ ms}} = 8.0\text{ TB/s} \quad (100\%\text{ 理论峰值})$$
- **平均访存延迟**：
  $$\bar{L}_A = 450\text{ ns}$$
- **单 Die 最小在途字节数（Little's Law）**：
  $$\text{Bytes}_{\text{in-flight}, A} = B_{\text{local}} \times \bar{L}_A = 4.0 \times 10^{12}\text{ B/s} \times 450 \times 10^{-9}\text{ s} = 1.80\text{ MB}$$

#### 2. 场景 B：默认交错分布（$\alpha = 0.5$）

- **流量分解**：每颗 Die 发起 $8\text{ GB}$ 访存，其中 $4\text{ GB}$ 命中本地 HBM，另外 $4\text{ GB}$ 经 NV-HBI 发往对端 Die。同时，本 Die 的 HBM 也要响应对端 Die 发来的 $4\text{ GB}$ 远端请求，因此单 Die 的 HBM 总吞吐量仍为 $4 + 4 = 8\text{ GB}$。
- **瓶颈判定**：
  - 本地 HBM 端口耗时：$\frac{8\text{ GB}}{4.0\text{ TB/s}} = 2.0\text{ ms}$。
  - 单向跨 Die 桥接耗时：$\frac{4\text{ GB}}{2.0\text{ TB/s}} = 2.0\text{ ms}$。
  $$T_B = \max(2.0\text{ ms},\; 2.0\text{ ms}) = 2.0\text{ ms}$$
  （注：此处恰处于跨 Die 桥接带宽的临界饱和点；若跨 Die 有效带宽低于本地 HBM 的 $50\%$，例如 $B_{\text{x-die}} = 1.6\text{ TB/s}$，则 $T_B$ 会立刻恶化至 $\frac{4\text{ GB}}{1.6\text{ TB/s}} = 2.5\text{ ms}$，整卡带宽暴跌 $20\%$！）
- **平均访存延迟**：
  $$\bar{L}_B = 0.5 \times 450 + 0.5 \times 630 = 540\text{ ns} \quad (+20\%)$$
- **单 Die 最小在途字节数**：
  $$\text{Bytes}_{\text{in-flight}, B} = 4.0 \times 10^{12} \times 540 \times 10^{-9} = 2.16\text{ MB} \quad (+20\%)$$
  **工程启示**：即使在桥接带宽勉强未饱和的理想情况下，默认无局部化仍需要多出 **$20\%$ 的在途访存并发度（更高的寄存器/Warp 占用率或指令级并行 ILP）** 才能打满同一带宽！对于寄存器受限（低 Occupancy）的复杂算子（如高维 Stencil、大 Tile GEMM 尾块、稀疏 Gather），这多出的 $20\%$ 延迟无法被掩盖，会直接转化为真实的端到端性能损失。

#### 3. 场景 C：只局部化一端且错位（$\alpha = 0.0$）

- **流量分解**：Die 0 发起的 $8\text{ GB}$ 请求全部穿越单向 NV-HBI 到达 Die 1 的 HBM。
- **单 Die 最小耗时**：受单向跨 Die 桥接严峻限制：
  $$T_C = \max\!\left(\frac{8\text{ GB}}{4.0\text{ TB/s}},\; \frac{8\text{ GB}}{2.0\text{ TB/s}}\right) = \max(2.0\text{ ms},\; 4.0\text{ ms}) = 4.0\text{ ms}$$
- **单 Die 有效带宽暴跌至 $2.0\text{ TB/s}$（损失 $50\%$）**，且平均延迟飙升至 $630\text{ ns}$（$+40\%$）。

#### 核心结论

协同局部化同时在**带宽下界（避免触及跨 Die 桥接上限）**与**延迟下界（降低 Little's Law 所需 Occupancy 门槛并消除 CTA 间尾延迟方差）**两个维度带来收益；而错位的局部化反而会人为制造 $100\%$ 跨 Die 流量，成为最差的反模式。
{% enddetails %}

{% details 工程实战 2：编写具备 Floorsweeping 自适应、放置校验与 CUDA Graph 捕获的 Locality Domain 运行时封装 %}

### 题目描述

请设计并写出一段完整的生产级 CUDA C++ 局部化执行引擎初始化与执行代码，满足以下全部工程约束：
1. 动态查询 `cudaDevAttrLocalityDomainCount` 与 `cudaDevAttrLocalityDomainMultiprocessorCount`，确保在单域 GPU（或 MIG/Windows 环境）与多域双 Die GPU 上使用**同一份代码无缝运行**。
2. 利用发现模式（Discovery Mode）并启用 `cudaDevSmResourceGroupLocalityDomainSupplementalSms` 榨干每个局部性域的全部本地 SM（含补充 SM），同时**严格禁止 `Backfill`** 以杜绝静默跨 Die 借调。
3. 为每个域创建对应的局部化内存池，并通过 `cudaPointerGetAttributes` 执行运行时断言校验，确保分配出的指针的 `localityDomainOrdinal` 与目标域 ID 严格相等。
4. 使用 **禁用计时的事件** 组织 Fork/Join 模式，并将其**完整捕获为 CUDA Graph** 进行零开销回放；同时在析构时严格按正确生命周期顺序释放所有句柄。

---

### 参考实现与避坑逐行解析

```cpp
#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err__));                              \
            std::abort();                                                    \
        }                                                                    \
    } while (0)

__global__ void produceInputs(float* globalMeta, int n);
__global__ void processPartition(float* localBuf, int n, int domainId);
__global__ void consumeResults(float* globalMeta, int n);

struct LocalizedDomainRuntime {
    int device = 0;
    int domainCount = 0;
    int stableSmsPerDomain = 0;

    std::vector<unsigned int> actualSmsPerDomain;
    std::vector<cudaExecutionContext_t> contexts;
    std::vector<cudaStream_t> streams;
    std::vector<cudaMemPool_t> pools;
    std::vector<cudaEvent_t> joinEvents;

    cudaStream_t parentStream = nullptr;
    cudaEvent_t forkEvent = nullptr;

    void init(int devId) {
        device = devId;
        CUDA_CHECK(cudaSetDevice(device));

        // 1. 动态发现拓扑，严禁按卡型硬编码（兼容单域/MIG/Windows）
        CUDA_CHECK(cudaDeviceGetAttribute(&domainCount,
            cudaDevAttrLocalityDomainCount, device));
        CUDA_CHECK(cudaDeviceGetAttribute(&stableSmsPerDomain,
            cudaDevAttrLocalityDomainMultiprocessorCount, device));

        actualSmsPerDomain.resize(domainCount);
        contexts.resize(domainCount, nullptr);
        streams.resize(domainCount, nullptr);
        pools.resize(domainCount, nullptr);
        joinEvents.resize(domainCount, nullptr);

        // 2. 获取整卡 SM 资源池
        cudaDevResource fullSmResource {};
        CUDA_CHECK(cudaDeviceGetDevResource(device, &fullSmResource,
                                            cudaDevResourceTypeSm));

        // 3. 准备切分参数：使用 Discovery Mode + Supplemental SMs，
        //    刻意不启用 Backfill 以防跨 Die 静默借调！
        std::vector<cudaDevSmResourceGroupParams> params(domainCount);
        std::vector<cudaDevResource> splitResults(domainCount);
        for (int i = 0; i < domainCount; ++i) {
            params[i] = {}; // 必须全字段零初始化！
            params[i].flags = cudaDevSmResourceGroupLocalityDomainId |
                              cudaDevSmResourceGroupLocalityDomainSupplementalSms;
            params[i].localityDomainId = i;
            params[i].smCount = 0; // Discovery Mode：同时探测并全量分配本地 SM
        }

        // 单次原子切分，确保各域 SM 严格互斥不重叠
        CUDA_CHECK(cudaDevSmResourceSplit(
            splitResults.data(), domainCount,
            &fullSmResource, nullptr, 0, params.data()));

        // 4. 创建主协调流与禁用计时的 Fork 事件
        CUDA_CHECK(cudaStreamCreateWithFlags(&parentStream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&forkEvent, cudaEventDisableTiming));

        // 5. 为每个域创建 Green Context、局部化流、Join 事件与局部化内存池
        for (int i = 0; i < domainCount; ++i) {
            actualSmsPerDomain[i] = params[i].smCount; // 回写的实际本地 SM 数（含补充 SM）

            cudaDevResourceDesc_t desc {};
            CUDA_CHECK(cudaDevResourceGenerateDesc(&desc, &splitResults[i], 1));
            CUDA_CHECK(cudaGreenCtxCreate(&contexts[i], desc, device, 0));
            CUDA_CHECK(cudaExecutionCtxStreamCreate(
                &streams[i], contexts[i], cudaStreamNonBlocking, 0));
            CUDA_CHECK(cudaEventCreateWithFlags(
                &joinEvents[i], cudaEventDisableTiming));

            cudaMemPoolProps poolProps {};
            poolProps.allocType = cudaMemAllocationTypePinned;
            poolProps.location.type = cudaMemLocationTypeDeviceLocalityDomain;
            poolProps.location.localized.deviceId = device;
            poolProps.location.localized.localityDomainId = i;
            CUDA_CHECK(cudaMemPoolCreate(&pools[i], &poolProps));

            // 校验内存池属性
            int queriedDomain = -1;
            CUDA_CHECK(cudaMemPoolGetAttribute(
                pools[i], cudaMemPoolAttrLocalityDomainId, &queriedDomain));
            assert(queriedDomain == i);
        }
    }

    // 分配并运行时校验指针归属的局部性域
    float* allocVerifiedLocalBuffer(int domainId, size_t count) {
        float* ptr = nullptr;
        CUDA_CHECK(cudaMallocFromPoolAsync(
            &ptr, count * sizeof(float), pools[domainId], streams[domainId]));

        cudaPointerAttributes attrs {};
        CUDA_CHECK(cudaPointerGetAttributes(&attrs, ptr));
        assert(attrs.localityDomainOrdinal == domainId);
        return ptr;
    }

    // 捕获 Fork/Join 拓扑为可重复回放的 CUDA Graph
    cudaGraphExec_t captureForkJoinGraph(
        float* globalMeta, const std::vector<float*>& localBufs, int nPerDomain)
    {
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(parentStream, cudaStreamCaptureModeGlobal));

        produceInputs<<<16, 256, 0, parentStream>>>(globalMeta, nPerDomain);
        CUDA_CHECK(cudaEventRecord(forkEvent, parentStream));

        for (int i = 0; i < domainCount; ++i) {
            // 等待 forkEvent 会自动把 streams[i] 纳入当前 Graph 捕获！
            CUDA_CHECK(cudaStreamWaitEvent(streams[i], forkEvent));

            // 根据该域真实本地 SM 数配置 Grid（适配不对称 Floorsweeping）
            int gridDim = static_cast<int>(actualSmsPerDomain[i]) * 2;
            processPartition<<<gridDim, 256, 0, streams[i]>>>(
                localBufs[i], nPerDomain, i);

            CUDA_CHECK(cudaEventRecord(joinEvents[i], streams[i]));
        }

        // 必须让全部子流在 EndCapture 前汇合回 parentStream，否则捕获报错！
        for (int i = 0; i < domainCount; ++i) {
            CUDA_CHECK(cudaStreamWaitEvent(parentStream, joinEvents[i]));
        }

        consumeResults<<<16, 256, 0, parentStream>>>(globalMeta, nPerDomain);
        CUDA_CHECK(cudaStreamEndCapture(parentStream, &graph));

        cudaGraphExec_t graphExec = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        return graphExec;
    }

    void destroy() {
        // 严格逆序回收：先销毁事件与流，再销毁 Green Context 与内存池
        for (int i = 0; i < domainCount; ++i) {
            if (joinEvents[i]) CUDA_CHECK(cudaEventDestroy(joinEvents[i]));
            if (streams[i])    CUDA_CHECK(cudaStreamDestroy(streams[i]));
            if (contexts[i])   CUDA_CHECK(cudaExecutionCtxDestroy(contexts[i]));
            if (pools[i])      CUDA_CHECK(cudaMemPoolDestroy(pools[i]));
        }
        if (forkEvent)    CUDA_CHECK(cudaEventDestroy(forkEvent));
        if (parentStream) CUDA_CHECK(cudaStreamDestroy(parentStream));
    }
};
```

### 四个关键避坑点总结

1. **结构体零初始化陷阱**：`cudaDevSmResourceGroupParams` 包含 `coscheduledSmCount`、保留字段等成员；若未执行 `params[i] = {}`，栈上垃圾值会导致 `cudaDevSmResourceSplit` 失败或意外触发 Cluster 协同调度约束。
2. **不对称 Floorsweeping 的网格调度**：启用 `SupplementalSms` 后，Domain 0 与 Domain 1 的 `actualSmsPerDomain[i]` 可能不同（例如 `74` vs `76`）。使用 `params[i].smCount` 回写值动态设定每个分支的 `gridDim`（如 `2 * actualSmsPerDomain[i]`），既能满载全部本地硅片，又避免固定硬编码导致的 Wave 量化不均。
3. **Graph 回放的流解耦**：通过 `captureForkJoinGraph` 实例化出的 `cudaGraphExec_t`，即便随后提交到一条完全不同的默认流 `cudaGraphLaunch(graphExec, otherStream)` 上执行，`processPartition` 节点仍然严格固化在各自的 `contexts[i]`（即对应 Die 的本地 SM）上运行。
4. **生命周期逆序销毁**：必须先调用 `cudaStreamDestroy(streams[i])`，再调用 `cudaExecutionCtxDestroy(contexts[i])`；且在此之前必须确保所有从 `pools[i]` 异步分配的显存已 `cudaFreeAsync` 并完成同步，避免内存池销毁时存在未归还块引发资源泄漏或异步故障。
{% enddetails %}
