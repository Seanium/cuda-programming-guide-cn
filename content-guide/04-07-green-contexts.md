在现代大规模 GPU 集群与 AI 基础设施（AI Infra）中，**绿色上下文（Green Contexts，GC）** 已经成为单卡精细化算力调度与计算通信重叠的核心原语。在它出现之前，CUDA 开发者在**单个进程内部**几乎无法阻止一个占满整卡的重型核函数（如 Persistent GEMM 或长序列 Prefill Attention）阻塞延迟敏感型任务（如 NCCL 集合通信或低延迟 LLM Decode）。本精学指南将从硬件微架构（GPC/TPC 拓扑与非抢占式 CTA 调度）、四维隔离技术栈横向对比、SM 对齐与 Work Queue 底层机制，到 AI Infra 生产级集成与排障陷阱，带你彻底掌握绿色上下文的工程全貌。

## 1. 学习地图：为什么 Green Contexts 成为现代 AI Infra 的刚需？

在 CUDA 执行模型中，GPU 硬件调度器（GigaThread Engine）对线程块（CTA）采用的是**非抢占式波次调度（non-preemptive wave scheduling）**：一旦某个核函数的线程块被发射到 SM 上，除非该线程块执行完毕退出，否则其他高优先级核函数**无法强行将其逐出 SM**。

这一硬件特性在现代大模型训练与推理架构中引发了两类致命的尾延迟（tail latency）瓶颈：

1. **分布式训练中的计算-通信重叠（Compute–Communication Overlap）失效**：
   - 在张量并行（TP）、专家并行（EP / DeepEP）与流水线并行中，一个常见的设计是让一个流执行大矩阵乘（GEMM / FlashAttention），另一个流并发执行 **NCCL AllReduce / All-to-All** 通信核函数。
   - 现代 GEMM 核函数（如 CUTLASS Persistent GEMM）会发射恰好等于整卡 SM 数（例如 H100 为 132 个）的**常驻线程块（Persistent CTAs）**，每个 CTA 持续循环计算数百微秒至数毫秒才退出。此时即使把 NCCL 放在最高优先级的 CUDA 流上，NCCL 通信核函数依然会被彻底卡死在队列外，等待整个 GEMM 彻底结束，计算与通信被迫退化为串行执行！
   - 在没有绿色上下文的年代，工程师不得不侵入式修改每一个 GEMM/Attention 核函数源码（硬编码 `sm_count = 116`），或者依赖难以对接闭源 cuBLAS/cuDNN 库的魔改方案。而绿色上下文允许在**零修改任何核函数与闭源库代码**的前提下，直接从硬件层面划出 8–16 个专属 SM 给 NCCL，将其余 112–116 个 SM 限制给计算流。

2. **大模型推理中的 Prefill 与低延迟 Decode 同卡混部**：
   - 算力受限（compute-bound）的 Prefill 阶段与显存带宽受限（memory-bandwidth-bound）的 Decode 阶段对延迟的要求截然不同。若同进程混部时不限制 Prefill 的 SM 上限，突发到达的 Decode 请求（只需 16–24 个 SM 即可打满大部分带宽或满足极低 TPOT SLA）会被正在跑满整卡的 Prefill 核函数阻塞数毫秒。
   - 相比需要停机重切 GPU 的 **MIG** 或需要多进程通信与独立地址空间的 **MPS**，绿色上下文在**单进程同一虚拟地址空间（VA）内**直接共享 KV Cache 与模型权重显存指针，以微秒~毫秒级轻量开销即可划出专属的 Decode SM 池。

![绿色上下文核心动机：静态资源划分让延迟敏感任务 B 避免排队等待](/assets/images/green_contexts_motivation.png)

*图 45（官方动机图）：上方为无绿色上下文场景，重型核函数 A 占满 100% SM，导致延迟敏感任务 B 被迫等到 A 收尾（ramp down）才能启动；下方通过绿色上下文将 A 静态限制在 80% SM，为 B 永久保留 20% 空闲 SM，使 B 在发射瞬间立即启动并大幅提前完成。*

<div class="callout" markdown="1">
**核心工程洞察：Green Contexts 的本质是“确定性 SM 掩码 + 独立工作队列提示”**

绿色上下文并不是在 GPU 上虚拟出一张完整独立的新显卡，而是**复用了主上下文（Primary Context）的绝大部分重型状态（页表、显存分配空间、模块代码段）**，仅在硬件调度入口处附加两类轻量约束：
1. **静态物理 SM 位掩码（Static SM Bitmask）**：硬件分发器只允许该上下文的 CTA 调度到掩码标为 `1` 的物理 SM 上；
2. **工作队列隔离提示（Work Queue Balanced Scope）**：降低不同上下文的独立 CUDA 流因哈希冲突落入同一硬件队列而产生**伪依赖（false dependence）**的概率。
</div>

## 2. 四维架构深度对比：MIG vs. MPS vs. Green Contexts vs. Stream Priorities

在生产环境中，工程师经常在 **MIG**、**MPS**、**Green Contexts** 和 **Stream Priorities** 之间犹豫。下面这张系统级对比表从隔离深度、内存/带宽语义、SM 物理绑定与 AI Infra 落地场景四个维度给出清晰界定：

| 对比维度 | **MIG（多实例 GPU）** | **MPS（多进程服务）** | **Green Contexts（绿色上下文）** | **Stream Priorities（流优先级）** |
| :--- | :--- | :--- | :--- | :--- |
| **隔离层级** | 物理硬件硅片级切分（独立计算单元、L2 切片、HBM 通道与编解码引擎） | 多进程守护进程（MPS Daemon）合并多进程至共享 GPU 上下文池 | **单进程内**轻量级执行上下文（共享 Primary Context 显存/页表） | 同上下文内 GigaThread 硬件调度队列优先级权重 |
| **作用粒度** | 跨容器 / 跨多租户（每个 MIG 实例暴露为独立设备） | 跨进程（如 MPI Ranks、多 Worker 进程） | **单进程内**的 CUDA Stream 与 CUDA Graph 节点级 | 同上下文内的 CUDA Stream 级 |
| **配置时机与开销** | 必须在应用启动**前**配置（通常需重置 GPU / 释放全部占用），运维级重操作 | 需在应用启动**前**常驻 MPS Daemon；跨进程共享权重需 IPC/多份显存 | **运行时动态 API 创建**；共享 Primary Context 状态，创建极其轻量 | 流创建时指定 `priority`，零额外资源隔离开销 |
| **SM 绑定语义** | 严格静态物理 SM 专属绑定，零重叠 | **动态模式（Active Thread %）**：仅限制上限为任意 $N$ 个 SM，物理位置随时间漂移<br>**静态模式（CUDA 13.1+）**：启动时静态绑定物理 SM，**禁止超卖** | **静态物理 SM 位掩码绑定**；默认互不重叠，但**显式允许受控超卖（oversubscription）** | **无任何 SM 上限约束**；高优先级流无法抢占正在运行的 CTA，只能在旧 CTA 退出时插队 |
| **显存与带宽隔离** | **完整隔离**（独立 HBM 容量、HBM 带宽、L2 Cache 与硬件故障域） | 独立进程 VA 空间；**共享 L2 Cache 与 HBM 带宽** | **共享同一 VA 显存空间**（零拷贝共享权重/KV Cache）；**共享 L2 与 HBM 带宽** | 完全共享 |
| **可叠加性** | 底层基座：单个 MIG 实例内部可继续叠加使用 **Green Contexts** 或 **MPS** | 可运行在 MIG 实例之上；`cuCtxCreate` 执行亲和性可与静态 MPS 叠加 | 可无缝叠加在 **MIG** 实例内部（切分对象变为该 MIG 实例的 SM 池） | 可在同一个 Green Context 内部的不同流之间继续叠加使用 |
| **核心适用场景** | 云厂商多租户强 QoS 隔离、把大卡切小以跑多个轻负载服务 | 多进程推理服务混部、MPI 科学计算避免时间片切换开销 | **同进程 NCCL + GEMM 重叠**、**同进程 Prefill + Decode 混部**、免改源码的 SM 缩放压测 | 仅在 CTA 执行极短、波次切换频繁时的轻量插队优化 |

> **关键结论**：只要你的业务需要**在同一个进程内共享模型权重/激活张量显存指针**，同时又必须彻底消除长耗时核函数对关键核函数的 SM 占满阻塞，**Green Contexts 是唯一无需侵入式改写核函数代码的标准解**。

## 3. 硬件拓扑与 SM 对齐粒度推导（Turing → Ampere → Hopper → Blackwell）

理解绿色上下文最容易踩坑的地方，在于 **SM 切分并不是按“任意整数个 SM”随意切割的**。GPU 的物理硅片按层级组织为：

$$\text{GPU} \;\supset\; \text{GPC（GPU Processing Cluster）} \;\supset\; \text{TPC（Texture Processing Cluster）} \;\supset\; \text{SM}$$

在现代 NVIDIA 架构中，**1 个 TPC 固定包含 2 个 SM**，而 Hopper（CC 9.0）与 Blackwell（CC 10.0+）引入的 **Thread Block Clusters（线程块簇）** 及其配套的 **Distributed Shared Memory（DSMEM，分布式共享内存）** 要求同一 Cluster 内的所有 SM 必须位于**同一个 GPC 内**，通过高速 GPC 内部互联（SM-to-SM crossbar）实现硬件协同调度与直接共享内存访问。

根据 CUDA 13.1 规范附录（表 33），不同计算能力在默认标志（`useFlags = 0`）下的硬件对齐参数如下：

| 计算能力（Compute Capability） | 代表架构 | 最小 SM 分区大小（`minSmPartitionSize`） | SM 协同调度对齐粒度（`smCoscheduledAlignment`） | 硬件拓扑物理含义 |
| :--- | :--- | :--- | :--- | :--- |
| **7.5** | Turing | `2` SMs | `2` SMs | 最小切分与对齐粒度均为 1 个 TPC（2 SMs） |
| **8.0 / 8.6 / 8.7 / 8.9** | Ampere / Ada | `4` SMs | `2` SMs | 最小分区为 2 个 TPC（4 SMs），对齐步长为 1 个 TPC（2 SMs） |
| **9.0** | Hopper (H100 / GH200) | `8` SMs | `8` SMs | 默认以 4 个 TPC（8 SMs，同 GPC 内最大可移植 Cluster 规模）为单位对齐 |
| **10.0 / 10.3 / 10.7 / 11.0 / 12.x** | Blackwell 及后续架构 | `8` SMs | `8` SMs | 同上；额外支持 `preferredCoscheduledSmCount` 以适配超大首选簇维度 |

### 3.1 `SplitByCount` 的严格数学修正公式

当你在默认模式（`useFlags = 0`）下调用 `cudaDevSmResourceSplitByCount` 请求将总计 $N_{\text{avail}}$ 个可用 SM 切分为 $G_{\text{req}}$ 个同构组、每组至少 `minCount` 个 SM 时，驱动执行以下精确的向上对齐与组数裁剪推导：

$$N_{\text{actual}} = \max\!\left(S_{\min},\; \left\lceil \frac{\text{minCount}}{A_{\text{cosched}}} \right\rceil \times A_{\text{cosched}}\right)$$

$$G_{\text{actual}} = \min\!\left(G_{\text{req}},\; \left\lfloor \frac{N_{\text{avail}}}{N_{\text{actual}}} \right\rfloor\right), \qquad N_{\text{rem}} = N_{\text{avail}} - G_{\text{actual}} \cdot N_{\text{actual}}$$

其中 $S_{\min} = \text{minSmPartitionSize}$，$A_{\text{cosched}} = \text{smCoscheduledAlignment}$。

以拥有 **$N_{\text{avail}} = 132$ 个 SM 的 Hopper H100/GH200（CC 9.0）** 为例（默认 $S_{\min} = 8, A_{\text{cosched}} = 8$）：

- **为什么官方示例（图 48、图 50）把 132 SM 的 H100 切成 `112 + 16 = 128` 而不是 `116 + 16 = 132`？**
  - 计算余数：$132 = 16 \times 8 + 4$，即 $132 \bmod 8 = 4$！
  - 在默认保持 8-SM GPC 协同调度对齐的前提下，无论如何组合，8 的倍数组合最多只能覆盖 **128 个 SM**，必然剩下 **4 个零头 SM** 落入剩余分区（Remainder）。
  - 如果你的计算核函数和通信核函数**不使用 Thread Block Clusters**（或只需 Cluster Size $\le 2$），则可以通过以下两种方式回收这 4 个 SM：
    1. 使用 `cudaDevSmResourceSplitByCount` 时传入 `cudaDevSmResourceSplitIgnoreSmCoscheduling`，将对齐步长从 8 放宽至 **2（单个 TPC）**，因为 $132 = 66 \times 2$ 恰好整除！
    2. 使用更现代的 `cudaDevSmResourceSplit` 时，将 `coscheduledSmCount` 设为 `2`（即可切出精确的 `116 + 16 = 132`），或者对大组启用 `cudaDevSmResourceGroupBackfill` 把零头 4 个 SM 回填进大组中！

### 3.2 GPU 内部 Green Context SM 与 Work Queue 物理划分架构图

下面这张硬件级架构图清晰展示了在 132-SM H100 上，如何通过绿色上下文将物理 GPC/TPC/SM 与硬件工作队列切分为“重型计算（GEMM/Prefill）”与“低延迟通信/解码（NCCL/Decode）”两条互不阻塞的执行通道：

```text
+======================================================================================+
|                    NVIDIA H100 / GH200 GPU (CC 9.0, 132 SMs = 66 TPCs)               |
|  [共享层: Primary Context 统一虚拟地址空间 (VA) / L2 Cache / HBM3e / 显存页表]        |
+======================================================================================+
|                                                                                      |
|  Host 提交入口:                                                                       |
|  Stream A (GEMM / Prefill)                  Stream B (NCCL / Low-Latency Decode)     |
|        |                                                  |                          |
|        v                                                  v                          |
|  +----------------------------------+       +-----------------------------------+    |
|  | Green Context A (Compute)        |       | Green Context B (Comm / Decode)   |    |
|  | wqScope: GreenCtxBalanced        |       | wqScope: GreenCtxBalanced         |    |
|  | wqConcurrencyLimit = 4           |       | wqConcurrencyLimit = 2            |    |
|  | [硬件 Work Queue 集合 W_A]       |  =/=  | [硬件 Work Queue 集合 W_B]        |    |
|  +----------------------------------+  隔离  +-----------------------------------+    |
|        | (SM Mask: 112 SMs, 14x8)                         | (SM Mask: 16 SMs, 2x8)   |
|        v                                                  v                          |
|  +----------------------------------------------+   +---------------------------+    |
|  | 物理 SM 池 A: 112 SMs (14 个 8-SM 协同组)     |   | 物理 SM 池 B: 16 SMs      |    |
|  |  +-----------+ +-----------+   +-----------+ |   |  +---------+ +---------+  |    |
|  |  | GPC Group | | GPC Group |...| GPC Group | |   |  | 8 SMs   | | 8 SMs   |  |    |
|  |  | (4 TPCs)  | | (4 TPCs)  |   | (4 TPCs)  | |   |  |(4 TPCs) | |(4 TPCs) |  |    |
|  |  +-----------+ +-----------+   +-----------+ |   |  +---------+ +---------+  |    |
|  |  * GEMM 跑满 112 个 Persistent CTAs          |   |  * NCCL/Decode 零等待启动  |    |
|  |  * 绝不越界侵入右方 16 SMs                    |   |  * 支持最大 8-CTA Cluster |    |
|  +----------------------------------------------+   +---------------------------+    |
|                                                                                      |
|  [可选剩余分区 Remainder: 4 SMs (2 TPCs) — 无 8-SM Cluster 保证，可用 Backfill 回收] |
+======================================================================================+
```

## 4. 四步创建流水线与 API 架构深度解析

### 4.1 CUDA 13.1 Runtime API 与 CUDA 12.4+ Driver API 全景对照

许多开源 AI 框架（如 PyTorch、vLLM、SGLang、CUTLASS）为了兼容 CUDA 12.4–13.0，底层可能使用了 Driver API；而在 CUDA 13.1+ 中，官方已全面推荐直接使用更简洁、显式上下文语义的 Runtime API。下表建立了二者的精确映射：

| 流水线阶段 | CUDA 13.1+ Runtime API（官方推荐） | CUDA 12.4+ Driver API（兼容旧版驱动层） | 核心作用与语义要点 |
| :--- | :--- | :--- | :--- |
| **核心结构体** | `cudaDevResource` / `cudaDevResourceDesc_t` | `CUdevResource` / `CUdevResourceDesc` | 封装 SM 或 Work Queue 资源及其组合描述符 |
| **步骤 1：抓取初始资源** | `cudaDeviceGetDevResource` | `cuDeviceGetDevResource` | 获取整张 GPU 的 SM / WQ 初始资源池与对齐参数 |
| **步骤 2a：同构切分** | `cudaDevSmResourceSplitByCount` | `cuDevSmResourceSplitByCount` | 切出 $N$ 个等大 SM 分组 + 1 个可选 `remaining` |
| **步骤 2b：异构切分** | `cudaDevSmResourceSplit` | `cuDevSmResourceSplit` | 单次调用切出多个**不同 SM 数量**分组，支持探索模式与回填 |
| **步骤 3：封装描述符** | `cudaDevResourceGenerateDesc` | `cuDevResourceGenerateDesc` | 将连续数组中的同源 SM 资源与（最多 1 个）WQ 资源打包 |
| **步骤 4：创建上下文** | `cudaGreenCtxCreate` → `cudaExecutionContext_t` | `cuGreenCtxCreate` → `CUgreenCtx` | 完成硬件 SM 位掩码与工作队列的预留绑定 |
| **步骤 5：创建绑定流** | `cudaExecutionCtxStreamCreate` | `cuGreenCtxStreamCreate` | 创建归属于该绿色上下文的非阻塞 CUDA 流 |
| **上下文资源回查** | `cudaExecutionCtxGetDevResource` | `cuGreenCtxGetDevResource` | 校验实际分配到的 SM 数与工作队列配置 |

### 4.2 同构切分 vs. 异构切分：为什么绝不要“按 GCD 切碎再合并”？

先看官方对两种切分 API 的结构示意：

![使用 cudaDevSmResourceSplitByCount API 进行同构 SM 资源划分](/assets/images/green_contexts_resource_split_by_count.png)

*图 46：`cudaDevSmResourceSplitByCount` 仅能生成同构等大的分组与一个无结构保证的 `remaining` 分区。*

![使用 cudaDevSmResourceSplit API 进行异构 SM 资源划分](/assets/images/green_contexts_resource_split.png)

*图 47：`cudaDevSmResourceSplit` 支持单次调用直接切出 `X`、`Y`、`Z` 等异构 SM 分组，并允许逐组独立指定 `coscheduledSmCount`、回填标志与局部性域。*

许多工程师在早期仅支持 `SplitByCount` 时，为了切出 `112 SM + 16 SM`，会采用“先按最大公约数 $\gcd(112, 16) = 16$ 切出 8 个 16-SM 分组，再在 Step 3 合并前 7 个分组”的折中手段。**为什么官方明确警告不推荐这种做法？**

- **物理 GPC 局部性（Locality）碎片化**：当你一次性告诉驱动“我需要一个 112-SM 的大分区”时，驱动拓扑分配器会优先挑选**物理上连续的完整 GPC 集合**，从而最大化 L2 切片亲和性与片上互联效率；而当你要求切出 8 个独立的 16-SM 小组再人为拼接时，驱动在第一步并不知道前 7 组将来会被合并，可能将它们分散放置，降低大核函数跨 GPC 访存的局部性。
- **单次调用的高级控制能力**：`cudaDevSmResourceSplit` 还赋予了四项 `SplitByCount` 不具备的能力：
  1. **探索模式（Discovery Mode，设置 `smCount = 0`）**：自动吃掉当前剩余可用 SM 中满足 `coscheduledSmCount` 约束的最大整数倍！**务必牢记求值顺序是从左到右（`groupParams[0]` 到 `groupParams[nbGroups-1]`）**：因此**固定大小的小组（如 16-SM NCCL 组）必须排在数组前面（索引 0），探索模式的大组（`smCount = 0`）必须排在后面（索引 1）**——否则探索组在索引 0 就会一口气吞光全部 SM，导致后面的固定组无 SM 可分而直接报错！
  2. **回填机制（`cudaDevSmResourceGroupBackfill`）**：允许驱动把无法凑齐 `coscheduledSmCount` 整数倍的零头 SM（例如 H100 剩下的 4 个 SM）一并塞进目标分组。这样该分组既至少保证能跑 1 个完整簇，又能充分利用全部硬件算力。
  3. **Blackwell 首选簇维度提示（`preferredCoscheduledSmCount`）**：在 CC 10.0+ 上，当核函数配置了 `preferredClusterDim`（例如默认 4-CTA 簇、首选 16-CTA 簇），驱动会尽量将多个 4-SM 组在物理上归拢成 16-SM 同 GPC 协同组。
  4. **局部性域绑定（`cudaDevSmResourceGroupLocalityDomainId`）**：在多芯片封装（Multi-die / NUMA-like GPU 拓扑）中，可强制将某分组优先锁定在指定局部性域内，极大降低跨 die 通信延迟。

### 4.3 三个容易忽视的规范硬约束

1. **二次切分禁令**：刚从 `Split` API 拿到的 `cudaDevResource` **不能直接再次送入 `Split` API** 做递归切分。如果确实需要层级化二次切分，必须先完成步骤 3（生成描述符）和步骤 4（创建绿色上下文），再通过 `cudaExecutionCtxGetDevResource` 从已创建的绿色上下文中取出资源，才能开启下一轮切分。
2. **剩余分区（Remainder）的隐性陷阱**：`remaining` / `remainder` 分区**不享有 `coscheduledSmCount` 拓扑结构保证**。如果你的业务核函数（或第三方库如 cuBLASLt / FlashAttention-3）内部使用了 Thread Block Clusters，**切勿盲目假设剩余分区能运行默认大小的 Cluster**，而必须在创建好该分区的流 `gc_stream` 后，将 `config.stream = gc_stream` 传入 `cudaOccupancyMaxPotentialClusterSize` 动态查询实际允许的最大簇尺寸。
3. **工作队列防伪依赖配置**：仅仅切分 SM 是不够的！如果未配置 `cudaDevWorkqueueConfigResource`，多个绿色上下文默认处于 `cudaDevWorkqueueConfigScopeDeviceCtx` 共享模式，依然可能因为 `CUDA_DEVICE_MAX_CONNECTIONS`（默认通常为 8，而在开启特定通信优化脚本时经常被误设为 `1`！）导致两个绿色上下文的流撞到同一条底层硬件工作队列而被硬生生串行化。**最佳实践**：为每个需要并发重叠的绿色上下文显式附加一个 `cudaDevResourceTypeWorkqueueConfig` 资源，并将 `sharingScope` 设为 `cudaDevWorkqueueConfigScopeGreenCtxBalanced`，同时按实际并发流数量设置合理的 `wqConcurrencyLimit`。

## 5. 生产级实战模板：Compute + NCCL/Decode 异构切分与事件同步

下面给出一个融合了 **异构探索模式切分 + 零头回填 + 平衡工作队列隔离 + 上下文级 Event 同步** 的现代 AI Infra 生产级完整 C++ 模板（基于 CUDA 13.1 Runtime API，可直接适配 132-SM H100 或 148-SM B200，无需硬编码整卡 SM 总数）：

```cpp
#include <cuda_runtime.h>
#include <iostream>

// 生产环境模式：无需硬编码整卡 SM 总数，自动固定预留 16 SMs 给通信/低延迟解码，
// 其余全部 SMs（含非 8 倍数零头通过 Backfill 回收）自动分配给计算流，并启用工作队列隔离。
void setup_ai_infra_green_contexts(
    int device_id,
    cudaExecutionContext_t* out_comm_ctx,
    cudaExecutionContext_t* out_comp_ctx,
    cudaStream_t* out_comm_stream,
    cudaStream_t* out_comp_stream)
{
    // 0. 显式初始化 Primary Context，消除首次创建 Green Context 时的冷启动抖动
    CUDA_CHECK(cudaSetDevice(device_id));

    // 1. 获取整卡 SM 资源
    cudaDevResource initial_sm {};
    CUDA_CHECK(cudaDeviceGetDevResource(device_id, &initial_sm, cudaDevResourceTypeSm));

    // 2. 异构切分：注意顺序！固定大小的 Comm 组必须放在索引 0，探索模式的 Comp 组放在索引 1
    cudaDevResource sm_parts[2] = {{}, {}};
    cudaDevSmResourceGroupParams params[2] = {
        // [0] 通信 / 低延迟 Decode 组：精确预留 16 SMs（若不使用 Cluster 可将 coscheduledSmCount 设为 2）
        {.smCount = 16, .coscheduledSmCount = 2, .preferredCoscheduledSmCount = 2, .flags = 0},
        // [1] 重型计算组：smCount=0 开启探索模式 + Backfill 回收全部剩余 SM（H100 上可拿满 116 SMs！）
        {.smCount = 0,  .coscheduledSmCount = 8, .preferredCoscheduledSmCount = 8,
         .flags = cudaDevSmResourceGroupBackfill}
    };
    CUDA_CHECK(cudaDevSmResourceSplit(sm_parts, 2, &initial_sm, nullptr, 0, params));

    // 2(续). 为两个上下文分别构造平衡隔离模式的工作队列配置，避免伪依赖串行化
    cudaDevResource comm_res[2] = {sm_parts[0], {}};
    comm_res[1].type = cudaDevResourceTypeWorkqueueConfig;
    comm_res[1].wqConfig.device = device_id;
    comm_res[1].wqConfig.sharingScope = cudaDevWorkqueueConfigScopeGreenCtxBalanced;
    comm_res[1].wqConfig.wqConcurrencyLimit = 2;

    cudaDevResource comp_res[2] = {sm_parts[1], {}};
    comp_res[1].type = cudaDevResourceTypeWorkqueueConfig;
    comp_res[1].wqConfig.device = device_id;
    comp_res[1].wqConfig.sharingScope = cudaDevWorkqueueConfigScopeGreenCtxBalanced;
    comp_res[1].wqConfig.wqConcurrencyLimit = 4;

    // 3. 打包资源描述符（SM 资源 + 工作队列配置在连续数组中一并封装）
    cudaDevResourceDesc_t comm_desc {}, comp_desc {};
    CUDA_CHECK(cudaDevResourceGenerateDesc(&comm_desc, comm_res, 2));
    CUDA_CHECK(cudaDevResourceGenerateDesc(&comp_desc, comp_res, 2));

    // 4. 创建双绿色上下文
    CUDA_CHECK(cudaGreenCtxCreate(out_comm_ctx, comm_desc, device_id, 0));
    CUDA_CHECK(cudaGreenCtxCreate(out_comp_ctx, comp_desc, device_id, 0));

    // 5. 创建绑定流（在 Green Context 中 cudaStreamDefault 等价于 cudaStreamNonBlocking）
    CUDA_CHECK(cudaExecutionCtxStreamCreate(out_comm_stream, *out_comm_ctx, cudaStreamDefault, 0));
    CUDA_CHECK(cudaExecutionCtxStreamCreate(out_comp_stream, *out_comp_ctx, cudaStreamDefault, 0));

    std::cout << "[GreenCtx] Comm=" << params[0].smCount
              << " SMs, Comp=" << params[1].smCount << " SMs\n";
}
```

> **开发排障提示**：当 `cudaDevSmResourceSplit` 返回 `cudaErrorInvalidResourceConfiguration` 等笼统错误码时，立刻在运行命令前加上环境变量 `CUDA_LOG_FILE=cuda_gc.log`（或 `/dev/stderr`），驱动会在日志中直接打印出具体违反了哪一条拓扑/对齐约束。

## 6. 性能剖析验证与四大生产踩坑指南

### 6.1 用 Nsight Compute 与 Nsight Systems 验证 SM 位掩码与真实并发

在上线前，切忌仅凭直觉相信绿色上下文已生效，必须使用官方工具链完成两项闭环核验：

1. **Nsight Compute（NCU）核验物理 SM 位掩码与是否超卖**：
   打开 Session 页的 `Green Context Resources` 视图（如图 48），可以看到整张 GPU 所有 SM 的物理分配位图。若业务要求严格隔离，则两个绿色上下文绝不能在同一个 SM 方格上同时标绿。同时牢记：**`Launch Statistics` 中显示的 `# SMs` 是该绿色上下文允许访问的 SM 上限，而非核函数实际跑满的 SM 数**。

![Nsight Compute 中的绿色上下文 SM 资源位掩码视图](/assets/images/green_contexts_ncu_mask.png)

*图 48（官方 NCU 视图）：Green Context A 独占 112 个 SM，Green Context B 独占 16 个 SM，物理位掩码严格无重叠（零超卖）。*

2. **Nsight Systems（NSYS）核验真实启动延迟消除效果**：
   对比图 49 与图 50 在 H100 上的实测时间线：
   - **仅靠高优先级流（图 49）**：Stream 14 优先级高于 Stream 13，但因为 Stream 13 的 `delay_kernel_us` 线程块已经占满全部 132 个 SM，关键核函数依然被迫空等了 **0.9 ms** 才得以见缝插针启动；
   - **启用 Green Contexts（图 50）**：划分为 Green Context 2（112 SMs）与 Green Context 3（16 SMs）后，关键核函数从 CPU 发射到 GPU 执行几乎实现 **0 ms 瞬时启动**。尽管两个核函数各自的纯执行时长因 SM 上限收窄而略有增加，但关键任务的端到端完成时间（TTFT / Comm Latency）大幅提前。

![无绿色上下文（仅靠高优先级流）时的 Nsight Systems 时间线：关键核函数仍排队等待 0.9ms](/assets/images/green_contexts_nsys_example_no_GCs_with_prio.png)

*图 49（官方 NSYS 基线）：无绿色上下文、仅靠高优先级流（Stream 14）时，关键核函数因非抢占式 CTA 执行仍被阻塞 0.9 ms。*

![启用绿色上下文后的 Nsight Systems 时间线：关键核函数几乎瞬时启动并提前完成](/assets/images/green_contexts_nsys_example_w_GCs.png)

*图 50（官方 NSYS 实测）：Green Context 3 独占 16 个 SM 后，关键核函数立即在独立硬件行上瞬时启动。*

### 6.2 四大高频生产级避坑指南

<div class="callout" markdown="1">
**避坑清单（Production Pitfalls）**

1. **CUDA Graph 绑定陷阱**：调用 `cudaGraphLaunch(graphExec, gc_stream)` 时，**传入的 `gc_stream` 绝对不会决定图内核函数节点使用哪组 SM**！节点的执行上下文完全在**建图时刻**锁定：
   - 若用 Stream Capture 建图，必须确保被捕获的是绿色上下文流；
   - 若用显式 Graph API 建图，必须使用 `cudaGraphAddNode` + `cudaGraphNodeTypeKernel` 并在 `cudaKernelNodeParamsV2.ctx` 中显式填入目标 `cudaExecutionContext_t`（旧 API `cudaGraphAddKernelNode` 无法指定上下文，严禁使用）；
   - 用 Nsight Systems 追踪 Graph 时**必须加 `--cuda-graph-trace node`**，否则默认 graph 模式会把整张图错误地汇总画在启动流所在的上下文行下，造成假象！
2. **主上下文同步的“核弹级”波及范围**：调用 `cudaExecutionCtxSynchronize(ctx)` 时，如果 `ctx` 是通过 `cudaDeviceGetExecutionCtx` 拿到的**主上下文（Primary Context）**，它会连带同步同一张 GPU 上**所有绿色上下文**的任务，可能导致预期之外的全局流水线停顿！应当只针对具体的绿色上下文调用 `cudaExecutionCtxSynchronize(green_ctx)` 或使用异步事件 `cudaExecutionCtxRecordEvent` / `cudaExecutionCtxWaitEvent`。
3. **SM 隔离 ≠ 显存带宽与 L2 Cache 隔离**：绿色上下文只切分 SM 和 Work Queue，**所有绿色上下文仍然共享同一套 L2 Cache 与 HBM 显存控制器**。如果 112-SM 的大上下文跑的是极度 Memory-bound 的算子（如大张量 Elementwise / RMSNorm），即便 16-SM 的 Decode 上下文能零延迟启动，其 HBM 有效带宽依然会被争抢。因此在实测调优时，必须同时观测 Nsight Compute 的 DRAM Throughput 与 L2 Hit Rate。
4. **SM 超额订阅（Oversubscription）的双刃剑**：在步骤 3 中将同一块 SM 资源（如 `split_result[2]`）同时封装进两个绿色上下文的描述符，即可构造“部分独占 + 部分共享”的弹性超卖拓扑（例如 A 占 `[0..2]`，B 占 `[2..4]`）。这适合“高优先级任务平时极稀疏、但突发时既要保底独占又要能借用更多算力”的场景；但在重负载持续重叠时，重叠区的 SM 仍会产生波次阻塞，务必谨慎评估。
</div>

## 7. 深度推导与工程自测练习

{% details 练习 1：H100（CC 9.0，132 SMs）切分对齐计算与探索模式顺序排错 %}
**题目**：在一张拥有 132 个 SM 的 H100 GPU（CC 9.0，默认 `minSmPartitionSize = 8`，`smCoscheduledAlignment = 8`）上，分析以下三个切分调用的结果：

1. 调用 `cudaDevSmResourceSplitByCount`，请求 `*nbGroups = 5`，`minCount = 20`，`useFlags = 0`。求最终的 `*nbGroups`、每组实际 SM 数 $N_{\text{actual}}$ 以及 `remaining` 分区的 SM 数。
2. 将第 1 题的 `useFlags` 改为 `cudaDevSmResourceSplitIgnoreSmCoscheduling`，其他参数不变，重算结果。
3. 工程师希望用 `cudaDevSmResourceSplit` 单次切出一个“尽量大且支持 8-CTA Cluster”的计算组和一个“精确 16 SMs（不使用 Cluster）”的通信组，于是写出了如下 `groupParams`：
   ```cpp
   cudaDevSmResourceGroupParams params[2] = {
       {.smCount = 0,  .coscheduledSmCount = 8, .preferredCoscheduledSmCount = 8, .flags = 0},
       {.smCount = 16, .coscheduledSmCount = 2, .preferredCoscheduledSmCount = 2, .flags = 0}
   };
   ```
   请问这段代码传入非空 `result` 调用时会发生什么？应当如何修复，并如何顺便回收剩余的 4 个零头 SM？

---

**参考解答**：

1. **`useFlags = 0`（8-SM 对齐）**：
   - 每组实际 SM 数向上对齐到 8 的倍数：$N_{\text{actual}} = \max(8, \lceil 20 / 8 \rceil \times 8) = 3 \times 8 = \mathbf{24\text{ SMs}}$。
   - 最多可切分组数：$G_{\text{actual}} = \min(5, \lfloor 132 / 24 \rfloor) = \min(5, 5) = \mathbf{5\text{ 组}}$（共消耗 $5 \times 24 = 120\text{ SMs}$）。
   - 剩余分区：$N_{\text{rem}} = 132 - 120 = \mathbf{12\text{ SMs}}$（注意：这 12 个剩余 SM 不享有 8-SM 协同调度保证）。

2. **`useFlags = cudaDevSmResourceSplitIgnoreSmCoscheduling`（放宽至 2-SM 对齐）**：
   - 20 本身就是 2 的倍数，因此 $N_{\text{actual}} = \mathbf{20\text{ SMs}}$。
   - 组数：$G_{\text{actual}} = \min(5, \lfloor 132 / 20 \rfloor) = \mathbf{5\text{ 组}}$（共消耗 $100\text{ SMs}$）。
   - 剩余分区：$N_{\text{rem}} = 132 - 100 = \mathbf{32\text{ SMs}}$。

3. **探索模式顺序 Bug 与修复方案**：
   - **会发生报错**（返回错误码，如 `cudaErrorInvalidResourceConfiguration`）：因为 `cudaDevSmResourceSplit` 严格**从左到右（索引 0 → 索引 1）**求值。索引 0 的探索模式会直接拿走全部满足 8 倍数的最大 SM 数，即 $\lfloor 132 / 8 \rfloor \times 8 = 128\text{ SMs}$，此时整张卡只剩 4 个 SM，轮到索引 1 请求 16 SMs 时资源不足而切分失败！
   - **正确修复**：交换数组顺序，将固定大小的 16-SM 通信组放在索引 `0`，探索模式的计算组放在索引 `1`；若要顺便回收剩下的 4 个零头 SM（$132 - 16 = 116 = 14 \times 8 + 4$），在索引 `1` 中开启 `cudaDevSmResourceGroupBackfill`：
     ```cpp
     cudaDevSmResourceGroupParams params[2] = {
         {.smCount = 16, .coscheduledSmCount = 2, .preferredCoscheduledSmCount = 2, .flags = 0},
         {.smCount = 0,  .coscheduledSmCount = 8, .preferredCoscheduledSmCount = 8,
          .flags = cudaDevSmResourceGroupBackfill}
     };
     ```
     最终索引 `0` 获得 **16 SMs**，索引 `1` 获得 **116 SMs**（包含 14 个完整的 8-SM 协同组 + 4 个回填 SM，整卡 132 SMs 零浪费）。
{% enddetails %}

{% details 练习 2：AI Infra 定量建模——何时预留 SM 做 NCCL+GEMM 重叠是净收益？ %}
**题目**：在单卡 H100（132 SMs）的大模型张量并行（TP）单层前向中，有一个严格算力受限（compute-bound）的 Persistent GEMM 核函数与一个依赖上一层输出的 NCCL AllReduce 核函数（两者本身无数据依赖，理论上可并行重叠）：

- 独占整卡 132 SMs 时，Persistent GEMM 耗时 $T_{\text{GEMM}}(132) = 1.20\text{ ms}$，其所有 132 个 Persistent CTA 在整个 $1.20\text{ ms}$ 内持续驻留 SM 不退出；
- NCCL AllReduce 核函数仅需 16 个 SM 即可打满 NVLink 带宽，在拥有 $\ge 16$ 个 SM 时耗时恒为 $T_{\text{NCCL}} = 0.40\text{ ms}$；
- 假设 NCCL 核函数在 GEMM 启动后 $0.10\text{ ms}$ 时由 CPU 发射（受上游通信就绪触发）。

请定量计算并比较以下两种方案的单层端到端总耗时 $T_{\text{total}}$：
1. **方案 A（无 Green Context，仅用高优先级流）**；
2. **方案 B（启用 Green Context：116 SMs 给 GEMM + 16 SMs 给 NCCL，假定 GEMM 耗时与 SM 数近似成反比）**。
3. **延伸思考**：如果该层网络通信量极小（例如 $T_{\text{NCCL}} = 0.08\text{ ms}$），方案 B 是否仍然比方案 A 更快？由此得出什么工程结论？

---

**参考解答**：

1. **方案 A（高优先级流，无 Green Context）**：
   - 由于 GEMM 的 132 个 Persistent CTA 持续占满所有 SM 长达 $1.20\text{ ms}$，且 GPU 硬件不支持 CTA 抢占，即便 NCCL 在 $t = 0.10\text{ ms}$ 就发射到高优先级流上，也必须空等至 $t = 1.20\text{ ms}$ 才能启动。
   - 因此两者彻底串行：
     $$T_{\text{total}}^{(A)} = 1.20 + 0.40 = \mathbf{1.60\text{ ms}}$$
   - NCCL 端到端等待+执行延迟高达 $1.10 + 0.40 = 1.50\text{ ms}$。

2. **方案 B（Green Context：116 SMs 计算 + 16 SMs 通信）**：
   - GEMM 在 116 SMs 上的估算耗时：
     $$T_{\text{GEMM}}(116) = 1.20 \times \frac{132}{116} \approx \mathbf{1.366\text{ ms}}$$
   - NCCL 在 $t = 0.10\text{ ms}$ 发射后，因 16 个专属 SM 空闲而**零等待立即启动**，于 $t = 0.10 + 0.40 = 0.50\text{ ms}$ 完成，完全被隐藏在 GEMM 计算时间内！
   - 端到端总耗时：
     $$T_{\text{total}}^{(B)} = \max(1.366,\; 0.50) = \mathbf{1.366\text{ ms}}$$
   - 相比方案 A，单层总耗时**缩短了 $0.234\text{ ms}$（提速 14.6%）**，且 NCCL 完成时刻从 $1.60\text{ ms}$ 大幅提前至 $0.50\text{ ms}$！

3. **延伸思考（当 $T_{\text{NCCL}} = 0.08\text{ ms}$ 时的盈亏平衡点）**：
   - 若 $T_{\text{NCCL}} = 0.08\text{ ms}$，方案 A 串行总耗时为 $1.20 + 0.08 = \mathbf{1.28\text{ ms}}$，反而**优于**方案 B 的 $1.366\text{ ms}$！
   - **盈亏临界条件**：划出 $k$ 个 SM 给通信后，GEMM 额外拉长的计算税为 $\Delta T_{\text{GEMM}} = T_{\text{GEMM}}(N) \cdot \frac{k}{N - k}$。只有当能够隐藏掉的通信时长满足：
     $$T_{\text{NCCL, overlapped}} > T_{\text{GEMM}}(N) \cdot \frac{k}{N - k}$$
     （或业务的核心指标是通信/Decode 的尾延迟 SLA 而非批吞吐）时，静态预留 $k$ 个 SM 才是吞吐净收益。这也解释了为什么官方强调：**最优 SM 切分比例必须按具体模型层算子耗时分布实测权衡**（例如对通信占比低的层，可将通信 SM 从 16 缩减至 8，或将非关键层放回主上下文执行）。
{% enddetails %}

{% details 练习 3：多流 CUDA Graph + Green Contexts 串行化故障排查 %}
**题目**：某团队在分布式推理引擎中引入了绿色上下文，创建了 `gc_comp`（112 SMs）和 `gc_comm`（16 SMs）两个绿色上下文，并希望在一个 **CUDA Graph** 中并发执行 GEMM 节点（应跑在 `gc_comp`）与 AllReduce 节点（应跑在 `gc_comm`）。他们使用显式 Graph API 添加了两个无依赖关系的核函数节点：

```cpp
// 伪代码片段（存在多处隐患）
cudaGraphAddKernelNode(&gemm_node, graph, nullptr, 0, &gemm_params);
cudaGraphAddKernelNode(&comm_node, graph, nullptr, 0, &comm_params);
cudaGraphInstantiate(&graph_exec, graph, 0);
cudaGraphLaunch(graph_exec, gc_comm_stream); // 以为传入 gc_comm_stream 就能让 comm 跑在 16 SMs 上
```

上线后在系统设置了 `CUDA_DEVICE_MAX_CONNECTIONS=1` 的环境中用默认 `nsys profile` 抓包，工程师惊奇地发现：
- 现象 1：NSYS 时间线中整张 Graph 竟然全部画在 `gc_comm` 这一行里；
- 现象 2：NCU 检查发现 `gemm_node` 与 `comm_node` 实际上都访问了 **132 SMs**（Primary Context），且二者完全串行执行！

请逐一诊断全部 **3 个根本原因**，并给出完整修复步骤。

---

**参考解答**：

该故障同时踩中了绿色上下文与 CUDA Graph 结合时的三大经典陷阱：

1. **根因 1：误用 `cudaGraphAddKernelNode` 且误解 `cudaGraphLaunch` 的流语义**
   - `cudaGraphLaunch(graph_exec, gc_comm_stream)` 传入的流**仅用于维护 Graph 整体的依赖关系**，完全不决定图内部节点跑在哪个上下文！
   - `cudaGraphAddKernelNode` 是不支持显式设置执行上下文的旧 API，因此两个节点在创建时都隐式绑定到了当前线程的 **Primary Context（132 SMs）**，导致 NCU 观测到二者均拥有 132 SMs 的访问权限并彼此抢占整卡 SM。
   - **修复**：改用多态接口 `cudaGraphAddNode`，设置节点类型为 `cudaGraphNodeTypeKernel`，并在 `cudaKernelNodeParamsV2` 的 `.ctx` 字段中分别为 `gemm_node` 填入 `gc_comp`、为 `comm_node` 填入 `gc_comm`（或者改为在 `gc_comp_stream` 与 `gc_comm_stream` 上使用 Stream Capture 建图）。

2. **根因 2：`CUDA_DEVICE_MAX_CONNECTIONS=1` 与未配置独立 Work Queue 引发伪依赖串行**
   - 许多分布式训练/推理脚本（如 Megatron-LM 历史配置）为了保证单流顺序性会全局设置 `CUDA_DEVICE_MAX_CONNECTIONS=1`。这会将 GPU 硬件工作队列上限强行压低为 **1 条**，导致所有上下文的任务都被迫排入同一条物理工作队列，即便 SM 切分正确也依然产生伪依赖而彻底串行！
   - **修复**：取消 `CUDA_DEVICE_MAX_CONNECTIONS=1`（保持默认值如 8 或设 $\ge 8$），并在创建 `gc_comp` 与 `gc_comm` 的资源描述符时，显式附加 `cudaDevResourceTypeWorkqueueConfig` 资源，将 `sharingScope` 设为 `cudaDevWorkqueueConfigScopeGreenCtxBalanced` 并配置合适的 `wqConcurrencyLimit`。

3. **根因 3：Nsight Systems 默认 Graph 追踪模式造成的视觉误导**
   - 默认 `nsys profile` 使用的是 **graph 级追踪模式**，该模式只显示“Graph 整体由哪条流发起”（即 `gc_comm_stream` 所属的 `gc_comm` 行），完全隐藏了图内部各个节点的真实执行上下文归属！
   - **修复**：采集性能数据时必须添加参数 **`--cuda-graph-trace node`**，这样 NSYS 才会按节点真实绑定的执行上下文，分别把 `gemm_node` 渲染在 `gc_comp` 行、把 `comm_node` 渲染在 `gc_comm` 行，从而准确验证并发重叠效果。
{% enddetails %}
