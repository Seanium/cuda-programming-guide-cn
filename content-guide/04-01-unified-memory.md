统一内存（Unified Memory, UM）的本质并非“消除物理内存层级”，而是将异构系统中**跨处理器的物理页放置、页表同步与按需数据搬运**下沉到操作系统内核（Linux HMM）、GPU 内存管理单元（GMMU）与硬件一致性互联（NVLink-C2C / ATS）中协同完成。写对 UM 代码很容易，但能否在不牺牲 HBM 带宽的前提下驾驭 UM，完全取决于工程师对**缺页往返延迟、页大小与 TLB 覆盖率、访问计数器防颠簸机制，以及 `cudaMemAdvise` 底层页表状态机**的精确掌控。

## 1. 学习地图与硬件范式矩阵

在进入页表与互联机制之前，先通过下方交互式内存层级视图定位统一内存所跨越的物理层级（Host DRAM ↔ PCIe / NVLink-C2C ↔ GPU HBM / L2 / SM），明确“逻辑统一地址”与“物理带宽/延迟鸿沟”之间的矛盾：

<div data-widget="cuda-memory-hierarchy"></div>

不同硬件代际与操作系统组合决定了统一内存底层的**一致性协议**与**可管辖内存范围**。生产调优的第一步是用 `cudaDeviceGetAttribute` 确定系统落在以下四个范式中的哪一档：

| 运行范式 | 典型软硬件平台 | `concurrentManagedAccess` | `pageableMemoryAccess` | `pageableMemoryAccessUsesHostPageTables` | 页表结构与核心迁移机制 | 是否支持超额订阅 & CPU/GPU 并发 |
| --- | --- | :---: | :---: | :---: | --- | :---: |
| **1. 受限统一内存** | CC < 6.0、Windows WDDM、WSL、部分 Tegra | `0` | `0` | `0` | 仅 CPU 缺页；Kernel 启动前全量迁移至 GPU | 否（并发访问触发 Segfault，需 `cudaStreamAttachMemAsync`） |
| **2. 显式托管完整支持** | CC ≥ 6.0 Linux（未启用 HMM，如旧内核或闭源驱动） | `1` | `0` | `0` | 独立 CPU/GPU 页表；仅 `cudaMallocManaged` / `__managed__` 支持 GPU 缺页按需迁移 | 是（仅限显式托管内存） |
| **3. 全分配软件一致性（HMM）** | CC ≥ 7.5 + Linux 6.1.24+/6.2.11+/6.3+ + Driver 535+ 开源内核模块 | `1` | `1` | `0` | 独立 CPU/GPU 页表 + Linux HMM 镜像同步；`malloc`/`new`/栈/`mmap` 均支持 GPU 缺页迁移 | 是（文件映射区不支持设备端原子操作） |
| **4. 全分配硬件一致性（ATS）** | Grace Hopper / Grace Blackwell（NVLink-C2C） | `1` | `1` | `1` | **逻辑合并单页表（ATS）** + 缓存行级硬件一致性 + **硬件访问计数器迁移** | 是（支持 `directManagedMemAccessFromHost` 与 `hostNativeAtomicSupported`） |

<div class="callout" markdown="1">

**核心工程洞察**：从范式 2/3 到范式 4 的本质跃迁，在于一致性维护粒度从**页级软件缺页（4 KiB – 2 MiB，数十微秒中断）**演进为**缓存行级硬件协议（64 B / 128 B，纳秒级 NVLink-C2C 事务）**。同一份 C++ 源码在这两种硬件上都能编译运行，但其性能瓶颈点（缺页风暴 vs CPU 4 KiB PTE 导致的 GPU TLB 抖动）截然不同。

</div>

## 2. 深度解剖：GPU 缺页迁移 vs 硬件访问计数器防颠簸

### 2.1 软件一致性下的 GPU 缺页全链路与延迟量化

在独立页表的软件一致性系统（范式 2 与 Linux HMM 范式 3）上，当 GPU SM 发起一次 Load/Store 指令访问当前驻留在主机 DRAM 中的虚拟地址时，硬件与内核软件必须串行执行完整的**可重放缺页（Replayable Page Fault）**流水线：

1. **GPU TLB Miss 与 GMMU 查表失败**：L1/L2 TLB 未命中，GPU MMU 查询设备页表发现该 PTE 无效（Invalid / Resident-on-CPU）。
2. **缺页入队与中断上报**：GPU 将故障虚拟地址、访问类型（读/写/原子）写入主机可见的 Fault Buffer，并通过 PCIe 发送 MSI-X 中断唤醒主机上的 NVIDIA UVM（Unified Virtual Memory）内核驱动。
3. **跨处理器权限撤销（Revocation & TLB Shootdown）**：UVM 驱动（或通过 Linux HMM `mmu_notifier`）锁定虚拟地址区间，**清空/修改 CPU 页表项**，并向可能缓存该 PTE 的 CPU 核心广播 IPI 执行 **TLB Shootdown**，确保迁移期间主机不再修改该页。
4. **物理页 DMA 迁移**：驱动在 GPU HBM 中分配目标物理页（若显存已满则触发 LRU 页驱逐），调度 GPU Copy Engine 经由 PCIe 将数据从 Host DRAM 拷贝至 HBM。
5. **GPU PTE 激活与指令重放**：更新 GPU 页表项、刷新 GPU TLB，向 GPU MMU 下发 Fault Cancel/Resume 命令，被挂起的 Warp 得以重新执行访存指令。

这一整套“中断 + 锁竞争 + IPI TLB Shootdown + DMA + 重放”的往返固定开销在 PCIe Gen4/Gen5 系统上通常达到：

$$t_{\text{fault}} \approx 20\text{--}50\,\mu\text{s}$$

### 2.2 页粒度（`4 KiB` / `64 KiB` / `2 MiB`）与有效带宽推导

假设一次缺页迁移的有效载荷页大小为 $P$，PCIe 实测持续 DMA 带宽为 $B_{\text{PCIe}}$（例如 PCIe Gen4 x16 约 $25\,\text{GB/s}$，PCIe Gen5 x16 约 $50\,\text{GB/s}$），则单页缺页迁移的**有效吞吐带宽**受 Amdahl/流水线固定开销主导：

$$B_{\text{eff}}(P) = \frac{P}{t_{\text{fault}} + \dfrac{P}{B_{\text{PCIe}}}}$$

取典型参数 $t_{\text{fault}} = 30\,\mu\text{s}$、$B_{\text{PCIe}} = 50\,\text{GB/s}$ 代入不同页粒度与批量预取，对比结果极其悬殊：

| 迁移单元粒度 $P$ | 固定缺页开销 $t_{\text{fault}}$ | 纯 DMA 传输耗时 $P / B_{\text{PCIe}}$ | 有效带宽 $B_{\text{eff}}$ | PCIe Gen5 带宽利用率 | 典型触发场景 |
| --- | :---: | :---: | :---: | :---: | --- |
| **`4 KiB`**（x86_64 默认页） | $30\,\mu\text{s}$ | $0.08\,\mu\text{s}$ | **$0.136\,\text{GB/s}$** | $0.27\%$ | 未聚合的细粒度冷缺页 / 强随机访存 |
| **`64 KiB`**（UVM 典型小迁移块 / Arm 64K 页） | $30\,\mu\text{s}$ | $1.31\,\mu\text{s}$ | **$2.09\,\text{GB/s}$** | $4.18\%$ | 局部缺页聚合、小步长跨页访问 |
| **`2 MiB`**（GPU 偏好大页 / UVM VABlock） | $30\,\mu\text{s}$ | $41.94\,\mu\text{s}$ | **$29.15\,\text{GB/s}$** | $58.3\%$ | 连续访存触发 UVM 2 MiB VABlock 预读聚合 |
| **批量 `cudaMemPrefetchAsync`（如 64 MiB）** | $\approx 30\,\mu\text{s}$（单次驱动提交） | $1342\,\mu\text{s}$ | **$48.9\,\text{GB/s}$** | **$97.8\%$** | 流有序异步 DMA 批量预取（与计算重叠） |

除了缺页迁移带宽外，**GPU TLB 覆盖率（TLB Reach）**是另一条决定随机访存性能的生死线：

$$\text{TLB Reach} = N_{\text{TLB}} \times P$$

由于 GPU 上同时活跃数万个线程，一旦工作集超过 L2 TLB 覆盖容量，成百上千个 Warp 会同时发生 TLB Miss 并在 GMMU 页表遍历（Page Table Walk）上严重排队。若 $N_{\text{TLB}} = 2048$ 条目：
- 使用 `4 KiB` 页时，TLB 仅能覆盖 $2048 \times 4\,\text{KiB} = 8\,\text{MiB}$；
- 使用 `64 KiB` 页时，TLB 覆盖 $128\,\text{MiB}$；
- 使用 `2 MiB` 大页时，TLB 覆盖高达 **$4\,\text{GiB}$**——提升整整 $512\times$！

### 2.3 页颠簸（Thrashing）与硬件访问计数器防抖动架构图

当 CPU 与 GPU（或两块对等 GPU）高频交替读写同一内存页时，软件一致性系统的“逢缺页必迁移”策略会陷入灾难性的**乒乓颠簸（Page Thrashing）**：页在两个处理器之间以 $20\text{--}50\,\mu\text{s}$ 为周期来回搬运，每次只执行寥寥几条指令就被对方夺走，总线被无效迁移彻底打满。

现代系统分两层解决该问题：
- **软件一致性 UVM 颠簸缓解（Thrashing Mitigation）**：驱动统计单位时间内同一页的跨处理器迁移次数；一旦超阈值，采取**延时惩罚（Throttling）**或将页面**固定（Pin）**在某一侧并改用**远程零拷贝映射（Remote Mapping）**，避免无限迁移。
- **硬件一致性访问计数器（Hardware Access Counters，Grace Hopper / CUDA 12.4+）**：借助 ATS 合并页表，GPU 初次访问常驻 Host DRAM 的页时**根本不触发缺页，也不迁移**，直接通过 NVLink-C2C 发起远程缓存行读取；同时 GPU 硬件计数器默默统计各内存区域的远程访问频次。只有当某页被 GPU 访问的累计次数突破硬件阈值（证明“迁移收益 > 搬运成本”）时，硬件才发出通知，由驱动将该页迁移至本地 HBM。

```text
=======================================================================================
路径 A：软件一致性系统（独立页表 + 缺页驱动迁移 + 软件防颠簸）
=======================================================================================
  [GPU Warp Load/Store]
          │
          ▼ (GPU TLB Miss -> GMMU Fault)
  [Fault Buffer] ──PCIe MSI-X (~20-50 us)──► [Host UVM / Linux HMM Driver]
                                                    │
                        ┌───────────────────────────┴───────────────────────────┐
                        ▼ (常规冷缺页)                                          ▼ (检测到高频双向颠簸!)
          1. Revoke CPU PTE + IPI Shootdown                       1. 触发 Thrashing Mitigation
          2. Copy Engine DMA (64 KiB / 2 MiB H2D)                 2. 停止迁移：Pin 物理页 + 建立远程映射
          3. Update GPU PTE + Replay Warp                            (降级为 PCIe 远程直访或节流退避)

=======================================================================================
路径 B：Grace Hopper 硬件一致性系统（ATS 合并页表 + NVLink-C2C + 硬件访问计数器）
=======================================================================================
  [GPU Warp Load/Store / cuda::atomic]
          │
          ▼ (ATS 查询逻辑合并页表 — 零软件缺页!)
  ┌───────┴─────────────────────────────────────────────────────────────────────┐
  │ 远程直访阶段：直接经 NVLink-C2C (900 GB/s 双向) 按 64B/128B 缓存行粒度一致性读写 │
  └───────┬─────────────────────────────────────────────────────────────────────┘
          │ (硬件静默递增该区域 Access Counter)
          ▼
    [Access Count >= Threshold ?]
       ├── No  ──► 保持原位（低频/并发读写零迁移、零假共享、零颠簸！）
       └── Yes ──► 仅对“真热点页”触发批量 Access Counter Migration 至 GPU HBM
                   (可通过 SetPreferredLocation(Host) 显式禁止迁移)
```

## 3. Grace Hopper 硬件一致性（ATS + NVLink-C2C）如何消除开销与两大隐蔽陷阱

在 Grace Hopper（以及 Grace Blackwell）架构上，CPU（Grace Arm）与 GPU（Hopper）通过高带宽、低延迟、缓存一致的 **NVLink-C2C** 互联，并借助 **ATS（Address Translation Services）** 共享逻辑统一的操作系统页表。其带来的四大核心收益在官方指南 4.1.1 节中有精确界定：

1. **零缺页并发一致性**：无需通过删除对方 PTE 和触发缺页中断来维持一致性；`cudaDevAttrDirectManagedMemAccessFromHost = 1` 使主机可直接访问常驻 GPU 的 HBM 数据而不把页拉回 CPU。
2. **缓存行粒度消除页级伪共享（False Sharing）**：当 CPU 写地址 `base + 0` 而 GPU 写地址 `base + 128`（位于同一 `64 KiB` 页内不同缓存行）时，软件一致性系统会因页级互斥陷入剧烈乒乓迁移，而硬件一致性系统完全无争用。
3. **原生跨处理器原子操作（`cudaDevAttrHostNativeAtomicSupported = 1`）**：CPU 线程与 GPU 线程可使用 `libcu++` 的 `cuda::atomic_ref`、`cuda::barrier`、`cuda::semaphore` 直接对同一地址（甚至 `mmap` 文件映射区）执行无缺页硬件原子同步。
4. **NUMA 域原生掌控**：GPU HBM 在 Linux 中可直接暴露为独立 NUMA 节点，支持 `numa_alloc_on_node` / `mbind` 将内存静态锁定到指定主机或设备 NUMA 节点，实现双端直访且彻底关闭迁移。

<div class="callout" markdown="1">

**Grace Hopper 两大隐蔽性能陷阱（必避！）**：

1. **宿主小页 PTE 继承陷阱**：因为 GPU 通过 ATS 直接复用 CPU 创建的页表项，若你在主机端用普通 `malloc` 分配了 16 GiB 大数组且 OS 按默认 `64 KiB`（或 x86 模拟的 `4 KiB`）建表，GPU 随机访问该数组时将遭遇惨烈的 **GPU TLB Thrashing**。**对策**：对大块系统分配内存启用大页（`mmap(..., MAP_HUGETLB)` / Transparent Huge Pages 2 MiB），或直接使用默认按 2 MiB 映射 GPU 常驻页的 `cudaMallocManaged`。
2. **CPU 写常驻 GPU 内存的 Write-Allocate 放大陷阱**：大多数 CPU 架构要求所有 Store 指令先经过 CPU Cache 层次结构；若数据物理常驻在 GPU HBM，CPU 每次写入（一旦该缓存行从 CPU Cache 被驱逐）都会先触发 **Read-For-Ownership（RFO）**，经 NVLink-C2C 将整个缓存行从 GPU 拉到 CPU，写完后再被 GPU 读回。**对策**：凡是“CPU 频繁生产、GPU 消费”的小数据包，务必将其锚定在 Host 内存（`SetPreferredLocation(Host)` + `SetAccessedBy(Host)`），让 GPU 直接异步读 Host 内存！

</div>

## 4. `cudaMemAdvise` 与预取/丢弃策略的底层页表状态机对比

官方指南 4.1.4 节强调：**性能提示绝不改变程序正确性，但用错会比默认行为更慢**（因为每次提示调用都有主机端驱动与页表维护开销）。要精准选型，必须看透每个 API 到底修改了哪些 PTE 标志位和物理副本。

### 4.1 `SetReadMostly` vs `SetPreferredLocation` + `SetAccessedBy` 核心对比

| 维度 | `cudaMemAdviseSetReadMostly` | `cudaMemAdviseSetPreferredLocation` + `SetAccessedBy` | `cudaMemPrefetchAsync` | `cudaMemDiscardBatchAsync` / `DiscardAndPrefetch` |
| --- | --- | --- | --- | --- |
| **底层核心机制** | **硬件只读页复制（Read Duplication）** | **物理页锚定（Pin Home）+ 预建立跨总线直接映射 PTE** | **流有序异步批量 DMA 迁移**（利用 Copy Engine） | **标记页内容失效，跳过驱逐/预取时的物理数据拷贝** |
| **物理副本数量** | 多份（访问它的每个 GPU 与 CPU 可各持一份本地只读副本） | **单份**（严格保留在 PreferredLocation，不因远程访问而迁移） | 单份（除非同时开启 `ReadMostly`，此时变为向目标创建只读副本） | 逻辑丢弃旧内容，仅在目标侧分配/映射脏页框 |
| **本地读取带宽** | **全速本地 HBM / Host DRAM 带宽**（多 GPU 并发读均满速） | Home 端全速；远程端受 PCIe / NVLink-C2C 带宽限制 | 预取完成后全速本地 HBM 带宽 | 写入后全速本地 HBM 带宽 |
| **写入代价** | **极高！** 任一处理器写入均会触发所有其他处理器只读副本的 **PTE 失效 + TLB Shootdown** | 低（Home 端本地直接写，无副本失效广播） | 正常本地写入代价 | 写入自动撤销 Discard 状态，无多余回写 |
| **与 `cudaMemPrefetchAsync` 联动** | 预取到多块 GPU 时触发**只读广播复制**而非来回迁移 | `PrefetchAsync` 可**覆盖** `PreferredLocation` 强制迁出 | 本身即异步迁移执行引擎，流内严格保序 | `DiscardAndPrefetch` 一步完成“免拷贝迁页至目标端” |
| **最佳适用场景** | 多 GPU 共享只读查找表、推理权重、外层偶发更新 + 内层密集只读循环 | CPU-GPU 高频小数据交换、GPU 显存不足时将冷表固定在 Host、阻止 Grace Hopper Access Counter 迁移 | 阶段性大块张量搬运、消除冷启动缺页风暴、与计算流重叠 | 显存超额订阅下的中间激活张量（Activations）、Scratchpad 缓冲区，**直接砍掉高达 50% 冗余 D2H 驱逐流量** |

### 4.2 三种 Device-to-Host 结果回传模式的工程选型（第 4.1.1.2.10 节）

当 GPU 算完结果需要交回 CPU 时，并非只有 `cudaMemcpyAsync` 一条路。指南给出三种模式的精确决策树：

1. **方案 1：显式拷贝（`cudaMemcpyAsync`）** —— 数据常驻 GPU，GPU 写本地 HBM，随后由独立 Copy Engine 异步搬运到 Host 缓冲区。
   - **何时选用**：传输数据量较大，且 GPU 上有**其他独立 Kernel 可并行执行**时。Copy Engine 可与 CPU/GPU 双端计算完全重叠；但注意 Copy Engine 数量有限，若搬运位于绝对关键路径且无其他计算，带宽可能略逊于设备核函数直写。
2. **方案 2：设备直接写入（Device Direct Write）** —— 用 `SetPreferredLocation(Host)` + `SetAccessedBy(Host)` 将结果缓冲锚定在 Host 内存，GPU Kernel 算完直接跨总线写入 Host DRAM。
   - **何时选用**：**设备端在主机读完结果前处于空闲等待（Starved）状态**，或者传输为小块同步信号/标量结果。因为 GPU 拥有海量并发写事务，其跨总线写带宽显著高于单线程 CPU 跨总线读 GPU 显存的带宽。
3. **方案 3：主机直接读取（Host Direct Read）** —— 用 `SetPreferredLocation(Device)` + `SetAccessedBy(Device)` 将数据锚定在 GPU（在 `directManagedMemAccessFromHost = 1` 系统上辅以 `SetAccessedBy(Host)`），GPU 写本地 HBM 后立即投入下一个 Kernel，由主机按需直接读取部分结果。
   - **何时选用**：主机仅需稀疏抽读一小部分结果，且不希望占用 Copy Engine 或触发整页 D2H 迁移时。

## 5. 多 GPU、混合一致性与受限平台（Windows/WSL/Tegra）避坑清单

1. **多 GPU 与非 P2P 回退陷阱（Windows / Pre-6.0 Linux）**：
   - 在受限范式下（`concurrentManagedAccess == 0`），只要进程触及了不支持 P2P 的 GPU，Linux 会将全部托管分配静默回退到系统内存（全卡跌落至 PCIe 带宽）；Windows 则更激进——**只要机器上插着不支持 P2P 的异构卡，哪怕程序只用单卡，默认也会回退到 Mapped Memory**。
   - **生产修复**：单卡任务务必设置 `CUDA_VISIBLE_DEVICES`；多卡同构 P2P 任务可在 Windows 上设置 `CUDA_MANAGED_FORCE_DEVICE_ALLOC=1` 强制显存分配（若误触非 P2P 卡将立即暴露 `cudaErrorInvalidDevice` 而非静默降速）。
2. **混合一致性系统（如 DGX Station：Grace Hopper + 独立非一致性 GPU）**：
   - 硬件一致性 GPU 与独立软件一致性 GPU 虽共享同一虚拟地址空间，但跨卡共享数据时软件一致性 GPU 会频繁触发缺页迁移；且在混合系统中，软件一致性 GPU 的 `cudaHostRegister` 会降级为 CPU 页表软件镜像（内存承压时可能意外缺页）。**对策**：尽量避免跨两类 GPU 共享统一内存，或用 `SetPreferredLocation` 将共享区钉在 Host / 硬件一致性 GPU 上，或改用显式拷贝。
3. **Windows/WSL 多线程托管内存与 `cudaMemAttachHost`**：
   - 当 `concurrentManagedAccess == 0` 时，任意一个核函数运行期间，CPU 访问**任何**全局可见的托管内存（哪怕是完全不相关的另一块数组）都会立即 **Segmentation Fault**！
   - 多线程主机程序必须按“三步曲”隔离各线程私有流：
     1. 分配时必须传 `cudaMemAttachHost`（防止在绑定私有流之前被其他线程正在运行的 Kernel 判定为“GPU 独占”而引发 Segfault）；
     2. 调用 `cudaStreamAttachMemAsync(my_stream, ptr)` 将其绑定到本线程私有流并同步；
     3. 销毁流前确保无并发风险（销毁流会使关联内存恢复全局可见性）。
4. **局部性域（Locality Domains）限制**：
   - `cudaMemAllocationTypeManaged` 无法与 Locality Domains 组合；需要 NUMA/Chiplet 局部化放置的场景必须切换为局部化锁页内存池或局部化 VMM（`cuMemCreate`）。
5. **`cudaMemcpy*` 方向提示规则**：
   - 只要参数含统一内存指针，已知物理位置就传准确 `cudaMemcpyKind`，不确定时**宁传 `cudaMemcpyDefault` 也绝不传错误方向**；若双指针都是系统分配内存，直接用 `std::memcpy` 或自定义 Kernel，避免经过 `cudaMemcpy*` 驱动路径。

<div class="callout" markdown="1">

**超额订阅（Oversubscription）性能黄金组合**：当单卡处理超出 HBM 容量的大规模张量/图数据时，绝对不要裸跑按需缺页！标准生产流水线应为：
1. 计算下一批 Tile 之前，在独立通信流调用 `cudaMemPrefetchAsync` 批量拉入 HBM；
2. 对只读共享权重/索引表设置 `cudaMemAdviseSetReadMostly`；
3. 对本阶段已消费完毕、后续会被覆写的中间缓冲，调用 `cudaMemDiscardBatchAsync` 或 `cudaMemDiscardAndPrefetchBatchAsync`，彻底消除显存满载驱逐时把无用垃圾数据写回主机 DRAM 的 PCIe 带宽浪费。

</div>

## 6. 深度工程推导与实战自测

{% details 自测题 1（量化推导）：缺页风暴有效带宽与 GPU TLB 覆盖率计算 %}

**题目**：某台配备 PCIe Gen4 x16（有效单向 DMA 带宽 $B_{\text{PCIe}} = 25\,\text{GB/s}$）的 Linux HMM 服务器运行一个 GPU 核函数，需顺序扫描主机端刚由 CPU `malloc` 初始化的 $1\,\text{GiB}$ 浮点数组。假设单次 GPU 缺页往返延迟 $t_{\text{fault}} = 35\,\mu\text{s}$，且该 GPU L2 TLB 容量为 $N_{\text{TLB}} = 1024$ 项。请计算并对比：
1. 若系统被迫逐页触发 `4 KiB` 缺页（最坏无预读场景），完成 $1\,\text{GiB}$ 迁移的理论总耗时与有效带宽是多少？
2. 若 UVM 驱动将其聚合为 `2 MiB` 块迁移，耗时与有效带宽变为多少？
3. 若改在核函数发射前调用一次 `cudaMemPrefetchAsync(ptr, 1GiB, gpuLoc, 0, stream)`，总传输耗时与有效带宽又是多少？
4. 若后续核函数对该 $1\,\text{GiB}$ 数组执行**完全随机访问**，在 Grace Hopper 硬件一致性系统上，主机用默认 `4 KiB` 页 vs `2 MiB` 大页映射时，GPU L2 TLB 命中率上界（忽略局部性）各为多少？

---

**详解与推导**：

1. **`4 KiB` 逐页缺页（无聚合最坏情况）**：
   - 总页数：$N_{4\text{K}} = \dfrac{1\,\text{GiB}}{4\,\text{KiB}} = 262{,}144$ 页。
   - 单页纯 DMA 时间：$t_{\text{DMA},4\text{K}} = \dfrac{4096\,\text{B}}{25 \times 10^9\,\text{B/s}} \approx 0.164\,\mu\text{s} \ll 35\,\mu\text{s}$。
   - 若串行缺页，总耗时 $T_{4\text{K}} \approx 262{,}144 \times 35.164\,\mu\text{s} \approx \mathbf{9.22\,\text{s}}$，有效带宽仅 **$0.116\,\text{GB/s}$**（不足 PCIe Gen4 带宽的 $0.5\%$）。即使硬件并发批处理 $K=32$ 个缺页摊薄中断开销，延迟依然高达数百毫秒。

2. **`2 MiB` 块级缺页聚合**：
   - 总块数：$N_{2\text{M}} = \dfrac{1\,\text{GiB}}{2\,\text{MiB}} = 512$ 块。
   - 单块纯 DMA 时间：$t_{\text{DMA},2\text{M}} = \dfrac{2 \times 2^{20}\,\text{B}}{25 \times 10^9\,\text{B/s}} \approx 83.89\,\mu\text{s}$。
   - 单块总时间：$35 + 83.89 = 118.89\,\mu\text{s}$。
   - 总耗时：$T_{2\text{M}} = 512 \times 118.89\,\mu\text{s} \approx \mathbf{60.87\,\text{ms}}$，有效带宽提升至 **$17.64\,\text{GB/s}$**（利用率约 $70.6\%$）。

3. **单次批量 `cudaMemPrefetchAsync`（$1\,\text{GiB}$）**：
   - 仅需一次主机提交与 DMA 描述符链构建（固定开销约 $35\,\mu\text{s}$），纯 DMA 耗时：
     $$t_{\text{DMA},1\text{G}} = \frac{2^{30}\,\text{B}}{25 \times 10^9\,\text{B/s}} \approx 42.95\,\text{ms}$$
   - 总耗时约 **$42.99\,\text{ms}$**，有效带宽达 **$24.98\,\text{GB/s}$**（利用率 $99.9\%$），且可与另一条流中的 GPU 核函数完全并行重叠。

4. **Grace Hopper 随机访存下的 GPU L2 TLB 覆盖率与命中率上界**：
   - 使用 `4 KiB` 页：$\text{TLB Reach} = 1024 \times 4\,\text{KiB} = 4\,\text{MiB}$，均匀随机访问 $1\,\text{GiB}$ 时的理论命中率仅为：
     $$H_{4\text{K}} = \frac{4\,\text{MiB}}{1024\,\text{MiB}} = \mathbf{0.39\%}$$
     （超过 $99.6\%$ 的访存触发 TLB Miss 与页表遍历！）
   - 使用 `2 MiB` 大页：$\text{TLB Reach} = 1024 \times 2\,\text{MiB} = 2\,\text{GiB} > 1\,\text{GiB}$，全部 $512$ 个页表项可**完整常驻 L2 TLB**，稳态命中率达 **$100\%$**！

{% enddetails %}

{% details 自测题 2（策略选型与页表状态机）：三大典型负载的 `cudaMemAdvise` 精确配方 %}

**题目**：请为以下三种典型异构计算负载设计最优的统一内存 API 组合，并说明底层物理副本数与 PTE 变化：
- **场景 A**：4 卡 NVLink 服务器执行推理，外层循环每 1000 步由 CPU 更新一次 512 MiB 共享嵌入表，内层 1000 步内 4 张 GPU 同时只读该表。
- **场景 B**：CPU 线程在一个紧密循环中，每次写入一个 64 字节的控制结构体 `ControlBlock`，随即启动 GPU 核函数读取该结构体并等待完成（每轮迭代间隔可能发生 CPU 缓存驱逐）。
- **场景 C**：单卡 80 GiB HBM 训练超长序列，激活值缓冲总计 120 GiB（超额订阅）；每层前向计算复用一块已反向传播消费完毕的 2 GiB 临时激活缓冲 `act_buf`，此时 `act_buf` 已被驱逐回主机内存，下一层前向需要将其迁回 GPU 并完全覆写。

---

**详解与工程配方**：

- **场景 A（读多写少 + 多卡并发读）**：
  - **配方**：初始化后调用 `cudaMemAdvise(table, 512MiB, cudaMemAdviseSetReadMostly, loc)`；每轮外层 CPU 写完更新后，对 `dev = 0..3` 循环调用 `cudaMemPrefetchAsync(table, 512MiB, {Device, dev}, 0, stream[dev])`。
  - **底层状态机**：开启 `ReadMostly` 后，4 次 `cudaMemPrefetchAsync` 不会触发跨卡抢夺迁移，而是为 4 张 GPU 各自建立**本地 HBM 只读物理副本**（共 4 份设备副本 + 主机副本），内层 1000 步全部享受本地 HBM 满速读取；仅在下一轮外层 CPU 写入时触发一次各卡只读 PTE 失效（代价被 1000 步分摊，几乎为零）。

- **场景 B（CPU 高频小数据生产 + GPU 消费）**：
  - **配方**：分配后立即调用：
    ```cpp
    cudaMemLocation hostLoc = {.type = cudaMemLocationTypeHost};
    cudaMemAdvise(ctrl, sizeof(ControlBlock), cudaMemAdviseSetPreferredLocation, hostLoc);
    cudaMemAdvise(ctrl, sizeof(ControlBlock), cudaMemAdviseSetAccessedBy, hostLoc);
    // 可选：对 GPU 设置 SetAccessedBy(gpuLoc) 预建远程直连映射
    ```
  - **底层状态机**：物理页唯一且严格锚定在 Host DRAM，GPU 页表直接建立指向主机内存的远程映射 PTE。CPU 每次写 `*ctrl` 均命中本地主机内存（彻底消除 GPU 常驻时 CPU 写入引发的 Write-Allocate RFO 跨总线拉取，也消除软件一致性系统的双向缺页）；GPU 直接异步跨总线读取 64 字节，零迁移、零缺页。

- **场景 C（超额订阅 + 覆写型临时缓冲）**：
  - **配方**：消费完旧激活值后，在需要重新在 GPU 上覆写 `act_buf` 前，调用 `cudaMemDiscardAndPrefetchBatchAsync(&act_buf, &sz, 1, &gpuLoc, &idx0, 1, 0, stream)`（或在消费完毕瞬间先调用 `cudaMemDiscardBatchAsync` 防止驱逐阶段发生 D2H 回写）。
  - **底层状态机**：普通 `cudaMemPrefetchAsync` 会把主机内存里已经作废的 2 GiB 旧激活数据经 PCIe 完整拷贝回 GPU HBM；而 `Discard` 标志告诉 UVM 驱动“页内旧字节无效”，因此驱逐时直接释放 HBM 物理页框（**省去 2 GiB D2H 拷贝**），再次 `DiscardAndPrefetch` 时仅在 GPU HBM 分配并映射空页框（**省去 2 GiB H2D 拷贝**），总 PCIe 流量直降 $100\%$！

{% enddetails %}

{% details 自测题 3（生产故障排查）：定位三大隐蔽统一内存 Bug %}

**题目**：以下三段代码在迁移到新环境后均出现了崩溃或诡异异常，请结合第 4.1 节规范精准定位根因并给出修复代码：

1. **故障 1（Linux HMM 服务器，计算能力 8.9）**：团队将 Grace Hopper 上跑通的异构同步代码（使用 `mmap(NULL, 4096, PROT_READ|PROT_WRITE, MAP_PRIVATE, fd, 0)` 映射临时文件，随后 CPU 与 GPU 并发调用 `cuda::atomic_ref{*ptr}` 握手）迁移到配备 PCIe RTX 4090 + Linux 6.5 HMM 的机器上，程序偶发死锁或数据损坏。
2. **故障 2（Windows 11 多线程服务）**：2 个 CPU 线程各自调用 `run_task()`：先创建自己的 `cudaStream_t stream`，再调用 `cudaMallocManaged(&data, bytes)`（未传额外标志），随后调用 `cudaStreamAttachMemAsync(stream, data)` 并在循环中交替执行 Kernel 与 `host_process(data)`。单线程测试 100% 通过，双线程并发时偶尔在初始化或销毁阶段抛出 Access Violation / Segmentation Fault。
3. **故障 3（Windows 11 工作站插有一张 RTX 4090 与一张旧款亮机卡）**：开发者只用 `cudaMallocManaged` 在 RTX 4090 上跑单卡矩阵计算，性能实测却只有 PCIe 带宽水平，仿佛数据根本没放进 RTX 4090 的 24 GiB 显存。

---

**根因剖析与修复方案**：

1. **故障 1 根因**：Linux HMM 属于**软件一致性系统**（`hostNativeAtomicSupported == 0`）。官方指南第 4.1.1.1.1 节与第 4.1.1.2.4 节明确规定：**在不支持 `hostNativeAtomicSupported` 的软件一致性系统（包括 Linux HMM）上，设备端对文件映射内存（file-backed memory）执行原子操作属于未定义行为**（因为文件页不支持在 HMM 中走设备端缺页迁移模拟原子）。
   - **修复**：将跨处理器原子握手变量从文件映射内存改为匿名系统内存（`malloc` / `mmap(..., MAP_ANONYMOUS)`）或 `cudaMallocManaged` 托管内存，或仅在检查到 `cudaDevAttrHostNativeAtomicSupported == 1` 时启用文件映射原子路径。

2. **故障 2 根因**：Windows 平台 `concurrentManagedAccess == 0`。存在**两个竞争窗口**：
   - **分配窗口**：`cudaMallocManaged(&data, bytes)` 默认标志为 `cudaMemAttachGlobal`。若线程 A 刚分配完 `data`、尚未执行 `cudaStreamAttachMemAsync(streamA, data)` 时，线程 B 的 Kernel 正巧在 GPU 上运行，则 `data` 对所有流可见且被 GPU 独占，线程 A 任何 CPU 访存都将触发段错误！
   - **销毁窗口**：`cudaStreamDestroy(stream)` 会令原本绑定在该流上的托管内存**恢复为全局可见性**。若线程 A 先销毁了 `streamA` 且在 `cudaFree(data)` 前（或复用了该内存）另有线程 B 的 Kernel 在跑，同样会违背独占语义。
   - **修复**：分配时必须显式传入 `cudaMemAttachHost`（`cudaMallocManaged(&data, bytes, cudaMemAttachHost)`），随后立即绑定私有流并 `cudaStreamSynchronize(stream)`；退出前先 `cudaStreamSynchronize(stream)`，再 `cudaFree(data)`，最后销毁流（或确保销毁流后不再从 CPU 访问该内存）。

3. **故障 3 根因**：Windows 受限统一内存模式下，如果系统中存在**不具备 P2P 兼容性的异构 GPU**（如 RTX 4090 + 另一代架构的亮机卡），**无论程序实际是否用到第二张卡，CUDA 驱动都会自动将所有托管分配回退为位于系统内存的 Mapped Memory**，导致 RTX 4090 只能走 PCIe 读主机内存！
   - **修复**：启动进程前设置环境变量 `CUDA_VISIBLE_DEVICES=0`（仅暴露目标 RTX 4090），或设置 `CUDA_MANAGED_FORCE_DEVICE_ALLOC=1` 强制托管内存物理分配于设备显存。

{% enddetails %}
