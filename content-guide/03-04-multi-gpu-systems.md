单块 GPU 的芯片面积受限于光罩尺寸（Reticle Limit，约 $858\,\text{mm}^2$），HBM 堆叠数量与供电功耗也存在物理上限。当大语言模型参数量突破百亿/千亿级（例如 Llama-3 70B/405B 在 BF16 下仅权重即需 $140\text{–}810\,\text{GB}$，训练状态更超 TB 级）或科学计算网格规模超越单卡显存时，**多 GPU 协同计算（Multi-GPU Computing）**成为突破算力、显存容量与显存带宽三重天花板的唯一路径。本节精学版将从物理互联拓扑、主机软件架构范式、UVA 指针路由与跨卡事件同步语义、内存一致性模型以及集合通信库（NCCL）五个维度，彻底拆解多 GPU 系统的底层硬件机理与工程最佳实践。

## 1. 章节定位与多卡扩展的系统第一性原理

在单卡优化（如合并访存、Shared Memory 分块、CUDA Stream 计算/传输重叠）触及单芯片 Roofline 极限后，系统扩展进入 **Scale-Up（单节点/超节点多卡高带宽互联）** 与 **Scale-Out（多节点网络扩展）** 阶段。官方指南 3.4 节位于整个 CUDA 体系中承上启下的关键枢纽：

```text
CUDA 多卡技术栈学习映射：
3.4 Multi-GPU 基础架构（本节）
  ├── 物理互联层  ──▶ PCIe Root Complex / PCIe Switch P2P / NVLink & NVSwitch / PCIe ACS & IOMMU
  ├── 进程与上下文 ──▶ cudaSetDevice / 单进程多线程 (UVA) vs 多进程 (CUDA IPC / VMM)
  ├── 异步同步层  ──▶ 跨设备 Stream/Event 语义 / cudaStreamWaitEvent / NULL Stream 隐式双卡屏障
  ├── 内存一致性  ──▶ 细粒度 P2P Load/Store / thread_scope_system / 跨卡原子操作限制
  └── 高层通信层  ──▶ Compute Fabric Transport (逻辑端点+偏移) / NCCL / NVSHMEM / GPUDirect RDMA
```

从分布式并行理论看，多卡系统的性能收益始终受限于**计算通信比（Compute-to-Communication Ratio）**。使用经典的 **$\alpha$-$\beta$ 通信开销模型**，传输 $M$ 字节数据的耗时可表示为：

$$T_{\text{comm}}(M) = \alpha + \frac{M}{\beta}$$

其中 $\alpha$ 为端到端固定启动与传播延迟（Latency），$\beta$ 为有效链路带宽（Effective Bandwidth）。若多卡系统包含 $N$ 块 GPU，单卡本地计算时间为 $T_{\text{comp}}(N)$，则强扩展（Strong Scaling）下的系统加速比上限为：

$$S(N) = \frac{T_{\text{comp}}(1)}{T_{\text{comp}}(N) + T_{\text{exposed\_comm}}(N)}$$

其中 $T_{\text{exposed\_comm}}(N)$ 表示**无法被计算流水线隐藏（Exposed）**的跨卡通信耗时。现代多卡系统优化的所有底层技术——启用 P2P 消除主机内存中转、升级 NVSwitch 拉高对分带宽 $\beta$、利用 `cudaStreamWaitEvent` 与 `cudaMemcpyPeerAsync` 重叠计算与通信——本质上都是在最小化 $\alpha$、最大化 $\beta$，并把 $T_{\text{exposed\_comm}}$ 压缩至趋近于零。

---

## 2. 物理多卡互联拓扑深度剖析：PCIe Root Complex vs PCIe Switch vs NVLink / NVSwitch

决定多 GPU 通信性能上限的，首先是底层的**物理互联拓扑（Physical Interconnect Topology）**。同样一句 `cudaMemcpyPeerAsync(p1, 1, p0, 0, size)` 或内核内直接解引用对端指针 `p0[idx]`，在不同硬件拓扑下会走出完全不同的物理数据通路，实测带宽可相差 **30 倍以上**。

### 2.1 三类物理数据通路架构对比（ASCII 硬件级图解）

```text
================================================================================
(A) 无 P2P 主机中转 / 开启 PCIe ACS 强制绕行 Root Complex（最低效通路）
================================================================================
   [ GPU 0 HBM ]                                            [ GPU 1 HBM ]
         |  (1) PCIe D2H                                          ^  (4) PCIe H2D
         v                                                        |
   +---------------+   (2) ACS 强制上行 / Staging    +---------------+
   |  PCIe Switch  | ------------------------------> |  PCIe Switch  |
   +---------------+                                 +---------------+
         |                                                        ^
         v                                                        |
   +-----------------------------------------------------------------------+
   |          CPU Socket 0 Root Complex  <== UPI/xGMI ==>  CPU Socket 1    |
   |  [ 若未启用 P2P：数据必须先写入 Host DRAM Staging Buffer 再由 DMA 读出 ]  |
   |  [ 若开启 PCIe ACS：所有 P2P TLP 数据包被强行重定向经由 Root Complex 转发 ]|
   +-----------------------------------------------------------------------+
   * 瓶颈：双倍 PCIe 流量、受限于 CPU Root Complex 与跨 Socket 互联带宽，对分带宽崩溃！

================================================================================
(B) 同 PCIe Switch 下的直连 P2P（禁用 ACS + 裸机禁用 IOMMU）
================================================================================
   [ GPU 0 HBM ]                                            [ GPU 1 HBM ]
         |                                                        ^
         | (1) P2P DMA / BAR1 Load-Store                          | (3) Direct TLP
         v                                                        |
   +-----------------------------------------------------------------------+
   |                    PCIe Switch (e.g., Broadcom PEX)                   |
   |        (2) 交换芯片内部 Crossbar 直接路由，完全绕过 CPU 与 Host DRAM！     |
   +-----------------------------------------------------------------------+
                                       | (控制面/低频主机流量)
                            [ CPU Root Complex ]
   * 优势：零 Host DRAM 拷贝、极低延迟；但受限于单卡 PCIe x16 带宽及 Switch 上行树结构。

================================================================================
(C) NVLink + NVSwitch 全对等无阻塞交换架构（All-to-All Full Bisection Bandwidth）
================================================================================
   [ GPU 0 ]   [ GPU 1 ]   [ GPU 2 ]   [ GPU 3 ]  ...  [ GPU 7 ]   (HGX 8-GPU)
     ||||        ||||        ||||        ||||            ||||      (每卡 18 条 NVLink 通道)
   +=======================================================================+
   |              NVSwitch Fabric (All-to-All Non-Blocking Crossbar)       |
   |   * 任意 GPU 对之间独立直连，并发通信零争用，提供全对分带宽 (Full Bisection)   |
   |   * 支持细粒度硬件一致性 Load/Store 与网内归约 (NVLS / SHARP In-Network)   |
   +=======================================================================+
   * HGX H100 (NVLink Gen4)：单卡 900 GB/s 双向带宽，8 卡对分带宽 3.6 TB/s
   * GB200 NVL72 (NVLink Gen5)：单卡 1.8 TB/s 双向带宽，72 卡全互联 130 TB/s 总带宽
```

### 2.2 硬件互联规格与 `nvidia-smi topo -m` 拓扑指标对照表

在 Linux 服务器上执行 `nvidia-smi topo -m` 可以直接查看任意两块 GPU 之间的互联代号。下表汇总了工程中常见的物理互联层级及其量化特性：

| 互联层级 | `nvidia-smi topo -m` 代号 | P2P 直连支持 | 单卡双向峰值带宽（典型值） | 硬件跳数与瓶颈点 | 典型系统形态 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **跨 CPU Socket（UPI / xGMI）** | `SYS` | 通常不支持（或极慢） | $\sim 20\text{–}64\,\text{GB/s}$（共享争用） | GPU $\to$ RC0 $\to$ 跨槽总线 $\to$ RC1 $\to$ GPU | 双路服务器不同 Socket 下的 PCIe 卡 |
| **同 NUMA 节点跨 Host Bridge** | `NODE` | 视芯片组而定 | $\sim 30\text{–}100\,\text{GB/s}$ | 经由 CPU 内部片上互联（Mesh/Infinity Fabric） | 多 CCD/Tile 架构 CPU 同槽不同 PCIe 根端口 |
| **同 PCIe Host Bridge（RC）** | `PHB` | 视主板/BIOS 而定 | PCIe Gen4: $\sim 52\,\text{GB/s}$<br>PCIe Gen5: $\sim 108\,\text{GB/s}$ | 必须经由 CPU Root Complex 转发，易成瓶颈 | 无独立 PCIe Switch 的标准直插主板 |
| **同单个 PCIe Switch** | `PIX` | **支持**（需关闭 ACS） | PCIe Gen4 x16: $\sim 56\,\text{GB/s}$<br>PCIe Gen5 x16: $\sim 112\,\text{GB/s}$ | 仅一跳 PCIe Switch Crossbar，不经过 CPU | 4 卡/8 卡 PCIe GPU 服务器（带 PEX Switch） |
| **直连 NVLink 桥/网格** | `NV1`–`NV18` | **原生高速支持** | NVLink Gen3: $600\,\text{GB/s}$<br>NVLink Gen4: $900\,\text{GB/s}$ | 点对点专用高速 SerDes；非 NVSwitch 限制最多 **8** 个 Peer | 2-way NVLink Bridge、早期 SXM2 立方体拓扑 |
| **NVSwitch 全交换织物** | `NV12` / `NV18` | **全对等无阻塞支持** | H100: $900\,\text{GB/s}$<br>B200: $1800\,\text{GB/s}$ | 单跳全交叉矩阵，**全对分带宽（Full Bisection）** | DGX/HGX A100/H100/B200、GB200 NVL72 |

### 2.3 对分带宽（Bisection Bandwidth）与 Linux IOMMU / PCIe ACS 硬件陷阱

**对分带宽（Bisection Bandwidth）**定义为：将系统中的所有 $N$ 块 GPU 划分为规模相等的两半（各 $N/2$ 块），跨越该切割面的所有物理链路在**最坏割法下的最小总带宽**。它直接决定了 All-to-All（如 MoE 模型专家路由）和 AllReduce（如梯度同步）等全局集合通信的性能下限：

- 在 **NVSwitch 全交换架构**中，每个 GPU 拥有 $BW_{\text{bi}}$ 双向带宽（单向发 $BW_{\text{uni}} = BW_{\text{bi}}/2$，单向收 $BW_{\text{uni}}$）。将 $N$ 卡等分为左右两组 $N/2$ 卡并发互发数据时，系统可提供的对分带宽达到理论极值：
  $$BW_{\text{bisection}}^{\text{NVSwitch}} = \frac{N}{2} \times BW_{\text{bi}} = N \times BW_{\text{uni}}$$
  例如 8 卡 H100 HGX（单卡单向 $450\,\text{GB/s}$，双向 $900\,\text{GB/s}$）的对分带宽高达 $4 \times 900\,\text{GB/s} = 3.6\,\text{TB/s}$。
- 而在**开启 PCIe ACS（Access Control Services）**的 PCIe 系统中，即便 GPU 0 与 GPU 1 物理上插在同一颗 PCIe Switch 芯片下，ACS 也会出于虚拟化安全隔离目的，强制禁止 Switch 执行本地点对点转发，迫使每一个 TLP（Transaction Layer Packet）上行至 CPU Root Complex，经过 IOMMU 地址翻译与权限检查后再下行发往目标 GPU。这不仅将单次传输延迟翻倍，更会让同一 Switch 下所有 GPU 的 P2P 流量全部挤占唯一一条 x16 上行链路，**直接将多卡对分带宽砍成单条 PCIe x16 链路带宽**！

<div class="callout" markdown="1">

**裸机 Linux 与虚拟机下的 IOMMU / ACS 黄金配置法则（对应官方 3.4.2.5 节）**

1. **裸机 Linux（Bare-Metal Linux）**：**必须在内核启动参数中禁用 IOMMU**（例如 Intel 平台不开启 `intel_iommu=on` 或显式 `iommu=off`，AMD 平台 `amd_iommu=off`），并在 BIOS 或通过 `setpci` 关闭 PCIe Switch 端口的 **ACS（Access Control Services）**。官方明确警告：Linux 裸机下开启 IOMMU 进行 PCIe P2P 传输不受驱动支持，甚至会导致**静默显存数据损坏（Silent Device Memory Corruption）**！
2. **虚拟机直通（VM PCIe Pass-Through）**：相反，在云主机/虚拟化环境中将物理 GPU 直通给 Guest VM 时，**必须开启宿主机的 IOMMU 并使用 VFIO 驱动**，CUDA 驱动原生支持经由 VFIO 的安全直通映射。
3. **Windows 平台**：Windows 的 WDDM/TCC 驱动模型与 IOMMU 交互机制不同，不存在上述裸机 Linux 的 IOMMU 破坏性限制。

</div>

---

## 3. 多卡软件架构范式对比：单进程多线程 vs 多进程（MPI / DDP + IPC / NCCL）

官方指南列举了 5 种主流的多 GPU 编程模式。在真实 AI 基础设施与 HPC 工程中，最核心的架构选型抉择集中在**模式二（单进程多线程）**与**模式三（单卡单进程，多进程架构）**之间。

### 3.1 常见多 GPU 编程模式全景对比

| 架构维度 | 单进程单线程（1T-NG） | 单进程多线程（NT-NG，1 线程/卡） | 多进程单卡（NP-NG，MPI / PyTorch DDP） | 跨节点多进程（NVLink Fabric / RDMA） |
| :--- | :--- | :--- | :--- | :--- |
| **设备切换方式** | 频繁调用 `cudaSetDevice(i)` 轮询分发 | 每个主机线程初始化时调用一次 `cudaSetDevice(tid)` | 每个进程通常通过 `CUDA_VISIBLE_DEVICES` 或 `local_rank` 绑定 1 块 GPU | 各节点独立 OS 进程 + 全局 Rank 拓扑路由 |
| **虚拟地址空间** | 进程内统一 UVA | 进程内统一 UVA（零句柄导出开销） | **进程间地址空间隔离**，需显式跨进程共享 | 跨 OS 隔离，依赖 Fabric Handle / RDMA MR |
| **卡间共享机制** | 直接 `cudaDeviceEnablePeerAccess` + `cudaMemcpyPeerAsync` | 直接 UVA 指针解引用 / `cudaMemcpyPeerAsync` | **CUDA Legacy IPC**（节点内）或 **VMM API**（单/多节点） | **VMM Multi-Node IPC / Compute Fabric / GPUDirect RDMA** |
| **CPU 发射瓶颈** | 极易受单核 CPU Launch 开销串行化制约 | 多核并发 Launch；但在 Python 中受 **GIL 锁严重阻塞** | **零 GIL 争用**，完美并行发射内核，无全局堆锁竞争 | 与单节点多进程架构无缝一致 |
| **NUMA 亲和性** | 单线程无法同时亲和两个 CPU Socket | 需手动 `pthread_setaffinity_np` 将线程绑定至对应 GPU 所属 NUMA 节点 | 启动器（`torchrun` / `mpirun --bind-to`）天然按进程绑定 NUMA 与内存策略 | 集群调度器（Slurm/K8s）自动执行拓扑感知亲和绑核 |
| **故障隔离与扩展性** | 单卡异常即全进程崩溃；仅限单节点 | 单卡异常即全进程崩溃；仅限单节点 | 进程级故障隔离；**无需重写即可从单机 8 卡平滑扩展至万卡集群** | 大规模分布式训练与推理（Megatron-LM、vLLM）标准形态 |

### 3.2 单进程多线程 vs 多进程：何时该用哪一种？

1. **优先选择“单进程多线程（每卡一主机线程）”的场景**：
   - 纯 C++ / Rust 低延迟推理引擎或图形/物理仿真引擎，明确仅部署在**单台多卡工作站/服务器**内；
   - 算法需要在多块 GPU 与共享主机内存之间进行极低延迟的细粒度指针共享，且不希望引入 MPI/进程通信的序列化开销；
   - **关键工程规范**：必须在每个工作线程启动后第一时间调用 `cudaSetDevice(dev_id)` 并将该线程绑定到距离 `dev_id` 最近的 CPU NUMA 节点，否则跨 Socket 访存主机会导致 H2D/D2H 带宽腰斩。

2. **优先选择“多进程（每卡一独立进程，如 PyTorch DDP / MPI）”的场景**：
   - **所有基于 Python 的 AI 训练与推理框架**（PyTorch、JAX、vLLM、SGLang）：彻底规避 Python 全局解释器锁（GIL），让每块 GPU 拥有专属的 CPU 控制线程与 CUDA 内存池；
   - **需要多机扩展（Scale-Out）的任何系统**：多进程架构通过统一的 Rank 抽象屏蔽了单机与多机的边界——节点内自动走 NVLink / CUDA IPC / VMM 共享显存，跨节点自动切换为 InfiniBand / RoCE GPUDirect RDMA 或多节点 NVLink Fabric；
   - **高可靠性生产服务**：单个进程 OOM 或触发非法访存不会污染同机其他进程的虚拟地址空间。

### 3.3 从全局 `cudaDeviceEnablePeerAccess` 到 VMM 与 Compute Fabric Transport 的演进

官方指南在 3.4.2.2 节的 **Note** 与 3.4.2.6 节中揭示了大规模多 GPU 系统中一个极易被忽视的**底层驱动可扩展性瓶颈**：

1. **经典全局 P2P（`cudaDeviceEnablePeerAccess`）的乘法级开销陷阱**：
   当你执行 `cudaSetDevice(1); cudaDeviceEnablePeerAccess(0, 0);` 时，CUDA 驱动并不只是设置一个布尔开关——它必须将设备 0 上**已存在的所有显存分配**以及**未来每一次 `cudaMalloc` 的新分配**的物理显存页，全部即时建立映射到设备 1 的 GPU 页表（Page Tables）中，并在 PCIe BAR1 或 NVLink 路由表中完成登记。
   - 若系统中有 $G$ 块 GPU 互相开启了全互联 P2P，那么在某块卡上执行**任意一次普通 `cudaMalloc`**，驱动都必须同步更新其他 $G-1$ 块卡的页表与 TLB！
   - 当集群规模扩大或分配频次极高时，总页表维护开销呈 $O(G \cdot K)$ 乘法级膨胀（$K$ 为分配次数），不仅拖慢内存分配延迟，还可能耗尽 PCIe BAR 窗口或 GPU MMU 页表容量；此外，非 NVSwitch 系统还存在每设备最多 **8 条**对端连接的硬件上限。

2. **进阶方案 1：CUDA 虚拟内存管理（VMM API）按需细粒度授权**：
   通过底层驱动 API（`cuMemAddressReserve` $\to$ `cuMemCreate` $\to$ `cuMemMap` $\to$ `cuMemSetAccess`），开发者将虚拟地址保留、物理显存分配与**访问权限映射**彻底解耦：
   - 95% 仅限本卡使用的中间激活张量、临时工作区（Workspace），**绝不映射给对端 GPU**，分配零额外开销，且跨卡越界访问会被 MMU 硬件直接捕获，大幅提升调试安全性；
   - 仅对明确需要跨卡共享的通信缓冲区（如 NCCL Ring Buffer、KV-Cache 共享页）调用 `cuMemSetAccess` 授予指定 Peer 权限，并支持通过 `cuMemExportToShareableHandle` 在 Linux/Windows 上实现单节点乃至多节点 NVLink Fabric 级别的跨进程 IPC。

3. **进阶方案 2：Compute Fabric Transport（面向超大规模 NVLink 织物）**：
   当 NVLink 互联域扩展至数十乃至上百块 GPU（如 72 卡 GB200 NVL72 或更大规模超节点）时，哪怕按需映射，让每块 GPU 在自己的虚拟地址空间中为整个织物内所有对端张量维护页表映射与 TLB 一致性，依然会面临地址空间碎片与 TLB Thrashing 压力。
   **Compute Fabric Transport** 彻底跳出了“先映射虚拟地址再 Load/Store”的传统范式：它通过**逻辑端点 ID（Logical Endpoint ID）**定位目标对端资源组，用**偏移量（Offset）**指定组内位置，并由硬件发起显式的异步织物传输操作，成为下一代超大规模通信库（如 NCCL / NVSHMEM）的核心底层传输引擎。

---

## 4. 跨 GPU 流、事件同步与 UVA 指针路由微架构解析

多卡编程中最隐蔽的 Bug 往往不是算子算错，而是**设备上下文（Current Device）与流/事件归属设备不匹配**，或是误用**隐式默认流导致多卡完全串行化**。

### 4.1 跨设备 API 行为全景矩阵（严格对照官方 3.4.1.3 节）

假设主机线程当前通过 `cudaSetDevice(1)` 处于 **Device 1** 上下文；`s0`, `e0` 创建于 **Device 0**，`s1`, `e1` 创建于 **Device 1**。下表精确给出了每个 CUDA Runtime API 的合法性与底层原因：

| CUDA API 调用示例（当前设备 = Device 1） | 执行结果 | 底层微架构与驱动原因解析 |
| :--- | :---: | :--- |
| `MyKernel<<<grid, block, 0, s0>>>(...)` | **失败**（`cudaErrorInvalidResourceHandle`） | 内核发射强依赖当前设备上下文的已加载二进制模块（Cubin/Function Handle），不可跨越到 `s0` 所属的 Device 0 上下文执行 |
| `cudaMemcpyAsync(dst, src, sz, kind, s0)` | **成功** | 拷贝命令直接入队至 `s0` 对应的拷贝引擎队列，源/目的物理位置由 UVA 指针属性或 Peer 参数独立解析，不依赖当前设备 |
| `cudaEventRecord(e0, s1)` 或 `cudaEventRecord(e1, s0)` | **失败** | Event 底层依赖归属 GPU 的硬件时间戳计数器与命令处理器（GSP/Copy Engine）打点，Event 与 Stream 必须同属一块 GPU |
| `cudaEventElapsedTime(&ms, e0, e1)` | **失败** | 两块独立 GPU 的片上时钟域（Clock Domain）相互异步、无硬件全局同步时钟，无法直接相减计算精确耗时 |
| `cudaEventSynchronize(e0)` / `cudaEventQuery(e0)` | **成功** | 纯主机端轮询/等待设备 `e0` 写回主机可见内存的完成标记（Semaphore/Fence Value），与当前线程绑定的设备无关 |
| `cudaStreamWaitEvent(s1, e0, 0)` | **成功** | **跨卡零主机阻塞同步核心原语！** 驱动让 Device 1 的命令处理器在流 `s1` 中插入硬件信号量等待指令，直到 Device 0 完成 `e0` 写回信号后自动放行 `s1` 后续任务 |
| Device 0 Default Stream vs Device 1 Default Stream | **并发/乱序执行** | 每块 GPU 拥有各自独立的默认流（Legacy NULL Stream），彼此之间不存在任何跨设备隐式顺序依赖 |

### 4.2 隐式 NULL Stream 跨卡拷贝屏障陷阱 vs 异步事件流水线

官方 3.4.2.1 节特别指出了一个极易摧毁多卡并行度的性能陷阱：**在隐式 NULL 流中调用 `cudaMemcpyPeer(p1, 1, p0, 0, size)` 会成为跨越两块 GPU 的全局同步屏障**——它必须等待 Device 0 **和** Device 1 上所有先前发射的命令全部执行完毕后才能启动，且在拷贝彻底完成前，阻止两块设备上后续任何新命令的启动！

对比以下两条时间轴即可一目了然：

```text
================================================================================
[反例] 隐式 NULL 流执行 cudaMemcpyPeer(p1, 1, p0, 0, size) —— 双卡彻底串行化！
================================================================================
Device 0: [==== Kernel A0 ====]                       (空闲停顿!)     [==== Kernel B0 ====]
                                \                   /
NVLink:                          [== Copy p0->p1 ==] (阻塞两张卡!)
                                /                   \
Device 1: [== Kernel A1 ==]    (必须等 A0+A1 都结束!)                 [==== Kernel B1 ====]
          -----------------------------------------------------------------------------> t

================================================================================
[正例] 独立计算流 + 专用拷贝流 + cudaEventRecord / cudaStreamWaitEvent 跨卡重叠流水线
================================================================================
Dev 0 Compute (s0_comp): [== Chunk 0 ==]--(e0_0)--[== Chunk 1 ==]--(e0_1)--[== Chunk 2 ==]
                                            |                        |
Dev 0/1 Copy  (s0_copy):                  [ wait e0_0 -> Copy 0 ]-(c0)-[ wait e0_1 -> Copy 1 ]
                                                                     |
Dev 1 Compute (s1_comp):    [== Other Work ==]                     [ wait c0 -> Proc 0 ] ...
          -----------------------------------------------------------------------------> t
```

下面给出一份生产级的跨 GPU 异步 P2P 流水线 C++ 模板，完整展示了设备枚举、P2P 探测、事件跨卡同步与非阻塞拷贝的标准写法：

```cpp
// 生产级跨 GPU 异步 P2P 流水线模式（Device 0 生产 -> NVLink/PCIe 异步传输 -> Device 1 消费）
int canAccess01 = 0, canAccess10 = 0;
cudaDeviceCanAccessPeer(&canAccess01, 0, 1);
cudaDeviceCanAccessPeer(&canAccess10, 1, 0);
if (canAccess10) {
    cudaSetDevice(1);
    cudaDeviceEnablePeerAccess(0, 0); // 注意：若高频小块分配多，建议改用 VMM 按需授权
}

cudaStream_t s0_comp, s0_copy, s1_comp;
cudaEvent_t  e0_ready, e_copy_done;

cudaSetDevice(0);
cudaStreamCreateWithFlags(&s0_comp, cudaStreamNonBlocking);
cudaStreamCreateWithFlags(&s0_copy, cudaStreamNonBlocking);
cudaEventCreateWithFlags(&e0_ready, cudaEventDisableTiming);
cudaEventCreateWithFlags(&e_copy_done, cudaEventDisableTiming);

cudaSetDevice(1);
cudaStreamCreateWithFlags(&s1_comp, cudaStreamNonBlocking);

// 1. Device 0 在计算流上生产数据，并记录本卡事件 e0_ready
cudaSetDevice(0);
ProduceKernel<<<grid, block, 0, s0_comp>>>(p0, N);
cudaEventRecord(e0_ready, s0_comp); // 合法：e0_ready 与 s0_comp 均属于 Device 0

// 2. 拷贝流等待 e0_ready，随即通过专用拷贝引擎异步发射 P2P 传输，并打点 e_copy_done
cudaStreamWaitEvent(s0_copy, e0_ready, 0);
cudaMemcpyPeerAsync(p1, 1, p0, 0, bytes, s0_copy);
cudaEventRecord(e_copy_done, s0_copy);

// 3. Device 1 的计算流直接跨设备等待 Device 0 的 e_copy_done 事件，零 CPU 阻塞！
cudaSetDevice(1);
cudaStreamWaitEvent(s1_comp, e_copy_done, 0); // 合法：cudaStreamWaitEvent 原生支持跨设备！
ConsumeKernel<<<grid, block, 0, s1_comp>>>(p1, N);
```

### 4.3 UVA（统一虚拟寻址）指针路由机制与细粒度 P2P Load/Store

在 64 位系统中，**UVA（Unified Virtual Addressing）**将同一进程内的主机内存（Host Memory）与所有已初始化 GPU 的设备显存，统一划归至**同一个互不重叠的 64 位虚拟地址空间**内：

- **自动方向推导**：由于每段虚拟地址区间在驱动全局地址表中唯一对应某个物理节点（Host / GPU 0 / GPU 1 / ...），开发者调用 `cudaMemcpy(dst, src, size, cudaMemcpyDefault)` 时，驱动通过查询指针所属虚拟地址段（相当于 `cudaPointerGetAttributes`），自动判定这是 H2D、D2H 还是 D2D Peer 传输。
- **细粒度 P2P Load/Store 的硬件执行路径**：当 Device 1 上的内核直接执行 `float val = p0[tid];`（其中 `p0` 位于 Device 0 显存）时：
  1. Device 1 的 SM 发出虚拟地址访存指令，经本卡 L1/L2 Cache 未命中后，由 GPU MMU 查询页表；
  2. 页表项（PTE）标明该虚拟页位于远程对端设备（Device 0）的物理地址空间；
  3. 请求被打包为 **NVLink 读事务**（或经由 PCIe BAR1 映射窗口发出 **PCIe Memory Read TLP**），直接穿越互联织物抵达 Device 0 的内存控制器/L2，读取数据后原路返回 Device 1 的寄存器。
  4. **性能权衡**：大块连续数据搬运优先使用 `cudaMemcpyPeerAsync`（由专用 DMA Copy Engine 以全带宽突发传输，不占用 SM 算力）；而稀疏不规则访问、低延迟小包通信或算子融合（如 GEMM + ReduceScatter 融合内核）则适合直接利用细粒度 NVLink P2P Load/Store。

### 4.4 点对点内存一致性与 `thread_scope_system`

当 Device 0 上的内核写完一块对端共享显存并置位标志 `flag = 1`，而 Device 1 上的内核轮询该 `flag` 并读取数据时，**仅用普通的 `__threadfence()`（设备级作用域 `thread_scope_device`）绝对是错误的**！

- **`thread_scope_device` 的边界**：仅保证当前 GPU 内部所有 SM 对本卡 L2 Cache 的写可见性，并不强制刷出跨越 PCIe / NVLink 的写缓冲区，也不保证对端 GPU 的缓存一致性观察顺序。
- **`thread_scope_system` 的必要性**：跨多 GPU 并发内核通信必须使用系统级内存序与同步原语（如 `cuda::atomic<int, cuda::thread_scope_system>` 的 `release` / `acquire` 语义，或传统的 `__threadfence_system()`），确保写操作严格穿透本地互连写缓冲区、按序抵达目标对端显存域后再让标志位对外可见。
- **对端原子操作（Peer Atomics）限制**：官方文档 3.4.2.3 节特别强调，对位于对端 GPU 显存上的对象执行 CUDA 原子读-改-写（RMW）操作时，通常仅在**单一 GPU 访问该对象**的情况下才保证原子性；若多块 GPU 或 CPU 与 GPU 需要对同一地址并发执行硬件级系统原子 RMW，必须严格查询设备属性（如 `cudaDevAttrHostNativeAtomicSupported` 及互联对端原生原子能力），否则在无原生原子支持的 PCIe 链路上会退化或违反原子性保证。

---

## 5. NCCL 集合通信定位与多卡工程避坑清单

### 5.1 为什么 CUDA 不内置集合通信，而是交给 NCCL / NVSHMEM？

CUDA Runtime 保持精简，只提供最底层的上下文、流事件、UVA/VMM/IPC 与 P2P 传输原语；而多卡集合通信（AllReduce、ReduceScatter、AllGather、All-to-All、Broadcast）的算法最优解**强依赖实时物理硬件拓扑与消息大小**：

- **NCCL（NVIDIA Collective Communications Library）**在初始化通信域（`ncclCommInitRank`）时，会自动探测整机与跨节点的 PCIe/NVLink/NVSwitch/InfiniBand 物理图谱，自动构建多通道（Multi-Channel）的 **Ring**（适合大消息打满带宽）与 **Double Binary Tree**（适合中小消息把延迟从 $O(N)$ 降至 $O(\log N)$）逻辑拓扑；
- 在通信底层，NCCL 无缝融合了本节所述的全部机制：单机内自动使用 NVLink P2P Load/Store、CUDA IPC / VMM 共享缓冲或 Copy Engine；在支持 **NVLS（NVLink SHARP）** 的 H100/B200 NVSwitch 系统上，更可直接将归约求和卸载至 **NVSwitch 交换芯片内部的硬件算术单元（In-Network Reduction）**，将 AllReduce 的有效链路流量直接减半；跨节点则自动启用 **GPUDirect RDMA**，绕过主机 CPU 与主存直接完成网卡到显存的零拷贝传输。

<div class="callout" markdown="1">

**多 GPU 生产环境上线前 6 项硬件与代码必检清单**

1. **检查物理拓扑**：运行 `nvidia-smi topo -m`，确认同组通信 GPU 之间为 `NV#` 或 `PIX`，警惕出现 `SYS`（跨 Socket）或 `PHB` 拥塞。
2. **核查 ACS 与 IOMMU**：裸机 Linux 服务器上执行 `lspci -vvv | grep -i ACSCtl`，确认 PCIe Switch 下行端口的 `SrcValid- ReqRedir- CmpltRedir-` 处于关闭状态；检查 `/proc/cmdline` 确认裸机未误开 IOMMU（VM 直通环境则确认开启 IOMMU + VFIO）。
3. **验证 P2P 实测带宽**：运行 CUDA Samples 中的 `p2pBandwidthLatencyTest`，确认开启 P2P 后的双向带宽接近物理标称值的 $80\%\text{–}90\%$，若骤降至 $< 15\,\text{GB/s}$ 则几乎必然存在 Host Staging 回退或 ACS 重定向。
4. **杜绝 NULL Stream 跨卡拷贝**：审查所有 `cudaMemcpyPeer` 调用，生产异步流水线一律使用 `cudaMemcpyPeerAsync` 搭配 `cudaStreamNonBlocking` 非阻塞流与 `cudaStreamWaitEvent`。
5. **规避全局 P2P 分配风暴**：在 8 卡及以上或高频动态显存分配场景中，优先采用显存池（Memory Pool / Caching Allocator，如 PyTorch CUDACachingAllocator）或 **CUDA VMM API** 按需授予 Peer 权限，避免反复 `cudaMalloc` 触发全卡页表同步。
6. **绑定 NUMA 亲和性**：多进程启动时严格将每个 GPU 进程绑定至与其物理相连的 CPU Socket 核与本地 NUMA 内存节点（通过 `nvidia-smi topo -m` 的 `CPU Affinity` 列确认）。

</div>

---

## 6. 深度推导与工程自测题

{% details 思考题 1：8 卡 Ring AllReduce 在 PCIe Gen4（ACS 开启 vs 关闭）与 NVSwitch Gen3 下的通信耗时定量推导 %}
**题目**：某 8 卡 GPU 服务器正在执行数据并行训练，每轮迭代需要对总大小为 $M = 1.6\,\text{GB}$ 的 FP16 梯度执行一次 **Ring AllReduce**。已知对于 $N$ 块 GPU，经典 Ring AllReduce 包含 Scatter-Reduce 和 AllGather 两个阶段，每块 GPU 总计发送和接收的数据量均为：

$$V_{\text{per-GPU}} = 2 \cdot \frac{N-1}{N} \cdot M$$

忽略微小启动延迟 $\alpha$，假设三种硬件拓扑配置如下：
- **场景 A（双路 PCIe Gen4 x16 + 同 Switch P2P，但 BIOS 误开启 PCIe ACS）**：每 4 卡共享一颗 PCIe Switch 挂载在一个 CPU Socket 下（有效单向 PCIe Gen4 x16 带宽 $25\,\text{GB/s}$），两颗 CPU 间 UPI 有效单向带宽 $24\,\text{GB/s}$。开启 ACS 后，同一 Switch 内 4 卡的 P2P 流量全部被强制重定向经由单一 x16 上行链路穿过 Root Complex，导致 Ring 环路上的瓶颈链路被 4 路并发环流共享，单卡等效有效单向带宽跌落至 $\beta_A = \frac{25}{4} = 6.25\,\text{GB/s}$。
- **场景 B（同上硬件，正确关闭 PCIe ACS 并禁用裸机 IOMMU）**：同 Switch 内 GPU 间实现直连 P2P（$25\,\text{GB/s}$），但 8 卡大环仍有两条边必须跨越双路 CPU 之间的 UPI 链路（双向各承载 1 路环流，有效瓶颈带宽受限于跨 Socket 路径 $\beta_B = 20\,\text{GB/s}$）。
- **场景 C（8 卡 HGX H100 NVSwitch Gen3 全对等架构）**：每块 GPU 具备有效单向带宽 $\beta_C = 380\,\text{GB/s}$（标称 $450\,\text{GB/s}$ 单向，$900\,\text{GB/s}$ 双向），无阻塞全对分交换。

请定量计算：
1. 每块 GPU 在 Ring AllReduce 中需发送的数据总量 $V_{\text{per-GPU}}$；
2. 场景 A、B、C 下单次 AllReduce 的通信时间 $T_A, T_B, T_C$（单位：毫秒）；
3. 若单次前向+反向计算时间为 $T_{\text{comp}} = 120\,\text{ms}$，且通信无法被计算隐藏（最坏非重叠情形），分别计算三种拓扑下的有效算力利用率（Compute Efficiency）$\eta = \frac{T_{\text{comp}}}{T_{\text{comp}} + T_{\text{comm}}}$。

**解答**：

1. **单卡发送数据总量 $V_{\text{per-GPU}}$**：
   代入 $N = 8, M = 1.6\,\text{GB}$：
   $$V_{\text{per-GPU}} = 2 \times \frac{8 - 1}{8} \times 1.6\,\text{GB} = 2 \times 0.875 \times 1.6\,\text{GB} = 2.8\,\text{GB}$$

2. **三种拓扑下的通信耗时**：
   在环形算法中，每个 step 各卡同步沿环单向发送 $\frac{M}{N}$ 数据，瓶颈由环中最慢的那条有向边带宽 $\beta_{\text{min}}$ 决定，故 $T_{\text{comm}} = \frac{V_{\text{per-GPU}}}{\beta_{\text{min}}}$：
   - **场景 A（误开 PCIe ACS）**：
     $$T_A = \frac{2.8\,\text{GB}}{6.25\,\text{GB/s}} = 0.448\,\text{s} = 448.0\,\text{ms}$$
   - **场景 B（关闭 PCIe ACS，跨 Socket 瓶颈）**：
     $$T_B = \frac{2.8\,\text{GB}}{20\,\text{GB/s}} = 0.140\,\text{s} = 140.0\,\text{ms}$$
     仅关闭 BIOS/PCIe ACS 一项配置，通信速度即直接提升 **$3.2\times$**！
   - **场景 C（HGX NVSwitch 全交换）**：
     $$T_C = \frac{2.8\,\text{GB}}{380\,\text{GB/s}} \approx 0.00737\,\text{s} = 7.37\,\text{ms}$$
     相比场景 B 提速 **$19.0\times$**，相比误开 ACS 的场景 A 更是提速高达 **$60.8\times$**！

3. **有效算力利用率 $\eta$ 对比**（$T_{\text{comp}} = 120\,\text{ms}$）：
   - **场景 A**：$\eta_A = \frac{120}{120 + 448.0} \approx 21.1\%$（近 80% 的昂贵 GPU 时间在空等 PCIe Root Complex 堵车！）
   - **场景 B**：$\eta_B = \frac{120}{120 + 140.0} \approx 46.2\%$（仍有一半以上时间消耗在通信上，必须依赖异步梯度分桶重叠）
   - **场景 C**：$\eta_C = \frac{120}{120 + 7.37} \approx 94.2\%$（即使完全不与反向传播重叠，也已达到 94% 以上的超高扩展效率！）
{% enddetails %}

{% details 思考题 2：多 GPU 异步流水线代码故障与隐式屏障诊断 %}
**题目**：某工程师编写了一段双卡协同程序，希望 Device 0 计算 `p0` 后，由 Device 1 读取并处理，同时测量跨卡耗时并实现两卡重叠执行。请逐行审查下方代码，**找出全部 4 处功能性错误或严重性能缺陷**，并给出完全正确的修正代码。

```cpp
// 待审查的故障代码（假设已通过 cudaMalloc 分别在 dev0/dev1 分配 p0/p1）
cudaSetDevice(0);
cudaStream_t s0; cudaStreamCreate(&s0);
cudaEvent_t e0;  cudaEventCreate(&e0);

cudaSetDevice(1);
cudaStream_t s1; cudaStreamCreate(&s1);
cudaEvent_t e1;  cudaEventCreate(&e1);

// 阶段 1：尝试在 Device 0 上启动内核并打点
KernelA<<<grid, block, 0, s0>>>(p0);      // [Bug 1?]
cudaEventRecord(e0, s0);

// 阶段 2：将 p0 拷贝至 Device 1 的 p1
cudaMemcpyPeer(p1, 1, p0, 0, bytes);      // [Bug 2?]

// 阶段 3：在 Device 1 上启动内核并记录结束事件
KernelB<<<grid, block, 0, s1>>>(p1);
cudaEventRecord(e1, s1);

// 阶段 4：统计从 e0 到 e1 的端到端耗时
cudaEventSynchronize(e1);
float ms = 0.0f;
cudaEventElapsedTime(&ms, e0, e1);        // [Bug 3?]

// 阶段 5：另一组细粒度直读场景（假设已启用 P2P）
// Device 0 内核写完 p0 后执行 __threadfence() 再写 *flag_p0 = 1;
// Device 1 内核轮询 *flag_p0 == 1 后直接读取 p0[...]  // [Bug 4?]
```

**解答**：

这段代码精确踩中了官方 3.4 节指出的四大经典多卡陷阱：

1. **Bug 1（`KernelA<<<..., s0>>>` 启动失败）**：
   - 在执行阶段 1 之前，主机线程的当前设备仍停留在先前设置的 `cudaSetDevice(1)`！将内核发射至归属 Device 0 的流 `s0` 时，违反了 3.4.1.3 节规则，会直接返回 `cudaErrorInvalidResourceHandle` 错误。
   - **修正**：在发射 `KernelA` 之前必须显式调用 `cudaSetDevice(0)`。
2. **Bug 2（`cudaMemcpyPeer` 触发双卡隐式 NULL 流全局屏障）**：
   - 同步版 `cudaMemcpyPeer` 运行在隐式 NULL 流中。根据 3.4.2.1 节规则，它会强行等待 Device 0 和 Device 1 上此前的所有工作全部结束，并在拷贝完成前阻塞两张卡上后续的一切任务，彻底破坏了非默认流 `s0`/`s1` 的异步并行性；若此前未调用 `cudaDeviceEnablePeerAccess(0, 0)`，该拷贝甚至还会退化为经由主机内存中转！
   - **修正**：改用 `cudaMemcpyPeerAsync(p1, 1, p0, 0, bytes, s_copy)`，并通过 `cudaStreamWaitEvent` 串联 `s0 -> s_copy -> s1` 的精细依赖，同时启用 P2P 消除主机中转。
3. **Bug 3（`cudaEventElapsedTime(&ms, e0, e1)` 跨设备调用失败）**：
   - `e0` 归属 Device 0，`e1` 归属 Device 1。根据 3.4.1.3 节规则，两块物理 GPU 的硬件计时器处于不同时钟域，`cudaEventElapsedTime` 对跨设备事件必返回失败。
   - **修正**：跨卡端到端墙钟时间（Wall-Clock Time）必须在主机端配合 `cudaEventSynchronize` 使用高精度 CPU 计时器（如 `std::chrono::steady_clock`）测量；GPU Event 仅用于测量**同一设备内**两个事件的间隔。
4. **Bug 4（细粒度 P2P 通信误用设备级屏障 `__threadfence()`）**：
   - 根据 3.4.2.3 节规则，跨多块 GPU 的并发内存可见性属于 `thread_scope_system` 同步域。`__threadfence()` 仅保证 Device 0 本卡 L2 内的可见性，无法阻止对端 Device 1 看到乱序的 `*flag_p0 == 1` 而读到旧的 `p0` 数据！
   - **修正**：Device 0 写入共享数据后必须调用系统级栅栏 `__threadfence_system()`，或使用 C++ CUDA 标准库 `cuda::atomic_ref<int, cuda::thread_scope_system>` 执行 `store(1, cuda::memory_order_release)`，并在 Device 1 端以 `load(cuda::memory_order_acquire)` 轮询。

**零阻塞修正代码片段（阶段 1–4）**：

```cpp
// 前置：已确认 cudaDeviceCanAccessPeer 并启用 P2P，且 s0/s_copy/e0/e_copy 归属 Dev 0，s1/e1 归属 Dev 1
auto t_start = std::chrono::steady_clock::now();

cudaSetDevice(0);
KernelA<<<grid, block, 0, s0>>>(p0);
cudaEventRecord(e0, s0);

cudaStreamWaitEvent(s_copy, e0, 0);
cudaMemcpyPeerAsync(p1, 1, p0, 0, bytes, s_copy);
cudaEventRecord(e_copy, s_copy);

cudaSetDevice(1);
cudaStreamWaitEvent(s1, e_copy, 0); // 跨设备流等待事件，合法且零主机阻塞
KernelB<<<grid, block, 0, s1>>>(p1);
cudaEventRecord(e1, s1);

cudaEventSynchronize(e1);
auto t_end = std::chrono::steady_clock::now();
double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
```
{% enddetails %}

{% details 思考题 3：`cudaDeviceEnablePeerAccess` 的乘法级页表开销与 VMM / Compute Fabric 扩展性定量分析 %}
**题目**：某大规模 NVLink 多卡推理集群包含 $G = 72$ 块 GPU（全对等 NVSwitch 互联域）。假设每块 GPU 在服务生命周期中维护 $K = 4000$ 次显存分配（其中仅有 $\rho = 5\%$ 属于需要跨卡通信的 KV-Cache/集合通信缓冲区，其余 $95\%$ 均为本卡私有权重、激活值与临时工作区）。假设每次将单块内存分配映射到一个对端 GPU 的页表并刷新 MMU 映射所需的平均驱动开销为 $t_{\text{map}} = 12\,\mu\text{s}$。

请定量比较以下三种内存跨卡访问架构的驱动映射开销：
1. **方案 1（传统全局 `cudaDeviceEnablePeerAccess`）**：所有 $G$ 块 GPU 两两之间全部启用全局 Peer Access，求全系统累计页表映射操作次数 $N_{\text{global}}$ 以及每块 GPU 在这 $K$ 次分配中额外承受的总映射延迟 $T_{\text{global}}$；
2. **方案 2（CUDA VMM API 按需粒度授权）**：仅对 $\rho = 5\%$ 的通信缓冲区调用 `cuMemSetAccess` 映射到全部其他 $G - 1$ 块 GPU，其余 $95\%$ 本卡私有分配不做任何对端映射。求映射操作次数 $N_{\text{VMM}}$、单卡额外映射延迟 $T_{\text{VMM}}$，以及相对方案 1 的开销缩减倍率；
3. **方案 3（Compute Fabric Transport）**：解释为何在超大规模 NVLink Fabric 中，即便采用了 VMM，通信库仍需进一步引入基于“逻辑端点 ID + 偏移量”的 Compute Fabric Transport？

**解答**：

1. **方案 1（传统全局 `cudaDeviceEnablePeerAccess`）**：
   - 每块 GPU 的**每一次**分配都必须同步映射给其余 $G - 1 = 71$ 块对端 GPU，因此单块 GPU 执行 $K = 4000$ 次分配触发的跨卡页表映射次数为：
     $$N_{\text{global, per-GPU}} = K \cdot (G - 1) = 4000 \times 71 = 284{,}000\,\text{次}$$
   - 全系统 72 块 GPU 累计的跨卡页表映射总次数呈 $O(G^2 K)$ 增长：
     $$N_{\text{global}} = G \cdot (G - 1) \cdot K = 72 \times 71 \times 4000 = 20{,}448{,}000\,\text{次}$$
   - 单卡仅因全局 P2P 映射增加的纯粹 CPU/驱动延迟即高达：
     $$T_{\text{global}} = 284{,}000 \times 12\,\mu\text{s} = 3.408\,\text{s}$$
   更致命的是，每块 GPU 的 MMU 必须常驻其他 71 块卡的全部虚拟页映射表，导致严重的内存元数据膨胀与 TLB 压力，且任意一张卡上的指针越界都有可能静默破坏对端卡的私有权重！

2. **方案 2（CUDA VMM API 按需粒度授权）**：
   - 仅需对 $K_{\text{shared}} = \rho K = 0.05 \times 4000 = 200$ 次通信缓冲区分配授权给对端 $G - 1 = 71$ 块 GPU：
     $$N_{\text{VMM, per-GPU}} = 200 \times 71 = 14{,}200\,\text{次}$$
     $$N_{\text{VMM}} = 72 \times 14{,}200 = 1{,}022{,}400\,\text{次}$$
   - 单卡额外映射延迟降至：
     $$T_{\text{VMM}} = 14{,}200 \times 12\,\mu\text{s} = 0.1704\,\text{s} = 170.4\,\text{ms}$$
   - 开销直接缩减为原来的 $\frac{1}{\rho} = \mathbf{20\times}$！同时 95% 的私有张量分配完全享受零额外映射延迟，并获得硬件 MMU 级的跨卡越界隔离保护。

3. **方案 3（Compute Fabric Transport 的架构演进动因）**：
   - 无论是全局 P2P 还是 VMM，其本质仍属于**虚拟地址映射模型（Mapped VA Model）**：发起进程必须先在本地预留大片连续虚拟地址区间，并通过驱动将远程物理显存与本地 GPU 页表项（PTE）绑定。
   - 当 NVLink 织物扩展至 72 卡、256 卡乃至更大规模的跨机柜多节点域时，本地 GPU 的硬件页表容量、TLB 缓存条目以及跨节点 VA 协调/回收的一致性同步成本将再次成为扩展瓶颈。
   - **Compute Fabric Transport** 彻底解除了对本地 GPU 页表映射的依赖：它用**逻辑端点 ID（Logical Endpoint ID）**直接路由至织物上的目标资源组，用**相对偏移量（Offset）**索引具体数据，并通过显式异步织物操作直接下发硬件传输——无需为海量对端显存维护全网一致的虚拟地址页表，从而将通信扩展性从“节点内几十卡”推进至“跨机柜超大规模 NVLink 织物”。
{% enddetails %}
