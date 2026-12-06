在传统的 CUDA 编程模型中，`cudaMalloc` 将**虚拟地址空间（Virtual Address，VA）**、**物理 HBM 显存块（Physical Address，PA）**以及**设备访问权限（Access Rights）**死死捆绑在一次不可拆分的调用中。这种“三位一体”的粗粒度抽象在单卡静态张量时代运行良好，但在现代大模型训练、动态形状推理与多节点 NVLink 集群时代却暴露出三大系统级瓶颈：**外部显存碎片引发的虚假 OOM**、**动态扩容时 $2\times\text{–}3\times$ 的峰值显存与拷贝停顿**，以及 **`cudaEnablePeerAccess` 导致的全量跨卡页表膨胀**。CUDA 虚拟内存管理（VMM）通过将 GPU MMU 页表管理权直接下放给开发者，以典型 **`2 MiB` 物理块粒度**彻底解耦了 VA、PA 与权限——这正是 **PyTorch `expandable_segments`**、**vLLM/SGLang 虚拟分页 KV Cache**、**零拷贝环形缓冲区**以及 **NCCL / NVSHMEM NVLink SHARP 组播** 得以成立的底层基石。

## 一、核心范式跃迁：`cudaMalloc` 锁死模型 vs. VMM 解耦架构

要看清 VMM 带来的架构级红利，必须先从 GPU MMU 页表（Page Table）与 TLB 的硬件视角，把 `cudaMalloc` 与 VMM `cuMemMap` 放在同一张内存拓扑图下对比：

```text
【传统模式：cudaMalloc 虚拟地址与物理 HBM 强绑定（连续锁死）】
  Process VA Space                         GPU Physical HBM
  ┌─────────────────────┐                  ┌─────────────────────┐
  │ Tensor A (4 GiB)    │ ───────────────► │ Phys [0..4 GiB)     │
  ├─────────────────────┤                  ├─────────────────────┤
  │ (Freed Hole: 3 GiB) │                  │ Free Hole (3 GiB)   │ ◄── 无法合并！
  ├─────────────────────┤                  ├─────────────────────┤
  │ Tensor B (2 GiB)    │ ───────────────► │ Phys [7..9 GiB)     │
  ├─────────────────────┤                  ├─────────────────────┤
  │ (Freed Hole: 3 GiB) │                  │ Free Hole (3 GiB)   │ ◄── 总空闲 6 GiB，但
  └─────────────────────┘                  └─────────────────────┘     cudaMalloc(5 GiB) → OOM！
  ※ 扩容 A (4→8 GiB) 必须：新分配 8 GiB 连续物理块 + HBM 拷贝 4 GiB + 释放旧 4 GiB（峰值 12 GiB）


【VMM 模式：cuMemAddressReserve + cuMemCreate + cuMemMap（页表解耦，典型 2 MiB 粒度）】
  Reserved Contiguous VA Range               GPU MMU Page Table (PTE)        Non-Contiguous Physical HBM
  ┌───────────────────────────┐              ┌──────────────────────┐        ┌──────────────────────────┐
  │ VA + 0 MiB  [Chunk 0: 2M] │ ──(TLB/PTE)─►│ VA+0M  → PA_Chunk #7 │ ─────► │ #7  [2 MiB] (Allocated)  │
  │ VA + 2 MiB  [Chunk 1: 2M] │ ──(TLB/PTE)─►│ VA+2M  → PA_Chunk#42 │ ───┐   │ ... 其他张量占用的物理块  │
  │ VA + 4 MiB  [Chunk 2: 2M] │ ──(TLB/PTE)─►│ VA+4M  → PA_Chunk#99 │ ─┐ │   │ #42 [2 MiB] (Allocated)  │
  ├───────────────────────────┤              ├──────────────────────┤  │ └──►│ ... 其他张量占用的物理块  │
  │ VA + 6 MiB .. VA + 16 GiB │              │ PTE: UNMAPPED (无效)  │  └───►│ #99 [2 MiB] (Allocated)  │
  │   (已预留 VA，0 字节 HBM)  │              │  扩容时直接追加映射！ │        │ #105[2 MiB] (Free Pool)  │
  └───────────────────────────┘              └──────────────────────┘        └──────────────────────────┘
  ※ 扩容至 8 MiB：仅需 cuMemCreate(2M) → cuMemMap(VA+6M, #105) → cuMemSetAccess；零字节 HBM 拷贝！
```

下表从硬件页表、碎片、扩容、跨卡通信与高级特性六个维度，给出 `cudaMalloc` 与 VMM 的系统级对比：

| 对比维度 | 传统 `cudaMalloc` + `cudaEnablePeerAccess` | CUDA VMM (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`) |
| --- | --- | --- |
| **VA 与 PA 绑定关系** | 强绑定：一次分配同时锁定连续 VA 与连续（或固定映射）物理显存 | **彻底解耦**：先预留超大连续 VA，再按需将离散物理块逐段映射进 VA |
| **分配粒度与 TLB 效率** | 由运行时隐式管理（小块内存池切分，易引发外部碎片） | 显式对齐至 `cuMemGetAllocationGranularity`（现代 GPU 最小通常为 **$2\text{ MiB}$**，天然命中大页 TLB） |
| **动态扩容开销（$S \to 2S$）** | 必须新分配 $2S$、拷贝 $S$ 字节、释放旧 $S$；峰值显存达 **$3S$**，原指针全部失效 | 在预留 VA 尾部直接 `cuMemMap` 追加 $S$ 物理块；**零字节拷贝**，峰值显存严格为 **$2S$**，原指针完全有效 |
| **跨卡对等访问（P2P）** | `cudaEnablePeerAccess` 将**所有过去和未来**的分配全量映射到对等卡，带来 $O(N_{\text{alloc}} \times N_{\text{peer}})$ 页表与驱动开销 | `cuMemSetAccess` 以**单次分配为粒度**精确授权目标 GPU 读写，零冗余跨卡映射 |
| **跨节点 NVLink 共享** | 不支持（`cudaIpcGetMemHandle` 仅限单机 P2P） | 原生支持 `CU_MEM_HANDLE_TYPE_FABRIC` + IMEX 通道，跨节点映射远端 HBM 至本地 VA |
| **虚拟别名与网内计算** | 不支持同一物理块多虚拟地址映射；不支持 NVLink SHARP 组播对象 | 原生支持多 VA 别名（零拷贝环形缓冲区）与 `cuMulticast*` + `multimem` PTX 硬件归约 |
| **硬件数据压缩与局部性域** | 无法针对单块分配显式申请硬件压缩或指定双芯局部性域 | 支持 `CU_MEM_ALLOCATION_COMP_GENERIC` 硬件压缩与 `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN` |

### 粒度对齐与 GPU TLB 覆盖率数学剖析

使用 VMM 时，所有物理分配大小、映射偏移与预留区间尺寸都必须对齐到由 `cuMemGetAllocationGranularity` 查询得到的粒度 $G$：

$$
S_{\text{aligned}} = \left\lceil \frac{S}{G} \right\rceil \cdot G = \left\lfloor \frac{S + G - 1}{G} \right\rfloor \cdot G
$$

CUDA 提供两种查询选项：
1. `CU_MEM_ALLOC_GRANULARITY_MINIMUM`：硬件页表与驱动允许的**最小合法粒度**（在 Hopper/Ampere/Blackwell GPU 上对普通设备显存通常为 $2\text{ MiB} = 2^{21}\text{ B}$）。任何非此整数倍的 `cuMemCreate` / `cuMemMap` / `cuMemAddressReserve` 调用都将直接返回 `CUDA_ERROR_INVALID_VALUE`。
2. `CU_MEM_ALLOC_GRANULARITY_RECOMMENDED`：从硬件 TLB 覆盖率、页表层级压缩和分配性能综合权衡得到的推荐粒度（在特定多卡/Fabric/大显存平台上可能更大，例如 $2\text{ MiB}$ 或更大对齐）。

为什么 GPU 物理分配最小粒度被设定在 **$2\text{ MiB}$** 而不是 CPU 常见的 $4\text{ KiB}$？答案在于 **TLB 覆盖范围（TLB Reach）**：

$$
\text{TLB Reach} = N_{\text{TLB entries}} \times \text{Page Size}
$$

现代 GPU 的显存容量高达 $80\text{–}192\text{ GiB}$，且数百个 SM 同时发射海量并发访存事务。若页表以 $4\text{ KiB}$ 映射，即使二级 TLB 拥有 $1024$ 个表项，其覆盖范围也仅有 $4\text{ MiB}$，大模型权重和 KV Cache 遍历将引发灾难性的 TLB Miss 级联页表遍历（Page Walk）；而采用 $2\text{ MiB}$ 大页粒度时，同样 $1024$ 个表项即可覆盖 **$2\text{ GiB}$** 活跃工作集，大幅压缩页表深度与地址翻译延迟。与此同时，单次独立分配的**内部碎片上界**严格受限于 $G - 1 \approx 2\text{ MiB}$，对于 GB 级张量池占比微乎其微，但对 KB 级小张量则**绝不能直接一对象一 `cuMemCreate`**，而应像 PyTorch 分配器那样，用 VMM 管理大块虚拟段，再在用户态做细粒度切分。

<div class="callout" markdown="1">
**VMM 状态机铁律：创建四步曲与释放三步曲（缺一不可、乱序必错）**

在工程实现中，一段可用的 VMM 显存必须严格走完四个阶段：
1. `cuMemAddressReserve`：向驱动申请一段连续虚拟地址区间（仅占虚拟地址空间，**不耗费任何物理 HBM**）；
2. `cuMemCreate`：分配对齐到最小粒度的物理 HBM 块，返回不透明句柄 `CUmemGenericAllocationHandle`（**不是指针，尚不可访问**）；
3. `cuMemMap`：修改 GPU 页表，将物理句柄绑定到已预留 VA 的指定子区间（**此时页表项仍无读写权限，核函数解引用必报 `CUDA_ERROR_ILLEGAL_ADDRESS`！**）；
4. `cuMemSetAccess`：为每个需要访问该 VA 的设备显式授予 `CU_MEM_ACCESS_FLAGS_PROT_READWRITE` 或只读权限，刷新对应设备 MMU 权限位。

释放时必须严格按**逆序三步**回收：`cuMemUnmap`（先拆映射） $\rightarrow$ `cuMemRelease`（递减物理句柄引用计数） $\rightarrow$ `cuMemAddressFree`（确认整段 VA 均已 unmap 后归还 VA 区间）。在尚未 unmap 时直接调用 `cuMemAddressFree` 将直接失败；而在跨进程/多映射场景下，物理显存直到最后一个引用该物理句柄的进程完成 `cuMemUnmap` 且调用 `cuMemRelease` 后才真正归还 GPU。
</div>

## 二、革命性应用：VMM 如何重塑大模型基础设施

理解了 `VA` 与 `PA` 解耦之后，就能一眼看穿当下最核心的三大 AI 基础设施底层优化技术——它们本质上都是 CUDA VMM 的工程化变体。

### 2.1 PyTorch `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 原理解析

在大模型训练（尤其是变长序列、动态 Batch、MoE 路由、RLHF 生成/训练切换）中，经典 PyTorch `CUDACachingAllocator` 最大的痛点是**外部碎片导致的虚假 OOM**：
- 传统模式下，PyTorch 通过 `cudaMalloc` 向驱动申请一个个固定大小的 `Segment`（如 $20\text{ MiB}$、$512\text{ MiB}$ 或按大张量尺寸申请），并在 Segment 内部切分 `Block`。
- 当大量不同尺寸的激活张量交替分配和释放后，原本完整的 Segment 会被切碎；即使多个不同 Segment 之间总共残留了 $12\text{ GiB}$ 空闲显存，只要它们来自不同的 `cudaMalloc` 调用，**地址不连续就无法合并**，此时一个 $4\text{ GiB}$ 的新张量请求就会直接触发 OOM，或迫使分配器执行极其昂贵的 `cudaDeviceSynchronize` + 释放所有空闲缓存块。

开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 后，PyTorch 底层全面切换至 CUDA VMM：
1. **超大 VA 预留**：每个可扩容段（`ExpandableSegment`）在初始化时调用 `cuMemAddressReserve` 预留一段极大的连续虚拟地址范围（例如按设备显存容量级预留数 GiB 乃至数十 GiB 的 VA 区间）。
2. **按需以 $2\text{ MiB}$ 物理块动态提交**：随着张量分配请求到来，段内按需调用 `cuMemCreate`（粒度 $2\text{ MiB}$）+ `cuMemMap` + `cuMemSetAccess` 向该段连续 VA 的尾部映射新的物理块；所有映射进同一段的离散物理块在张量视角下是**完全连续的单一指针区间**！
3. **尾部与空闲区物理页回收**：当段尾或某段连续 $2\text{ MiB}$ 对齐区域内的所有张量被释放时，分配器只需对这部分空闲区域调用 `cuMemUnmap` + `cuMemRelease`，立刻将物理 HBM 归还给其他段或系统，而**无需移动任何仍在使用的张量**，彻底消除了跨 Segment 无法拼接造成的碎片空洞。

### 2.2 vLLM / SGLang 虚拟分页 KV Cache（无碎片且无需核函数改写）

大语言模型推理中的 KV Cache 具有高度动态性：每个并发请求的输出长度未知，若按 `max_seq_len` 静态预分配 `cudaMalloc`，显存浪费率常超过 $60\%\text{–}80\%$。业界对此演化出了两代分页方案：

| 维度 | 软件级 PagedAttention（初代 vLLM / SGLang） | 硬件 MMU 虚拟分页 KV Cache（如 vAttention + CUDA VMM） |
| --- | --- | --- |
| **虚拟地址连续性** | **不连续**：每条序列的 KV 分散在全局 Physical Block Pool 中 | **完全连续**：每条序列在启动时用 `cuMemAddressReserve` 预留 `max_seq_len` 大小的连续 VA |
| **物理显存占用** | 按需从 Block Pool 分配小块（如 16 tokens/block） | 按需以 VMM 物理块（如 $2\text{ MiB}$ 或多请求共享页）执行 `cuMemMap` 映射，未生成部分占 **$0\text{ B}$ 物理 HBM** |
| **Attention 核函数改造** | 必须维护 `block_table[req_id][logical_blk]`，核函数内需显式二次寻址，难以直接复用原生 FlashAttention 新特性 | **零侵入**：对核函数而言，每条序列的 K/V 就是一个标准的连续 2D/3D 张量，可直接无缝运行最新版 FlashAttention / FlashDecoding |
| **主要权衡与挑战** | 块粒度极小（几十 KB），内部碎片几乎为零；支持细粒度 Prefix Caching（RadixAttention）极方便 | VMM 物理页最小粒度 $2\text{ MiB}$ 较大，单序列独立按层映射时尾页内部碎片明显；需异步后台线程提前 `cuMemMap` 隐藏页表更新延迟（~数十微秒） |

<div class="callout" markdown="1">
**工程洞察：如何规避 VMM 映射延迟进入 Decode 关键路径？**

调用 `cuMemCreate` / `cuMemMap` / `cuMemSetAccess` 属于驱动态页表修改操作，单次耗时通常在数十至百微秒级，且涉及 GPU TLB 刷新。若在 Decode 步（每 token 仅数毫秒）同步触发映射，会导致明显尾延迟抖动。生产级 VMM 分页系统（如 vAttention）的核心设计是**物理句柄池化 + 异步预映射（Overlapped Prefetch Mapping）**：启动时提前批量 `cuMemCreate` 池化全部可用 $2\text{ MiB}$ 物理句柄（避免运行时向内核反复申请物理页）；当某条序列当前已映射的最后一个 $2\text{ MiB}$ 页使用率超过水位线（如 $80\%$）时，由独立 CPU 后台线程异步从句柄池取出一块物理句柄执行 `cuMemMap` + `cuMemSetAccess`，与当前 GPU 核函数计算完全重叠。
</div>

### 2.3 零拷贝动态扩容向量（`VmmGrowableVector` 工程实现蓝图）

以下代码展示了如何仅用 60 行 C++ Driver API 构建一个支持**指针永不失效、扩容零拷贝、峰值显存严格等于实际容量**的 GPU 动态数组：

```cpp
class VmmGrowableVector {
    int device_;
    CUdeviceptr base_va_ = 0;
    size_t reserved_bytes_ = 0;
    size_t mapped_bytes_ = 0;
    size_t granularity_ = 0;
    std::vector<std::pair<CUmemGenericAllocationHandle, size_t>> chunks_;

public:
    VmmGrowableVector(int device, size_t max_virtual_bytes) : device_(device) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;

        cuMemGetAllocationGranularity(&granularity_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        reserved_bytes_ = ((max_virtual_bytes + granularity_ - 1) / granularity_) * granularity_;

        // 1. 一次性预留超大连续虚拟地址区间（消耗 0 字节物理 HBM）
        cuMemAddressReserve(&base_va_, reserved_bytes_, granularity_, 0, 0);
    }

    // 按需扩容至至少 target_bytes：无任何 memcpy，base_va_ 指针永不改变！
    void reserve_physical(size_t target_bytes) {
        if (target_bytes <= mapped_bytes_) return;
        size_t delta = target_bytes - mapped_bytes_;
        size_t aligned_delta = ((delta + granularity_ - 1) / granularity_) * granularity_;
        assert(mapped_bytes_ + aligned_delta <= reserved_bytes_);

        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;

        // 2. 分配增量物理 HBM 块
        CUmemGenericAllocationHandle handle;
        cuMemCreate(&handle, aligned_delta, &prop, 0);

        // 3. 将增量物理块无缝追加映射到连续 VA 的尾部
        CUdeviceptr chunk_va = base_va_ + mapped_bytes_;
        cuMemMap(chunk_va, aligned_delta, 0, handle, 0);

        // 4. 为新映射区间授予设备读写权限
        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        cuMemSetAccess(chunk_va, aligned_delta, &access, 1);

        chunks_.emplace_back(handle, aligned_delta);
        mapped_bytes_ += aligned_delta;
    }

    ~VmmGrowableVector() {
        // 严格逆序回收：Unmap -> Release -> AddressFree
        if (mapped_bytes_ > 0) {
            cuMemUnmap(base_va_, mapped_bytes_);
        }
        for (auto& [handle, sz] : chunks_) {
            cuMemRelease(handle);
        }
        if (base_va_ != 0) {
            cuMemAddressFree(base_va_, reserved_bytes_);
        }
    }

    void* data() const { return reinterpret_cast<void*>(base_va_); }
};
```

### 2.4 虚拟别名与零拷贝环形缓冲区（Zero-Copy Ring Buffer）

在流式通信（如 NCCL FIFO 队列、异步数据加载环形槽位）中，环形缓冲区最棘手的边界问题是**跨尾回绕（Wrap-Around）**：一条跨越 `[N - k, N)` 与 `[0, m)` 的消息通常需要拆成两次拷贝或引入分支判断。

利用 VMM 的**虚拟别名（Virtual Aliasing，4.18.5.3 节）**能力，我们可以彻底消除回绕边界：
1. 调用 `cuMemAddressReserve(&va, 2 * N, ...)` 预留长度为 $2N$ 的连续虚拟地址空间（$N$ 为粒度整数倍）；
2. 调用 `cuMemCreate(&h, N, ...)` 只分配 **$1\times N$ 物理 HBM**；
3. **两次调用 `cuMemMap`**，将同一个物理句柄 `h` 同时映射到相邻的两段虚拟地址：`[va, va + N)` 与 `[va + N, va + 2N)`，并对整个 `[va, va + 2N)` 调用 `cuMemSetAccess`。

```text
  Contiguous Virtual Address Space (Size = 2N)             Single Physical HBM Chunk (Size = N)
  ┌─────────────────────────┬─────────────────────────┐
  │  Window 0: [VA, VA+N)   │  Window 1: [VA+N,VA+2N) │
  │         [·········XXXX] │ [XXXX·················] │
  └──────────────┬──────────┴──────────┬──────────────┘
                 │   cuMemMap(h)       │   cuMemMap(h) (同一物理句柄！)
                 ▼                     ▼
               ┌───────────────────────────┐
               │ Physical HBM: [XXXX···XXXX]│  ← 核函数从 VA+N-k 起连续读写 k+m 字节，
               └───────────────────────────┘    无需任何 if (idx >= N) 分支或双次拷贝！
```

<div class="callout" markdown="1">
**致命陷阱：虚拟别名的代理一致性（Proxy Coherence）约束**

指向同一物理地址的两个不同虚拟地址（例如上图的 `ptr1 = VA + offset` 与 `ptr2 = VA + N + offset`）在 GPU 硬件缓存与 PTX 内存模型中被称为不同的**虚拟别名代理（Alias Proxies）**。GPU L1/纹理/内存子系统可能按虚拟地址或代理路径独立缓存，因此：
- **跨 Kernel / 操作边界**：若 `Kernel1` 写入 `ptr1`，经由同一 CUDA Stream 顺序或 `cudaEventRecord` + `cudaStreamWaitEvent` 同步后，`Kernel2` 再读取 `ptr2`，硬件保证在操作边界完成一致性同步，**完全合法**。
- **同一 Kernel 内部**：若在同一核函数内对 `ptr1` 写入后直接读取 `ptr2`，属于**未定义行为（UB）**，可能读到旧值或部分撕裂值！此时**必须在两次访存之间显式插入代理栅栏 `cuda::ptx::fence_proxy_alias()`**（对应 PTX `fence.proxy.alias`）。
</div>

## 三、跨卡与跨节点互联：Unicast Fabric/IMEX 与 NVLink SHARP 组播

当系统扩展到多 GPU 甚至多节点 NVLink 集群（如 GB200 NVL72）时，VMM 提供了两套统一架构：**单播跨卡共享（Unicast Sharing）**与 **NVLink SHARP 组播网内计算（Multicast）**。

### 3.1 决策路径剖析：OS 特定 IPC vs. Fabric + IMEX

官方图 55 给出了在多进程/多节点系统中选择 VMM 句柄机制的完整决策树：

![图 55：VMM 使用流程总览图。顶部首先判断是否使用 Fabric 句柄：右侧路径在 IMEX 通道可用时使用 `CU_MEM_HANDLE_TYPE_FABRIC`，可直接跨节点以任意字节通道（如 `MPI_Send`）传递 64 字节句柄；左侧路径针对单节点无 IMEX 场景回退至 OS 特定句柄（Linux `SCM_RIGHTS` FD 或 Windows `DuplicateHandle`）；无论哪条分支，导入句柄后的 VA 预留、物理映射与访问权限配置步骤完全统一。](/assets/images/vmm-overview-diagram.png)

为何 NVIDIA 在 CUDA 12.4 引入 `CU_MEM_HANDLE_TYPE_FABRIC` 与 **IMEX（Internode Memory Exchange）**？对比两种句柄的底层工程复杂度立见分晓：
- **OS 特定句柄（`CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR` / `WIN32`）**：导出的本质是操作系统内核维护的文件描述符（FD）或内核对象句柄。它**不能作为普通整数拷贝给另一进程**，在 Linux 上必须构造复杂的 Unix Domain Socket 辅助数据（`msghdr` + `cmsghdr` + `SCM_RIGHTS`）由 OS 内核代为跨进程复制 FD 表项，因此**天生无法跨越操作系统边界（仅限单节点）**，且使用完毕必须显式关闭 FD 防止句柄泄漏。
- **Fabric 句柄（`CU_MEM_HANDLE_TYPE_FABRIC`）**：导出的是一个纯数据结构体 `CUmemFabricHandle`（不透明字节序列）。只要集群部署了 `nvidia-imex` 守护进程且进程拥有同一 `/dev/nvidia-caps-imex-channels/channelN` 通道权限（用于多租户安全隔离，防止未授权进程猜解或窃取远端显存映射），该结构体就能**直接通过 `MPI_Send` / TCP / RDMA 当作普通字节流发往同节点或跨节点的任意进程**，大幅简化了分布式通信库的实现！

### 3.2 单播三级地址翻译链路：`VA → PA → FA`

官方图 56 清晰展示了单播跨卡共享中虚拟地址、本地物理显存与 Fabric 地址空间的三层映射关系：

![图 56：单播内存共享示例。左侧 GPU 1 上进程连续的绿色虚拟地址区间映射到 GPU 1 上三块物理不连续的粉色 HBM 块，同时这三块物理块暴露在 GPU 1 的统一/Fabric 地址空间（灰色块）中；右侧 GPU 2 上的进程预留连续绿色虚拟地址区间，并通过导入句柄将其直接映射至 GPU 1 的 Fabric 地址空间，从而让 GPU 2 的核函数像访问本地连续数组一样直接 Load/Store GPU 1 的离散物理显存。](/assets/images/unicast-memory-sharing.png)

当 GPU 2 上的核函数执行一条普通的 `ld.global` 指令访问映射了 GPU 1 显存的指针 `ptr` 时，硬件 MMU 与 NVLink Fabric 完成以下三级翻译：

$$
\text{GPU 2 Local VA} \xrightarrow{\text{GPU 2 MMU (PTE)}} \text{NVLink Fabric Address (FA)} \xrightarrow{\text{NVSwitch / Fabric Routing}} \text{GPU 1 Physical Address (PA in HBM)}
$$

且这一映射严格受限于 `cuMemSetAccess` 显式授权的区段。相比之下，传统 `cudaEnablePeerAccess(peer, 0)` 会强制驱动为**过去已经分配以及未来即将分配的每一块 `cudaMalloc` 显存**在目标 GPU 页表中建立映射——当一个进程维护数千个显存块却只需与对等卡共享 2 个通信缓冲区时，VMM 将跨卡页表维护开销直接降低了几个数量级。

### 3.3 NVLink SHARP 组播对象与 `multimem` 网内计算

在配备 NVSwitch（支持 NVLink SHARP，计算能力 $\ge 9.0$ 如 Hopper / Blackwell）的系统中，传统的 Ring AllReduce 需要将数据经由多跳 GPU 显存反复读写；而 VMM 组播对象允许 **NVSwitch 交换机芯片直接在网内（In-Fabric）完成广播与浮点/整数归约**！

```text
                       ┌───────────────────────────────────────────────┐
                       │        NVSwitch (NVLink SHARP 硬件归约引擎)     │
                       │  multimem.ld_reduce.add → 网内汇聚求和并返回   │
                       │  multimem.red / st      → 网内一键多播写入     │
                       └──────────┬─────────────────────────┬──────────┘
                                  │ NVLink                  │ NVLink
           ┌──────────────────────▼────────┐       ┌────────▼──────────────────────┐
           │             GPU 0             │       │             GPU 1             │
           │  UC VA (arrival_counter_uc) ──┼──┐    │  UC VA (arrival_counter_uc) ──┼──┐
           │  MC VA (arrival_counter_mc) ──┼┐ │    │  MC VA (arrival_counter_mc) ──┼┐ │
           │                               ││ │    │                               ││ │
           │   [通过 NVSwitch 路由至全组] ◄┘│ │    │   [通过 NVSwitch 路由至全组] ◄┘│ │
           │              ┌─────────────────┘ │    │              ┌─────────────────┘ │
           │              ▼                   │    │              ▼                   │
           │   Local Physical HBM Replica 0 ◄─┘    │   Local Physical HBM Replica 1 ◄─┘
           └───────────────────────────────┘       └───────────────────────────────┘
```

结合官方 4.18.4.4 节中的 `all_reduce_norm_barrier_kernel`，我们可以彻底看懂每一行 PTX 同步背后的硬件原因：
1. **为何同一份本地物理显存要同时建立 Unicast (`uc`) 与 Multicast (`mc`) 两个映射？**
   - 向 `arrival_counter_mc` 发射 `cuda::ptx::multimem_red(..., op_add_t, ...)` 时，NVSwitch 会把该原子加操作**广播并作用到组内所有 $N$ 块 GPU 的物理副本上**；
   - 随后本卡只需在本地高速自旋轮询自己的副本 `arrival_counter_uc`（`ac.load(cuda::memory_order_acquire)`），确认所有 $N$ 个 Rank 的广播增量均已抵达本地 HBM，避免反复通过组播路径去轮询全网。
2. **为何这两步之间必须插入 `cuda::ptx::fence_proxy_alias()`？**
   - 因为 `arrival_counter_mc` 与 `arrival_counter_uc` 在本地 GPU 上**指向同一份本地物理 HBM 副本，属于同一物理地址的两个虚拟别名代理（Alias Proxies）**！如果不插入 `fence.proxy.alias`，GPU 内存子系统不保证通过 `mc` 代理发起的释放写操作与随后通过 `uc` 代理发起的获取读操作之间的内存序可见性。
3. **为何 `multimem.ld_reduce` 可以使用 `.relaxed` 内存序？**
   - 因为前面已经通过 `release` 语义的 `multimem_red` + `acquire` 语义的 `arrival_counter_uc` 自旋栅栏建立了跨所有 GPU 的全序同步（Happens-Before），此时所有 GPU 的局部 `partial_l2_norm` 写入都已全局可见，因此后续由 NVSwitch 执行的网内浮点求和 `multimem.ld_reduce.relaxed.sys.global.add.f32` 无需额外重栅栏即可安全读取并直接返回所有副本之和。

<div class="callout" markdown="1">
**架构视野：Address-Centric vs. Resource-Centric（Compute Fabric Transport）**

第 4.18.1.1 节与 4.18.4 节两处特意提及了**以地址为中心（Address-Centric）**与**以资源为中心（Resource-Centric）**的对比：
- **Address-Centric（本章 VMM Fabric / Multicast）**：将远端或组播内存直接映射进本地 VA，核函数通过普通 `ld`/`st` 或 `multimem` 指令直访，延迟最低、编程最像共享内存；但一旦大规模 NVLink 集群中某条链路发生硬件故障，普通访存指令触发异步设备异常，故障隔离与恢复难度高。
- **Resource-Centric（Compute Fabric Transport 逻辑端点）**：不将远端显存映射到本地 VA，而是通过具名的 Logical Endpoint 发起异步 Put / Get / Reduction，每次操作返回显式完成状态码，专为超大规模多机柜 NVLink 集群的容错与故障恢复而生。
</div>

## 四、高级硬件配置与工程排雷清单

### 4.1 局部性域（Locality Domains）与硬件可压缩内存（Compressible Memory）

- **局部性域（`CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`）**：在多芯片封装（Multi-Die，如 Blackwell 双裸片架构）或具备物理 NUMA 分区的 GPU 上，不同 SM 集群访问不同 HBM 堆栈存在跨 Die 互联延迟与带宽差异。通过 `CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT` 探测局部性域数量，并将物理块精准分配到与计算流/线程块对应的 `localityDomainId`，可最大化本地 HBM 带宽利用率。
- **硬件可压缩内存（`CU_MEM_ALLOCATION_COMP_GENERIC`）**：通过在 `cuMemCreate` 时开启 `prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC`，GPU 硬件压缩引擎会在数据进出 HBM 及 L2 缓存时对具有零值稀疏、重复模式或低熵特征的数据自动执行无损压缩，直接换取**等效 DRAM 带宽提升、L2 读带宽节省与 L2 有效容量扩大**。但硬件压缩元数据表（Compression Tags / Metadata）资源有限，驱动**不保证请求必定成功**，因此分配后必须调用 `cuMemGetAllocationPropertiesFromHandle` 回查确认是否真正获得了可压缩属性。

### 4.2 生产环境 VMM 高频 Bug 排雷清单

| 常见故障 / 现象 | 根因定位 | 正确修复方案 |
| --- | --- | --- |
| 核函数解引用刚 `cuMemMap` 的指针立即触发 `CUDA_ERROR_ILLEGAL_ADDRESS` | `cuMemMap` 仅建立页表绑定，**默认访问权限为 `PROT_NONE`** | 映射后必须为所有访问设备调用 `cuMemSetAccess(..., CU_MEM_ACCESS_FLAGS_PROT_READWRITE)` |
| `cuMemCreate` / `cuMemMap` / `cuMemAddressReserve` 返回 `CUDA_ERROR_INVALID_VALUE` | 请求大小或虚拟偏移未按 `CU_MEM_ALLOC_GRANULARITY_MINIMUM` 对齐，或试图重复映射已有映射的 VA 区间 | 所有尺寸与偏移严格向上对齐至 `granularity`；重映射前必须先 `cuMemUnmap` |
| `cuMemAddressFree` 返回 `CUDA_ERROR_INVALID_VALUE` | 预留 VA 区间内尚有未解除映射的子区间 | 严格遵循 `cuMemUnmap` $\rightarrow$ `cuMemRelease` $\rightarrow$ `cuMemAddressFree` 顺序 |
| `cuMulticastBindMem` 报错或集群卡死 | 部分 Rank 在其他 Rank 尚未完成 `cuMulticastAddDevice` 时提前绑定物理内存 | 在所有参与 Rank 完成 `cuMulticastAddDevice` 后执行一次全局栅栏（如 `MPI_Barrier`），再统一调用 `cuMulticastBindMem` |
| 同 Kernel 内混用 `uc`/`mc` 或 Ring Buffer 双映射窗口读到脏数据 | 违反虚拟别名代理一致性（4.18.5.3 节） | 在同 Kernel 内不同代理读写之间插入 `cuda::ptx::fence_proxy_alias()`，或将读写拆分为由 Stream/Event 严格保序的两个核函数 |
| 编译官方示例代码报结构体成员错误 | 指南文档代码片段中存在个别简写（如 `prop.requestedHandleType` 实际为复数 `requestedHandleTypes`；`cuMulticastCreate` 实际接受 `CUmulticastObjectProp`） | 严格对照所装 CUDA Toolkit 版本的 `cuda.h` 头文件字段名编译，并始终检查每个 `CUresult` 返回值 |

## 五、深度推导与工程自测题

{% details 自测题 1：LLM 虚拟分页 KV Cache 的 $2\text{ MiB}$ 物理粒度计算与碎片分析 %}
**题目**：假设你在单张 H100 GPU 上部署类似 Llama-3-70B（启用 TP=8 张量并行）的推理服务，每张卡分摊到的模型参数配置如下：
- Transformer 层数 $L = 80$；
- 每卡局部 KV Head 数 $n_{\text{kv,local}} = 1$（原模型 8 个 GQA KV Heads，TP=8 切分后每卡 1 个）；
- 单头维度 $d_h = 128$，KV 数据类型采用 BF16（$2\text{ Bytes}$）；
- GPU VMM 最小分配粒度 $G = 2\text{ MiB} = 2{,}097{,}152\text{ Bytes}$。

请定量计算并分析：
1. 每卡单层（Per-Layer）每个 Token 的 K Cache 与 V Cache 各占多少字节？全模型 80 层每个 Token 的总 KV 占用是多少？
2. 若采用 VMM 虚拟分页，并按“每条请求、每一层、K 与 V 各自独立映射一段 VA”的朴素策略，单个 $2\text{ MiB}$ 物理块能容纳多少个 Token？若当前并发 $B = 128$ 条短请求（每条仅生成 50 个 Token），这种朴素映射会消耗多少物理 HBM？内部碎片率高达多少？
3. 系统架构师该如何重新设计张量布局与 VA 映射策略，以在保持 VMM 虚拟分页优势的同时大幅压低内部碎片？

**参考推导与解答**：

1. **单 Token KV 字节数计算**：
   - 每卡单层单个 Token 的 K（或 V）大小：
     $$
     s_{\text{1-layer, K}} = n_{\text{kv,local}} \times d_h \times 2\text{ B} = 1 \times 128 \times 2\text{ B} = 256\text{ B}
     $$
   - 每卡单层单个 Token 的 K+V 合计：$512\text{ B}$。
   - 每卡全模型 80 层单个 Token 的总 KV 大小：
     $$
     s_{\text{all-layers, KV}} = 80 \times 512\text{ B} = 40{,}960\text{ B} = 40\text{ KiB}
     $$

2. **朴素“按层且 K/V 分离”映射的碎片灾难**：
   - 单块 $2\text{ MiB}$ 物理显存存放单层 K 可容纳的 Token 数为：
     $$
     T_{\text{chunk}} = \frac{2{,}097{,}152\text{ B}}{256\text{ B/token}} = 8{,}192\text{ tokens}
     $$
   - 若每条请求、每层、K 与 V 均独立占用至少 1 个 $2\text{ MiB}$ 物理块，则每条请求起步就需要 $80 \times 2 = 160$ 个物理块，即 **$320\text{ MiB}$**！
   - 当并发 $B = 128$ 条仅含 50 个 Token 的短请求时：
     - 实际有效 KV 数据量仅：$128 \times 50 \times 40\text{ KiB} = 256{,}000\text{ KiB} = 250\text{ MiB}$；
     - 朴素方案实际消耗物理 HBM：$128 \times 320\text{ MiB} = 40{,}960\text{ MiB} = \mathbf{40\text{ GiB}}$！
     - 内部碎片浪费率高达 $1 - \frac{250}{40{,}960} \approx \mathbf{99.39\%}$！

3. **工程优化方案（vAttention 等生产架构的核心思路）**：
   - **合并跨层或交错布局**：若将单条请求的所有 $L=80$ 层（或一组相邻层）以及 K/V 打包进同一虚拟段（或按 `[block_tokens, layers, 2, n_kv, d_h]` 布局），单个 $2\text{ MiB}$ 物理块仅对应 $\lfloor 2048\text{ KiB} / 40\text{ KiB} \rfloor = 51$ 个 Token，此时每条请求的尾页内部碎片上界从 $320\text{ MiB}$ 断崖式降至 **$2\text{ MiB}$**（128 条请求总尾页上界仅 $256\text{ MiB}$），但需注意跨层打包会改变连续 Attention 核函数的步长（Stride）。
   - **更小物理页粒度支持（Driver / OS 协同）**：这也是 vAttention 论文指出在标准 $2\text{ MiB}$ VMM 粒度下短序列仍有压力、因而进一步探索在 NVIDIA 开源驱动中支持更小粒度（如 $64\text{ KiB}$ / $128\text{ KiB}$ / $256\text{ KiB}$）VMM 物理页映射的根本数学原因——当粒度降至 $64\text{ KiB}$ 时，单层 K 单块仅占 $256$ 个 Token，兼顾了核函数零侵入连续布局与极低内部碎片。
{% enddetails %}

{% details 自测题 2：零拷贝动态扩容 vs. `cudaMalloc` 翻倍重分配的峰值显存与带宽开销对比 %}
**题目**：某 GPU 动态图计算或流式缓存结构从 $S_0 = 2\text{ GiB}$ 逐步翻倍扩容至 $S_4 = 32\text{ GiB}$（历经 $2 \to 4 \to 8 \to 16 \to 32\text{ GiB}$ 共 4 次扩容），运行在一张 HBM3 有效带宽为 $B_{\text{eff}} = 3.0\text{ TB/s}$ 的 GPU 上。请定量对比：
1. 传统 `cudaMalloc` + `cudaMemcpyDeviceToDevice` + `cudaFree` 方案的**峰值物理显存占用**、**累计 HBM 读写总字节数**以及**纯数据拷贝造成的累计停顿时间**；
2. 基于 VMM（初始 `cuMemAddressReserve` 预留 $64\text{ GiB}$ VA，每次扩容仅 `cuMemCreate` + `cuMemMap` + `cuMemSetAccess` 追加增量块）的**峰值物理显存占用**与**数据拷贝字节数**；
3. 预留 $64\text{ GiB}$ 甚至 $1\text{ TiB}$ 虚拟地址空间时，若物理 HBM 消耗为 $0\text{ B}$，那是否可以无限制预留任意大小的 VA？真正的系统上限是什么？

**参考推导与解答**：

1. **传统 `cudaMalloc` 翻倍扩容定量分析**：
   - **峰值物理显存**：在第 4 次扩容（$16\text{ GiB} \to 32\text{ GiB}$）期间，旧缓冲区 $16\text{ GiB}$ 与新缓冲区 $32\text{ GiB}$ 必须同时驻留在物理 HBM 中等待拷贝完成，因此峰值显存占用高达：
     $$
     M_{\text{peak, malloc}} = 16\text{ GiB} + 32\text{ GiB} = \mathbf{48\text{ GiB}} \quad (\text{有效数据的 } 1.5\times\text{；若是原地倍增至 } 2S \text{ 则峰值为 } 3S)
     $$
     在 40 GB 或 48 GB 显存卡上，这一峰值将直接导致 OOM，尽管最终结果只需要 $32\text{ GiB}$！
   - **累计 HBM 搬运流量**：每次拷贝 $S_k$ 字节需要读取 $S_k$ 字节并写入 $S_k$ 字节，总计 $2 S_k$ 字节 HBM 流量：
     $$
     V_{\text{HBM}} = 2 \times (2 + 4 + 8 + 16)\text{ GiB} = 2 \times 30\text{ GiB} = \mathbf{60\text{ GiB}} \approx 64.42\text{ GB}
     $$
   - **累计拷贝停顿时间**：
     $$
     t_{\text{copy}} = \frac{64.42\text{ GB}}{3000\text{ GB/s}} \approx \mathbf{21.5\text{ ms}}
     $$
     此外，每次 `cudaMalloc`/`cudaFree` 还可能引发全流隐式同步，且外部保存的所有旧指针均失效，必须重新更新元数据表。

2. **VMM 零拷贝扩容定量分析**：
   - 4 次扩容分别调用 `cuMemCreate` 分配 $2, 4, 8, 16\text{ GiB}$ 物理增量块并 `cuMemMap` 至预留 VA 尾部。
   - **峰值物理显存**：严格等于最终有效容量 $\mathbf{32\text{ GiB}}$（比传统方案节省 $16\text{ GiB}$ 峰值显存）；
   - **数据拷贝流量与停顿**：**$0\text{ B}$** 拷贝流量，原基地址 `base_va` 全程不变。

3. **超大 VA 预留的真实系统上限**：
   - 尽管 `cuMemAddressReserve` 不消耗物理 HBM，但不能无限制预留：
     1. **GPU/CPU 统一虚拟地址空间（UVA）位宽上限**：现代 x86-64/ARM64 主机与 GPU MMU 的有效用户态虚拟地址位宽通常为 $47\text{–}49\text{ bit}$（例如 $47\text{ bit}$ 对应 $128\text{ TiB}$ 总 VA 空间，且需由进程内所有栈、堆、共享库、所有 GPU 显存映射及 Fabric 映射共同分享）；
     2. **驱动与内核虚拟地址管理元数据开销**：过多碎片化的预留区间会增加驱动红黑树/区间树查找与页表目录（Page Directory）元数据占用。工程中通常按目标集群/单卡 HBM 容量合理设定上限（例如每段预留数 GiB 至单卡 HBM 容量的 $1\times\text{–}2\times$）。
{% enddetails %}

{% details 自测题 3：虚拟别名与 `multimem` 核函数中的代理一致性排错 %}
**题目**：审查以下两段 CUDA 核函数代码，分别指出它们为何会产生**未定义行为（UB）或潜在死锁/脏读**，从硬件代理（Proxy）与内存模型角度解释根因，并给出最小合法修复代码。

**代码片段 A（零拷贝环形缓冲区单 Kernel 读写）**：
```cpp
// ring_va 长度为 2*N，[ring_va, ring_va+N) 与 [ring_va+N, ring_va+2N) 映射至同一物理块
__global__ void ring_inplace_kernel(int* ring_va, size_t N) {
    if (threadIdx.x == 0) {
        ring_va[N - 1] = 42;             // 通过 Window 0 代理写入物理末尾槽位
        int val = ring_va[2 * N - 1];    // 通过 Window 1 代理读取同一物理末尾槽位
        printf("val = %d\n", val);
    }
}
```

**代码片段 B（删去 `fence_proxy_alias` 的 NVLink SHARP 归约核函数）**：
```cpp
// arrival_counter_uc 与 arrival_counter_mc 分别指向本卡同一物理显存的单播与组播映射
__global__ void buggy_mc_barrier(unsigned int* arrival_counter_uc,
                                 unsigned int* arrival_counter_mc,
                                 const unsigned int expected_count) {
    cuda::ptx::multimem_red(cuda::ptx::release_t, cuda::ptx::scope_sys_t,
                            cuda::ptx::op_add_t, arrival_counter_mc, 1u);
    // [此处删去了 cuda::ptx::fence_proxy_alias();]
    cuda::atomic_ref<unsigned int, cuda::thread_scope_system> ac(*arrival_counter_uc);
    while (expected_count > ac.load(cuda::memory_order_acquire));
}
```

**参考推导与解答**：

1. **代码片段 A 分析与修复**：
   - **根因**：`&ring_va[N - 1]` 与 `&ring_va[2 * N - 1]` 是指向同一物理地址的两个**不同虚拟地址（Virtual Aliases）**。在 PTX 内存一致性模型中，不同虚拟别名属于不同的 `alias` 代理；单线程在同一 Kernel 内先向代理 0 写入、未同步即从代理 1 读取，编译器和硬件 L1/缓存路径并不保证二者之间的转发与一致性（硬件可能基于虚拟地址别名或独立缓存路径绕过写入，导致读到旧值）。
   - **最小合法修复**：在两次通过不同别名代理访存之间插入 `cuda::ptx::fence_proxy_alias();`：
     ```cpp
     ring_va[N - 1] = 42;
     cuda::ptx::fence_proxy_alias();
     int val = ring_va[2 * N - 1];
     ```
     （若写与读分属两个独立 Kernel，且由同一 Stream 或 Event 严格保序，则操作边界自动保证别名一致性，无需额外栅栏。）

2. **代码片段 B 分析与修复**：
   - **根因**：在 NVLink SHARP 架构下，`arrival_counter_mc` 经由组播映射代理发往 NVSwitch 并广播写回组内所有 GPU 的本地 HBM 副本（包括本卡自身），而随后的 `ac.load(cuda::memory_order_acquire)` 则通过本地单播映射代理 `arrival_counter_uc` 轮询本地副本。尽管 `multimem_red` 带有 `release.sys` 语义、自旋读带有 `acquire.sys` 语义，但 PTX 规定常规内存序仅约束**同一代理路径**或已有代理栅栏桥接的访存；缺少 `fence.proxy.alias` 时，通过 `mc` 代理发起的操作与本线程随后通过 `uc` 代理发起的加载操作之间**没有建立程序序上的代理可见性约束**，可能导致本地单播读取与组播写回重排或观测不到一致状态。
   - **最小合法修复**：在 `cuda::ptx::multimem_red(...)` 与 `ac.load(...)` 之间恢复 `cuda::ptx::fence_proxy_alias();`，桥接组播代理与单播代理之间的访存顺序。
{% enddetails %}
