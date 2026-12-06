本精学指南从硬件微架构、PTX 指令语义与形式化死锁分析的视角，深度拆解 CUDA **协作组（Cooperative Groups，CG）** 编程模型。通过本页，你将掌握：为什么显式 `thread_group` 参数能够从根本上消除模块化设备库中的 `__syncthreads()` 分支死锁；从 `coalesced_group` 到 `grid_group` 每一层协作组到底映射到哪条精确的 PTX 同步原语与硬件内存可见性域；`redux.sync` / `cp.async` / `barrier.cluster` 的底层加速机制；以及如何通过 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 严格推导网格级同步的硬件驻留上限。

## 1. 系统定位与学习地图：从隐式固定粒度到显式可组合协作

在 CUDA 早期执行模型中，线程同步存在严重的**粒度断层**：

- **向下过粗**：单个线程块内只有 `__syncthreads()` 一种安全同步原语，强行以整个 CTA（Cooperative Thread Array）为边界同步；开发者若想做 Warp 级（32 线程）或子 Warp 级（4/8/16 线程）协作，只能依赖未受规范保障的“隐式 Warp 锁步（Warp-Synchronous）”假设。从 Volta（SM 7.0）引入**独立线程调度（Independent Thread Scheduling，ITS）** 后，这类隐式锁步假设彻底失效。
- **向上缺失**：跨线程块同步只能依赖结束当前核函数并启动下一个核函数（Kernel Boundary），每次切换都会产生全局内存写回、L1/SMEM 失效与 Host-Device 启动延迟；而开发者手工编写的全局原子自旋屏障（Spin-Wait Barrier）极易因 SM 驻留名额不足而触发永久死锁。

**Cooperative Groups 的核心工程价值**在于将“参与协作的线程集合”从隐式硬件假设提升为一等公民（First-Class C++ Handle），从而在**编译期类型系统**与**硬件执行层级**之间建立严格映射：

- **可组合性（Composability）**：设备库函数显式接收协作组句柄，彻底消灭隐藏的整块同步依赖。
- **零开销抽象（Zero-Cost Abstraction）**：静态瓦片 `thread_block_tile<N>`（$N \le 32$）在编译期展开为单条 Warp Shuffle / Redux 指令，不占用任何额外共享内存。
- **跨代前向兼容**：同一套 `cg::reduce`、`cg::memcpy_async`、`cluster.barrier_arrive()` 接口在 Volta、Ampere（`redux.sync` / `cp.async`）、Hopper/Blackwell（`barrier.cluster` / `elect.sync`）上自动调度最优硬件指令。

---

## 2. 形式化证明：为何显式 `thread_group` 参数能够消除 `__syncthreads()` 分支死锁

### 2.1 经典反例：模块化设备库中的隐式同步死锁

考虑一个被封装在通用设备数学库中的规约函数，其内部使用传统 `__syncthreads()`：

```cpp
// ❌ 脆弱的传统设备库接口：同步作用域被隐式硬编码为整个 thread_block
__device__ int unsafe_block_sum(int* smem, int val) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads(); // 隐式要求 CTA 内全部 blockDim.x 个线程必须到达！
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    return smem[0];
}

__global__ void caller_kernel(const int* in, int* out, int N) {
    __shared__ int smem[256];
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    // 调用者仅让有效数据范围内的线程调用库函数——当最后一个 block 中 N % 256 != 0 时立即死锁！
    if (gid < N) {
        int s = unsafe_block_sum(smem, in[gid]);
        if (threadIdx.x == 0) out[blockIdx.x] = s;
    }
}
```

### 2.2 形式化死锁充要条件与 `thread_group` 消解证明

设当前线程块（CTA）内的全部线程集合为 $B$（$|B| = \text{blockDim}.x \cdot \text{blockDim}.y \cdot \text{blockDim}.z$）。在任意程序点 $p$ 处，执行路径到达 $p$ 的活跃线程子集记为 $A(p) \subseteq B$；任意屏障原语 $\beta$ 内部硬件计数器所等待的预期参与线程集合（Synchronization Domain）记为 $D(\beta)$。

**命题 1（屏障无死锁必要条件）**：硬件屏障 $\beta$ 在程序点 $p$ 能够有限步内完成释放，当且仅当实际到达集合覆盖硬件预期参与集合：

$$D(\beta) \subseteq A(p)$$

且在无重复重入（Single-Phase Barrier）语义下，严格满足集合相等不变式：

$$A(p) = D(\beta)$$

**证明传统 `__syncthreads()` 破坏模块化可组合性**：
1. 在 PTX 层面，`__syncthreads()` 固定编译为 `bar.sync 0`，其硬件参与计数器的目标线程数由 CTA 启动配置锁死，即对任意调用点 $p$ 恒有：
   $$D(\text{\_\_syncthreads}) \equiv B$$
2. 然而，库函数签名 `int unsafe_block_sum(int* smem, int val)` 的接口类型中完全丢失了 $D(\beta) = B$ 这一前置约束。当上层调用者在条件分支（例如边界保护 `if (gid < N)` 或角色划分 `if (threadIdx.x < 128)`）内调用该函数时，有 $A(p) \subsetneq B$。
3. 于是未进入分支的线程集合 $B \setminus A(p) \neq \emptyset$ 永远不会执行 `bar.sync 0`。SM 的 Warp Scheduler 持续阻塞 $A(p)$ 中的所有 Warp 等待硬件屏障计数器归零，系统必然进入**永久死锁（Deadlock）** 或未定义行为。

**证明显式 `thread_group` 参数恢复可组合性**：
1. 当库函数签名改写为显式接收协作组引用：
   ```cpp
   template <typename Group>
   __device__ int safe_group_sum(const Group& g, int val);
   ```
   同步原语 `g.sync()`（或 `cg::reduce(g, ...)`）的参与域被显式绑定为句柄所表征的线程集合：
   $$D(g.\text{sync}()) = \text{Members}(g)$$
2. **契约具象化（Reification）**：调用者无法“无中生有”地构造 `Group`——由于协作组句柄**没有默认构造函数**且分区操作本身为集合操作，调用者必须在分支发生之前对父组执行显式分区（如 `cg::tiled_partition<32>(block)`），或在已经分化的控制流内部显式构造当前活跃子集 `cg::coalesced_threads()`，再将其引用传递给库函数。
3. 由此在接口边界上结构化地保证了 $A(p) = \text{Members}(g) = D(g.\text{sync}())$。即使调用者仅让部分线程进入分支，只要传入 `cg::coalesced_threads()` 或对应的 `thread_block_tile<N>`，底层同步原语就会自动降级为带精确 32 位活跃掩码（Active Lane Mask）的 `bar.warp.sync mask`，硬件屏障计数器仅等待 $A(p)$ 中的线程，死锁条件 $D(\beta) \setminus A(p) \neq \emptyset$ 被彻底消除。

<div class="callout" markdown="1">
**工程铁律：为什么必须“尽早创建隐式句柄”且“按引用传递、严禁对象切片”？**

1. **尽早创建隐式组句柄（4.4.3.1）**：在核函数入口处、任何 `if` 分支之前调用 `cg::this_thread_block()` 或 `cg::this_cluster()`，不仅保证所有线程参与初始化并避免在分支内误触发集合分区，还能让 `nvcc` 将句柄元数据保留在 Uniform Register（统一寄存器）中，避免反复读取 `%tid` / `%ntid` / `%activemask` 特殊寄存器。
2. **仅按引用传参，杜绝基类切片（4.4.3.2）**：协作组句柄不可默认构造，也不鼓励拷贝构造。更隐蔽的性能陷阱是**按值或按基类 `cg::thread_group` 切片传递 `cg::thread_block_tile<32>`**：一旦 `thread_block_tile<32>` 退化为多态基类 `thread_group`，编译期常量大小 `32` 就会丢失，编译器无法生成无共享内存开销的 `shfl.sync` / `redux.sync` 指令，而会退化为带运行时分支开销的通用实现。推荐始终使用模板引用 `template <typename Group> __device__ void f(const Group& g)` 或具体类型引用 `const cg::thread_block_tile<32>& tile`。
</div>

---

## 3. 全层级协作组架构图与 PTX / 硬件精确映射

### 3.1 协作组层级与二级规约数据流（ASCII 硬件架构图）

```text
+======================================================================================+
|  GPU Grid: cg::grid_group (this_grid())                                              |
|  Launch: cudaLaunchCooperativeKernel()  |  PTX Sync: Global Atomic Barrier + membar  |
|  Constraint: ALL blocks MUST be co-resident on SMs simultaneously (G <= N_SM * B_SM) |
+======================================================================================+
  |                                                  |
  v (SM 9.0+ GPC Cluster, <= 8/16 CTAs)              v
+--------------------------------------------+    +------------------------------------+
| cg::cluster_group (this_cluster())         |    | cg::cluster_group (Cluster 1)      |
| Sync: barrier.cluster.arrive / wait        |    | DSMEM across SMs in same GPC NOC   |
| Visibility: Distributed Shared Mem (DSMEM) |    |                                    |
+--------------------------------------------+    +------------------------------------+
  |                         |
  v (Single SM CTA)         v
+--------------------------------------------------------------------------------------+
|  Thread Block (CTA): cg::thread_block (this_thread_block())                          |
|  PTX Sync: bar.sync 0   |   Visibility: SM Shared Memory (SMEM) + L1                 |
|                                                                                      |
|  +----------------------------------+   +-----------------------------------------+  |
|  | Warp 0 (32 threads)              |   | Warp 1 (Diverged Branch)                |  |
|  | cg::tiled_partition<32>(block)   |   | cg::coalesced_threads() /               |  |
|  | -> thread_block_tile<32>         |   | cg::labeled_partition / binary_partition|  |
|  |   +------------+  +------------+ |   |  Active Lanes: [0, 1, 4, 7, 19, 25]     |  |
|  |   | Tile<8> #0 |  | Tile<8> #1 | |   |  PTX: activemask.b32 / match.any.sync   |  |
|  |   | Lanes 0..7 |  | Lanes 8..15| |   |  Sync: bar.warp.sync (dynamic mask)     |  |
|  |   +------------+  +------------+ |   +-----------------------------------------+  |
|  +----------------------------------+                                                |
|                                                                                      |
|  [Collective Reduction Dataflow: cg::reduce(block, val, cg::plus<int>())]            |
|  Stage 1 (Intra-Warp, Register-Only, Zero SMEM):                                     |
|    - SM < 8.0 : 5 rounds of shfl.sync.bfly.b32 (+16, +8, +4, +2, +1) + IADD3         |
|    - SM >= 8.0: 1 single instruction redux.sync.add.s32 (4B types only!)             |
|  Stage 2 (Inter-Warp via SMEM Scratchpad):                                           |
|    - Warp leader (lane 0) writes warp_sum -> smem[warp_id]                           |
|    - bar.sync 0                                                                      |
|    - Warp 0 loads smem[0..num_warps-1] -> final warp redux.sync / shfl.sync          |
+--------------------------------------------------------------------------------------+
```

### 3.2 协作组作用域到 PTX 同步原语与硬件驻留约束映射表

| 协作组类型与获取方式 | 作用域范围 | 对应精确 PTX 同步原语 | 内存可见性保证域 | 硬件驻留与启动约束 |
| :--- | :--- | :--- | :--- | :--- |
| `coalesced_group` (`coalesced_threads()`, `labeled_partition`, `binary_partition`) | 单 Warp 内动态活跃/同标签子集（$\le 32$ 线程） | `bar.warp.sync mask`（先通过 `activemask.b32`、`match.any.sync.b32` 或 `vote.ballot.sync` 构造 32-bit 掩码） | Warp 内寄存器通信（`shfl.sync`）及组内已提交内存访问 | 同一 Warp 内执行；Volta+ ITS 下不保证未同步的分支自动合并 |
| `thread_block_tile<N>`（$N \in \{1,2,4,8,16,32\}$，如 `tiled_partition<32>`） | 编译期固定大小的子 Warp 或整 Warp 瓦片 | `bar.warp.sync mask`（编译期静态掩码，`N=32` 时为 `0xffffffff`）；规约使用 `shfl.sync.bfly` 或 SM 8.0+ `redux.sync` | Warp 内寄存器（无共享内存同步开销）及 L1/SMEM | 单 Warp 内完全驻留；静态大小 $N$ 必须为 2 的幂且整除父组大小 |
| `thread_block` (`this_thread_block()`) | 单个线程块（CTA，最多 1024 线程） | `bar.sync 0`（或 `barrier.sync`） | 当前 SM 的 Shared Memory、L1 及 Global Memory（对本 CTA 内线程可见） | 整个 CTA 驻留于单个 SM 上直至结束；标准 `<<<grid, block>>>` 启动即可 |
| `cluster_group` (`this_cluster()`) | 单个线程块簇（Cluster，典型 2~8/16 个 CTA） | `barrier.cluster.arrive` + `barrier.cluster.wait`（支持分阶段非阻塞） | 跨 SM 的**分布式共享内存（DSMEM）** 及 Global Memory（对本 Cluster 内所有 CTA 可见） | 需 CC $\ge 9.0$（`cuda::arch_traits::cluster_supported`）；Cluster 内所有 CTA 同时驻留于同一 GPC；非 Cluster 启动时退化为 $1\times 1\times 1$ |
| `grid_group` (`this_grid()`) | 整个 GPU 网格（全设备所有 CTA） | 全局内存原子计数器 + 自旋等待 + 全局内存栅栏（`atom.global.release` + `ld.global.acquire` / `membar.gl`） | L2 Cache 与 Global Memory（对全网格所有 CTA 可见） | **全网格所有 CTA 必须同时驻留 GPU 各 SM**；必须通过 `cudaLaunchCooperativeKernel` 启动且满足 $G \le N_{\text{SM}} \times B_{\text{active/SM}}$；需 CC $\ge 6.0$ |

---

## 4. 分区原语与分阶段屏障（Split-Phase Barrier）硬件细节

### 4.1 三种分区原语的底层实现与选型

1. **`tiled_partition<N>(parent)`（静态一维行优先切分）**
   - 将父组线程按一维行优先序号 `rank = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)` 连续切分为大小为 $N$ 的固定子组。
   - 每个线程在新瓦片中的索引满足：
     $$\text{meta\_group\_rank} = \left\lfloor \frac{\text{parent.thread\_rank()}}{N} \right\rfloor, \qquad \text{tile.thread\_rank()} = \text{parent.thread\_rank()} \bmod N$$
   - 当 $N \in \{1, 2, 4, 8, 16, 32\}$ 时，每个瓦片严格落在单一 Warp 内部，子组掩码 `tile_mask` 在编译期即可通过位移算术确定，所有 `shfl`、`ballot`、`reduce` 均纯在寄存器与 Warp 交叉开关（Crossbar）完成。
2. **`coalesced_threads()` 与 Volta+ 独立线程调度（ITS）陷阱**
   - `coalesced_threads()` 底层直接读取当前时刻 Warp 调度器上的活跃通道掩码（`activemask.b32`）。
   - **关键陷阱**：在 SM 7.0+ 的独立线程调度（ITS）架构中，即使多个线程逻辑上都满足 `if (cond)`，硬件调度器仍可能按不同步调推进不同子集的 PC。因此官方规范明确指出：`coalesced_threads()` 仅捕获“此刻恰巧收敛在一起的活跃线程”，不保证捕获所有满足 `if (cond)` 的线程，也不保证这些线程后续持续保持合并状态。若需要确定性地聚合同一条件的所有通道，必须使用 `binary_partition` 或 `labeled_partition`（其在分支之前于收敛状态执行全 Warp 投票）。
3. **`labeled_partition` 与 `binary_partition`（数据驱动子组聚合）**
   - `binary_partition(tile, bool pred)` 底层执行 `vote.ballot.sync.b32`：所有 `pred == true` 的通道构成一个子组，所有 `pred == false` 的通道构成另一个子组，硬件仅需 1 条 Warp 投票指令即可算出各自子组掩码与 `popc`（成员数 / 组内 rank）。
   - `labeled_partition(tile, T label)` 底层在 SM 7.0+ 上调用 `match.any.sync.b32`（硬件并行比较 32 个通道的 32/64 位整型标签），瞬间将拥有相同 `label`（例如稀疏矩阵的同一行索引、直方图的同一 Bin ID、或全局原子加的同一目标地址）的线程聚合成互不相交的子组。
   - **集合创建隐患（4.4.4.1）**：任何分区函数（`tiled_partition` / `labeled_partition` / `binary_partition`）都必须在父组全部线程共同到达的收敛路径上调用，否则 `match.any.sync` / `vote.ballot.sync` 会因缺失通道而死锁或生成错误掩码。

### 4.2 分阶段屏障（`barrier_arrive` / `barrier_wait`）的延迟隐藏机制

在 Hopper（SM 9.0+）Cluster 编程中，跨 SM 同步信号需要经过 GPC 内部的 SM-to-SM 网络（NOC）传播，往返延迟可达数十至上百个时钟周期。如果直接调用阻塞式的 `cluster.sync()`，SM 流水线在整个同步传播期间完全空转。

`cluster.barrier_arrive()` 与 `cluster.barrier_wait(std::move(token))` 将同步拆分为两个独立阶段：

```text
Block 0 (SM 0):  [Init DSMEM] -> barrier.cluster.arrive -> [Local Independent Compute] -> barrier.cluster.wait -> [Read Remote DSMEM]
                                         \                                                      ^
                                          \--- (SM-to-SM NOC arrival signal propagation) ------/
                                          /                                                    \
Block 1 (SM 1):  [Init DSMEM] -> barrier.cluster.arrive -> [Local Independent Compute] -> barrier.cluster.wait -> [Read Remote DSMEM]
```

**硬件语义与两条严苛约束（对应 4.4.5.2）**：
1. **一次性令牌（Linear `arrival_token`）**：`barrier_arrive()` 递增硬件 Cluster Barrier 的到达计数并返回不可拷贝、仅可移动的 `arrival_token`（记录当前阶段奇偶校验位 Phase Parity）；传入 `barrier_wait(std::move(token))` 后令牌被消费，防止同一阶段重复等待导致奇偶相位翻转错乱。
2. **禁止在 Arrive 与 Wait 之间执行集合操作**：此时部分线程可能已提前翻转本地硬件屏障状态，而远端 CTA 仍停留在上一阶段的集合指令中，插入新的集合操作会破坏相位单调性并引发死锁。
3. **`barrier_wait` 只保证“全员已 Arrive”，不保证“全员已离开 Wait”**：只要最后一个 CTA 发出 `barrier.cluster.arrive`，先调用 `barrier_wait` 的 CTA 就会立即被唤醒并读取 DSMEM；但此时不能立即覆盖尚未被其他 CTA 读取完的本地共享内存——必须等待**下一轮**屏障（或使用双缓冲 Double Buffering）才能安全覆写。

<div class="callout" markdown="1">
**官方示例细节勘误提示**：官方指南第 4.4.5.2 节示例中使用了简写 `this_block()`，第 4.4.7 节示例中使用了 `my_group.rank()` 与未带 `extern` 的 `__shared__ int shared_data[]`。在实际编译（`nvcc`）时，请对应使用标准命名空间限定写法 `cg::this_thread_block()`、`my_group.thread_rank()` 以及 `extern __shared__ int shared_data[]`（或静态定长 `__shared__ int shared_data[256]`），并包含头文件 `<cooperative_groups.h>`、`<cooperative_groups/reduce.h>`、`<cooperative_groups/scan.h>`、`<cooperative_groups/memcpy_async.h>`。
</div>

---

## 5. 集合操作与异步数据搬运的微架构加速原理

### 5.1 `cg::reduce` 与 `cg::inclusive_scan` / `cg::exclusive_scan`

- **Warp 级规约：从 $\log_2 N$ 轮 Shuffle 到单指令 `redux.sync`（SM 8.0+）**
  - 在 Volta/Turing（CC $< 8.0$）上，对 32 线程瓦片执行整数求和规约需要 $\log_2(32) = 5$ 轮串行数据依赖的蝶形洗牌加运算：
    $$\text{val} \mathrel{+}= \text{\_\_shfl\_xor\_sync}(\text{0xffffffff}, \text{val}, \delta), \quad \delta \in \{16, 8, 4, 2, 1\}$$
    共需 5 条 `shfl.sync.bfly.b32` + 5 条 `IADD3` 指令（计入 MIO/Shuffle 管线延迟约 25~30 个周期）。
  - 从 Ampere（CC $\ge 8.0$，可通过 `cuda::arch_traits::redux_intrinsic` 检测）起，SM 内部集成了专用 Warp 规约硬件单元，支持单条 PTX 指令：
    ```ptx
    redux.sync.add.s32  dst, src, membermask;  // 同样支持 min, max, and, or, xor
    ```
    将 10 条串行依赖指令直接压缩为 **1 条硬件规约指令**，大幅降低指令发射压力与规约延迟。
  - **严格数据类型限制**：硬件 `redux.sync` 仅加速 **4 字节（4B）整型/位类型**（如 `int`、`unsigned int`）对应的 6 种算子（`plus`、`less`、`greater`、`bit_and`、`bit_or`、`bit_xor`）；对于 `float`、`double`、`int64_t` 或旧架构 GPU，`cg::reduce` 会自动回退到基于 `shfl.sync` 的软件树形规约。
- **参数一致性契约（Uniform Argument Requirement）**：集合操作（`reduce`、`inclusive_scan`、`exclusive_scan`、`memcpy_async`）要求组内所有线程对非逐线程数据参数（如算子类型、拷贝字节数、目标指针基址）传入完全一致的值，否则生成硬件指令时的控制流/内存事务将出现未定义行为。

### 5.2 `cg::invoke_one` 与 `cg::invoke_one_broadcast`

传统写法常使用 `if (group.thread_rank() == 0)` 选出唯一线程执行串行工作（如单次全局原子累加、写日志或推进队列指针）。`cg::invoke_one` 在现代架构上具备两项显著优势：
1. **硬件高效选主（Leader Election）**：它不要求必须选中逻辑 `rank == 0` 的线程（因此选主结果**非确定性**），在 Hopper（CC $\ge 9.0$）上直接编译为单条 `elect.sync` 指令，由硬件直接从活跃掩码中选出最高效的单个通道执行，并可配合 **Uniform Datapath（URF）** 减少向量寄存器占用；在旧架构上则通过 `ffs(activemask)` 选出最低位活跃通道。
2. **广播融合（`invoke_one_broadcast`）**：选定线程执行完可调用对象后，其返回值通过 `shfl.sync.idx` 广播给组内全体线程，完美契合 **Warp 聚合原子加（Warp-Aggregated Atomics）**（见文末自测题 1）。
3. **死锁边界**：可调用对象内部仅由**单个线程**执行，因此**严禁**在其中调用任何当前组内的同步或集合操作（否则该单线程将永久等待组内其余未进入该函数的线程）；但可以合法执行与**组外线程**交互的操作（如全局 `atomicAdd`、写入跨 Block 队列等）。

### 5.3 `cg::memcpy_async` 与 `cg::wait` 的硬件旁路机制

对比传统全局内存到共享内存的加载路径与 Ampere+ 硬件异步拷贝路径：

| 维度 | 传统同步加载 (`smem[i] = gmem[i]`) | 硬件异步拷贝 (`cg::memcpy_async` + `cg::wait`) |
| :--- | :--- | :--- |
| **PTX 数据通路** | `LDG`（Global $\to$ **Register File**）$\to$ `STS`（**Register File** $\to$ SMEM） | `cp.async.ca/cg.shared.global`（Global/L2 **直达 SMEM**，完全绕过 Register File） |
| **寄存器压力** | 占用大量临时寄存器以隐藏全局加载延迟，易降低 Occupancy | **零临时寄存器占用**，显著释放寄存器池给计算流水线 |
| **指令与带宽效率** | 需要发两条指令（读+写），且经由 RF 读写端口中转 | 单条 `cp.async` 指令完成搬运；配合多级流水线可完全隐藏 DRAM 延迟 |
| **对齐要求与退化** | 任意对齐均可执行（非对齐仅影响合并访存） | **源为 Global、目的为 Shared 且均 $\ge 4\text{ B}$ 对齐**才走硬件异步；否则静默回退为同步拷贝。**16 字节对齐**触发 `cp.async.cg`（绕过 L1 直接写入 SMEM，减少 L1 抖动并达到最高 MIO 吞吐） |

---

## 6. 网格级同步与硬件驻留上限推导（`cudaLaunchCooperativeKernel`）

### 6.1 为何普通 `<<<grid, block>>>` 调用 `grid.sync()` 必然面临死锁风险？

GPU 的硬件任务调度器（GigaThread Engine）采用**非抢占式波次调度（Wave-Based Non-Preemptive CTA Scheduling）**。假设某张 GPU 共有 $N_{\text{SM}}$ 个流式多处理器（SM），在当前核函数的资源消耗下，每个 SM 最多能同时驻留 $B_{\text{active/SM}}$ 个线程块。则整张 GPU 同一时刻最多只能并发执行：

$$G_{\max} = N_{\text{SM}} \times B_{\text{active/SM}}$$

个线程块。若开发者使用普通启动语法启动了 $G > G_{\max}$ 个线程块，则：
1. 硬件首先将 Block $0 \dots G_{\max}-1$ 调度到各 SM 上执行，其余 $G - G_{\max}$ 个 Block 留在硬件等待队列中。
2. 当 Block $0 \dots G_{\max}-1$ 执行到 `grid.sync()` 时，全局屏障计数器等待全部 $G$ 个线程块到达，于是所有驻留 Block 开始自旋等待。
3. 由于运行中的 Block 不会退出释放 SM 资源，等待队列中的 Block $G_{\max} \dots G-1$ **永远无法被调度上 SM**，系统立即进入不可恢复的**驻留死锁（Co-Residency Deadlock）**！

### 6.2 精确硬件驻留容量公式与 `cudaOccupancyMaxActiveBlocksPerMultiprocessor`

单个 SM 可同时驻留的最大活跃线程块数 $B_{\text{active/SM}}$ 同时受限于硬件最大块槽数、最大线程数、寄存器文件总量与每 SM 共享内存容量四个瓶颈的最小值：

$$B_{\text{active/SM}} = \min\left( B_{\text{hw\_max}},\ \left\lfloor \frac{T_{\max/\text{SM}}}{T_{\text{block}}} \right\rfloor,\ \left\lfloor \frac{R_{\text{SM}}}{R_{\text{block}}} \right\rfloor,\ \left\lfloor \frac{S_{\text{SM}}}{S_{\text{block}}} \right\rfloor \right)$$

其中：
- $B_{\text{hw\_max}}$：单 SM 硬件允许的最大并发 CTA 数（例如 Ampere A100 为 32，Hopper H100 为 32，Ada/GA102 为 16）；
- $T_{\max/\text{SM}}$：单 SM 最大常驻线程数（如 2048 或 1536），$T_{\text{block}}$ 为单个 Block 线程数；
- $R_{\text{SM}}$：单 SM 32 位寄存器总数（通常为 65536），$R_{\text{block}}$ 为单个 Block 按 Warp 分配粒度对齐后消耗的寄存器总数；
- $S_{\text{SM}}$：单 SM 当前配置下的共享内存容量，$S_{\text{block}}$ 为单个 Block 静态 + 动态共享内存需求（按分配粒度对齐）。

在工程实践中，**绝不要手工估算 $B_{\text{active/SM}}$**，而应使用运行时 API `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 获取与当前编译器寄存器分配结果完全一致的精确驻留上限，再结合 `cudaLaunchCooperativeKernel` 的原子启动保证（若请求块数超过 $G_{\max}$，API 会直接拒绝启动并返回 `cudaErrorCooperativeLaunchTooLarge`，彻底将运行时死锁转化为显式启动错误）：

```cpp
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdio>

namespace cg = cooperative_groups;

__global__ void cooperative_grid_kernel(float* data, int N) {
    cg::grid_group grid = cg::this_grid();
    int tid = grid.thread_rank();
    int stride = grid.num_threads();

    // 阶段 1：Grid-Stride Loop 处理任意规模数据 N，不受物理驻留块数限制
    for (int i = tid; i < N; i += stride) {
        data[i] = data[i] * 2.0f;
    }

    // 全局网格同步：保证所有 CTA 的阶段 1 写回对阶段 2 全局可见
    grid.sync();

    // 阶段 2：跨块读取前一阶段生成的全局结果
    for (int i = tid; i < N; i += stride) {
        int neighbor = (i + 1) % N;
        data[i] += 0.5f * data[neighbor];
    }
}

void launch_safe_cooperative(float* d_data, int N) {
    int dev = 0;
    int supportsCoopLaunch = 0;
    cudaDeviceGetAttribute(&supportsCoopLaunch, cudaDevAttrCooperativeLaunch, dev);
    if (!supportsCoopLaunch) {
        fprintf(stderr, "Device does not support cooperative launch!\n");
        return;
    }

    int numSMs = 0;
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev);

    int blockSize = 256;
    size_t dynamicSmemBytes = 0;
    int maxActiveBlocksPerSM = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxActiveBlocksPerSM, cooperative_grid_kernel, blockSize, dynamicSmemBytes);

    int maxGridDim = numSMs * maxActiveBlocksPerSM;
    int neededBlocks = (N + blockSize - 1) / blockSize;
    int gridDim = (neededBlocks < maxGridDim) ? neededBlocks : maxGridDim;

    void* kernelArgs[] = { (void*)&d_data, (void*)&N };
    cudaError_t err = cudaLaunchCooperativeKernel(
        (void*)cooperative_grid_kernel,
        dim3(gridDim), dim3(blockSize),
        kernelArgs, dynamicSmemBytes, /*stream=*/0);
    if (err != cudaSuccess) {
        fprintf(stderr, "Cooperative launch failed: %s\n", cudaGetErrorString(err));
    }
}
```

<div class="callout" markdown="1">
**CUDA 13 架构演进提示（多设备协作组移除）**：自 CUDA 13 起，原先依赖跨 PCIe/NVLink 全卡锁步驻留的 `multi_grid_group` 与 `cudaLaunchCooperativeKernelMultiDevice` 已被正式移除。原因在于多 GPU 场景下跨卡全局驻留同步扩展性差且易受异步流水线与 MPS 干扰；现代多 GPU 集群通信应使用 **NVSHMEM**（设备端发起的 PGAS 单边通信与栅栏）、**NCCL** 或显式 CUDA Stream / Event 同步替代。
</div>

---

## 7. 深度实战与自测思考题

{% details 思考题 1：重构模块化设备库的分支死锁 + 用 `labeled_partition` 与 `invoke_one_broadcast` 将全局原子冲突降低 32 倍 %}

**题目背景**：
在稀疏图更新或日志过滤（Stream Compaction）核函数中，满足条件的线程需要向全局数组 `out[pos]` 追加元素。传统实现为每个满足条件的线程直接执行一次全局原子加：

```cpp
__global__ void naive_filter(const int* in, int* out, int* global_cnt, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N && in[i] > 0) {
        int pos = atomicAdd(global_cnt, 1); // 极高冲突：同一 Warp 最多发起 32 次串行 L2 原子事务！
        out[pos] = in[i];
    }
}
```

请回答：
1. 如果某开发者试图在上述 `if (i < N && in[i] > 0)` 分支内部直接调用依赖 `__syncthreads()` 的共享内存归约函数来合并原子加，为什么必然死锁？
2. 请使用 Cooperative Groups 的 `coalesced_threads()`（或 `binary_partition`）配合 `invoke_one_broadcast` 重构为 **Warp 聚合原子加（Warp-Aggregated Atomics）**，写出完整设备函数，并定量分析其 L2 原子事务数与有效吞吐量提升倍数。

---

**参考解答与深度推导**：

1. **死锁原因**：
   数据过滤条件 `in[i] > 0` 是数据相关的分支，几乎必然存在至少一个线程不满足条件，导致进入分支的线程集合 $A \subsetneq B$。`__syncthreads()` 对应的 `bar.sync 0` 等待整个 CTA 的全部 $|B|$ 个线程到达，未满足 `in[i] > 0` 的线程永远不会进入分支，因此必然永久死锁。

2. **Warp 聚合原子加重构（安全且零共享内存开销）**：
   先在分支内捕获当前活跃线程组 `cg::coalesced_group active = cg::coalesced_threads();`（或者更确定性地在分支外用 `cg::binary_partition(cg::tiled_partition<32>(block), predicate)` 划分，保证同一 Warp 内所有满足条件的通道 100% 聚合在同一组，不受 ITS 调度打散影响）。由组内唯一选出的 Leader 线程一次性申请 `active.num_threads()` 个连续槽位，再通过 `invoke_one_broadcast` 将起始偏移 `base_pos` 广播给组内所有线程：

```cpp
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// 模块化安全设备函数：显式接收协作组引用，不隐含任何整块同步假设
template <typename Group>
__device__ int group_aggregated_atomic_inc(const Group& g, int* global_cnt) {
    int group_size = g.num_threads();
    // 仅由 1 个线程代表全组执行一次全局原子加（组外通信合法！），并将返回值广播给组内全部成员
    int base_pos = cg::invoke_one_broadcast(g, [global_cnt, group_size]() {
        return atomicAdd(global_cnt, group_size);
    });
    // 每个线程按自身组内 rank 获得互不冲突的唯一写入槽位
    return base_pos + g.thread_rank();
}

__global__ void cg_filter_kernel(const int* in, int* out, int* global_cnt, int N) {
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool keep = (i < N) && (in[i] > 0);

    // 在收敛路径上执行 binary_partition：确保同一 Warp 中所有 keep==true 的线程 100% 合并（免疫 ITS 拆分）
    auto active_group = cg::binary_partition(warp, keep);

    if (keep) {
        int pos = group_aggregated_atomic_inc(active_group, global_cnt);
        out[pos] = in[i];
    }
}
```

3. **硬件事务数与性能定量分析**：
   - 设每个 Warp 内有 $k \in [1, 32]$ 个线程满足 `in[i] > 0`。
   - **传统实现**：同一 Warp 发起 $k$ 次发往同一缓存行（同一 `global_cnt` 地址）的全局原子加请求，L2 原子单元被迫将其串行化执行，消耗 $k$ 次 L2 Atomic 事务。
   - **CG 聚合实现**：`binary_partition` 仅需 1 条 `vote.ballot.sync` 指令，`invoke_one_broadcast` 仅发起 **1 次** `atomicAdd(global_cnt, k)` + 1 条 `shfl.sync` 广播。
   - 全局原子事务总数直接缩减为原来的 $\frac{1}{k}$；当过滤通过率较高（$k \to 32$）时，L2 原子争用压力降低高达 **$32\times$**，同时同一 Warp 写入 `out[base_pos + 0 .. k-1]` 的地址变为严格连续的合并写（Coalesced Store），进一步提升了全局内存写入带宽利用率！

{% enddetails %}

{% details 思考题 2：基于 SM 硬件资源推导 `cudaLaunchCooperativeKernel` 最大并发网格数与 `cudaErrorCooperativeLaunchTooLarge` 排查 %}

**题目背景**：
某开发者在 NVIDIA A100（Compute Capability 8.0）上部署一个采用 `grid.sync()` 的迭代线性求解器核函数。已知 A100 的单卡与单 SM 硬件规格如下：
- 流式多处理器总数：$N_{\text{SM}} = 108$
- 单 SM 最大并发线程块数：$B_{\text{hw\_max}} = 32$
- 单 SM 最大常驻线程数：$T_{\max/\text{SM}} = 2048$
- 单 SM 32 位寄存器总数：$R_{\text{SM}} = 65536$（Warp 寄存器分配粒度为 256 寄存器/Warp）
- 单 SM 配置的共享内存上限：$S_{\text{SM}} = 164\text{ KB} = 167{,}936\text{ B}$

编译 `--ptxas-options=-v` 报告该核函数的资源开销为：
- 每个线程块大小：$T_{\text{block}} = 256$ 线程（即 $8$ 个 Warp）
- 每线程使用寄存器：48 个 32-bit 寄存器
- 每个线程块使用静态 + 动态共享内存：$S_{\text{block}} = 36\text{ KB} = 36{,}864\text{ B}$

请逐步计算：
1. 四个硬件资源维度各自允许的单 SM 最大活跃块数分别是多少？真正的瓶颈资源是哪一项？
2. `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 返回的 $B_{\text{active/SM}}$ 与全卡最大协作启动网格数 $G_{\max}$ 分别是多少？
3. 如果输入矩阵包含 $M = 1{,}000{,}000$ 行，开发者直接设置 `gridDim = ceil(1000000 / 256) = 3907` 并调用 `cudaLaunchCooperativeKernel`，会发生什么现象？应该如何修改核函数与启动逻辑？

---

**参考解答与逐步推导**：

1. **四维 SM 资源瓶颈逐项计算**：
   - **槽位上限**：
     $$B_{\text{slot}} = B_{\text{hw\_max}} = 32$$
   - **线程数上限**：
     $$B_{\text{thread}} = \left\lfloor \frac{T_{\max/\text{SM}}}{T_{\text{block}}} \right\rfloor = \left\lfloor \frac{2048}{256} \right\rfloor = 8$$
   - **寄存器上限**：
     每个 Warp 含 32 线程，需要 $32 \times 48 = 1536$ 个寄存器（恰好是 256 分配粒度的 6 倍，无需向上取整）。
     单 Block 含 8 个 Warp，共需寄存器：
     $$R_{\text{block}} = 8 \times 1536 = 12{,}288\text{ regs}$$
     因此寄存器维度允许的并发块数为：
     $$B_{\text{reg}} = \left\lfloor \frac{65536}{12288} \right\rfloor = \lfloor 5.333 \rfloor = 5$$
   - **共享内存上限**：
     $$B_{\text{smem}} = \left\lfloor \frac{167{,}936}{36{,}864} \right\rfloor = \lfloor 4.555 \rfloor = 4$$

2. **精确驻留上限与最大协作网格数**：
   取四者最小值：
   $$B_{\text{active/SM}} = \min(32,\ 8,\ 5,\ 4) = 4$$
   **真正的性能/驻留瓶颈是共享内存（$36\text{ KB/block}$）**。
   整张 A100 同时能够驻留的最大线程块总数为：
   $$G_{\max} = N_{\text{SM}} \times B_{\text{active/SM}} = 108 \times 4 = 432\text{ blocks}$$

3. **错误诊断与工程修复方案**：
   - **现象诊断**：请求启动的 `gridDim = 3907` 远超硬件最大并发驻留容量 $G_{\max} = 432$。由于 `cudaLaunchCooperativeKernel` 具备**原子驻留检查**语义，CUDA 运行时不会将其投入执行（从而避免了硬件死锁），而是直接拒绝启动并返回错误码 **`cudaErrorCooperativeLaunchTooLarge`**。
   - **工程修复方案（Persistent / Grid-Stride Pattern）**：
     1. Host 端通过 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 动态查询 $B_{\text{active/SM}} = 4$，将启动维度严格钳位（Clamp）到 `gridDim = min(3907, 108 * 4) = 432`。
     2. Device 端在每次 `grid.sync()` 之前的计算阶段改写为 **Grid-Stride Loop**（步长 `stride = grid.num_threads() = 432 * 256 = 110,592`），使 432 个常驻 CTA 在单次核函数生命周期内以循环波次覆盖全部 $1{,}000{,}000$ 行数据，并在各迭代步之间直接通过 `grid.sync()` 完成超低延迟的全卡同步。
     3. 若希望进一步提升 SM 占用率（当前 $4 \times 256 = 1024$ 线程/SM，Occupancy 仅 $50\%$），可将共享内存从 $36\text{ KB}$ 优化压缩至 $\le 32\text{ KB}$（$164 / 32 = 5$），使 $B_{\text{active/SM}}$ 提升至 $5$（此时由寄存器维度 $B_{\text{reg}} = 5$ 接管瓶颈），并发能力提高 $25\%$。

{% enddetails %}
