第 2.3 节是从“能跑通 CUDA 代码”跨越到“能写出逼近硬件 Roofline 峰值的 SIMT 核函数”的核心分水岭。在 CPU 上，开发者通常只需关注指令级并行与缓存局部性；但在 GPU 上，一条看似无害的数组下标顺序、一个多出来的分支判断、或者每线程多占用的 4 个寄存器，都可能让有效算力与显存带宽瞬间腰斩甚至跌至 $1/8$。

本精学指南将把官方第 2.3 节的所有核心机制拆解为可量化、可推导的硬件模型：**SIMT Warp 执行与独立线程调度（ITS）**、**32B/128B 全局内存合并数学模型**、**32-Bank 共享内存冲突定理（$\gcd(s,32)$ 与 `+1` Padding / XOR Swizzling）**、**Grid-Stride Loop 波尾量化消除**，以及**SM 占用率四重硬件约束**，并配齐全部 8 张官方架构图示、SM 硬件数据通路 ASCII 图解、交互式占用率模拟器与 3 道工程级推导自测题。

## 1. 全栈视角：SIMT 核函数面临的四大硬件瓶颈

在 GPU 上启动一个核函数后，线程层次结构（Grid → Thread Block → Warp → Thread）会按固定路径映射到流式多处理器（SM）的物理单元。编写高性能核函数，本质上是在同时避开以下四道硬件瓶颈：

| 层次与瓶颈 | 核心硬件机制 | 典型退化症状 | 本节核心解法 |
| --- | --- | --- | --- |
| **执行层：Warp 分歧** | 32 线程构成 1 个 Warp 共享指令发射 | 分支两侧串行回放，ALU 利用率跌至 $1/32$ | 按 Warp 边界对齐条件判断、消除热路径非均匀分支、理解 ITS 与 `__syncwarp` |
| **访存层：全局内存非合并** | L1/L2/DRAM 按 **32 字节 Sector** 传输 | 1 条 4B 加载触发 32 次事务，总线利用率仅 $12.5\%$ | 让 `threadIdx.x` 绑定步长为 1 的连续地址；转置等场景用 Shared Memory 中转 |
| **片上层：Shared Memory 冲突** | 32 个独立 4 字节 Bank，每周期各吐 32 bit | 同 Warp 多线程撞入同 Bank 不同字，串行化高达 32 倍 | 利用 $\gcd(s,32)=1$ 定理：采用 `+1` 列填充或 XOR Swizzling |
| **调度层：低占用率与波尾效应** | SM 存在 Blocks/Threads/Regs/Smem 四重上限 | 活跃 Warp 不足无法隐藏访存延迟，或最后一波 SM 大量空转 | 平衡块大小/寄存器/共享内存；采用 Grid-Stride Loop 消除波尾量化 |

## 2. 线程线性化、Warp 分歧与独立线程调度（ITS）

### 2.1 多维线程块到 Warp 的精确线性化映射

官方指出多维网格与多维线程块仅提供索引便利，不直接影响性能，但**线程线性化顺序直接决定哪些线程被打包进同一个 Warp**。对于维度为 `(blockDim.x, blockDim.y, blockDim.z)` 的线程块，任意线程 `(threadIdx.x, threadIdx.y, threadIdx.z)` 的线性 ID 与所属 Warp 编号严格遵循 `x` 最快、`y` 次之、`z` 最慢的规则：

$$\text{tid}_{\text{linear}} = \text{threadIdx.x} + \text{blockDim.x} \cdot \left(\text{threadIdx.y} + \text{blockDim.y} \cdot \text{threadIdx.z}\right)$$

$$\text{warpId} = \left\lfloor \frac{\text{tid}_{\text{linear}}}{32} \right\rfloor, \qquad \text{laneId} = \text{tid}_{\text{linear}} \bmod 32$$

这一公式是所有合并访存与 Bank Conflict 分析的数学基点：在二维线程块（如 $32 \times 32$）中，同一个 Warp 内的 32 个线程拥有**完全相同的 `threadIdx.y`**，仅 `threadIdx.x` 从 $0$ 连续递增到 $31$。

![图 11：由二维网格与线程块组成的 CUDA 线程层次结构示意图](/assets/images/grid-of-thread-blocks.png)

*图 11 硬件解读：Grid 中的每个 Thread Block 会被原子性地派发到单个 SM 上并常驻至执行结束；块内线程按 $\text{tid}_{\text{linear}}$ 每 32 个切分为 1 个 Warp 交给 SM 内的 Warp Scheduler 调度。*

### 2.2 Warp 分歧开销与独立线程调度（ITS）演进

当同一 Warp 内的 32 个线程遇到数据相关的条件分支 `if (cond) { A } else { B }` 时：

- **无分歧情形**：全 Warp 32 个线程的 `cond` 全部为真或全部为假，Warp 仅执行一条路径，耗时 $c_A$ 或 $c_B$。
- **发生分歧情形**：若 Warp 内有 $n_A$ 个线程走路径 $A$（耗时 $c_A$ 周期）、$n_B = 32 - n_A$ 个线程走路径 $B$（耗时 $c_B$ 周期），SIMT 流水线必须**掩码禁用另一侧线程并串行回放两条路径**。总耗时为 $c_A + c_B$（而非 $\max(c_A, c_B)$），该分支区间的有效 SIMT 计算利用率为：

$$\eta_{\text{SIMT}} = \frac{n_A c_A + n_B c_B}{32 \cdot (c_A + c_B)}$$

当 $c_A = c_B$ 且 $n_A = n_B = 16$ 时，有效吞吐立即腰斩至 $50\%$；若出现 32 路 `switch` 分歧，利用率跌至 $1/32 = 3.125\%$。

<div class="callout" markdown="1">
**架构演进要点：Pre-Volta 共享 PC vs Volta+ 独立线程调度（ITS）**

- **Pascal（`sm_6x`）及更早架构**：整个 Warp 仅维护**一个共享程序计数器（PC）**和一个硬件重汇聚栈（Reconvergence Stack）。分支内的线程强制按栈顺序串行执行，直到硬件插入的汇合点才重新合流；因此早年代码常隐式假设“同 Warp 线程天然锁步同步（Implicit Warp-Synchronous）”。
- **Volta（`sm_70`）及之后的现代架构（含 Ampere/Hopper/Blackwell）**：引入了**独立线程调度（Independent Thread Scheduling, ITS）**，硬件为每个线程维护独立的 PC 与调用栈，调度器可以在细粒度上交错执行分歧分支并机会性重汇聚（Opportunistic Reconvergence）。
- **工程后果**：ITS 使得同 Warp 内细粒度锁/自旋等待不再死锁，但也**彻底废除了隐式 Warp 锁步假设**！同 Warp 线程间若通过 Shared Memory 交换数据或执行 Warp 级原语，必须显式调用 `__syncwarp(mask)` 或带显式掩码的 `*_sync` 原语（如 `__shfl_down_sync`）。
</div>

### 2.3 `__syncthreads()` 的硬件语义与死锁陷阱

`__syncthreads()` 既是**执行栅栏（Execution Barrier）**也是**块级内存栅栏（Block-scope Memory Fence）**：它强制块内所有 Warp 在到达栅栏前对 Shared Memory 和 Global Memory 发起的写操作对块内所有其他线程可见。

**致命工程陷阱：条件分支中的 `__syncthreads()`**。只有当分支条件对**整个线程块的所有线程都一致**（Block-uniform predicate）时，才允许在 `if` 内调用 `__syncthreads()`。如果线程块内只有部分线程进入分支并执行 `__syncthreads()`（例如越界检查 `if (myRow < m && myCol < m) { ... __syncthreads(); }` 当 `m` 不是 32 的倍数时），越界线程直接跳过栅栏，而合法线程在硬件栅栏处无限等待——直接引发 GPU 永久死锁（Hang）。请回头对照官方 `smem_transpose` 代码：官方特意把 `if (myRow < m && myCol < m)` 拆成两段，并将 `__syncthreads()` 放在两个 `if` 之外，正是为了杜绝边界块死锁！

## 3. SM 硬件微架构与六层内存空间全景

理解 GPU 内存性能，必须把表 1 中的逻辑内存空间还原到真实的 SM 物理硅片拓扑上。下面给出计算能力 9.0 / 10.0 级（Hopper / Blackwell）SM 的核心存储与调度数据通路图：

```text
+================================================================================+
|                   Streaming Multiprocessor (SM, e.g., sm_90 / sm_100)          |
|  +-----------------------+  +-----------------------+  +--------------------+  |
|  | Warp Scheduler 0..3   |  | Register File (64K x  |  | Execution Units    |  |
|  | (4 Sub-partitions,    |->| 32-bit = 256 KB/SM)   |->| FP32 / INT32 /     |  |
|  |  max 64 Active Warps) |  | Thread-local, 0-cycle |  | Tensor Core / SFU  |  |
|  +-----------------------+  +-----------------------+  +--------------------+  |
|                                        |                                       |
|                                        v  LD/ST Units (32 lanes / warp)        |
|  +--------------------------------------------------------------------------+  |
|  |          Unified On-Chip Data Cache (e.g., 256 KB on sm_90/sm_100)       |  |
|  |  +------------------------------------+  +----------------------------+  |  |
|  |  | Shared Memory (User Scratchpad)    |  | L1 Data Cache (HW-managed) |  |  |
|  |  | 32 Independent Banks (4B / cycle)  |  | 128B Line = 4 x 32B Sector |  |  |
|  |  | [B0][B1][B2] ... [B30][B31]        |  | (Cache Coalescing Buffer)  |  |  |
|  |  +------------------------------------+  +----------------------------+  |  |
|  +------------------|--------------------------------------|----------------+  |
+=====================|======================================|===================+
                      | SM-to-SM Network                     | 32B Sector Txns
                      v (Compute Capability 9.0+)            v
    +-------------------------------------+    +-------------------------------+
    | Distributed Shared Memory (DSM)     |    | Shared L2 Cache (Device-wide) |
    | Remote Block Smem in Same Cluster   |    | (e.g., 50~100+ MB, Atomic ALU)|
    +-------------------------------------+    +---------------|---------------+
                                                               |
                                                               v 32B Memory Channels
                                               +-------------------------------+
                                               | Device DRAM / HBM             |
                                               | - Global Memory (Grid scope)  |
                                               | - Local Memory (Thread scope, |
                                               |   32-bit interleaved layout!) |
                                               | - Constant Memory (64 KB +    |
                                               |   per-SM Constant Cache)      |
                                               +-------------------------------+
```

结合上述物理拓扑，可以一次性打通官方第 2.3.3 节所有容易混淆的底层细节：

1. **寄存器（Register）与局部内存（Local Memory）的本质区分**：
   - 寄存器位于 SM 片上（每 SM 65,536 个 32 位寄存器 = 256 KB），单周期访问；但不能动态寻址。
   - **局部内存不在片上，而是在设备 DRAM（Global Memory）中**！当数组使用运行期动态下标（如 `float buf[8]; buf[i]`）、结构体过大或 `-maxrregcount` 引发溢出时，NVCC 会将其落入局部内存（会经过 L1/L2 缓存）。
   - **为什么局部内存容易合并？** 编译器将局部内存按 **32-bit 步长跨线程交错排布**：线程 $t$ 的 `buf[k]` 与线程 $t+1$ 的 `buf[k]` 在物理地址上紧邻（仅差 4 字节），因此只要同 Warp 线程访问相同偏移 `k`，就会自动合并成 4 个 32B 事务。
2. **动态共享内存的单符号与对齐约束**：
   - 一个核函数内所有 `extern __shared__` 声明共享**同一块基地址**。多数组切分时必须按目标类型自然对齐（例如 `float`/`int` 需 4 字节对齐，`double` 需 8 字节对齐，`float4` 需 16 字节对齐）。官方反例 `&array0[127]`（`short` 类型）偏移为 $127 \times 2 = 254$ 字节，不能被 4 整除，解引用为 `float*` 会直接触发未对齐地址错误（Misaligned Address Trap）。
   - 最佳实践是按**对齐要求从大到小**依次排布数组（如 `double` → `float`/`int` → `short` → `char`），天然杜绝中间填充空洞与对齐故障。
3. **分布式共享内存（DSM，Compute Capability 9.0+）的三级私有化直方图架构**：
   - 在 `clusterHist_kernel` 中，当直方图桶数 `nbins` 超过单块 Shared Memory 容量（例如 `sm_90`/`sm_100` 上单块上限 228 KB，默认 48 KB 需用 `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` 显式 Opt-in）时，利用 Thread Block Cluster 把 `nbins` 均分给 `cluster_size` 个块。
   - 任意线程通过 `cluster.map_shared_rank(smem, dst_block_rank)` 获取簇内远程块共享内存地址，直接经由 SM-to-SM 专用高速互联执行 `atomicAdd`，避免了全局内存级联竞争。
   - **两次 `cluster.sync()` 缺一不可**：第一次保证簇内所有线程块都已完成启动且 `smem` 清零完毕（否则远程写会打到未初始化内存或被后续清零覆盖）；第二次保证所有远程原子写彻底排空后才允许任意块退出（否则提前退出的块会销毁其 Shared Memory 映射，引发未定义行为）。

## 4. 32B/128B 全局内存合并（Sector Coalescing）数学推导

### 4.1 Sector 事务计数模型与总线利用率

现代 NVIDIA GPU 的 L1 缓存行（Cache Line）为 **128 字节**，由 **4 个 32 字节的 Sector（扇区）** 组成；L1/L2 与 HBM 之间的最小传输事务粒度正是 **32 字节 Sector**。

设一个 Warp 内的 32 个线程 $t \in \{0, 1, \dots, 31\}$ 同时发起一次字长为 $w$ 字节（如 `float` 为 $w=4$）的全局内存加载，线程 $t$ 访问的字节地址为 $a_t$。该字节所在的 32 字节 Sector 编号为 $\lfloor a_t / 32 \rfloor$。硬件内存合并单元（Coalescing Unit）会对 32 个线程请求的 Sector 编号去重，实际发起的 32B 事务数为：

$$N_{\text{sectors}} = \left| \left\{ \left\lfloor \frac{a_t}{32} \right\rfloor \;\middle|\; t \in \{0, 1, \dots, 31\} \right\} \right|$$

由此可直接推导出该条访存指令的**有效总线带宽利用率**：

$$\eta_{\text{bus}} = \frac{\text{Warp 实际使用的有效字节数}}{\text{总线实际传输的字节数}} = \frac{32 \cdot w}{32 \cdot N_{\text{sectors}}} = \frac{w}{N_{\text{sectors}}}$$

代入典型访问模式，公式立即精准复现官方图 12 与图 13 的量化结论：

- **模式 A：连续对齐访问（`a_t = base + 4t`，`base % 32 == 0`）**
  32 个 `float` 占据连续的 128 字节，精确覆盖 4 个 Sector（恰好 1 条 128B L1 Cache Line）：
  $$N_{\text{sectors}} = 4 \implies \eta_{\text{bus}} = \frac{4}{4} = 100\%$$
  即便 Warp 内 32 个线程以任意**置换顺序**访问这 128 字节（例如逆序或随机打乱），去重后的 Sector 集合依然只有 4 个，利用率仍为 $100\%$！

![图 12：Warp 内 32 个线程请求连续 4 字节字并合并为 4 个 32 字节内存事务的完美合并访问示意图](/assets/images/perfect_coalescing_32byte_segments.png)

*图 12 硬件解读：每 8 个连续线程的 4B 请求恰好填满一个 32B Sector，整个 Warp 仅触发 4 次 32B 事务，无任何多余字节搬运。*

- **模式 B：非对齐偏移访问（`a_t = base + 4 + 4t`，`base % 32 == 0`）**
  起始地址右移 4 字节，原本的 4 个 Sector 被迫向右多跨越 1 个 Sector：$N_{\text{sectors}} = 5 \implies \eta_{\text{bus}} = 4/5 = 80\%$。若开启 L1 缓存，相邻 Warp 会复用多取出的 28 字节；但在绕过 L1 或写回场景下会产生 $25\%$ 额外扇区流量。这也是 `cudaMalloc` 保证 256 字节对齐的根本原因。
- **模式 C：大跨步访问（`a_t = base + 4 \cdot S \cdot t`，其中 $S \ge 8$）**
  相邻线程的地址间距 $4S \ge 32$ 字节，每个线程必然落入**互不相同的 32B Sector**：
  $$N_{\text{sectors}} = 32 \implies \eta_{\text{bus}} = \frac{4}{32} = 12.5\%$$
  为了取回 128 字节有效数据，显存总线被迫搬运了 $32 \times 32 = 1024$ 字节——**整整 8 倍带宽被白白浪费**！

![图 13：Warp 内线程跨步访问导致每个线程触发独立 32 字节事务的非合并访问示意图](/assets/images/no_coalescing_32byte_segments.png)

*图 13 硬件解读：当步长达到或超过 32 字节时，每次 32B 事务中仅有 4B 被对应线程消费，其余 28B 沦为无效填充流量。*

### 4.2 矩阵转置中的合并访存演进与代码细节剖析

在异地矩阵转置 $C = A^T$ 中，按 $32 \times 32$ 线程块切分矩阵：

![图 14：基于全局内存的二维分块矩阵转置示意图，展示 32x32 线程块在输入与输出矩阵中的分块映射](/assets/images/global_transpose.png)

*图 14 硬件解读：朴素实现 `cuda_transpose` 中，读取 `a[row * m + col]` 时 `threadIdx.x` 位于连续列维度（$S=1$，$N_{\text{sectors}}=4$，100% 合并）；但写入 `c[col * m + row]` 时 `threadIdx.x` 跳变到行维度（$S=m$），只要 $m \ge 8$，写入即退化为 $N_{\text{sectors}}=32$ 的最坏 12.5% 利用率。*

引入 Shared Memory 中转（`smem_transpose`）的本质，是**把全局内存的跨步写拆解为“片上转置 + 全局连续写”**：
1. **阶段 1（合并读全局）**：线程块以 `threadIdx.x` 为连续下标，将输入 Tile 合并读入 `smemArray`；
2. **阶段 2（块内同步）**：`__syncthreads()` 确保整个 $32 \times 32$ Tile 已完全落入片上 Shared Memory；
3. **阶段 3（片上换维 + 合并写全局）**：互换 Tile 坐标 `(tileRow, tileCol)`，同时**保持 `threadIdx.x` 依然作为输出矩阵 `c` 的连续（步长 1）下标**，仅在读取 `smemArray` 时互换 `(threadIdx.x, threadIdx.y)`。于是读 `a` 和写 `c` 双方均达到 4 次 32B 事务、100% 合并！

<div class="callout" markdown="1">
**源码级排雷笔记：官方 C++ `smem_transpose` 的列主序宏差异**

细心的读者对比官方第 2.3.4.1.1 节与第 2.3.4.2.1 节 C++ 代码时会发现：
- 在 `cuda_transpose` 中，`INDX(row, col, ld)` 定义为**行主序** `((row) * (ld) + (col))`；
- 在 `smem_transpose` 完整 C++ 代码块中，`INDX(row, col, ld)` 定义为**列主序** `((col) * (ld) + (row))`，因此它把 `tileX + threadIdx.x` 放在了 `INDX` 的**第一参数**位置（列主序下第一参数步长为 1）；而随后的文字说明和 Python Numba 版本则统一采用**行主序**，把 `threadIdx.x` 放在**第二参数 / 最后一维**。
无论行主序还是列主序，底层硬件铁律只有一个：**必须让变化最快的 `threadIdx.x` 绑定到一维线性内存步长为 1 的那个索引维度上！**
</div>

## 5. 32-Bank 共享内存冲突定理（$\gcd(s,32)$ 与 `+1` Padding 证明）

虽然 `smem_transpose` 彻底解决了全局内存非合并写，却把跨步访存矛盾转移到了片上 Shared Memory。下面用初等数论给出 Shared Memory 存储体冲突的完整精确公式。

### 5.1 存储体映射与 $\gcd(s, 32)$ 冲突阶数定理

在标准 32 位（4 字节）Bank 模式下，Shared Memory 被划分为 $B = 32$ 个独立 Bank，第 $A$ 个 32 位字（字节偏移 $4A$）映射到存储体：

$$\text{bank}(A) = A \bmod 32$$

假设同一 Warp 内的 32 个线程 $t \in \{0, 1, \dots, 31\}$ 以固定字步长 $s$ 访问共享内存地址 $A_t = A_0 + s \cdot t$：

- **特例 $s = 0$（全广播）**：所有 32 个线程访问**完全相同的字地址 $A_0$**。硬件触发读广播（Broadcast），1 个周期完成，**无冲突（1-way）**。
- **一般情况 $s \ge 1$**：两个不同线程 $t_1, t_2 \in \{0, \dots, 31\}$ 落入同一个 Bank 的充要条件是：

$$A_0 + s t_1 \equiv A_0 + s t_2 \pmod{32} \iff s(t_1 - t_2) \equiv 0 \pmod{32}$$

令 $d = \gcd(s, 32)$，将同余式两边及模数同时除以 $d$（此时 $s/d$ 与 $32/d$ 互质）：

$$t_1 - t_2 \equiv 0 \pmod{\frac{32}{d}}$$

由于 $t \in \{0, 1, \dots, 31\}$ 恰好覆盖模 32 的完整剩余系，上述同余类把 32 个线程均匀划分为 $32 / d$ 个互不相同的 Bank，**每个被命中的 Bank 恰好由 $d = \gcd(s, 32)$ 个不同线程访问（且因 $s \ge 1$，访问的字地址各不相同）**。由此得到核心工程定理：

$$\text{Bank Conflict 路数（串行周期倍率）} = \begin{cases} 1 \text{（硬件广播，无冲突）}, & s = 0 \\ \gcd(s, 32), & s \ge 1 \end{cases}$$

**推论**：步长 $s$ 的线性访存**完全无存储体冲突**的充要条件是 $s$ 为**奇数**（因为 32 仅含素因子 2，$\gcd(s, 32) = 1 \iff 2 \nmid s$）！

立刻用该定理验证官方图 15 与图 16 的全部案例：

| 访问模式 | 步长 $s$（32-bit 字） | $\gcd(s, 32)$ | 实际冲突路数 | 硬件机制 |
| --- | --- | --- | --- | --- |
| 图 15 左（连续行访存） | $s = 1$ | $\gcd(1, 32) = 1$ | **无冲突（1-way）** | 32 线程 1 对 1 命中 32 个 Bank |
| 图 15 中（步长 2） | $s = 2$ | $\gcd(2, 32) = 2$ | **2 路冲突** | 仅命中偶数/奇数 16 个 Bank，每个 Bank 串行 2 次 |
| 图 15 右（步长 3） | $s = 3$ | $\gcd(3, 32) = 1$ | **无冲突（1-way）** | 3 与 32 互质，满射置换覆盖全部 32 个 Bank |
| 图 16 左（随机置换） | 非线性双射 | — | **无冲突（1-way）** | 任意一对一映射到 32 个 Bank 均无冲突 |
| 图 16 中 / 右（同字多播/广播） | 多线程同字 | — | **无冲突（1-way）** | 同一字地址触发硬件多播/广播（写冲突则未定义单线程胜出） |

![图 15：32 位存储体模式下跨步访问共享内存的示例（步长 1 无冲突、步长 2 为 2 路冲突、步长 3 无冲突）](/assets/images/examples-of-strided-shared-memory-accesses.png)

*图 15 硬件解读：步长为 3 之所以能 0 冲突，正是因为 $\gcd(3, 32)=1$；只要步长是 2 的幂次倍数，冲突路数就会成倍放大。*

![图 16：不规则共享内存访问示例（随机置换无冲突、多播同一字无冲突、全广播无冲突）](/assets/images/examples-of-irregular-shared-memory-accesses.png)

*图 16 硬件解读：Shared Memory 冲突判定看的是“同 Bank 内有多少个**不同字地址**”，而非箭头总数——只要指向同一红色方框（同一字），硬件均通过广播单周期满足。*

### 5.2 为什么 `+1` Padding 能彻底消除矩阵转置的 32 路冲突？

在 `smem_transpose` 中，声明 `__shared__ float smemArray[32][32]` 时，元素 `smemArray[r][c]` 的一维字偏移为 $32r + c$：

- **写共享内存 `smemArray[threadIdx.x][threadIdx.y]`**：同 Warp 内 `threadIdx.y` 固定、`threadIdx.x` 为 $0..31$，地址步长 $s = 32$，于是冲突路数 $\gcd(32, 32) = 32$（**32 路冲突**，所有 32 个线程全挤进同一个 Bank，吞吐跌至 $1/32$！）。
- **读共享内存 `smemArray[threadIdx.y][threadIdx.x]`**：地址步长 $s = 1$，$\gcd(1, 32) = 1$（无冲突）。

![图 17：32x32 共享内存数组中的存储体分布，对比沿列访问（32 路冲突）与沿行访问（无冲突）](/assets/images/bank-conflicts-shared-mem.png)

*图 17 硬件解读：左图中 Warp 0（标注 0）沿列方向访问的全部 32 个格子颜色完全相同，代表它们全部落在 Bank 0，被迫串行 32 周期完成。*

当我们将声明改为 `__shared__ float smemArray[32][33]`（即在列维增加 `+1` Padding）后，元素 `smemArray[r][c]` 的字偏移变为 $33r + c$：

- **沿列访问（写）**：步长从 $s = 32$ 变为 $s = 33$，此时 $\gcd(33, 32) = 1$ —— 第 $t$ 个线程落入 Bank $(t \cdot 33 + c) \bmod 32 = (t + c) \bmod 32$，恰好是一次循环移位双射，**32 路冲突瞬间归零**！
- **沿行访问（读）**：步长仍为 $s = 1$，$\gcd(1, 32) = 1$，继续保持无冲突！

![图 18：32x33 填充后共享内存数组中的存储体分布，沿列访问与沿行访问均完全无存储体冲突](/assets/images/no-bank-conflicts-shared-mem.png)

*图 18 硬件解读：仅多付出 $32 \times 4 = 128$ 字节（约 $3.1\%$）的片上存储空间，每行起始 Bank 顺延移位 1 格，使沿行与沿列访问的颜色（Bank 编号）全部互不重复。*

<div class="callout" markdown="1">
**进阶工程提示：何时 `+1` Padding 会失效？引出 XOR Swizzling**

在现代 Tensor Core / FlashAttention / CUTLASS 核函数中，为了提高指令发射效率，往往使用 128-bit 向量化指令（`float4` / `ld.shared.v4.f32` / `cp.async`）加载共享内存，要求每行起始地址 **16 字节对齐**。此时对 `float[32][32]` 加 `+1` Padding 会导致奇数行地址偏移 $33 \times 4 = 132$ 字节（不满足 16 字节对齐，无法使用 `float4`）。工业界通用解法是保持逻辑宽度为 2 的幂次，采用**无额外空间开销的 XOR Swizzling**：将物理列索引映射为 `c_phys = c ^ r`，既保持 16 字节对齐，又保证按行和按列访问均为 32-Bank 双射无冲突！
</div>

## 6. Grid-Stride Loop 模式：消除波尾量化与实现寄存器复用

细看官方第 2.3.3.8 节 `clusterHist_kernel` 中的主循环：

```cpp
for (int i = tid; i < array_size; i += blockDim.x * gridDim.x)
{
    ...
}
```

这种写法的标准工程名称是 **Grid-Stride Loop（网格步长循环）**，它与 `vecAdd` 中“一个线程只算一个元素（Monolithic Kernel）”的写法相比，在生产级 GPU 算子中具有四大压倒性优势：

1. **彻底解耦问题规模 $N$ 与网格尺寸 `gridDim`**：即便 $N$ 超过最大网格限制或动态变化，核函数依然无需重编译或拆分启动；且在跨步迭代中，每次循环的相邻线程 `tid` 与 `tid + 1` 访问的地址依然紧邻（步长 1），**完美保留全局内存合并**。
2. **消除波尾量化（Wave Quantization / Tail Effect）**：
   设 GPU 有 $N_{\text{SM}}$ 个 SM，每个 SM 依据资源约束最多并发驻留 $B_{\text{SM}}$ 个线程块，则整张 GPU 的**单波满载容量（One Wave）**为 $W = N_{\text{SM}} \cdot B_{\text{SM}}$ 个线程块。若采用单元素启动导致总块数 $N_{\text{blocks}} = k W + r$（例如 $W = 256$ 而 $N_{\text{blocks}} = 260$），GPU 需要跑满 2 波，第二波仅有 4 个 SM 干活、其余 SM 全部空转！整卡波次利用率为：

   $$\eta_{\text{wave}} = \frac{N_{\text{blocks}}}{\lceil N_{\text{blocks}} / W \rceil \cdot W}$$

   上例中 $\eta_{\text{wave}} = 260 / 512 \approx 50.8\%$，近一半算力因“波尾”直接蒸发。而使用 Grid-Stride Loop 时，只需将 `gridDim.x` 精确设为单波容量 $W$ 的小整数倍（如 $k \cdot N_{\text{SM}} \cdot B_{\text{SM}}$），即可确保每波 $100\%$ 满载且各 SM 工作量完全均衡。
3. **摊薄块级初始化与共享内存搬运开销**：如 `clusterHist_kernel` 中对 `smem` 清零与 `cluster.sync()` 以及末尾的全局原子写回，整个网格只需支付固定次数，而不随 `array_size` 线性膨胀。
4. **开启寄存器级复用与原子竞争削减**：在归约（Reduction）或矩阵乘算子中，每个线程可在 Grid-Stride Loop 内部先把成百上千个元素累加到**私有寄存器** `float acc = 0.0f` 中，出循环后再做一次块内共享内存归约和 1 次 `cuda::atomic_ref::fetch_add`——相比“每元素一次全局原子加”，可将全局原子冲突降低 $10^4$ 倍以上！

## 7. SM 占用率（Occupancy）四重硬件约束与交互模拟

官方第 2.3.7 节介绍了通过 `cudaGetDeviceProperties` 与 `cuda::arch_traits` 查询 SM 资源上限并手算占用率的方法。下面给出完整的四重硬件约束闭式方程。

设目标 SM 硬件上限为：最大驻留块数 $B_{\max}$、最大驻留线程数 $T_{\max}$（即最大活跃 Warp 数 $W_{\max} = T_{\max} / 32$）、每 SM 32 位寄存器总数 $R_{\max}$、每 SM 可用共享内存字节数 $S_{\max}$。给定单个线程块的配置：每块线程数 $T_{\text{blk}}$（对应 $W_{\text{blk}} = \lceil T_{\text{blk}} / 32 \rceil$ 个 Warp）、每线程寄存器数 $r$、每块共享内存字节数 $S_{\text{blk}}$：

- **寄存器粒度分配约束**：硬件并非按单线程精确切分寄存器，而是按 **Warp（及架构指定的对齐粒度，通常向上对齐到每 Warp 256 个 32 位寄存器）** 分配：
  $$R_{\text{warp}} = \left\lceil \frac{32 \cdot r}{256} \right\rceil \times 256, \qquad R_{\text{blk}} = W_{\text{blk}} \cdot R_{\text{warp}}$$
- **每 SM 实际可驻留线程块数（四重木桶短板）**：

$$B_{\text{SM}} = \min\!\left( B_{\max},\; \left\lfloor \frac{T_{\max}}{T_{\text{blk}}} \right\rfloor,\; \left\lfloor \frac{R_{\max}}{R_{\text{blk}}} \right\rfloor,\; \left\lfloor \frac{S_{\max}}{S_{\text{blk}}} \right\rfloor \right)$$

（当 $S_{\text{blk}} = 0$ 时共享内存项视为 $+\infty$。）

- **理论占用率（Theoretical Occupancy）**：

$$\text{Occupancy} = \frac{B_{\text{SM}} \cdot W_{\text{blk}}}{W_{\max}}$$

你可以直接使用下方的交互式硬件约束模拟器，实时拖动每块线程数、每线程寄存器数与每块共享内存大小，观察 Ampere A100、Hopper H100 与 Blackwell B200 上哪一项资源成为木桶短板，以及寄存器分配粒度导致的“悬崖式（Cliff）”占用率跳变：

<div data-widget="cuda-occupancy-calc"></div>

<div class="callout" markdown="1">
**架构师深度洞见：100% 占用率永远是最快的吗？**

不一定！根据**利特尔法则（Little's Law）**，隐藏访存或计算延迟所需的并发在途操作数为：

$$\text{所需并发度} = \text{流水线延迟（Cycles）} \times \text{目标吞吐（Ops/Cycle）}$$

占用率提供的只是**线程级并行（TLP）**；如果单个线程通过循环展开（Unrolling）和寄存器分块拥有极高的**指令级并行（ILP）**（例如 GEMM 核函数每线程使用 128～255 个寄存器做寄存器级外积累加），即使占用率只有 $25\% \sim 50\%$，也足以填满 Tensor Core 与 HBM 延迟。此时盲目使用 `--maxrregcount` 强压寄存器以追求 100% 占用率，反而会引发大规模**寄存器溢出（Register Spilling）**到局部内存（DRAM），导致实际性能大幅倒退。正确的调优策略始终是结合 Nsight Compute 查看 Warp Stall Reasons（如 `Long Scoreboard` vs `Math Pipe Throttle`）与 Local Memory Spilling 流量后再做权衡。
</div>

## 8. 深度推导与工程自测题

{% details 自测题 1：AoS 与 SoA 内存布局下的 32B 全局内存 Sector 利用率精确计算 %}
**题目**：某物理仿真核函数需要读取三维坐标点数组中的全部 `x` 分量。现有两种全局内存存储布局（均按 256 字节对齐）：
1. **结构体数组（AoS）**：`struct Vec3 { float x, y, z; }; Vec3* pts;`（每元素 12 字节），线程 $t$ 读取 `pts[t].x`；
2. **数组结构体（SoA）**：`struct Vec3SoA { float *x, *y, *z; };`，线程 $t$ 读取 `pts.x[t]`。

请精确计算单个 Warp（32 线程）执行一次加载指令时，两种布局分别触发多少次 **32 字节 Sector 事务**，以及各自的总线有效带宽利用率 $\eta_{\text{bus}}$。

**完整推导与答案**：

1. **SoA 布局**：
   - 线程 $t \in \{0, \dots, 31\}$ 访问字节地址 $a_t = 4t$（假设基址模 32 为 0），覆盖字节区间 $[0, 127]$。
   - Sector 编号集合为 $\{\lfloor 4t / 32 \rfloor\} = \{0, 1, 2, 3\}$，共 $N_{\text{sectors}} = 4$。
   - 有效带宽利用率：
     $$\eta_{\text{SoA}} = \frac{32 \times 4}{32 \times 4} = 100\%$$

2. **AoS 布局**：
   - 线程 $t \in \{0, \dots, 31\}$ 访问 `pts[t].x`，字节地址为 $a_t = 12t$，跨度覆盖 $[0, 372]$（最后一个 `float` 占据 $[372, 375]$）。
   - 考察每个 32 字节 Sector $k \in \{0, 1, \dots, 11\}$（总跨度 $\lceil 376 / 32 \rceil = 12$ 个 Sector）：由于步长 $12 < 32$，相邻两个 `x` 的距离不超过 32 字节，不可能跳过任何一个中间 Sector！
   - 逐个验证边界：
     - $t = 0, 1, 2 \implies a_t = 0, 12, 24 \in [0, 31]$（Sector 0）
     - $t = 3, 4, 5 \implies a_t = 36, 48, 60 \in [32, 63]$（Sector 1）
     - ...
     - $t = 30, 31 \implies a_t = 360, 372 \in [352, 383]$（Sector 11）
   - 因此去重后的 Sector 总数为 $N_{\text{sectors}} = 12$（总共传输 $12 \times 32 = 384$ 字节）。
   - 有效带宽利用率：
     $$\eta_{\text{AoS}} = \frac{32 \times 4}{12 \times 32} = \frac{4}{12} = 33.3\%$$

**工程启示**：在只消费部分字段或需要向量化访存的 GPU 算子中，AoS 布局会把 66.7% 的宝贵显存带宽浪费在未使用的 `y, z` 字段搬运上；**优先采用 SoA（Structure of Arrays）布局**是 SIMT 合并访存的基本功。
{% enddetails %}

{% details 自测题 2：将矩阵转置从 float 改为 double（64-bit），32-Bank 冲突与 +1 Padding 是否依然有效？ %}
**题目**：若将官方 `smem_transpose` 中的共享内存数组类型从 `float`（4 字节）改为 `double`（8 字节），即声明 `__shared__ double smemArray[32][32];`（无填充）与 `__shared__ double smemArray[32][33];`（+1 填充），在现代 GPU 默认的 **32-bit Bank 模式**下，分析单个 Warp 沿行访问与沿列访问的 Bank Conflict 路数！

**完整推导与答案**：

在现代 NVIDIA GPU（Maxwell/Pascal/Volta/Ampere/Hopper/Blackwell）上，Shared Memory 固定为 32 个 32-bit Bank。当一个 Warp 执行 64-bit 加载指令 `ld.shared.f64` 时，硬件会自动将该 32 线程指令拆分为**两个半 Warp（Half-Warp，各 16 线程）事务**，每事务加载 $16 \times 8 = 128$ 字节（恰好匹配 32 个 4B Bank 的单周期峰值带宽 $32 \times 4 = 128$ 字节/周期！）。

设单个 `double` 占据相邻的两个 32-bit Bank：`bank_lo = (2 * idx) % 32` 与 `bank_hi = (2 * idx + 1) % 32`。在一个半 Warp 内（$t \in \{0, \dots, 15\}$）：

1. **无填充 `double smemArray[32][32]`**：
   - **沿行访问**：`idx = c0 + t`，则 `2 * idx` 步长为 2 个 32-bit 字。16 个线程占据的 `(bank_lo, bank_hi)` 恰好无缝覆盖全部 32 个 Bank（线程 $t$ 占 Bank $2t$ 与 $2t+1$）——**0 冲突**！
   - **沿列访问**：`idx = 32 * t + c`，则 `2 * idx = 64 * t + 2c`，所有 16 个线程的 `bank_lo` 全部命中 Bank $(2c \bmod 32)$、`bank_hi` 全部命中 Bank $((2c+1) \bmod 32)$ —— 触发 **16 路 Bank Conflict**（整条 Warp 拆成两个半 Warp，各串行 16 周期，等效总耗时为无冲突时的 16 倍）！

2. **加 `+1` 填充 `double smemArray[32][33]`**：
   - **沿列访问**：`idx = 33 * t + c`，于是线程 $t \in \{0, \dots, 15\}$ 占用的两个 Bank 编号为：
     $$\text{bank\_lo}(t) = (66t + 2c) \bmod 32 = (2t + 2c) \bmod 32$$
     $$\text{bank\_hi}(t) = (66t + 2c + 1) \bmod 32 = (2t + 2c + 1) \bmod 32$$
   - 随着 $t$ 取遍 $0 \dots 15$，$2t \bmod 32$ 恰好遍历全部 16 个偶数偏移，加上相邻的 $+1$ 恰好无重叠地覆盖全部 32 个 Bank！
   - **结论**：对于 `double`（64-bit），`+1` 元素填充（增加 8 字节）依然能完美实现沿行与沿列 **0 Bank Conflict**！

**延伸警惕**：若元素变为 `float4`（16 字节 / 4 个 32-bit 字），每四分之一 Warp（8 线程）单周期占满 32 个 Bank，此时 `double` / `float` 的 `+1` 列填充若破坏 16 字节对齐会导致编译器拆分向量指令，而 `float4[32][33]` 则满足 $4 \times 33 \equiv 4 \pmod{32}$，对 8 线程依然保持无冲突（$4t$ 遍历 8 组 4-Bank 块）且天然 16 字节对齐！
{% enddetails %}

{% details 自测题 3：Blackwell sm_100 四重约束占用率与 --maxrregcount 悬崖点推导 %}
**题目**：根据表 2 中计算能力 10.0（`sm_100`）的 SM 硬件规格：
- `maxBlocksPerMultiProcessor` $= 32$
- `maxThreadsPerMultiProcessor` $= 2048$（即 $W_{\max} = 64$ Warps）
- `regsPerMultiprocessor` $= 65536$（按每 Warp 256 个寄存器粒度向上对齐分配）
- `sharedMemPerMultiprocessor` $= 233472\text{ B}$（228 KB）

现有一个核函数以 `blockDim.x = 256`（8 Warps/Block）启动，通过 `nvcc --resource-usage` 测得每线程占用 $r = 72$ 个寄存器，每块使用 $S_{\text{blk}} = 49152\text{ B}$（48 KB）共享内存。
1. 请计算当前 SM 上可并发驻留的线程块数 $B_{\text{SM}}$、瓶颈资源项以及理论占用率；
2. 若希望通过 `--maxrregcount` 将占用率提升一档（突破寄存器瓶颈，直到撞上下一个硬件瓶颈），`--maxrregcount` 最大可设为多少？提升后的理论占用率是多少？

**完整推导与答案**：

**第 1 问：当前四重约束逐项核算**
1. **线程块数上限**：$B_1 = 32$。
2. **线程数上限**：$B_2 = \lfloor 2048 / 256 \rfloor = 8$ 块。
3. **共享内存上限**：$B_3 = \lfloor 233472 / 49152 \rfloor = \lfloor 4.75 \rfloor = 4$ 块。
4. **寄存器上限（注意 256 寄存器/Warp 对齐粒度！）**：
   - 每 Warp 原始需求：$32 \times 72 = 2304$ 个寄存器。
   - 向上对齐到 256 的倍数：$\lceil 2304 / 256 \rceil \times 256 = 9 \times 256 = 2304$（恰好整除）。
   - 每块寄存器需求：$R_{\text{blk}} = 8 \text{ Warps} \times 2304 = 18432$ 个寄存器。
   - 寄存器允许的块数：$B_4 = \lfloor 65536 / 18432 \rfloor = \lfloor 3.555 \rfloor = 3$ 块。

取四者最小值：
$$B_{\text{SM}} = \min(32, 8, 4, 3) = 3 \text{ Blocks/SM}$$
当前瓶颈为**寄存器**，理论占用率为：
$$\text{Occupancy} = \frac{3 \times 8}{64} = \frac{24}{64} = 37.5\%$$

**第 2 问：求解 `--maxrregcount` 悬崖阈值**
- 观察 $B_1=32, B_2=8, B_3=4$，下一个紧邻的瓶颈是共享内存 $B_3 = 4$ 块（因此我们最多只需让 $B_4 \ge 4$；即便把寄存器压到支持 5 块，也会被共享内存死死卡在 4 块）。
- 要使 $B_4 \ge 4$，单个线程块消耗的寄存器必须满足：
  $$R_{\text{blk}} = 8 \cdot R_{\text{warp}} \le \frac{65536}{4} = 16384 \implies R_{\text{warp}} \le 2048$$
- 2048 恰好是 256 的整数倍（$8 \times 256 = 2048$），反推每线程最大寄存器数：
  $$r_{\max} = \left\lfloor \frac{2048}{32} \right\rfloor = 64$$
- **结论**：将编译选项设为 `--maxrregcount=64`（仅压缩 8 个寄存器），即可使每 SM 驻留块数从 3 跃升至 4，理论占用率从 **$37.5\%$ 跃升至 $\frac{4 \times 8}{64} = 50.0\%$**（并发线程提升 $33.3\%$），同时又不会因为过度压低寄存器（如压到 48）而徒增无效溢出——因为 48 KB 共享内存已将上限锁死在 4 块。
{% enddetails %}
