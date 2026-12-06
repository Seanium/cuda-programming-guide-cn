在多核 CPU 编程中，开发者习惯于依赖操作系统的抢占式时间片调度：只要创建一个线程，内核调度器就会在有限时间内分配 CPU 周期，因此“线程 A 等待线程 B 释放自旋锁或写出标志位”天然成立。但在 GPU 上，这一隐含假设会在多个硬件层级轰然崩塌——同一 Warp 内的分支发散、同一 Grid 内的跨 CTA 波次调度、同一 GPU 上的跨 Stream 队列仲裁，以及主机与设备驱动之间的延迟命令刷出，都可能让“在 CPU 上完全正确”的同步代码陷入永久死锁（Deadlock）或活锁（Livelock）。CUDA 编程指南第 5.9 节正是用 ISO C++ `[intro.progress]` 形式化语言，为 GPU 硬件调度器与编译器划定**精确的前向进展契约（Forward Progress Contract）**。

本精学指南从形式化并发理论与 NVIDIA GPU 微架构出发，系统拆解并发/并行/弱并行前向进展的本质差异、Pre-Volta SIMT 锁步栈与 Volta+ 独立线程调度（ITS）的微架构变革、跨 CTA 波次饱和死锁的数学边界、`[intro.progress.1]` 编译器优化陷阱、主机-设备 API 推进协议，以及工业级持久化核函数（Persistent Kernel）、无锁队列与跨块屏障的无死锁构造条件。

## 一、全局定位：形式化前向进展谱系与算法活性分类

在 C++ 标准 `[intro.progress]` 与并发系统理论中，必须严格区分两层概念：**执行代理的前向进展保证（Execution Agent Forward Progress）**——由硬件与运行时提供；以及**并发算法的活性属性（Algorithmic Liveness Properties）**——由同步协议本身决定。

### 1.1 ISO C++ 三级执行代理前向进展模型

设执行线程（Execution Agent）$t$ 尚未终止，定义“执行一步（execution step）”为一次可观测的进展操作（终止、I/O、非自动存储期的 `volatile`/同步/原子读等）：

1. **并发前向进展（Concurrent Forward Progress，`[intro.progress.7]`）**：
   无论系统中其他线程是否正在阻塞或推进，$t$ 都必然在有限时间内执行下一步。典型实现为具备抢占式调度器的通用 OS 线程（如 Linux `pthread` / `std::thread`）。
2. **并行前向进展（Parallel Forward Progress，`[intro.progress.9]`）**：
   在 $t$ 执行**第 1 个步骤之前**，实现没有任何时间保证（$t$ 可以无限期滞留在就绪队列中不被启动）；但**一旦 $t$ 执行了至少 1 个步骤**，其保证立即升级为并发前向进展。这精确刻画了 GPU 上非抢占式 CTA（Thread Block）波次调度的行为——尚未被 GigaThread Engine 派发到 SM 上的 CTA 不保证启动，但已驻留 SM 的 CTA 内部线程获得持续调度。
3. **弱并行前向进展（Weakly Parallel Forward Progress，`[intro.progress.10]`）**：
   即使 $t$ 已经开始执行，实现也不保证它在其他线程阻塞时继续推进。典型对应 Pre-Volta（`sm < 70`）架构下共享单一 PC 的 SIMT 发散 Warp，或非抢占式协程池。

### 1.2 并发算法活性：无阻塞（Non-blocking）与无饥饿（Starvation-freedom）

执行代理的前向进展层级直接决定了哪些并发算法在 GPU 上合法：

| 算法活性层级 | 严格定义 | 对执行代理前向进展的要求 | 在标准 GPU Grid（跨 CTA）中的合法性 |
| --- | --- | --- | --- |
| **无等待（Wait-Free）** | 每个活跃线程都在**有界步数**内完成自身操作（如单条 `atomicAdd`） | 仅需并行前向进展（甚至弱并行） | **完全合法且最优**：不依赖其他 CTA 是否已启动 |
| **无锁（Lock-Free）** | 任意时刻系统整体**至少有一个线程**在有限步内完成操作（如 CAS 重试循环更新无锁栈） | 至少需并行前向进展（若被干扰，必然是另一已启动线程推进了状态） | **合法**：但高争用下需配合退避抑制 L2 原子队列拥塞 |
| **无妨碍（Obstruction-Free）** | 仅当线程孤立执行（无并发争用）时保证有限步完成 | 需额外冲突仲裁机制避免活锁 | 需配合退避（Backoff），否则极易在 GPU 同步节拍下活锁 |
| **基于锁 / 无饥饿（Blocking / Starvation-Free）** | 持锁线程终将释放锁，等待线程终将获得锁（如自旋锁、全局屏障、有界阻塞队列） | **强依赖参与线程之间的并发前向进展（同时驻留 + 公平调度）** | **跨 CTA 非法（死锁）**；仅在同 Warp（Volta+）、同 CTA、同 Cluster 或协同网格内合法 |

<div class="callout" markdown="1">
**核心第一性原理：为什么 Blocking 算法在跨 CTA 场景下必然面临死锁风险？**
任何阻塞式同步原语（Mutex、Barrier、有界 Producer-Consumer 队列）都隐含一条**跨线程因果依赖**：线程 $A$ 必须等待线程 $B$ 抵达某个状态才能继续执行。若 $A$ 与 $B$ 之间仅具备**并行前向进展**（而非彼此间的**并发前向进展**），调度器完全可以先启动 $A$ 并占满所有 SM 硬件槽位，导致 $B$ 永远无法执行第 1 步。此时循环等待闭环成立，形成硬件级死锁。
</div>

## 二、全栈硬件映射：GPU 跨层级前向进展保证矩阵

CUDA 5.9 节的核心条款将 GPU 硬件调度拓扑抽象为一组清晰的层级保证。下表完整汇总了从主机线程到 Warp 内各 Lane 的全部前向进展契约：

| 执行层级 / 交互范围 | 对应硬件调度单元 | 一旦某线程推进后的保证 | 是否支持相互自旋等待 / 阻塞同步 | 典型合法原语 | 典型死锁反模式 |
| --- | --- | --- | --- | --- | --- |
| **主机线程**（`main` / `std::thread`） | OS 抢占式内核调度器 | 并发前向进展（实现定义，通用 OS 满足 `[intro.progress.7]`） | 是（主机线程之间） | `std::mutex`, `std::barrier` | — |
| **Warp 内线程（Pre-Volta，`sm < 70`）** | 单 PC + 硬件 SIMT 重汇聚栈 | **弱并行**：发散分支按栈序串行执行，无并发保证 | **否**（持锁 Lane 被压栈阻塞） | `__syncwarp` 前代锁步隐式同步 | 同 Warp 内线程互斥锁自旋 |
| **Warp 内线程（Volta+，`sm >= 70`）** | 每线程独立 PC & 调用栈 + 收敛优化器（ITS） | **并发**：同 Warp 内所有线程最终向前推进 | **是**（建议配合 `__nanosleep` 防活锁） | 细粒度锁、`cuda::atomic`、显式 `__syncwarp(mask)` | 假设发散后自动隐式重汇聚（无 `__syncwarp`） |
| **CTA / 线程块内跨 Warp** | 同一 SM 内多个 Warp Scheduler | **并发**：CTA 一旦驻留 SM，其全部 Warp 常驻直至退出 | **是** | `__syncthreads()`, `mbarrier`, `cuda::barrier<block>` | 条件分支中部分线程跳过 `__syncthreads()` |
| **Cluster 内跨 CTA（Hopper+，`sm >= 90`）** | 同一 GPC 内多 SM 协同派发（Co-scheduling） | **并发**：一旦 Cluster 内任一线程推进，同 Cluster 全部线程最终推进 | **是** | `cg::cluster_group::sync()`, DSMEM 原子同步 | 跨不同 Cluster 的 CTA 相互等待 |
| **标准 Grid 跨 CTA / 跨 Cluster** | GigaThread Engine 波次队列（非抢占） | **无跨块并发保证**：仅并行前向进展（`[intro.progress.9]`） | **否**（`gridDim > N_resident_max` 必死锁） | 无锁原子计数（`atomicAdd`）、任务窃取 | 手写全局自旋屏障、跨块生产者-消费者自旋锁 |
| **协同网格（Cooperative Grid）** | `cudaLaunchCooperativeKernel` 强制全 Grid 同时驻留 | **并发**：一旦 Grid 内任一线程推进，全 Grid 所有线程最终推进 | **是**（前提：`gridDim <= N_resident_max`） | `cg::grid_group::sync()`, 全局自旋锁 | 启动规模超过 `N_resident_max`（API 返回 `cudaErrorCooperativeLaunchTooLarge`） |
| **跨 Stream 独立核函数** | GPU 硬件工作队列（Hyper-Q / Work Distributor） | **无相互并发保证**：允许任意单流饥饿另一流 | **否**（`Stream.0` 饥饿死锁） | 显式 `cudaEventRecord` + `cudaStreamWaitEvent` 或同流串行 | `s0` 核函数写 Flag、`s1` 核函数自旋读 Flag |
| **主机 ↔ 设备跨端轮询** | Host Driver Push-Buffer + GPU Command Processor | 需主机调用同步 API 或**循环调用**查询 API | 仅当循环内调用 `cudaStreamQuery` / `cudaEventQuery` 时成立 | `API.4` 轮询模式 / `cudaStreamSynchronize` | `API.2` 裸自旋 / `API.3` 单次 Query 后裸自旋 |

## 三、硬件深潜一：Pre-Volta SIMT 锁步栈 vs Volta+ 独立线程调度（ITS）

理解 5.9.2 节中“同一线程块内所有线程最终都会向前推进”在 Warp 内部的物理实现，必须对比 Volta（`sm_70`）前后两代 SM 微架构的根本变革。

### 3.1 为什么 Pre-Volta（`sm_3x`–`sm_6x`）同 Warp 自旋锁必然死锁？

考虑如下经典的细粒度链表或哈希桶加锁代码：

```cpp
// 同 Warp 中 Lane 0 与 Lane 1 争抢同一把锁 *lock
__device__ void critical_section(cuda::atomic<int, cuda::thread_scope_device>* lock, int* shared_val) {
    bool done = false;
    while (!done) {
        if (lock->exchange(1, cuda::memory_order_acquire) == 0) {
            // 临界区：修改共享状态
            *shared_val += 1;
            lock->store(0, cuda::memory_order_release);
            done = true;
        }
    }
}
```

在 **Pre-Volta** 架构上，整个 32 线程 Warp 共享**唯一一个程序计数器（PC）**和一张硬件 **SIMT 重汇聚栈（Reconvergence Stack）**，栈条目为三元组 `(Reconvergence_PC, Active_Mask, Next_PC)`。当 Warp 进入 `while (!done)` 循环后：

1. **周期 $T_1$**：Lane 0 与 Lane 1 同时执行 `atomicExch(lock, 1)`。硬件串行化两次原子操作：Lane 0 返回 `0`（**成功获锁**），Lane 1 返回 `1`（**获锁失败**）。
2. **周期 $T_2$（分支发散）**：`if (acquired)` 产生分支发散。硬件将 `then` 分支（临界区 + 解锁，Active Mask = `{Lane 0}`）压入 SIMT 栈或优先执行 `else` 路径——更致命的是，即使编译器将 `while` 循环结构编译为 `while (atomicCAS(lock, 0, 1) != 0) {}` 形式：
   - 硬件将“跳出循环进入临界区”的 `Lane 0`（Active Mask = `0b0001`）留在循环出口的**重汇聚点（IPDOM, Immediate Post-Dominator）**等待；
   - 硬件继续留在循环体内调度尚未退出的 `Lane 1`（Active Mask = `0b0010`）执行下一次迭代！
3. **周期 $T_3 \dots \infty$（永久死锁）**：由于只有一个 PC，只要 `Lane 1` 还在循环体内自旋，Warp PC 就永远无法弹出栈帧去执行 IPDOM 之后的临界区与 `lock->store(0)`。于是 `Lane 0` 拿着锁永远等 `Lane 1` 退出循环，而 `Lane 1` 永远等 `Lane 0` 释放锁——**单 Warp 内自锁**！

### 3.2 Volta+ 独立线程调度（ITS）如何打破死锁？

从 **Volta（`sm_70`）** 起（延续至 Turing、Ampere、Ada、Hopper、Blackwell），NVIDIA 重构了 Warp 执行模型，引入**独立线程调度（Independent Thread Scheduling, ITS）**：

- 每个线程拥有**独立的程序计数器（Per-Thread PC：`PC[0..31]`）**与**独立的调用栈（Per-Thread Call Stack）**，彻底废弃了强制锁步重汇聚的单一 PC 栈。
- SM 内部引入**调度优化器（Schedule / Convergence Optimizer）**：在正常无同步依赖的代码中，仍自动将同 PC 的活跃线程聚合成宽 SIMT 向量执行以维持高吞吐；但当部分线程停留在自旋循环、另一些线程位于不同 PC 路径时，调度器能够在指令级**交替发射（Interleave）**不同 PC 分组的线程子集！
- 因此，在上例中，即使 `Lane 1` 仍在 `while (atomicCAS(...))` 循环 PC 处自旋，Warp 调度器也会在有限周期内切换至 `Lane 0` 的临界区 PC，令 `Lane 0` 完成计算并执行 `lock->store(0, release)`，随即 `Lane 1` 获锁退出循环——满足 5.9.2 节对同块线程的并发前向进展保证。

### 3.3 微架构对照图解：Pre-Volta SIMT 栈死锁 vs Volta+ ITS 交替调度

```text
==================================================================================================
  [左] Pre-Volta (sm <= 62): 单 PC + SIMT 重汇聚栈死锁     [右] Volta+ (sm >= 70): ITS 独立 PC 交替推进
==================================================================================================

  Warp 共享唯一 PC 寄存器:  PC = 0x1040 (while 自旋体)     每线程独立状态表 (Thread State Table):
  +----------------------------------------------+       +--------+----------+---------+---------+
  | SIMT Reconvergence Stack (硬件固定出栈顺序)    |       | Lane   | PC       | Stack   | State   |
  +----------------------------------------------+       +--------+----------+---------+---------+
  | Top -> [Mask: 0010 (Lane 1) | PC: 0x1040]    |       | Lane 0 | 0x1060   | SP_0    | READY   |
  |        (执行 atomicCAS 失败 -> 永不跳出循环)  |       |        | (临界区)  |         |         |
  | -------------------------------------------- |       | Lane 1 | 0x1040   | SP_1    | READY / |
  | Bot -> [Mask: 0001 (Lane 0) | IPDOM: 0x1060] |       |        | (CAS自旋) |         | SLEEP   |
  |        (持有 lock=1, 被压在栈底等待重汇聚!)   |       +--------+----------+---------+---------+
  +----------------------------------------------+                          |
                         |                                                  v
                         v                                  +----------------------------------+
       +------------------------------------+               | SM Schedule Optimizer (仲裁器)    |
       |  循环等待闭环 (Deadlock!):          |               |  T1: 发射 Lane 1 @ 0x1040 (失败)  |
       |  Lane 1 等 Lane 0 执行 store(0)    |               |  T2: 切换发射 Lane 0 @ 0x1060     |
       |  Lane 0 等 Lane 1 离开 0x1040 重汇聚|               |      -> 修改数据 + store(0, rel)  |
       +------------------------------------+               |  T3: 发射 Lane 1 @ 0x1040 (成功!) |
                                                            |  T4: 两线程在显式 __syncwarp 重汇  |
                                                            +----------------------------------+
```

### 3.4 为什么仅有 ITS 仍不够？`__nanosleep()` 与指数退避防活锁

虽然 Volta+ ITS 在语义上消除了同 Warp 自旋锁的**死锁**，但裸自旋循环（Tight Spin-Loop）在真实硬件上会引发严重的性能退化甚至**类活锁（Livelock-like Throughput Collapse）**：

1. **SM 发射槽位竞争**：假设 1 个 Warp 持有锁、31 个其他 Warp（或同 Warp 内 31 个 Lane）疯狂执行 `atomicCAS`，Warp 调度器按轮询/贪心策略将绝大部分指令发射周期分配给无效的 `CAS` 重试，严重拖慢持锁者的临界区执行。
2. **L1/L2 原子管线拥塞与缓存行乒乓**：大量失败的 `atomicCAS`（写型原子操作）强制所有请求的事务串行进入 L2 原子单元（AMO），堵塞持锁者发出的 `store(0, release)` 解锁指令！

**硬件级标准解法：TTAS（Test-and-Test-and-Set）+ `__nanosleep(ns)` 截断指数退避**。

- 首先用只读 `load(memory_order_relaxed)` 轮询锁状态（命中 L1/L2 读路径，不触发写入型原子锁总线），仅在观测到 `lock == 0` 时才发射 `exchange(1, acquire)`；
- 若失败，调用 `__nanosleep(ns)`（PTX `nanosleep.u32`，`sm_70+` 支持）。该指令将当前自旋 Warp 标记为硬件 `SLEEP` 状态，**立即让出 SM 发射槽位与内存请求队列**，直至片上定时器经过约 `ns` 纳秒（上限通常钳位在约 $1\text{ ms}$）后再唤醒，配合指数退避 $t_{k+1} = \min(2 t_k, t_{\max})$ 消除多 Warp 同步惊群效应（Thundering Herd）。

```cpp
// Volta+ (sm_70+) 工业级低争用自旋锁：TTAS + __nanosleep 指数退避
struct DeviceSpinLock {
    cuda::atomic<uint32_t, cuda::thread_scope_device> state{0};

    __device__ void lock() {
        uint32_t ns = 8; // 初始退避 8 ns
        while (true) {
            // 阶段 1：只读探测（TTAS），避免无效写型原子指令冲击 L2 原子单元
            if (state.load(cuda::memory_order_relaxed) == 0) {
                // 阶段 2：尝试获取锁，采用 acquire 语义建立 happens-before
                if (state.exchange(1, cuda::memory_order_acquire) == 0) {
                    return;
                }
            }
            // 阶段 3：硬件休眠让出 SM 发射槽与 L2 带宽
            __nanosleep(ns);
            ns = (ns < 1024) ? (ns << 1) : 1024;
        }
    }

    __device__ void unlock() {
        // release 语义确保临界区内所有全局/共享内存写入对下一获锁者可见
        state.store(0, cuda::memory_order_release);
    }
};
```

> **注意**：即便有了上述 `DeviceSpinLock`，也**严禁在非协同网格的跨 CTA 之间无条件加锁并相互依赖**（例如 CTA $A$ 持锁等待 CTA $B$ 投递数据），因为其死锁根源不在 Warp 内调度，而在下文即将推导的**跨 Block 波次饱和**！

## 四、硬件深潜二：跨 Block 波次饱和死锁与协同驻留公式推导

CUDA 5.9.2 节中那条看似平淡的标注——*“其他线程块簇中的线程不保证最终会向前推进”*——是整个 GPU 并发编程中最容易导致“开发机能跑通、线上换张卡就永久卡死”的头号杀手。

### 4.1 最大同时驻留 CTA 数量 $N_{\text{resident}}^{\max}$ 的精确推导

在 NVIDIA GPU 中，一旦一个 CTA 被 GigaThread Engine 派发到某个 SM 上，它将**独占其所分配的寄存器文件、共享内存和线程槽位直至该 CTA 内全部线程执行完毕并退出**（硬件不支持像 CPU OS 那样的透明 CTA 换出/抢占来解决软件自旋死锁）。

设 GPU 共有 $N_{\text{SM}}$ 个物理 SM，单个 SM 的四维硬件资源上限分别为：
- 最大驻留 CTA 槽位数：$B_{\max,\text{hw}}$（例如 Hopper H100 为 32，Ampere A100 为 32，Ada Lovelace 为 24）；
- 最大驻留线程数：$T_{\max,\text{SM}}$（例如 2048 或 1536）；
- 寄存器文件总量：$R_{\max,\text{SM}}$（通常 65536 个 32-bit 寄存器）；
- 最大可配置共享内存容量：$S_{\max,\text{SM}}$（例如 H100 为 228 KiB）。

对于单个 CTA 需求 $(T_{\text{CTA}}, R_{\text{CTA}}, S_{\text{CTA}})$（其中 $R_{\text{CTA}}$ 需按硬件 Warp 分配粒度向上取整），单 SM 最大同时活跃 CTA 数为：

$$
B_{\text{active/SM}} = \min\!\left(
B_{\max,\text{hw}},\;
\left\lfloor\frac{T_{\max,\text{SM}}}{T_{\text{CTA}}}\right\rfloor,\;
\left\lfloor\frac{R_{\max,\text{SM}}}{R_{\text{CTA}}}\right\rfloor,\;
\left\lfloor\frac{S_{\max,\text{SM}}}{S_{\text{CTA}}}\right\rfloor
\right)
$$

全卡最大同时驻留 CTA 数量（即**单波次容量，Wave Capacity**）为：

$$
N_{\text{resident}}^{\max} = N_{\text{SM}} \times B_{\text{active/SM}}
$$

你可以使用下方交互式占用率计算器，直观调节 `blockDim`、单线程寄存器数与每块共享内存用量，实时观察不同 SM 配置下 $B_{\text{active/SM}}$ 与单波次容量的剧烈变化：

<div data-widget="cuda-occupancy-calc"></div>

### 4.2 波次饱和死锁（Wave-Saturation Deadlock）的充要条件

当标准核函数以 `gridDim` $= G$ 启动，且 $G > N_{\text{resident}}^{\max}$ 时，GigaThread Engine 会将第 $0 \dots K-1$ 号 CTA（其中 $K = N_{\text{resident}}^{\max}$）派发至各 SM 执行（构成 **Wave 1**），而剩余的 $G - K$ 个 CTA（**Wave 2+**）被阻塞在硬件待派发队列中，必须等待 Wave 1 中有 CTA **完全退出并释放 SM 资源**后才能启动。

现在假设核函数中存在一个手写全局屏障（Global Barrier）：

```cpp
// 危险反模式：标准 <<<G, B>>> 启动下的手写全局屏障
__device__ cuda::atomic<int, cuda::thread_scope_device> arrived{0};

__global__ void broken_global_barrier(int total_blocks) {
    if (threadIdx.x == 0) {
        arrived.fetch_add(1, cuda::memory_order_acq_rel);
        // 等待全部 total_blocks 个 CTA 到达！
        while (arrived.load(cuda::memory_order_acquire) < total_blocks) {}
    }
    __syncthreads();
}
```

一旦 $G > N_{\text{resident}}^{\max}$，硬件即刻进入不可打破的死锁状态：

```text
==================================================================================================
                跨 Block 波次饱和死锁 (Inter-Block Wave-Saturation Deadlock)
                条件: Grid 规模 G > 全卡最大同时驻留块数 K (= N_SM * B_active/SM)
==================================================================================================

   +-----------------------------------------------------------------------+
   |          GigaThread Engine: 待派发 CTA FIFO 队列 (Wave 2+)             |
   |  +---------+  +---------+  +---------+          +---------+           |
   |  |  CTA K  |  | CTA K+1 |  | CTA K+2 |   ...    | CTA G-1 |           |
   |  +----+----+  +---------+  +---------+          +---------+           |
   +-------|---------------------------------------------------------------+
           |  [硬件阻塞]: 需等待至少 1 个已驻留 CTA 彻底退出并释放 SM 槽位!
           |  (尚未执行任何指令 -> 仅满足并行前向进展 [intro.progress.9], 无启动保证)
           v
  ~~~~~~~~~X~~~~~~~~~~~~~~~~~~ SM 物理资源已 100% 占满 ~~~~~~~~~~~~~~~~~~X~~~~~~~~~
           ^                                                            ^
   +-------+------------------------+          +------------------------+-------+
   |       SM 0 (已满载)             |          |       SM (N-1) (已满载)        |
   |  +------------+ +------------+ |          |  +------------+ +------------+ |
   |  |   CTA 0    | |   CTA 1    | |   ...    |  |  CTA K-2   | |  CTA K-1   | |
   |  | arrived++  | | arrived++  | |          |  | arrived++  | | arrived++  | |
   |  | while(< G) | | while(< G) | |          |  | while(< G) | | while(< G) | |
   |  +-----+------+ +-----+------+ |          |  +-----+------+ +-----+------+ |
   +--------|--------------|--------+          +--------|--------------|--------+
            +--------------+----------------------------+--------------+
                           |
                           v
       +---------------------------------------------------------------+
       |  L2 PoC: arrived == K < G  (永远无法抵达 G!)                   |
       |  Wave 1 的 K 个 CTA 永不退出 -> Wave 2 的 CTA K 永不启动        |
       +---------------------------------------------------------------+
```

**形式化死锁判定**：
- 若标准核函数 `<<<G, B>>>` 中存在跨 CTA/跨 Cluster 的有向等待边 $c_i \to c_j$（即 $c_i$ 阻塞等待 $c_j$ 产生副作用），且 $G > N_{\text{resident}}^{\max}$（甚至即使 $G \le N_{\text{resident}}^{\max}$，只要未通过 Cooperative Grid 或 Cluster 契约约束，其他并发 Stream 或进程占用 SM 仍可令实际可用槽位 $K_{\text{eff}} < G$），则系统违反前向进展保证，必然存在死锁调度轨迹！

### 4.3 两条硬件合法通路：Cluster 协同调度 vs Cooperative Grid

CUDA 5.9.2 节明确指出了仅有的两种具备跨 CTA 并发前向进展保证的合法机制：

1. **线程块簇（Thread-Block Cluster，`sm_90+` Hopper/Blackwell）**：
   - 通过 `__cluster_dims__(X, Y, Z)` 或 `cudaLaunchAttributeClusterDimension` 启动（通常 2、4、8 或 16 个 CTA 组成一个 Cluster）。
   - 硬件调度器以 **Cluster 为原子派发单位**，确保同一 Cluster 内的所有 CTA **同时驻留**在同一 GPC（Graphics Processing Cluster）的多个 SM 上。
   - **前向进展保证**：一旦 Cluster 内任一线程开始执行，该 Cluster 内所有 CTA 的所有线程最终都必向前推进，因此 `cluster.sync()` 与经由分布式共享内存（DSMEM）的跨 CTA 细粒度同步完全合法且无死锁，同时**不限制整个 Grid 的总规模**（Grid 仍可包含成千上万个 Cluster 按波次执行）。
2. **协同网格（Cooperative Grid，`sm_60+`）**：
   - 必须通过 `cudaLaunchCooperativeKernel`（或带 `cudaLaunchAttributeCooperative` 的 `cudaLaunchKernelEx`）启动，且运行时强制校验：
     $$G \le N_{\text{SM}} \times B_{\text{active/SM}}$$
   - 若超过上限，启动 API 直接返回错误 `cudaErrorCooperativeLaunchTooLarge`，从接口层杜绝波次饱和死锁。
   - **前向进展保证**：全 Grid 所有 CTA 同时驻留，支持 `cooperative_groups::this_grid().sync()` 与全局生产者-消费者通信。

## 五、语言与编译器规则：深度破译 `[intro.progress.1]` 差异（`ex0`–`ex4`）

许多资深 CUDA 工程师熟知硬件死锁，却常被**编译器优化导致的“神秘无限挂起或代码消失”**击中。5.9.2 节中那段对 ISO C++ `[intro.progress.1]` 的加粗修订，直接定义了 NVCC/PTXAS 优化器的合法变换边界。

### 5.1 `[intro.progress.1]` 的本质：为什么无限循环会成为未定义行为？

在 C++ 标准中，`[intro.progress.1]` 允许编译器**假设**任何线程最终都会执行列出的“可观测进展操作”之一（终止、I/O、`volatile`、同步/原子操作等）。如果一个循环体内**完全不包含上述操作**且编译器无法证明其终止，那么假设“线程最终会执行上述操作之一”就意味着“该循环必然在有限次迭代内退出”——如果运行时它实际永不退出，程序即触发 **未定义行为（UB）**！编译器借此可以合法地：
- 将该循环彻底删除（Dead Loop Elimination）；
- 将循环外后面的代码提升到循环之前执行；
- 在硬件调度层面不再为该线程分配保证的进展配额。

### 5.2 主机线程 vs 设备线程条款逐项对比与 5 个官方示例拆解

| `[intro.progress.1]` 子条款 | 主机线程（`host.threads`） | 设备线程（`device.threads`） | 工程根因与官方示例解析 |
| --- | --- | --- | --- |
| 1. 终止（`terminate`） | 支持（`host.threads.1`） | **支持（`device.threads.1`）** | 正常有限循环或退出核函数 |
| 2. `std::this_thread::yield()` | 支持（`host.threads.2`） | **不支持** | **`ex1`**：GPU 无 OS 级抢占式 `yield` 语义，纯 `while(true) yield();` 无法保证推进 |
| 3. 库 I/O 函数（如 `printf`） | 支持（`host.threads.3`） | **支持（`device.threads.2`）** | 触发设备端 I/O 缓冲副作用 |
| 4. `volatile` 泛左值访问 | 支持全部对象（`host.threads.4`） | **仅支持非自动存储期对象（`device.threads.3`）** | **`ex2`**：`volatile bool True = true;` 位于线程栈/寄存器（自动存储期），无法被他线程修改；已知编译器实现缺陷可能触发 UB |
| 5. 同步或原子操作 | 同步 + 全部原子读/写/RMW/Fence（`host.threads.5`） | **仅支持非自动存储期对象的同步操作或原子读（`device.threads.4`）** | **`ex0`**（全局 `atomic_ref` 读）合法终止；**`ex3`**（栈上局部 `atomic` 读）非法；**刻意排除“纯原子写”和“纯 Fence”**，避免为只写不读的退化死循环牺牲写合并与指令重排优化 |
| 6. 平凡无限循环（`while(true){}`） | 支持（C++26 P2809，`host.threads.6`） | **不支持** | **`ex4`**：空死循环在设备端仍是 UB，编译器可完全优化掉或导致全 Warp 挂死 |

<div class="callout" markdown="1">
**编译器实战排坑：为什么“只做原子写 / Fence”的循环不被赋予前向进展保证？**
注意 `device.threads.4` 的措辞是 **“atomic read operation”（原子读操作，包含 RMW 的读部分）** 而非笼统的 “atomic operation”。在 GPU 上，如果一个线程在循环中只做 `atom.store(1)` 而不读取任何外部状态，它根本不可能在等待其他线程的协作信号；若强行要求编译器和硬件为这类纯写循环提供进度保障，会禁用大量寄存器提升、写合并（Write-Combining）与循环不变式外提优化，徒增性能损耗而无任何并发同步价值。因此，**任何设备端自旋等待循环必须包含对全局/共享内存（非自动存储期）对象的原子读（或 RMW）或同步原语**。
</div>

## 六、主机-设备 API 推进契约与流依赖防饥饿（`API.1`–`API.4` & `Stream.0`–`Stream.1`）

GPU 与 CPU 通过 PCIe / NVLink-C2C 异步解耦。CUDA 运行时和驱动为了将微秒级核函数启动开销摊薄到最低，采用了**命令缓冲区批处理（Push-Buffer Batching / Lazy Flushing）**机制：当你执行 `producer<<<1, 1>>>();` 时，主机线程仅仅是把一段启动描述符写入内存中的命令缓冲，**驱动并不保证在启动调用返回的那一刻就把门铃（Doorbell）按下去让 GPU 立刻开始执行！**

### 6.1 拆解 `Execution.Model.API.1`–`API.4`：主机轮询的正确姿势

5.9.3 节制定了两条铁律来约束主机驱动与 GPU 的交互：
1. **API 推进律**：任何 CUDA API 调用，最终要么返回，要么保证至少有一个设备线程向前推进。
2. **查询防假死律**：CUDA 查询函数（`cudaStreamQuery`、`cudaEventQuery`）不得在没有任何设备线程向前推进的前提下无限次返回 `cudaErrorNotReady`。

用这两条铁律审视四个官方示例，差异立判：

- **`API.1`（合法终止）**：启动 `hello_world<<<1,2>>>()` 后立即调用 `cudaDeviceSynchronize()`。阻塞同步 API 必然冲刷命令队列并确保至少一个设备线程推进；同块内两线程协同抵达 `__syncthreads()` 后退出，同步返回 `cudaSuccess`。
- **`API.2`（潜在永久死锁）**：
  ```cpp
  producer<<<1,1>>>();
  while (flag.load() == 0);   // 陷阱：主机在调用任何同步/查询 API 之前就进入裸自旋！
  return cudaDeviceSynchronize();
  ```
  驱动可能一直把 `producer` 扣留在主机侧未刷出的 Push-Buffer 中，等待后续 API 调用或缓冲区满再提交；而主机线程被卡在 `while` 循环里永远到不了 `cudaDeviceSynchronize()`——典型的**主机-设备死锁**！
- **`API.3`（仍可能永久死锁）**：在 `while` 循环前只调用了**一次** `cudaStreamQuery(0)`。单次查询调用可以合法地直接返回 `cudaErrorNotReady`（满足“要么返回、要么推进”的前半句），而不保证 `producer` 已经开始执行甚至完成。随后进入裸自旋，依然可能死锁。
- **`API.4`（合法终止）**：在 `while` 循环**内部**反复调用 `cudaStreamQuery(0)`。依据**查询防假死律**，它不能永远返回 `cudaErrorNotReady` 而不推进设备线程，因此驱动被迫刷出队列并推动 `producer` 执行 `flag.store(1)`，最终安全退出！

### 6.2 拆解 `Execution.Model.Stream.0` vs `Stream.1`：跨流饥饿死锁

在 `Stream.0` 中，`first`（写 `flag = 1`）提交到流 `s0`，`second`（自旋等 `flag == 1`）提交到独立流 `s1`。许多开发者误以为“两个流在 GPU 上会自动并发执行（Concurrent Kernel Execution）”，但实际上：

- **Hyper-Q 硬件队列有限**：硬件连接数由 `CUDA_DEVICE_MAX_CONNECTIONS` 控制（默认通常为 8，可被设为 1）。当多个逻辑 Stream 映射到同一条硬件队列时，会出现假性串行化（False Serialization）。
- **无依赖即无顺序承诺**：即使有两条硬件队列，GPU 工作分发器也没有任何义务优先调度 `s0` 而非 `s1`，或者在 `s1` 的 `second` 占满 SM 后抢占它去跑 `s0`。若硬件恰好先调度 `second` 且其永不退出，就会彻底**饿死（Starve）** `first`。
- **修复方式**：如 `Stream.1` 所示，放入同一流 `s0`（或跨流通过 `cudaEventRecord` + `cudaStreamWaitEvent` 建立显式依赖边，或在 Hopper+ 上使用 **Programmatic Dependent Launch, PDL**）。依据 5.9.3.1 节“设备线程在所有依赖完成之前不得启动”，硬件严格保证 `first` 先运行并产出 `flag = 1`。

### 6.3 诊断黄金命令的威力与盲区：`CUDA_DEVICE_MAX_CONNECTIONS=1 CUDA_LAUNCH_BLOCKING=1`

5.9.3 节专门推荐了一组环境变量用于前向进展合规性检测：

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 CUDA_LAUNCH_BLOCKING=1 ./my_cuda_app
```

理解它为何是**“挂死则必有 Bug（充分证伪），通过却不保证无 Bug（非充分验证）”**：

| 环境变量 | 底层强制行为 | 能精准引爆的隐藏缺陷 | 无法覆盖的盲区（为何不充分） |
| --- | --- | --- | --- |
| `CUDA_DEVICE_MAX_CONNECTIONS=1` | 将 GPU 硬件工作队列强制折叠为 1 条 | 瞬间引爆所有**跨流隐式并发依赖**（如 `Stream.0`） | 无法引爆同一核函数内部的跨 Block 死锁 |
| `CUDA_LAUNCH_BLOCKING=1` | 强制每次核函数启动后主机同步等待其彻底完成 | 瞬间引爆所有**主机-设备并发自旋**（如主机发完核函数后不调同步就去写/读主机共享标志位供核函数轮询） | 1. 无法捕获小网格在大 SM 显卡上侥幸逃过、换小卡即挂死的 **Wave-Saturation 死锁**；<br>2. 无法捕获依赖特定编译器优化级别才触发的 **`[intro.progress.1]` UB**；<br>3. 无法捕获多进程 MPS 争抢 SM 导致的非协同网格死锁 |

<div class="callout" markdown="1">
**工程测试规范：构建完整的 GPU 前向进展 CI 防线**
除运行 `CUDA_DEVICE_MAX_CONNECTIONS=1 CUDA_LAUNCH_BLOCKING=1` 外，生产级 CUDA 库（如 CUTLASS、FlashAttention、NCCL）还应补充两项检查：(1) 在**小 SM 数量 GPU（或启用 MIG 切分实例 / Green Context 限缩 SM 数量）**上跑回归测试，专杀未声明 Cooperative Grid 的跨 CTA 波次饱和死锁；(2) 开启 `compute-sanitizer --tool synccheck` 捕获 Warp/CTA 级同步错位。
</div>

## 七、工业级无死锁模式设计规范（Persistent Kernel / 队列 / 屏障）

将 5.9 节全部形式化条款落地到 LLM 推理引擎、Mega-Kernel 与 GPU 通信库中，三种最常见的高级并发模式必须严格满足以下充分条件：

### 7.1 模式一：持久化核函数（Persistent Kernel / Work-Stealing Mega-Kernel）

持久化核函数常用于把数十个小算子（GEMM、Attention、MoE Dispatch）融合进单次核函数启动以消除启动延迟。其无死锁的 **4 条刚性约束** 如下：

1. **严格单波次驻留**：启动块数必须通过 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 动态查询并钳位至 $G \le N_{\text{SM}} \times B_{\text{active/SM}}$；若存在跨块交互，必须使用 `cudaLaunchCooperativeKernel`。
2. **动态任务派发采用无锁单调递增**：各持久化 CTA 通过 `atomicAdd(&global_task_idx, 1)` 领取 Tile 索引（Wait-Free），绝不让 CTA $i$ 阻塞等待尚未分配的 CTA $j$。
3. **跨任务依赖遵循 DAG 拓扑序或显式单向释放**：若 Task B 依赖 Task A 的输出，必须确保 Task A 的生产者已经获得并发前向进展（即与 Task B 同时驻留在协同网格中，或已由同一/更早波次完成），并用 `cuda::atomic`（`thread_scope_device`, `release`/`acquire`）传递就绪信号。
4. **主机动态投递任务时的推进闭环**：若持久化核函数运行期间由 Host 动态往环形队列追加任务，Host 端在等待 GPU 消费完成时**必须在循环中周期性调用 `cudaStreamQuery(stream)`**（遵循 `API.4`），并在结束时写入“毒丸（Poison Pill）”终止标记，最后调用 `cudaStreamSynchronize(stream)`。

```cpp
// 工业级安全协同持久化核函数启动模板
template <typename KernelFunc, typename... Args>
cudaError_t launch_safe_cooperative_persistent(
    KernelFunc kernel, dim3 block_dim, size_t smem_bytes, cudaStream_t stream, Args... args)
{
    int device = 0;
    cudaGetDevice(&device);

    int num_sms = 0;
    int coop_supported = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
    cudaDeviceGetAttribute(&coop_supported, cudaDevAttrCooperativeLaunch, device);
    if (!coop_supported) return cudaErrorNotSupported;

    int max_blocks_per_sm = 0;
    cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks_per_sm, kernel, block_dim.x * block_dim.y * block_dim.z, smem_bytes);
    if (err != cudaSuccess || max_blocks_per_sm == 0) return cudaErrorInvalidConfiguration;

    // 关键约束：gridDim 严格不超过 N_resident_max，杜绝波次饱和死锁
    dim3 grid_dim(num_sms * max_blocks_per_sm, 1, 1);

    void* kernel_args[] = { (void*)&args... };
    return cudaLaunchCooperativeKernel(
        (void*)kernel, grid_dim, block_dim, kernel_args, smem_bytes, stream);
}
```

### 7.2 模式二：GPU 端有界生产者-消费者环形队列（MPMC Ring Buffer）

在 GPU 上实现容量为 $C$ 的有界队列时，若生产者看到队列满就自旋等待、消费者看到队列空就自旋等待，则存在双向等待闭环。其无死锁的**充分必要条件**是：

- **同驻留域约束**：至少有 1 个生产者与 1 个消费者处于**同一并发前向进展域**内（三选一：① 同一 CTA 内的 Warp 专职化（Warp Specialization，如 Hopper Producer Warp + Consumer Tensor Core Warp）；② 同一 Thread-Block Cluster 内跨 CTA；③ 同一 Cooperative Grid 内跨 CTA）。
- **作用域与内存序约束**：
  - 同一 CTA 内用 `cuda::thread_scope_block`（或直接用硬件 `mbarrier`）；
  - 同一 Cluster 内跨 CTA 访问 DSMEM 用 `cuda::thread_scope_cluster`；
  - 跨普通 SM 经 L2 PoC 通信用 `cuda::thread_scope_device`；
  - 指针/槽位状态发布用 `memory_order_release`，消费观测用 `memory_order_acquire`，自旋等待配合 `__nanosleep` 退避。

### 7.3 模式三：跨层屏障选型速查

| 同步范围 | 推荐原语 | 底层前向进展依据 | 常见致命陷阱 |
| --- | --- | --- | --- |
| Warp 内子集 | `__syncwarp(member_mask)` | Volta+ ITS 每线程独立 PC | 忘记传精确 `member_mask`；或误以为 Volta+ 分支后会自动隐式重汇聚 |
| CTA 内部 | `__syncthreads()` / `cuda::barrier<block>` / `mbarrier` | 同 CTA 全部 Warp 常驻同一 SM | 处于发散条件分支内，部分线程提前 `return` 导致其余线程永悬屏障 |
| Cluster 内部（`sm_90+`） | `cg::cluster_group::sync()` / `barrier.arrive()` + `wait()` | Cluster 原子共调度至同一 GPC | `cluster_size > 8` 时未查询非便携集群支持，或访问远端 DSMEM 前未 `cluster.sync()` |
| 全 Grid 范围 | `cg::grid_group::sync()` | `cudaLaunchCooperativeKernel` 强制 $G \le N_{\text{resident}}^{\max}$ | 用普通 `<<<G, B>>>` 手写全局自旋计数器屏障，在小卡或高占用率配置下直接死锁 |

## 八、深度推导与自测思考题

{% details 思考题 1：定量推演——为什么同一个 256-CTA 全局屏障核函数在 H100 上运行正常，换到 RTX 4060 上却永久死锁？ %}
**题目背景**：
某开发者编写了一个手写全局反转屏障（Sense-Reversing Global Barrier）核函数，采用普通启动语法 `my_kernel<<<256, 256>>>()`（每 CTA 256 线程）。经 `nvcc --ptxas-options=-v` 编译显示：每线程使用 64 个寄存器，每 CTA 使用 32 KiB 共享内存。

给定两款 GPU 的 SM 硬件参数：
- **GPU A（H100 SXM5）**：$N_{\text{SM}} = 132$，$B_{\max,\text{hw}} = 32$，$T_{\max,\text{SM}} = 2048$，$R_{\max,\text{SM}} = 65536$，$S_{\max,\text{SM}} = 228\text{ KiB}$。
- **GPU B（RTX 4060）**：$N_{\text{SM}} = 24$，$B_{\max,\text{hw}} = 24$，$T_{\max,\text{SM}} = 1536$，$R_{\max,\text{SM}} = 65536$，$S_{\max,\text{SM}} = 100\text{ KiB}$。

请分别计算两款 GPU 的最大同时驻留 CTA 数量 $N_{\text{resident}}^{\max}$，并解释行为差异及彻底修复方案。

---

**完整推导与解答**：

1. **单 CTA 资源需求**：
   - 线程数：$T_{\text{CTA}} = 256$；
   - 寄存器数：$R_{\text{CTA}} = 256 \times 64 = 16384$（256 线程 = 8 个 Warp，每 Warp $32 \times 64 = 2048$ 寄存器，已对齐硬件 256 寄存器分配粒度）；
   - 共享内存：$S_{\text{CTA}} = 32\text{ KiB}$。

2. **GPU A（H100 SXM5）单波次容量**：
   $$
   B_{\text{active/SM}}^{\text{A}} = \min\!\left(32,\; \left\lfloor\frac{2048}{256}\right\rfloor,\; \left\lfloor\frac{65536}{16384}\right\rfloor,\; \left\lfloor\frac{228}{32}\right\rfloor\right) = \min(32, 8, 4, 7) = 4
   $$
   （瓶颈为寄存器文件！）全卡单波次容量：
   $$
   N_{\text{resident}}^{\max,\text{A}} = 132 \times 4 = 528 \ge 256
   $$
   因此，256 个 CTA 在空闲的 H100 上**恰好能在单个波次内全部同时驻留**，程序碰巧不会死锁（注意：若此时同一张 H100 上恰好有其他进程或 MIG 切分占走了超过半数 SM，依然会死锁！）。

3. **GPU B（RTX 4060）单波次容量**：
   $$
   B_{\text{active/SM}}^{\text{B}} = \min\!\left(24,\; \left\lfloor\frac{1536}{256}\right\rfloor,\; \left\lfloor\frac{65536}{16384}\right\rfloor,\; \left\lfloor\frac{100}{32}\right\rfloor\right) = \min(24, 6, 4, 3) = 3
   $$
   （瓶颈为共享内存！）全卡单波次容量：
   $$
   N_{\text{resident}}^{\max,\text{B}} = 24 \times 3 = 72 < 256
   $$
   RTX 4060 最多只能同时驻留 72 个 CTA。前 72 个 CTA 抵达全局屏障后将原子计数器累加至 72 并开始无限自旋等待计数器达到 256；而其余 184 个 CTA 滞留在 GigaThread 队列中等待前 72 个 CTA 释放 SM 槽位，**形成 100% 必现的波次饱和死锁**。

4. **工程修复方案**：
   - **方案 1（协同网格 + 持久化循环）**：动态查询 `num_sms * max_blocks_per_sm`，将 `gridDim` 钳位为 $\min(256, N_{\text{resident}}^{\max})$，改用 `cudaLaunchCooperativeKernel` 与 `cg::grid_group::sync()`，原 256 个逻辑分块通过 Grid-Stride 循环映射到物理驻留 CTA 上。
   - **方案 2（拆分核函数 / PDL）**：若屏障两侧仅为两阶段归约，拆分为两个同流核函数（彻底消除跨块驻留依赖），在 Hopper+ 上配合 PDL 隐藏启动开销。
{% enddetails %}

{% details 思考题 2：微架构与内存模型复合陷阱——Volta+ ITS 消除了同 Warp 自旋锁死锁，这段代码就一定正确吗？ %}
**题目代码**（运行于 RTX 4090 / `sm_89`，开启 ITS）：

```cpp
__device__ int g_lock = 0;
__device__ int g_data = 0;

__global__ void warp_mutex_bug() {
    if (threadIdx.x < 32) {
        while (atomicCAS(&g_lock, 0, 1) != 0) {}
        g_data = g_data + 1;
        g_lock = 0;
    }
}
```

请分析：(1) 该核函数在 `sm_60`（Pascal）与 `sm_89`（Ada）上的前向进展行为有何不同？(2) 在 `sm_89` 上即使**没有死锁**，最终 `g_data` 是否一定等于 `32`？请从编译器优化与 GPU 缓存/内存序两个层面给出严格证明并写出修复代码。

---

**完整推导与解答**：

1. **前向进展行为对比**：
   - **`sm_60`（Pascal，Pre-Volta）**：单 PC + SIMT 锁步栈导致 **100% 死锁**。Lane 0 成功将 `g_lock` 从 0 改为 1 跳出 `while`，但被硬件压在循环出口 IPDOM 等待其余 31 个仍在 `while` 体内失败重试的 Lane，永远无法执行 `g_lock = 0`。
   - **`sm_89`（Ada，Volta+ ITS）**：具备每线程独立 PC 与调度优化器，**不会死锁**，但极易产生严重的 SM 发射槽争用与性能抖动（缺少 `__nanosleep` 退避）。

2. **正确性致命缺陷（即使在 `sm_89` 上也会产生错误结果 `g_data < 32` 甚至死锁！）**：
   存在三大并发缺陷：
   - **缺陷 A（无 Release 语义与编译器重排）**：`g_lock = 0;` 是普通非原子写！NVCC/PTXAS 既可能把它重排到 `g_data = g_data + 1` 之前，也可能将 `g_data` 缓存于寄存器或私有 L1 写入缓冲区而尚未刷出；即使硬件顺序发射，普通写也不带 `release` 语义，另一线程通过 `atomicCAS` 获锁后可能读到旧的 `g_data` 值（尤其当扩展到跨 SM 时，普通写停留在私有 L1 而不保证在 `g_lock = 0` 前对其他 SM 可见）。
   - **缺陷 B（无 Acquire 语义）**：传统 `atomicCAS` 在 CUDA C++ 内存模型中默认是 **Relaxed** 语义，不阻止编译器或硬件把 `g_data` 的读操作投机提前到获锁之前！
   - **缺陷 C（普通写 `g_lock = 0` 的可见性与数据竞争）**：`g_lock = 0` 与其他线程的 `atomicCAS(&g_lock, 0, 1)` 构成 C++ 数据竞争（Data Race，UB），编译器甚至可能将 `g_lock = 0` 缓存进本地 L1，导致其他 SM 上的自旋线程（走 L2 原子路径）永远读到 `g_lock == 1` 而假死！

3. **严格修复方案**（libcu++ `cuda::atomic` + `acquire`/`release` + `__nanosleep`）：
   ```cpp
   __device__ cuda::atomic<int, cuda::thread_scope_device> g_lock{0};
   __device__ int g_data = 0;

   __global__ void warp_mutex_fixed() {
       if (threadIdx.x < 32) {
           uint32_t ns = 8;
           while (g_lock.exchange(1, cuda::memory_order_acquire) != 0) {
               __nanosleep(ns);
               ns = (ns < 512) ? (ns << 1) : 512;
           }
           g_data = g_data + 1;
           g_lock.store(0, cuda::memory_order_release);
       }
   }
   ```
   这里 `store(0, release)` 与下一获锁者的 `exchange(1, acquire)` 构成完整的 **Release-Acquire Synchronizes-With** 关系，保证临界区内 `g_data` 的读写严格全序且对同作用域内所有线程立即可见。
{% enddetails %}

{% details 思考题 3：混合系统排障——为什么以下“看似高并发”的双流 + 主机控制程序在 `CUDA_DEVICE_MAX_CONNECTIONS=1 CUDA_LAUNCH_BLOCKING=1` 下立刻卡死？ %}
**题目代码**：

```cpp
cuda::atomic<int, cuda::thread_scope_system> h2d_go{0};
cuda::atomic<int, cuda::thread_scope_system> d2d_ready{0};

__global__ void producer() {
    while (h2d_go.load(cuda::memory_order_acquire) == 0) {}
    d2d_ready.store(1, cuda::memory_order_release);
}

__global__ void consumer() {
    while (d2d_ready.load(cuda::memory_order_acquire) == 0) {}
}

int main() {
    cudaHostRegister(&h2d_go, sizeof(h2d_go), 0);
    cudaHostRegister(&d2d_ready, sizeof(d2d_ready), 0);
    cudaStream_t s0, s1;
    cudaStreamCreate(&s0);
    cudaStreamCreate(&s1);

    producer<<<1, 1, 0, s0>>>();
    consumer<<<1, 1, 0, s1>>>();

    // 主机完成某些预处理后放行 producer
    h2d_go.store(1, cuda::memory_order_release);

    cudaDeviceSynchronize();
    return 0;
}
```

请逐一指出该程序违反了 CUDA 5.9 节的哪两条核心前向进展契约，说明两个环境变量分别会在哪一行引爆死锁，并给出两种符合 5.9 节规范的工程重构方案。

---

**完整推导与解答**：

1. **违反的两条 5.9 节核心契约**：
   - **违约 1（主机-设备发射阻塞死锁，违反 5.9.3 节）**：`producer` 已被提交至 `s0`，却阻塞等待主机在启动调用**之后**才执行的 `h2d_go.store(1)`。CUDA 5.9.3 节允许任意 CUDA API（包括核函数启动本身）在返回前同步推进设备线程；当设置 `CUDA_LAUNCH_BLOCKING=1` 时，`producer<<<1, 1, 0, s0>>>();` **这一行就会直接阻塞等待 `producer` 退出**，导致主机永远无法执行到 `h2d_go.store(1)`，即刻死锁！
   - **违约 2（跨流无依赖饥饿死锁，违反 5.9.3.1 节 / `Stream.0`）**：`producer` 在 `s0`、`consumer` 在 `s1`，两流之间无任何显式事件依赖。当设置 `CUDA_DEVICE_MAX_CONNECTIONS=1`（或硬件优先调度 `s1`）时，两流折叠到同一硬件队列，若 `consumer` 先被派发上卡，就会永远自旋等待 `d2d_ready == 1` 而饿死排在后面的 `producer`。

2. **两种合规工程重构方案**：
   - **方案 A（彻底消除双向隐式并发，采用单向流事件依赖）**：
     主机先完成预处理（若预处理可与 GPU 其他无关任务重叠，利用流排队机制），完成后再将 `producer` 与 `consumer` 放入**同一流 `s0`**（或通过 `cudaEventRecord(ev, s0)` + `cudaStreamWaitEvent(s1, ev)` 建立显式 `s0 → s1` 依赖），移除 `h2d_go` 与 `d2d_ready` 两个阻塞自旋标志位。完全符合 5.9.3.1 节规范。
   - **方案 B（低延迟延迟触发：CUDA Stream Memory Operations / 独立主机线程 + 显式依赖）**：
     若业务确需提前把计算图/核函数下发至 GPU 队列并等待主机信号触发，应使用驱动级 `cuStreamWaitValue32`（等待主机写入 `h2d_go == 1` 后由 GPU 命令处理器放行后续核函数，而非让 SM 上的核函数空转占坑！），并在 `producer` 与 `consumer` 之间使用同流串行（或 Hopper+ PDL `cudaTriggerProgrammaticLaunchCompletion`）建立严格依赖。这样即使在 `CUDA_DEVICE_MAX_CONNECTIONS=1` 下也不会饥饿，且零浪费 SM 算力。
{% enddetails %}
