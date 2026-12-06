标准 C++ 呈现了一种理想化视图：即线程间的同步开销是均匀且低廉的。

CUDA C++ 则截然不同：随着线程在硬件拓扑上距离变远，线程间的同步开销会显著增长。在同一个线程块（Thread Block）内的线程之间，同步开销非常低；而在跨越多块 GPU 与 CPU 的整个系统中任意线程之间，同步开销则非常高昂。

为了刻画这种非均匀且并不总是低廉的线程同步开销，CUDA C++ 在 `cuda::` 命名空间中通过**线程作用域（Thread Scopes）**扩展了标准 C++ 的内存模型与并发设施，并在默认情况下完整保留了标准 C++ 的语法与语义。

## 5.8.1 线程作用域（Thread Scopes）

**线程作用域（Thread Scope）**指定了哪些线程可以使用诸如 `cuda::atomic` 或 `cuda::barrier` 等同步原语彼此进行同步。

```cpp
namespace cuda {

enum thread_scope {
  thread_scope_system,
  thread_scope_device,
  thread_scope_block,
  thread_scope_thread
};

}  // namespace cuda
```

### 5.8.1.1 作用域关系（Scope Relationships）

程序中的每个线程都通过一种或多种线程作用域关系与程序中的其他线程相关联：

- 系统中的每个线程都通过**系统（*system*）**线程作用域与系统中的其他所有线程相关联：`cuda::thread_scope_system`。
- 每个 GPU 线程都通过**设备（*device*）**线程作用域与位于同一 CUDA 设备且处于同一内存同步域（Memory Synchronization Domain）内的其他所有 GPU 线程相关联：`cuda::thread_scope_device`。
- 每个 GPU 线程都通过**线程块（*block*）**线程作用域与位于同一 CUDA 线程块内的其他所有 GPU 线程相关联：`cuda::thread_scope_block`。
- 每个线程都通过**线程（*thread*）**线程作用域与自身相关联：`cuda::thread_scope_thread`。

## 5.8.2 同步原语（Synchronization Primitives）

命名空间 `std::` 与 `cuda::std::` 中的类型，与命名空间 `cuda::` 中以 `cuda::thread_scope_system` 作用域实例化的对应类型具有完全相同的行为。

## 5.8.3 原子性（Atomicity）

一个原子操作在其指定的作用域上是原子的（Atomic），当且仅当满足以下任一条件：

- 它指定了除 `cuda::thread_scope_system` 之外的其他作用域，**或者**
- 它指定的作用域为 `cuda::thread_scope_system`，**且**满足以下任一子条件：
  - 该操作作用于系统分配内存（System Allocated Memory）中的对象，且 `pageableMemoryAccess` 为 `1` `[0,1]`，**或者**
  - 该操作作用于托管内存（Managed Memory）中的对象，且 `concurrentManagedAccess` 为 `1` `[1]`，**或者**
  - 该操作作用于映射内存（Mapped Memory）中的对象，且 `hostNativeAtomicSupported` 为 `1`，**或者**
  - 该操作是一次加载（Load）或存储（Store）操作，作用于映射内存中自然对齐（Naturally-Aligned）且大小为 `1`、`2`、`4`、`8` 或 `16` 字节的对象 `[2]`，**或者**
  - 该操作作用于 GPU 内存中的对象，仅由 GPU 线程访问，**且**满足以下任一项：
    - 每个发起访问的源设备 `srcDev` 与对象所在的目标 GPU `dstDev` 之间，调用 `cudaDeviceGetP2PAttribute(&val, cudaDevP2PAttrNativeAtomicSupported, srcDev, dstDev)` 得到的 `val` 为 `1` `[1]`，**或者**
    - 仅有来自单个 GPU 的 GPU 线程并发访问该对象。

> **注（Note）**
>
> - `[0]` 如果 `PageableMemoryAccessUsesHostPagetables` 为 `0`，则对内存映射文件（Memory Mapped File）或 `hugetlbfs` 分配区域的原子操作不具备原子性。
> - `[1]` 在上述情形下，系统作用域张量归约操作（System-Scope Tensor Reduction Operations）仅在 `hostNativeAtomicSupported` 为 `1` 时才在系统作用域上具备原子性。系统作用域张量归约操作包括 PTX `{multimem.}cp.reduce.async.bulk.tensor.relaxed.sys` 指令族，以及将其暴露给 C++ 的 API（例如 `cuda::ptx::cp_reduce_async_bulk_tensor`）。
> - `[2]` 如果 `hostNativeAtomicSupported` 为 `0`，则作用于系统分配内存或映射内存中自然对齐的 16 字节宽对象的系统作用域原子加载或存储操作需要底层系统硬件支持。NVIDIA 尚未发现缺乏此支持的系统，且目前不存在用于检测此类系统的 CUDA API 查询接口。

关于系统分配内存、托管内存、映射内存、CPU 内存及 GPU 内存的更多信息，请参阅本指南的相关章节。

## 5.8.4 数据竞争（Data Races）

对 ISO/IEC IS 14882（C++ 标准）的 `intro.races` 第 21 段作如下修订：

> 如果一次程序执行包含两个潜在并发的冲突动作（Potentially Concurrent Conflicting Actions），其中至少有一个在**包含执行另一操作的线程的作用域上**不是原子的，且两者之间不存在先行发生（Happens Before）关系，则该程序执行包含数据竞争（Data Race）——下文所述的信号处理程序特殊情形除外。任何此类数据竞争都会导致未定义行为（Undefined Behavior）。[…]

对 ISO/IEC IS 14882（C++ 标准）的 `thread.barrier.class` 第 4 段作如下修订：

> 4. 对 `barrier` 成员函数（析构函数除外）的并发调用不会引入数据竞争，**其效果如同它们是原子操作一样**。[…]

对 ISO/IEC IS 14882（C++ 标准）的 `thread.latch.class` 第 2 段作如下修订：

> 2. 对 `latch` 成员函数（析构函数除外）的并发调用不会引入数据竞争，**其效果如同它们是原子操作一样**。[…]

对 ISO/IEC IS 14882（C++ 标准）的 `thread.sema.cnt` 第 3 段作如下修订：

> 3. 对 `counting_semaphore` 成员函数（析构函数除外）的并发调用不会引入数据竞争，**其效果如同它们是原子操作一样**。

对 ISO/IEC IS 14882（C++ 标准）的 `thread.stoptoken.intro` 第 5 段作如下修订：

> 对函数 `request_stop`、`stop_requested` 与 `stop_possible` 的调用不会引入数据竞争，**其效果如同它们是原子操作一样**。[…]

对 ISO/IEC IS 14882（C++ 标准）的 `atomics.fences` 第 2 至第 4 段作如下修订：

> 一个释放栅栏（Release Fence）$A$ 与一个获取栅栏（Acquire Fence）$B$ 构成同步于（Synchronizes With）关系，当且仅当存在作用于某个原子对象 $M$ 的原子操作 $X$ 与 $Y$，使得 $A$ 按顺序先于（Sequenced Before）$X$，$X$ 修改了 $M$，$Y$ 按顺序先于 $B$，且 $Y$ 读取了 $X$ 写入的值，或读取了当假定 $X$ 为释放操作时以 $X$ 为首的假想释放序列（Hypothetical Release Sequence）中任一副作用写入的值，**并且每个操作（$A$、$B$、$X$ 与 $Y$）所指定的作用域都包含执行其余每个操作的线程**。
>
> 一个释放栅栏 $A$ 与一个对原子对象 $M$ 执行获取操作（Acquire Operation）的原子操作 $B$ 构成同步于关系，当且仅当存在原子操作 $X$，使得 $A$ 按顺序先于 $X$，$X$ 修改了 $M$，且 $B$ 读取了 $X$ 写入的值，或读取了当假定 $X$ 为释放操作时以 $X$ 为首的假想释放序列中任一副作用写入的值，**并且每个操作（$A$、$B$ 与 $X$）所指定的作用域都包含执行其余每个操作的线程**。
>
> 一个对原子对象 $M$ 执行释放操作（Release Operation）的原子操作 $A$ 与一个获取栅栏 $B$ 构成同步于关系，当且仅当存在作用于 $M$ 的某个原子操作 $X$，使得 $X$ 按顺序先于 $B$，且 $X$ 读取了 $A$ 写入的值，或读取了以 $A$ 为首的释放序列中任一副作用写入的值，**并且每个操作（$A$、$B$ 与 $X$）所指定的作用域都包含执行其余每个操作的线程**。

## 5.8.5 示例：消息传递（Example: Message Passing）

下例展示了 Block `0` 中的一个线程如何通过标志变量 `f`，将写入变量 `x` 的消息传递给 Block `1` 中的一个线程：

| 执行角色 | 代码片段 |
| --- | --- |
| **Initially（初始状态）** | `int x = 0, f = 0;` |
| **Thread 0 Block 0（生产者）** | 写入 `x = 42` 并以设备作用域释放写入 `flag` |
| **Thread 0 Block 1（消费者）** | 以设备作用域获取轮询 `flag` 后断言 `x == 42` |

**Initially**：

```cpp
int x = 0, f = 0;
```

**Thread 0 Block 0**：

```cpp
x = 42;
cuda::atomic_ref<int, cuda::thread_scope_device> flag(f);
flag.store(1, memory_order_release);
```

**Thread 0 Block 1**：

```cpp
cuda::atomic_ref<int, cuda::thread_scope_device> flag(f);
while(flag.load(memory_order_acquire) != 1);
assert(x == 42);
```

在上一示例的如下变体中，两个线程在缺乏有效同步的情况下并发访问了对象 `f`，从而导致了**数据竞争（Data Race）**并表现为**未定义行为（Undefined Behavior）**：

| 执行角色 | 代码片段 |
| --- | --- |
| **Initially（初始状态）** | `int x = 0, f = 0;` |
| **Thread 0 Block 0（生产者）** | 使用过窄的 `thread_scope_block` 执行释放存储（UB） |
| **Thread 0 Block 1（消费者）** | 使用 `thread_scope_device` 执行获取加载（UB） |

**Initially**：

```cpp
int x = 0, f = 0;
```

**Thread 0 Block 0**：

```cpp
x = 42;
cuda::atomic_ref<int, cuda::thread_scope_block> flag(f);
flag.store(1, memory_order_release); // UB: data race
```

**Thread 0 Block 1**：

```cpp
cuda::atomic_ref<int, cuda::thread_scope_device> flag(f);
while(flag.load(memory_order_acquire) != 1); // UB: data race
assert(x == 42);
```

尽管作用于 `f` 的两次内存操作——存储（Store）与加载（Load）——本身都是原子操作，但该存储操作的作用域是“线程块作用域（Block Scope）”。由于该存储由 Block 0 的 Thread 0 执行，其作用域仅包含 Block 0 中的其他所有线程。然而，执行加载操作的线程位于 Block 1，即它并未被 Block 0 所执行的存储操作的作用域所包含。这导致该存储与加载之间不再构成“原子”关系，从而引入了数据竞争。

更多示例请参阅 PTX 内存一致性模型石蕊测试（PTX Memory Consistency Model Litmus Tests）。

---

## 5.8.6 扩展规范：PTX 内存一致性模型完整语义参考

CUDA C++ 内存模型在底层直接映射到 **PTX 内存一致性模型（PTX Memory Consistency Model）**。为了完整衔接 5.8.1–5.8.5 节中的高层 C++ 规则与 Hopper/Blackwell 架构上的底层硬件行为，本节补充汇总 PTX 作用域扩展、`cuda::memory_order` 语义、形式化排序公理、代理排序（Proxy Ordering）以及 `volatile` 的严格语义边界。

### 5.8.6.1 完整线程作用域层级（含 Cluster 作用域）

自 PTX 7.8 与计算能力 9.0（Hopper）引入线程块簇（Thread Block Cluster）与分布式共享内存（DSMEM）起，PTX 与 `libcu++`（`cuda::thread_scope_cluster`）在 `block` 与 `device` 之间扩展了簇级作用域，形成五级完整作用域层级：

| CUDA C++ 作用域 | PTX 作用域限定符 | 覆盖线程集合 | 典型对应硬件一致性边界 |
| --- | --- | --- | --- |
| `cuda::thread_scope_thread` | （仅单线程程序序） | 仅当前线程自身 | 线程私有寄存器 / LSU 局部序 |
| `cuda::thread_scope_block` | `.cta` | 同一线程块（CTA）内的全部线程 | 单个 SM 的统一 L1 / 共享内存（SMEM） |
| `cuda::thread_scope_cluster`（CC 9.0+ / PTX 7.8+） | `.cluster` | 同一线程块簇（Cluster）内的全部 CTA 线程 | GPC 内 SM 互联与分布式共享内存（DSMEM） |
| `cuda::thread_scope_device` | `.gpu` | 同一 CUDA 设备且同一内存同步域内的全部 GPU 线程 | 全 GPU 共享统一 L2 缓存一致性点（PoC） |
| `cuda::thread_scope_system`（`std::` / `cuda::std::` 默认） | `.sys` | 整个系统中全部 CPU 与 GPU 线程（含跨同步域） | NVLink / PCIe / NVLink-C2C 系统互连与主机内存 |

### 5.8.6.2 `cuda::atomic` 与 `cuda::memory_order` 语义映射

`cuda::atomic<T, Scope>` 与 `cuda::atomic_ref<T, Scope>` 支持标准 C++ 的内存序枚举（`cuda::memory_order`），在 PTX 层面映射到不同强度的内存访问修饰符与栅栏指令：

| `cuda::memory_order` | 适用操作 | 对应 PTX 语义与指令模式 | 内存序保证 |
| --- | --- | --- | --- |
| `memory_order_relaxed` | Load / Store / RMW | `.relaxed.<scope>`（强操作，无释获取序） | 仅保证单地址原子性与一致性序（Coherence Order），不建立跨线程 `synchronizes-with` 关系 |
| `memory_order_acquire` | Load / RMW / Fence | `.acquire.<scope>` 或 `fence.acquire.<scope>` | 禁止该操作**之后**的读写被重排到该操作之前；与匹配的 Release 配对建立 `synchronizes-with` |
| `memory_order_release` | Store / RMW / Fence | `.release.<scope>` 或 `fence.release.<scope>` | 禁止该操作**之前**的读写被重排到该操作之后；使此前所有可见写入在目标作用域内对匹配 Acquire 可见 |
| `memory_order_acq_rel` | RMW / Fence | `.acq_rel.<scope>` 或 `fence.acq_rel.<scope>` | 同时具备 Acquire 与 Release 双向屏障语义 |
| `memory_order_seq_cst` | Load / Store / RMW / Fence | `fence.sc.<scope>` + 强访存指令（PTX 无独立 `.sc` 访存后缀） | 在 `acq_rel` 基础上，为所有彼此作用域相互包含的 `seq_cst` 操作维护单一全局全序，禁止 Store-Load 重排 |

> **注**：标准 C++ 中的 `memory_order_consume` 在 CUDA C++ 中与主流编译器一致，会被强化并等价降级实现为 `memory_order_acquire`。

### 5.8.6.3 形式化公理：Happens-Before、Coherence Order 与 Cumulativity

PTX 内存一致性模型通过以下核心偏序与全序公理定义合法的内存观测结果：

1. **程序序（Program Order, $\xrightarrow{\text{po}}$）**：同一线程内指令按控制流依次执行的顺序。
2. **强操作与道德强关系（Strong & Morally Strong Operations）**：
   - 普通非原子访问在 PTX 中为**弱操作（Weak Operation，`.weak`）**；显式带有 `.relaxed`、`.acquire`、`.release`、`.acq_rel` 修饰的访问与原子指令为**强操作（Strong Operation）**。
   - 两个作用于同一内存地址的操作 $A$ 与 $B$ 满足**道德强（Morally Strong）**关系，当且仅当二者均为强操作、位于同一内存代理（或经代理栅栏桥接），且**二者的作用域相互包含对方的执行线程**（即 $\text{scope}(A) \ni \text{thread}(B) \land \text{scope}(B) \ni \text{thread}(A)$）。若作用域不对称（如 5.8.5 节第二个示例），则不构成道德强关系，进而触发数据竞争。
3. **一致性序（Coherence Order, $\xrightarrow{\text{co}}$）**：对任意单个内存地址的所有写入（及覆盖该地址的写操作），在道德强操作观测下存在严格全序；不允许出现读回旧值或写序环路（Coherence-WW / WR / RW / RR 公理）。
4. **同步于与因果序（Synchronizes-With $\xrightarrow{\text{sw}}$ & Causality Order / Happens-Before $\xrightarrow{\text{hb}}$）**：
   - 当道德强的 Release 操作（或经 Release Fence 修饰的强写）写入的值被道德强的 Acquire 操作（或经 Acquire Fence 修饰的强读）观测到时，建立 $A \xrightarrow{\text{sw}} B$。
   - **因果序（Causality Order）**是程序序（$\xrightarrow{\text{po}}$）与同步于关系（$\xrightarrow{\text{sw}}$）的传递闭包：若写入 $W$ 因果先于读取 $R$（$W \xrightarrow{\text{hb}} R$），则 $R$ 不得观测到一致性序上早于 $W$ 的旧值。
5. **累积性（Cumulativity）**：
   - 若线程 $T_1$ 写入 $x$ 并通过释放-获取与线程 $T_2$ 同步（例如在 `.gpu` 作用域内），随后线程 $T_2$ 又在更宽的作用域（例如 `.sys`）上与线程 $T_3$（如 CPU 线程）执行释放-获取同步，则 $T_2$ 的释放操作具有**累积性**：不仅确保 $T_2$ 自身写入对 $T_3$ 可见，也保证 $T_1$ 此前对 $T_2$ 已可见的写入 $x$ 传递性地对 $T_3$ 可见。
   - 自 CC 9.0 引入内存同步域（Memory Synchronization Domains，见 4.16 节）后，同一 GPU 上分属不同同步域的核函数之间的累积性不再由 `.gpu` 覆盖，必须使用 `.sys` 作用域栅栏维持。

### 5.8.6.4 代理排序（Proxy Ordering）

现代 GPU 硬件内部存在多条独立访问同一物理内存的硬件数据通路，PTX 内存模型将其抽象为不同的**内存代理（Memory Proxy）**：

| 代理类型（Proxy） | 涵盖的硬件路径与典型指令 | 跨代理桥接栅栏（Proxy Fence） |
| --- | --- | --- |
| **通用代理（Generic Proxy）** | 普通 `ld` / `st` / `atom` / `red`、LDGSTS（`cp.async`）、STAS/REDAS | 默认代理；其余代理需经专属代理栅栏与通用代理建立定序 |
| **异步代理（Async Proxy）** | TMA 块异步传输（`cp.async.bulk.*`）、Hopper/Blackwell 异步张量核指令（`wgmma.mma_async.*`、`tcgen05.*`） | `fence.proxy.async`（`.shared::cta` / `.shared::cluster` / `.global`）；C++ 包装：`cuda::ptx::fence_proxy_async` |
| **张量映射代理（TensorMap Proxy）** | TMA 指令读取全局内存中的 `CUtensorMap` 描述符 | `fence.proxy.tensormap::generic.release.<scope>` 与 `.acquire.<scope>` |
| **纹理/表面代理（Texture / Surface Proxy）** | 纹理采样（`tex.*`）与表面读写（`suld.*` / `sust.*`） | `fence.proxy.texture` / `fence.proxy.surface` |
| **虚拟别名代理（Alias Proxy）** | 通过 `cuMemMap` 将同一物理分配映射到多个不同虚拟地址（见 4.18 节） | `fence.proxy.alias`（`cuda::ptx::fence_proxy_alias`） |
| **计算织物代理（Fabric Proxy）** | 经计算织物传输引擎执行的远端 Put/Get（见 4.19 节） | `cuda::ptx::fence_proxy_generic_fabric_alias`（Release + Acquire） |

**核心规则**：同一代理内的普通内存序与栅栏（如 `__syncthreads()`、`cuda::atomic_thread_fence`）**无法**在两个不同代理的访问之间建立先行发生关系。例如，当线程通过通用代理向共享内存写入数据后，必须先执行 `fence.proxy.async.shared::cta`（再配合 CTA 同步），后续 TMA（异步代理）才能保证读到最新写入的数据；反之，在普通存储初始化全局内存后改用 TMA 异步存储覆盖同一区域时，也必须通过 `fence.proxy.async.global` 阻止跨代理写写重排。

### 5.8.6.5 `volatile` 限定符语义

在 CUDA C++ 中，保留 `volatile` 关键字仅用于兼容 ISO C++，其在 GPU 并发编程中具有严格的局限性（详见 5.3.10.4.3 节）：

1. **非原子且无内存序保证**：对 `volatile` 对象的读写不是原子操作，会编译为一条或多条 `ld.volatile` / `st.volatile` 指令；这些指令**不保证**内存操作的相对顺序（不提供 `release`/`acquire` 语义，无法阻止周围普通读写与其发生重排），也**不保证**硬件实际执行的访存次数与 PTX 指令数一致。
2. **禁止用于线程间同步**：在 CUDA C++ 内存模型下，使用 `volatile` 进行跨线程/跨线程块同步会构成数据竞争（未定义行为）；而且 `ld.volatile`/`st.volatile` 往往强制绕过 L1 缓存直达更高层级，性能反而不如精确限定作用域的 `cuda::atomic` / `cuda::atomic_ref`。
3. **禁止用于 MMIO**：由于不保证访存次数严格守恒，内存映射 I/O（MMIO）寄存器访问应使用内联 PTX 的 `ld.relaxed.mmio.sys` / `st.relaxed.mmio.sys` 指令，而非 `volatile`。

跨线程消息传递应始终使用带显式作用域与内存序的原子原语（例如 `cuda::atomic_ref<int, cuda::thread_scope_device>` 配合 `memory_order_release` / `memory_order_acquire`，参见 5.8.5 节）。
