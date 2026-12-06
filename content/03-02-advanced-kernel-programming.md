本章首先更深入地剖析 NVIDIA GPU 的硬件模型，随后介绍 CUDA 核函数（Kernel）代码中旨在提升性能的一系列高级特性。本章将引入与线程作用域（Thread Scope）、异步执行以及相关同步原语有关的核心概念。这些概念性讨论为理解核函数代码中的高级性能优化特性奠定了必要基础。

关于其中部分特性的详尽说明，请参阅本编程指南下一部分的专门章节：

- 本章引入的高级同步原语，将在第 4.11 节与第 4.12 节中完整展开。
- 本章引入的异步数据拷贝（包括张量内存加速器 TMA），将在第 4.13 节中完整展开。

## 3.2.1. 使用 PTX

**并行线程执行指令集（Parallel Thread Execution，PTX）**是 CUDA 用于抽象底层硬件指令集架构（ISA）的虚拟机指令集架构，此前已在第 1.3.3 节中介绍。直接编写 PTX 代码是一种高度进阶的优化技术，对绝大多数开发者而言并无必要，应被视为最后手段。尽管如此，在特定应用中，直接编写 PTX 所提供的细粒度控制仍能带来可观的性能提升。这类场景通常出现在对性能极度敏感的代码路径中——即便百分之零点几的性能提升也能产生显著收益。所有可用的 PTX 指令均收录于《PTX ISA》官方文档中。

**`cuda::ptx` 命名空间**

在代码中直接使用 PTX 的一种方式，是调用 libcu++ 库提供的 `cuda::ptx` 命名空间。该命名空间提供了一组直接映射到 PTX 指令的 C++ 函数，从而简化了在 C++ 应用中使用 PTX 指令的流程。更多信息请参阅 `cuda::ptx` 命名空间文档。

**内联 PTX（Inline PTX）**

另一种在代码中嵌入 PTX 的方式是使用内联 PTX（Inline PTX）。该方法的详细用法请参阅对应的内联 PTX 文档，其形式非常类似于在 CPU 上编写内联汇编代码。

## 3.2.2. 硬件实现

流式多处理器（Streaming Multiprocessor，SM，参见“GPU 硬件模型”）旨在并发执行数百个线程。为了高效管理如此庞大的线程数量，SM 采用了一种独特的并行计算模型，称为**单指令多线程（Single-Instruction, Multiple-Thread，SIMT）**，详见“SIMT 执行模型”一节。指令采用流水线化执行，在单个线程内部挖掘指令级并行（ILP），同时通过“硬件多线程”一节所述的同步硬件多线程机制充分发掘大规模线程级并行（TLP）。与 CPU 核心不同，SM 按序发射（in-order issue）指令，不执行分支预测（branch prediction）或推测执行（speculative execution）。

“SIMT 执行模型”与“硬件多线程”两节描述所有设备共有的 SM 架构特性；关于不同计算能力（Compute Capability）设备的具体参数差异，请参阅“计算能力（Compute Capabilities）”一节。

NVIDIA GPU 架构采用小端序（little-endian）数据表示。

### 3.2.2.1. SIMT 执行模型

每个 SM 以 32 个并行线程为一组来创建、管理、调度和执行线程，这样的一组线程称为一个 **Warp（线程束）**。构成同一个 Warp 的各个线程从相同的程序地址共同启动，但各自拥有独立的指令地址计数器（PC）和寄存器状态，因此可以自由地产生分支并独立执行。*warp* 一词源自纺织业中的“经线”——人类最早的并行线束技术。**半线程束（half-warp）**指一个 Warp 的前半部分或后半部分（16 个线程）；**四分之一线程束（quarter-warp）**指一个 Warp 的第一、第二、第三或第四个四分之一部分（8 个线程）。

一个 Warp 每次执行一条公共指令，因此当 Warp 内全部 32 个线程沿相同的执行路径行进时，能够达到最高执行效率。如果 Warp 内的线程因依赖数据的条件分支而发生**分支发散（branch divergence）**，Warp 会依次串行执行每一条被采纳的分支路径，并在执行某条路径时禁用（屏蔽）不处于该路径上的线程。分支发散仅发生在单个 Warp 内部；不同的 Warp 之间完全独立执行，无论它们执行的是相同还是互不相交的代码路径。

SIMT 架构在“单条指令控制多个处理单元”这一点上类似于 SIMD（单指令多数据）向量组织方式。二者的一项关键区别在于：SIMD 向量架构会将 SIMD 宽度直接暴露给软件层，而 SIMT 指令则描述单个线程的执行与分支行为。与 SIMD 向量机相比，SIMT 使程序员既可以为独立的标量线程编写线程级并行代码，也可以为协同工作的线程编写数据并行代码。就程序正确性而言，程序员基本上可以忽略 SIMT 的底层行为；然而，若要获得大幅度的性能提升，则应精心组织代码结构，尽量减少同一 Warp 内线程发生分支发散的频率。在工程实践中，这类似于缓存行（cache line）的角色：设计正确性时可以安全地忽略缓存行大小，但追求峰值性能时必须在代码与数据布局中将其纳入考量。相比之下，传统向量架构要求软件显式地将访存合并为向量操作并手动管理分支掩码。

#### 3.2.2.1.1. 独立线程调度（Independent Thread Scheduling）

在计算能力低于 7.0 的 GPU 上，同一 Warp 内的全部 32 个线程共享单个程序计数器（PC），并配合一个活动掩码（active mask）来指明当前 Warp 中处于活动状态的线程。因此，同一 Warp 内处于发散区域或不同执行状态的线程无法互相发送信号或交换数据；依赖锁（lock）或互斥量（mutex）保护细粒度共享数据的算法，可能会因竞争线程恰好落在同一 Warp 内而导致死锁。

在计算能力 7.0 及以上的 GPU 上，**独立线程调度（Independent Thread Scheduling）**允许所有线程之间实现完全并发，而不再受限于是否属于同一个 Warp。借助独立线程调度，GPU 为每个线程维护独立的执行状态（包括各自的程序计数器与调用栈），并能够以单线程粒度让出执行权（yield），以更充分地利用执行资源，或允许一个线程等待另一个线程产生的数据。硬件调度优化器会动态决定如何将同一 Warp 内的活动线程重新聚合到 SIMT 执行单元中。这既保留了历代 NVIDIA GPU 的高吞吐 SIMT 执行效率，又提供了高得多的灵活性：线程现在可以在**子 Warp（sub-warp）粒度**上发生发散并重新汇聚。

独立线程调度可能会破坏此前依赖隐式**Warp 同步（warp-synchronous）**行为的旧代码。所谓 *warp-synchronous* 代码，是指假设同一 Warp 内的线程在每一条指令上都严格锁步（lockstep）执行的代码；然而，子 Warp 粒度的发散与重汇聚能力使这一假设不再成立，可能导致实际参与某段代码的线程集合与预期不符。凡是为计算能力 7.0 之前 GPU 开发的隐式 Warp 同步代码（例如无同步原语的 Warp 内归约），都应当重新审视以确保兼容性。开发者应使用 `__syncwarp()` 对这类代码进行显式同步，从而保证在所有代际的 GPU 上均具有正确行为。

<div class="callout" markdown="1">
**注意（Note）**

- Warp 中参与执行当前指令的线程称为**活动线程（active threads）**，而未参与当前指令的线程称为**非活动线程（inactive / disabled threads）**。线程变为非活动状态的原因可能有多种：先于同一 Warp 的其他线程提前退出、进入了与 Warp 当前正在执行的路径不同的分支路径，或者属于线程总数不是 Warp 大小整数倍的线程块中末尾多余的槽位。
- 如果一个 Warp 执行的**非原子（non-atomic）指令**中，有多个线程向全局内存或共享内存中的同一地址执行写操作，则实际串行化写入该位置的次数可能因设备计算能力而异；但在所有计算能力上，最终由哪一个线程完成最后一次写入都是**未定义（undefined）**的。
- 如果一个 Warp 执行的**原子（atomic）指令**中，有多个线程对全局内存中的同一地址执行读-改-写（read-modify-write）操作，则每一次针对该地址的读-改-写都会发生并且全部串行化执行，但它们发生的先后顺序是**未定义（undefined）**的。
</div>

### 3.2.2.2. 硬件多线程（Hardware Multithreading）

当一个 SM 被分配了一个或多个线程块（Thread Block）来执行时，SM 会将这些线程块划分为若干个 Warp，每个 Warp 由**线程束调度器（Warp Scheduler）**负责调度执行。线程块划分为 Warp 的方式始终固定不变：每个 Warp 包含连续递增的线程 ID，其中第一个 Warp 包含线程 0（关于线程 ID 如何对应到线程块内多维线程索引，请参阅“线程层次结构”一节）。

一个线程块中 Warp 的总数定义如下：

$$
\operatorname{ceil}\left(\frac{T}{W_{\text{size}}}, 1\right)
$$

其中：

- $T$ 表示每个线程块中的线程数量；
- $W_{\text{size}}$ 表示 Warp 大小，等于 32；
- $\operatorname{ceil}(x, y)$ 表示将 $x$ 向上取整至最接近的 $y$ 的整数倍。

![图 22：一个线程块被划分为每组 32 个线程的 Warp（线束）。](/assets/images/warps-in-a-block.png)

*图 22：一个线程块被划分为每组 32 个线程的 Warp。*

SM 所处理的每个 Warp 的执行上下文（程序计数器、寄存器等）在其整个生命周期内都常驻片上（on-chip）。因此，在 Warp 之间进行上下文切换**不产生任何开销**。在每一个指令发射周期，Warp 调度器都会挑选一个其活动线程已准备好执行下一条指令的 Warp，并将该指令发射给这些线程执行。

每个 SM 拥有一组 32 位寄存器（在各个 Warp 之间划分）以及一块共享内存（在各个线程块之间划分）。对于给定的核函数，一个 SM 上能够同时驻留并并发处理的线程块数量与 Warp 数量，取决于该核函数所消耗的寄存器与共享内存数量，以及该 SM 上可用的寄存器与共享内存总量。此外，每个 SM 还存在最大驻留线程块数和最大驻留 Warp 数的硬件上限。这些上限以及 SM 可用的寄存器和共享内存容量均取决于设备的计算能力，具体数值列于“计算能力”一节。如果单个 SM 上可用的资源甚至不足以容纳至少一个线程块，则该核函数将启动失败。确定单个线程块所分配的寄存器与共享内存总量的方法，详见“占用率（Occupancy）”一节。

### 3.2.2.3. 异步执行特性

近几代 NVIDIA GPU 引入了片上异步执行能力，以实现数据搬运、计算与同步之间更充分的重叠。这些能力允许在 GPU 核函数代码中发起的某些操作，与同一线程块内的其他 GPU 代码异步执行。请注意，不要将此类异步执行与第 2.5 节讨论的异步 CUDA API（如流与 `cudaMemcpyAsync`）相混淆——后者实现的是不同核函数启动之间、内存拷贝之间或 GPU 与 CPU 之间的异步操作。

- **计算能力 8.0（NVIDIA Ampere GPU 架构）**引入了硬件加速的全局内存到共享内存异步数据拷贝，以及异步屏障（参见《NVIDIA A100 Tensor Core GPU 架构白皮书》）。设备是否支持硬件加速异步数据拷贝可通过 `cuda::arch_traits` 的 `cp_async_supported` 字段查询。
- **计算能力 9.0（NVIDIA Hopper GPU 架构）**进一步扩展了异步执行特性，引入了**张量内存加速器（Tensor Memory Accelerator，TMA）**单元——可在全局内存与共享内存之间双向传输大块数据及多维张量——以及异步事务屏障（asynchronous transaction barriers）和异步矩阵乘累加（MMA）操作（详见《Hopper Architecture in Depth》技术博客）。设备是否支持 TMA 可通过 `cuda::arch_traits` 的 `tma_supported` 字段查询。

CUDA 提供了可由设备端线程调用的 API 来使用这些特性。**异步编程模型**定义了异步操作相对于 CUDA 线程的行为语义。

**异步操作（asynchronous operation）**是由某个 CUDA 线程发起、但如同由另一个独立线程异步执行的操作，我们将这个概念上的执行实体称为**异步线程（async thread）**。在良构（well-formed）的程序中，一个或多个 CUDA 线程会与该异步操作进行同步；参与同步的 CUDA 线程并不要求包含当初发起该异步操作的那个线程。每个异步线程始终与其发起者 CUDA 线程相关联。

异步操作使用同步对象（可以是**屏障 Barrier** 或**流水线 Pipeline**）来发出完成信号。这些同步对象将在“高级同步原语”一节中详细说明，而它们在执行异步内存操作中的作用将在“异步数据拷贝”一节中展示。

#### 3.2.2.3.1. 异步线程与异步代理（Async Thread and Async Proxy）

异步操作访问内存的方式可能与常规操作不同。为了区分这些不同的内存访问路径，CUDA 引入了**异步线程（async thread）**、**通用代理（generic proxy）**和**异步代理（async proxy）**三个概念。常规内存操作（load 与 store）通过通用代理（generic proxy）执行。部分异步指令（例如 `LDGSTS` 以及 `STAS`/`REDAS`）被建模为**在通用代理中运行的异步线程**；而另一些异步指令（例如借助 TMA 执行的批量异步拷贝，以及部分 Tensor Core 指令如 `tcgen05.*`、`wgmma.mma_async.*`）则被建模为**在异步代理中运行的异步线程**。

- **在通用代理中运行的异步线程**：当异步操作被发起时，它会关联到一个不同于发起者 CUDA 线程的异步线程。在程序序中**早于（preceding）**该异步操作、且访问同一地址的通用代理（常规）读写操作，保证排在该异步操作之前完成；然而，**晚于（subsequent）**该异步操作、访问同一地址的常规读写操作，在异步线程完成之前不保证维持先后顺序，因此可能引发数据竞争（race condition）。
- **在异步代理中运行的异步线程**：当异步操作被发起时，它同样关联到一个不同于发起者 CUDA 线程的异步线程。此时，针对同一地址的**先前（prior）与后续（subsequent）**常规读写操作，均不保证与该异步操作维持内存顺序。必须使用**代理栅栏（proxy fence）**在不同的代理之间进行同步，以确保正确的内存序。“使用张量内存加速器（TMA）”一节将展示如何利用代理栅栏来保证 TMA 异步拷贝的正确性。

关于这些概念的更多细节，请参阅《PTX ISA》文档。

## 3.2.3. 线程作用域（Thread Scopes）

CUDA 线程构成了一个**线程层次结构（Thread Hierarchy）**，善用这一层次结构对于编写既正确又高性能的 CUDA 核函数至关重要。在该层次结构中，内存操作的可见性（visibility）与同步范围并不均一。为刻画这种非均一性，CUDA 编程模型引入了**线程作用域（Thread Scope）**的概念。线程作用域定义了哪些线程能够观察到某个线程的读/写操作，同时也规定了哪些线程可以通过原子操作和屏障等同步原语相互同步。每一种作用域在内存层次结构中都对应一个**一致性点（Point of Coherency）**。

线程作用域既暴露在 CUDA PTX 中，也作为扩展提供于 libcu++ 库中。下表定义了所有可用的线程作用域：

| CUDA C++ 线程作用域 | CUDA PTX 线程作用域 | 说明 | 内存层次结构中的一致性点 |
| --- | --- | --- | --- |
| `cuda::thread_scope_thread` | （无） | 内存操作仅对当前本地线程可见。 | — |
| `cuda::thread_scope_block` | `.cta` | 内存操作对同一线程块内的其他线程可见。 | L1 |
| （无独立枚举对应） | `.cluster` | 内存操作对同一线程块簇（Thread Block Cluster）内的其他线程可见。 | L2 |
| `cuda::thread_scope_device` | `.gpu` | 内存操作对同一 GPU 设备内的其他线程可见。 | L2 |
| `cuda::thread_scope_system` | `.sys` | 内存操作对同一系统内的其他线程（CPU、其他 GPU）可见。 | L2 + 互联缓存（connected caches） |

“高级同步原语”与“异步数据拷贝”两节将进一步展示线程作用域的具体用法。

## 3.2.4. 高级同步原语

本节介绍三大类同步原语：

- **作用域原子操作（Scoped Atomics）**：将 C++ 内存序（memory ordering）与 CUDA 线程作用域相结合，以在线程块、线程块簇、设备或系统作用域内实现安全的跨线程通信（参见“线程作用域”）。
- **异步屏障（Asynchronous Barriers）**：将同步拆分为**到达（arrival）**和**等待（wait）**两个阶段，并可用于追踪异步操作的完成进度。
- **流水线（Pipelines）**：对工作进行分阶段编排，协调多缓冲生产者-消费者模式，广泛用于将计算与异步数据拷贝重叠执行。

### 3.2.4.1. 作用域原子操作

第 5.4.5 节概述了 CUDA 中可用的原子函数。本节聚焦于支持 C++ 标准原子内存语义的**作用域原子操作（scoped atomics）**，可通过 libcu++ 库或编译器内建函数（built-in functions）调用。作用域原子操作为在 CUDA 线程层次结构的恰当层级上进行高效同步提供了工具，从而在复杂并行算法中兼顾正确性与性能。

#### 3.2.4.1.1. 线程作用域与内存序

作用域原子操作结合了两个核心概念：

- **线程作用域（Thread Scope）**：定义哪些线程可以观察到该原子操作的效果（参见“线程作用域”）。
- **内存序（Memory Ordering）**：定义该原子操作相对于其他内存操作的排序约束（参见 C++ 标准原子内存语义）。

**CUDA C++ `cuda::atomic` 写法**

```cpp
#include <cuda/atomic>

__global__ void block_scoped_counter() {
    // Shared atomic counter visible only within this block
    __shared__ cuda::atomic<int, cuda::thread_scope_block> counter;

    // Initialize counter (only one thread should do this)
    if (threadIdx.x == 0) {
        counter.store(0, cuda::memory_order_relaxed);
    }
    __syncthreads();

    // All threads in block atomically increment
    int old_value = counter.fetch_add(1, cuda::memory_order_relaxed);

    // Use old_value...
}
```

**内建原子函数（Built-in Atomic Functions）写法**

```cpp
__global__ void block_scoped_counter() {
    // Shared counter visible only within this block
    __shared__ int counter;

    // Initialize counter (only one thread should do this)
    if (threadIdx.x == 0) {
        __nv_atomic_store_n(&counter, 0,
                            __NV_ATOMIC_RELAXED,
                            __NV_THREAD_SCOPE_BLOCK);
    }
    __syncthreads();

    // All threads in block atomically increment
    int old_value = __nv_atomic_fetch_add(&counter, 1,
                                          __NV_ATOMIC_RELAXED,
                                          __NV_THREAD_SCOPE_BLOCK);

    // Use old_value...
}
```

上述示例实现了一个**块级作用域原子计数器（block-scoped atomic counter）**，演示了作用域原子操作的基本要素：

- **共享变量**：借助 `__shared__` 内存，在线程块内所有线程之间共享同一个计数器。
- **原子类型声明**：`cuda::atomic<int, cuda::thread_scope_block>` 创建了一个仅具线程块级可见性的原子整型变量。
- **单线程初始化**：仅由线程 0 执行计数器初始化，避免初始化阶段产生竞争条件。
- **线程块同步**：`__syncthreads()` 确保在继续执行之前，块内所有线程都能看到已完成初始化的计数器。
- **原子递增**：每个线程对计数器执行原子加 1 操作，并获取递增前的旧值。

此处选用 `cuda::memory_order_relaxed`，是因为我们只需要原子性（不可分割的读-改-写），而不需要在不同内存地址之间建立排序约束。对于这种单纯的计数操作，递增发生的顺序不影响正确性。

对于生产者-消费者（producer-consumer）模式，则应使用**获取-释放（acquire-release）语义**来保证正确的内存排序：

**CUDA C++ `cuda::atomic` 写法**

```cpp
__global__ void producer_consumer() {
    __shared__ int data;
    __shared__ cuda::atomic<bool, cuda::thread_scope_block> ready;

    if (threadIdx.x == 0) {
        // Producer: write data then signal ready
        data = 42;
        ready.store(true, cuda::memory_order_release);  // Release ensures data write is visible
    } else {
        // Consumer: wait for ready signal then read data
        while (!ready.load(cuda::memory_order_acquire)) {  // Acquire ensures data read sees the write
            // spin wait
        }
        int value = data;
        // Process value...
    }
}
```

**内建原子函数（Built-in Atomic Functions）写法**

```cpp
__global__ void producer_consumer() {
    __shared__ int data;
    __shared__ bool ready; // Only ready flag needs atomic operations

    if (threadIdx.x == 0) {
        // Producer: write data then signal ready
        data = 42;
        __nv_atomic_store_n(&ready, true,
                            __NV_ATOMIC_RELEASE,
                            __NV_THREAD_SCOPE_BLOCK);  // Release ensures data write is visible
    } else {
        // Consumer: wait for ready signal then read data
        while (!__nv_atomic_load_n(&ready,
                                   __NV_ATOMIC_ACQUIRE,
                                   __NV_THREAD_SCOPE_BLOCK)) {  // Acquire ensures data read sees the write
            // spin wait
        }
        int value = data;
        // Process value...
    }
}
```

#### 3.2.4.1.2. 性能考量

- **使用尽可能窄的作用域**：块级作用域（block-scoped）原子操作远快于系统级作用域（system-scoped）原子操作。
- **优先使用更弱的内存序**：仅在正确性必需时才使用更强的内存序。
- **考虑内存所处位置**：共享内存上的原子操作比全局内存上的原子操作更快。

### 3.2.4.2. 异步屏障（Asynchronous Barriers）

异步屏障与传统的单阶段屏障（如 `__syncthreads()`）的不同之处在于：它将线程通知自己已抵达屏障的操作（**到达，arrival**）与等待其他线程抵达屏障的操作（**等待，wait**）分离开来。这种分离提升了执行效率——线程可以在到达之后、等待之前继续执行与屏障无关的其他运算，从而更高效地利用等待时间。异步屏障既可用于在 CUDA 线程之间实现生产者-消费者模式，也可通过让拷贝操作在完成时向屏障发出完成信号（“arrive on”），实现内存层次结构中的异步数据拷贝。

异步屏障在计算能力 7.0 及以上的设备上可用。计算能力 8.0 及以上的设备为共享内存中的异步屏障提供了**硬件加速**，并在同步粒度上实现了重大突破——支持对线程块内**任意线程子集**进行硬件加速同步。此前的架构仅能对整个 Warp（`__syncwarp()`）或整个线程块（`__syncthreads()`）提供硬件加速同步。

CUDA 编程模型通过 libcu++ 库中符合 ISO C++ 标准的 `cuda::std::barrier` 提供异步屏障。除实现 `std::barrier` 之外，该库还提供了 CUDA 专属扩展，用于指定屏障的线程作用域以优化性能，并暴露了更底层的 `cuda::ptx` API。`cuda::barrier` 可通过友元函数 `cuda::device::barrier_native_handle()` 获取屏障的原生句柄并传递给 `cuda::ptx` 函数，从而实现两者的互操作。此外，CUDA 还为线程块作用域下共享内存中的异步屏障提供了一套原语 API（primitives API）。

下表概览了在不同线程作用域下可用的异步屏障及其能力：

| 线程作用域 | 内存位置 | 允许到达屏障（Arrive） | 允许等待屏障（Wait） | 硬件加速 | CUDA API |
| --- | --- | --- | --- | --- | --- |
| block（线程块） | 本地共享内存 | 允许 | 允许 | 是（8.0+） | `cuda::barrier`, `cuda::ptx`, primitives |
| cluster（线程块簇） | 本地共享内存 | 允许 | 允许 | 是（9.0+） | `cuda::barrier`, `cuda::ptx` |
| cluster（线程块簇） | 远程共享内存 | 允许 | **不允许** | 是（9.0+） | `cuda::barrier`, `cuda::ptx` |
| device（设备） | 全局内存 | 允许 | 允许 | 否 | `cuda::barrier` |
| system（系统） | 全局/统一内存 | 允许 | 允许 | 否 | `cuda::barrier` |

**同步的时间拆分（Temporal Splitting of Synchronization）**

在不使用异步到达-等待屏障的情况下，线程块内的同步通常通过 `__syncthreads()` 或协作组（Cooperative Groups）中的 `block.sync()` 实现：

```cpp
#include <cooperative_groups.h>

__global__ void simple_sync(int iteration_count) {
    auto block = cooperative_groups::this_thread_block();

    for (int i = 0; i < iteration_count; ++i) {
        /* code before arrive */

         // Wait for all threads to arrive here.
        block.sync();

        /* code after wait */
    }
}
```

线程会在同步点（`block.sync()`）被阻塞，直到块内所有线程均抵达该同步点。此外，在同步点之前发生的内存更新保证在同步点之后对块内所有线程可见。

这一传统模式包含三个阶段：

1. 同步**之前**的代码：执行将在同步之后被读取的内存更新。
2. **同步点**。
3. 同步**之后**的代码：可见同步之前发生的所有内存更新。

若改用异步屏障，则按时间拆分的同步模式如下所示：

**CUDA C++ `cuda::barrier` 写法**

```cpp
#include <cuda/barrier>
#include <cooperative_groups.h>

__device__ void compute(float *data, int iteration);

__global__ void split_arrive_wait(int iteration_count, float *data)
{
  using barrier_t = cuda::barrier<cuda::thread_scope_block>;
  __shared__ barrier_t bar;
  auto block = cooperative_groups::this_thread_block();

  if (block.thread_rank() == 0)
  {
    // Initialize barrier with expected arrival count.
    init(&bar, block.size());
  }
  block.sync();

  for (int i = 0; i < iteration_count; ++i)
  {
    /* code before arrive */

    // This thread arrives. Arrival does not block a thread.
    barrier_t::arrival_token token = bar.arrive();

    compute(data, i);

    // Wait for all threads participating in the barrier to complete bar.arrive().
    bar.wait(std::move(token));

    /* code after wait */
  }
}
```

**CUDA C++ `cuda::ptx` 写法**

```cpp
#include <cuda/ptx>
#include <cooperative_groups.h>

__device__ void compute(float *data, int iteration);

__global__ void split_arrive_wait(int iteration_count, float *data)
{
  __shared__ uint64_t bar;
  auto block = cooperative_groups::this_thread_block();

  if (block.thread_rank() == 0)
  {
    // Initialize barrier with expected arrival count.
    cuda::ptx::mbarrier_init(&bar, block.size());
  }
  block.sync();

  for (int i = 0; i < iteration_count; ++i)
  {
    /* code before arrive */

    // This thread arrives. Arrival does not block a thread.
    uint64_t token = cuda::ptx::mbarrier_arrive(&bar);

    compute(data, i);

    // Wait for all threads participating in the barrier to complete mbarrier_arrive().
    while(!cuda::ptx::mbarrier_try_wait(&bar, token)) {}

    /* code after wait */
  }
}
```

**CUDA C 原语（Primitives）写法**

```cpp
#include <cuda_awbarrier_primitives.h>
#include <cooperative_groups.h>

__device__ void compute(float *data, int iteration);

__global__ void split_arrive_wait(int iteration_count, float *data)
{
  __shared__ __mbarrier_t bar;
  auto block = cooperative_groups::this_thread_block();

  if (block.thread_rank() == 0)
  {
    // Initialize barrier with expected arrival count.
    __mbarrier_init(&bar, block.size());
  }
  block.sync();

  for (int i = 0; i < iteration_count; ++i)
  {
    /* code before arrive */

    // This thread arrives. Arrival does not block a thread.
    __mbarrier_token_t token = __mbarrier_arrive(&bar);

    compute(data, i);

    // Wait for all threads participating in the barrier to complete __mbarrier_arrive().
    while(!__mbarrier_try_wait(&bar, token, 1000)) {}

    /* code after wait */
  }
}
```

在这种模式中，同步点被拆分为一个**到达点**（`bar.arrive()`）和一个**等待点**（`bar.wait(std::move(token))`）。线程从第一次调用 `bar.arrive()` 开始参与该 `cuda::barrier`。当线程调用 `bar.wait(std::move(token))` 时，它会被阻塞，直到参与线程累计完成了预期次数（即传递给 `init()` 的预期到达计数）的 `bar.arrive()` 调用。所有参与线程在调用 `bar.arrive()` 之前所做的内存更新，保证在它们调用 `bar.wait(std::move(token))` 之后对所有参与线程可见。注意，调用 `bar.arrive()` 并不会阻塞当前线程，因此该线程可以立即继续执行不依赖于其他线程 `bar.arrive()` 之前内存更新的独立工作。

**到达-等待（arrive and wait）模式**包含五个阶段：

1. 到达**之前**的代码：执行将在等待之后被读取的内存更新。
2. **到达点**：带有隐式内存栅栏（等价于 `cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_block)`）。
3. 到达与等待**之间**的代码（如独立的 `compute(data, i)`）。
4. **等待点**。
5. 等待**之后**的代码：可见到达之前执行的所有内存更新。

关于如何使用异步屏障的完整指南，请参阅“异步屏障（Asynchronous Barriers）”专门章节。

### 3.2.4.3. 流水线（Pipelines）

CUDA 编程模型提供了**流水线（pipeline）**同步对象，作为一种将异步内存拷贝编排为多个阶段的协调机制，便于实现双缓冲（double-buffering）或多缓冲（multi-buffering）的生产者-消费者模式。流水线本质上是一个具有**头部（head）**和**尾部（tail）**的双端队列，按先进先出（FIFO）顺序处理工作：生产者线程向流水线头部提交工作，消费者线程从流水线尾部提取并消费工作。

流水线可通过 libcu++ 库中的 `cuda::pipeline` API 以及底层原语 API（primitives API）来使用。以下两张表分别描述了这两套 API 的主要接口：

| `cuda::pipeline` API | 说明 |
| --- | --- |
| `producer_acquire` | 从流水线的内部队列中获取一个可用阶段（stage）。 |
| `producer_commit` | 将在 `producer_acquire` 之后发起的异步操作提交到当前已获取的流水线阶段。 |
| `consumer_wait` | 等待流水线中最旧阶段（oldest stage）的所有异步操作完成。 |
| `consumer_release` | 将流水线中最旧的阶段释放归还给流水线对象以供复用；释放后的阶段可再次被生产者获取。 |

| 原语 API（Primitives API） | 说明 |
| --- | --- |
| `__pipeline_memcpy_async` | 请求提交一次从全局内存到共享内存的异步拷贝操作。 |
| `__pipeline_commit` | 将在此调用之前发起的异步操作提交到当前流水线阶段。 |
| `__pipeline_wait_prior(N)` | 等待除最近 `N` 次提交之外的所有先前已提交流水线阶段中的异步操作完成。 |

`cuda::pipeline` API 提供了更丰富的接口和更少的限制，而原语 API 仅支持追踪满足特定尺寸与对齐要求的全局内存到共享内存异步拷贝。原语 API 提供的功能等价于线程作用域为 `cuda::thread_scope_thread` 的 `cuda::pipeline` 对象。

有关详细使用模式与示例，请参阅“流水线（Pipelines）”专门章节。

## 3.2.5. 异步数据拷贝

在 GPU 计算中，内存层次结构内部的高效数据搬运是实现高性能的根本。传统的同步内存操作会迫使线程在数据传输期间陷入空闲等待。尽管 GPU 本身通过并行性隐藏内存延迟——即在内存操作完成期间，SM 切换去执行另一个 Warp——即便具备这种基于并行度的延迟隐藏，内存延迟仍可能成为内存带宽利用率和计算资源效率的瓶颈。为化解这些瓶颈，现代 GPU 架构提供了硬件加速的异步数据拷贝机制，使内存传输能够在后台独立推进，而线程同时继续执行其他计算任务。

异步数据拷贝通过将**内存传输的发起**与**等待传输完成**解耦，实现了计算与数据搬运的重叠。由此，线程能够在访存延迟窗口内执行有效工作，从而提高整体吞吐量与硬件资源利用率。

<div class="callout" markdown="1">
**注意（Note）**

尽管本节所讨论的底层概念和原则与前文“异步执行”一章相似，但前文涵盖的是不同核函数启动或由 `cudaMemcpyAsync` 等主机 API 触发的内存传输之间的异步执行——这可视为应用程序不同组件之间的异步性。

而本节描述的异步性，是指在不阻塞 GPU 线程的前提下，实现 GPU DRAM（即全局内存）与 SM 片上内存（如共享内存或张量内存）之间的数据传输。这是**单次核函数启动内部**的异步性。
</div>

为了理解异步拷贝如何提升性能，不妨考察一种常见的 GPU 计算模式。CUDA 应用常常采用**拷贝-计算（copy and compute）**模式，其步骤为：

- 从全局内存读取数据；
- 将数据存入共享内存；
- 基于共享内存中的数据执行计算，并可能将结果写回全局内存。

该模式中的“拷贝”阶段通常写作 `shared[local_idx] = global[global_idx]`。编译器会将这一从全局内存到共享内存的赋值展开为两条操作：先从全局内存加载数据到寄存器，再从寄存器写入共享内存。

当该模式出现在循环迭代算法中时，每个线程块必须在执行 `shared[local_idx] = global[global_idx]` 赋值之后进行一次同步，以确保在计算阶段开始之前所有共享内存写入均已完成；同时，在计算阶段结束后也必须再次同步，以防止在所有线程完成计算之前过早覆写共享内存。以下代码片段展示了这一传统模式：

```cpp
#include <cooperative_groups.h>

__device__ void compute(int* global_out, int const* shared_in) {
    // Computes using all values of current batch from shared memory.
    // Stores this thread's result back to global memory.
}

__global__ void without_async_copy(int* global_out, int const* global_in, size_t size, size_t batch_sz) {
  auto grid = cooperative_groups::this_grid();
  auto block = cooperative_groups::this_thread_block();
  assert(size == batch_sz * grid.size()); // Exposition: input size fits batch_sz * grid_size

  extern __shared__ int shared[]; // block.size() * sizeof(int) bytes

  size_t local_idx = block.thread_rank();

  for (size_t batch = 0; batch < batch_sz; ++batch) {
    // Compute the index of the current batch for this block in global memory.
    size_t block_batch_idx = block.group_index().x * block.size() + grid.size() * batch;
    size_t global_idx = block_batch_idx + threadIdx.x;
    shared[local_idx] = global_in[global_idx];

    // Wait for all copies to complete.
    block.sync();

    // Compute and write result to global memory.
    compute(global_out + block_batch_idx, shared);

    // Wait for compute using shared memory to finish.
    block.sync();
  }
}
```

引入异步数据拷贝后，从全局内存到共享内存的数据搬运可以异步进行，使 SM 在等待数据到达期间得以更充分地利用：

```cpp
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

__device__ void compute(int* global_out, int const* shared_in) {
    // Computes using all values of current batch from shared memory.
    // Stores this thread's result back to global memory.
}

__global__ void with_async_copy(int* global_out, int const* global_in, size_t size, size_t batch_sz) {
  auto grid = cooperative_groups::this_grid();
  auto block = cooperative_groups::this_thread_block();
  assert(size == batch_sz * grid.size()); // Exposition: input size fits batch_sz * grid_size

  extern __shared__ int shared[]; // block.size() * sizeof(int) bytes

  size_t local_idx = block.thread_rank();

  for (size_t batch = 0; batch < batch_sz; ++batch) {
    // Compute the index of the current batch for this block in global memory.
    size_t block_batch_idx = block.group_index().x * block.size() + grid.size() * batch;

    // Whole thread-group cooperatively copies whole batch to shared memory.
    cooperative_groups::memcpy_async(block, shared, global_in + block_batch_idx, block.size());

    // Compute on different data while waiting.

    // Wait for all copies to complete.
    cooperative_groups::wait(block);

    // Compute and write result to global memory.
    compute(global_out + block_batch_idx, shared);

    // Wait for compute using shared memory to finish.
    block.sync();
  }
}
```

`cooperative_groups::memcpy_async` 函数将 `block.size()` 个元素从全局内存拷贝至 `shared` 缓冲区。该操作表现得如同由另一个线程执行，并在拷贝完成后与当前线程对 `cooperative_groups::wait` 的调用完成同步。在拷贝操作完成之前，修改源全局内存数据，或读取/写入目标共享内存数据，都会引入数据竞争。

上述示例体现了所有异步拷贝操作的核心思想：将内存传输的发起与完成解耦，使线程能够在后台搬运数据的同时执行其他计算。CUDA 编程模型提供了多种 API 来访问这些能力，包括协作组（Cooperative Groups）和 libcu++ 库中的 `memcpy_async` 函数，以及更底层的 `cuda::ptx` 与原语 API。这些 API 拥有相似的语义：均如同由另一线程将对象从源地址拷贝到目标地址，并在拷贝完成后通过不同的完成机制实现同步。

现代 GPU 架构为异步数据搬运提供了多种硬件机制：

- **`LDGSTS`（计算能力 8.0+）**：支持从全局内存到共享内存的高效小粒度异步传输。
- **张量内存加速器（TMA，计算能力 9.0+）**：进一步扩展上述能力，提供针对大块多维数据传输优化的批量异步（bulk-asynchronous）拷贝操作。
- **`STAS` 指令（计算能力 9.0+）**：支持从寄存器到线程块簇内**分布式共享内存（distributed shared memory）**的小粒度异步传输。

设备对 `LDGSTS` 和 TMA 的支持情况可通过 `cuda::arch_traits` 中的 `cp_async_supported` 与 `tma_supported` 字段查询。主机端代码可在启动核函数前通过 `cuda::arch_traits_for()` 检查这些字段；设备端代码则可在编译期借助 `if constexpr (cuda::device::current_arch_traits().tma_supported)` 选择对应的代码路径。

这些机制各自支持不同的数据路径、传输粒度与对齐要求，开发者可根据具体访存模式选用最合适的方案。下表汇总了 GPU 内部异步拷贝所支持的各类数据路径：

| 源（Source） | 目标（Destination） | 异步拷贝（Asynchronous Copy） | 批量异步拷贝（Bulk-Asynchronous Copy） |
| --- | --- | --- | --- |
| `global` | `global` | — | — |
| `shared::cta` | `global` | — | 支持（TMA，9.0+） |
| `global` | `shared::cta` | 支持（LDGSTS，8.0+） | 支持（TMA，9.0+） |
| `global` | `shared::cluster` | — | 支持（TMA，9.0+） |
| `shared::cluster` | `shared::cta` | — | 支持（TMA，9.0+） |
| `shared::cta` | `shared::cta` | — | — |
| `registers` | `shared::cluster` | 支持（STAS，9.0+） | — |

“使用 LDGSTS”、“使用张量内存加速器（TMA）”与“使用 STAS”三节将分别深入阐述上述每种机制。

## 3.2.6. 配置 L1 与共享内存的配比

正如“L1 数据缓存”一节所述，SM 上的 L1 缓存与共享内存共用同一块物理存储资源，称为**统一数据缓存（unified data cache）**。在大多数架构上，如果某个核函数很少使用或完全不使用共享内存，统一数据缓存可配置为向 L1 缓存提供该架构允许的最大容量。

统一数据缓存中预留给共享内存的容量可以**按核函数粒度（per-kernel basis）**进行配置。应用程序可在启动核函数之前，调用 `cudaFuncSetAttribute` 设置 `carveout`（即偏好的共享内存容量配比）：

```cpp
cudaFuncSetAttribute(kernel_name, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
```

应用程序可将 `carveout` 指定为该架构所支持最大共享内存容量的整数百分比。除整数百分比之外，CUDA 还提供了三个便捷枚举常量作为 `carveout` 取值：

- `cudaSharedmemCarveoutDefault`
- `cudaSharedmemCarveoutMaxL1`
- `cudaSharedmemCarveoutMaxShared`

各架构支持的最大共享内存容量以及允许的 carveout 档位各不相同，具体数值请参阅“不同计算能力的共享内存容量（Shared Memory Capacity per Compute Capability）”一节。

如果指定的整数百分比 carveout 未能精确对应到硬件支持的某一档共享内存容量，系统会自动向上取整至**下一个更大的支持容量档位**。例如，计算能力 12.0 的设备最大共享内存容量为 100 KB，支持的共享内存档位为 0、8、16、32、64 与 100 KB；若将 carveout 设为 50%，实际得到的共享内存容量将是 **64 KB** 而非 50 KB。

传递给 `cudaFuncSetAttribute` 的函数必须带有 `__global__` 修饰符。驱动程序将 `cudaFuncSetAttribute` 视为一条**提示（hint）**，如果为了成功执行该核函数而有必要，驱动程序仍可能选择不同的 carveout 大小。

<div class="callout" markdown="1">
**注意（Note）**

另一个 CUDA API——`cudaFuncSetCacheConfig`——同样允许应用程序调整核函数的 L1 与共享内存配比。但该 API 对核函数启动施加的是**硬性要求（hard requirement）**。因此，当具有不同共享内存配置的核函数交替并发提交时，会不必要地在共享内存重新配置点上被迫串行化执行。推荐优先使用 `cudaFuncSetAttribute`，因为驱动程序可以在需要执行核函数或为了避免配置抖动（thrashing）时自动选择其他配置。
</div>

若某个核函数需要为单个线程块分配**超过 48 KB** 的共享内存，则该行为属于架构特定特性（architecture-specific）。此类核函数必须使用**动态共享内存（dynamic shared memory）**而非静态定长数组，并且必须按如下方式通过 `cudaFuncSetAttribute` 显式申请启用（opt-in）。

下方第二个示例使用了 `cuda::device_attributes` 查询当前设备的计算能力，并借助 `cuda::arch_traits_for()` 在申请 opt-in 前校验该架构的共享内存上限（参见“检索特性与技术规格”一节）。两个示例均通过 CUDA Runtime API 完成 opt-in 并启动核函数。

**CUDA Runtime API 写法**

```cpp
// Device code
__global__ void MyKernel(...)
{
  extern __shared__ float buffer[];
  ...
}

// Host code
int maxbytes = 98304; // 96 KB
cudaFuncSetAttribute(MyKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, maxbytes);
MyKernel <<<gridDim, blockDim, maxbytes>>>(...);
```

**结合架构特性查询（`cuda::arch_traits`）的 CUDA Runtime API 写法**

```cpp
#include <cuda/devices>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <exception>

// Device code
__global__ void MyKernel(float* output, int n)
{
    extern __shared__ float buffer[];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        buffer[i] = static_cast<float>(i);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        output[blockIdx.x] = buffer[n - 1];
    }
}

// Host code
cudaError_t launch_my_kernel(float* output, int num_blocks)
{
    int device_id;
    cudaError_t status = cudaGetDevice(&device_id);
    if (status != cudaSuccess) {
        return status;
    }
    auto compute_capability = cuda::device_attributes::compute_capability(device_id);
    auto traits             = cuda::arch_traits_for(compute_capability);

    int maxbytes = 98304; // 96 KB
    // The architecture must support the requested size.
    if (maxbytes > traits.max_shared_memory_per_block_optin) {
        return cudaErrorInvalidValue;
    }
    // Explicitly opt in to dynamic shared memory above 48 KB per block.
    status = cudaFuncSetAttribute(MyKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, maxbytes);
    if (status != cudaSuccess) {
        return status;
    }
    int n = maxbytes / sizeof(float);
    MyKernel<<<num_blocks, 256, maxbytes>>>(output, n);
    return cudaGetLastError();
}
```
