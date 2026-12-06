本节全面介绍 CUDA 编程模型中的协作组（Cooperative Groups）扩展机制，涵盖协作组句柄与成员函数、隐式组获取与使用规范、通过分区原语构建细粒度子组、多粒度同步与分阶段屏障（Barrier）、规约/扫描/单线程调用等集合操作（Collective Operations）、基于 `memcpy_async` 的异步数据搬运，以及使用 `cudaLaunchCooperativeKernel` 实现网格级大规模协作同步的运行时要求。

## 4.4.1 简介（Introduction）

协作组（Cooperative Groups）是 CUDA 编程模型的一项扩展，用于组织相互协作的线程组。协作组使开发者能够灵活控制线程协作的粒度，从而表达更丰富、更高效的并行分解模式。此外，协作组还内置了常见并行原语的实现，例如扫描（Scan）与并行规约（Parallel Reduce）。

从历史上看，CUDA 编程模型仅提供了一种单一且简单的协作线程同步原语：通过 `__syncthreads()` 内置函数（Intrinsic Function）对单个线程块（Thread Block）内的所有线程执行屏障同步。为了表达更广泛的并行交互模式，许多追求极致性能的程序员不得不自行编写临时性（Ad Hoc）且缺乏安全保障的底层原语，以实现单个 Warp 内部或同一 GPU 上多个线程块之间的线程同步。尽管这类手工优化往往能带来可观的性能收益，却也导致了大量脆弱代码的持续累积——这些代码编写、调优以及跨代 GPU 架构维护的成本都极为高昂。协作组为此提供了一种安全且面向未来架构演进的机制，帮助开发者编写高性能并行代码。

完整的协作组接口说明请参阅《Cooperative Groups API》文档。

## 4.4.2 协作组句柄与成员函数（Cooperative Group Handle & Member Functions）

协作组通过**协作组句柄**（Cooperative Group Handle，基类抽象为 `thread_group` 及各具体派生句柄类型）进行管理。借助协作组句柄，参与协作的线程可以查询自身在组内的位置、线程组规模以及其他组属性信息。部分常用的组成员函数如下表所示：

| 访问器（Accessor） | 返回值（Returns） |
| --- | --- |
| `thread_rank()` | 调用线程在当前协作组中的线性序号（Rank）。 |
| `num_threads()` | 当前协作组中包含的线程总数。 |
| `thread_index()` | 线程在已启动线程块内的三维索引。 |
| `dim_threads()` | 已启动线程块的三维尺寸（以线程为单位）。 |

完整的成员函数列表请参阅《Cooperative Groups API》文档。

## 4.4.3 默认行为与无显式组执行（Default Behavior / Groupless Execution）

代表网格（Grid）与线程块（Thread Block）的协作组会根据核函数（Kernel）的启动配置隐式创建。这些“隐式”线程组构成了一个起点，开发者可以在此基础上将其显式分解为更细粒度的子组。可通过以下方法获取隐式协作组句柄：

| 访问器（Accessor） | 线程组作用域（Group Scope） |
| --- | --- |
| `this_thread_block()` | 返回包含当前线程块内所有线程的线程组句柄（`thread_block`）。 |
| `this_grid()` | 返回包含当前网格内所有线程的线程组句柄（`grid_group`）。 |
| `coalesced_threads()` [1] | 返回包含当前 Warp 内所有处于活跃状态（Active）线程的线程组句柄（`coalesced_group`）。 |
| `this_cluster()` [2] | 返回包含当前线程块簇（Cluster）内所有线程的线程组句柄（`cluster_group`）。 |

> **[1]** `coalesced_threads()` 操作返回在该时间点处于活跃状态的线程集合，但并不保证具体返回哪些线程（只要它们处于活跃状态即可），也不保证这些线程在整个执行过程中会始终保持合并（Coalesced）状态。
>
> **[2]** 当启动的网格并非 Cluster 网格时，`this_cluster()` 默认假定为 $1 \times 1 \times 1$ 的线程块簇。该功能需要计算能力（Compute Capability）9.0 或更高版本，可通过 `cuda::arch_traits` 的 `cluster_supported` 字段查询支持情况。

更多信息请参阅《Cooperative Groups API》文档。

### 4.4.3.1 尽早创建隐式组句柄（Create Implicit Group Handles As Early As Possible）

为了获得最佳性能，建议在核函数执行初期（在任何条件分支发生之前）尽早创建隐式线程组句柄，并在整个核函数生命周期内复用该句柄。

### 4.4.3.2 仅通过引用传递组句柄（Only Pass Group Handles by Reference）

在将线程组句柄传递给函数时，建议始终通过**引用**（By Reference）进行传递。由于协作组句柄没有默认构造函数，因此必须在声明时立即初始化；此外，官方不鼓励对协作组句柄执行拷贝构造（Copy-Constructing）。

## 4.4.4 创建协作组（Creating Cooperative Groups）

新的协作组是通过对父组（Parent Group）进行**分区**（Partitioning）来创建的。对线程组执行分区操作后，系统会生成一个新的组句柄以管理划分出的子组。开发者可使用以下分区操作：

| 分区类型（Partition Type） | 描述（Description） |
| --- | --- |
| `tiled_partition` | 将父组划分为一系列固定大小的子组，子组按一维行优先（Row-Major）顺序排列。 |
| `labeled_partition` | 根据条件标签（Label，可为任意整型类型）将父组划分为一维子组。 |
| `binary_partition` | `labeled_partition` 的特化形式，其标签取值仅限 `0` 或 `1`。 |

以下示例展示了如何创建一个瓦片分区（Tiled Partition）：

```cpp
namespace cg = cooperative_groups;
// Obtain the current thread's cooperative group
cg::thread_block my_group = cg::this_thread_block();

// Partition the cooperative group into tiles of size 8
cg::thread_block_tile<8> my_subgroup = cg::tiled_partition<8>(my_group);

// do work as my_subgroup
```

具体应选用何种分区策略取决于实际计算上下文。更多信息请参阅《Cooperative Groups API》文档。

### 4.4.4.1 避免创建组时的隐患（Avoiding Group Creation Hazards）

对线程组进行分区是一项**集合操作**（Collective Operation），父组中的所有线程都必须共同参与。如果在并非所有线程都会进入的条件分支内部创建协作组，可能会导致死锁（Deadlock）或数据损坏（Data Corruption）。

## 4.4.5 同步（Synchronization）

在引入协作组之前，CUDA 编程模型仅允许线程块之间在核函数执行结束的边界处进行同步。协作组使开发者能够在不同粒度上对协作线程组执行同步操作。

### 4.4.5.1 同步原语 `sync()`（Sync）

开发者可以通过调用集合函数 `sync()` 来同步一个线程组。与 `__syncthreads()` 类似，`sync()` 函数提供以下两项保证：

- 组内所有线程在同步点之前发起的内存访问（例如读操作与写操作），在同步点之后对组内所有线程均可见。
- 必须等待组内所有线程全部到达该同步点，之后才允许任意线程继续向后执行。

以下示例展示了一个等价于 `__syncthreads()` 的 `cooperative_groups::sync()` 用法：

```cpp
namespace cg = cooperative_groups;

cg::thread_block my_group = cg::this_thread_block();

// Synchronize threads in the block
cg::sync(my_group);
```

协作组还可用于对整个网格执行同步。自 CUDA 13 起，协作组不再支持跨多设备（Multi-Device）同步。有关详细信息，请参阅第 4.4.8 节“大规模协作组”。

有关同步的更多信息请参阅《Cooperative Groups API》文档。

### 4.4.5.2 屏障（Barriers）

协作组提供了一套与 `cuda::barrier` 类似的屏障（Barrier）API，可用于实现更高级的同步控制。协作组屏障 API 与 `cuda::barrier` 存在以下几点核心差异：

- 协作组屏障会自动完成初始化。
- 在每个同步阶段（Phase）中，组内所有线程都必须执行一次到达（Arrive）与等待（Wait）操作。
- `barrier_arrive` 会返回一个 `arrival_token` 对象，该对象必须传入对应的 `barrier_wait` 调用中；`arrival_token` 在传入后即被消耗，不可重复使用。

使用协作组屏障时，程序员必须注意规避以下风险：

- 线程组在调用 `barrier_arrive` 之后、调用 `barrier_wait` 之前，不允许执行任何集合操作（Collective Operations）。
- `barrier_wait` 仅保证组内所有线程均已调用 `barrier_arrive`，**并不保证**所有线程均已调用 `barrier_wait`。

```cpp
namespace cg = cooperative_groups;

cg::thread_block my_group = this_block();
cg::cluster_group cluster = this_cluster();

auto token = cluster.barrier_arrive();

// Optional: Do some local processing to hide the synchronization latency
     local_processing(my_group);

// Make sure all other blocks in the cluster are running and initialized shared data before accessing dsmem
cluster.barrier_wait(std::move(token));
```

## 4.4.6 集合操作（Collective Operations）

协作组内置了一组可由线程组共同执行的集合操作（Collective Operations）。这些操作要求指定线程组中的所有线程共同参与才能完成。

除非《Cooperative Groups API》文档中明确允许传入不同值，否则线程组内的所有线程在每次集合调用时，必须为对应的参数传入相同的值；若违反该约束，调用行为将是未定义的（Undefined Behavior）。

### 4.4.6.1 规约（Reduce）

`reduce` 函数用于对指定线程组中各个线程提供的数据执行并行规约。规约运算的类型必须通过下表所示的算子（Operator）之一来指定：

| 算子（Operator） | 返回值（Returns） |
| --- | --- |
| `plus` | 组内所有元素之和 |
| `less` | 最小值 |
| `greater` | 最大值 |
| `bit_and` | 按位与（Bitwise AND）规约结果 |
| `bit_or` | 按位或（Bitwise OR）规约结果 |
| `bit_xor` | 按位异或（Bitwise XOR）规约结果 |

当底层硬件支持时，规约操作会自动启用硬件加速（要求计算能力 8.0 及以上，可通过 `cuda::arch_traits` 的 `redux_intrinsic` 字段查询）。对于不支持硬件加速的旧架构硬件，系统会自动回退到软件实现。需要注意的是，硬件加速仅支持 4 字节（4B）数据类型。

关于规约的更多信息请参阅《Cooperative Groups API》文档。

以下示例展示了如何使用 `cooperative_groups::reduce()` 执行线程块级别的求和规约：

```cpp
namespace cg = cooperative_groups;

cg::thread_block my_group = cg::this_thread_block();

int val = data[threadIdx.x];

int sum = cg::reduce(my_group, val, cg::plus<int>());

// Store the result from the reduction
if (my_group.thread_rank() == 0) {
   result[blockIdx.x] = sum;
}
```

### 4.4.6.2 扫描（Scans）

协作组提供了 `inclusive_scan`（包含式前缀扫描）与 `exclusive_scan`（独占式前缀扫描）的实现，且均支持任意规模的线程组。这些函数会对指定线程组中每个线程提供的数据执行扫描操作。

程序员可以按需指定规约算子，可选算子同上文“规约算子表”所示。

```cpp
namespace cg = cooperative_groups;

cg::thread_block my_group = cg::this_thread_block();

int val = data[my_group.thread_rank()];

int exclusive_sum = cg::exclusive_scan(my_group, val, cg::plus<int>());

result[my_group.thread_rank()] = exclusive_sum;
```

关于扫描操作的更多信息请参阅《Cooperative Groups Scan API》文档。

### 4.4.6.3 单线程调用（Invoke One）

当线程组需要由单个线程代表全组执行一段串行工作时，协作组提供了 `invoke_one` 函数：

- `invoke_one` 会从调用组中任选一个线程，由该线程使用传入的参数调用指定的可调用对象（Invocable Function）。
- `invoke_one_broadcast` 的行为与 `invoke_one` 相同，但会将该次调用的返回值广播给组内的所有线程。

线程选择机制不保证具有确定性（Non-Deterministic）。

以下示例展示了 `invoke_one` 的基本用法：

```cpp
namespace cg = cooperative_groups;
cg::thread_block my_group = cg::this_thread_block();

// Ensure only one thread in the thread block prints the message
cg::invoke_one(my_group, []() {
   printf("Hello from one thread in the block!");
});

// Synchronize to make sure all threads wait until the message is printed
cg::sync(my_group);
```

在传入的可调用函数内部，**不允许**在当前调用组内部进行线程通信或同步；但允许与当前调用组之外的线程进行通信。

## 4.4.7 异步数据搬运（Asynchronous Data Movement）

CUDA 协作组中的 `memcpy_async` 功能支持在全局内存（Global Memory）与共享内存（Shared Memory）之间执行异步内存拷贝。`memcpy_async` 尤其适用于优化内存传输，并通过将数据搬运与计算重叠（Overlap）来提升整体性能。

`memcpy_async` 函数用于发起从全局内存到共享内存的异步加载操作，其设计定位类似于“预取（Prefetch）”，即在实际消费数据之前提前将数据加载到片上内存。

`wait` 函数会强制组内所有线程等待异步内存传输完成。在访问共享内存中的目标数据之前，组内所有线程都必须调用 `wait`。

以下示例展示了如何使用 `memcpy_async` 与 `wait` 进行数据预取：

```cpp
namespace cg = cooperative_groups;

cg::thread_group my_group = cg::this_thread_block();

__shared__ int shared_data[];

// Perform an asynchronous copy from global memory to shared memory
cg::memcpy_async(my_group, shared_data + my_group.rank(), input + my_group.rank(), sizeof(int));

// Hide latency by doing work here. Cannot use shared_data

// Wait for the asynchronous copy to complete
cg::wait(my_group);

// Prefetched data is now available
```

更多信息请参阅《Cooperative Groups API》文档。

### 4.4.7.1 `memcpy_async` 的内存对齐要求（Memcpy Async Alignment Requirements）

只有当源地址位于全局内存、目标地址位于共享内存，且两者均至少满足 **4 字节对齐**（4-Byte Aligned）时，`memcpy_async` 才会以异步方式执行。为获得最佳性能，建议同时将共享内存与全局内存均按 **16 字节对齐**（16-Byte Alignment）。

## 4.4.8 大规模协作组（Large Scale Groups）

协作组支持跨越整个网格（Grid）的大规模线程组。前文介绍的所有协作组功能均适用于此类大规模组，但存在一项关键例外：对整个网格执行同步必须使用运行时启动接口 `cudaLaunchCooperativeKernel`。

自 CUDA 13 起，与协作组相关的多设备启动 API 及对应参考内容均已移除。

### 4.4.8.1 何时使用 `cudaLaunchCooperativeKernel`（When to use `cudaLaunchCooperativeKernel`）

`cudaLaunchCooperativeKernel` 是 CUDA 运行时 API 函数，用于在单设备上启动采用协作组的核函数，专门面向需要**跨线程块同步**（Inter-Block Synchronization）的核函数。该函数确保核函数中的所有线程能够在整个网格范围内同步并协作——这在仅支持单个线程块内部同步的传统 CUDA 核函数中是无法实现的。`cudaLaunchCooperativeKernel` 保证核函数启动具有原子性（Atomic）：即只要该 API 调用返回成功，指定数量的线程块便会全部在目标设备上启动。

良好的工程实践是在调用前先查询设备属性 `cudaDevAttrCooperativeLaunch`，以确认目标设备支持协作启动：

```cpp
int dev = 0;
int supportsCoopLaunch = 0;
cudaDeviceGetAttribute(&supportsCoopLaunch, cudaDevAttrCooperativeLaunch, dev);
```

如果设备 0 支持该特性，上述代码会将 `supportsCoopLaunch` 设为 `1`。该特性仅支持计算能力 6.0 及以上的设备。此外，运行环境还必须满足以下条件之一：

- 未启用 MPS（Multi-Process Service）的 Linux 平台；
- 启用了 MPS 且设备计算能力为 7.0 或更高的 Linux 平台；
- 最新版本的 Windows 平台。
