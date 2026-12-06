本章包含可在 CUDA 核函数（kernel）和设备端代码中调用的各类 API 与原语（intrinsics）的参考资料和 API 文档。

## 5.7.1. 内存屏障原语接口（Memory Barrier Primitives Interface）

内存屏障原语 API 是 `cuda::barrier` 功能的类 C（C-like）底层接口。通过包含头文件 `<cuda_awbarrier_primitives.h>` 即可使用这些原语。

### 5.7.1.1. 数据类型

```cpp
typedef /* implementation defined */ __mbarrier_t;
typedef /* implementation defined */ __mbarrier_token_t;
```

### 5.7.1.2. 内存屏障原语 API

```cpp
uint32_t __mbarrier_maximum_count();
void __mbarrier_init(__mbarrier_t* bar, uint32_t expected_count);
```

- `bar` 必须是指向 `__shared__` 内存的指针。
- `expected_count <= __mbarrier_maximum_count()`。
- 将 `*bar` 在当前阶段（current phase）及下一阶段（next phase）的预期到达计数（expected arrival count）初始化为 `expected_count`。

```cpp
void __mbarrier_inval(__mbarrier_t* bar);
```

- `bar` 必须是指向驻留在共享内存（shared memory）中屏障对象的指针。
- 在将对应的共享内存重新用于其他用途之前，必须先对 `*bar` 执行失效（invalidation）操作。

```cpp
__mbarrier_token_t __mbarrier_arrive(__mbarrier_t* bar);
```

- 在调用此函数之前，必须已完成 `*bar` 的初始化。
- 当前待到达计数（pending count）不能为零。
- 原子递减（atomically decrement）屏障当前阶段的待到达计数。
- 返回一个与递减操作发生前瞬间的屏障状态相关联的到达令牌（arrival token）。

```cpp
__mbarrier_token_t __mbarrier_arrive_and_drop(__mbarrier_t* bar);
```

- 在调用此函数之前，必须已完成 `*bar` 的初始化。
- 当前待到达计数不能为零。
- 原子递减屏障当前阶段的待到达计数，同时递减下一阶段的预期到达计数（expected count）。
- 返回一个与递减操作发生前瞬间的屏障状态相关联的到达令牌。

```cpp
bool __mbarrier_test_wait(__mbarrier_t* bar, __mbarrier_token_t token);
```

- `token` 必须与 `*bar` 的紧邻上一阶段（immediately preceding phase）或当前阶段（current phase）相关联。
- 如果 `token` 与 `*bar` 的紧邻上一阶段相关联，则返回 `true`；否则返回 `false`。

```cpp
bool __mbarrier_test_wait_parity(__mbarrier_t* bar, bool phase_parity);
```

- `phase_parity` 必须指示 `*bar` 的当前阶段或紧邻上一阶段的奇偶性（parity）。`true` 对应奇数阶段，`false` 对应偶数阶段。
- 如果 `phase_parity` 指示的是 `*bar` 紧邻上一阶段的整数奇偶性，则返回 `true`；否则返回 `false`。

```cpp
bool __mbarrier_try_wait(__mbarrier_t* bar, __mbarrier_token_t token, uint32_t max_sleep_nanosec);
```

- `token` 必须与 `*bar` 的紧邻上一阶段或当前阶段相关联。
- 如果 `token` 与 `*bar` 的紧邻上一阶段相关联，则返回 `true`。否则，正在执行的线程可能会被挂起（suspended）。被挂起的线程会在指定阶段完成时恢复执行（返回 `true`），或在阶段完成之前达到系统相关的时长上限后恢复执行（返回 `false`）。
- `max_sleep_nanosec` 指定了时间上限（单位为纳秒），可用于替代系统默认的时间上限。

```cpp
bool __mbarrier_try_wait_parity(__mbarrier_t* bar, bool phase_parity, uint32_t max_sleep_nanosec);
```

- `phase_parity` 必须指示 `*bar` 的当前阶段或紧邻上一阶段的奇偶性。`true` 对应奇数阶段，`false` 对应偶数阶段。
- 如果 `phase_parity` 指示的是 `*bar` 紧邻上一阶段的整数奇偶性，则返回 `true`。否则，正在执行的线程可能会被挂起。被挂起的线程会在指定阶段完成时恢复执行（返回 `true`），或在阶段完成之前达到系统相关的时长上限后恢复执行（返回 `false`）。
- `max_sleep_nanosec` 指定了时间上限（单位为纳秒），可用于替代系统默认的时间上限。

## 5.7.2. 流水线原语接口（Pipeline Primitives Interface）

流水线原语为 `<cuda/pipeline>` 提供的功能提供了类 C（C-like）的底层接口。通过包含 `<cuda_pipeline.h>` 头文件即可使用流水线原语接口；在未启用 ISO C++ 2011 兼容性编译时，请包含 `<cuda_pipeline_primitives.h>` 头文件。

> **注意**：流水线原语 API 仅支持追踪满足特定大小与对齐要求的、从全局内存（global memory）到共享内存（shared memory）的异步拷贝操作。其功能等价于线程作用域为 `cuda::thread_scope_thread` 的 `cuda::pipeline` 对象。

### 5.7.2.1. `memcpy_async` 原语

```cpp
void __pipeline_memcpy_async(void* __restrict__ dst_shared,
                             const void* __restrict__ src_global,
                             size_t size_and_align,
                             size_t zfill=0);
```

- 请求将如下操作提交以进行异步求值：

```cpp
size_t i = 0;
for (; i < size_and_align - zfill; ++i) ((char*)dst_shared)[i] = ((char*)src_global)[i]; /* copy */
for (; i < size_and_align; ++i) ((char*)dst_shared)[i] = 0; /* zero-fill */
```

- 使用要求：
  - `dst_shared` 必须是指向 `memcpy_async` 目标共享内存的指针。
  - `src_global` 必须是指向 `memcpy_async` 源全局内存的指针。
  - `size_and_align` 必须为 4、8 或 16。
  - `zfill <= size_and_align`。
  - `dst_shared` 与 `src_global` 的地址对齐必须满足 `size_and_align`。
- 在等待 `memcpy_async` 操作完成之前，任何线程修改源内存或观察目标内存都将导致数据竞争（race condition）。在提交 `memcpy_async` 操作与等待其完成之间，以下任何行为都会引入数据竞争：
  - 从 `dst_shared` 读取数据（load）。
  - 向 `dst_shared` 或 `src_global` 写入数据（store）。
  - 对 `dst_shared` 或 `src_global` 执行原子更新（atomic update）。

### 5.7.2.2. Commit 原语

```cpp
void __pipeline_commit();
```

- 将已提交的 `memcpy_async` 操作作为当前批次（batch）提交（commit）到流水线中。

### 5.7.2.3. Wait 原语

```cpp
void __pipeline_wait_prior(size_t N);
```

- 设 `{0, 1, 2, ..., L}` 为给定线程调用 `__pipeline_commit()` 所关联的批次索引序列。
- 等待**至少**直到并包含第 `L-N` 个批次的所有异步拷贝操作完成。

### 5.7.2.4. Arrive On Barrier 原语

```cpp
void __pipeline_arrive_on(__mbarrier_t* bar);
```

- `bar` 指向共享内存中的一个屏障对象。
- 将屏障的到达计数递增 1；当排序在此调用之前的所有 `memcpy_async` 操作全部完成时，到达计数会递减 1，因此对到达计数的净影响为零。用户有责任确保该到达计数的递增不会超过 `__mbarrier_maximum_count()`。

## 5.7.3. 协作组 API（Cooperative Groups API）

### 5.7.3.1. `cooperative_groups.h`

#### 5.7.3.1.1. `class thread_block`

每位 CUDA 程序员都已熟悉一种特定的线程组：线程块（thread block）。协作组（Cooperative Groups）扩展引入了一个新的数据类型 `thread_block`，用于在核函数内部显式表示这一概念。

`class thread_block;`

构造方式：

```cpp
thread_block g = this_thread_block();
```

**公有成员函数（Public Member Functions）：**

- `static void sync()`：同步该线程组中指定的全部线程，等价于 `g.barrier_wait(g.barrier_arrive())`。
- `thread_block::arrival_token barrier_arrive()`：到达 `thread_block` 屏障，返回一个需要传入 `barrier_wait()` 的令牌（token）。
- `void barrier_wait(thread_block::arrival_token&& t)`：在 `thread_block` 屏障上等待，以右值引用形式接收由 `barrier_arrive()` 返回的到达令牌。
- `static unsigned int thread_rank()`：调用线程在 `[0, num_threads)` 范围内的线性编号（rank）。
- `static dim3 group_index()`：该线程块在所启动网格（grid）中的三维索引。
- `static dim3 thread_index()`：该线程在所启动线程块中的三维索引。
- `static dim3 dim_threads()`：以线程为单位的已启动线程块维度。
- `static unsigned int num_threads()`：该线程组中的线程总数。

遗留成员函数（别名）：

- `static unsigned int size()`：该线程组中的线程总数（`num_threads()` 的别名）。
- `static dim3 group_dim()`：已启动线程块的维度（`dim_threads()` 的别名）。

**示例：**

```cpp
/// Loading an integer from global into shared memory
__global__ void kernel(int *globalInput) {
    __shared__ int x;
    thread_block g = this_thread_block();
    // Choose a leader in the thread block
    if (g.thread_rank() == 0) {
        // load from global into shared for all threads to work with
        x = (*globalInput);
    }
    // After loading data into shared memory, you want to synchronize
    // if all threads in your thread block need to see it
    g.sync(); // equivalent to __syncthreads();
}
```

**注意**：组内所有线程必须共同参与集合操作（collective operations），否则行为未定义。

**相关类型**：`thread_block` 数据类型派生自更通用的 `thread_group` 数据类型，后者可用于表示更广泛的一类线程组。

#### 5.7.3.1.2. `class cluster_group`

该组对象表示在单个集群（cluster）中启动的所有线程。相关 API 在所有计算能力（Compute Capability）9.0 及以上的硬件上均可用。在这些硬件上，当启动非集群网格（non-cluster grid）时，API 会将其视为一个 $1 \times 1 \times 1$ 的集群。

`class cluster_group;`

构造方式：

```cpp
cluster_group g = this_cluster();
```

**公有成员函数（Public Member Functions）：**

- `static void sync()`：同步该线程组中指定的全部线程，等价于 `g.barrier_wait(g.barrier_arrive())`。
- `static cluster_group::arrival_token barrier_arrive()`：到达集群屏障，返回一个需要传入 `barrier_wait()` 的令牌。
- `static void barrier_wait(cluster_group::arrival_token&& t)`：在集群屏障上等待，以右值引用形式接收由 `barrier_arrive()` 返回的到达令牌。
- `static unsigned int thread_rank()`：调用线程在 `[0, num_threads)` 范围内的编号。
- `static unsigned int block_rank()`：调用线程块在 `[0, num_blocks)` 范围内的编号。
- `static unsigned int num_threads()`：该集群组中的线程总数。
- `static unsigned int num_blocks()`：该集群组中的线程块总数。
- `static dim3 dim_threads()`：以线程为单位的已启动集群维度。
- `static dim3 dim_blocks()`：以线程块为单位的已启动集群维度。
- `static dim3 block_index()`：调用线程块在已启动集群中的三维索引。
- `static unsigned int query_shared_rank(const void *addr)`：获取指定共享内存地址所属的线程块编号（block rank）。
- `static T* map_shared_rank(T *addr, int rank)`：获取同一集群中另一编号为 `rank` 的线程块内某共享内存变量的映射地址。

遗留成员函数（别名）：

- `static unsigned int size()`：该线程组中的线程总数（`num_threads()` 的别名）。

#### 5.7.3.1.3. `class grid_group`

该组对象表示在单个网格（grid）中启动的所有线程。除 `sync()` 外的所有 API 在任何时候均可用；但如需跨整个网格进行同步，则必须使用协作启动（cooperative launch）API。

`class grid_group;`

构造方式：

```cpp
grid_group g = this_grid();
```

**公有成员函数（Public Member Functions）：**

- `bool is_valid() const`：返回该 `grid_group` 是否具备同步能力。
- `void sync() const`：同步该组中指定的全部线程，等价于 `g.barrier_wait(g.barrier_arrive())`。
- `grid_group::arrival_token barrier_arrive()`：到达网格屏障，返回一个需要传入 `barrier_wait()` 的令牌。
- `void barrier_wait(grid_group::arrival_token&& t)`：在网格屏障上等待，以右值引用形式接收由 `barrier_arrive()` 返回的到达令牌。
- `static unsigned long long thread_rank()`：调用线程在 `[0, num_threads)` 范围内的编号。
- `static unsigned long long block_rank()`：调用线程块在 `[0, num_blocks)` 范围内的编号。
- `static unsigned long long cluster_rank()`：调用集群在 `[0, num_clusters)` 范围内的编号。
- `static unsigned long long num_threads()`：该组中的线程总数。
- `static unsigned long long num_blocks()`：该组中的线程块总数。
- `static unsigned long long num_clusters()`：该组中的集群总数。
- `static dim3 dim_blocks()`：以线程块为单位的已启动网格维度。
- `static dim3 dim_clusters()`：以集群为单位的已启动网格维度。
- `static dim3 block_index()`：当前线程块在已启动网格中的三维索引。
- `static dim3 cluster_index()`：当前集群在已启动网格中的三维索引。

遗留成员函数（别名）：

- `static unsigned long long size()`：该组中的线程总数（`num_threads()` 的别名）。
- `static dim3 group_dim()`：已启动网格的维度（`dim_blocks()` 的别名）。

#### 5.7.3.1.4. `class thread_block_tile`

这是分块组（tiled group）的模板化版本，使用模板参数指定分块（tile）的大小——由于大小在编译期已知，因此具有更优的执行优化潜力。

```cpp
template <unsigned int Size, typename ParentT = void>
class thread_block_tile;
```

构造方式：

```cpp
template <unsigned int Size, typename ParentT>
_CG_QUALIFIER thread_block_tile<Size, ParentT> tiled_partition(const ParentT& g)
```

`Size` 必须是 2 的幂且小于或等于 1024。下方“注意”一节说明了在计算能力 7.5 及以下硬件上创建大于 32 线程的分块时所需的额外步骤。

`ParentT` 是划分出此组的父组类型。它会被自动推导；但如果显式为 `void`，则该来源信息会存储在组句柄（handle）而非类型本身中。

**公有成员函数（Public Member Functions）：**

- `void sync() const`：同步该组中指定的线程。
- `unsigned long long num_threads() const`：该组中的线程总数。
- `unsigned long long thread_rank() const`：调用线程在 `[0, num_threads)` 范围内的编号。
- `unsigned long long meta_group_size() const`：返回划分父组时所创建的子组总数。
- `unsigned long long meta_group_rank() const`：当前组在从父组划分出的所有分块集合中的线性编号（范围为 `[0, meta_group_size)`）。
- `T shfl(T var, unsigned int src_rank) const`：参见 Warp Shuffle 函数。**注意：对于大小大于 32 的分块，组内所有线程必须指定相同的 `src_rank`，否则行为未定义。**
- `T shfl_up(T var, int delta) const`：参见 Warp Shuffle 函数，仅适用于大小小于或等于 32 的分块。
- `T shfl_down(T var, int delta) const`：参见 Warp Shuffle 函数，仅适用于大小小于或等于 32 的分块。
- `T shfl_xor(T var, int delta) const`：参见 Warp Shuffle 函数，仅适用于大小小于或等于 32 的分块。
- `int any(int predicate) const`：参见 Warp Vote 函数。
- `int all(int predicate) const`：参见 Warp Vote 函数。
- `unsigned int ballot(int predicate) const`：参见 Warp Vote 函数，仅适用于大小小于或等于 32 的分块。
- `unsigned int match_any(T val) const`：参见 Warp Match 函数，仅适用于大小小于或等于 32 的分块。
- `unsigned int match_all(T val, int &pred) const`：参见 Warp Match 函数，仅适用于大小小于或等于 32 的分块。

遗留成员函数（别名）：

- `unsigned long long size() const`：该组中的线程总数（`num_threads()` 的别名）。

**注意：**

- 此处使用的是模板化数据结构 `thread_block_tile`，组的大小是作为模板参数而非函数实参传递给 `tiled_partition` 调用的。
- 使用 C++11 及以上标准编译时，`shfl`、`shfl_up`、`shfl_down` 和 `shfl_xor` 函数可接受任意类型的对象。这意味着只要非整型类型满足以下约束，就可以对其进行 shuffle：
  - 满足平凡可复制（trivially copyable），即 `is_trivially_copyable<T>::value == true`。
  - 对于大小小于或等于 32 的分块需满足 `sizeof(T) <= 32`，对于更大的分块需满足 `sizeof(T) <= 8`。
- 在计算能力 7.5 及以下的硬件上，大小超过 32 的分块需要为其预留少量内存。这可以通过驻留在共享内存或全局内存中的结构体模板 `cooperative_groups::block_tile_memory` 来实现：

```cpp
template <unsigned int MaxBlockSize = 1024>
struct block_tile_memory;
```

`MaxBlockSize` 指定当前线程块的最大线程数。对于仅以较小线程数启动的核函数，可使用该参数最小化 `block_tile_memory` 的共享内存占用。随后必须将此 `block_tile_memory` 传递给 `cooperative_groups::this_thread_block`，从而允许所得的 `thread_block` 被划分为大于 32 线程的分块。接受 `block_tile_memory` 参数的 `this_thread_block` 重载是一个集合操作，必须由 `thread_block` 中的所有线程共同调用。在计算能力 8.0 及以上的硬件上也可以使用 `block_tile_memory`，以便用同一份源代码兼容不同计算能力的架构；在不需要该预留内存的硬件上，于共享内存中实例化它不会消耗实际内存。

**示例：**

```cpp
/// The following code will create two sets of tiled groups, of size 32 and 4 respectively:
/// The latter has the provenance encoded in the type, while the first stores it in the handle
thread_block block = this_thread_block();
thread_block_tile<32> tile32 = tiled_partition<32>(block);
thread_block_tile<4, thread_block> tile4 = tiled_partition<4>(block);
```

```cpp
/// The following code will create tiles of size 128 on all Compute Capabilities.
/// block_tile_memory can be omitted on Compute Capability 8.0 or higher.
__global__ void kernel(...) {
    // reserve shared memory for thread_block_tile usage,
    //   specify that block size will be at most 256 threads.
    __shared__ block_tile_memory<256> shared;
    thread_block thb = this_thread_block(shared);

    // Create tiles with 128 threads.
    auto tile = tiled_partition<128>(thb);

    // ...
}
```

#### 5.7.3.1.5. `class coalesced_group`

在 CUDA 的 SIMT 架构中，硬件层面的多处理器以 32 个线程为一组（称为 warp）执行指令。当应用程序代码中存在依赖数据的条件分支导致 warp 内线程发生分化（diverge）时，warp 会串行执行各个分支，并禁用不在当前执行路径上的线程。保持在该路径上处于活跃状态的线程被称为聚合线程（coalesced threads）。协作组提供了发现并创建包含全部当前聚合线程的线程组的功能。

通过 `coalesced_threads()` 构造该组句柄是机会主义（opportunistic）的。它返回该时刻处于活跃状态的线程集合，但并不保证具体包含哪些线程（只要它们处于活跃状态），也不保证它们在整个后续执行过程中保持聚合（它们会在执行集合操作时被重新汇聚，但之后仍可能再次分化）。

`class coalesced_group;`

构造方式：

```cpp
coalesced_group active = coalesced_threads();
```

**公有成员函数（Public Member Functions）：**

- `void sync() const`：同步该组中指定的线程。
- `unsigned long long num_threads() const`：该组中的线程总数。
- `unsigned long long thread_rank() const`：调用线程在 `[0, num_threads)` 范围内的编号。
- `unsigned long long meta_group_size() const`：返回划分父组时创建的组总数。如果此组是通过查询活跃线程集合创建的（例如 `coalesced_threads()`），则 `meta_group_size()` 的值为 1。
- `unsigned long long meta_group_rank() const`：当前组在从父组划分出的所有分块集合中的线性编号（以 `meta_group_size` 为界）。如果此组是通过查询活跃线程集合创建的（例如 `coalesced_threads()`），则 `meta_group_rank()` 的值始终为 0。
- `T shfl(T var, unsigned int src_rank) const`：参见 Warp Shuffle 函数。
- `T shfl_up(T var, int delta) const`：参见 Warp Shuffle 函数。
- `T shfl_down(T var, int delta) const`：参见 Warp Shuffle 函数。
- `int any(int predicate) const`：参见 Warp Vote 函数。
- `int all(int predicate) const`：参见 Warp Vote 函数。
- `unsigned int ballot(int predicate) const`：参见 Warp Vote 函数。
- `unsigned int match_any(T val) const`：参见 Warp Match 函数。
- `unsigned int match_all(T val, int &pred) const`：参见 Warp Match 函数。

遗留成员函数（别名）：

- `unsigned long long size() const`：该组中的线程总数（`num_threads()` 的别名）。

**注意：**

使用 C++11 及以上标准编译时，`shfl`、`shfl_up` 和 `shfl_down` 函数接受任意类型的对象。这意味着只要非整型类型满足以下约束，就可以对其进行 shuffle：

- 满足平凡可复制，即 `is_trivially_copyable<T>::value == true`。
- `sizeof(T) <= 32`。

**示例：**

```cpp
/// Consider a situation whereby there is a branch in the
/// code in which only the 2nd, 4th and 8th threads in each warp are
/// active. The coalesced_threads() call, placed in that branch, will create (for each
/// warp) a group, active, that has three threads (with
/// ranks 0-2 inclusive).
__global__ void kernel(int *globalInput) {
    // Lets say globalInput says that threads 2, 4, 8 should handle the data
    if (threadIdx.x == *globalInput) {
        coalesced_group active = coalesced_threads();
        // active contains 0-2 inclusive
        active.sync();
    }
}
```

### 5.7.3.2. `cooperative_groups/async.h`

#### 5.7.3.2.1. `memcpy_async`

`memcpy_async` 是一种组级（group-wide）集合内存拷贝操作，它利用硬件加速支持从全局内存到共享内存的非阻塞内存事务。给定组内的一组线程，`memcpy_async` 通过单个流水线阶段搬运指定数量的字节或指定输入类型的元素。此外，为了在使用 `memcpy_async` API 时获得最佳性能，要求共享内存和全局内存均满足 16 字节对齐。需要注意的是，虽然它在一般情况下可以作为内存拷贝使用，但只有当源地址位于全局内存、目标地址位于共享内存且两者均可按 16、8 或 4 字节对齐寻址时，操作才是异步执行的。异步拷贝的数据必须在调用 `wait` 或 `wait_prior`（用于指示对应阶段已将数据搬运至共享内存）之后才能被读取。

等待所有未完成请求会损失部分灵活性（但换来代码简洁性）。为了高效重叠数据传输与计算执行，关键在于能够在等待并处理第 **N** 个请求的同时发起第 **N+1** 个 `memcpy_async` 请求。为此，应使用 `memcpy_async` 并配合基于阶段的集合 `wait_prior` API 进行等待。详见下文 `wait` 与 `wait_prior` 小节。

用法 1：

```cpp
template <typename TyGroup, typename TyElem, typename TyShape>
void memcpy_async(
  const TyGroup &group,
  TyElem *__restrict__ _dst,
  const TyElem *__restrict__ _src,
  const TyShape &shape
);
```

执行 **`shape` 字节**的拷贝。

用法 2：

```cpp
template <typename TyGroup, typename TyElem, typename TyDstLayout, typename TySrcLayout>
void memcpy_async(
  const TyGroup &group,
  TyElem *__restrict__ dst,
  const TyDstLayout &dstLayout,
  const TyElem *__restrict__ src,
  const TySrcLayout &srcLayout
);
```

执行 **`min(dstLayout, srcLayout)` 个元素**的拷贝。如果布局（layout）的类型为 `cuda::aligned_size_t<N>`，则两者必须指定相同的对齐值。

> **勘误（Errata）**：CUDA 11.1 中引入的同时带有源布局与目标布局参数的 `memcpy_async` API 期望布局以**元素个数**而非字节数给出。元素类型由 `TyElem` 推导得出，其大小为 `sizeof(TyElem)`。如果使用 `cuda::aligned_size_t<N>` 作为布局类型，则指定的元素个数乘以 `sizeof(TyElem)` 必须是 `N` 的倍数，且建议使用 `std::byte` 或 `char` 作为元素类型。

如果拷贝指定的 `shape` 或布局类型为 `cuda::aligned_size_t<N>`，则对齐保证至少为 `min(16, N)`。在此情况下，`dst` 与 `src` 指针均须按 `N` 字节对齐，且所拷贝的总字节数必须是 `N` 的倍数。

**代码生成要求**：最低计算能力 5.0；计算能力 8.0 及以上支持真正异步执行；需要 C++11。

需要包含头文件 `cooperative_groups/memcpy_async.h`。

**示例：**

```cpp
/// This example streams elementsPerThreadBlock worth of data from global memory
/// into a limited sized shared memory (elementsInShared) block to operate on.
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

namespace cg = cooperative_groups;

__global__ void kernel(int* global_data) {
    cg::thread_block tb = cg::this_thread_block();
    const size_t elementsPerThreadBlock = 16 * 1024;
    const size_t elementsInShared = 128;
    __shared__ int local_smem[elementsInShared];

    size_t copy_count;
    size_t index = 0;
    while (index < elementsPerThreadBlock) {
        cg::memcpy_async(tb, local_smem, elementsInShared, global_data + index, elementsPerThreadBlock - index);
        copy_count = min(elementsInShared, elementsPerThreadBlock - index);
        cg::wait(tb);
        // Work with local_smem
        index += copy_count;
    }
}
```

#### 5.7.3.2.2. `wait` 与 `wait_prior`

```cpp
template <typename TyGroup>
void wait(TyGroup & group);

template <unsigned int NumStages, typename TyGroup>
void wait_prior(TyGroup & group);
```

`wait` 和 `wait_prior` 集合操作用于等待 `memcpy_async` 拷贝完成。`wait` 会阻塞调用线程直到此前所有拷贝均已完成。`wait_prior` 允许最近的 `NumStages` 个阶段仍处于未完成状态，并等待此前的全部请求完成。因此，若共发起了 `N` 个拷贝请求，它会一直等待直到前 `N - NumStages` 个请求完成，而最后 `NumStages` 个请求可能仍在执行中。`wait` 和 `wait_prior` 均会同步所指定的线程组。

**代码生成要求**：最低计算能力 5.0；计算能力 8.0 及以上支持异步执行；需要 C++11。

需要包含头文件 `cooperative_groups/memcpy_async.h`。

**示例：**

```cpp
/// This example streams elementsPerThreadBlock worth of data from global memory
/// into a limited sized shared memory (elementsInShared) block to operate on in
/// multiple (two) stages. As stage N is kicked off, we can wait on and operate on stage N-1.
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

namespace cg = cooperative_groups;

__global__ void kernel(int* global_data) {
    cg::thread_block tb = cg::this_thread_block();
    const size_t elementsPerThreadBlock = 16 * 1024 + 64;
    const size_t elementsInShared = 128;
    __align__(16) __shared__ int local_smem[2][elementsInShared];
    int stage = 0;
    // First kick off an extra request
    size_t copy_count = elementsInShared;
    size_t index = copy_count;
    cg::memcpy_async(tb, local_smem[stage], elementsInShared, global_data, elementsPerThreadBlock - index);
    while (index < elementsPerThreadBlock) {
        // Now we kick off the next request...
        cg::memcpy_async(tb, local_smem[stage ^ 1], elementsInShared, global_data + index, elementsPerThreadBlock - index);
        // ... but we wait on the one before it
        cg::wait_prior<1>(tb);

        // Its now available and we can work with local_smem[stage] here
        // (...)
        //

        // Calculate the amount of data that was actually copied, for the next iteration.
        copy_count = min(elementsInShared, elementsPerThreadBlock - index);
        index += copy_count;

        // A cg::sync(tb) might be needed here depending on whether
        // the work done with local_smem[stage] can release threads to race ahead or not
        // Wrap to the next stage
        stage ^= 1;
    }
    cg::wait(tb);
    // The last local_smem[stage] can be handled here
}
```

### 5.7.3.3. `cooperative_groups/partition.h`

#### 5.7.3.3.1. `tiled_partition`

```cpp
template <unsigned int Size, typename ParentT>
thread_block_tile<Size, ParentT> tiled_partition(const ParentT& g);
```

```cpp
thread_group tiled_partition(const thread_group& parent, unsigned int tilesz);
```

`tiled_partition` 方法是一种集合操作，可将父组按一维行主序（row-major）划分为若干分块子组。总共会创建 `size(parent) / tilesz` 个子组，因此父组大小必须能被 `Size` 整除。允许的父组类型为 `thread_block` 或 `thread_block_tile`。

底层实现可能会导致调用线程等待，直到父组中所有成员均已调用该操作后才继续执行。非模板版本的功能仅限于原生硬件尺寸（1/2/4/8/16/32），且 `cg::size(parent)` 必须大于 `Size` 参数。模板化版本的 `tiled_partition` 同时支持 64/128/256/512 尺寸，但在计算能力 7.5 及以下硬件上需要额外步骤，详情参见 `class thread_block_tile` 一节。

**代码生成要求**：最低计算能力 5.0；尺寸大于 32 时需要 C++11。

#### 5.7.3.3.2. `labeled_partition`

```cpp
template <typename Label>
coalesced_group labeled_partition(const coalesced_group& g, Label label);
```

```cpp
template <unsigned int Size, typename Label>
coalesced_group labeled_partition(const thread_block_tile<Size>& g, Label label);
```

`labeled_partition` 方法是一种集合操作，将父组划分为若干一维子组，且每个子组内的线程彼此聚合（coalesced）。实现会评估条件标签 `label`，并将持有相同 `label` 值的线程分配到同一个子组中。

`Label` 可以是任意整型类型。

实现可能会导致调用线程等待，直到父组的所有成员都调用了该操作后才恢复执行。

**注意**：该功能仍在评估阶段，未来可能会有轻微变动。

**代码生成要求**：最低计算能力 7.0；需要 C++11。

#### 5.7.3.3.3. `binary_partition`

```cpp
coalesced_group binary_partition(const coalesced_group& g, bool pred);
```

```cpp
template <unsigned int Size>
coalesced_group binary_partition(const thread_block_tile<Size>& g, bool pred);
```

`binary_partition()` 方法是一种集合操作，将父组划分为一维聚合子组。实现会评估布尔谓词 `pred`，并将具有相同谓词值的线程分入同一子组。这是 `labeled_partition()` 的特化形式，其标签只能取 0 或 1。

实现可能会导致调用线程等待，直到父组的所有成员都调用了该操作后才恢复执行。

**示例：**

```cpp
/// This example divides a 32-sized tile into a group with odd
/// numbers and a group with even numbers
__global__ void oddEven(int *inputArr) {
    auto block = cg::this_thread_block();
    auto tile32 = cg::tiled_partition<32>(block);

    // inputArr contains random integers
    int elem = inputArr[block.thread_rank()];
    // after this, tile32 is split into 2 groups,
    // a subtile where elem&1 is true and one where its false
    auto subtile = cg::binary_partition(tile32, (elem & 1));
}
```

### 5.7.3.4. `cooperative_groups/reduce.h`

#### 5.7.3.4.1. `Reduce` 算子

以下是可与 `reduce` 配合使用的若干基础算子函数对象（function objects）原型：

```cpp
namespace cooperative_groups {
  template <typename Ty>
  struct cg::plus;

  template <typename Ty>
  struct cg::less;

  template <typename Ty>
  struct cg::greater;

  template <typename Ty>
  struct cg::bit_and;

  template <typename Ty>
  struct cg::bit_xor;

  template <typename Ty>
  struct cg::bit_or;
}
```

`reduce` 受限于实现在编译期所能获取的信息。因此，为了能够利用计算能力 8.0 中引入的硬件规约原语，`cg::` 命名空间暴露了若干直接映射硬件操作的函数对象。这些对象与 C++ STL 中的函数对象相似，但 `less`/`greater` 除外——之所以与 STL 存在差异，是因为这些函数对象的设计目标是精确镜像硬件原语的语义。

**功能说明：**

- `cg::plus`：接受两个值，使用 `operator+` 返回两者之和。
- `cg::less`：接受两个值，使用 `operator<` 返回较小者。与 STL 不同，它**返回较小的数值本身**而非布尔值。
- `cg::greater`：接受两个值，使用 `operator<` 返回较大者。与 STL 不同，它**返回较大的数值本身**而非布尔值。
- `cg::bit_and`：接受两个值，返回 `operator&` 的结果。
- `cg::bit_xor`：接受两个值，返回 `operator^` 的结果。
- `cg::bit_or`：接受两个值，返回 `operator|` 的结果。

**示例：**

```cpp
{
    // cg::plus<int> is specialized within cg::reduce and calls __reduce_add_sync(...) on CC 8.0+
    cg::reduce(tile, (int)val, cg::plus<int>());

    // cg::plus<float> fails to match with an accelerator and instead performs a standard shuffle based reduction
    cg::reduce(tile, (float)val, cg::plus<float>());

    // While individual components of a vector are supported, reduce will not use hardware intrinsics for the following
    // It will also be necessary to define a corresponding operator for vector and any custom types that may be used
    int4 vec = {...};
    cg::reduce(tile, vec, cg::plus<int4>())

    // Finally lambdas and other function objects cannot be inspected for dispatch
    // and will instead perform shuffle based reductions using the provided function object.
    cg::reduce(tile, (int)val, [](int l, int r) -> int {return l + r;});
}
```

#### 5.7.3.4.2. `reduce`

```cpp
template <typename TyGroup, typename TyArg, typename TyOp>
auto reduce(const TyGroup& group, TyArg&& val, TyOp&& op) -> decltype(op(val, val));
```

`reduce` 对传入组内每个线程提供的数据执行规约操作。在计算能力 8.0 及以上设备上，该函数会针对算术加法、最小值、最大值以及按位与（AND）、按位或（OR）、按位异或（XOR）操作启用硬件加速，同时在旧代硬件上提供软件回退路径。仅 4 字节（4B）类型可获得硬件加速。

- `group`：合法的组类型为 `coalesced_group` 和 `thread_block_tile`。
- `val`：满足以下要求的任意类型：
  - 满足平凡可复制，即 `is_trivially_copyable<TyArg>::value == true`。
  - 对于 `coalesced_group` 和大小小于或等于 32 的分块，需满足 `sizeof(T) <= 32`；对于更大的分块，需满足 `sizeof(T) <= 8`。
  - 针对给定的函数对象具备相应的算术或比较运算符。

**注意**：组内不同线程可以为此参数传入不同的值。

- `op`：对整型类型能够触发硬件加速的合法函数对象包括 `plus()`、`less()`、`greater()`、`bit_and()`、`bit_xor()`、`bit_or()`。必须显式构造这些对象，因此需要提供模板实参 `TyVal`，例如 `plus<int>()`。`reduce` 也支持 lambda 表达式以及其他可通过 `operator()` 调用的函数对象。

**异步规约（Asynchronous reduce）：**

```cpp
template <typename TyGroup, typename TyArg, typename TyAtomic, typename TyOp>
void reduce_update_async(const TyGroup& group, TyAtomic& atomic, TyArg&& val, TyOp&& op);

template <typename TyGroup, typename TyArg, typename TyAtomic, typename TyOp>
void reduce_store_async(const TyGroup& group, TyAtomic& atomic, TyArg&& val, TyOp&& op);

template <typename TyGroup, typename TyArg, typename TyOp>
void reduce_store_async(const TyGroup& group, TyArg* ptr, TyArg&& val, TyOp&& op);
```

`*_async` 变体 API 会异步计算规约结果，并由参与线程之一将其存储或更新到指定目标，而不是向每个线程返回结果。要观察这些异步调用的效果，需要对调用线程组或包含它们的更大线程组执行同步。

- 对于原子存储或原子更新变体，`atomic` 参数可以是 CUDA C++ 标准库提供的 `cuda::atomic` 或 `cuda::atomic_ref`。该变体仅在支持 CUDA C++ 标准库对应类型的平台与设备上可用。规约结果将按照指定的 `op` 原子更新到 `atomic` 中（例如使用 `cg::plus()` 时将结果原子加到 `atomic` 上）。`atomic` 持有的类型必须与 `TyArg` 一致。该原子对象的作用域（scope）必须包含组内所有线程；若多个组并发操作同一个原子对象，则其作用域必须涵盖所有使用该原子对象的组内全部线程。原子更新采用松弛内存序（relaxed memory ordering）。
- 对于指针存储变体，规约结果将以弱内存序（weakly）写入目标指针 `dst`。

### 5.7.3.5. `cooperative_groups/scan.h`

#### 5.7.3.5.1. `inclusive_scan` 与 `exclusive_scan`

```cpp
template <typename TyGroup, typename TyVal, typename TyFn>
auto inclusive_scan(const TyGroup& group, TyVal&& val, TyFn&& op) -> decltype(op(val, val));

template <typename TyGroup, typename TyVal>
TyVal inclusive_scan(const TyGroup& group, TyVal&& val);

template <typename TyGroup, typename TyVal, typename TyFn>
auto exclusive_scan(const TyGroup& group, TyVal&& val, TyFn&& op) -> decltype(op(val, val));

template <typename TyGroup, typename TyVal>
TyVal exclusive_scan(const TyGroup& group, TyVal&& val);
```

`inclusive_scan` 和 `exclusive_scan` 对传入组中每个线程提供的数据执行前缀扫描（scan）操作。对于 `exclusive_scan`，每个线程得到的结果是所有 `thread_rank` 严格小于该线程的其他线程数据的规约；而 `inclusive_scan` 的结果还会包含调用线程自身的数据。

- `group`：合法的组类型为 `coalesced_group` 和 `thread_block_tile`。
- `val`：满足以下要求的任意类型：
  - 满足平凡可复制，即 `is_trivially_copyable<TyArg>::value == true`。
  - 对于 `coalesced_group` 和大小小于或等于 32 的分块，需满足 `sizeof(T) <= 32`；对于更大的分块，需满足 `sizeof(T) <= 8`。
  - 针对给定的函数对象具备相应的算术或比较运算符。

**注意**：组内不同线程可以为此参数传入不同的值。

- `op`：为方便使用而定义的函数对象包括 `cooperative_groups/reduce.h` 中所述的 `plus()`、`less()`、`greater()`、`bit_and()`、`bit_xor()`、`bit_or()`。这些对象必须显式构造，因此需要模板参数 `TyVal`，例如 `plus<int>()`。`inclusive_scan` 与 `exclusive_scan` 也支持 lambda 表达式及其他可通过 `operator()` 调用的函数对象。省略该参数的重载默认使用 `cg::plus<TyVal>()`。

**扫描更新（Scan update）：**

```cpp
template <typename TyGroup, typename TyAtomic, typename TyVal, typename TyFn>
auto inclusive_scan_update(const TyGroup& group, TyAtomic& atomic, TyVal&& val, TyFn&& op) -> decltype(op(val, val));

template <typename TyGroup, typename TyAtomic, typename TyVal>
TyVal inclusive_scan_update(const TyGroup& group, TyAtomic& atomic, TyVal&& val);

template <typename TyGroup, typename TyAtomic, typename TyVal, typename TyFn>
auto exclusive_scan_update(const TyGroup& group, TyAtomic& atomic, TyVal&& val, TyFn&& op) -> decltype(op(val, val));

template <typename TyGroup, typename TyAtomic, typename TyVal>
TyVal exclusive_scan_update(const TyGroup& group, TyAtomic& atomic, TyVal&& val);
```

`*_scan_update` 集合操作额外接收一个 `atomic` 参数，其类型可以是 CUDA C++ 标准库提供的 `cuda::atomic` 或 `cuda::atomic_ref`。这些变体仅在支持 CUDA C++ 标准库对应类型的平台与设备上可用。它们会将组内所有线程输入值的总规约结果按照 `op` 更新到 `atomic` 中，并将 `atomic` 更新前的旧值与各线程的扫描结果合并后返回。`atomic` 持有的类型必须与 `TyVal` 一致。该原子对象的作用域必须包含组内所有线程；若多个组并发使用同一个原子对象，其作用域必须涵盖所有相关组内的全部线程。原子更新采用松弛内存序（relaxed memory ordering）。

以下伪代码演示了扫描更新变体的工作原理：

```cpp
/*
 inclusive_scan_update behaves as the following block,
 except both reduce and inclusive_scan is calculated simultaneously.
auto total = reduce(group, val, op);
TyVal old;
if (group.thread_rank() == selected_thread) {
    atomically {
        old = atomic.load();
        atomic.store(op(old, total));
    }
}
old = group.shfl(old, selected_thread);
return op(inclusive_scan(group, val, op), old);
*/
```

需要包含头文件 `cooperative_groups/scan.h`。

**使用 `exclusive_scan` 实现流压缩（stream compaction）的示例：**

```cpp
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
namespace cg = cooperative_groups;

// put data from input into output only if it passes test_fn predicate
template<typename Group, typename Data, typename TyFn>
__device__ int stream_compaction(Group &g, Data *input, int count, TyFn&& test_fn, Data *output) {
    int per_thread = count / g.num_threads();
    int thread_start = min(g.thread_rank() * per_thread, count);
    int my_count = min(per_thread, count - thread_start);

    // get all passing items from my part of the input
    //  into a contagious part of the array and count them.
    int i = thread_start;
    while (i < my_count + thread_start) {
        if (test_fn(input[i])) {
            i++;
        }
        else {
            my_count--;
            input[i] = input[my_count + thread_start];
        }
    }

    // scan over counts from each thread to calculate my starting
    //  index in the output
    int my_idx = cg::exclusive_scan(g, my_count);

    for (i = 0; i < my_count; ++i) {
        output[my_idx + i] = input[thread_start + i];
    }
    // return the total number of items in the output
    return g.shfl(my_idx + my_count, g.num_threads() - 1);
}
```

**使用 `exclusive_scan_update` 实现动态缓冲区空间分配的示例：**

```cpp
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
namespace cg = cooperative_groups;

// Buffer partitioning is static to make the example easier to follow,
// but any arbitrary dynamic allocation scheme can be implemented by replacing this function.
__device__ int calculate_buffer_space_needed(cg::thread_block_tile<32>& tile) {
    return tile.thread_rank() % 2 + 1;
}

__device__ int my_thread_data(int i) {
    return i;
}

__global__ void kernel() {
    __shared__ extern int buffer[];
    __shared__ cuda::atomic<int, cuda::thread_scope_block> buffer_used;

    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    buffer_used = 0;
    block.sync();

    // each thread calculates buffer size it needs
    int buf_needed = calculate_buffer_space_needed(tile);

    // scan over the needs of each thread, result for each thread is an offset
    // of that thread’s part of the buffer. buffer_used is atomically updated with
    // the sum of all thread's inputs, to correctly offset other tile’s allocations
    int buf_offset =
        cg::exclusive_scan_update(tile, buffer_used, buf_needed);

    // each thread fills its own part of the buffer with thread specific data
    for (int i = 0 ; i < buf_needed ; ++i) {
        buffer[buf_offset + i] = my_thread_data(i);
    }

    block.sync();
    // buffer_used now holds total amount of memory allocated
    // buffer is {0, 0, 1, 0, 0, 1 ...};
}
```

### 5.7.3.6. `cooperative_groups/sync.h`

#### 5.7.3.6.1. `barrier_arrive` 与 `barrier_wait`

```cpp
T::arrival_token T::barrier_arrive();
void T::barrier_wait(T::arrival_token&&);
```

`barrier_arrive` 和 `barrier_wait` 成员函数提供了与 `cuda::barrier` 类似的同步 API。协作组会自动初始化组屏障，但由于这些操作具有集合性质，arrive 和 wait 操作有一项额外约束：组内所有线程在每个阶段必须各执行一次 arrive 和 wait。当某个组调用 `barrier_arrive` 后，在通过 `barrier_wait` 观测到该屏障阶段完成之前，对该组调用任何集合操作或另一次屏障到达均属于未定义行为。阻塞在 `barrier_wait` 上的线程可以在其他线程调用 `barrier_wait` 之前被释放，但前提是组内所有线程均已调用 `barrier_arrive`。组类型 `T` 可以是任意隐式组（implicit groups）。这一机制允许线程在到达屏障之后、等待同步完成之前执行独立工作，从而隐藏部分同步延迟。`barrier_arrive` 返回一个 `arrival_token` 对象，必须将其传入对应的 `barrier_wait`；该令牌在传入后即被消耗，不可再用于另一次 `barrier_wait` 调用。

**使用 `barrier_arrive` 和 `barrier_wait` 跨集群同步共享内存初始化的示例：**

```cpp
#include <cooperative_groups.h>

using namespace cooperative_groups;

void __device__ init_shared_data(const thread_block& block, int *data);
void __device__ local_processing(const thread_block& block);
void __device__ process_shared_data(const thread_block& block, int *data);

__global__ void cluster_kernel() {
    extern __shared__ int array[];
    auto cluster = this_cluster();
    auto block   = this_thread_block();

    // Use this thread block to initialize some shared state
    init_shared_data(block, &array[0]);

    auto token = cluster.barrier_arrive(); // Let other blocks know this block is running and data was initialized

    // Do some local processing to hide the synchronization latency
    local_processing(block);

    // Map data in shared memory from the next block in the cluster
    int *dsmem = cluster.map_shared_rank(&array[0], (cluster.block_rank() + 1) % cluster.num_blocks());

    // Make sure all other blocks in the cluster are running and initialized shared data before accessing dsmem
    cluster.barrier_wait(std::move(token));

    // Consume data in distributed shared memory
    process_shared_data(block, dsmem);
    cluster.sync();
}
```

#### 5.7.3.6.2. `sync`

```cpp
static void T::sync();

template <typename T>
void sync(T& group);
```

`sync` 用于同步组内指定的全部线程。组类型 `T` 可以是任意现有组类型，因为所有组类型均支持同步。它既可作为每种组类型的成员函数调用，也可作为接收组对象作为参数的自由函数调用。

##### 5.7.3.6.2.1. 网格同步（Grid Synchronization）

在引入协作组之前，CUDA 编程模型仅允许在核函数执行结束的边界处进行线程块间同步。核函数边界会伴随状态的隐式失效，进而可能带来性能开销。

例如，在某些应用场景下，程序包含大量小核函数，每个核函数代表一条处理流水线中的一个阶段。在传统 CUDA 编程模型中，这些核函数边界是必需的，以确保执行上一流水线阶段的线程块在下一阶段的线程块消费数据前已经生产出数据。在此类场景下，提供全局跨线程块同步的能力使应用能够重构为常驻线程块（persistent thread blocks），当某个阶段完成时直接在设备端完成同步。

要在核函数内部跨整个网格同步，只需调用 `grid.sync()` 函数：

```cpp
grid_group grid = this_grid();
grid.sync();
```

而在启动核函数时，不能使用 `<<<...>>>` 执行配置语法，必须改用 CUDA 运行时启动 API `cudaLaunchCooperativeKernel` 或其对应的 CUDA 驱动 API。

**示例：**

为了保证所有线程块能够同时驻留在 GPU 上（co-residency），必须谨慎计算所启动的线程块数量。例如，可以按与 SM 数量相等的线程块数来启动：

```cpp
int dev = 0;
cudaDeviceProp deviceProp;
cudaGetDeviceProperties(&deviceProp, dev);
// initialize, then launch
cudaLaunchCooperativeKernel((void*)my_kernel, deviceProp.multiProcessorCount, numThreads, args);
```

或者，也可以使用占用率计算器（occupancy calculator）计算单个 SM 上最多可同时容纳的线程块数量，从而最大化暴露的并行度：

```cpp
/// This will launch a grid that can maximally fill the GPU, on the default stream with kernel arguments
int numBlocksPerSm = 0;
 // Number of threads my_kernel will be launched with
int numThreads = 128;
cudaDeviceProp deviceProp;
cudaGetDeviceProperties(&deviceProp, dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSm, my_kernel, numThreads, 0);
// launch
void *kernelArgs[] = { /* add kernel args */ };
dim3 dimBlock(numThreads, 1, 1);
dim3 dimGrid(deviceProp.multiProcessorCount*numBlocksPerSm, 1, 1);
cudaLaunchCooperativeKernel((void*)my_kernel, dimGrid, dimBlock, kernelArgs);
```

良好的工程实践是在启动前先通过查询设备属性 `cudaDevAttrCooperativeLaunch` 来确认设备是否支持协作启动：

```cpp
int dev = 0;
int supportsCoopLaunch = 0;
cudaDeviceGetAttribute(&supportsCoopLaunch, cudaDevAttrCooperativeLaunch, dev);
```

如果设备 0 支持该属性，`supportsCoopLaunch` 将被设为 1。该特性仅支持计算能力 6.0 及以上的设备。此外，运行环境还需满足以下条件之一：

- 未启用 MPS 的 Linux 平台
- 启用了 MPS 且设备计算能力为 7.0 及以上的 Linux 平台
- 最新版 Windows 平台

## 5.7.4. CUDA 设备端运行时（CUDA Device Runtime）

CUDA 设备端运行时（CUDA Device Runtime）是一套可在核函数代码内部调用的 API，提供了许多与主机端 CUDA Runtime API 相同的功能。这些 API 最常用于 CUDA 动态并行（Dynamic Parallelism）或设备端图启动（Device Graph Launch）场景。

### 5.7.4.1. 在 CUDA 代码中包含设备端运行时 API

与主机端运行时 API 类似，CUDA 设备端运行时 API 的函数原型会在程序编译期间自动包含，无需显式包含 `cuda_device_runtime_api.h`。

### 5.7.4.2. CUDA 设备端运行时中的内存

#### 5.7.4.2.1. 配置选项

设备端运行时系统软件的资源分配通过主机程序中的 `cudaDeviceSetLimit()` API 进行控制。必须在启动任何核函数之前设置这些限额，且在 GPU 活跃运行程序期间不得更改。

可设置的命名限额如下：

| 限额（Limit） | 行为说明（Behavior） |
| --- | --- |
| `cudaLimitDevRuntimePendingLaunchCount` | 控制为尚未开始执行的核函数启动与事件（因依赖尚未解除或执行资源不足而挂起）预留的缓冲内存大小。当缓冲区已满时，在设备端核函数启动期间尝试分配启动槽位会失败并返回 `cudaErrorLaunchOutOfResources`，而尝试分配事件槽位会失败并返回 `cudaErrorMemoryAllocation`。默认启动槽位数量为 2048。应用程序可通过设置 `cudaLimitDevRuntimePendingLaunchCount` 来增加启动槽位和/或事件槽位的数量。分配的事件槽位数量为该限额值的两倍。 |
| `cudaLimitStackSize` | 控制每个 GPU 线程的栈大小（单位为字节）。CUDA 驱动会在每次核函数启动时按需自动增大每线程栈大小，且该大小在核函数结束后不会重置回初始值。如需将每线程栈大小设为其他值，可调用 `cudaDeviceSetLimit()` 进行设置。栈将立即调整大小；如有必要，设备将阻塞直至此前所有请求的任务完成。可调用 `cudaDeviceGetLimit()` 查询当前的每线程栈大小。 |

#### 5.7.4.2.2. 分配与生命周期

`cudaMalloc()` 和 `cudaFree()` 在主机端与设备端环境中具有截然不同的语义。在主机端调用时，`cudaMalloc()` 从未使用的设备内存中分配一块新区域；而在设备端运行时中调用时，这些函数会映射到设备端的 `malloc()` 和 `free()`。这意味着在设备端环境中，可分配内存总量受限于设备端 `malloc()` 堆大小（可能小于可用的未使用设备内存）。此外，在主机程序中对由设备端 `cudaMalloc()` 分配的指针调用 `cudaFree()` 是错误的，反之亦然。

|  | 主机端调用 `cudaMalloc()` | 设备端调用 `cudaMalloc()` |
| --- | --- | --- |
| 主机端调用 `cudaFree()` | 支持 | 不支持 |
| 设备端调用 `cudaFree()` | 不支持 | 支持 |
| 分配上限 | 可用设备内存 | `cudaLimitMallocHeapSize` |

##### 5.7.4.2.2.1. 内存声明

###### 5.7.4.2.2.1.1. 设备内存与常量内存

在文件作用域中使用 `__device__` 或 `__constant__` 内存空间修饰符声明的内存，在使用设备端运行时时表现完全一致。无论核函数最初是由主机端还是设备端运行时启动，所有核函数都可以读写设备变量。同样，所有核函数对模块作用域中声明的 `__constant__` 变量都具有一致的视图。

###### 5.7.4.2.2.1.2. 纹理与表面（Textures and Surfaces）

设备端运行时不允许在设备代码内部创建或销毁纹理对象（texture objects）或表面对象（surface objects）。由主机端创建的纹理与表面对象可以在设备端自由使用和传递。无论在何处创建，动态创建的纹理对象始终有效，并且可以从父核函数传递给子核函数。

> **注意**：设备端运行时不支持在设备端启动的核函数中使用遗留的模块作用域（即计算能力 2.0 或 Fermi 风格）纹理与表面。模块作用域（遗留）纹理可以由主机端创建并像普通核函数那样在设备代码中使用，但仅能由顶层核函数（即由主机端启动的核函数）使用。

###### 5.7.4.2.2.1.3. 共享内存变量声明

在 CUDA C++ 中，共享内存既可以声明为静态大小的文件作用域或函数作用域变量，也可以声明为 `extern` 变量并在运行时由核函数调用者通过启动配置参数指定其大小。这两种声明方式在设备端运行时下均合法。

```cpp
__global__ void permute(int n, int *data) {
   extern __shared__ int smem[];
   if (n <= 1)
       return;

   smem[threadIdx.x] = data[threadIdx.x];
   __syncthreads();

   permute_data(smem, n);
   __syncthreads();

   // Write back to GMEM since we can't pass SMEM to children.
   data[threadIdx.x] = smem[threadIdx.x];
   __syncthreads();

   if (threadIdx.x == 0) {
       permute<<< 1, 256, n/2*sizeof(int) >>>(n/2, data);
       permute<<< 1, 256, n/2*sizeof(int) >>>(n/2, data+n/2);
   }
}

void host_launch(int *data) {
    permute<<< 1, 256, 256*sizeof(int) >>>(256, data);
}
```

###### 5.7.4.2.2.1.4. 常量内存

常量内存不得从设备端修改。它们只能由主机端修改；但如果存在并发运行的网格在其生命周期的任何时刻访问该常量，则主机端修改该常量的行为是未定义的。

###### 5.7.4.2.2.1.5. 符号地址

由于所有全局作用域的设备变量都位于核函数的可见地址空间中，因此在核函数内部可以直接通过取地址运算符 `&` 引用设备端符号（即标有 `__device__` 的变量）。这同样适用于 `__constant__` 符号，但此时得到的指针指向只读数据。

既然设备端符号可以直接引用，那些按符号名操作的 CUDA 运行时 API（例如 `cudaMemcpyToSymbol()` 或 `cudaGetSymbolAddress()`）便没有必要，因此设备端运行时不提供这些 API。这也意味着无法在运行中的核函数内修改常量数据（即便在子核函数启动之前也不行），因为对 `__constant__` 空间的引用是只读的。

### 5.7.4.3. SM ID 与 Warp ID

请注意，在 PTX 中 `%smid` 和 `%warpid` 被定义为易变值（volatile values）。为了更高效地管理资源，设备端运行时可能会将线程块重新调度到不同的 SM 上。因此，在一个线程或线程块的整个生命周期内依赖 `%smid` 或 `%warpid` 保持不变是不安全的。

### 5.7.4.4. 启动设置 API（Launch Setup APIs）

设备端核函数启动（Device-Side Kernel Launch）机制描述了在设备代码中使用与主机 CUDA Runtime API 相同的三尖括号（`<<<...>>>`）记法来启动核函数的语法。

核函数启动是一项通过设备端运行时库暴露的系统级机制，也可以通过 `cudaGetParameterBuffer()` 和 `cudaLaunchDevice()` API 直接在 PTX 层面调用。CUDA 应用程序被允许自行直接调用这些 API，其使用要求与在 PTX 中调用相同。在这两种情况下，用户都必须负责按照规范格式正确填充所有必需的数据结构；这些数据结构保证向后兼容。

与主机端启动一样，设备端的 `<<<>>>` 运算符会映射到底层的核函数启动 API，从而允许直接面向 PTX 编程的用户执行核函数启动。NVCC 编译器前端会将 `<<<>>>` 翻译为这些调用。

| 运行时 API 启动函数 | 与主机运行时行为的差异说明（若无说明则行为一致） |
| --- | --- |
| `cudaGetParameterBuffer` | 由 `<<<>>>` 自动生成。注意其 API 与主机端对应函数不同。 |
| `cudaLaunchDevice` | 由 `<<<>>>` 自动生成。注意其 API 与主机端对应函数不同。 |

这些启动函数的 API 不同于主机端 CUDA Runtime API，其定义如下：

```cpp
extern __device__ cudaError_t cudaGetParameterBuffer(void **params);
extern __device__ cudaError_t cudaLaunchDevice(void *kernel,
                                        void *params, dim3 gridDim,
                                        dim3 blockDim,
                                        unsigned int sharedMemSize = 0,
                                        cudaStream_t stream = 0);
```

### 5.7.4.5. 设备管理

设备端运行时不支持多 GPU 操作；它只能操作当前正在执行代码所在的设备。不过，它允许查询系统中任意支持 CUDA 的设备的属性。

### 5.7.4.6. API 参考

本节详述设备端运行时所支持的 CUDA Runtime API 子集。主机端与设备端运行时 API 语法完全一致；除非特别指明，语义也保持一致。下表给出了设备端 API 相对于主机端版本的总览：

| 运行时 API 函数 | 详细说明 |
| --- | --- |
| `cudaDeviceGetCacheConfig` | |
| `cudaDeviceGetLimit` | |
| `cudaGetLastError` | 最近错误为每线程（per-thread）状态，而非每线程块（per-block）状态 |
| `cudaPeekAtLastError` | |
| `cudaGetErrorString` | |
| `cudaGetDeviceCount` | |
| `cudaDeviceGetAttribute` | 可返回系统中任意设备的属性 |
| `cudaGetDevice` | 始终返回与主机端视角一致的当前设备 ID |
| `cudaStreamCreateWithFlags` | 必须传入 `cudaStreamNonBlocking` 标志 |
| `cudaStreamDestroy` | |
| `cudaStreamWaitEvent` | |
| `cudaEventCreateWithFlags` | 必须传入 `cudaEventDisableTiming` 标志 |
| `cudaEventRecord` | |
| `cudaEventDestroy` | |
| `cudaFuncGetAttributes` | |
| `cudaMemcpyAsync` | 关于所有 `memcpy`/`memset` 函数的说明：仅支持异步 `memcpy`/`memset` 函数；仅允许设备到设备（device-to-device）的 `memcpy`；不得传入局部内存（local memory）或共享内存（shared memory）指针 |
| `cudaMemcpy2DAsync` | |
| `cudaMemcpy3DAsync` | |
| `cudaMemsetAsync` | |
| `cudaMemset2DAsync` | |
| `cudaMemset3DAsync` | |
| `cudaRuntimeGetVersion` | |
| `cudaMalloc` | 不得在设备端对主机端创建的指针调用 `cudaFree`，反之亦然 |
| `cudaFree` | |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | |
| `cudaOccupancyMaxPotentialBlockSize` | |
| `cudaOccupancyMaxPotentialBlockSizeVariableSMem` | |

### 5.7.4.7. API 错误与启动失败

与主机端 CUDA 运行时一样，任何函数都可能返回错误码。最近返回的错误码会被记录下来，并可通过 `cudaGetLastError()` 获取。错误是按线程独立记录的（per-thread），以便每个线程都能识别自身最近产生的错误。错误码类型为 `cudaError_t`。

与主机端启动类似，设备端启动可能因多种原因（如非法参数等）而失败。用户必须调用 `cudaGetLastError()` 以判断启动是否产生了错误；但是，启动后未报错并不意味着子核函数已经成功执行完毕。

对于设备端异常（例如访问非法地址），子网格中产生的错误会被返回到主机端。

### 5.7.4.8. 设备端运行时流（Device Runtime Streams）

CUDA 设备端运行时暴露了一些特殊的命名流（named streams），可为从设备端启动的核函数和图（graphs）提供特定行为。与设备端图启动相关的命名流已在设备端启动（Device Launch）章节中介绍。另外两个可用于 CUDA 设备端运行时中核函数与内存拷贝操作的命名流是 `cudaStreamFireAndForget` 与 `cudaStreamTailLaunch`（注：原文此处笔误重复写了两遍 `cudaStreamTailLaunch`，下文两节分别详述这两个命名流）。本节将详细说明这些命名流的具体行为。

设备端运行时同时支持命名流和未命名（NULL）流。流句柄不得传递给父网格或子网格——换言之，流应当被视为创建它的那个网格所私有。

主机端 NULL 流的跨流屏障语义在设备端不受支持（详见下文）。为了与主机运行时保持语义兼容，所有设备端流都必须使用 `cudaStreamCreateWithFlags()` API 并传入 `cudaStreamNonBlocking` 标志来创建。CUDA 设备端运行时中不提供 `cudaStreamCreate()` API。

由于设备端运行时不支持 `cudaStreamSynchronize()` 和 `cudaStreamQuery()`，当应用程序需要获知在流中启动的子核函数何时完成时，应当改为向 `cudaStreamTailLaunch` 流启动一个核函数。

#### 5.7.4.8.1. 隐式（NULL）流

在主机程序中，未命名（NULL）流与其他流之间具有额外的屏障同步语义（详见阻塞流、非阻塞流与默认流章节）。设备端运行时提供了一个在单个线程块内所有线程之间共享的隐式未命名流；但由于所有命名流都必须使用 `cudaStreamNonBlocking` 标志创建，提交到 NULL 流的工作不会对任何其他流（包括其他线程块的 NULL 流）中挂起的工作插入隐式依赖。

#### 5.7.4.8.2. 即发即忘流（The Fire-and-Forget Stream）

即发即忘命名流（`cudaStreamFireAndForget`）允许用户以更少的样板代码且无流追踪开销的方式启动即发即忘（fire-and-forget）任务。它在功能上等同于为每次启动创建一个新流并在该流中启动任务，但速度更快。

即发即忘启动会立即被调度执行，不依赖任何此前启动网格的完成状态。除父网格结束时的隐式同步外，其他任何网格启动都不能依赖即发即忘启动的完成。因此，尾部启动（tail launch）或父网格所在流中的下一个网格在父网格的即发即忘任务全部完成之前不会启动。

```cpp
// In this example, C2's launch will not wait for C1's completion
__global__ void P( ... ) {
   C1<<< ... , cudaStreamFireAndForget >>>( ... );
   C2<<< ... , cudaStreamFireAndForget >>>( ... );
}
```

即发即忘流不能用于记录（record）或等待（wait）事件；尝试这样做将返回 `cudaErrorInvalidValue`。在定义了 `CUDA_FORCE_CDP1_IF_SUPPORTED` 进行编译时，不支持即发即忘流。使用即发即忘流要求以 64 位模式编译。

#### 5.7.4.8.3. 尾部启动流（The Tail Launch Stream）

尾部启动命名流（`cudaStreamTailLaunch`）允许一个网格调度新的网格在其自身完成之后启动。在绝大多数情况下，都可以利用尾部启动来实现与旧版 `cudaDeviceSynchronize()` 相同的功能。

每个网格都拥有各自独立的尾部启动流。在尾部流开始执行之前，由该网格启动的所有非尾部启动工作都会被隐式同步。也就是说，父网格的尾部启动直到父网格本身，以及父网格向普通流、每线程流（per-thread stream）或即发即忘流中启动的所有工作全部完成后才会开始执行。如果向同一个网格的尾部启动流先后启动了两个网格，则后一个网格在前一个网格及其所有后代工作完成之前不会启动。

```cpp
// In this example, C2 will only launch after C1 completes.
__global__ void P( ... ) {
   C1<<< ... , cudaStreamTailLaunch >>>( ... );
   C2<<< ... , cudaStreamTailLaunch >>>( ... );
}
```

启动到尾部启动流中的网格必须等到父网格的全部工作完成（包括父网格在所有非尾部流中启动的全部其他网格及其后代，哪怕这些工作是在尾部启动之后执行或启动的）之后才会开始执行。

```cpp
// In this example, C will only launch after all X, F and P complete.
__global__ void P( ... ) {
   C<<< ... , cudaStreamTailLaunch >>>( ... );
   X<<< ... , cudaStreamPerThread >>>( ... );
   F<<< ... , cudaStreamFireAndForget >>>( ... )
}
```

父网格所在流中的下一个网格，在父网格的尾部启动工作完成之前不会被启动。换言之，尾部启动流的行为就如同被插入在父网格与其所在流中的下一个网格之间一样。

```cpp
// In this example, P2 will only launch after C completes.
__global__ void P1( ... ) {
   C<<< ... , cudaStreamTailLaunch >>>( ... );
}

__global__ void P2( ... ) {
}

int main ( ... ) {
   ...
   P1<<< ... >>>( ... );
   P2<<< ... >>>( ... );
   ...
}
```

每个网格仅拥有一个尾部启动流。若需要通过尾部启动并发执行多个网格，可以采用如下示例的方式实现：

```cpp
// In this example,  C1 and C2 will launch concurrently after P's completion
__global__ void T( ... ) {
   C1<<< ... , cudaStreamFireAndForget >>>( ... );
   C2<<< ... , cudaStreamFireAndForget >>>( ... );
}

__global__ void P( ... ) {
   ...
   T<<< ... , cudaStreamTailLaunch >>>( ... );
}
```

尾部启动流不能用于记录或等待事件；尝试这样做将返回 `cudaErrorInvalidValue`。在定义了 `CUDA_FORCE_CDP1_IF_SUPPORTED` 进行编译时，不支持尾部启动流。使用尾部启动流要求以 64 位模式编译。

### 5.7.4.9. ECC 错误

CUDA 核函数内部的代码无法接收到 ECC 错误通知。ECC 错误会在整个启动树（launch tree）全部执行完毕后向主机端报告。在嵌套程序执行期间发生的任何 ECC 错误将根据具体错误类型与系统配置触发异常或继续执行。
