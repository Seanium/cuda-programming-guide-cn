在第 3.2.5 节的基础上，本节针对 GPU 内存层次结构中的异步数据搬运提供详细的工程指导与代码示例。内容涵盖用于逐元素拷贝的 **LDGSTS**、用于大块（一维与多维）传输的**张量内存加速器（Tensor Memory Accelerator, TMA）**，以及用于从寄存器到分布式共享内存（Distributed Shared Memory）拷贝的 **STAS**，并展示这些机制如何与异步屏障（Asynchronous Barriers）和流水线（Pipelines）协同工作。

## 4.13.1. 使用 LDGSTS

许多 CUDA 应用需要在全局内存（Global Memory）与共享内存（Shared Memory）之间频繁搬运数据，其中往往涉及较小的数据元素或不规则的访存模式。**LDGSTS**（计算能力 CC 8.0 及以上，参见 PTX 文档）的核心目标是为从全局内存到共享内存的较小粒度、逐元素数据传输提供高效的异步搬运机制，同时通过计算与访存的重叠执行提升计算资源利用率。

**传输粒度（Dimensions）**。LDGSTS 支持单次拷贝 4、8 或 16 字节。拷贝 4 字节或 8 字节时始终工作在所谓的 **L1 ACCESS** 模式下，数据会同时缓存在 L1 缓存中；而拷贝 16 字节时会启用 **L1 BYPASS** 模式，数据绕过 L1 直接写入共享内存，从而避免污染 L1 缓存。

**源与目的地址（Source and destination）**。LDGSTS 异步拷贝仅支持**从全局内存到共享内存**这一单一方向。源指针与目的指针必须根据拷贝字节数分别满足 4、8 或 16 字节对齐。当共享内存与全局内存地址均满足 128 字节对齐时，可获得最佳性能。

**异步性（Asynchronicity）**。使用 LDGSTS 执行的数据传输是异步的，在内存模型中被建模为**异步线程操作（Async Thread Operation）**（参见“Async Thread 与 Async Proxy”一节）。这使得发起拷贝的线程能够在硬件异步搬运数据的同时继续执行后续计算。*在具体硬件实现中，该数据传输是否真正异步执行取决于硬件微架构实现，未来架构可能会有所变化。*

LDGSTS 必须在操作完成时发出完成信号。LDGSTS 可通过**共享内存屏障（Shared Memory Barrier）**或**流水线（Pipeline）**机制来提供完成信号。默认情况下，每个线程仅等待自身发起的 LDGSTS 拷贝完成。因此，如果你使用 LDGSTS 预取将由块内其他线程共享读取的数据，在通过 LDGSTS 完成机制完成同步之后，仍必须调用 `__syncthreads()`。

表：LDGSTS（CC 8.0+）异步拷贝支持的数据流向、完成机制与编程接口

| 源内存空间（Source） | 目的内存空间（Destination） | 完成机制（Completion Mechanism） | 编程接口（API） |
| --- | --- | --- | --- |
| `global` | `global` | 不支持 | — |
| `shared::cta` | `global` | 不支持 | — |
| `global` | `shared::cta` | 共享内存屏障（Shared Memory Barrier）、流水线（Pipeline） | `cuda::memcpy_async`、`cooperative_groups::memcpy_async`、`__pipeline_memcpy_async` |
| `global` | `shared::cluster` | 不支持 | — |
| `shared::cluster` | `shared::cta` | 不支持 | — |
| `shared::cta` | `shared::cta` | 不支持 | — |

下文将通过典型示例演示如何使用 LDGSTS，并阐明不同 API 之间的差异。

### 4.13.1.1. 条件代码中的批量加载

在下面这个模板计算（Stencil）示例中，线程块的第一个 Warp 负责协同加载中心区域以及左右边界光晕（Halo）所需的全部数据。若采用同步拷贝，由于代码包含条件分支，编译器可能会生成交错的“从全局内存加载（LDG）—写入共享内存（STS）”指令序列，而不是更优的“连续发射 3 条 LDG 后再发射 3 条 STS”——后者才能最大化隐藏全局内存访问延迟。

```cpp
__global__ void stencil_kernel(const float *left, const float *center, const float *right)
{
    // Left halo (8 elements) - center (32 elements) - right halo (8 elements)
    __shared__ float buffer[8 + 32 + 8];
    const int tid = threadIdx.x;

    if (tid < 8) {
        buffer[tid] = left[tid]; // Left halo
    } else if (tid >= 32 - 8) {
        buffer[tid + 16] = right[tid]; // Right halo
    }
    if (tid < 32) {
      buffer[tid + 8] = center[tid]; // Center
    }
    __syncthreads();

    // Compute stencil
}
```

为了确保数据按最优方式加载，我们可以用异步拷贝替换上述同步内存拷贝，使数据直接从全局内存搬运至共享内存。这不仅避免了经由寄存器中转从而降低寄存器占用，还确保所有全局内存加载请求同时处于在途（in-flight）状态。以下分别展示三种 API 的实现方式：

**实现方式一：CUDA C++ `cuda::memcpy_async`**

```cpp
#include <cooperative_groups.h>
#include <cuda/barrier>

__global__ void stencil_kernel(const float *left, const float *center, const float *right)
{
    auto block = cooperative_groups::this_thread_block();
    auto thread = cooperative_groups::this_thread();
    using barrier_t = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier_t barrier;
    __shared__ float buffer[8 + 32 + 8];
    
    // Initialize synchronization object.
    if (block.thread_rank() == 0) {
        init(&barrier, block.size());
    }
    __syncthreads();

    // Version 1: Issue the copies in individual threads.
    if (tid < 8) {
        cuda::memcpy_async(buffer + tid, left + tid, cuda::aligned_size_t<4>(sizeof(float)), barrier); // Left halo
        // or cuda::memcpy_async(thread, buffer + tid, left + tid, cuda::aligned_size_t<4>(sizeof(float)), barrier);
    } else if (tid >= 32 - 8) {
        cuda::memcpy_async(buffer + tid + 16, right + tid, cuda::aligned_size_t<4>(sizeof(float)), barrier); // Right halo
        // or cuda::memcpy_async(thread, buffer + tid + 16, right + tid, cuda::aligned_size_t<4>(sizeof(float)), barrier);
    }
    if (tid < 32) {
        cuda::memcpy_async(buffer + 40, right + tid, cuda::aligned_size_t<4>(sizeof(float)), barrier); // Center
        // or cuda::memcpy_async(thread, buffer + 40, right + tid, cuda::aligned_size_t<4>(sizeof(float)), barrier);
    }
    
    // Version 2: Cooperatively issue the copies across all threads.
    cuda::memcpy_async(block, buffer, left, cuda::aligned_size_t<4>(8 * sizeof(float)), barrier); // Left halo
    cuda::memcpy_async(block, buffer + 8, center, cuda::aligned_size_t<4>(32 * sizeof(float)), barrier); // Center
    cuda::memcpy_async(block, buffer + 40, right, cuda::aligned_size_t<4>(8 * sizeof(float)), barrier); // Right halo
    
    // Wait for all copies to complete.
    barrier.arrive_and_wait();
    __syncthreads();

    // Compute stencil      
}
```

**实现方式二：CUDA C++ `cooperative_groups::memcpy_async`**

```cpp
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

namespace cg = cooperative_groups;

__global__ void stencil_kernel(const float *left, const float *center, const float *right)
{
    cg::thread_block block = cg::this_thread_block();
    // Left halo (8 elements) - center (32 elements) - right halo (8 elements). 
    __shared__ float buffer[8 + 32 + 8];

    // Cooperatively issue the copies across all threads.
    cg::memcpy_async(block, buffer, left, 8 * sizeof(float)); // Left halo
    cg::memcpy_async(block, buffer + 8, center, 32 * sizeof(float)); // Center
    cg::memcpy_async(block, buffer + 40, right, 8 * sizeof(float)); // Right halo
    cg::wait(block); // Waits for all copies to complete.
    __syncthreads();

    // Compute stencil.
}
```

**实现方式三：CUDA C 底层原语（Primitives）**

```cpp
#include <cuda_pipeline.h>

__global__ void stencil_kernel(const float *left, const float *center, const float *right)
{
    // Left halo (8 elements) - center (32 elements) - right halo (8 elements).
    __shared__ float buffer[8 + 32 + 8];
    const int tid = threadIdx.x;

    if (tid < 8) {
        __pipeline_memcpy_async(buffer + tid, left + tid, sizeof(float)); // Left halo
    } else if (tid >= 32 - 8) {
        __pipeline_memcpy_async(buffer + tid + 16, right + tid, sizeof(float)); // Right halo
    }
    if (tid < 32) {
        __pipeline_memcpy_async(buffer + tid + 8, center + tid, sizeof(float)); // Center
    }
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();

    // Compute stencil.
}
```

针对 `cuda::barrier` 的 `cuda::memcpy_async` 重载版本允许使用异步屏障同步异步数据传输。该重载在语义上等同于由另一个绑定到该屏障的虚拟线程执行拷贝：在发起操作时将屏障当前阶段的期望到达计数加 1，在拷贝操作完成时再将其减 1。因此，只有当所有参与该屏障的线程均已到达、**并且**所有绑定到该屏障当前阶段的 `memcpy_async` 均已完成时，屏障阶段才会翻转推进。此处我们使用线程块作用域的 `barrier`（块内所有线程均参与），由于阶段之间没有其他独立计算需要插入，直接调用 `arrive_and_wait()` 合并到达与等待操作。

注意，既可以采用单线程粒度拷贝（Version 1），也可以采用协同块级拷贝（Version 2）实现相同效果。在 Version 2 中，API 会在底层自动调度和拆分各线程的拷贝任务。在两个版本中，我们均使用 `cuda::aligned_size_t<4>()` 向编译器明示数据按 4 字节对齐且拷贝字节数为 4 的倍数，从而允许编译器生成 LDGSTS 指令。此外，为了与 `cuda::barrier` 互操作，此处使用的是 `<cuda/barrier>` 头文件提供的 `cuda::memcpy_async`。

`cooperative_groups::memcpy_async` 实现通过线程块内所有线程协同调度内存传输，并使用 `cg::wait(block)` 等待完成，而无需显式管理屏障对象。

基于底层原语的实现使用 `__pipeline_memcpy_async()` 发起逐元素传输，使用 `__pipeline_commit()` 将整批拷贝提交为一个批次，再使用 `__pipeline_wait_prior(0)` 等待流水线中全部操作完成。相较于高层 API，该方式代码更冗长，但提供了最直接的硬件控制力，同时**确保底层必定发射 LDGSTS 指令**（而高层 API 并不强制保证）。

<div class="callout" markdown="1">
**注意（Note）**

在本例中，`cooperative_groups::memcpy_async` 的效率低于另外两种 API，因为它在每次发起拷贝调用时都会立即自动执行一次 commit 操作，从而无法像其他 API 那样将多条拷贝批量聚合后再统一执行单次 commit。
</div>

### 4.13.1.2. 数据预取

本例演示如何使用异步数据拷贝将数据从全局内存预取到共享内存。在迭代式的“拷贝—计算”循环模式中，预取允许用当前迭代的计算时间来隐藏后续迭代的数据传输延迟，从而提高在途字节数（bytes-in-flight）。

**实现方式一：CUDA C++ `cuda::memcpy_async`**

```cpp
#include <cooperative_groups.h>
#include <cuda/pipeline>

template <size_t num_stages = 2 /* Pipeline with num_stages stages */>
__global__ void prefetch_kernel(int* global_out, int const* global_in, size_t size, size_t batch_size) {
    auto grid = cooperative_groups::this_grid();
    auto block = cooperative_groups::this_thread_block();
    auto thread = cooperative_groups::this_thread();
    assert(size == batch_size * grid.size()); // Assume input size fits batch_size * grid_size

    extern __shared__ int shared[]; // num_stages * block.size() * sizeof(int) bytes
    size_t shared_offset[num_stages];
    for (int s = 0; s < num_stages; ++s) shared_offset[s] = s * block.size();

    cuda::pipeline<cuda::thread_scope_thread> pipeline = cuda::make_pipeline();

    auto block_batch = [&](size_t batch) -> int {
        return block.group_index().x * block.size() + grid.size() * batch;
    };

    // Fill the pipeline with the first ``num_stages`` batches.
    for (int s = 0; s < num_stages; ++s) {
        pipeline.producer_acquire();
        cuda::memcpy_async(shared + shared_offset[s] + tid, global_in + block_batch(s) + tid, cuda::aligned_size_t<4>(sizeof(int)), pipeline);
        pipeline.producer_commit();
    }

    int stage = 0;

    // compute_batch: next batch to process
    // fetch_batch:   next batch to fetch from global memory
    for (size_t compute_batch = 0, fetch_batch = num_stages; compute_batch < batch_size; ++compute_batch, ++fetch_batch) {
        // Wait for the first requested stage to complete.
        constexpr size_t pending_batches = num_stages - 1;
        cuda::pipeline_consumer_wait_prior<pending_batches>(pipeline);
        __syncthreads(); // Not required if each thread works on the data it copied.

        // Compute on the current batch
        compute(global_out + block_batch(compute_batch) + tid, shared + shared_offset[stage] + tid);
        
        // Release the current stage.
        pipeline.consumer_release();
        __syncthreads(); // Not required if each thread works on the data it copied.

        // Load future stage ``num_stages`` ahead of current compute batch.
        pipeline.producer_acquire();
        if (fetch_batch < batch_size) {
            cuda::memcpy_async(shared + shared_offset[stage] + tid, global_in + block_batch(fetch_batch) + tid, cuda::aligned_size_t<4>(sizeof(int)), pipeline);
        }
        pipeline.producer_commit();
        stage = (stage + 1) % num_stages;
    }
}
```

**实现方式二：CUDA C++ `cooperative_groups::memcpy_async`**

```cpp
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

namespace cg = cooperative_groups;

template <size_t num_stages = 2 /* Pipeline with num_stages stages */>
__global__ void prefetch_kernel(int* global_out, int const* global_in, size_t size, size_t batch_size) {
    auto grid = cooperative_groups::this_grid();
    auto block = cooperative_groups::this_thread_block();
    assert(size == batch_size * grid.size()); // Assume input size fits batch_size * grid_size

    extern __shared__ int shared[]; // num_stages * block.size() * sizeof(int) bytes
    size_t shared_offset[num_stages];
    for (int s = 0; s < num_stages; ++s) shared_offset[s] = s * block.size();

    cuda::pipeline<cuda::thread_scope_thread> pipeline = cuda::make_pipeline();

    auto block_batch = [&](size_t batch) -> int {
        return block.group_index().x * block.size() + grid.size() * batch;
    };

    // Fill the pipeline with the first ``num_stages`` batches.
    for (int s = 0; s < num_stages; ++s) {
        size_t block_batch_idx = block_batch(s);
        cg::memcpy_async(block, shared + shared_offset[s], global_in + block_batch_idx, cuda::aligned_size_t<4>(sizeof(int));
    }

    int stage = 0;

    // compute_batch: next batch to process
    // fetch_batch:   next batch to fetch from global memory
    for (size_t compute_batch = 0, fetch_batch = num_stages; compute_batch < batch_size; ++compute_batch, ++fetch_batch) {
        // Wait for the first requested stage to complete.
        size_t pending_batches = (fetch_batch < batch_size - num_stages) ? num_stages - 1 : batch_size - fetch_batch - 1;
        cg::wait_prior(pending_batches);
        __syncthreads(); // Not required if each thread works on the data it copied.

        // Compute on the current batch.
        compute(global_out + block_batch(compute_batch) + tid, shared + shared_offset[stage] + tid);
        
        __syncthreads(); // Not required if each thread works on the data it copied.

        // Load future stage ``num_stages`` ahead of current compute batch.
        size_t fetch_batch_idx = block_batch(fetch_batch);
        if (fetch_batch < batch_size) {
            cg::memcpy_async(block, shared + shared_offset[stage], global_in + block_batch(fetch_batch), cuda::aligned_size_t<4>(sizeof(int)) * block.size());
        }
        stage = (stage + 1) % num_stages;
    }
}
```

**实现方式三：CUDA C 底层原语（Primitives）**

```cpp
#include <cooperative_groups.h>
#include <cuda_awbarrier_primitives.h>

template <size_t num_stages = 2 /* Pipeline with num_stages stages */>
__global__ void prefetch_kernel(int* global_out, int const* global_in, size_t size, size_t batch_size) {
    auto grid = cooperative_groups::this_grid();
    auto block = cooperative_groups::this_thread_block();
    assert(size == batch_size * grid.size()); // Assume input size fits batch_size * grid_size

    extern __shared__ int shared[]; // num_stages * block.size() * sizeof(int) bytes
    size_t shared_offset[num_stages];
    for (int s = 0; s < num_stages; ++s) shared_offset[s] = s * block.size();

    auto block_batch = [&](size_t batch) -> int {
        return block.group_index().x * block.size() + grid.size() * batch;
    };

    // Fill the pipeline with the first ``num_stages`` batches.
    for (int s = 0; s < num_stages; ++s) {
        __pipeline_memcpy_async(shared + shared_offset[s] + tid, global_in + block_batch(s)+ tid, cuda::aligned_size_t<4>(sizeof(int)));
        __pipeline_commit();
    }

    // compute_batch: next batch to process
    // fetch_batch:   next batch to fetch from global memory
    for (size_t compute_batch = 0, fetch_batch = num_stages; compute_batch < batch_size; ++compute_batch, ++fetch_batch) {
        // Wait for the first requested stage to complete.
        constexpr size_t pending_batches = num_stages - 1;
        __pipeline_wait_prior<pending_batches>();
        __syncthreads(); // Not required if each thread works on the data it copied.

        // Compute on the current batch.
        compute(global_out + block_batch(compute_batch) + tid, shared + shared_offset[stage] + tid);
        
        __syncthreads(); // Not required if each thread works on the data it copied.

        // Load future stage ``num_stages`` ahead of current compute batch.
        if (fetch_batch < batch_size) {
            __pipeline_memcpy_async(shared + shared_offset[stage] + tid, global_in + block_batch(fetch_batch) + tid, cuda::aligned_size_t<4>(sizeof(int)));
        }
        __pipeline_commit();
        stage = (stage + 1) % num_stages;
    }
}
```

`cuda::memcpy_async` 版本演示了如何将 `cuda::pipeline`（参见“Pipelines”一节）与 `cuda::memcpy_async` 结合实现多级数据预取，其核心步骤如下：

- 初始化一个线程局部作用域（`cuda::thread_scope_thread`）的流水线对象；
- 通过连续提交前 `num_stages` 个 `memcpy_async` 操作预热填满流水线；
- 在主循环中遍历所有批次：阻塞等待最先请求的当前批次传输完成，随后对当前批次执行计算，最后在仍有未加载批次时发射下一轮 `memcpy_async`。

`cooperative_groups::memcpy_async` 版本展示了基于协同组的多级预取。它与前者的主要区别在于无需显式管理流水线对象，而是由 `cooperative_groups::memcpy_async` 在底层自动分阶段调度内存传输。

CUDA C 底层原语版本以与第一种方式极为相似的结构，直接使用底层原语实现多级预取。

本例中确保高效代码生成的一个关键细节是：**即使已经没有更多批次需要从全局内存加载，也要在流水线中维持恒定的 `num_stages` 个提交阶段**——也就是即便 `fetch_batch >= batch_size` 跳过拷贝，仍然执行一次空提交（`pipeline.producer_commit()` 或 `__pipeline_commit()`）。这样一来，`wait_prior` 的参数 `pending_batches = num_stages - 1` 始终是编译期常量，能直接生成静态单条等待指令。注意，在 `cooperative_groups` API 中无法实现这一技巧，因为用户无法直接操作其内部隐藏的流水线，只能在运行时动态计算 `pending_batches`。

### 4.13.1.3. 通过 Warp 特化实现生产者-消费者模式

本例演示如何实现**生产者-消费者（Producer-Consumer）模式**：将线程块中的单个 Warp 特化（Warp Specialization）为生产者，专门负责将全局内存数据异步拷贝到共享内存；其余 Warp 则作为消费者，从共享内存读取数据并执行计算。为了使生产者与消费者线程能够并发执行，我们在共享内存中采用**双缓冲（Double-Buffering）**：当消费者 Warp 处理其中一个缓冲区的数据时，生产者 Warp 异步将下一批数据搬运至另一个缓冲区。

**实现方式一：CUDA C++ `cuda::memcpy_async`**

```cpp
#include <cooperative_groups.h>
#include <cuda/pipeline>

#pragma nv_diag_suppress static_var_with_dynamic_init

using pipeline = cuda::pipeline<cuda::thread_scope_block>;

__device__ void produce(pipeline &pipe, int num_stages, int stage, int num_batches, int batch, float *buffer, int buffer_len, float *in, int N)
{
  if (batch < num_batches)
  {
    pipe.producer_acquire();
    /* copy data from in(batch) to buffer(stage) using asynchronous memory copies */
    cuda::memcpy_async(buffer + stage * buffer_len + threadIdx.x, in + batch * buffer_len + threadIdx.x, cuda::aligned_size_t<4>(sizeof(float)), pipe);
    pipe.producer_commit();
  }
}

__device__ void consume(pipeline &pipe, int num_stages, int stage, int num_batches, int batch, float *buffer, int buffer_len, float *out, int N)
{
  pipe.consumer_wait();
  /* consume buffer(stage) and update out(batch) */
  pipe.consumer_release();
}

__global__ void producer_consumer_pattern(float *in, float *out, int N, int buffer_len)
{
  auto block = cooperative_groups::this_thread_block();
  constexpr int warpSize = 32;

  /* Shared memory buffer declared below is of size 2 * buffer_len
     so that we can alternatively work between two buffers.
     buffer_0 = buffer and buffer_1 = buffer + buffer_len */
  __shared__ extern float buffer[];

  const int num_batches = N / buffer_len;

  // Create a partitioned pipeline with 2 stages where the first warp is the producer and the other warps are consumers.
  constexpr auto scope = cuda::thread_scope_block;
  constexpr int num_stages = 2;
  cuda::std::size_t producer_count = warpSize;
  __shared__ cuda::pipeline_shared_state<scope, num_stages> shared_state;
  pipeline pipe = cuda::make_pipeline(block, &shared_state, producer_count);

  // Producer fills the pipeline
  if (block.thread_rank() < producer_count)
    for (int s = 0; s < num_stages; ++s)
      produce(pipe, num_stages, s, num_batches, s, buffer, buffer_len, in, N);

  // Process the batches
  int stage = 0;
  for (size_t b = 0; b < num_batches; ++b)
  {
    if (block.thread_rank() < producer_count)
    {
      // Producers prefetch the next batch
      produce(pipe, num_stages, stage, num_batches, b + num_stages, buffer, buffer_len, in, N);
    }
    else
    {
      // Consumers consume the oldest batch
      consume(pipe, num_stages, stage, num_batches, b, buffer, buffer_len, out, N);
    }
    stage = (stage + 1) % num_stages;
  }
}
```

**实现方式二：CUDA C 底层原语（Primitives）**

```cpp
#include <cooperative_groups.h>
#include <cuda_awbarrier_primitives.h>

__device__ void produce(__mbarrier_t ready[], __mbarrier_t filled[], float *buffer, int buffer_len, float *in, int N)
{
  for (int i = 0; i < N / buffer_len; ++i)
  {
    __mbarrier_token_t token = __mbarrier_arrive(&ready[i % 2]); /* wait for buffer_(i%2) to be ready to be filled */
    while(!__mbarrier_try_wait(&ready[i % 2], token, 1000)) {}
    /* produce, i.e., fill in, buffer_(i%2)  */
    __pipeline_memcpy_async(buffer + i * buffer_len + threadIdx.x, in + i * buffer_len + threadIdx.x, cuda::aligned_size_t<4>(sizeof(float)));
    __pipeline_arrive_on(filled[i % 2]);
    __mbarrier_arrive(filled[i % 2]);  /* buffer_(i%2) is filled */
  }
}

__device__ void consume(__mbarrier_t ready[], __mbarrier_t filled[], float *buffer, int buffer_len, float *out, int N)
{
  __mbarrier_arrive(&ready[0]); /* buffer_0 is ready for initial fill */
  __mbarrier_arrive(&ready[1]); /* buffer_1 is ready for initial fill */
  for (int i = 0; i < N / buffer_len; ++i)
  {
    __mbarrier_token_t token = __mbarrier_arrive(&filled[i % 2]);
    while(!__mbarrier_try_wait(&filled[i % 2], token, 1000)) {}
    /* consume buffer_(i%2) */
    __mbarrier_arrive(&ready[i % 2]); /* buffer_(i%2) is ready to be re-filled */
  }
}

__global__ void producer_consumer_pattern(int N, float *in, float *out, int buffer_len)
{

  /* Shared memory buffer declared below is of size 2 * buffer_len
     so that we can alternatively work between two buffers.
     buffer_0 = buffer and buffer_1 = buffer + buffer_len */
  __shared__ extern float buffer[];

  /* bar[0] and bar[1] track if buffers buffer_0 and buffer_1 are ready to be filled,
     while bar[2] and bar[3] track if buffers buffer_0 and buffer_1 are filled-in respectively */
  __shared__ __mbarrier_t bar[4];

  // Initialize the barriers
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() < 4)
    __mbarrier_init(bar + block.thread_rank(), block.size());
  __syncthreads();

  if (block.thread_rank() < warpSize)
    produce(bar, bar + 2, buffer, buffer_len, in, N);
  else
    consume(bar, bar + 2, buffer, buffer_len, out, N);
}
```

`cuda::memcpy_async` 版本展示了抽象层级最高的实现方式：利用 2 级 `cuda::pipeline` 构建一个**分区流水线（Partitioned Pipeline）**（参见“Pipelines”一节），其中第一个 Warp 担任生产者，其余 Warp 担任消费者。生产者首先填满两个流水线阶段；随后在主处理循环中，当消费者处理当前批次时，生产者异步拉取后续批次，维持稳定连续的数据流。

CUDA C 底层原语版本则将 `__pipeline_memcpy_async()` 与共享内存屏障（`__mbarrier_t`）结合作为完成机制来协调异步传输。`__pipeline_arrive_on()` 函数将异步内存拷贝绑定到指定屏障上：它首先将屏障的期望到达计数加 1，当排在它之前的所有异步操作全部完成时，硬件会自动将该计数减 1，因此对屏障到达计数的净影响为 0。正因如此，生产者线程随后仍需显式调用 `__mbarrier_arrive()` 完成自身在该屏障上的到达操作。

## 4.13.2. 使用张量内存加速器（TMA）

许多应用程序需要在全局内存与共享内存之间搬运海量数据。这些数据在全局内存中往往按多维数组排布，并伴随非连续的访存模式。为了减少全局内存访问次数，通常需要将多维数组的子块（Sub-tile）先拷贝到共享内存中再用于计算。此类加载和存储涉及大量重复且容易出错的地址与边界计算。为了将这些开销从 SM 线程中卸载，计算能力 **9.0（Hopper）及更高架构**（参见 PTX 文档）引入了硬件单元——**张量内存加速器（Tensor Memory Accelerator, TMA）**。TMA 的首要目标是提供从全局内存到共享内存的高效多维数组数据传输机制。

**命名约定（Naming）**。张量内存加速器（TMA）是泛指本节所述全部特性的广义术语。为了保持向前兼容性并减少与 PTX ISA 规范的术语差异，本节正文会根据具体拷贝类型将 TMA 操作分别称为**大块异步拷贝（bulk-asynchronous copies）**（用于一维连续内存）或**大块张量异步拷贝（bulk-tensor asynchronous copies）**（用于多维张量）。使用“bulk（大块）”一词是为了将这类操作与上一节介绍的逐元素异步内存拷贝（LDGSTS）区分开来。

**维度支持（Dimensions）**。TMA 同时支持一维数组与多维数组（最高支持 **5 维**）的拷贝。一维连续数组的大块异步拷贝编程模型与多维数组的大块张量异步拷贝编程模型有所不同：
- 执行多维数组的大块张量异步拷贝时，硬件需要一个**张量映射（Tensor Map）**对象，用于描述该多维数组在全局内存和共享内存中的布局。张量映射通常在主机端通过 `cuTensorMapEncode*` 驱动 API 创建，然后作为带 `__grid_constant__` 修饰的 `const` 核函数参数从主机传入设备（参见 `__grid_constant__` 参数一节），供设备端在共享内存与全局内存之间搬运数据瓦片（Tile）。
- 相比之下，执行连续一维数组的大块异步拷贝**无需张量映射**，只需在设备端直接传入源/目的指针和传输字节数即可发起。

**源与目的地址（Source and destination）**。TMA 操作的源与目的地址可位于共享内存或全局内存：既支持从全局内存读取到共享内存、从共享内存写回全局内存，也支持从共享内存拷贝到同一线程块簇（Cluster）中另一线程块的**分布式共享内存（Distributed Shared Memory）**。此外，在线程块簇内，大块张量异步拷贝还可以指定为**多播（Multicast）**模式，从而将全局内存中的同一份数据一次性传输至簇内多个线程块的共享内存中。需要注意的是，多播特性仅针对访问**当前设备本地全局内存**（即非经由 NVLink 访问对等 GPU 显存）以及 PTX 多播目标 ISA 注释中列出的特定数据中心 GPU 架构进行了优化；在其他目标平台或跨卡访问场景下可能出现显著性能下降。因此建议仅在访问本地 GPU 全局内存且位于 PTX 多播推荐架构上时使用多播特性。

**异步性（Asynchronicity）**。TMA 数据传输是异步的，在内存模型中被建模为**异步代理操作（Async Proxy Operation）**（参见“Async Thread 与 Async Proxy”一节）。这使得发起线程能够在硬件异步搬运数据的同时继续执行其他计算。*数据传输在硬件底层是否实际异步执行取决于硬件微架构实现，并可能在未来发生变化。*

大块异步操作支持多种完成信号机制：
- 当操作从全局内存读取至共享内存时，线程块内的任意线程均可通过等待**共享内存屏障（Shared Memory Barrier）**来获知数据已就绪可读。
- 当大块异步操作将数据从共享内存写回全局内存或分布式共享内存时，仅能由发起该操作的线程等待操作完成（对于写回全局内存，采用基于**大块异步组（bulk async-group）**的完成机制）。

下表（以及 PTX ISA 文档）总结了不同方向的完成机制。在计算能力 **10.7** 的设备上，从全局内存到共享内存的大块异步拷贝还支持在传输过程中检查数据是否包含哨兵值（Sentinel Value），并通过共享内存屏障回报检测结果（参见第 4.6.3 节）。

表：TMA（CC 9.0+）异步拷贝支持的数据流向与完成机制

| 源内存空间（Source） | 目的内存空间（Destination） | 完成机制（Completion Mechanism） |
| --- | --- | --- |
| `global` | `global` | 不支持 |
| `shared::cta` | `global` | 大块异步组（bulk async-group） |
| `global` | `shared::cta` | 共享内存屏障（shared memory barrier） |
| `global` | `shared::cluster` | 共享内存屏障（多播 / multicast） |
| `shared::cta` | `shared::cluster` | 共享内存屏障（shared memory barrier） |
| `shared::cta` | `shared::cta` | 不支持 |

### 4.13.2.1. 使用 TMA 传输一维数组

下表汇总了一维大块异步 TMA 拷贝支持的所有源/目的内存空间、完成机制及对应设备端编程接口：

表：一维大块异步拷贝（Bulk-Asynchronous Copy, TMA, CC 9.0+）支持矩阵

| 源内存空间（Source） | 目的内存空间（Destination） | 完成机制（Completion Mechanism） | 编程接口（API） |
| --- | --- | --- | --- |
| `global` | `global` | 不支持 | — |
| `shared::cta` | `global` | bulk async-group | `cuda::ptx::cp_async_bulk` |
| `global` | `shared::cta` | shared memory barrier | `cuda::memcpy_async`、`cuda::device::memcpy_async_tx`、`cuda::ptx::cp_async_bulk` |
| `global` | `shared::cluster` | shared memory barrier | `cuda::ptx::cp_async_bulk` |
| `shared::cta` | `shared::cluster` | shared memory barrier | `cuda::ptx::cp_async_bulk` |
| `shared::cta` | `shared::cta` | 不支持 | — |

部分功能需要内联 PTX，目前由 CUDA 标准 C++ 库（libcu++）的 `cuda::ptx` 命名空间封装提供。可通过如下编译期断言检查目标架构是否支持 TMA 封装：

```cpp
#if defined(__CUDA_MINIMUM_ARCH__) && __CUDA_MINIMUM_ARCH__ < 900
static_assert(false, "Device code is being compiled with older architectures that are incompatible with TMA.");
#endif // __CUDA_MINIMUM_ARCH__
```

注意：`cuda::memcpy_async` 仅在源地址和目的地址均满足 **16 字节对齐**且传输字节数为 **16 的倍数**时才会使用 TMA，否则会自动回退到同步拷贝；而 `cuda::device::memcpy_async_tx` 与 `cuda::ptx::cp_async_bulk` 始终无条件使用 TMA，如果未满足对齐与长度约束将导致**未定义行为（Undefined Behavior）**。

下文通过一个对一维数组执行“读—改—写（Read-Modify-Write）”的示例演示一维大块异步拷贝的完整流程。该核函数依次执行以下步骤：

1. 初始化一个共享内存屏障，作为从全局内存到共享内存大块异步拷贝的完成通知机制；
2. 发起将一块数据从全局内存拷贝到共享内存的 TMA 请求；
3. 到达并等待共享内存屏障翻转以确认拷贝完成；
4. 在共享内存缓冲区中对元素执行自增计算；
5. 使用代理栅栏（Proxy Fence）确保通用代理（Generic Proxy）对共享内存的写入对随后的大块异步拷贝（Async Proxy）可见；
6. 发起将共享内存缓冲区写回全局内存的 TMA 大块异步拷贝；
7. 等待该写回操作完成对共享内存的读取。

```cpp
#include <cuda/barrier>
#include <cuda/ptx>

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace ptx = cuda::ptx;

static constexpr size_t buf_len = 1024;

__device__ inline bool is_elected()
{
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid / 32;
    unsigned int uniform_warp_id = __shfl_sync(0xFFFFFFFF, warp_id, 0); // Broadcast from lane 0.
    return (uniform_warp_id == 0 && ptx::elect_sync(0xFFFFFFFF)); // Elect a leader thread among warp 0.
}

__global__ void add_one_kernel(int* data, size_t offset)
{
  // Shared memory buffer. The destination shared memory buffer of
  // a bulk operation should be 16 byte aligned.
  __shared__ alignas(16) int smem_data[buf_len];

  // 1. Initialize shared memory barrier with the number of threads participating in the barrier.
  #pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ barrier bar;
  if (threadIdx.x == 0) {
    init(&bar, blockDim.x);
  }
  __syncthreads();

  // 2. Initiate TMA transfer to copy global to shared memory from a single thread.
  if (is_elected()) {
    // Launch the async copy and communicate how many bytes are expected to come in (the transaction count).
    
    // Version 1: cuda::memcpy_async
    cuda::memcpy_async(
        smem_data, data + offset, 
        cuda::aligned_size_t<16>(sizeof(smem_data)),
        bar);
    
    // Version 2: cuda::device::memcpy_async_tx
    // cuda::device::memcpy_async_tx(
    //   smem_data, data + offset, 
    //   cuda::aligned_size_t<16>(sizeof(smem_data)),
    //   bar);
    // cuda::device::barrier_expect_tx(
    //     cuda::device::barrier_native_handle(bar),
    //     sizeof(smem_data));

    // Version 3: cuda::ptx::cp_async_bulk
    // ptx::cp_async_bulk(
    //     ptx::space_shared, ptx::space_global,
    //     smem_data, data + offset, 
    //     sizeof(smem_data), 
    //     cuda::device::barrier_native_handle(bar));
    // cuda::device::barrier_expect_tx(
    //     cuda::device::barrier_native_handle(bar),
    //     sizeof(smem_data));
  }
  
  // 3a. All threads arrive on the barrier.
  barrier::arrival_token token = bar.arrive();
  
  // 3b. Wait for the data to have arrived.
  bar.wait(std::move(token));

  // 4. Compute saxpy and write back to shared memory.
  for (int i = threadIdx.x; i < buf_len; i += blockDim.x) {
    smem_data[i] += 1;
  }

  // 5. Wait for shared memory writes to be visible to TMA engine.
  ptx::fence_proxy_async(ptx::space_shared);
  __syncthreads();
  // After syncthreads, writes by all threads are visible to TMA engine.

  // 6. Initiate TMA transfer to copy shared memory to global memory.
  if (is_elected()) {
    ptx::cp_async_bulk(
        ptx::space_global, ptx::space_shared,
        data + offset, smem_data, sizeof(smem_data));
    // 7. Wait for TMA transfer to have finished reading shared memory.
    // Create a "bulk async-group" out of the previous bulk copy operation.
    ptx::cp_async_bulk_commit_group();
    // Wait for the group to have completed reading from shared memory.
    ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>());
  }
}
```

**屏障初始化（Barrier initialization）**。屏障被初始化为线程块内参与同步的总线程数（`blockDim.x`），因此仅当块内所有线程都到达该屏障后屏障才会翻转。关于共享内存屏障的更多细节，参见“共享内存屏障”一节。

**TMA 读取（TMA read）**。大块异步拷贝指令指示硬件将一大块数据拷入共享内存，并在读取完成后更新共享内存屏障的事务计数（Transaction Count）。一般而言，**发射尽可能少次数、但单次传输体积尽可能大的大块拷贝**可获得最佳性能；由于拷贝由硬件异步执行，无需将其人为切分成小块。

发起大块异步拷贝的线程还必须告知屏障预期到达的事务量（`tx`），此处事务量以**字节**为单位计量。`cuda::memcpy_async` 会自动完成这一设置；而使用 `cuda::device::memcpy_async_tx` 或 `cuda::ptx::cp_async_bulk` 时不会自动设置，必须显式调用 `cuda::device::barrier_expect_tx`（对应底层 PTX `cuda::ptx::mbarrier_expect_tx`）。若有多个线程更新同一屏障的期望事务计数，最终期望值为各次更新之和。只有当**所有参与线程均已到达**且**所有预期字节均已写入共享内存**时，屏障才会翻转。屏障一旦翻转，共享内存中的这批数据即可安全地被线程读取，也可安全地被后续大块异步拷贝使用。更多关于屏障事务计数的信息，参见“跟踪异步内存操作（Tracking Asynchronous Memory Operations）”一节。

**屏障等待（Barrier wait）**。本例通过到达令牌（Token）调用 `bar.wait()` 等待屏障翻转；在追求极致性能的场景下，使用屏障的**显式阶段跟踪（Explicit Phase Tracking）**往往更高效（参见“显式阶段跟踪”一节）。

**共享内存写入与代理同步（SMEM write and sync）**。对缓冲区执行自增计算会经由通用代理（Generic Proxy）读写共享内存。为了使这些写入对后续的 TMA 写回操作可见，必须调用 `cuda::ptx::fence_proxy_async(ptx::space_shared)`。该代理栅栏将当前线程对共享内存的通用代理写入定序于后续通过异步代理（Async Proxy）执行的 TMA 读取之前。每个线程先通过 `fence_proxy_async` 将其共享内存写入发布至异步代理视图，再通过 `__syncthreads()` 确保块内所有线程的写入与栅栏均发生在被选举线程执行 TMA 写回之前。

**TMA 写回与同步（TMA write and sync）**。从共享内存写回全局内存同样由单个线程发起，但其完成状态**不由共享内存屏障跟踪**，而是使用线程局部机制：可将多次 TMA 写回打包提交为一个**大块异步组（bulk async-group）**，随后由发起线程等待该组内所有操作完成对共享内存的读取（如上述代码中的 `cp_async_bulk_wait_group_read`，从而允许立即复用共享内存缓冲区），或等待其完成对全局内存的写入并使写入对发起线程可见。详细信息参见 PTX ISA 文档中的 `cp.async.bulk.wait_group`。注意：大块异步拷贝（TMA）与非大块异步拷贝（LDGSTS）使用完全独立的异步组，PTX 中分别对应 `cp.async.bulk.wait_group` 与 `cp.async.wait_group` 两条不同指令。

<div class="callout" markdown="1">
**注意（Note）：单线程发射与 `elect_sync` 选举**

强烈建议由线程块内的**单个线程**发起 TMA 操作。虽然 `if (threadIdx.x == 0)` 看似足够，但编译器在通用控制流分析中未必能证明确实只有单个线程进入该分支，从而可能生成遍历所有活跃线程的**剥离循环（Peeling Loop）**，导致 Warp 串行化与性能下降。为避免此问题，我们定义了辅助函数 `is_elected()`，先通过 `__shfl_sync` 确保 Warp 0 一致性判断，再利用 `cuda::ptx::elect_sync(0xFFFFFFFF)` 在 Warp 0 内选举唯一领导线程——编译器明确知晓 `elect_sync` 的单线程语义，能够生成高效的均匀控制流指令。此外，也可以通过 `cooperative_groups::invoke_one` 实现同等效果。
</div>

一维大块异步拷贝指令对源地址、目的地址与传输大小有如下对齐约束：

表：一维大块异步拷贝（1D TMA）的地址与尺寸对齐约束

| 地址 / 尺寸项 | 对齐与约束要求 |
| --- | --- |
| 全局内存地址（Global memory address） | 必须满足 **16 字节对齐** |
| 共享内存地址（Shared memory address） | 必须满足 **16 字节对齐** |
| 共享内存屏障地址（Shared memory barrier address） | 必须满足 **8 字节对齐**（由 `cuda::barrier` 自动保证） |
| 传输字节数（Size of transfer） | 必须为 **16 字节的整数倍** |

#### 4.13.2.1.1. 数据预取

本例演示如何使用 TMA 将数据从全局内存预取到共享内存。在迭代式的拷贝-计算模式中，这允许用当前迭代的计算来隐藏后续迭代的数据传输延迟，从而提升在途字节数。

**实现方式：CUDA C++ `cuda::device::memcpy_async_tx`**

```cpp
#include <cooperative_groups.h>
#include <cuda/barrier>
#include <cuda/ptx>

namespace ptx = cuda::ptx;
namespace cg = cooperative_groups;

__device__ inline bool is_elected()
{
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid / 32;
    unsigned int uniform_warp_id = __shfl_sync(0xFFFFFFFF, warp_id, 0); // Broadcast from lane 0.
    return (uniform_warp_id == 0 && ptx::elect_sync(0xFFFFFFFF)); // Elect a leader thread among warp 0.
}

template <int block_size, int num_stages>
__global__ void prefetch_kernel(int* global_out, int const* global_in, size_t size, size_t batch_size) {
    auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    const int tid = threadIdx.x;
    assert(size == batch_size * grid.size()); // Assume input size fits batch_size * grid_size

    // 1. Initialization Phase
    __shared__ int shared[num_stages * block_size];
    size_t shared_offset[num_stages];
    for (int s = 0; s < num_stages; ++s) shared_offset[s] = s * block.size();

    auto block_batch = [&](size_t batch) -> int {
        return block.group_index().x * block.size() + grid.size() * batch;
    };

    // Initialize shared memory barrier with the number of threads participating in the barrier.
    // We will use explicit phase tracking for the barrier, which allows us to have only one 
    // thread arrive on the barrier to set the transaction count and other threads wait for 
    // a parity-based phase flip.
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ cuda::barrier<cuda::thread_scope_block> bar[num_stages];
    if (tid == 0) {
        #pragma unroll num_stages
        for (int i = 0; i < num_stages; i++) {
            init(&bar[i], 1);
        }
    }
    __syncthreads();

    // Fill the pipeline with the first ``num_stages`` batches.
    if (is_elected()) {
        size_t num_bytes = block_size * sizeof(int);

        #pragma unroll num_stages
        for (int s = 0; s < num_stages; ++s) {
            cuda::device::memcpy_async_tx(&shared[shared_offset[s]], &global_in[block_batch(s)], cuda::aligned_size_t<16>(num_bytes), bar[s]);
            (void)cuda::device::barrier_arrive_tx(bar[s], 1, num_bytes);
        }
    }

    // 2. Main Processing Loop.
    // compute_batch: next batch to process.
    // fetch_batch:   next batch to fetch from global memory.
    int stage = 0;       // current stage in the shared memory buffer.
    uint32_t parity = 0; // barrierparity
    for (size_t compute_batch = 0, fetch_batch = num_stages; compute_batch < batch_size; ++compute_batch, ++fetch_batch) {
        // (a) Wait on current batch.
        while (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ptx::scope_cta, cuda::device::barrier_native_handle(bar[stage]), parity)) {}

        // (b) Compute on the current batch.
        compute(global_out + block_batch(compute_batch) + tid, shared + shared_offset[stage] + tid);
        __syncthreads();

        // (c) Load next stage ``num_stages`` ahead of current compute batch.
        if (is_elected() && fetch_batch < batch_size) {
            size_t num_bytes = block_size * sizeof(int);
            cuda::device::memcpy_async_tx(&shared[shared_offset[stage]], &global_in[block_batch(fetch_batch)], cuda::aligned_size_t<16>(num_bytes), bar[stage]);
            (void)cuda::device::barrier_arrive_tx(bar[stage], 1, num_bytes);
        }

        // (d) Stage management.
        stage++;
        if (stage == num_stages) {
            stage = 0;
            parity ^= 1;
        }
    }
}
```

本例使用 `cuda::device::memcpy_async_tx` 执行 TMA 拷贝，并采用**显式阶段跟踪（Explicit Phase Tracking）**的共享内存屏障同步多级预取：

- **初始化阶段（Initialization Phase）**：为每个流水线阶段配置一个期望到达线程数为 1 的共享内存屏障，并由选举出的单个线程将前 `num_stages` 个批次预先发起加载到不同的共享内存分段中。
- **主处理循环（Main Processing Loop）**：
  - **等待（Wait）**：所有线程调用 `mbarrier_try_wait_parity()` 等待当前阶段的屏障相位翻转（表明数据全部就绪）；
  - **计算（Compute）**：处理当前批次的数据，完成后通过 `__syncthreads()` 确保消费完毕、共享内存槽位可安全覆写；
  - **预取（Prefetch）**：由选举线程发射超前当前计算批次 `num_stages` 步的下一次 `memcpy_async_tx` 并通过 `barrier_arrive_tx` 到达并设定预期字节数；
  - **阶段轮转管理（Stage Management）**：采用环形缓冲区方式递增 `stage`，每转完一整圈翻转一次屏障奇偶相位（`parity ^= 1`）。

### 4.13.2.2. 使用 TMA 传输多维数组

本节聚焦于**多维 TMA 拷贝**。多维情况与一维情况的核心区别在于：必须在主机端（或在设备端按特定方式）创建一个**张量映射（Tensor Map）**并传递给 CUDA 核函数。

下表汇总了多维大块张量异步 TMA 拷贝支持的所有源/目的内存空间、完成机制及设备端 API：

表：多维大块张量异步拷贝（Bulk-Tensor Asynchronous Copy, TMA, CC 9.0+）支持矩阵

| 源内存空间（Source） | 目的内存空间（Destination） | 完成机制（Completion Mechanism） | 编程接口（API） |
| --- | --- | --- | --- |
| `global` | `global` | 不支持 | — |
| `shared::cta` | `global` | bulk async-group | `cuda::ptx::cp_async_bulk_tensor` |
| `global` | `shared::cta` | shared memory barrier | `cuda::ptx::cp_async_bulk_tensor` |
| `global` | `shared::cluster` | shared memory barrier | `cuda::ptx::cp_async_bulk_tensor` |
| `shared::cta` | `shared::cluster` | shared memory barrier | `cuda::ptx::cp_async_bulk_tensor` |
| `shared::cta` | `shared::cta` | 不支持 | — |

上述全部功能均依赖内联 PTX，目前通过 CUDA 标准 C++ 库的 `cuda::ptx` 命名空间对外提供。下文将依次讲解如何使用 CUDA 驱动 API 创建张量映射、如何将其传递至设备端，以及如何在设备端发起拷贝。

**驱动 API（Driver API）**。张量映射通过 `cuTensorMapEncodeTiled` 驱动 API 创建。既可以直接链接驱动库（`-lcuda`）调用，也可以通过 `cudaGetDriverEntryPointByVersion` 运行时查询函数指针来调用。下面的代码展示了如何获取 `cuTensorMapEncodeTiled` 的函数指针（更多信息参见“Driver Entry Point Access”一节）：

```cpp
#include <cudaTypedefs.h> // PFN_cuTensorMapEncodeTiled, CUtensorMap

PFN_cuTensorMapEncodeTiled_v12000 get_cuTensorMapEncodeTiled() {
  // Get pointer to cuTensorMapEncodeTiled
  cudaDriverEntryPointQueryResult driver_status;
  void* cuTensorMapEncodeTiled_ptr = nullptr;
  CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &cuTensorMapEncodeTiled_ptr, 12000, cudaEnableDefault, &driver_status));
  assert(driver_status == cudaDriverEntryPointSuccess);

  return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(cuTensorMapEncodeTiled_ptr);
}
```

**创建张量映射（Creation）**。创建张量映射需要指定多项布局参数，包括全局内存数组基址、各维度的数组尺寸（以元素个数计）、相邻维度间的跨距（以字节计）以及共享内存目标瓦片的尺寸（以元素个数计）。以下代码为大小为 `GMEM_HEIGHT x GMEM_WIDTH` 的二维行主序（Row-Major）数组创建张量映射。请特别注意维度排列顺序：**内存中变化最快的维度（最内层维度）排在数组最前面（索引 0）**。

```cpp
  CUtensorMap tensor_map{};
  // rank is the number of dimensions of the array.
  constexpr uint32_t rank = 2;
  uint64_t size[rank] = {GMEM_WIDTH, GMEM_HEIGHT};
  // The stride is the number of bytes to traverse from the first element of one row to the next.
  // It must be a multiple of 16.
  uint64_t stride[rank - 1] = {GMEM_WIDTH * sizeof(int)};
  // The box_size is the size of the shared memory buffer that is used as the
  // destination of a TMA transfer.
  uint32_t box_size[rank] = {SMEM_WIDTH, SMEM_HEIGHT};
  // The distance between elements in units of sizeof(element). A stride of 2
  // can be used to load only the real component of a complex-valued tensor, for instance.
  uint32_t elem_stride[rank] = {1, 1};

  // Get a function pointer to the cuTensorMapEncodeTiled driver API.
  auto cuTensorMapEncodeTiled = get_cuTensorMapEncodeTiled();

  // Create the tensor descriptor.
  CUresult res = cuTensorMapEncodeTiled(
    &tensor_map,                // CUtensorMap *tensorMap,
    CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_INT32,
    rank,                       // cuuint32_t tensorRank,
    tensor_ptr,                 // void *globalAddress,
    size,                       // const cuuint64_t *globalDim,
    stride,                     // const cuuint64_t *globalStrides,
    box_size,                   // const cuuint32_t *boxDim,
    elem_stride,                // const cuuint32_t *elementStrides,
    // Interleave patterns can be used to accelerate loading of values that
    // are less than 4 bytes long.
    CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
    // Swizzling can be used to avoid shared memory bank conflicts.
    CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
    // L2 Promotion can be used to widen the effect of a cache-policy to a wider
    // set of L2 cache lines.
    CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
    // Any element that is outside of bounds will be set to zero by the TMA transfer.
    CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
  );
```

**主机到设备传递（Host-to-device transfer）**。将张量映射提供给设备代码共有三种方式：

1. **推荐方式**：将张量映射作为带 `__grid_constant__` 修饰的 `const` 参数直接传给核函数。按值传递该参数时，部分版本的 GCC C++ 编译器会输出警告“the ABI for passing parameters with 64-byte alignment has changed in GCC 4.6”，该警告可以安全忽略。

```cpp
#include <cuda.h>

__global__ void kernel(const __grid_constant__ CUtensorMap tensor_map)
{
   // Use tensor_map here.
}
int main() {
  CUtensorMap map;
  // [ ..Initialize map.. ]
  kernel<<<1, 1>>>(map);
}
```

2. **设备端 `__constant__` 变量**：作为 `__grid_constant__` 参数的替代方案，可使用全局 `__constant__` 变量并通过 `cudaMemcpyToSymbol` 拷入。

```cpp
#include <cuda.h>

__constant__ CUtensorMap global_tensor_map;
__global__ void kernel()
{
  // Use global_tensor_map here.
}
int main() {
  CUtensorMap local_tensor_map;
  // [ ..Initialize map.. ]
  cudaMemcpyToSymbol(global_tensor_map, &local_tensor_map, sizeof(CUtensorMap));
  kernel<<<1, 1>>>();
}
```

3. **设备端全局内存**：也可以将张量映射拷贝到设备全局内存中并通过指针传递。但在访问全局内存中的张量映射前，**每个线程块都必须先执行一次张量映射代理 acquire 栅栏**，之后块内线程才可安全使用该更新后的张量映射。只要该张量映射后续未被再次修改，同一线程块内重复使用时无需再次执行栅栏。注意：这种方式的性能可能低于前两种方式。

```cpp
#include <cuda.h>
#include <cuda/ptx>
namespace ptx = cuda::ptx;

__device__ CUtensorMap global_tensor_map;
__global__ void kernel(CUtensorMap *tensor_map)
{
  // Fence acquire tensor map:
  ptx::n32_t<128> size_bytes;
  // Since the tensor map was modified from the host using cudaMemcpy,
  // the scope should be .sys.
  ptx::fence_proxy_tensormap_generic(
     ptx::sem_acquire, ptx::scope_sys, tensor_map, size_bytes
 );
 // Safe to use tensor_map after fence inside this thread.
}
int main() {
  CUtensorMap local_tensor_map;
  // [ ..Initialize map.. ]
  cudaMemcpy(&global_tensor_map, &local_tensor_map, sizeof(CUtensorMap), cudaMemcpyHostToDevice);
  kernel<<<1, 1>>>(global_tensor_map);
}
```

**设备端使用（Use）**。下面的核函数从一个更大的二维数组中加载大小为 `SMEM_HEIGHT x SMEM_WIDTH` 的二维子块（左上角元素坐标由 `x` 与 `y` 指定），在共享内存中完成修改后再将其写回全局内存：

```cpp
#include <cuda.h>         // CUtensormap
#include <cuda/barrier>

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace ptx = cuda::ptx;

__device__ inline bool is_elected()
{
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid / 32;
    unsigned int uniform_warp_id = __shfl_sync(0xFFFFFFFF, warp_id, 0); // Broadcast from lane 0.
    return (uniform_warp_id == 0 && ptx::elect_sync(0xFFFFFFFF)); // Elect a leader thread among warp 0.
}

__global__ void kernel(const __grid_constant__ CUtensorMap tensor_map, int x, int y) {
  // The destination shared memory buffer of a bulk tensor operation should be
  // 128 byte aligned.
  __shared__ alignas(128) int smem_buffer[SMEM_HEIGHT][SMEM_WIDTH];

  // Initialize shared memory barrier with the number of threads participating in the barrier.
  #pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ barrier bar;

  if (threadIdx.x == 0) {
    // Initialize barrier. All `blockDim.x` threads in block participate.
    init(&bar, blockDim.x);
  }
  // Syncthreads so initialized barrier is visible to all threads.
  __syncthreads();

  barrier::arrival_token token;
  if (is_elected()) {
    // Initiate bulk tensor copy.
    int32_t tensor_coords[2] = { x, y };
    ptx::cp_async_bulk_tensor(
      ptx::space_shared, ptx::space_global,
      &smem_buffer, &tensor_map, tensor_coords,
      cuda::device::barrier_native_handle(bar));
    // Arrive on the barrier and tell how many bytes are expected to come in.
    token = cuda::device::barrier_arrive_tx(bar, 1, sizeof(smem_buffer));
  } else {
    // Other threads just arrive.
    token = bar.arrive();
  }
  // Wait for the data to have arrived.
  bar.wait(std::move(token));

  // Symbolically modify a value in shared memory.
  smem_buffer[0][threadIdx.x] += threadIdx.x;

  // Wait for shared memory writes to be visible to TMA engine.
  ptx::fence_proxy_async(ptx::space_shared);
  __syncthreads();
  // After syncthreads, writes by all threads are visible to TMA engine.

  // Initiate TMA transfer to copy shared memory to global memory
  if (is_elected()) {
    int32_t tensor_coords[2] = { x, y };
    ptx::cp_async_bulk_tensor(
      ptx::space_global, ptx::space_shared,
      &tensor_map, tensor_coords, &smem_buffer);
    // Wait for TMA transfer to have finished reading shared memory.
    // Create a "bulk async-group" out of the previous bulk copy operation.
    ptx::cp_async_bulk_commit_group();
    // Wait for the group to have completed reading from shared memory.
    ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>());
  }

  // Destroy barrier. This invalidates the memory region of the barrier. If
  // further computations were to take place in the kernel, this allows the
  // memory location of the shared memory barrier to be reused.
  if (threadIdx.x == 0) {
    (&bar)->~barrier();
  }
}
```

**负索引与越界处理（Negative indices and out of bounds）**。当从全局内存**读取**到共享内存的子块有部分超出张量边界时，共享内存中对应越界位置的区域会由硬件**自动填零（zero-filled）**，并且子块左上角起始坐标**允许为负数**（例如模板计算的光晕边界）。当从共享内存**写回**全局内存时，子块右侧/下侧仍允许部分越界（越界元素会被静默丢弃），但**左上角起始坐标不得包含任何负索引**。

**尺寸与跨距（Size and stride）**。张量的尺寸（size）指沿某一维度的元素数量，所有维度尺寸均必须大于等于 1。跨距（stride）指同一维度方向上相邻切片首元素之间的字节距离。例如，一个 $4 \times 4$ 的 `int` 矩阵各维尺寸为 4 和 4，每元素占 4 字节，因此跨距分别为 4 字节和 16 字节。受硬件对齐要求约束，一个 $4 \times 3$ 的行主序 `int` 矩阵的跨距同样必须是 4 字节和 16 字节——即每行末尾必须额外填充（Padding）4 字节，以确保下一行首地址满足 16 字节对齐。详细的对齐约束如下表所示：

表：多维大块张量异步拷贝（Multi-D TMA）的地址与尺寸对齐约束

| 地址 / 尺寸项 | 对齐与约束要求 |
| --- | --- |
| 全局内存地址（Global memory address） | 必须满足 **16 字节对齐** |
| 全局内存尺寸（Global memory sizes） | 必须大于等于 1；**无需**为 16 字节的整数倍 |
| 全局内存跨距（Global memory strides） | 必须为 **16 字节的整数倍** |
| 共享内存地址（Shared memory address） | 必须满足 **128 字节对齐** |
| 共享内存屏障地址（Shared memory barrier address） | 必须满足 **8 字节对齐**（由 `cuda::barrier` 自动保证） |
| 传输字节数（Size of transfer） | 必须为 **16 字节的整数倍** |

#### 4.13.2.2.1. 在设备端编码张量映射

前文介绍了如何在主机端利用 CUDA 驱动 API 创建张量映射。本节讲解如何**在设备端动态编码瓦片型（Tiled-type）张量映射**。当常规的 `const __grid_constant__` 参数传递方式不再适用时（例如，在单次核函数启动中处理一批尺寸各异的变长张量），设备端编码尤为有用。

推荐的设计模式包含三步：

1. 在主机端利用驱动 API 创建一个张量映射“模板” `template_tensor_map`；
2. 在设备端核函数中拷贝 `template_tensor_map`，修改所需字段，将其写回全局内存并执行恰当的代理栅栏；
3. 在消费核函数中使用恰当的代理栅栏获取并使用该全局内存中的张量映射。

顶层编排代码结构如下：

```cpp
// Initialize device context:
CUDA_CHECK(cudaDeviceSynchronize());

// Create a tensor map template using the cuTensorMapEncodeTiled driver function
CUtensorMap template_tensor_map = make_tensormap_template();

// Allocate tensor map and tensor in global memory
CUtensorMap* global_tensor_map;
CUDA_CHECK(cudaMalloc(&global_tensor_map, sizeof(CUtensorMap)));
char* global_buf;
CUDA_CHECK(cudaMalloc(&global_buf, 8 * 256));

// Fill global buffer with data.
fill_global_buf<<<1, 1>>>(global_buf);

// Define the parameters of the tensor map that will be created on device.
tensormap_params p{};
p.global_address    = global_buf;
p.rank              = 2;
p.box_dim[0]        = 128; // The box in shared memory has half the width of the full buffer
p.box_dim[1]        = 4;   // The box in shared memory has half the height of the full buffer
p.global_dim[0]     = 256; //
p.global_dim[1]     = 8;   //
p.global_stride[0]  = 256; //
p.element_stride[0] = 1;   //
p.element_stride[1] = 1;   //

// Encode global_tensor_map on device:
encode_tensor_map<<<1, 32>>>(template_tensor_map, p, global_tensor_map);

// Use it from another kernel:
consume_tensor_map<<<1, 1>>>(global_tensor_map);

// Check for errors:
CUDA_CHECK(cudaDeviceSynchronize());
```

后续小节将详细分解上述步骤。贯穿整个示例，下面定义的 `tensormap_params` 结构体用于携带待更新字段的新值：

```cpp
struct tensormap_params {
  void* global_address;
  int rank;
  uint32_t box_dim[5];
  uint64_t global_dim[5];
  size_t global_stride[4];
  uint32_t element_stride[5];
};
```

#### 4.13.2.2.2. 设备端编码与修改张量映射

在全局内存中编码张量映射的推荐流程如下：

1. 将已有的模板张量映射 `template_tensor_map` 传入核函数。与在 `cp.async.bulk.tensor` 指令中直接消费张量映射不同，传递该模板可以采用任意方式（全局内存指针、核函数参数、`__constant__` 变量等）；
2. 在共享内存中分配 128 字节对齐的 `CUtensorMap` 对象，并用 `template_tensor_map` 对其进行拷贝初始化；
3. 使用 `cuda::ptx::tensormap_replace_*` 系列函数在共享内存中修改张量映射的字段。这些函数封装了 PTX 的 `tensormap.replace` 指令，可修改瓦片型张量映射的任意字段（包括基址、尺寸、跨距等）；
4. 调用 `cuda::ptx::tensormap_cp_fenceproxy` 函数，由整个 Warp 协同将修改后的张量映射从共享内存拷贝至全局内存，并自动执行所需的代理释放栅栏。

下面的核函数完整演示了上述步骤（为展示完整性更新了全部字段；实际工程中通常只需修改少量动态变化的字段）。此处 `template_tensor_map` 通过核函数参数传入（这是主机传模板的首选方式）；若核函数需要就地更新已驻留在设备显存中的张量映射，也可直接接收指向该张量映射的指针。

<div class="callout" markdown="1">
**架构与使用限制提示（Note & Tip）**

- **仅限 `sm_90a` 架构特定指令**：张量映射的底层二进制编码格式可能随架构演进改变，因此 `cuda::ptx::tensormap_replace_*` 函数及对应的 `tensormap.replace.tile` PTX 指令被标记为 `sm_90a` 架构专用，编译时必须使用 `nvcc -arch sm_90a ...`。
- **零初始化技巧（Tip）**：在 `sm_90a` 上，也可以直接使用共享内存中全零初始化的缓冲区作为初始张量映射值，从而无需在主机端调用驱动 API 创建模板，完全在设备端从零编码张量映射。
- **类型限制（Note）**：设备端修改**仅支持瓦片型（tiled-type）张量映射**；其他类型的张量映射（如 Im2col）不支持在设备端修改。更多关于张量映射类型的说明，参见 CUDA 驱动 API 参考手册。
</div>

```cpp
#include <cuda/ptx>

namespace ptx = cuda::ptx;

// launch with 1 warp.
__launch_bounds__(32)
__global__ void encode_tensor_map(const __grid_constant__ CUtensorMap template_tensor_map, tensormap_params p, CUtensorMap* out) {
   __shared__ alignas(128) CUtensorMap smem_tmap;
   if (threadIdx.x == 0) {
      // Copy template to shared memory:
      smem_tmap = template_tensor_map;

      const auto space_shared = ptx::space_shared;
      ptx::tensormap_replace_global_address(space_shared, &smem_tmap, p.global_address);
      // For field .rank, the operand new_val must be ones less than the desired
      // tensor rank as this field uses zero-based numbering.
      ptx::tensormap_replace_rank(space_shared, &smem_tmap, p.rank - 1);

      // Set box dimensions:
      if (0 < p.rank) { ptx::tensormap_replace_box_dim(space_shared, &smem_tmap, ptx::n32_t<0>{}, p.box_dim[0]); }
      if (1 < p.rank) { ptx::tensormap_replace_box_dim(space_shared, &smem_tmap, ptx::n32_t<1>{}, p.box_dim[1]); }
      if (2 < p.rank) { ptx::tensormap_replace_box_dim(space_shared, &smem_tmap, ptx::n32_t<2>{}, p.box_dim[2]); }
      if (3 < p.rank) { ptx::tensormap_replace_box_dim(space_shared, &smem_tmap, ptx::n32_t<3>{}, p.box_dim[3]); }
      if (4 < p.rank) { ptx::tensormap_replace_box_dim(space_shared, &smem_tmap, ptx::n32_t<4>{}, p.box_dim[4]); }
      // Set global dimensions:
      if (0 < p.rank) { ptx::tensormap_replace_global_dim(space_shared, &smem_tmap, ptx::n32_t<0>{}, (uint32_t) p.global_dim[0]); }
      if (1 < p.rank) { ptx::tensormap_replace_global_dim(space_shared, &smem_tmap, ptx::n32_t<1>{}, (uint32_t) p.global_dim[1]); }
      if (2 < p.rank) { ptx::tensormap_replace_global_dim(space_shared, &smem_tmap, ptx::n32_t<2>{}, (uint32_t) p.global_dim[2]); }
      if (3 < p.rank) { ptx::tensormap_replace_global_dim(space_shared, &smem_tmap, ptx::n32_t<3>{}, (uint32_t) p.global_dim[3]); }
      if (4 < p.rank) { ptx::tensormap_replace_global_dim(space_shared, &smem_tmap, ptx::n32_t<4>{}, (uint32_t) p.global_dim[4]); }
      // Set global stride:
      if (1 < p.rank) { ptx::tensormap_replace_global_stride(space_shared, &smem_tmap, ptx::n32_t<0>{}, p.global_stride[0]); }
      if (2 < p.rank) { ptx::tensormap_replace_global_stride(space_shared, &smem_tmap, ptx::n32_t<1>{}, p.global_stride[1]); }
      if (3 < p.rank) { ptx::tensormap_replace_global_stride(space_shared, &smem_tmap, ptx::n32_t<2>{}, p.global_stride[2]); }
      if (4 < p.rank) { ptx::tensormap_replace_global_stride(space_shared, &smem_tmap, ptx::n32_t<3>{}, p.global_stride[3]); }
      // Set element stride:
      if (0 < p.rank) { ptx::tensormap_replace_element_size(space_shared, &smem_tmap, ptx::n32_t<0>{}, p.element_stride[0]); }
      if (1 < p.rank) { ptx::tensormap_replace_element_size(space_shared, &smem_tmap, ptx::n32_t<1>{}, p.element_stride[1]); }
      if (2 < p.rank) { ptx::tensormap_replace_element_size(space_shared, &smem_tmap, ptx::n32_t<2>{}, p.element_stride[2]); }
      if (3 < p.rank) { ptx::tensormap_replace_element_size(space_shared, &smem_tmap, ptx::n32_t<3>{}, p.element_stride[3]); }
      if (4 < p.rank) { ptx::tensormap_replace_element_size(space_shared, &smem_tmap, ptx::n32_t<4>{}, p.element_stride[4]); }

      // These constants are documented in this table:
      // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensormap-new-val-validity
      auto u8_elem_type = ptx::n32_t<0>{};
      ptx::tensormap_replace_elemtype(space_shared, &smem_tmap, u8_elem_type);
      auto no_interleave = ptx::n32_t<0>{};
      ptx::tensormap_replace_interleave_layout(space_shared, &smem_tmap, no_interleave);
      auto no_swizzle = ptx::n32_t<0>{};
      ptx::tensormap_replace_swizzle_mode(space_shared, &smem_tmap, no_swizzle);
      auto zero_fill = ptx::n32_t<0>{};
      ptx::tensormap_replace_fill_mode(space_shared, &smem_tmap, zero_fill);
   }
   // Synchronize the modifications with other threads in warp
   __syncwarp();
   // Copy the tensor map to global memory collectively with threads in the warp.
   // In addition: make the updated tensor map visible to other threads on device that
   // for use with cp.async.bulk.
   ptx::n32_t<128> bytes_128;
   ptx::tensormap_cp_fenceproxy(ptx::sem_release, ptx::scope_gpu, out, &smem_tmap, bytes_128);
}
```

#### 4.13.2.2.3. 修改后张量映射的使用

与使用通过 `const __grid_constant__` 核函数参数传入的张量映射不同，使用驻留在全局内存中的张量映射时，必须在修改者线程与使用者线程之间显式建立**张量映射代理（Tensor Map Proxy）上的释放-获取（Release-Acquire）定序关系**：

- **释放端（Release）**：如上一节所示，由 `cuda::ptx::tensormap_cp_fenceproxy` 完成。
- **获取端（Acquire）**：由 `cuda::ptx::fence_proxy_tensormap_generic` 完成，该函数封装了 `fence.proxy.tensormap::generic.acquire` 指令。若参与释放-获取配对的线程位于同一块 GPU 上，使用 `.gpu` 作用域即可；若位于不同设备（或主机与设备之间），则必须使用 `.sys` 作用域。

一旦线程块内的某一个线程获取（Acquire）了该张量映射，经过充分的块内同步（例如 `__syncthreads()`）后，同一线程块内的其他线程均可安全使用它。**注意：执行 fence 的线程与使用张量映射的线程必须位于同一个线程块（CTA）内**。也就是说，如果修改线程与消费线程位于同一簇（Cluster）的不同线程块、同一网格（Grid）的不同线程块，或前后相继的两个不同核函数中，诸如 `cooperative_groups::cluster::sync()`、`grid_group::sync()` 乃至 CUDA 流顺序同步（Stream-Order Synchronization）都**不足以**建立张量映射代理的可见性定序——其他线程块中的线程在使用更新后的张量映射前，依然必须在正确的作用域上显式执行 acquire 栅栏。若期间没有再次修改张量映射，则无需在每次 `cp.async.bulk.tensor` 指令前重复执行该栅栏。

下面的代码展示了执行 acquire 栅栏并消费全局内存中张量映射的完整流程：

```cpp
// Consumer of tensor map in global memory:
__global__ void consume_tensor_map(CUtensorMap* tensor_map) {
  // Fence acquire tensor map:
  ptx::n32_t<128> size_bytes;
  ptx::fence_proxy_tensormap_generic(ptx::sem_acquire, ptx::scope_sys, tensor_map, size_bytes);
  // Safe to use tensor_map after fence.

  __shared__ uint64_t bar;
  __shared__ alignas(128) char smem_buf[4][128];

  if (threadIdx.x == 0) {
    // Initialize barrier
    ptx::mbarrier_init(&bar, 1);
    // Issue TMA request
    ptx::cp_async_bulk_tensor(ptx::space_cluster, ptx::space_global, smem_buf, tensor_map, {0, 0}, &bar);
    // Arrive on barrier. Expect 4 * 128 bytes.
    ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, &bar, sizeof(smem_buf));
  }
  const int parity = 0;
  // Wait for load to have completed
  while (!ptx::mbarrier_try_wait_parity(&bar, parity)) {}

  // print items:
  printf("Got:\n\n");
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 128; ++i) {
      printf("%3d ", smem_buf[j][i]);
      if (i % 32 == 31) { printf("\n"); };
    }
    printf("\n");
  }
}
```

#### 4.13.2.2.4. 使用驱动 API 创建模板张量映射

以下代码在主机端创建一个最小化的瓦片型（tiled-type）张量映射模板，供后续在设备端按需修改：

```cpp
CUtensorMap make_tensormap_template() {
  CUtensorMap template_tensor_map{};
  auto cuTensorMapEncodeTiled = get_cuTensorMapEncodeTiled();

  uint32_t dims_32         = 16;
  uint64_t dims_strides_64 = 16;
  uint32_t elem_strides    = 1;

  // Create the tensor descriptor.
  CUresult res = cuTensorMapEncodeTiled(
    &template_tensor_map, // CUtensorMap *tensorMap,
    CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
    1,                // cuuint32_t tensorRank,
    nullptr,          // void *globalAddress,
    &dims_strides_64, // const cuuint64_t *globalDim,
    &dims_strides_64, // const cuuint64_t *globalStrides,
    &dims_32,         // const cuuint32_t *boxDim,
    &elem_strides,    // const cuuint32_t *elementStrides,
    CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
    CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
    CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  CU_CHECK(res);
  return template_tensor_map;
}
```

#### 4.13.2.2.5. 共享内存 Bank 交错（Swizzling）

默认情况下，TMA 引擎会按照全局内存中的原始顺序将数据原样写入共享内存。然而对于某些共享内存访存模式，原始排布并非最优，可能引发严重的**共享内存 Bank 冲突（Bank Conflicts）**。为了消除 Bank 冲突、提升片上吞吐，我们可以应用**交错模式（Swizzle Pattern）**来改变共享内存中的物理数据布局。

共享内存由 **32 个 Bank** 组成，连续的 32 位字（4 字节）依次映射到连续的 Bank 中，每个 Bank 的带宽为每时钟周期 32 位（4 字节）。在读写共享内存时，如果同一次访存事务中多个线程访问了同一个 Bank 的不同地址，就会触发 Bank 冲突，导致事务串行化、有效带宽成倍下降（参见“共享内存访问模式”一节）。

为了使共享内存中的数据排布天然规避 Bank 冲突，可以指示 TMA 引擎在将数据存入共享内存之前执行硬件**交错（Swizzle）**，并在将数据从共享内存写回全局内存时自动执行**反交错（Unswizzle）**。具体采用的交错模式编码在张量映射的 `swizzle` 字段中。

**示例：矩阵转置（Matrix Transpose）**

矩阵转置是一个典型案例：数据在全局内存中以行主序存储，但在共享内存中既需要按行访问又需要按列访问，直接排布会导致按列访问时触发严重的 Bank 冲突。通过启用 128 字节 Swizzle 模式并配合相应的异或索引映射，即可彻底消除 Bank 冲突。

在本例中，我们将一个行主序存储在全局内存中的 $8 \times 8$ `int4` 矩阵（每元素 16 字节，每行 128 字节）加载到共享内存。随后，8 个线程共同读取共享内存缓冲区中的一行，并将其写入另一个转置共享内存缓冲区的一列中。若不采用 Swizzle，按列写入将引发 **8 路 Bank 冲突**。最后，将转置缓冲区通过 TMA 写回全局内存。

为消除冲突，我们采用 `CU_TENSOR_MAP_SWIZZLE_128B` 布局：该模式与 128 字节行宽精准匹配，对共享内存布局重新置换后，无论是按行读取还是按列写入，同一次事务中的所有元素均落在互不相同的 Bank 组中。

下方的图 51 与图 52 分别展示了 $8 \times 8$ `int4` 矩阵及其转置矩阵在无 Swizzle 与启用 `CU_TENSOR_MAP_SWIZZLE_128B` 时的共享内存布局。不同颜色标示矩阵元素被映射到 8 个“四 Bank 子组（共 32 Banks）”中的哪一组；表格外侧的行头与列头标注全局内存的行/列逻辑索引，格内数字表示 16 字节矩阵元素在共享内存中的实际索引位置。

![图 51：无 Swizzle 时的共享内存数据布局。共享内存索引与全局内存索引完全一致；每次事务读取一行并写入转置缓冲区的一列时，转置矩阵中同一列的所有元素均落入完全相同的 4-Bank 组，导致写操作必须串行化为 8 次独立事务，产生每列 8 路 Bank 冲突。](/assets/images/swizzle-example1.png)

![图 52：启用 `CU_TENSOR_MAP_SWIZZLE_128B` 后的共享内存数据布局。将原矩阵的一行写入转置缓冲区的一列时，无论是按行读取还是按列写入，每个 16 字节元素都分别映射到互不重叠的 4-Bank 组中，彻底实现零 Bank 冲突。](/assets/images/swizzle-example2.png)

```cpp
__global__ void kernel_tma(const __grid_constant__ CUtensorMap tensor_map) {
   // The destination shared memory buffer of a bulk tensor operation
   // with the 128-byte swizzle mode, it should be 1024 bytes aligned.
   __shared__ alignas(1024) int4 smem_buffer[8][8];
   __shared__ alignas(1024) int4 smem_buffer_tr[8][8];

   // Initialize shared memory barrier
   #pragma nv_diag_suppress static_var_with_dynamic_init
   __shared__ barrier bar;

   if (threadIdx.x == 0) {
     init(&bar, blockDim.x);
   }
   __syncthreads();

   barrier::arrival_token token;
   if (is_elected()) {
     // Initiate bulk tensor copy from global to shared memory,
     // in the same way as without swizzle.
     int32_t tensor_coords[2] = { 0, 0 };
     ptx::cp_async_bulk_tensor(
       ptx::space_shared, ptx::space_global,
       &smem_buffer, &tensor_map, tensor_coords,
       cuda::device::barrier_native_handle(bar));
     token = cuda::device::barrier_arrive_tx(bar, 1, sizeof(smem_buffer));
   } else {
     token = bar.arrive();
   }

   bar.wait(std::move(token));

   /* Matrix transpose
    *  When using the normal shared memory layout, there are eight
    *  8-way shared memory bank conflict when storing to the transpose.
    *  When enabling the 128-byte swizzle pattern and using the according access pattern,
    *  they are eliminated both for load and store. */
   for(int sidx_j =threadIdx.x; sidx_j < 8; sidx_j+= blockDim.x){
      for(int sidx_i = 0; sidx_i < 8; ++sidx_i){
         const int swiz_j_idx = (sidx_i % 8) ^ sidx_j;
         const int swiz_i_idx_tr = (sidx_j % 8) ^ sidx_i;
         smem_buffer_tr[sidx_j][swiz_i_idx_tr] = smem_buffer[sidx_i][swiz_j_idx];
      }
   }

   // Wait for shared memory writes to be visible to TMA engine.
   ptx::fence_proxy_async(ptx::space_shared);
   __syncthreads();

   /* Initiate TMA transfer to copy the transposed shared memory buffer back to global memory,
    * it will 'unswizzle' the data. */
   if (is_elected()) {
       int32_t tensor_coords[2] = { x, y };
       ptx::cp_async_bulk_tensor(
         ptx::space_global, ptx::space_shared,
         &tensor_map, tensor_coords, &smem_buffer_tr);
      ptx::cp_async_bulk_commit_group();
      ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>());
   }

   // Destroy barrier
   if (threadIdx.x == 0) {
     (&bar)->~barrier();
   }
}

// --------------------------------- main ----------------------------------------

int main(){

...
   void* tensor_ptr = d_data;

   CUtensorMap tensor_map{};
   // rank is the number of dimensions of the array.
   constexpr uint32_t rank = 2;
   // global memory size
   uint64_t size[rank] = {4*8, 8};
   // global memory stride, must be a multiple of 16.
   uint64_t stride[rank - 1] = {8 * sizeof(int4)};
   // The inner shared memory box dimension in bytes, equal to the swizzle span.
   uint32_t box_size[rank] = {4*8, 8};

   uint32_t elem_stride[rank] = {1, 1};

   // Create the tensor descriptor.
   CUresult res = cuTensorMapEncodeTiled(
       &tensor_map,                // CUtensorMap *tensorMap,
       CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_INT32,
       rank,                       // cuuint32_t tensorRank,
       tensor_ptr,                 // void *globalAddress,
       size,                       // const cuuint64_t *globalDim,
       stride,                     // const cuuint64_t *globalStrides,
       box_size,                   // const cuuint32_t *boxDim,
       elem_stride,                // const cuuint32_t *elementStrides,
       CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
       // Using a swizzle pattern of 128 bytes.
       CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
       CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
       CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
   );

   kernel_tma<<<1, 8>>>(tensor_map);
 ...
}
```

**说明（Remark）**。上述示例仅用于演示 Swizzle 机制的使用方法，按原样运行并未针对生产性能做优化，也不具备超越给定维度的直接扩展性。

**原理解释（Explanation）**。在数据传输期间，TMA 引擎会依据 Swizzle 模式对数据进行重排。Swizzle 模式由枚举 `CUtensorMapSwizzle` 定义，共有四种选项：无交错（None）、32 字节、64 字节和 128 字节，用于定义沿 Swizzle 宽度排列的 **16 字节块（Chunk）**如何映射到 8 个“四 Bank 子组”。需要注意的是，共享内存瓦片（Box）的最内层维度字节数**必须小于或等于**所选 Swizzle 模式的跨度（Span）。

**四种 Swizzle 模式（The Swizzle Modes）**

下图（图 53）完整展示了四种 Swizzle 模式的排布规则及新共享内存索引的映射关系，阐明了沿 128 字节宽度的 16 字节数据块如何映射到 8 个四 Bank 子组中。

![图 53：TMA 四种 Swizzle 模式总览（`SWIZZLE_NONE`、`SWIZZLE_32B`、`SWIZZLE_64B`、`SWIZZLE_128B`），展示 16 字节数据块在不同模式下的重排周期、行内异或置换规则以及对应的 4-Bank 子组映射关系。](/assets/images/swizzle-pattern.png)

**关键约束与注意事项（Considerations）**。应用 TMA Swizzle 模式时，必须严格遵守以下内存规范：

- **全局内存对齐（Global memory alignment）**：启用 Swizzle 时，全局内存地址必须满足 **128 字节对齐**。
- **共享内存对齐（Shared memory alignment）**：为简化索引计算，建议将共享内存缓冲区按 **Swizzle 模式的重复周期字节数**对齐（例如 128B Swizzle 对齐到 1024 字节）。如果共享内存缓冲区未按重复周期对齐（仅满足最低 128 字节对齐），则 Swizzle 模式与共享内存首地址之间会存在一个相位偏移（见下文计算方法）。
- **最内层维度（Inner dimension）**：共享内存 Box 的最内层维度字节数必须满足表 28 的上限要求，否则指令非法。此外，若 Swizzle 宽度大于 Box 的最内层维度，须确保所分配的共享内存容量足以容纳完整的 Swizzle 宽度。
- **映射粒度（Granularity）**：Swizzle 映射的原子粒度固定为 **16 字节**。这意味着数据以 16 字节块为单位重排与寻址，规划内存布局和访问模式时必须以此为基准。

**Swizzle 模式指针偏移计算（Swizzle Pattern Pointer Offset Computation）**。当共享内存缓冲区未按 Swizzle 重复周期对齐（仅按 TMA 最低要求 128 字节对齐）时，需计算缓冲区首地址相对于 Swizzle 周期的初始行偏移量 `offset`：

表：不同 Swizzle 模式下的基址偏移公式与索引映射关系

| Swizzle 模式（Swizzle Mode） | 初始行偏移公式（Offset Formula） | 逻辑索引与物理索引映射（Index Relation） |
| --- | --- | --- |
| `CU_TENSOR_MAP_SWIZZLE_128B` | `(reinterpret_cast<uintptr_t>(smem_ptr) / 128) % 8` | `smem[y][x] <-> smem[y][((y + offset) % 8) ^ x]` |
| `CU_TENSOR_MAP_SWIZZLE_64B` | `(reinterpret_cast<uintptr_t>(smem_ptr) / 128) % 4` | `smem[y][x] <-> smem[y][((y + offset) % 4) ^ x]` |
| `CU_TENSOR_MAP_SWIZZLE_32B` | `(reinterpret_cast<uintptr_t>(smem_ptr) / 128) % 2` | `smem[y][x] <-> smem[y][((y + offset) % 2) ^ x]` |

在图 53 中，该 `offset` 对应初始行偏移，因此在计算交错后的列索引时须将其叠加到行索引 `y` 上。以下代码片段展示了在 `CU_TENSOR_MAP_SWIZZLE_128B` 模式下考虑偏移量的访问写法：

```cpp
data_t* smem_ptr = &smem[0][0];
int offset = (reinterpret_cast<uintptr_t>(smem_ptr)/128)%8;
smem[y][((y+offset)%8)^x] = ...
```

**汇总（Summary）**。表 28 总结了计算能力 9.x 下各类 Swizzle 模式的属性与对齐约束：

表 28：TMA Swizzle 模式属性与对齐约束汇总（CC 9.0+）

| Swizzle 模式（Pattern） | Swizzle 宽度（Swizzle width） | 共享内存 Box 最内层维度 | 重复周期（Repeats after） | 共享内存最低对齐 | 全局内存对齐 |
| --- | --- | --- | --- | --- | --- |
| `CU_TENSOR_MAP_SWIZZLE_128B` | 128 字节 | $\le 128$ 字节 | 1024 字节 | 128 字节 | 128 字节 |
| `CU_TENSOR_MAP_SWIZZLE_64B` | 64 字节 | $\le 64$ 字节 | 512 字节 | 128 字节 | 128 字节 |
| `CU_TENSOR_MAP_SWIZZLE_32B` | 32 字节 | $\le 32$ 字节 | 256 字节 | 128 字节 | 128 字节 |
| `CU_TENSOR_MAP_SWIZZLE_NONE`（默认） | — | — | — | 128 字节 | 16 字节 |

## 4.13.3. 使用 STAS

使用**线程块簇（Thread Block Clusters）**的 CUDA 应用往往需要在簇内不同线程块之间传递较小粒度的数据元素。**STAS** 指令（计算能力 CC 9.0 及以上，参见 PTX 文档）支持将数据**直接从寄存器异步拷贝到分布式共享内存（Distributed Shared Memory）**。目前 STAS 仅通过 libcu++ 库中的底层接口 `cuda::ptx::st_async` 对外暴露。

**传输粒度（Dimensions）**。STAS 支持单次拷贝 4、8 或 16 字节。

**源与目的地址（Source and destination）**。STAS 异步拷贝仅支持**从寄存器到分布式共享内存**这一单一方向。目的指针必须根据拷贝字节数满足 4、8 或 16 字节对齐。

**异步性（Asynchronicity）**。使用 STAS 执行的数据传输是异步的，在内存模型中被建模为**异步线程操作（Async Thread Operation）**（参见“Async Thread 与 Async Proxy”一节）。这使得发起线程能够在硬件异步搬运数据的同时继续执行计算。*该传输在底层是否实际异步执行取决于具体硬件实现，未来可能发生变化。* STAS 操作通过**共享内存屏障（Shared Memory Barrier）**发出完成信号。

下面的示例演示如何使用 STAS 在线程块簇内实现生产者-消费者模式。该核函数构建了一个环形通信流水线，将 8 个线程块排布成一个闭环，每个线程块在每轮迭代中同时完成两项任务：

- 作为生产者，向环中下一个线程块发送数据；
- 作为消费者，消费来自环中上一个线程块的数据。

为实现这一模式，每个线程块需要维护两个共享内存屏障：一个用于通知消费者块数据已写入其共享内存缓冲区（`filled`），另一个用于通知生产者块消费者侧的缓冲区已空闲可被再次填充（`ready`）。

**实现方式：CUDA C++ `cuda::ptx`**

```cpp
#include <cooperative_groups.h>
#include <cuda/barrier>
#include <cuda/ptx>

__global__ __cluster_dims__(8, 1, 1) void producer_consumer_kernel() 
{
    using namespace cooperative_groups;
    using namespace cuda::device;
    using namespace cuda::ptx;
    using barrier_t = cuda::barrier<cuda::thread_scope_block>;

    auto cluster = this_cluster();

    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ int buffer[BLOCK_SIZE];
    __shared__ barrier_t filled;
    __shared__ barrier_t ready;
    
    // Initialize shared memory barriers.
    if (threadIdx.x == 0) {
        init(&filled, 1);
        init(&ready, BLOCK_SIZE);
    }
    
    // Sync cluster to ensure remote barriers are initialized.
    cluster.sync();
    
    // Define my own and my neighbor's ranks.
    int rk = cluster.block_rank();
    int rk_next = (rk + 1) % 8;
    int rk_prev = (rk + 7) % 8;
      
    // Get addresses of remote buffer we are writing to and remote barriers of previous and next blocks.
    auto buffer_next = cluster.map_shared_rank(buffer, rk_next);
    auto bar_next = cluster.map_shared_rank(barrier_native_handle(filled), rk_next);
    auto bar_prev = cluster.map_shared_rank(barrier_native_handle(ready), rk_prev);
    
    int phase = 0;
    for (int it = 0; it < 1000; ++it) {
        
        // As producers, send data to our right neighbor.
        st_async(&buffer_next[threadIdx.x], rk, bar_next);
        
        if (threadIdx.x == 0) {
            // Thread 0 arrives on local barrier and indicates it expects to receive a certain number of bytes.
            mbarrier_arrive_expect_tx(sem_release, scope_cluster, space_shared, barrier_native_handle(filled), sizeof(buffer));
        }

        // As consumers, wait on local barrier for data from left neighbor to arrive.
        while (!mbarrier_try_wait_parity(barrier_native_handle(filled), phase, 1000)) {}
        
        // At this point, the data has been copied to our local buffer.
        int r = buffer[threadIdx.x];
        
        // Use the data to do something.

        // As consumers, notify our left neighbor that we are done with the data.
        mbarrier_arrive(sem_release, scope_cluster, space_cluster, bar_prev);
        
        // As producers, wait on local barrier until the right neighbor is ready to receive new data.
        while (!mbarrier_try_wait_parity(barrier_native_handle(ready), phase, 1000)) {}
        phase ^= 1;
    }
}
```

该环形流水线的核心执行流程如下：

- 每个线程块由 0 号线程负责初始化本地共享内存屏障：`filled` 的期望到达线程数设为 1，`ready` 的期望到达线程数设为线程块大小（`BLOCK_SIZE`）；
- 执行一次簇级同步 `cluster.sync()`，确保所有远端线程块的屏障均已初始化完毕，再开始任何跨块通信；
- 每个线程确定自身在簇中的编号（`rk`）以及前后邻居编号（`rk_next`、`rk_prev`），并利用 `cluster.map_shared_rank` 映射远端共享内存缓冲区及远端屏障地址；
- 在每一轮迭代中：
  - 作为生产者，每个线程通过 `st_async` 将寄存器数据异步写入右侧邻居的分布式共享内存，并关联右侧邻居的 `filled` 屏障（`bar_next`）；
  - 作为消费者，0 号线程到达本地 `filled` 屏障并通过 `mbarrier_arrive_expect_tx` 声明预期接收的总字节数（`sizeof(buffer)`）；
  - 作为消费者，每个线程通过 `mbarrier_try_wait_parity` 等待本地 `filled` 屏障翻转，确认来自左侧邻居的数据全部到达；
  - 作为消费者，每个线程读取并处理本地缓冲区中的数据；
  - 作为消费者，每个线程通过 `mbarrier_arrive` 到达左侧邻居的远端 `ready` 屏障（`bar_prev`），通知其本地缓冲区已可覆写；
  - 作为生产者，每个线程等待本地 `ready` 屏障翻转，确认右侧邻居已经消费完上一轮数据、准备接收下一轮数据，随后翻转相位 `phase ^= 1`。

特别注意，操作每个屏障时必须指定正确的地址空间（Space）：针对经由 `map_shared_rank` 映射得到的**远端屏障**，必须使用 `space_cluster`；而针对**本地屏障**，则必须使用 `space_shared`。
