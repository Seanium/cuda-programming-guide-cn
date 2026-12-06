流水线（Pipelines，最初在“高级同步原语”一节中引入）是一种用于分阶段组织工作并协调多缓冲生产者-消费者（Producer-Consumer）模式的机制，通常用于将计算任务与异步数据拷贝重叠执行。

本节主要介绍如何通过 `cuda::pipeline` API 使用流水线（并在适用处给出底层原语接口的对应参考）。

## 4.12.1 初始化（Initialization）

`cuda::pipeline` 可以在不同的线程作用域（Thread Scope）上创建。对于除 `cuda::thread_scope_thread` 以外的所有作用域，都需要提供一个 `cuda::pipeline_shared_state<scope, count>` 对象来协调参与流水线的各个线程。该状态对象封装了有限的硬件/共享内存同步资源，使流水线最多能够并发处理 `count` 个阶段（Stage）。

```cpp
// Create a pipeline at thread scope
constexpr auto scope = cuda::thread_scope_thread;
cuda::pipeline<scope> pipeline = cuda::make_pipeline();
```

```cpp
// Create a pipeline at block scope
constexpr auto scope = cuda::thread_scope_block;
constexpr auto stages_count = 2;
__shared__ cuda::pipeline_shared_state<scope, stages_count> shared_state;
auto pipeline = cuda::make_pipeline(group, &shared_state);
```

流水线分为**统一型（Unified）**与**分区型（Partitioned）**两种模式。在统一型流水线中，所有参与线程同时承担生产者与消费者两种角色；而在分区型流水线中，每个参与线程只能是生产者或消费者之一，且其角色在流水线对象的整个生命周期内不可更改。线程局部（Thread-Local）流水线不支持分区。若要创建分区型流水线，需要在调用 `cuda::make_pipeline()` 时显式提供生产者线程数量或当前线程的角色。

```cpp
// Create a partitioned pipeline at block scope where only thread 0 is a producer
constexpr auto scope = cuda::thread_scope_block;
constexpr auto stages_count = 2;
__shared__ cuda::pipeline_shared_state<scope, stages_count> shared_state;
auto thread_role = (group.thread_rank() == 0) ? cuda::pipeline_role::producer : cuda::pipeline_role::consumer;
auto pipeline = cuda::make_pipeline(group, &shared_state, thread_role);
```

为了支持角色分区，共享作用域的 `cuda::pipeline` 会引入额外开销，包括在每个流水线阶段使用一组共享内存屏障（Shared Memory Barriers）进行同步。即便该共享流水线是统一型的（理论上原本可以使用 `__syncthreads()` 替代），这些屏障开销依然存在。因此，在条件允许的情况下，优先使用线程局部流水线以避免此类同步开销。

## 4.12.2 提交工作（Submitting Work）

向流水线阶段提交工作包含以下三个步骤：

- 由一组生产者线程协作调用 `pipeline.producer_acquire()`，**获取（Acquire）**流水线**头部（Head）**阶段的资源所有权。
- 向该流水线头部阶段提交异步操作（例如 `memcpy_async`）。
- 由生产者线程协作调用 `pipeline.producer_commit()`，**提交（Commit）**并推进流水线头部指针。

如果流水线的所有阶段资源均处于占用状态，`pipeline.producer_acquire()` 会阻塞生产者线程，直到消费者线程释放下一个流水线阶段的资源为止。

## 4.12.3 消费工作（Consuming Work）

消费先前已提交阶段中的工作包含以下两个步骤：

- 由一组消费者线程协作等待该阶段完成，例如调用 `pipeline.consumer_wait()` 等待流水线尾部（Tail，即最早提交）的阶段完成。
- 由消费者线程协作调用 `pipeline.consumer_release()`，**释放（Release）**该阶段的资源以供生产者复用。

对于线程局部流水线 `cuda::pipeline<cuda::thread_scope_thread>`，还可以使用友元函数 `cuda::pipeline_consumer_wait_prior<N>()`，等待除最近 `N` 个阶段之外的所有先前阶段完成，其语义类似于底层原语 API 中的 `__pipeline_wait_prior(N)`。

## 4.12.4 Warp 纠缠（Warp Entanglement）

底层流水线机制由同一个 Warp 内的所有 CUDA 线程共享。这种共享特性会导致同一 Warp 内各线程提交的操作序列相互纠缠（Entangled），从而在特定场景下对性能产生影响。

**提交（Commit）**。提交操作在 Warp 内具有合并（Coalesced）语义：对于所有处于收敛（Converged）状态且共同调用提交操作的线程，流水线的提交序列号仅递增一次，这些线程提交的所有异步操作将被打包至同一个批次（Stage）中。若整个 Warp 完全收敛，序列号递增 $1$，所有提交的操作归入流水线的同一阶段；若整个 Warp 完全分叉（Fully Diverged），序列号将递增 $32$，各线程提交的操作会被分散到 $32$ 个不同阶段中。

- 令 $PB$ 表示 Warp 共享流水线的**实际（Actual）**操作批次序列：$PB = \{BP_0, BP_1, BP_2, \dots, BP_L\}$。
- 令 $TB$ 表示单个线程所**感知（Perceived）**的操作批次序列，仿佛流水线序列仅由该线程自身的提交调用所递增：$TB = \{BT_0, BT_1, BT_2, \dots, BT_L\}$。

> `pipeline::producer_commit()` 的返回值取自调用线程的**感知**批次序列。

- 线程感知序列中的某个索引，总是对应于 Warp 共享实际序列中一个相等或更大的索引；只有当所有提交操作都由完全收敛的线程共同调用时，两个序列才完全一致，即：

$$
BT_n \equiv BP_m, \quad n \le m
$$

例如，当一个 Warp 处于完全分叉状态时：

- Warp 共享流水线的实际批次序列为：$PB = \{0, 1, 2, 3, \dots, 31\}$（$PL = 31$）。
- 该 Warp 中每个线程的感知批次序列分别为：
  - Thread 0：$TB = \{0\}$（$TL = 0$）
  - Thread 1：$TB = \{0\}$（$TL = 0$）
  - $\dots$
  - Thread 31：$TB = \{0\}$（$TL = 0$）

**等待（Wait）**。CUDA 线程通过调用 `pipeline::consumer_wait()` 或 `pipeline_consumer_wait_prior<N>()` 来等待其**感知**序列 $TB$ 中的批次完成。需要注意的是，`pipeline::consumer_wait()` 等价于 $N = PL$ 时的 `pipeline_consumer_wait_prior<N>()`。

*wait prior* 系列操作会等待**实际**序列中至少直至并包含 $PL - N$ 的所有批次完成。由于 $TL \le PL$，等待实际序列直至 $PL - N$ 必然涵盖了等待感知序列中的 $TL - N$。因此，当 $TL < PL$ 时，线程会无意中等待额外提交的、更新的批次。在上述 Warp 完全分叉的极端示例中，每个线程最终都可能被迫等待全部 $32$ 个批次完成。

> **注意（Note）**
>
> 建议始终由收敛的线程共同调用提交操作，使线程的感知批次序列与 Warp 实际序列保持对齐，从而避免过度等待（Over-Wait）。
>
> 如果在执行提交操作之前的代码引起了线程分支分叉，应当在调用提交操作之前先通过 `__syncwarp` 使 Warp 重新收敛。

## 4.12.5 提前退出（Early Exit）

当参与流水线的某个线程必须提前退出时，该线程必须在退出前显式调用 `cuda::pipeline::quit()` 以退出流水线协作。此后，其余仍在参与的线程可以正常继续执行后续流水线操作。

## 4.12.6 跟踪异步内存操作（Tracking Asynchronous Memory Operations）

以下示例展示了如何使用异步内存拷贝将数据从全局内存协作拷贝至共享内存，并借助流水线跟踪这些拷贝操作的完成状态。每个线程使用独立的线程局部流水线自主提交内存拷贝，随后等待拷贝完成并消费数据。有关异步数据拷贝的更多细节，请参阅第 3.2.5 节。

### CUDA C++ `cuda::pipeline`

```cpp
#include <cuda/pipeline>

__global__ void example_kernel(const float *in)
{
    constexpr int block_size = 128;
    __shared__ __align__(sizeof(float)) float buffer[4 * block_size];

    // Create a unified pipeline per thread
    cuda::pipeline<cuda::thread_scope_thread> pipeline = cuda::make_pipeline();

    // First stage of memory copies
    pipeline.producer_acquire();
    // Every thread fetches one element of the first block
    cuda::memcpy_async(buffer, in, sizeof(float), pipeline);
    pipeline.producer_commit();

    // Second stage of memory copies
    pipeline.producer_acquire();
    // Every thread fetches one element of the second and third block
    cuda::memcpy_async(buffer + block_size, in + block_size, sizeof(float), pipeline);
    cuda::memcpy_async(buffer + 2 * block_size, in + 2 * block_size, sizeof(float), pipeline);
    pipeline.producer_commit();

    // Third stage of memory copies
    pipeline.producer_acquire();
    // Every thread fetches one element of the last block
    cuda::memcpy_async(buffer + 3 * block_size, in + 3 * block_size, sizeof(float), pipeline);
    pipeline.producer_commit();

    // Wait for the oldest stage (waits for first stage)
    pipeline.consumer_wait();
    pipeline.consumer_release();

    // __syncthreads();
    // Use data from the first stage

    // Wait for the oldest stage (waits for second stage)
    pipeline.consumer_wait();
    pipeline.consumer_release();

    // __syncthreads();
    // Use data from the second stage

    // Wait for the oldest stage (waits for third stage)
    pipeline.consumer_wait();
    pipeline.consumer_release();

    // __syncthreads();
    // Use data from the third stage
}
```

### CUDA C 原语（Primitives）

```cpp
#include <cuda_pipeline.h>

__global__ void example_kernel(const float *in)
{
    constexpr int block_size = 128;
    __shared__ __align__(sizeof(float)) float buffer[4 * block_size];

    // First batch of memory copies
    // Every thread fetches one element of the first block
    __pipeline_memcpy_async(buffer, in, sizeof(float));
    __pipeline_commit();

    // Second batch of memory copies
    // Every thread fetches one element of the second and third block
    __pipeline_memcpy_async(buffer + block_size, in + block_size, sizeof(float));
    __pipeline_memcpy_async(buffer + 2 * block_size, in + 2 * block_size, sizeof(float));
    __pipeline_commit();

    // Third batch of memory copies
    // Every thread fetches one element of the last block
    __pipeline_memcpy_async(buffer + 3 * block_size, in + 3 * block_size, sizeof(float));
    __pipeline_commit();

    // Wait for all except the last two batches of memory copies (waits for first batch)
    __pipeline_wait_prior(2);

    // __syncthreads();
    // Use data from the first batch

    // Wait for all except the last batch of memory copies (waits for second batch)
    __pipeline_wait_prior(1);

    // __syncthreads();
    // Use data from the second batch

    // Wait for all batches of memory copies (waits for third batch)
    __pipeline_wait_prior(0);

    // __syncthreads();
    // Use data from the last batch
}
```

## 4.12.7 使用流水线实现生产者-消费者模式（Producer-Consumer Pattern using Pipelines）

在第 4.11.7 节中，我们演示了如何对线程块进行空间分区（Spatial Partitioning），并借助异步屏障实现生产者-消费者模式。使用 `cuda::pipeline` 可以大幅简化这一模式：无需为每个数据缓冲区手动维护两个异步屏障，只需创建一个带有与缓冲区数量对应阶段数的分区型流水线即可。

### CUDA C++ `cuda::pipeline`

```cpp
#include <cuda/pipeline>
#include <cooperative_groups.h>

#pragma nv_diag_suppress static_var_with_dynamic_init

using pipeline = cuda::pipeline<cuda::thread_scope_block>;

__device__ void produce(pipeline &pipe, int num_stages, int stage, int num_batches, int batch, float *buffer, int buffer_len, float *in, int N)
{
  if (batch < num_batches)
  {
    pipe.producer_acquire();
    /* copy data from in(batch) to buffer(stage) using asynchronous memory copies */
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

  /* Shared memory buffer declared below is of size 2 * buffer_len
     so that we can alternatively work between two buffers.
     buffer_0 = buffer and buffer_1 = buffer + buffer_len */
  __shared__ extern float buffer[];

  const int num_batches = N / buffer_len;

  // Create a partitioned pipeline with 2 stages where half the threads are producers and the other half are consumers.
  constexpr auto scope = cuda::thread_scope_block;
  constexpr int num_stages = 2;
  cuda::std::size_t producer_count = block.size() / 2;
  __shared__ cuda::pipeline_shared_state<scope, num_stages> shared_state;
  pipeline pipe = cuda::make_pipeline(block, &shared_state, producer_count);

  // Fill the pipeline
  if (block.thread_rank() < producer_count)
  {
    for (int s = 0; s < num_stages; ++s)
    {
      produce(pipe, num_stages, s, num_batches, s, buffer, buffer_len, in, N);
    }
  }

  // Process the batches
  int stage = 0;
  for (size_t b = 0; b < num_batches; ++b)
  {
    if (block.thread_rank() < producer_count)
    {
      // Prefetch the next batch
      produce(pipe, num_stages, stage, num_batches, b + num_stages, buffer, buffer_len, in, N);
    }
    else
    {
      // Consume the oldest batch
      consume(pipe, num_stages, stage, num_batches, b, buffer, buffer_len, out, N);
    }
    stage = (stage + 1) % num_stages;
  }
}
```

在此示例中，我们将线程块中的一半线程划分为生产者，另一半划分为消费者。第一步是创建一个 `cuda::pipeline` 对象：由于部分线程仅担任生产者而另一部分仅担任消费者，必须使用作用域为 `cuda::thread_scope_block` 的**分区型**流水线。分区型流水线需要一个 `cuda::pipeline_shared_state` 对象来协调参与线程。我们在线程块作用域下初始化一个包含 $2$ 个阶段的共享状态对象，并调用 `cuda::make_pipeline()` 完成构造。接着，生产者线程向流水线填充初始任务，提交从 `in` 到 `buffer` 的异步拷贝；此时所有初始批次的数据拷贝均处于在途（In-Flight）状态。最后，在主循环中遍历全部数据批次，根据线程所属角色分别推进：生产者为后续批次提交新的异步预取拷贝，消费者则等待并消费当前最早的已就绪批次。
