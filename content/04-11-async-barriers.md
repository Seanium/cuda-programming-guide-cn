异步屏障（Asynchronous Barriers）最早在“高级同步原语（Advanced Synchronization Primitives）”中引入，它将 CUDA 的同步机制扩展到了 `__syncthreads()` 和 `__syncwarp()` 之外，支持细粒度、非阻塞的线程协调，并能更好地实现通信与计算的重叠执行。

本节主要介绍如何通过 `cuda::barrier` API 使用异步屏障，并在适用的地方给出对应的 `cuda::ptx` 以及底层原语（Primitives）用法示例。

## 4.11.1 初始化（Initialization）

在任何线程开始参与屏障同步之前，必须先完成屏障的初始化。

**CUDA C++ `cuda::barrier`**

```cpp
#include <cuda/barrier>
#include <cooperative_groups.h>

__global__ void init_barrier()
{
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  auto block = cooperative_groups::this_thread_block();

  if (block.thread_rank() == 0)
  {
    // A single thread initializes the total expected arrival count.
    init(&bar, block.size());
  }
  block.sync();
}
```

**CUDA C++ `cuda::ptx`**

```cpp
#include <cuda/ptx>
#include <cooperative_groups.h>

__global__ void init_barrier()
{
  __shared__ uint64_t bar;
  auto block = cooperative_groups::this_thread_block();

  if (block.thread_rank() == 0)
  {
    // A single thread initializes the total expected arrival count.
    cuda::ptx::mbarrier_init(&bar, block.size());
  }
  block.sync();
}
```

**CUDA C 原语（Primitives）**

```cpp
#include <cuda_awbarrier_primitives.h>
#include <cooperative_groups.h>

__global__ void init_barrier()
{
  __shared__ uint64_t bar;
  auto block = cooperative_groups::this_thread_block();

  if (block.thread_rank() == 0)
  {
    // A single thread initializes the total expected arrival count.
    __mbarrier_init(&bar, block.size());
  }
  block.sync();
}
```

在任何线程能够参与屏障之前，必须使用友元函数 `cuda::barrier::init()` 对屏障进行初始化，且初始化必须发生在任何线程到达该屏障之前。这就带来了一个自举（Bootstrapping）问题：线程在参与屏障之前必须先完成同步，但线程创建屏障本身的目的正是为了同步。在上述示例中，将要参与屏障的线程属于同一个协作组（Cooperative Group），因此使用 `block.sync()` 来完成初始化自举。由于整个线程块都参与该屏障，也可以使用 `__syncthreads()`。

`init()` 的第二个参数是**期望到达计数（expected arrival count）**，即在参与线程从 `bar.wait(std::move(token))` 解除阻塞之前，所有参与线程需要调用 `bar.arrive()` 的总次数。在本例及前文示例中，屏障均以线程块中的线程总数（即 `cooperative_groups::this_thread_block().size()`）进行初始化，从而使线程块内的所有线程都可以参与该屏障。

异步屏障在指定线程**如何**参与（拆分到达/等待）以及**哪些**线程参与方面具有很高的灵活性。相比之下，`this_thread_block.sync()` 或 `__syncthreads()` 仅适用于整个线程块，而 `__syncwarp(mask)` 仅适用于单个线程束（Warp）内的指定子集。尽管如此，如果用户的目的仅仅是同步整个线程块或整个线程束，仍建议分别使用 `__syncthreads()` 和 `__syncwarp()`，以获得更高的性能。

## 4.11.2 屏障阶段：到达、倒计数、完成与重置（A Barrier's Phase: Arrival, Countdown, Completion, and Reset）

随着参与线程不断调用 `bar.arrive()`，异步屏障的倒计数（Countdown）会从期望到达计数逐步递减至零。当倒计数减至零时，该屏障在当前阶段（Phase）即告完成。当最后一次 `bar.arrive()` 调用导致倒计数归零时，倒计数会自动且原子地完成重置：重置操作会将倒计数重新赋值为期望到达计数，并将屏障推进至下一个阶段。

`token = bar.arrive()` 返回的 `cuda::barrier::arrival_token` 类型对象 `token` 与屏障的当前阶段相关联。调用 `bar.wait(std::move(token))` 时，只要屏障仍处于该当前阶段（即 `token` 关联的阶段与屏障当前阶段相匹配），调用线程就会被阻塞。如果在调用 `bar.wait(std::move(token))` 之前阶段已经推进（因为倒计数已归零），则该线程不会被阻塞；如果在线程阻塞于 `bar.wait(std::move(token))` 期间阶段发生推进，该线程将被唤醒并解除阻塞。

**理解重置何时会发生、何时不会发生至关重要，尤其是在非平凡（non-trivial）的到达/等待同步模式中。**

- 单个线程对 `token = bar.arrive()` 和 `bar.wait(std::move(token))` 的调用必须按序排列，使得 `token = bar.arrive()` 发生在屏障的当前阶段，而 `bar.wait(std::move(token))` 发生在同一阶段或紧邻的下一阶段。
- 线程调用 `bar.arrive()` 时，屏障的计数器必须为非零值。屏障初始化完成后，如果某个线程调用 `bar.arrive()` 导致倒计数归零，则在屏障被复用于后续的 `bar.arrive()` 调用之前，必须先发生一次 `bar.wait(std::move(token))` 调用。
- `bar.wait()` 只能使用当前阶段或紧邻前一阶段的 `token` 对象进行调用。若传入任何其他值的 `token` 对象，行为均为未定义（Undefined Behavior）。

对于简单的到达/等待同步模式，遵循上述使用规则是非常直接的。

### 4.11.2.1 线程束纠缠（Warp Entanglement）

线程束分化（Warp Divergence）会影响到达操作（arrive-on operation）更新屏障的次数。如果调用该操作的线程束是完全收敛（Fully Converged）的，屏障只会被更新一次；如果调用该操作的线程束是完全分化（Fully Diverged）的，则会对屏障执行 32 次独立更新。

> **注意（Note）**
> 建议由收敛状态的线程调用 `arrive-on(bar)` 操作，以最小化对屏障对象的更新次数。如果这些操作之前的代码导致线程束发生分化，应在调用到达操作前先通过 `__syncwarp` 使线程束重新收敛。

## 4.11.3 显式阶段跟踪（Explicit Phase Tracking）

根据异步屏障用于同步线程和内存操作的复用次数，它可以经历多个阶段。除了使用令牌（Token）来跟踪屏障阶段翻转之外，我们还可以直接通过 `cuda::ptx` 和底层原语 API 提供的 `mbarrier_try_wait_parity()` 函数族显式跟踪阶段。

在最简单的形式下，`cuda::ptx::mbarrier_try_wait_parity(uint64_t* bar, const uint32_t& phaseParity)` 函数用于等待具有特定奇偶性（Parity）的阶段完成。操作数 `phaseParity` 是屏障对象当前阶段或紧邻前一阶段的整数奇偶性：偶数阶段的整数奇偶性为 `0`，奇数阶段的整数奇偶性为 `1`。初始化屏障时，其初始阶段的奇偶性为 `0`。因此，`phaseParity` 的有效取值仅为 `0` 和 `1`。显式阶段跟踪在跟踪异步内存操作时尤其有用，因为它允许仅由单个线程到达屏障并设置事务计数（Transaction Count），而其他线程只需等待基于奇偶性的阶段翻转即可。相比让所有线程都到达屏障并使用令牌，这种方式效率更高。该功能仅适用于线程块作用域（Thread-Block Scope）和簇作用域（Cluster Scope）的共享内存屏障。

上文所述的阶段是 PTX `mbarrier` 对象的**主阶段（primary phase）**，此外它还包含一个**条件阶段（conditional phase）**。对于使用 `layout::v1` 格式初始化的屏障，条件阶段并不总是与主阶段同步推进：仅当该阶段所跟踪的所有异步操作均未执行触发报告操作（report-on operation）时，条件阶段才会随主阶段一同推进。该机制用于 TMA 数据有效性报告（参见第 4.6.3 节）以及计算互连传输操作（Compute Fabric Transport Operations）。

**CUDA C++ `cuda::barrier`**

```cpp
#include <cuda/ptx>
#include <cooperative_groups.h>

__device__ void compute(float *data, int iteration);

__global__ void split_arrive_wait(int iteration_count, float *data)
{
  using barrier_t = cuda::barrier<cuda::thread_scope_block>;
  __shared__ barrier_t bar;
  int parity = 0; // Initial phase parity is 0.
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
    // Get a handle to the native barrier to use with cuda::ptx API.
    (void)cuda::ptx::mbarrier_arrive(cuda::device::barrier_native_handle(bar));

    compute(data, i);

    // Wait for all threads participating in the barrier to complete mbarrier_arrive().
    // Get a handle to the native barrier to use with cuda::ptx API.
    while (!cuda::ptx::mbarrier_try_wait_parity(cuda::device::barrier_native_handle(bar), parity)) {}
    // Flip parity.
    parity ^= 1;

    /* code after wait */
  }
}
```

**CUDA C++ `cuda::ptx`**

```cpp
#include <cuda/ptx>
#include <cooperative_groups.h>

__device__ void compute(float *data, int iteration);

__global__ void split_arrive_wait(int iteration_count, float *data)
{
  __shared__ uint64_t bar;
  int parity = 0; // Initial phase parity is 0.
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
    (void)cuda::ptx::mbarrier_arrive(&bar);

    compute(data, i);

    // Wait for all threads participating in the barrier to complete mbarrier_arrive().
    while (!cuda::ptx::mbarrier_try_wait_parity(&bar, parity)) {}
    // Flip parity.
    parity ^= 1;

    /* code after wait */
  }
}
```

**CUDA C 原语（Primitives）**

```cpp
#include <cuda_awbarrier_primitives.h>
#include <cooperative_groups.h>

__device__ void compute(float *data, int iteration);

__global__ void split_arrive_wait(int iteration_count, float *data)
{
  __shared__ __mbarrier_t bar;
  bool parity = false; // Initial phase parity is false.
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
    (void)__mbarrier_arrive(&bar);

    compute(data, i);

    // Wait for all threads participating in the barrier to complete __mbarrier_arrive().
    while(!__mbarrier_try_wait_parity(&bar, parity, 1000)) {}
    parity ^= 1;

    /* code after wait */
  }
}
```

## 4.11.4 提前退出（Early Exit）

当参与一系列同步操作的某个线程必须从该同步序列中提前退出时，该线程必须在退出前显式声明退出参与。其余仍在参与的线程可以照常继续执行后续的到达与等待操作。

**CUDA C++ `cuda::barrier`**

```cpp
#include <cuda/barrier>
#include <cooperative_groups.h>

__device__ bool condition_check();

__global__ void early_exit_kernel(int N)
{
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  auto block = cooperative_groups::this_thread_block();

  if (block.thread_rank() == 0)
  {
    init(&bar, block.size());
  }
  block.sync();

  for (int i = 0; i < N; ++i)
  {
    if (condition_check())
    {
      bar.arrive_and_drop();
      return;
    }
    // Other threads can proceed normally.
    auto token = bar.arrive();

    /* code between arrive and wait */

    // Wait for all threads to arrive.
    bar.wait(std::move(token));

    /* code after wait */
  }
}
```

**CUDA C 原语（Primitives）**

```cpp
#include <cuda_awbarrier_primitives.h>
#include <cooperative_groups.h>

__device__ bool condition_check();

__global__ void early_exit_kernel(int N)
{
  __shared__ __mbarrier_t bar;
  auto block = cooperative_groups::this_thread_block();

  if (block.thread_rank() == 0)
  {
    __mbarrier_init(&bar, block.size());
  }
  block.sync();

  for (int i = 0; i < N; ++i)
  {
    if (condition_check())
    {
      __mbarrier_token_t token = __mbarrier_arrive_and_drop(&bar);
      return;
    }
    // Other threads can proceed normally.
    __mbarrier_token_t token = __mbarrier_arrive(&bar);

    /* code between arrive and wait */

    // Wait for all threads to arrive.
    while (!__mbarrier_try_wait(&bar, token, 1000)) {}

    /* code after wait */
  }
}
```

`bar.arrive_and_drop()` 操作会到达屏障以履行该参与线程在**当前**阶段的到达义务，然后递减**下一**阶段的期望到达计数，使该线程不再被期望到达该屏障。

## 4.11.5 完成函数（Completion Function）

`cuda::barrier` API 支持可选的完成函数（Completion Function）。`cuda::barrier<Scope, CompletionFunction>` 中的 `CompletionFunction` 在每个阶段仅执行一次，执行时机位于最后一个线程**到达（arrive）**之后、任何线程从**等待（wait）**解除阻塞之前。在当前阶段到达该 `barrier` 的所有线程所执行的内存操作，对执行 `CompletionFunction` 的线程均可见；而 `CompletionFunction` 内部执行的所有内存操作，在等待于该 `barrier` 的所有线程从 `wait` 解除阻塞之后，对这些线程也均可见。

**CUDA C++ `cuda::barrier`**

```cpp
#include <cuda/barrier>
#include <cooperative_groups.h>
#include <functional>
namespace cg = cooperative_groups;

__device__ int divergent_compute(int *, int);
__device__ int independent_computation(int *, int);

__global__ void psum(int *data, int n, int *acc)
{
  auto block = cg::this_thread_block();

  constexpr int BlockSize = 128;
  __shared__ int smem[BlockSize];
  assert(BlockSize == block.size());
  assert(n % BlockSize == 0);

  auto completion_fn = [&]
  {
    int sum = 0;
    for (int i = 0; i < BlockSize; ++i)
    {
      sum += smem[i];
    }
    *acc += sum;
  };

  /* Barrier storage.
     Note: the barrier is not default-constructible because
           completion_fn is not default-constructible due
           to the capture. */
  using completion_fn_t = decltype(completion_fn);
  using barrier_t = cuda::barrier<cuda::thread_scope_block,
                                  completion_fn_t>;
  __shared__ std::aligned_storage<sizeof(barrier_t),
                                  alignof(barrier_t)>
      bar_storage;

  // Initialize barrier.
  barrier_t *bar = (barrier_t *)&bar_storage;
  if (block.thread_rank() == 0)
  {
    assert(*acc == 0);
    assert(blockDim.x == blockDim.y == blockDim.y == 1);
    new (bar) barrier_t{block.size(), completion_fn};
    /* equivalent to: init(bar, block.size(), completion_fn); */
  }
  block.sync();

  // Main loop.
  for (int i = 0; i < n; i += block.size())
  {
    smem[block.thread_rank()] = data[i] + *acc;
    auto token = bar->arrive();
    // We can do independent computation here.
    bar->wait(std::move(token));
    // Shared-memory is safe to re-use in the next iteration
    // since all threads are done with it, including the one
    // that did the reduction.
  }
}
```

## 4.11.6 跟踪异步内存操作（Tracking Asynchronous Memory Operations）

异步屏障可用于跟踪异步内存拷贝（Asynchronous Memory Copies）。当异步拷贝操作绑定到某个屏障时，拷贝操作会在发起时自动递增当前屏障阶段的期望计数，并在完成时自动递减该计数。这种机制保证了屏障的 `wait()` 操作会一直阻塞，直到所有关联的异步内存拷贝全部完成，从而为同步多个并发内存操作提供了便捷手段。

自计算能力（Compute Capability）9.0 起，位于共享内存中且具有线程块作用域或簇作用域的异步屏障可以**显式**跟踪异步内存操作。我们将这类屏障称为**异步事务屏障（asynchronous transaction barriers）**。除了期望到达计数之外，屏障对象还可以接收一个**事务计数（transaction count）**，用于跟踪异步事务的完成状态。事务计数记录尚未完成的在途（outstanding）异步事务数量，其单位由具体的异步内存操作定义（通常为字节）。当前阶段需要跟踪的事务计数既可以在到达时通过 `cuda::device::barrier_arrive_tx()` 设置，也可以直接通过 `cuda::device::barrier_expect_tx()` 设置。当屏障使用了事务计数时，线程会在等待操作处保持阻塞，直到所有生产者线程都执行了到达操作，**并且**所有事务计数的总和达到期望值。

**CUDA C++ `cuda::barrier`**

```cpp
#include <cuda/barrier>
#include <cooperative_groups.h>

__global__ void track_kernel()
{
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  auto block = cooperative_groups::this_thread_block();

  if (block.thread_rank() == 0)
  {
    init(&bar, block.size());
  }
  block.sync();

  auto token = cuda::device::barrier_arrive_tx(bar, 1, 0);

  bar.wait(cuda::std::move(token));
}
```

**CUDA C++ `cuda::ptx`**

```cpp
#include <cuda/ptx>
#include <cooperative_groups.h>

__global__ void track_kernel()
{
  __shared__ uint64_t bar;
  auto block = cooperative_groups::this_thread_block();

  if (block.thread_rank() == 0)
  {
    cuda::ptx::mbarrier_init(&bar, block.size());
  }
  block.sync();

  uint64_t token = cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_release, cuda::ptx::scope_cluster, cuda::ptx::space_shared, &bar, 1, 0);

  while (!cuda::ptx::mbarrier_try_wait(&bar, token)) {}
}
```

在上述示例中，`cuda::device::barrier_arrive_tx()` 操作会构造一个与当前阶段同步点相关联的到达令牌对象，随后将到达计数减 `1`，并将期望事务计数加 `0`。由于事务计数的增量为 `0`，该屏障此时并未跟踪任何事务。后续关于“使用张量内存加速器（TMA）”的章节中提供了实际跟踪异步内存操作的完整示例。

## 4.11.7 基于屏障的生产者-消费者模式（Producer-Consumer Pattern Using Barriers）

一个线程块可以进行空间划分（Spatial Partitioning），使不同的线程执行相互独立的操作。最常见的做法是将线程块内不同线程束（Warp）中的线程分配给特定任务，这种技术被称为**线程束特化（warp specialization）**。

本节展示一个生产者-消费者模式下的空间划分示例：其中一个线程子集负责生产数据，而另一个互不相交的线程子集并发地消费这些数据。生产者-消费者空间划分模式需要两组单向同步（one-sided synchronizations），以管理生产者与消费者之间共享的数据缓冲区。

| 生产者（Producer） | 消费者（Consumer） |
| --- | --- |
| 等待缓冲区就绪可供填充 | 发出信号表明缓冲区已就绪可供填充 |
| 生产数据并填充缓冲区 | |
| 发出信号表明缓冲区已填充完成 | 等待缓冲区填充完成 |
| | 消费已填充缓冲区中的数据 |

生产者线程需要等待消费者线程发出“缓冲区已就绪可供填充”的信号，但消费者线程本身不等待该信号。消费者线程需要等待生产者线程发出“缓冲区已填充完成”的信号，但生产者线程本身不等待该信号。为了实现生产者与消费者的完全并发，该模式至少需要双缓冲（Double Buffering），其中每个缓冲区都需要两个屏障。

**CUDA C++ `cuda::barrier`**

```cpp
#include <cuda/barrier>

using barrier_t = cuda::barrier<cuda::thread_scope_block>;

__device__ void produce(barrier_t ready[], barrier_t filled[], float *buffer, int buffer_len, float *in, int N)
{
  for (int i = 0; i < N / buffer_len; ++i)
  {
    ready[i % 2].arrive_and_wait(); /* wait for buffer_(i%2) to be ready to be filled */
    /* produce, i.e., fill in, buffer_(i%2)  */
    barrier_t::arrival_token token = filled[i % 2].arrive(); /* buffer_(i%2) is filled */
  }
}

__device__ void consume(barrier_t ready[], barrier_t filled[], float *buffer, int buffer_len, float *out, int N)
{
  barrier_t::arrival_token token1 = ready[0].arrive(); /* buffer_0 is ready for initial fill */
  barrier_t::arrival_token token2 = ready[1].arrive(); /* buffer_1 is ready for initial fill */
  for (int i = 0; i < N / buffer_len; ++i)
  {
    filled[i % 2].arrive_and_wait(); /* wait for buffer_(i%2) to be filled */
    /* consume buffer_(i%2) */
    barrier_t::arrival_token token3 = ready[i % 2].arrive(); /* buffer_(i%2) is ready to be re-filled */
  }
}

__global__ void producer_consumer_pattern(int N, float *in, float *out, int buffer_len)
{
  constexpr int warpSize = 32;

  /* Shared memory buffer declared below is of size 2 * buffer_len
     so that we can alternatively work between two buffers.
     buffer_0 = buffer and buffer_1 = buffer + buffer_len */
  __shared__ extern float buffer[];

  /* bar[0] and bar[1] track if buffers buffer_0 and buffer_1 are ready to be filled,
     while bar[2] and bar[3] track if buffers buffer_0 and buffer_1 are filled-in respectively */
  #pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ barrier_t bar[4];

  if (threadIdx.x < 4)
  {
    init(bar + threadIdx.x, blockDim.x);
  }
  __syncthreads();

  if (threadIdx.x < warpSize)
  { produce(bar, bar + 2, buffer, buffer_len, in, N); }
  else
  { consume(bar, bar + 2, buffer, buffer_len, out, N); }
}
```

**CUDA C++ `cuda::ptx`**

```cpp
#include <cuda/ptx>

__device__ void produce(barrier ready[], barrier filled[], float *buffer, int buffer_len, float *in, int N)
{
  for (int i = 0; i < N / buffer_len; ++i)
  {
    uint64_t token1 = cuda::ptx::mbarrier_arrive(ready[i % 2]);
    while(!cuda::ptx::mbarrier_try_wait(&ready[i % 2], token1)) {} /* wait for buffer_(i%2) to be ready to be filled */
    /* produce, i.e., fill in, buffer_(i%2)  */
    uint64_t token2 = cuda::ptx::mbarrier_arrive(&filled[i % 2]); /* buffer_(i%2) is filled */
  }
}

__device__ void consume(barrier ready[], barrier filled[], float *buffer, buffer_len, float *out, int N)
{
  uint64_t token1 = cuda::ptx::mbarrier_arrive(&ready[0]); /* buffer_0 is ready for initial fill */
  uint64_t token2 = cuda::ptx::mbarrier_arrive(&ready[1]); /* buffer_1 is ready for initial fill */
  for (int i = 0; i < N / buffer_len; ++i)
  {
    uint64_t token3 = cuda::ptx::mbarrier_arrive(&filled[i % 2]);
    while(!cuda::ptx::mbarrier_try_wait(&filled[i % 2], token3x)) {} /* wait for buffer_(i%2) to be filled */
    /* consume buffer_(i%2) */
    uint64_t token4 = cuda::ptx::mbarrier_arrive(&ready[i % 2]); /* buffer_(i%2) is ready to be re-filled */
  }
}

__global__ void producer_consumer_pattern(int N, float *in, float *out, int buffer_len)
{
  constexpr int warpSize = 32;

  /* Shared memory buffer declared below is of size 2 * buffer_len
     so that we can alternatively work between two buffers.
     buffer_0 = buffer and buffer_1 = buffer + buffer_len */
  __shared__ extern float buffer[];

  /* bar[0] and bar[1] track if buffers buffer_0 and buffer_1 are ready to be filled,
     while bar[2] and bar[3] track if buffers buffer_0 and buffer_1 are filled-in respectively */
  #pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ uint64_t bar[4];

  if (threadIdx.x < 4)
  {
    cuda::ptx::mbarrier_init(bar + block.thread_rank(), block.size());
  }
  __syncthreads();

  if (threadIdx.x < warpSize)
  {  produce(bar, bar + 2, buffer, buffer_len, in, N); }
  else
  {  consume(bar, bar + 2, buffer, buffer_len, out, N); }
}
```

**CUDA C 原语（Primitives）**

```cpp
#include <cuda_awbarrier_primitives.h>

__device__ void produce(__mbarrier_t ready[], __mbarrier_t filled[], float *buffer, int buffer_len, float *in, int N)
{
  for (int i = 0; i < N / buffer_len; ++i)
  {
    __mbarrier_token_t token1 = __mbarrier_arrive(&ready[i % 2]); /* wait for buffer_(i%2) to be ready to be filled */
    while(!__mbarrier_try_wait(&ready[i % 2], token1, 1000)) {}
    /* produce, i.e., fill in, buffer_(i%2)  */
    __mbarrier_token_t token2 = __mbarrier_arrive(filled[i % 2]);  /* buffer_(i%2) is filled */
  }
}

__device__ void consume(__mbarrier_t ready[], __mbarrier_t filled[], float *buffer, int buffer_len, float *out, int N)
{
  __mbarrier_token_t token1 = __mbarrier_arrive(&ready[0]); /* buffer_0 is ready for initial fill */
  __mbarrier_token_t token2 = __mbarrier_arrive(&ready[1]); /* buffer_1 is ready for initial fill */
  for (int i = 0; i < N / buffer_len; ++i)
  {
    __mbarrier_token_t token3 = __mbarrier_arrive(&filled[i % 2]);
    while(!__mbarrier_try_wait(&filled[i % 2], token3, 1000)) {}
    /* consume buffer_(i%2) */
    __mbarrier_token_t token4 = __mbarrier_arrive(&ready[i % 2]); /* buffer_(i%2) is ready to be re-filled */
  }
}

__global__ void producer_consumer_pattern(int N, float *in, float *out, int buffer_len)
{
  constexpr int warpSize = 32;

  /* Shared memory buffer declared below is of size 2 * buffer_len
     so that we can alternatively work between two buffers.
     buffer_0 = buffer and buffer_1 = buffer + buffer_len */
  __shared__ extern float buffer[];

  /* bar[0] and bar[1] track if buffers buffer_0 and buffer_1 are ready to be filled,
     while bar[2] and bar[3] track if buffers buffer_0 and buffer_1 are filled-in respectively */
  #pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ __mbarrier_t bar[4];

  if (threadIdx.x < 4)
  {
    __mbarrier_init(bar + threadIdx.x, blockDim.x);
  }
  __syncthreads();

  if (threadIdx.x < warpSize)
  { produce(bar, bar + 2, buffer, buffer_len, in, N); }
  else
  { consume(bar, bar + 2, buffer, buffer_len, out, N); }
}
```

在该示例中，第一个线程束被特化为生产者，其余线程束被特化为消费者。所有生产者线程和消费者线程均参与（调用 `bar.arrive()` 或 `bar.arrive_and_wait()`）这四个屏障中的每一个，因此期望到达计数均等于 `block.size()`。

生产者线程等待消费者线程发出共享内存缓冲区可供填充的信号。为了等待某个屏障，生产者线程必须先在该屏障上到达以获取令牌（`ready[i%2].arrive()`），随后携带该令牌执行等待（`ready[i%2].wait(token)`）。为简化书写，`ready[i%2].arrive_and_wait()` 将这两个操作合并在了一起：

```cpp
bar.arrive_and_wait();
/* is equivalent to */
bar.wait(bar.arrive());
```

生产者线程计算并填充就绪缓冲区，然后通过在 `filled` 屏障上到达（`filled[i%2].arrive()`）来发出“缓冲区已填充”的信号。生产者线程此时并不等待，而是直接进入下一轮，等待下一迭代对应的缓冲区（双缓冲）就绪可供填充。

消费者线程在启动时首先发出两个缓冲区均已就绪可供填充的信号。消费者线程此时同样不等待，而是通过 `filled[i%2].arrive_and_wait()` 等待当前迭代对应的缓冲区填充完成。消费者线程消费完缓冲区数据后，通过 `ready[i%2].arrive()` 发出该缓冲区可被重新填充的信号，随后再去等待下一迭代的缓冲区填充完成。
