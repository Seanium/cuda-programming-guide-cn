在开发 CUDA 应用程序时，处理可变数据规模与可变计算量的问题至关重要。传统上，CUDA 开发者主要采用两种方式来确定核函数需要启动的线程块数量：**每线程块固定工作量（Fixed Work per Thread Block）**与**固定线程块数量（Fixed Number of Thread Blocks）**。这两种方法各有其优势与局限性。

**每线程块固定工作量（Fixed Work per Thread Block）：**在这种方法中，启动的线程块数量由问题规模决定，而每个线程块所完成的工作量保持恒定。

该方法的主要优势包括：

- **SM 间负载均衡（Load balancing between SMs）**：当各个线程块的运行时间存在波动，且/或线程块总数远大于 GPU 能够同时执行的线程块数量（从而产生较低的尾波效应，low-tail effect）时，该方法允许 GPU 调度器在部分 SM 上比其他 SM 调度运行更多的线程块，以动态平衡负载。
- **抢占能力（Preemption）**：即使高优先级核函数是在低优先级核函数开始执行之后才启动的，GPU 调度器仍可以在低优先级核函数的部分线程块执行完毕时，立即调度高优先级核函数的线程块开始执行；待高优先级核函数全部执行完成后，再继续恢复低优先级核函数剩余线程块的执行。

**固定线程块数量（Fixed Number of Thread Blocks）：**该方法通常以块跨步循环（block-stride loop）或网格跨步循环（grid-stride loop）的形式实现，启动的线程块数量与问题规模无关；相反，每个线程块完成的工作量是问题规模的函数。通常，线程块数量根据目标 GPU 上的 SM 数量以及期望达到的占用率（occupancy）来确定。

该方法的主要优势包括：

- **降低线程块开销（Reduced thread block overheads）**：该方法不仅摊销并降低了线程块的启动延迟，还最大限度减少了所有线程块都需要执行的共享前置计算的开销。这些共享计算开销往往远高于线程块启动延迟本身。例如，在卷积核函数中，存在一段与线程块索引无关、用于计算卷积系数的序言（prologue）代码；由于启动的线程块总数是固定的，该序言只需执行较少的次数，从而显著减少了冗余计算。

**簇启动控制（Cluster Launch Control，CLC）**是 NVIDIA Blackwell GPU 架构（计算能力 10.0）引入的一项硬件特性，旨在融合上述两种传统方法的优势。它允许开发者在核函数运行期间取消尚未执行的线程块或线程块簇，从而赋予开发者对线程块调度更精细的控制力。这一机制使**工作窃取（Work Stealing）**成为可能。在并行计算中，工作窃取是一种动态负载均衡技术：空闲的处理单元会主动从繁忙处理单元的任务队列中“窃取”任务来执行，而不是被动等待任务分配。

![图 54：簇启动控制（Cluster Launch Control）执行流程。线程块从起点（START）出发，依次初始化共享内存屏障（Initialize Barrier）、同步线程（Synchronize Threads）、发起异步取消请求（Asynchronous Cancellation Request），在执行核函数计算（Kernel Computation）的同时隐藏请求延迟，随后同步取消请求结果（Synchronize Cancellation Request）并判断是否取消成功（Cancelled?）：若为 YES 则返回线程同步步骤继续窃取下一个任务块，若为 NO 则结束退出（END）。](/assets/images/cluster_launch_control.png)

借助簇启动控制，一个正在运行的线程块可以尝试取消另一个尚未开始执行的线程块的启动。如果取消请求成功，该线程块便获取被取消线程块的索引，从而“窃取”对方的工作任务并代为执行。如果没有更多可供取消的线程块索引，或者存在其他调度原因（例如有更高优先级的核函数正等待调度），取消请求将会失败。在后一种情况下，只要当前线程块在取消失败后正常退出，GPU 调度器便可以腾出资源开始执行高优先级核函数；待高优先级核函数完成后，调度器将继续调度当前核函数尚未执行的其余线程块。上图展示了这一过程的完整执行流程。

下表总结了三种方法的优势与不足：

| 特性维度 | 每线程块固定工作量（Fixed Work per Thread Block） | 固定线程块数量（Fixed Number of Thread Blocks） | 簇启动控制（Cluster Launch Control） |
| :--- | :---: | :---: | :---: |
| 降低开销（Reduced overheads） | ✗ | ✓ | ✓ |
| 抢占支持（Preemption） | ✓ | ✗ | ✓ |
| 负载均衡（Load balancing） | ✓ | ✗ | ✓ |

## 4.14.1. API 详情

通过簇启动控制 API 取消线程块是一个**异步（asynchronous）**操作，并借助共享内存屏障（shared memory barrier，即 `mbarrier`）完成同步，其编程模式与异步数据拷贝（asynchronous data copies）非常相似。

该 API 通过 `libcu++`（`<cuda/ptx>`）提供，主要包含两类操作：

- **请求指令（Request instruction）**：向硬件提交取消请求，并将编码后的取消结果写入指定的 `__shared__` 变量。
- **解码指令（Decoding instructions）**：从编码结果中解析出取消成功/失败状态，以及被取消线程块的索引坐标。

请注意，簇启动控制操作在 CUDA 内存模型中被建模为**异步代理操作（async proxy operations）**（参见“异步线程与异步代理 / Async Thread and Async Proxy”相关章节）。

### 4.14.1.1. 线程块取消

使用簇启动控制的推荐方式是由**单个线程**发起请求，即每次仅提交一个取消请求。

整个取消流程包含五个步骤，划分为两个阶段：

- **准备阶段（Setup Phase，步骤 1–2）**：声明并初始化取消结果缓冲区与同步屏障变量。
- **工作窃取循环（Work-Stealing Loop，步骤 3–5）**：反复执行请求提交、同步完成与结果解码处理。

具体操作步骤如下：

1. 声明用于线程块取消的变量：

```cpp
__shared__ uint4 result; // Request result.
__shared__ uint64_t bar; // Synchronization barrier.
int phase = 0;           // Synchronization barrier phase.
```

2. 以到达计数（arrival count）为 `1` 初始化共享内存屏障：

```cpp
if (cg::thread_block::thread_rank() == 0)
    ptx::mbarrier_init(&bar, 1);
__syncthreads();
```

3. 由单个线程提交异步取消请求，并设置屏障的期望事务字节数（transaction count）：

```cpp
if (cg::thread_block::thread_rank() == 0) {
    cg::invoke_one(cg::coalesced_threads(), [&](){ptx::clusterlaunchcontrol_try_cancel(&result, &bar);});
    ptx::mbarrier_arrive_expect_tx(ptx::sem_relaxed, ptx::scope_cta, ptx::space_shared, &bar, sizeof(uint4));
}
```

<div class="callout" markdown="1">
**注意**：由于线程块取消指令属于统一指令（uniform instruction），建议将其放在 `invoke_one` 线程选择器内部提交。这使得编译器能够将多余的剥离循环（peeling loop）优化消除。
</div>

4. 同步（等待完成）异步取消请求：

```cpp
while (!ptx::mbarrier_try_wait_parity(&bar, phase))
{}
phase ^= 1;
```

5. 读取取消状态以及被取消线程块的索引：

```cpp
bool success = ptx::clusterlaunchcontrol_query_cancel_is_canceled(result);
if (success) {
    // Don't need all three for 1D/2D thread blocks:
    int bx = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_x(result);
    int by = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_y(result);
    int bz = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_z(result);
}
```

6. 确保异步代理（async proxy）与通用代理（generic proxy）之间共享内存操作的内存可见性，并防止工作窃取循环相邻迭代之间发生数据竞争（data races）。

### 4.14.1.2. 线程块取消的约束条件

线程块取消的约束主要与**失败的取消请求**相关：

- 在**观测（observing）**到前一次取消请求失败之后，再次提交新的取消请求属于**未定义行为（undefined behavior）**。在下面的两段代码示例中，假设第一次取消请求失败，只有第一段代码会触发未定义行为；第二段代码是合法的，因为在两次取消请求提交之间并没有发生对失败结果的观测：

  **非法代码（Invalid code）：**

```cpp
// First request:
ptx::clusterlaunchcontrol_try_cancel(&result0, &bar0);

// First request query:
[Synchronize bar0 code here.]
bool success0 = ptx::clusterlaunchcontrol_query_cancel_is_canceled(result0);
assert(!success0); // Observed failure; second cancellation will be invalid.

// Second request - next line is Undefined Behavior:
ptx::clusterlaunchcontrol_try_cancel(&result1, &bar1);
```

  **合法代码（Valid code）：**

```cpp
// First request:
ptx::clusterlaunchcontrol_try_cancel(&result0, &bar0);

// Second request:
ptx::clusterlaunchcontrol_try_cancel(&result1, &bar1);

// First request query:
[Synchronize bar0 code here.]
bool success0 = ptx::clusterlaunchcontrol_query_cancel_is_canceled(result0);
assert(!success0); // Observed failure; second cancellation was valid.
```

- 对一次已失败的取消请求结果调用索引提取函数（获取被取消的线程块索引），属于**未定义行为（Undefined Behavior）**。
- 不建议由多个线程同时提交取消请求。这会导致同时取消多个线程块，且需要格外谨慎的同步处理，例如：
  - 每个发起提交的线程都必须提供各自独立的 `__shared__` 结果指针，以避免数据竞争。
  - 如果多个提交共用同一个屏障进行同步，则必须相应调整屏障的到达计数（arrival count）和期望事务字节数（transaction count）。

## 4.14.2. 示例：向量-标量乘法

在接下来的两个小节中，我们通过向量-标量乘法核函数演示如何利用簇启动控制实现工作窃取。我们将针对同一问题展示两种实现变体：一种基于普通线程块（thread blocks），另一种基于线程块簇（thread block clusters）。

### 4.14.2.1. 用例：线程块（Thread Blocks）

下面三个核函数分别演示了实现向量-标量乘法 $\overline{v} := \alpha \overline{v}$ 的三种方式：**每线程块固定工作量**、**固定线程块数量**以及**簇启动控制**。

- **每线程块固定工作量（Fixed Work per Thread Block）：**

```cpp
__global__
void kernel_fixed_work (float* data, int n)
{
    // Prologue:
    float alpha = compute_scalar();

    // Computation:
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        data[i] *= alpha;
}

// Launch: kernel_fixed_work<<<(n + 1023) / 1024, 1024>>>(data, n);
```

- **固定线程块数量（Fixed Number of Thread Blocks）：**

```cpp
__global__
void kernel_fixed_blocks (float* data, int n)
{
    // Prologue:
    float alpha = compute_scalar();

    // Computation:
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    while (i < n) {
        data[i] *= alpha;
        i += gridDim.x * blockDim.x;
    }
}

// Launch: kernel_fixed_blocks<<<SM_COUNT, 1024>>>(data, n);
```

- **簇启动控制（Cluster Launch Control）：**

```cpp
#include <cooperative_groups.h>
#include <cuda/ptx>

namespace cg = cooperative_groups;
namespace ptx = cuda::ptx;

__global__
void kernel_cluster_launch_control (float* data, int n)
{
    // Cluster launch control initialization:
    __shared__ uint4 result;
    __shared__ uint64_t bar;
    int phase = 0;

    if (cg::thread_block::thread_rank() == 0)
        ptx::mbarrier_init(&bar, 1);

    // Prologue:
    float alpha = compute_scalar(); // Device function not shown in this code snippet.

    // Work-stealing loop:
    int bx = blockIdx.x; // Assuming 1D x-axis thread blocks.

    while (true) {
        // Protect result from overwrite in the next iteration,
        // (also ensure barrier initialization at 1st iteration):
        __syncthreads();

        // Cancellation request:
        if (cg::thread_block::thread_rank() == 0) {
            // Acquire write of result in the async proxy:
            ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_acquire, ptx::space_cluster, ptx::scope_cluster);

            cg::invoke_one(cg::coalesced_threads(), [&](){ptx::clusterlaunchcontrol_try_cancel(&result, &bar);});
            ptx::mbarrier_arrive_expect_tx(ptx::sem_relaxed, ptx::scope_cta, ptx::space_shared, &bar, sizeof(uint4));
        }

        // Computation:
        int i = bx * blockDim.x + threadIdx.x;
        if (i < n)
            data[i] *= alpha;

        // Cancellation request synchronization:
        while (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ptx::scope_cta, &bar, phase))
        {}
        phase ^= 1;

        // Cancellation request decoding:
        bool success = ptx::clusterlaunchcontrol_query_cancel_is_canceled(result);
        if (!success)
            break;

        bx = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_x<int>(result);

        // Release read of result to the async proxy:
        ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_release, ptx::space_shared, ptx::scope_cluster);
    }
}

// Launch: kernel_cluster_launch_control<<<(n + 1023) / 1024, 1024>>>(data, n);
```

### 4.14.2.2. 用例：线程块簇（Thread Block Clusters）

在线程块簇（Thread Block Clusters）场景下，线程块取消的整体步骤与非簇场景相同，只需做少量针对性调整。与非簇场景一样，不建议由**同一个簇内的多个线程**同时提交取消请求，因为这会尝试取消多个线程块簇。

具体调整如下：

- 取消请求必须由整个簇内的**单个簇级线程**（`cg::cluster_group::thread_rank() == 0`）提交。
- 簇内每一个线程块的共享内存结果变量 `result` 都会收到相同的（编码后的）被取消线程块索引值（即取消结果通过硬件多播 / multicasted 写入簇内所有块）。所有线程块收到的索引均对应被取消簇内部的局部块坐标 `{0, 0, 0}`。因此，簇内各线程块在解码后必须加上自身的簇内局部块索引偏移量。
- 簇内每个线程块都使用其本地 `__shared__` 内存屏障完成同步。所有屏障操作必须使用簇级作用域 `ptx::scope_cluster`。
- 在簇模式下发起取消请求要求簇内所有线程块均已存在并就绪。开发者可以通过同步 API 中的 `cg::cluster_group::sync()` 来保证簇内所有线程块均已启动运行。

下面的核函数演示了在线程块簇场景下使用簇启动控制的完整实现：

```cpp
#include <cooperative_groups.h>
#include <cuda/ptx>

namespace cg = cooperative_groups;
namespace ptx = cuda::ptx;

__global__ __cluster_dims__(2, 1, 1)
void kernel_cluster_launch_control (float* data, int n)
{
    // Cluster launch control initialization:
    __shared__ uint4 result;
    __shared__ uint64_t bar;
    int phase = 0;

    if (cg::thread_block::thread_rank() == 0) {
        ptx::mbarrier_init(&bar, 1);
        ptx::fence_mbarrier_init(ptx::sem_release, ptx::scope_cluster); // CGA-level fence.
    }

    // Prologue:
    float alpha = compute_scalar(); // Device function not shown in this code snippet.

    // Work-stealing loop:
    int bx = blockIdx.x; // Assuming 1D x-axis thread blocks.

    while (true) {
        // Protect result from overwrite in the next iteration,
        // (also ensure all thread blocks have started at 1st iteration):
        cg::cluster_group::sync();

        // Cancellation request by a single cluster thread:
        if (cg::cluster_group::thread_rank() == 0) {
            // Acquire write of result in the async proxy:
            ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_acquire, ptx::space_cluster, ptx::scope_cluster);

            cg::invoke_one(cg::coalesced_threads(), [&](){ptx::clusterlaunchcontrol_try_cancel_multicast(&result, &bar);});
        }

        // Cancellation completion tracked by each thread block:
        if (cg::thread_block::thread_rank() == 0)
            ptx::mbarrier_arrive_expect_tx(ptx::sem_relaxed, ptx::scope_cluster, ptx::space_shared, &bar, sizeof(uint4));

        // Computation:
        int i = bx * blockDim.x + threadIdx.x;
        if (i < n)
            data[i] *= alpha;

        // Cancellation request synchronization:
        while (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ptx::scope_cluster, &bar, phase))
        {}
        phase ^= 1;

        // Cancellation request decoding:
        bool success = ptx::clusterlaunchcontrol_query_cancel_is_canceled(result);
        if (!success)
            break;

        bx = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_x<int>(result);
        bx += cg::cluster_group::block_index().x; // Add local offset.

        // Release read of result to the async proxy:
        ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_release, ptx::space_shared, ptx::scope_cluster);
    }
}

// Launch: kernel_cluster_launch_control<<<(n + 1023) / 1024, 1024>>>(data, n);
```
