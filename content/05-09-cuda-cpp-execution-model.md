CUDA C++ 旨在为所有设备执行线程提供并行前向进展（parallel forward progress，`[intro.progress.9]`），从而简化将既有 C++ 应用程序并行化迁移至 CUDA C++ 的过程（参见 `[intro.progress]`）：

- **`[intro.progress.7]`**：对于提供**并发前向进展保证（concurrent forward progress guarantees）**的执行线程，只要该线程尚未终止，实现必须确保该线程最终能够向前推进。
  > **[注 5]**：无论其他执行线程（若存在）是否已经或正在向前推进，此规则均适用。“最终满足该要求”意味着它将在一段未指定但有限的时间内发生。——注完
- **`[intro.progress.9]`**：对于提供**并行前向进展保证（parallel forward progress guarantees）**的执行线程，在该线程尚未执行任何执行步骤之前，实现无须确保该线程最终会向前推进；一旦该线程执行了至少一个步骤，它便提供并发前向进展保证。
  > **[注 6]**：此条款并未规定该执行线程何时开始执行，启动时机通常由创建该执行线程的实体来指定。例如，一个提供并发前向进展保证的执行线程，以任意顺序逐一执行一组任务中的各个任务，即可满足这些任务的并行前向进展要求。——注完

CUDA C++ 编程语言是 C++ 编程语言的扩展。本节记录了 CUDA C++ 对当前 ISO 国际标准草案 *ISO/IEC 14882 – Programming Language C++* 中 `[intro.progress]` 章节所做的修改与扩展。被修改的段落会明确标出，其差异部分以**粗体**显示；其余所有章节均为新增规范。

## 5.9.1 主机线程（Host threads）

主机实现所创建的、用于执行 `main`、`std::thread` 与 `std::jthread` 的执行线程所提供的前向进展属于主机实现的**实现定义行为（implementation-defined behavior）**（参见 `[intro.progress]`）。通用主机实现应当提供并发前向进展保证。

如果主机实现提供了并发前向进展（`[intro.progress.7]`），则 CUDA C++ 为设备线程提供并行前向进展（`[intro.progress.9]`）。

## 5.9.2 设备线程（Device threads）

一旦某个设备线程开始向前推进：

- 若该线程属于**协同网格（Cooperative Grid）**，则其所在网格中的所有设备线程最终都必须向前推进。
- 否则，其所在**线程块簇（thread-block cluster）**中的所有设备线程最终都必须向前推进。

> **[注]**：其他线程块簇中的线程不保证最终会向前推进。——注完
>
> **[注]**：这意味着该线程所在线程块（thread block）中的所有设备线程最终都必须向前推进。——注完

将 C++ 标准 `[intro.progress.1]` 修改如下（修改与新增部分以**粗体**标出）：

实现可以假设任何**主机（host）**线程最终都将执行以下操作之一：

1. 终止（terminate）；
2. 调用函数 `std::this_thread::yield`（`[thread.thread.this]`）；
3. 调用库 I/O 函数（library I/O function）；
4. 通过 `volatile` 泛左值（glvalue）执行一次访问；
5. 执行一次同步操作（synchronization operation）或原子操作（atomic operation）；或
6. 继续执行一个平凡无限循环（trivial infinite loop，`[stmt.iter.general]`）。

**实现可以假设任何设备（device）线程最终都将执行以下操作之一：**

1. **终止（terminate）；**
2. **调用库 I/O 函数（library I/O function）；**
3. **通过 `volatile` 泛左值（glvalue）执行一次访问，但被指代对象具有自动存储期（automatic storage duration）的情况除外；或**
4. **执行一次同步操作或原子读操作（atomic read operation），但被指代对象具有自动存储期（automatic storage duration）的情况除外。**

> **[注]**：设备线程相对于主机线程的某些当前限制属于我们已知的实现缺陷，后续可能会逐步修复。例如，当设备线程最终仅对自动存储期对象执行 `volatile` 或原子操作时所产生的未定义行为（undefined behavior）。然而，设备线程相对于主机线程的其他限制则是刻意为之的设计权衡——它们使编译器与硬件能够实施性能优化，而若严格遵循 C++ 标准则无法进行这些优化。例如，若为最终仅执行原子写操作或内存栅栏（fence）的程序提供前向进展保证，将会降低整体性能，而几乎没有实际收益。——注完

### 主机线程与设备线程前向进展差异示例

以下示例展示了因 `[intro.progress.1]` 的上述修改而导致的主机线程与设备线程在前向进展保证上的差异。代码中分别使用 `host.threads.<id>` 与 `device.threads.<id>` 指代上文主机线程与设备线程实现假设列表中的对应条目。

**示例 `Execution.Model.Device.0`**：原子对象不具有自动存储期，符合 `device.threads.4`，网格最终终止。

```cpp
// Example: Execution.Model.Device.0
// Outcome: grid eventually terminates per device.threads.4 because the atomic object does not have automatic storage duration.
__global__ void ex0(cuda::atomic_ref<int, cuda::thread_scope_device> atom) {
    if (threadIdx.x == 0) {
        while(atom.load(cuda::memory_order_relaxed) == 0);
    } else if (threadIdx.x == 1) {
        atom.store(1, cuda::memory_order_relaxed);
    }
}
```

**示例 `Execution.Model.Device.1`**：设备线程不支持 `host.threads.2`（`yield`），因此允许出现没有任何线程向前推进的结果。

```cpp
// Example: Execution.Model.Device.1
// Allowed outcome: No thread makes progress because device threads don't support host.threads.2.
__global__ void ex1() {
    while(true) cuda::std::this_thread::yield();
}
```

**示例 `Execution.Model.Device.2`**：`True` 为自动存储期对象，触发 `device.threads.3` 中的例外条款，设备线程不支持对该类对象的 `host.threads.4` 保证。

```cpp
// Example: Execution.Model.Device.2
// Allowed outcome: No thread makes progress because device threads don't support host.threads.4
// for objects with automatic storage duration (see exception in device.threads.3).
__global__ void ex2() {
    volatile bool True = true;
    while(True);
}
```

**示例 `Execution.Model.Device.3`**：`True` 为自动存储期原子对象，触发 `device.threads.4` 中的例外条款，设备线程不支持对该类对象的 `host.threads.5` 保证。

```cpp
// Example: Execution.Model.Device.3
// Allowed outcome: No thread makes progress because device threads don't support host.threads.5
// for objects with automatic storage duration (see exception in device.threads.4).
__global__ void ex3() {
    cuda::atomic<bool, cuda::thread_scope_thread> True = true;
    while(True.load());
}
```

**示例 `Execution.Model.Device.4`**：设备线程不支持 `host.threads.6`（平凡无限循环），因此允许出现没有任何线程向前推进的结果。

```cpp
// Example: Execution.Model.Device.4
// Allowed outcome: No thread makes progress because device threads don't support host.thread.6.
__global void ex4() {
    while(true) { /* empty */ }
}
```

> **译注**：原官方文档示例代码此处写作 `__global void ex4()`，实际 CUDA C++ 编译时限定符应为 `__global__`。

## 5.9.3 CUDA API（CUDA APIs）

任何 CUDA API 调用最终都必须要么返回，要么确保至少有一个设备线程向前推进。

CUDA 查询函数（例如 `cudaStreamQuery`、`cudaEventQuery` 等）不得在没有任何设备线程向前推进的情况下持续返回 `cudaErrorNotReady`。

> **[注]**：向前推进的设备线程不一定与该 API 调用“相关”。例如，作用于某一个流（stream）或进程（process）的 API 调用，可能确保的是另一个流或另一个进程中某个设备线程的前向进展。——注完
>
> **[注]**：检验程序是否符合 CUDA API 前向进展规范的一种简单（但非充分）方法是，在设置环境变量 `CUDA_DEVICE_MAX_CONNECTIONS=1 CUDA_LAUNCH_BLOCKING=1` 的条件下运行程序，并验证程序是否仍能正常终止。如果程序无法终止，则该程序必然存在缺陷（bug）。该方法之所以并非充分条件，是因为它无法捕获所有的前向进展缺陷，但确实能够暴露出其中相当大的一部分。——注完

### CUDA API 前向进展保证示例

**示例 `Execution.Model.API.1`**：在设备空闲且无其他进程干扰的情况下，通过 `cudaDeviceSynchronize()` 保证网格启动并完成同步退出。

```cpp
// Example: Execution.Model.API.1
// Outcome: if no other device threads (e.g., from other processes) are making progress,
// this program terminates and returns cudaSuccess.
// Rationale: CUDA guarantees that if the device is empty:
// - `cudaDeviceSynchronize` eventually ensures that at least one device-thread makes progress, which implies that eventually `hello_world` grid and one of its device-threads start.
// - All thread-block threads eventually start (due to "if a device thread makes progress, all other threads in its thread-block cluster eventually make progress").
// - Once all threads in thread-block arrive at `__syncthreads` barrier, all waiting threads are unblocked.
// - Therefore all device threads eventually exit the `hello_world`` grid.
// - And `cudaDeviceSynchronize`` eventually unblocks.
__global__ void hello_world() { __syncthreads(); }
int main() {
    hello_world<<<1,2>>>();
    return (int)cudaDeviceSynchronize();
}
```

**示例 `Execution.Model.API.2`**：主机线程在调用任何同步 API 之前先在原子标志位上自旋，可能永远阻塞。

```cpp
// Example: Execution.Model.API.2
// Allowed outcome: eventually, no thread makes progress.
// Rationale: the `cudaDeviceSynchronize` API below is only called if a device thread eventually makes progress and sets the flag.
// However, CUDA only guarantees that `producer` device thread eventually starts if the synchronization API is called.
// Therefore, the host thread may never be unblocked from the flag spin-loop.
cuda::atomic<int, cuda::thread_scope_system> flag = 0;
__global__ void producer() { flag.store(1); }
int main() {
    cudaHostRegister(&flag, sizeof(flag));
    producer<<<1,1>>>();
    while (flag.load() == 0);
    return cudaDeviceSynchronize();
}
```

**示例 `Execution.Model.API.3`**：在自旋循环前仅调用一次 `cudaStreamQuery(0)` 仍不足以保证设备线程最终启动。

```cpp
// Example: Execution.Model.API.3
// Allowed outcome: eventually, no thread makes progress.
// Rationale: same as Example.Model.API.2, with the addition that a single CUDA query API call does not guarantee
// the device thread eventually starts, only repeated CUDA query API calls do (see Execution.Model.API.4).
cuda::atomic<int, cuda::thread_scope_system> flag = 0;
__global__ void producer() { flag.store(1); }
int main() {
    cudaHostRegister(&flag, sizeof(flag));
    producer<<<1,1>>>();
    (void)cudaStreamQuery(0);
    while (flag.load() == 0);
    return cudaDeviceSynchronize();
}
```

**示例 `Execution.Model.API.4`**：在自旋循环内部重复调用 `cudaStreamQuery(0)`，从而保证设备线程最终向前推进并令程序终止。

```cpp
// Example: Execution.Model.API.4
// Outcome: terminates.
// Rationale: same as Execution.Model.API.3, but this example repeatedly calls
// a CUDA query API in within the flag spin-loop, which guarantees that the device thread
// eventually makes progress.
cuda::atomic<int, cuda::thread_scope_system> flag = 0;
__global__ void producer() { flag.store(1); }
int main() {
    cudaHostRegister(&flag, sizeof(flag));
    producer<<<1,1>>>();
    while (flag.load() == 0) {
        (void)cudaStreamQuery(0);
    }
    return cudaDeviceSynchronize();
}
```

### 5.9.3.1 依赖关系（Dependencies）

设备线程在其所有依赖关系（dependencies）均完成之前不得启动。

> **[注]**：阻止设备线程开始向前推进的依赖关系可以通过例如 CUDA 流命令（CUDA Stream Commands）创建。这些依赖关系可能包括但不限于对 CUDA 事件（CUDA Events）和 CUDA 核函数（CUDA Kernels）完成的依赖。——注完

#### 由依赖关系决定的 CUDA API 前向进展保证示例

**示例 `Execution.Model.Stream.0`**：`first` 与 `second` 分别提交至两个无依赖关系的独立流 `s0`、`s1`，`second` 可能先被调度并持续自旋，从而饿死（starve）`first`。

```cpp
// Example: Execution.Model.Stream.0
// Allowed outcome: eventually, no thread makes progress.
// Rationale: while CUDA guarantees that one device thread makes progress, since there
// is no dependency between `first` and `second`, it does not guarantee which thread,
// and therefore it could always pick the device thread from `second`, which then never
// unblocks from the spin-loop.
// That is, `second` may starve `first`.
cuda::atomic<int, cuda::thread_scope_system> flag = 0;
__global__ void first() { flag.store(1, cuda::memory_order_relaxed); }
__global__ void second() { while(flag.load(cuda::memory_order_relaxed) == 0) {} }
int main() {
    cudaHostRegister(&flag, sizeof(flag));
    cudaStream_t s0, s1;
    cudaStreamCreate(&s0);
    cudaStreamCreate(&s1);
    first<<<1,1,0,s0>>>();
    second<<<1,1,0,s1>>>();
    return cudaDeviceSynchronize();
}
```

**示例 `Execution.Model.Stream.1`**：将 `first` 与 `second` 提交至同一流 `s0`，建立显式流依赖关系，强制 CUDA 按序执行网格，从而确保程序终止。

```cpp
// Example: Execution.Model.Stream.1
// Outcome: terminates.
// Rationale: same as Execution.Model.Stream.0, but this example has a stream dependency
// between first and second, which requires CUDA to run the grids in order.
cuda::atomic<int, cuda::thread_scope_system> flag = 0;
__global__ void first() { flag.store(1, cuda::memory_order_relaxed); }
__global__ void second() { while(flag.load(cuda::memory_order_relaxed) == 0) {} }
int main() {
    cudaHostRegister(&flag, sizeof(flag));
    cudaStream_t s0;
    cudaStreamCreate(&s0);
    first<<<1,1,0,s0>>>();
    second<<<1,1,0,s0>>>();
    return cudaDeviceSynchronize();
}
```
