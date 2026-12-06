本节系统阐述 CUDA 的异步并发执行模型，涵盖流（CUDA Streams）、事件（CUDA Events）、流回调函数、流内保序与跨流同步语义、阻塞流与非阻塞流、默认流（Legacy 与 Per-thread）、流优先级以及基于流捕获的 CUDA Graphs 入门。

## 2.5.1. 什么是异步并发执行？

CUDA 允许多个任务并发（concurrent）或重叠（overlapping）执行，具体包括：

- 主机端（Host）计算
- 设备端（Device）计算
- 主机到设备（Host-to-Device）的内存传输
- 设备到主机（Device-to-Host）的内存传输
- 同一设备内部的内存传输（Device-to-Device）
- 多设备之间的内存传输（Peer-to-Peer）

这种并发性通过异步接口（asynchronous interface）来表达：派发任务的函数调用或核函数启动（kernel launch）会立即返回。异步调用通常在所派发的操作完成之前就返回，甚至可能在该异步操作尚未开始执行之前就返回。随后，应用程序便可在原派发操作执行的同时自由执行其他任务。当应用程序需要使用最初派发操作的最终结果时，必须执行某种形式的同步，以确保目标操作已经完成。异步并发执行的一个典型模式是将主机与设备之间的内存传输与计算重叠，从而大幅降低乃至消除传输开销。

![使用 CUDA 流实现异步并发执行](/assets/images/cuda_streams.png)

*图 20：使用 CUDA 流实现异步并发执行（Asynchronous Concurrent Execution with CUDA streams）。主机线程通过非阻塞调用向多个 CUDA 流派发传输与计算任务，设备硬件在满足依赖与资源约束的前提下并发重叠执行各流中的操作。*

一般而言，异步接口通常提供三种主要的同步方式以配合已派发的操作：

- **阻塞方式（blocking approach）**：应用程序调用一个同步函数并阻塞等待，直至目标操作完成；
- **非阻塞方式（non-blocking approach）**，又称轮询方式（polling approach）：应用程序调用一个立即返回的函数，由该函数返回目标操作的当前执行状态；
- **回调方式（callback approach）**：当目标操作完成时，自动触发执行一个预先注册的函数。

尽管编程接口本身是异步的，但硬件实际能够并发执行哪些操作取决于所使用的 CUDA 版本以及硬件的计算能力（Compute Capability）——相关硬件细节将在本指南后续章节（参见 Compute Capabilities）中详述。

在“CPU 与 GPU 同步”一节中，我们已经介绍了 CUDA 运行时函数 `cudaDeviceSynchronize()`，它是一个阻塞调用，会等待此前已提交的所有工作全部完成。之所以需要调用 `cudaDeviceSynchronize()`，正是因为核函数启动是异步的并且会立即返回。CUDA 为阻塞式与非阻塞式同步均提供了完备的 API，并且还支持主机端回调函数（host-side callback functions）。

CUDA 异步执行的核心 API 组件是 **CUDA 流（CUDA Streams）** 和 **CUDA 事件（CUDA Events）**。本节余下内容将详细讲解如何使用这些组件在 CUDA 中表达异步执行。

另一个密切相关的主题是 **CUDA 图（CUDA Graphs）**，它允许预先定义一张由异步操作组成的依赖图，随后以极低的开销反复执行。我们将在 2.5.9.2 节（使用流捕获初探 CUDA Graphs）中对 CUDA Graphs 进行入门介绍，并在第 4.1 节（CUDA Graphs）中展开全面深入的讨论。

## 2.5.2. CUDA 流（CUDA Streams）

在最基础的层面上，CUDA 流是一种供程序员表达操作序列的抽象。流的行为类似于一个工作队列（work-queue），程序可以向其中依次添加操作（例如内存拷贝或核函数启动）以按顺序执行。位于某个流队列前端的操作会被执行并出队，从而让下一个排队的操作移动到队首等待调度执行。同一个流内部各操作的执行顺序是严格串行的，严格按照它们入队到该流中的先后顺序执行。

应用程序可以同时使用多个流。在这种情况下，运行时（runtime）会根据 GPU 资源的当前状态，从所有存在待执行任务的流中选择任务加以执行。开发者还可以为流分配优先级（priority），作为提示（hint）来影响运行时的调度决策，但优先级并不保证特定的执行顺序。

在流中执行的 API 函数调用与核函数启动相对于主机线程而言都是异步的。应用程序既可以通过等待某个流中的任务全部清空来与该流同步，也可以在设备级别进行全局同步。

CUDA 提供了一个**默认流（default stream）**：所有未显式指定流的操作和核函数启动，都会被隐式入队到该默认流中。此前未指定流的代码示例实际上都在隐式使用这个默认流。默认流具有若干特定的同步语义，将在“阻塞流、非阻塞流与默认流”一小节中详细讨论。

### 2.5.2.1. 创建与销毁 CUDA 流

可以使用 `cudaStreamCreate()` 函数创建 CUDA 流。该函数会初始化一个流句柄（stream handle），供后续 API 调用用来标识该流：

```c
cudaStream_t stream;        // Stream handle
cudaStreamCreate(&stream);  // Create a new stream

// stream based operations ...

cudaStreamDestroy(stream);  // Destroy the stream
```

如果应用程序调用 `cudaStreamDestroy()` 时，设备仍在流 `stream` 中执行任务，则该流会先完成其队列中的所有任务，随后再被真正销毁。

### 2.5.2.2. 在 CUDA 流中启动核函数

常规的三尖括号语法（triple-chevron syntax）同样可用于将核函数启动到指定的流中，只需将流句柄作为核函数启动配置中的第四个附加参数传入。在下例中，名为 `kernel` 的核函数被启动到类型为 `cudaStream_t`、且假定已预先创建好的流 `stream` 中：

```c
kernel<<<grid, block, shared_mem_size, stream>>>(...);
```

核函数启动是异步的，调用后会立即返回。假定启动成功，该核函数将在流 `stream` 中执行，而应用程序在此期间可以自由地在 CPU 上或 GPU 的其他流中执行其他任务。

### 2.5.2.3. 在 CUDA 流中发起内存传输

要在指定流中发起内存传输，可以使用 `cudaMemcpyAsync()` 函数。它与 `cudaMemcpy()` 类似，但多了一个参数用于指定承担此次传输的流。下面的代码片段在流 `stream` 中将 `size` 字节数据从主机内存指针 `src` 拷贝至设备内存指针 `dst`：

```c
// Copy `size` bytes from `src` to `dst` in stream `stream`
cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream);
```

与其他异步函数调用一样，`cudaMemcpyAsync()` 会立即返回；而 `cudaMemcpy()` 则会阻塞，直到内存传输完成才返回。为了安全地访问传输结果，应用程序必须通过某种同步机制确认该传输操作已经完成。

其他 CUDA 内存传输函数（例如 `cudaMemcpy2D()`）同样提供了对应的异步版本。

<div class="callout" markdown="1">
**注意（Note）**：为了使涉及 CPU 内存的拷贝操作能够真正异步执行，主机端缓冲区必须是**固定内存 / 页锁定内存（pinned and page-locked memory）**。如果向 `cudaMemcpyAsync()` 传入未经页锁定的普通主机内存，调用依然能够正确完成拷贝，但会退化为**同步行为**，无法与其他任务重叠执行，从而抵消异步内存传输带来的性能收益。建议程序使用 `cudaMallocHost()` 来分配用于与 GPU 收发数据的主机缓冲区。
</div>

### 2.5.2.4. 流同步

与单个流同步的最简单方法是等待该流中的任务队列被清空。这可以通过两种方式实现：使用 `cudaStreamSynchronize()` 函数或 `cudaStreamQuery()` 函数。

`cudaStreamSynchronize()` 会阻塞当前主机线程，直到指定流中的所有已入队工作全部完成：

```c
// Wait for the stream to be empty of tasks
cudaStreamSynchronize(stream);

// At this point the stream is done
// and we can access the results of stream operations safely
```

如果不希望阻塞线程，而只想快速探查某个流是否已经清空，则可以使用 `cudaStreamQuery()` 函数：

```c
// Have a peek at the stream
// returns cudaSuccess if the stream is empty
// returns cudaErrorNotReady if the stream is not empty
cudaError_t status = cudaStreamQuery(stream);

switch (status) {
    case cudaSuccess:
        // The stream is empty
        std::cout << "The stream is empty" << std::endl;
        break;
    case cudaErrorNotReady:
        // The stream is not empty
        std::cout << "The stream is not empty" << std::endl;
        break;
    default:
        // An error occurred - we should handle this
        break;
};
```

## 2.5.3. CUDA 事件（CUDA Events）

CUDA 事件是一种向 CUDA 流中插入标记（marker）的机制，其作用类似于示踪粒子，可用于精确追踪流中任务的执行进度。设想我们在同一个流中依次启动了两个核函数。若没有此类追踪事件，我们只能判断整个流是否已经为空；如果第三个操作（无论位于 CPU 端还是另一个流中）只依赖第一个核函数的输出，我们也不得不等到整个流完全清空（即两个核函数都已执行完毕）才能安全地启动它。

借助 CUDA 事件，我们可以实现更细粒度的同步。只需紧跟在第一个核函数之后、第二个核函数之前向流中插入一个事件，就可以让 CPU 线程或另一个流专门等待该事件抵达队首（即完成）。一旦该事件完成，我们便能确知第一个核函数已经结束，从而在第二个核函数尚未开始或尚未结束之前，立即安全地启动依赖任务。通过这种方式使用 CUDA 事件，可以在不同操作与不同流之间构建起一张完整的依赖关系图——这一图模型将直接对应到后续讨论的 CUDA Graphs。

此外，CUDA 事件还会记录时间戳信息，可用于精确测量核函数启动与内存传输的执行耗时。

### 2.5.3.1. 创建与销毁 CUDA 事件

CUDA 事件使用 `cudaEventCreate()` 和 `cudaEventDestroy()` 进行创建与销毁：

```c
cudaEvent_t event;

// Create the event
cudaEventCreate(&event);

// do some work involving the event

// Once the work is done and the event is no longer needed
// we can destroy the event
cudaEventDestroy(event);
```

当事件不再需要时，应用程序有责任调用 `cudaEventDestroy()` 将其销毁以释放资源。

### 2.5.3.2. 将事件插入 CUDA 流

使用 `cudaEventRecord()` 函数可以将 CUDA 事件插入指定流中：

```c
cudaEvent_t event;
cudaStream_t stream;

// Create the event
cudaEventCreate(&event);

// Insert the event into the stream
cudaEventRecord(event, stream);
```

### 2.5.3.3. 使用事件对 CUDA 流中的操作计时

CUDA 事件可用于测量包括核函数在内的各类流操作的执行时间。当事件推进到流队首并完成时，硬件会记录一个时间戳。通过在流中用两个事件将核函数包裹起来，即可获得核函数执行耗时的精确测量值，如下方代码所示：

```c
cudaStream_t stream;
cudaStreamCreate(&stream);

cudaEvent_t start;
cudaEvent_t stop;

// create the events
cudaEventCreate(&start);
cudaEventCreate(&stop);

 // record the start event
cudaEventRecord(start, stream);

// launch the kernel
kernel<<<grid, block, 0, stream>>>(...);

// record the stop event
cudaEventRecord(stop, stream);

// wait for the stream to complete
// both events will have been triggered
cudaStreamSynchronize(stream);

// get the timing
float elapsedTime;
cudaEventElapsedTime(&elapsedTime, start, stop);
std::cout << "Kernel execution time: " << elapsedTime << " ms" << std::endl;

// clean up
cudaEventDestroy(start);
cudaEventDestroy(stop);
cudaStreamDestroy(stream);
```

### 2.5.3.4. 查询 CUDA 事件的状态

与检查流状态类似，CUDA 事件的完成状态同样支持阻塞与非阻塞两种检查方式。

`cudaEventSynchronize()` 会阻塞当前主机线程，直到目标事件完成。在下面的代码中，我们向流中依次提交了第一个核函数、一个事件以及第二个核函数。随后调用 `cudaEventSynchronize()` 等待第一个核函数后的事件完成，从而在原则上可以在 `kernel2` 尚未结束之前就立即启动依赖 `kernel` 输出的 CPU 任务：

```c
cudaEvent_t event;
cudaStream_t stream;

// create the stream
cudaStreamCreate(&stream);

// create the event
cudaEventCreate(&event);

// launch a kernel into the stream
kernel<<<grid, block, 0, stream>>>(...);

// Record the event
cudaEventRecord(event, stream);

// launch a kernel into the stream
kernel2<<<grid, block, 0, stream>>>(...);

// Wait for the event to complete
// Kernel 1 will be  guaranteed to have completed
// and we can launch the dependent task.
cudaEventSynchronize(event);
dependentCPUtask();

// Wait for the stream to be empty
// Kernel 2 is guaranteed to have completed
cudaStreamSynchronize(stream);

// destroy the event
cudaEventDestroy(event);

// destroy the stream
cudaStreamDestroy(stream);
```

若要以非阻塞方式轮询事件是否完成，可以使用 `cudaEventQuery()` 函数。在下例中，我们在 `stream1` 中依次入队 `kernel1`、事件 `event` 与 `kernel2`。其中 `kernel1` 会生成需要拷回主机的数据，同时 CPU 端自身也有计算任务要处理。主循环在分块执行 CPU 计算的过程中周期性地调用 `cudaEventQuery(event)` 探查 `kernel1` 是否已完成；一旦完成，立即向 `stream2` 发起异步的设备到主机（D2H）拷贝。这种模式实现了 CPU 计算、GPU 核函数执行以及设备到主机内存传输的三方重叠：

```c
cudaEvent_t event;
cudaStream_t stream1;
cudaStream_t stream2;

size_t size = LARGE_NUMBER;
float* d_data;
float* h_data;

// Create some data
cudaMalloc(&d_data, size);
cudaMallocHost(&h_data, size);

// create the streams
cudaStreamCreate(&stream1);   // Processing stream
cudaStreamCreate(&stream2);   // Copying stream
bool copyStarted = false;

//  create the event
cudaEventCreate(&event);

// launch kernel1 into the stream
kernel1<<<grid, block, 0, stream1>>>(d_data, size);
// enqueue an event following kernel1
cudaEventRecord(event, stream1);

// launch kernel2 into the stream
kernel2<<<grid, block, 0, stream1>>>();

// while the kernels are running do some work on the CPU
// but check if kernel1 has completed because then we will start
// a device to host copy in stream2
while ( not allCPUWorkDone() || not copyStarted ) {
    doNextChunkOfCPUWork();

    // peek to see if kernel 1 has completed
    // if so enqueue a non-blocking copy into stream2
    if ( not copyStarted ) {
        if( cudaEventQuery(event) == cudaSuccess ) {
            cudaMemcpyAsync(h_data, d_data, size, cudaMemcpyDeviceToHost, stream2);
            copyStarted = true;
        }
    }
}

// wait for both streams to be done
cudaStreamSynchronize(stream1);
cudaStreamSynchronize(stream2);

// destroy the event
cudaEventDestroy(event);

// destroy the streams and free the data
cudaStreamDestroy(stream1);
cudaStreamDestroy(stream2);
cudaFree(d_data);
free(h_data);
```

<div class="callout" markdown="1">
**译注（工程纠偏）**：上方官方示例最后一行写成了 `free(h_data);`，但前面 `h_data` 是通过 `cudaMallocHost(&h_data, size)` 分配的页锁定内存。在实际工程代码中，由 `cudaMallocHost()` 分配的内存**必须**使用 `cudaFreeHost(h_data)` 释放，混用标准库的 `free()` 会导致未定义行为或内存泄漏。
</div>

## 2.5.4. 流中的回调函数

CUDA 提供了一种从流内部触发执行主机端（Host）函数的机制。目前有两个相关 API：`cudaLaunchHostFunc()` 与 `cudaStreamAddCallback()`（原文此处亦写作 `cudaAddCallback()`）。由于 `cudaStreamAddCallback()` 已被列入弃用计划，所有应用程序都应当使用 `cudaLaunchHostFunc()`。

### 使用 `cudaLaunchHostFunc()`

`cudaLaunchHostFunc()` 的函数签名如下：

```c
cudaError_t cudaLaunchHostFunc(cudaStream_t stream, void (*func)(void *), void *data);
```

其中各参数含义如下：

- `stream`：要将回调函数入队的目标流；
- `func`：待执行的主机端回调函数指针；
- `data`：传递给回调函数的数据指针。

主机回调函数本身是一个普通的 C 函数，签名如下：

```c
void hostFunction(void *data);
```

参数 `data` 指向用户自定义的数据结构，供函数内部解析使用。使用此类流回调函数时存在若干重要限制，尤其需要注意：**主机回调函数内部绝对不能调用任何 CUDA API**。

为了与统一内存（Unified Memory）配合使用，CUDA 对流中的主机函数提供了以下四项执行保证：

1. **执行期间流视为空闲**：在主机函数执行期间，其所在的流被视为空闲（idle）状态。因此，该函数始终可以安全地访问绑定（attached）到该流的统一内存。
2. **等效于紧邻前序事件的同步**：主机函数开始执行的效果，等同于对其入队位置之前紧邻记录的一个事件执行同步操作。因此，它也会一并同步在该函数之前已经“汇合（joined）”的其他流。
3. **跨流设备任务不会提前激活流**：在所有位于前序的主机函数与流回调执行完毕之前，向任何流中添加设备端工作都不会使当前流变为活跃（active）状态。因此，只要其他流中新增的设备工作通过事件被排序在该主机函数之后，该函数就可以安全访问全局绑定的（global attached）统一内存。
4. **函数完成本身不激活流**：除上述情形外，主机函数的完成不会导致流变为活跃状态。如果该函数之后没有紧随设备端工作，流将继续保持空闲；在连续多个主机函数或流回调之间若无设备工作间隔，流也会持续保持空闲。利用这一保证，可以通过在流末尾的主机函数中发出信号来实现流同步。

### 2.5.4.1. 使用 `cudaStreamAddCallback()`

<div class="callout" markdown="1">
**注意（Note）**：`cudaStreamAddCallback()` 已计划弃用并最终移除，此处列出仅出于文档完整性以及应对遗留代码阅读需要。所有新旧应用程序都应使用或迁移至 `cudaLaunchHostFunc()`。
</div>

`cudaStreamAddCallback()` 的函数签名如下：

```c
cudaError_t cudaStreamAddCallback(cudaStream_t stream, cudaStreamCallback_t callback, void* userData, unsigned int flags);
```

各参数含义如下：

- `stream`：要插入回调函数的流；
- `callback`：待执行的回调函数；
- `userData`：传递给回调函数的用户数据指针；
- `flags`：为保证未来兼容性，当前必须设为 `0`。

其回调函数的签名与 `cudaLaunchHostFunc()` 略有不同，形式如下：

```c
void callbackFunction(cudaStream_t stream, cudaError_t status, void *userData);
```

回调被调用时会接收以下三个参数：

- `stream`：触发该回调的流句柄；
- `status`：触发回调时该流操作的状态码；
- `userData`：注册时传入的用户数据指针。

特别地，`status` 参数包含了该流当前的错误状态（可能由前序操作设置）。与 `cudaLaunchHostFunc()` 类似，在该主机回调执行完成之前，流不会处于活跃状态也不会继续推进后续任务，且回调函数内部同样禁止调用任何 CUDA 函数。

### 2.5.4.2. 异步错误处理

在 CUDA 流中，任何操作（包括核函数启动和内存传输）都可能产生错误。在运行时，这些错误可能不会立即反馈给调用者，而是在流发生同步时（例如等待事件或调用 `cudaStreamSynchronize()`）才传播回用户代码。有两种方式可以获取流中可能已经发生的错误：

- **`cudaGetLastError()`**：返回并**清除**当前上下文中任意流所遇到的最后一个错误。如果在两次调用之间未发生新错误，紧接着第二次调用 `cudaGetLastError()` 将返回 `cudaSuccess`。
- **`cudaPeekAtLastError()`**：返回当前上下文中的最后一个错误，但**不清除**该错误状态。

这两个函数都返回类型为 `cudaError_t` 的错误码。可以使用 `cudaGetErrorName()` 和 `cudaGetErrorString()` 获取可读的错误名称与详细描述字符串。

以下清单展示了这两个函数的使用示例（Listing 1：`cudaGetLastError()` 与 `cudaPeekAtLastError()` 用法示例）：

```c
// Some work occurs in streams.
cudaStreamSynchronize(stream);

// Look at the last error but do not clear it
cudaError_t err = cudaPeekAtLastError();
if (err != cudaSuccess) {
    printf("Error with name: %s\n", cudaGetErrorName(err));
    printf("Error description: %s\n", cudaGetErrorString(err));
}

// Look at the last error and clear it
cudaError_t err2 = cudaGetLastError();
if (err2 != cudaSuccess) {
    printf("Error with name: %s\n", cudaGetErrorName(err2));
    printf("Error description: %s\n", cudaGetErrorString(err2));
}

if (err2 != err) {
    printf("As expected, cudaPeekAtLastError() did not clear the error\n");
}

// Check again
cudaError_t err3 = cudaGetLastError();
if (err3 == cudaSuccess) {
    printf("As expected, cudaGetLastError() cleared the error\n");
}
```

<div class="callout" markdown="1">
**译注（上游代码勘误）**：上方官方清单第 18 行写作 `if (err2 != err)`，结合打印语句含义可知这是官方文档的一处笔误，逻辑上应为 `if (err2 == err)`（因为 `cudaPeekAtLastError()` 未清除错误，所以随后 `cudaGetLastError()` 读到的 `err2` 应与 `err` 相同）。
</div>

<div class="callout" markdown="1">
**提示（Tip）**：当错误在同步点暴露出来时——尤其是在包含大量操作的流中——通常很难准确定位究竟是流中的哪一个操作触发了错误。调试此类问题的一个实用技巧是设置环境变量 `CUDA_LAUNCH_BLOCKING=1` 后再运行程序。该环境变量会强制在每一次核函数启动后执行同步，从而帮助你精确追踪引发错误的核函数或传输操作。需要注意，同步代价高昂，启用该变量后程序运行速度通常会显著变慢。
</div>

## 2.5.5. CUDA 流的排序语义（CUDA Stream Ordering）

在讨论了流、事件与回调函数这些基础机制之后，必须清晰把握流内异步操作的排序语义（ordering semantics），以便应用程序员以安全、确定的方式推理操作次序。在某些特定性能优化场景下，CUDA 允许放宽严格的流内串行语义，例如：

- **编程式依赖核函数启动（Programmatic Dependent Kernel Launch, PDL）**：通过特定属性与核函数启动机制，允许同一个流中的两个依赖核函数部分重叠执行；
- **异步批量内存拷贝（asynchronous batched memory copy）**：对互不重叠的批量内存传输，运行时可以并发执行各批次拷贝。

除上述显式放宽的特例外，最核心的原则是：**CUDA 流是严格按序执行的流（in-order streams）**。这意味着同一个流中各操作的执行顺序必然与它们入队的顺序一致，排在后面的操作绝不会“蛙跳（leap-frog）”超越前面的操作。内存操作（如拷贝）由运行时全程追踪，保证在后续操作开始前完成，从而确保依赖该数据的后续核函数能够安全访问目标数据。

## 2.5.6. 阻塞流、非阻塞流与默认流

在 CUDA 中，流分为两类：**阻塞流（blocking streams）**与**非阻塞流（non-blocking streams）**。这一命名容易令人误解，因为此处的“阻塞/非阻塞”**仅指该流如何与默认流（default stream）同步**，而不涉及流自身对主机线程的异步性。默认情况下，通过 `cudaStreamCreate()` 创建的流都是阻塞流。若要创建非阻塞流，必须使用 `cudaStreamCreateWithFlags()` 并传入 `cudaStreamNonBlocking` 标志：

```c
cudaStream_t stream;
cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
```

非阻塞流同样使用常规的 `cudaStreamDestroy()` 进行销毁。

### 2.5.6.1. 传统默认流（Legacy Default Stream）

阻塞流与非阻塞流的关键区别在于它们与**默认流**的同步关系。CUDA 提供了一个传统默认流（又称 NULL 流或流 ID 0），当核函数启动未指定流或调用阻塞式 `cudaMemcpy()` 时，操作都会进入该默认流。这个由所有主机线程共享的传统默认流本身是一个阻塞流：每当有操作提交到传统默认流时，它会与所有其他阻塞流发生隐式同步——换言之，默认流中的操作必须等待所有其他阻塞流中的前序任务全部完成后才能开始执行，而其他阻塞流中后续提交的任务也必须等待该默认流操作完成后才能执行。

```c
cudaStream_t stream1, stream2;
cudaStreamCreate(&stream1);
cudaStreamCreate(&stream2);

kernel1<<<grid, block, 0, stream1>>>(...);
kernel2<<<grid, block>>>(...);
kernel3<<<grid, block, 0, stream2>>>(...);

cudaDeviceSynchronize();
```

上述默认流行为意味着：在这段代码中，`kernel2` 必须等待 `kernel1` 执行完毕，`kernel3` 又必须等待 `kernel2` 执行完毕——即便从硬件和数据依赖角度看，这三个核函数原本完全可以并发执行。通过改用非阻塞流可以消除这种隐式同步。在下面这段代码中，我们创建了两个非阻塞流，传统默认流不再与它们同步，因此原则上三个核函数可以并发执行。相应地，此时我们不能对三个核函数的执行顺序做任何假设，而必须执行显式同步（例如这里使用的较重型的 `cudaDeviceSynchronize()`）以确保所有核函数均已完成：

```c
cudaStream_t stream1, stream2;
cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking);
cudaStreamCreateWithFlags(&stream2, cudaStreamNonBlocking);

kernel1<<<grid, block, 0, stream1>>>(...);
kernel2<<<grid, block>>>(...);
kernel3<<<grid, block, 0, stream2>>>(...);

cudaDeviceSynchronize();
```

### 2.5.6.2. 每线程默认流（Per-thread Default Stream）

从 CUDA 7 开始，CUDA 允许每个主机线程拥有各自独立的默认流，而不再共享同一个传统默认流。要启用该模式，只需在编译时传入 `nvcc` 选项 `--default-stream per-thread`，或在包含 CUDA 头文件前定义预处理宏 `CUDA_API_PER_THREAD_DEFAULT_STREAM`。启用每线程默认流后，每个主机线程的默认流相互独立，且不再像传统默认流那样与其他普通流发生隐式同步。在此模式下，上一小节中“传统默认流”的代码示例将表现出与“非阻塞流”示例完全相同的并发行为。

## 2.5.7. 显式同步（Explicit Synchronization）

CUDA 提供了多种显式同步机制用于协调主机与流、以及流与流之间的执行：

- **`cudaDeviceSynchronize()`**：阻塞等待当前设备上所有主机线程、所有流中此前提交的全部命令执行完成。
- **`cudaStreamSynchronize()`**：接受一个流句柄作为参数，阻塞等待该流中此前提交的全部命令完成。它可用于让主机仅与某一个特定流同步，同时允许其他流继续在设备上并发执行。
- **`cudaStreamWaitEvent()`**：接受一个流句柄和一个事件句柄作为参数（事件说明参见 2.5.3 节），使得在调用 `cudaStreamWaitEvent()` 之后添加到该流的所有后续命令都延迟执行，直至指定事件完成。
- **`cudaStreamQuery()`**：提供一种非阻塞方式，供应用程序查询指定流中此前提交的全部命令是否已经完成。

## 2.5.8. 隐式同步（Implicit Synchronization）

如果在来自两个不同流的操作之间，向 NULL 流（传统默认流）提交了任意 CUDA 操作，那么这两个不同流中的操作将无法并发执行——除非这两个流均是带有 `cudaStreamNonBlocking` 标志创建的非阻塞流。

为最大化核函数并发执行的潜力，应用程序应当遵循以下两条准则：

- 优先提交所有彼此独立的操作，然后再提交存在依赖关系的操作；
- 尽可能延迟任何形式的同步操作。

## 2.5.9. 其他高级主题

### 2.5.9.1. 流优先级（Stream Prioritization）

如前所述，开发者可以为 CUDA 流指定优先级。带优先级的流必须使用 `cudaStreamCreateWithPriority()` 函数创建。该函数接收流句柄、标志位以及优先级数值，其通用约定是：**数值越小，优先级越高**。可以通过 `cudaDeviceGetStreamPriorityRange()` 查询当前设备与上下文所支持的优先级范围。流的默认优先级为 `0`。

```c
int minPriority, maxPriority;

// Query the priority range for the device
cudaDeviceGetStreamPriorityRange(&minPriority, &maxPriority);

// Create two streams with different priorities
// cudaStreamDefault indicates the stream should be created with default flags
// in other words they will be blocking streams with respect to the legacy default stream
// One could also use the option `cudaStreamNonBlocking` here to create a non-blocking streams
cudaStream_t stream1, stream2;
cudaStreamCreateWithPriority(&stream1, cudaStreamDefault, minPriority);  // Lowest priority
cudaStreamCreateWithPriority(&stream2, cudaStreamDefault, maxPriority);  // Highest priority
```

需要注意：流优先级仅仅是对运行时的一个**调度提示（hint）**，且通常主要作用于核函数启动，对内存传输操作未必生效。流优先级**不会抢占（preempt）**已经在执行中的工作，也不保证任何严格确定的执行顺序。

### 2.5.9.2. 使用流捕获初探 CUDA Graphs

CUDA 流允许程序按顺序组织一系列核函数或内存拷贝操作；结合多个流以及 `cudaStreamWaitEvent()` 所表达的跨流依赖，应用程序可以构建出一整张有向无环图（Directed Acyclic Graph, DAG）。许多应用在运行过程中需要将同一条操作序列或同一张操作 DAG 反复执行成百上千次。

针对这一场景，CUDA 提供了 **CUDA Graphs** 特性。本节简要介绍 CUDA Graphs 及其一种创建机制——**流捕获（stream capture）**（完整深入的讲解参见第 4.1 节 CUDA Graphs）。捕获或显式构建图能够显著降低主机线程反复调用同一串 API 带来的延迟与 CPU 开销：只需一次性调用 API 定义图中的所有操作，之后即可反复高效地启动这张图。

CUDA Graphs 的工作流程分为三个阶段：

1. **捕获（Capture）**：应用程序在首次执行时捕获图的拓扑结构（也可以通过 CUDA Graph API 手动拼接构建图）。
2. **实例化（Instantiate）**：图捕获完成后一次性执行实例化。该步骤预先完成执行这张图所需的全部运行时数据结构初始化与校验，以使后续启动各组件的速度达到最快。
3. **重复执行（Launch）**：在随后的所有迭代步骤中，按需反复启动已预实例化的图实例。由于全部运行时结构已就绪，执行图操作的 CPU 端发射开销被压缩至最低。

下方代码展示了使用 CUDA Graphs 捕获、实例化并执行一个简单线性图的三个阶段（Listing 2，摘自 CUDA Developer Technical Blog, A. Gray, 2019）：

```c
#define N 500000 // tuned such that kernel takes a few microseconds

// A very lightweight kernel
__global__ void shortKernel(float * out_d, float * in_d){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<N) out_d[idx]=1.23*in_d[idx];
}

bool graphCreated=false;
cudaGraph_t graph;
cudaGraphExec_t instance;

// The graph will be executed NSTEP times
for(int istep=0; istep<NSTEP; istep++){
    if(!graphCreated){
        // Capture the graph
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

        // Launch NKERNEL kernels
        for(int ikrnl=0; ikrnl<NKERNEL; ikrnl++){
            shortKernel<<<blocks, threads, 0, stream>>>(out_d, in_d);
        }

        // End the capture
        cudaStreamEndCapture(stream, &graph);

        // Instantiate the graph
        cudaGraphInstantiate(&instance, graph, NULL, NULL, 0);
        graphCreated=true;
    }

    // Launch the graph
    cudaGraphLaunch(instance, stream);

    // Synchronize the stream
    cudaStreamSynchronize(stream);
}
```

关于 CUDA Graphs 的更多进阶特性（包括图更新、条件节点与设备端图启动），请参阅本指南的 CUDA Graphs 专题章节。

## 2.5.10. 异步执行核心要点总结

本节核心要点归纳如下：

- 异步 API 允许开发者表达任务的并发执行与多类操作的相互重叠，但最终能够达到的实际并发度取决于可用硬件资源与设备计算能力（Compute Capability）。
- CUDA 异步执行的核心抽象包括**流（Streams）**、**事件（Events）**以及**回调函数（Callback Functions）**。
- 同步可以在三个粒度上进行：**事件级**（`cudaEventSynchronize` / `cudaStreamWaitEvent`）、**流级**（`cudaStreamSynchronize` / `cudaStreamQuery`）以及**设备级**（`cudaDeviceSynchronize`）。
- 传统默认流是一个阻塞流，会与所有其他阻塞流发生隐式同步，但不会与使用 `cudaStreamNonBlocking` 创建的非阻塞流同步。
- 可以通过编译选项 `--default-stream per-thread` 或预处理宏 `CUDA_API_PER_THREAD_DEFAULT_STREAM` 启用每线程默认流，从而消除传统默认流的跨流隐式串行化。
- 可以为流设置不同的优先级，但优先级仅作为运行时的调度提示，且通常不对内存传输生效。
- CUDA 还提供了 **CUDA Graphs**、**异步批量内存传输（Batched Memory Transfers）** 以及 **编程式依赖核函数启动（Programmatic Dependent Kernel Launch, PDL）** 等高级机制，用于进一步消除核函数启动与内存传输开销或实现更激进的重叠。
