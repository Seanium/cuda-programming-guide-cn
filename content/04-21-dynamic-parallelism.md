*CUDA 动态并行*（CUDA Dynamic Parallelism，常缩写为 **CDP**）是 CUDA 编程模型的一项核心特性，它允许正在 GPU 上运行的设备端代码直接创建新的 GPU 计算任务，从而使网格启动配置能够由设备线程在运行时动态决定。

## 4.21.1 简介（Introduction）

### 4.21.1.1 概述（Overview）

CUDA 动态并行（CDP）使运行在 GPU 上的代码能够创建新的 GPU 工作负载，即直接从已在 GPU 上执行的设备端代码中发起额外的核函数启动（Kernel Launch）。由于启动配置决策可以由在设备上执行的线程在运行时动态做出，这一特性能够减少主机（Host）与设备（Device）之间来回传递执行控制权与数据的需求。

核函数可以在运行时动态生成数据依赖型（Data-dependent）的并行任务。在 CUDA 引入 CDP 之前，许多算法和编程模式必须经过改写，以消除递归、不规则循环结构或其他不适合扁平单层并行（Flat, Single-level Parallelism）的程序结构。借助 CUDA 动态并行，这些程序结构能够以更加自然的方式直接表达。

> **注意**：本节记录的是更新版的 CUDA 动态并行（有时称为 **CDP2**），它是 CUDA 12.0 及后续版本的默认实现。在计算能力（Compute Capability，CC）9.0 及更高版本的设备上，CDP2 是唯一可用的 CUDA 动态并行版本。对于计算能力低于 9.0 的设备，开发者仍可通过编译参数 `-DCUDA_FORCE_CDP1_IF_SUPPORTED` 显式选择旧版 CUDA 动态并行（CDP1）。CDP1 的相关文档可参阅旧版《CUDA 编程指南》。CDP1 已计划在未来的 CUDA 版本中移除。

---

## 4.21.2 执行环境（Execution Environment）

CUDA 中的动态并行允许 GPU 线程配置、启动并隐式同步新的网格（Grid）。一个**网格**（Grid）是一次核函数启动的具体实例，包含线程块（Thread Block）的具体形状以及由线程块组成的网格维度。在阅读以下各节时，务必清晰区分*核函数本身*（Kernel Function）与该核函数的*某一次具体调用实例*（即网格 Grid）。

### 4.21.2.1 父网格与子网格（Parent and Child Grids）

负责配置并启动新网格的设备线程属于**父网格**（Parent Grid），而由此次调用创建出来的新网格则称为**子网格**（Child Grid）。

子网格的调用与完成严格遵循**恰当嵌套**（Properly Nested）语义：也就是说，只有当父网格中所有线程创建的全部子网格都执行完毕之后，父网格才被视为执行完成；并且 CUDA 运行时保证父网格与子网格之间存在**隐式同步**（Implicit Synchronization）。

![图 57：父网格与子网格启动嵌套关系示意图，展示了父网格在启动多个子网格后，必须等待所有嵌套子网格全部执行完毕并完成隐式同步，父网格才算真正结束](/assets/images/parent-child-launch-nesting.png)

*图 57：父网格与子网格的启动嵌套（Parent-Child Launch Nesting）*

### 4.21.2.2 CUDA 原语的作用域（Scope of CUDA Primitives）

CUDA 动态并行依赖于 **CUDA 设备运行时**（CUDA Device Runtime），它允许在设备端代码中调用一组在语法上与主机端 CUDA 运行时 API（CUDA Runtime API）相似的受限 API。设备运行时 API 的行为与其主机端对应接口基本类似，但存在若干差异，这些差异汇总在 API 参考章节的对照表中。

无论在主机端还是设备端，CUDA 运行时都提供了用于启动核函数以及借助流（Stream）和事件（Event）追踪启动间依赖关系的 API。在设备端，已启动的核函数以及创建的 CUDA 对象对**发起调用的整个网格内的所有线程均可见**。例如，某一个线程创建的流可以被同一网格内的任何其他线程使用。但是，通过设备端 API 调用创建的流和事件等 CUDA 对象，**仅在创建它们的网格内部有效**。

### 4.21.2.3 流与事件（Streams and Events）

CUDA *流*（Streams）与*事件*（Events）用于控制核函数启动之间的依赖关系：启动到同一个流中的核函数按序执行（In-order），而事件可用于在不同流之间建立依赖关系。在设备端创建的流和事件承担着完全相同的作用。

在网格内部创建的流和事件具有**网格作用域**（Grid Scope），若在创建它们的网格之外使用，则会产生未定义行为（Undefined Behavior）。如前所述，由网格启动的所有工作都会在该网格退出时完成隐式同步；提交到流中的工作同样包含在这一隐式同步范围内，且所有流内及流间依赖都会被正确解析。对已在网格作用域之外被修改过的流执行操作同样属于未定义行为。

在主机端创建的流和事件，在任何核函数中使用都将产生未定义行为；同理，由父网格创建的流和事件，若在子网格中使用也会导致未定义行为。

### 4.21.2.4 执行顺序与并发性（Ordering and Concurrency）

来自设备运行时的核函数启动顺序遵循 CUDA 流排序语义（CUDA Stream Ordering Semantics）。在同一个网格内，提交到同一个流中的所有核函数启动（**即发即忘流** `cudaStreamFireAndForget` 除外）均按提交顺序依次执行。当同一网格中的多个线程向同一个流发起启动时，流内的实际排列顺序取决于网格内线程的调度顺序，开发者可使用 `__syncthreads()` 等同步原语对其进行显式控制。

需要特别注意的是：**具名流**（Named Streams）由网格内的所有线程共享，而**隐式空流**（Implicit *NULL* Stream）仅由**单个线程块内的所有线程共享**。如果同一个线程块内的多个线程向隐式空流发起启动，这些启动将按序执行；但如果来自**不同线程块**的线程向隐式空流发起启动，这些启动则可能会**并发执行**。如果希望同一线程块内多个线程发起的启动能够并发执行，则应当显式创建并使用具名流。

设备运行时并未在 CUDA 执行模型中引入任何新的并发保证。也就是说，设备上的任意数量的不同线程块之间都不保证一定能够并发执行。

这种缺乏并发保证的特性同样适用于父网格与其子网格之间。当父网格启动一个子网格时，只要流依赖得到满足且硬件资源可用，子网格就*可能*开始执行，但在父网格到达隐式同步点之前，**并不保证**子网格一定会开始执行。

并发程度会随设备配置、应用程序工作负载以及运行时调度的不同而变化。因此，依赖不同线程块之间的任何并发性都是不安全的。

---

## 4.21.3 内存一致性与连贯性（Memory Coherence and Consistency）

父网格与子网格共享相同的全局内存（Global Memory）和常量内存（Constant Memory）存储空间，但各自拥有独立的局部内存（Local Memory）和共享内存（Shared Memory）。下表列出了父网格与子网格是否能够通过相同的指针访问各类内存空间。子网格永远无法访问父网格的局部内存或共享内存，父网格也同样无法访问子网格的局部内存或共享内存。

| 内存空间（Memory Space） | 父/子网格能否使用相同指针？（Parent/Child use same pointers?） |
| --- | --- |
| 全局内存（Global Memory） | 是（Yes） |
| 映射内存（Mapped Memory） | 是（Yes） |
| 局部内存（Local Memory） | 否（No） |
| 共享内存（Shared Memory） | 否（No） |
| 纹理内存（Texture Memory） | 是，仅限只读（Yes (read-only)） |

### 4.21.3.1 全局内存（Global Memory）

父网格与子网格对全局内存拥有连贯（Coherent）的访问能力，但在父子之间仅提供**弱一致性**（Weak Consistency）保证。在子网格的整个执行周期中，其内存视图与父线程完全一致的时刻仅有一个：**父线程调用并启动该子网格的瞬间**。

父线程在启动子网格之前执行的所有全局内存操作，对该子网格均可见。随着设备端 `cudaDeviceSynchronize()` 的移除，父网格中已无法访问子网格线程所做的内存修改。在父网格退出之前，访问子网格线程所做修改的唯一途径，是向 `cudaStreamTailLaunch` 流启动一个尾部核函数（Tail Kernel）。

在下面的示例中，执行 `child_launch` 的子网格仅保证能看到在子网格启动之前对 `data` 所做的修改。由于是父网格的 0 号线程（`threadIdx.x == 0`）执行了子网格启动，子网格将与父网格 0 号线程所看到的内存视图保持一致。得益于前面的 `__syncthreads()` 调用，子网格能够保证看到 `data[0]=0`、`data[1]=1`、……、`data[255]=255`（如果没有该 `__syncthreads()` 调用，则仅保证子网格能看到 `data[0]=0`）。由于子网格仅在隐式同步点保证完成返回，子网格线程对内存所做的修改永远无法保证对父网格自身可见。为了访问 `child_launch` 的修改结果，示例向 `cudaStreamTailLaunch` 流启动了一个 `tail_launch` 核函数。

```cpp
__global__ void tail_launch(int *data) {
   data[threadIdx.x] = data[threadIdx.x]+1;
}

__global__ void child_launch(int *data) {
   data[threadIdx.x] = data[threadIdx.x]+1;
}

__global__ void parent_launch(int *data) {
   data[threadIdx.x] = threadIdx.x;

   __syncthreads();

   if (threadIdx.x == 0) {
       child_launch<<< 1, 256 >>>(data);
       tail_launch<<< 1, 256, 0, cudaStreamTailLaunch >>>(data);
   }
}

void host_launch(int *data) {
    parent_launch<<< 1, 256 >>>(data);
}
```

### 4.21.3.2 映射内存（Mapped Memory）

映射系统内存（Mapped System Memory）与全局内存具有完全相同的连贯性与一致性保证，并遵循上述所有语义。核函数不能在设备端自行分配或释放映射内存，但可以使用由主机程序传入的指向映射内存的指针。

### 4.21.3.3 共享内存与局部内存（Shared and Local Memory）

共享内存和局部内存分别私有于单个线程块或单个线程，在父网格与子网格之间既不可见也不连贯。在对象所属作用域之外引用位于共享内存或局部内存中的对象将引发未定义行为，并可能导致运行时错误。

NVIDIA 编译器会尽可能检测是否将指向局部内存或共享内存的指针作为参数传递给核函数启动，并在检测到时发出警告。在运行时，程序员也可以使用 `__isGlobal()` 内建函数（Intrinsic）判断某个指针是否指向全局内存，从而确认其是否可以安全地传递给子网格启动。

调用 `cudaMemcpy*Async()` 或 `cudaMemset*Async()` 时，设备运行时可能会为了保持流语义而在设备端隐式启动新的子核函数。因此，将共享内存或局部内存指针传递给这些异步内存拷贝/填充 API 是非法的，调用将返回错误。

### 4.21.3.4 局部内存（Local Memory）

局部内存是单个正在执行的线程的私有存储空间，在该线程外部不可见。在启动子核函数时，将指向局部内存的指针作为启动参数传递是非法的。在子网格中解引用此类局部内存指针的结果是未定义的。

例如，下面的代码是非法的，如果 `child_launch` 访问了 `x_array`，将会导致未定义行为：

```cpp
int x_array[10];       // Creates x_array in parent's local memory
child_launch<<< 1, 1 >>>(x_array);
```

程序员有时很难察觉某个变量何时会被编译器放置到局部内存中。作为一般准则，凡是准备传递给子核函数的存储空间，都应当显式地从全局内存堆中分配——例如通过 `cudaMalloc()`、`new()`，或者在全局作用域中声明为 `__device__` 变量。示例如下：

```cpp
// Correct - "value" is global storage
__device__ int value;
__device__ void x() {
    value = 5;
    child<<< 1, 1 >>>(&value);
}
```

```cpp
// Invalid - "value" is local storage
__device__ void y() {
    int value = 5;
    child<<< 1, 1 >>>(&value);
}
```

#### 4.21.3.4.1 纹理内存（Texture Memory）

对纹理所映射的底层全局内存区域执行写操作时，相对于纹理读取访问而言是不连贯的（Incoherent）。纹理内存的连贯性仅在**子网格启动时**以及**子网格完成时**强制刷新保证。这意味着：在启动子核函数之前对全局内存进行的写入，会反映在子网格的纹理内存读取中。与前述全局内存类似，子网格对内存的写入永远无法保证反映在父网格的纹理内存读取中。在父网格退出之前，访问子网格线程所做修改的唯一方法是通过向 `cudaStreamTailLaunch` 流启动核函数。父网格与子网格的并发访问可能会导致读到不一致的数据。

---

## 4.21.4 编程接口（Programming Interface）

### 4.21.4.1 基础示例（Basics）

以下示例展示了一个结合动态并行的简单 *Hello World* 程序：

```cpp
#include <stdio.h>

__global__ void childKernel()
{
    printf("Hello ");
}

__global__ void tailKernel()
{
    printf("World!\n");
}

__global__ void parentKernel()
{
    // launch child
    childKernel<<<1,1>>>();
    if (cudaSuccess != cudaGetLastError()) {
        return;
    }

    // launch tail into cudaStreamTailLaunch stream
    // implicitly synchronizes: waits for child to complete
    tailKernel<<<1,1,0,cudaStreamTailLaunch>>>();

}

int main(int argc, char *argv[])
{
    // launch parent
    parentKernel<<<1,1>>>();
    if (cudaSuccess != cudaGetLastError()) {
        return 1;
    }

    // wait for parent to complete
    if (cudaSuccess != cudaDeviceSynchronize()) {
        return 2;
    }

    return 0;
}
```

该程序可以通过以下命令行指令一步完成编译与链接：

```text
$ nvcc -arch=sm_75 -rdc=true hello_world.cu -o hello -lcudadevrt
```

### 4.21.4.2 面向 CDP 的 C++ 语言接口（C++ Language Interface for CDP）

供使用 CUDA C++ 动态并行的核函数所调用的语言接口与 API 统称为 **CUDA 设备运行时**（CUDA Device Runtime）。

在尽可能的情况下，设备运行时保留了主机端 CUDA 运行时 API 的语法和语义，以便于同时在主机端和设备端环境中运行的例程能够轻松实现代码复用。

与 CUDA C++ 中的所有其他代码一样，此处介绍的 API 与代码均是**按单线程执行**（Per-thread）的。这使得每个线程都可以独立地做出动态决策，决定下一步要启动什么核函数或执行什么操作。调用任何设备运行时 API 均**不要求线程块内线程之间进行同步**，这意味着设备运行时 API 函数可以在任意发生控制流分化（Divergent）的核函数代码中安全调用，而不会引发死锁。

#### 4.21.4.2.1 设备端核函数启动（Device-Side Kernel Launch）

设备端可以使用标准的 CUDA `<<< >>>` 语法启动核函数：

```cpp
kernel_name<<< Dg, Db, Ns, S >>>([kernel arguments]);
```

- `Dg`：`dim3` 类型，用于指定网格的维度和大小（线程块数量）。
- `Db`：`dim3` 类型，用于指定每个线程块的维度和大小（每个块内的线程数）。
- `Ns`：`size_t` 类型，用于指定本次调用为每个线程块动态分配的共享内存字节数（位于静态分配共享内存之外）。`Ns` 为可选参数，默认值为 `0`。
- `S`：`cudaStream_t` 类型，用于指定与本次启动关联的流。该流必须是在当前发起调用的同一个网格内分配的。`S` 为可选参数，默认值为空流（`NULL` stream）。

##### 4.21.4.2.1.1 启动的异步性（Launches are Asynchronous）

与主机端启动完全相同，所有设备端核函数启动相对于发起启动的线程而言都是**异步的**（Asynchronous）。也就是说，`<<<>>>` 启动指令会立即返回，发起线程会继续执行后续指令，直到抵达某个隐式启动同步点——例如向 `cudaStreamTailLaunch` 流（尾部启动流，The Tail Launch Stream）提交的核函数处。子网格在启动后的任意时刻都可能开始执行，但在发起线程抵达隐式启动同步点之前，并不保证子网格一定会开始运行。

同样与主机端启动类似，提交到不同流中的工作可以并发运行，但实际并发性并不受保证。任何依赖子核函数之间必然并发执行的程序都不受 CUDA 编程模型支持，并且会产生未定义行为。

##### 4.21.4.2.1.2 启动环境配置（Launch Environment Configuration）

所有全局设备配置项（例如由 `cudaDeviceGetCacheConfig()` 返回的共享内存与 L1 缓存划分配置，以及由 `cudaDeviceGetLimit()` 返回的各类设备限制）都会直接从父网格继承。同样，诸如线程栈大小（Stack Size）之类的设备限制也将保持已配置的值不变。

对于主机端启动的核函数，从主机端设置的单核函数专属配置（Per-kernel Configuration）优先级高于全局配置。当该核函数改为从设备端启动时，这些单核函数专属配置依然生效。设备端不支持重新配置核函数的运行环境。

#### 4.21.4.2.2 事件（Events）

设备端仅支持 CUDA 事件的**跨流同步**（Inter-stream Synchronization）能力。这意味着支持 `cudaStreamWaitEvent()`，但**不支持** `cudaEventSynchronize()`、`cudaEventElapsedTime()` 和 `cudaEventQuery()`。由于不支持 `cudaEventElapsedTime()`，设备端事件必须通过 `cudaEventCreateWithFlags()` 创建，且必须传入 `cudaEventDisableTiming` 标志位。

与流类似，事件对象可以在创建它的网格内被所有线程共享，但仅限于该网格局部有效，不得传递给其他核函数。事件句柄在不同网格之间不保证唯一，因此在非创建网格中使用某个事件句柄会导致未定义行为。

#### 4.21.4.2.3 同步（Synchronization）

如果调用线程需要与其他线程所启动的子网格进行同步，应用程序必须自行执行充分的线程间同步（例如借助 CUDA 事件）。

由于无法从父线程显式同步子网格的工作，因此不存在任何方法能够保证子网格中发生的状态变更对父网格内的线程可见。

#### 4.21.4.2.4 设备管理（Device Management）

核函数只能控制其当前所运行的这一个设备。这意味着设备运行时不支持 `cudaSetDevice()` 等切换设备的 API。在 GPU 上通过 `cudaGetDevice()` 返回的当前活动设备编号与主机系统看到的设备编号完全一致。`cudaDeviceGetAttribute()` 可以查询其他设备的信息，因为该 API 允许将目标设备 ID 作为参数显式传入。注意，设备运行时不提供打包式的 `cudaGetDeviceProperties()` API——各项设备属性必须逐一单独查询。

---

## 4.21.5 编程指南（Programming Guidelines）

### 4.21.5.1 性能（Performance）

#### 4.21.5.1.1 启用动态并行的核函数开销（Dynamic-parallelism-enabled Kernel Overhead）

在控制动态启动时处于活跃状态的系统软件，可能会对当时正在运行的**任何核函数**都引入一定开销，无论该核函数自身是否实际发起了子核函数启动。这种开销源自设备运行时的执行追踪与管理软件，并可能导致整体性能下降。通常而言，只要应用程序链接了设备运行时库（`cudadevrt`），就会产生此类开销。

### 4.21.5.2 实现约束与限制（Implementation Restrictions and Limitations）

动态并行严格保证本文档中描述的所有语义；然而，某些硬件和软件资源属于具体实现相关的受限资源，它们会限制使用设备运行时的程序规模、性能及其他行为特性。

#### 4.21.5.2.1 运行时（Runtime）

##### 4.21.5.2.1.1 内存占用（Memory Footprint）

设备运行时系统软件会为各类管理用途预留显存空间，尤其是用于追踪待处理网格启动（Pending Grid Launches）的预留池。开发者可通过配置选项来缩减这部分预留内存的大小，以换取相应的启动数量上限约束（详见下方的配置选项说明）。

##### 4.21.5.2.1.2 待处理核函数启动（Pending Kernel Launches）

每当一个核函数被启动时，与其关联的所有配置和参数数据都必须一直被追踪，直到该核函数执行完毕。这些数据存放在一个由系统管理的**启动池**（Launch Pool）中。

这个固定大小启动池的容量可以在主机端通过调用 `cudaDeviceSetLimit()` 并指定 `cudaLimitDevRuntimePendingLaunchCount` 来进行配置。

### 4.21.5.3 兼容性与互操作性（Compatibility and Interoperability）

CDP2 是当前默认模式。在计算能力低于 9.0 的设备上，编译函数时可通过添加 `-DCUDA_FORCE_CDP1_IF_SUPPORTED` 选项退出 CDP2 并回退至 CDP1。

| 维度 | 使用 CUDA 12.0 及更新版本编译的函数（默认） | 使用 CUDA 12.0 之前版本编译，或使用 CUDA 12.0 及更新版本并指定 `-DCUDA_FORCE_CDP1_IF_SUPPORTED` 编译的函数 |
| --- | --- | --- |
| **编译阶段（Compilation）** | 如果设备端代码引用了 `cudaDeviceSynchronize`，则产生编译错误。 | 如果代码引用了 `cudaStreamTailLaunch` 或 `cudaStreamFireAndForget`，则产生编译错误。如果设备端代码引用了 `cudaDeviceSynchronize` 且目标架构编译为 `sm_90` 或更新架构，则产生编译错误。 |
| **计算能力 < 9.0** | 使用新接口（CDP2）。 | 使用旧接口（CDP1）。 |
| **计算能力 ≥ 9.0** | 使用新接口（CDP2）。 | 使用新接口（CDP2）。如果函数在设备端代码中引用了 `cudaDeviceSynchronize`，则在加载该函数时会返回 `cudaErrorSymbolNotFound`（当代码针对计算能力低于 9.0 的架构编译，但通过 JIT 在计算能力 9.0 或更高的设备上运行时可能发生此情况）。 |

使用 CDP1 的函数与使用 CDP2 的函数可以在同一个 CUDA 上下文（Context）中同时加载并运行。CDP1 函数能够使用 CDP1 特有功能（例如设备端 `cudaDeviceSynchronize`），而 CDP2 函数能够使用 CDP2 特有功能（例如尾部启动 `cudaStreamTailLaunch` 与即发即忘启动 `cudaStreamFireAndForget`）。

**使用 CDP1 的函数不能启动使用 CDP2 的函数，反之亦然。** 如果某个采用 CDP1 的函数在其调用图（Call Graph）中包含了采用 CDP2 的函数（或相反），在函数加载阶段将返回 `cudaErrorCdpVersionMismatch` 错误。

旧版 CDP1 的具体行为未包含在本文档中。有关 CDP1 的信息，请参阅旧版《CUDA 编程指南》。

---

## 4.21.6 从 PTX 发起设备端启动（Device-side Launch from PTX）

前几节讨论了如何通过 CUDA 设备运行时实现动态并行。动态并行同样可以直接从 **PTX**（Parallel Thread Execution）层面发起。面向以 PTX 为编译目标、并计划在其编程语言中支持动态并行的语言与编译器实现者，本节提供了在 PTX 级别支持核函数启动的底层技术细节。

### 4.21.6.1 核函数启动 API（Kernel Launch APIs）

设备端核函数启动可通过 PTX 层可访问的两个 API 实现：`cudaLaunchDevice()` 和 `cudaGetParameterBuffer()`。`cudaLaunchDevice()` 使用由 `cudaGetParameterBuffer()` 获取并已填充目标核函数实参的参数缓冲区（Parameter Buffer）来启动指定核函数。如果待启动的核函数不接受任何参数，则参数缓冲区可直接传为 `NULL`，无需调用 `cudaGetParameterBuffer()`。

#### 4.21.6.1.1 `cudaLaunchDevice`

在 PTX 级别，使用 `cudaLaunchDevice()` 之前必须按以下形式进行声明（依据地址位宽选择对应的声明形式；此处展示 64 位地址形式）：

```cpp
// PTX-level Declaration of cudaLaunchDevice() when .address_size is 64
.extern .func(.param .b32 func_retval0) cudaLaunchDevice
(
  .param .b64 func,
  .param .b64 parameterBuffer,
  .param .align 4 .b8 gridDimension[12],
  .param .align 4 .b8 blockDimension[12],
  .param .b32 sharedMemSize,
  .param .b64 stream
)
;
```

下方所示的 CUDA C++ 级声明映射到上述 PTX 级声明之一，定义于系统头文件 `cuda_device_runtime_api.h` 中。该函数的具体实现位于 `cudadevrt` 系统库中，使用设备端核函数启动功能的程序必须链接此库。

```cpp
// CUDA-level declaration of cudaLaunchDevice()
extern "C" __device__
cudaError_t cudaLaunchDevice(void *func, void *parameterBuffer,
                             dim3 gridDimension, dim3 blockDimension,
                             unsigned int sharedMemSize,
                             cudaStream_t stream);
```

第一个参数是指向待启动核函数的指针；第二个参数是存放该核函数实际参数的参数缓冲区指针（参数缓冲区的内存布局见下文“参数缓冲区布局”一节）。其余参数指定了本次启动的配置信息，包括网格维度（`gridDimension`）、线程块维度（`blockDimension`）、动态共享内存字节数（`sharedMemSize`）以及关联的 CUDA 流（`stream`）；关于启动配置的详细说明请参阅核函数配置相关章节。

#### 4.21.6.1.2 `cudaGetParameterBuffer`

在 PTX 级别，使用 `cudaGetParameterBuffer()` 之前同样必须依据地址位宽按如下形式进行声明（此处展示 64 位地址形式）：

```cpp
// PTX-level Declaration of cudaGetParameterBuffer() when .address_size is 64
.extern .func(.param .b64 func_retval0) cudaGetParameterBuffer
(
  .param .b64 alignment,
  .param .b64 size
)
;
```

以下 CUDA C++ 级声明映射到上述 PTX 级声明：

```cpp
// CUDA-level Declaration of cudaGetParameterBuffer()
extern "C" __device__
void *cudaGetParameterBuffer(size_t alignment, size_t size);
```

第一个参数指定参数缓冲区的对齐要求（Alignment），第二个参数指定所需的字节大小（Size）。在当前实现中，`cudaGetParameterBuffer()` 返回的参数缓冲区始终保证为 **64 字节对齐**，且对齐要求参数实际上会被忽略。不过，官方仍建议传入正确的对齐要求值——即待放入参数缓冲区的所有参数中的最大对齐要求——以确保代码在未来架构与版本中的可移植性。

### 4.21.6.2 参数缓冲区布局（Parameter Buffer Layout）

参数缓冲区中**禁止对参数进行重排**（Parameter Reordering），并且放入参数缓冲区的每一个参数都必须满足对齐要求。具体而言，每个参数必须放置在参数缓冲区的第 $n$ 个字节处，其中 $n$ 是**大于前一个参数所占最后一个字节偏移量的、当前参数大小的最小整数倍**。参数缓冲区的最大容量为 **4 KB**。

关于 CUDA 编译器所生成 PTX 代码的更详细说明，请参阅《PTX 3.5 规范》（PTX-3.5 Specification）。
