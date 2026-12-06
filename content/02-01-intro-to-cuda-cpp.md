本章通过展示 CUDA 编程模型在 C++ 中的语言暴露方式，介绍其核心基础概念。

本编程指南以 **CUDA 运行时 API（CUDA Runtime API）** 为核心展开。CUDA Runtime API 是在 C++ 中使用 CUDA 最常用的编程接口，构建于更底层的 **CUDA 驱动 API（CUDA Driver API）** 之上。关于两套接口的差异，请参阅后续「CUDA Runtime API 与 CUDA Driver API」一节；关于混合调用两套 API 的编码规范，请参阅「3.3 CUDA Driver API 底层接口」一章。

本指南假设系统已正确安装 CUDA Toolkit 与 NVIDIA 驱动程序，并配备受支持的 NVIDIA GPU。有关安装所需 CUDA 组件的详细步骤，请参阅 *The CUDA Quickstart Guide*。

## 2.1.1. 使用 NVCC 编译（Compilation with NVCC）

使用 C++ 编写的 GPU 代码通过 NVIDIA CUDA 编译器 **`nvcc`** 进行编译。`nvcc` 是一个编译器驱动（compiler driver），它通过提供简洁且与传统 C++ 编译器一致的命令行选项，在内部按序调度负责不同编译阶段的工具链，从而简化 C++ 与 PTX 代码的编译流程。

本指南给出的 `nvcc` 命令行示例适用于任何安装了 CUDA Toolkit 的 Linux 系统、Windows 命令行（Command Prompt）或 PowerShell，以及安装了 CUDA Toolkit 的 Windows Subsystem for Linux（WSL）。本指南的「2.7 NVCC：NVIDIA CUDA 编译器」一章涵盖 `nvcc` 的常见用法，完整文档请参阅 *nvcc User Manual*。

## 2.1.2. 核函数（Kernels）

如「1.2 CUDA 编程模型」所述，**核函数（kernel）**是指在 GPU 上执行、且可从主机端（host）发起调用的函数。核函数面向大量并行线程同时执行而编写。

### 2.1.2.1. 指定核函数（Specifying Kernels）

核函数代码通过 **`__global__`** 声明修饰符（declaration specifier）指定。它告知编译器该函数需针对 GPU 进行编译，并生成支持从核函数启动（kernel launch）入口调用的代码。核函数启动是指触发核函数开始执行的操作，通常由 CPU 发起。核函数的返回类型必须为 `void`。

```cpp
// Kernel definition
__global__ void vecAdd(float* A, float* B, float* C)
{

}
```

### 2.1.2.2. 启动核函数（Launching Kernels）

并行执行某个核函数的线程总数在核函数启动时指定，称为**执行配置（execution configuration）**。对同一个核函数的不同次调用，可以使用不同的执行配置（例如指定不同的线程块数量或每块线程数）。

从 CPU 代码启动核函数有两种方式：**三重尖括号语法（triple chevron notation）**与 **`cudaLaunchKernelEx`**。本节先介绍最常用的三重尖括号语法；使用 `cudaLaunchKernelEx` 启动核函数的示例与深入解析见「3.1.1 节」。

#### 2.1.2.2.1. 三重尖括号语法（Triple Chevron Notation）

三重尖括号语法是一种用于启动核函数的 CUDA C++ 语言扩展。因其使用三个尖括号字符（即 `<<< >>>`）将核函数启动的执行配置包裹起来而得名。执行配置参数在尖括号内以逗号分隔列表的形式给出，风格与函数参数列表类似。以下示例展示了 `vecAdd` 核函数的启动语法：

```cpp
 __global__ void vecAdd(float* A, float* B, float* C)
 {

 }

int main()
{
    ...
    // Kernel invocation
    vecAdd<<<1, 256>>>(A, B, C);
    ...
}
```

三重尖括号语法的前两个参数依次为**网格维度（grid dimensions）**和**线程块维度（thread block dimensions）**。当使用一维线程块或一维网格时，可直接传入整数指定维度。

<div class="callout" markdown="1">
**【工程补充：完整的四参数执行配置签名】**  
三重尖括号语法的完整形式为 `kernel<<<gridDim, blockDim, dynamicSharedMemBytes, stream>>>(args...)`：
1. `gridDim`（`dim3` 或整型）：网格中线程块的维度与数量；
2. `blockDim`（`dim3` 或整型）：每个线程块中线程的维度与数量；
3. `dynamicSharedMemBytes`（`size_t`，可选，默认 `0`）：除静态分配外，每个线程块额外动态申请的共享内存（Shared Memory）字节数（内核中通过 `extern __shared__` 访问）；
4. `stream`（`cudaStream_t`，可选，默认 `0` 即默认流）：该核函数提交执行的 CUDA 流（CUDA Stream）。
</div>

上述代码启动了 1 个包含 256 个线程的线程块。块内每个线程都将执行完全相同的核函数代码。在下一小节「线程与网格索引内建变量」中，我们将展示每个线程如何利用其在线程块和网格中的索引来区分各自处理的数据元素。

单个线程块可包含的线程数存在硬件上限，因为同一线程块内的所有线程都驻留在同一个**流多处理器（Streaming Multiprocessor, SM）**上，并且必须共享该 SM 的硬件资源。在当前架构的 GPU 上，**每个线程块最多可包含 1024 个线程**。若硬件资源充裕，同一个 SM 上可以同时调度并驻留多个线程块。

核函数启动相对于主机线程是**异步（asynchronous）**的。也就是说，核函数会被提交并配置到 GPU 执行队列中，但主机代码不会等待核函数在 GPU 上执行完毕（甚至不等待它开始执行），而是立即继续向下运行。要确认核函数已完成执行，必须在 GPU 与 CPU 之间采用某种同步机制。最基础的全 GPU 同步方式将在「2.1.4 CPU 与 GPU 同步」中展示；更精细的同步方法将在「2.5 异步执行模型」中讨论。

当使用二维或三维网格或线程块时，应使用 CUDA 提供的 `dim3` 类型作为网格与线程块维度参数。下面的代码片段展示了启动 `MatAdd` 核函数的示例：网格为 $16 \times 16$ 个线程块，每个线程块为 $8 \times 8$ 个线程。

```cpp
int main()
{
    ...
    dim3 grid(16,16);
    dim3 block(8,8);
    MatAdd<<<grid, block>>>(A, B, C);
    ...
}
```

### 2.1.2.3. 线程与网格索引内建变量（Thread and Grid Index Intrinsics）

在核函数代码中，CUDA 提供了一组内建变量（intrinsics），用于读取当前启动的执行配置参数以及线程或线程块的索引：

- `threadIdx`：给出当前线程在其所属线程块内的索引。同一线程块内的每个线程具有互不相同的 `threadIdx`。
- `blockDim`：给出线程块的维度大小，即核函数启动执行配置中指定的块维度。
- `blockIdx`：给出当前线程块在网格内的索引。同一网格内的每个线程块具有互不相同的 `blockIdx`。
- `gridDim`：给出网格的维度大小，即核函数启动执行配置中指定的网格维度。

上述每个内建变量都是一个包含 `.x`、`.y` 和 `.z` 三个成员的三维向量。启动配置中未显式指定的维度默认取值为 `1`。`threadIdx` 与 `blockIdx` 均从 `0` 开始编号：即 `threadIdx.x` 的取值范围为 `[0, blockDim.x - 1]`，`.y` 和 `.z` 分量在各自维度上遵循相同规则。

同理，`blockIdx.x` 的取值范围为 `[0, gridDim.x - 1]`，`.y` 和 `.z` 分量亦然。

借助这些内建变量，每个线程都能准确确定自己应当执行的工作项。回到 `vecAdd` 核函数：该函数接收三个浮点向量指针参数，对 `A` 和 `B` 执行逐元素相加并将结果写入 `C`。我们按“每个线程负责一次标量加法”的方式将其并行化，具体处理哪个元素由该线程的块内索引与网格索引共同决定：

```cpp
__global__ void vecAdd(float* A, float* B, float* C)
{
   // calculate which element this thread is responsible for computing
   int workIndex = threadIdx.x + blockDim.x * blockIdx.x;

   // Perform computation
   C[workIndex] = A[workIndex] + B[workIndex];
}

int main()
{
    ...
    // A, B, and C are vectors of 1024 elements
    vecAdd<<<4, 256>>>(A, B, C);
    ...
}
```

在此例中，我们使用 4 个各含 256 个线程的线程块来计算长度为 1024 的向量加法。在第 0 个线程块中，`blockIdx.x` 为 `0`，因此每个线程的 `workIndex` 即为其 `threadIdx.x`；在第 1 个线程块中，`blockIdx.x` 为 `1`，`blockDim.x * blockIdx.x` 等于 `256`，因此每个线程的 `workIndex` 为 `threadIdx.x + 256`；在第 2 个线程块中，`workIndex` 则为 `threadIdx.x + 512`。

这种 `workIndex` 的线性映射在一维并行计算中极为常见。扩展至二维或三维并行时，通常只需在每个维度上沿用完全相同的索引公式即可。

#### 2.1.2.3.1. 边界检查（Bounds Checking）

上面的示例隐含了一个前提：向量长度恰好是线程块大小（此处为 256）的整数倍。为了让核函数能够安全处理任意长度的向量，我们需要在核函数内增加访存越界检查，并在启动时多启动一个包含部分非活跃线程（inactive threads）的尾块：

```cpp
__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
     // calculate which element this thread is responsible for computing
     int workIndex = threadIdx.x + blockDim.x * blockIdx.x;

     if(workIndex < vectorLength)
     {
         // Perform computation
         C[workIndex] = A[workIndex] + B[workIndex];
     }
}
```

加入上述边界检查后，即使启动的线程总数略大于向量长度，也不会引发数组越界访存。当 `workIndex >= vectorLength` 时，多余的线程直接退出而不执行任何计算。在尾块中启动少量不做实际工作的线程开销极低，但应避免启动整个块内所有线程都无事可做的空线程块。至此，该核函数即可正确处理任意非块大小整数倍的向量长度。

所需启动的线程块数量应为“所需总线程数（此处即 `vectorLength`）除以每块线程数”的**向上取整（ceiling）**结果。常见做法是用单次整数除法表达式实现向上取整：在除法前先加上 `threads - 1`，这样仅当 `vectorLength` 不能被 `threads` 整除时才会多进一位、增加一个线程块：

```cpp
// vectorLength is an integer storing number of elements in the vector
int threads = 256;
int blocks = (vectorLength + threads-1)/threads;
vecAdd<<<blocks, threads>>>(devA, devB, devC, vectorLength);
```

CUDA 核心计算库（CUDA Core Compute Library, CCCL）提供了便捷的工具函数 **`cuda::ceil_div`**，用于执行向上取整除法以计算核函数启动所需的线程块数量。该函数可通过包含头文件 `<cuda/cmath>` 使用：

```cpp
// vectorLength is an integer storing number of elements in the vector
int threads = 256;
int blocks = cuda::ceil_div(vectorLength, threads);
vecAdd<<<blocks, threads>>>(devA, devB, devC, vectorLength);
```

此处选择每块 256 个线程只是经验取值，但在大多数实际场景中，256 往往是一个非常稳健的初始起点。

## 2.1.3. GPU 计算中的内存管理（Memory in GPU Computing）

要运行上述 `vecAdd` 核函数，数组 `A`、`B` 和 `C` 必须位于 GPU 可访问的内存中。实现方式有多种，本节先演示其中两种核心方式，其余高级机制将在后续统一内存相关章节展开。GPU 代码可访问的各类内存空间在「1.2 CUDA 编程模型」中已做初步介绍，并将在后续设备内存空间章节深入剖析。

### 2.1.3.1. 统一内存（Unified Memory）

**统一内存（Unified Memory）**是 CUDA 运行时提供的一项特性，由 NVIDIA 驱动程序自动管理主机与设备之间的数据迁移。开发者可通过调用 `cudaMallocManaged` API 或使用 `__managed__` 变量修饰符来分配统一内存。无论 CPU 还是 GPU 访问该内存区域，NVIDIA 驱动程序都会确保数据对当前访问方处于可访问状态。

下方代码展示了一个完整的 `unifiedMemExample` 函数：它使用统一内存分配 `vecAdd` 核函数所需的输入与输出缓冲区。`cudaMallocManaged` 分配的内存既可被 CPU 访问也可被 GPU 访问，最后通过 `cudaFree` 释放。

```cpp
void unifiedMemExample(int vectorLength)
{
    // Pointers to memory vectors
    float* A = nullptr;
    float* B = nullptr;
    float* C = nullptr;
    float* comparisonResult = (float*)malloc(vectorLength*sizeof(float));

    // Use unified memory to allocate buffers
    cudaMallocManaged(&A, vectorLength*sizeof(float));
    cudaMallocManaged(&B, vectorLength*sizeof(float));
    cudaMallocManaged(&C, vectorLength*sizeof(float));

    // Initialize vectors on the host
    initArray(A, vectorLength);
    initArray(B, vectorLength);

    // Launch the kernel. Unified memory will make sure A, B, and C are
    // accessible to the GPU
    int threads = 256;
    int blocks = cuda::ceil_div(vectorLength, threads);
    vecAdd<<<blocks, threads>>>(A, B, C, vectorLength);
    // Wait for the kernel to complete execution
    cudaDeviceSynchronize();

    // Perform computation serially on CPU for comparison
    serialVecAdd(A, B, comparisonResult, vectorLength);

    // Confirm that CPU and GPU got the same answer
    if(vectorApproximatelyEqual(C, comparisonResult, vectorLength))
    {
        printf("Unified Memory: CPU and GPU answers match\n");
    }
    else
    {
        printf("Unified Memory: Error - CPU and GPU answers do not match\n");
    }

    // Clean Up
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    free(comparisonResult);

}
```

CUDA 支持的所有操作系统与 GPU 均支持统一内存，但其底层实现机制与性能特征会因系统硬件架构而异（详见「4.1 Unified Memory 深度解析」）。在部分 Linux 系统上（例如具备地址转换服务 **ATS** 或异构内存管理 **HMM** 支持的系统），所有系统内存会自动成为统一内存，甚至无需显式使用 `cudaMallocManaged` 或 `__managed__` 修饰符。

### 2.1.3.2. 显式内存管理（Explicit Memory Management）

显式管理不同内存空间中的内存分配与数据迁移，通常能带来更高的应用性能，但代价是代码更加冗长。下面的代码使用 **`cudaMalloc`** 显式在 GPU 显存中分配空间；与上一节的统一内存一样，GPU 显存同样使用 **`cudaFree`** 释放。

```cpp
void explicitMemExample(int vectorLength)
{
    // Pointers for host memory
    float* A = nullptr;
    float* B = nullptr;
    float* C = nullptr;
    float* comparisonResult = (float*)malloc(vectorLength*sizeof(float));
    
    // Pointers for device memory
    float* devA = nullptr;
    float* devB = nullptr;
    float* devC = nullptr;

    //Allocate Host Memory using cudaMallocHost API. This is best practice
    // when buffers will be used for copies between CPU and GPU memory
    cudaMallocHost(&A, vectorLength*sizeof(float));
    cudaMallocHost(&B, vectorLength*sizeof(float));
    cudaMallocHost(&C, vectorLength*sizeof(float));

    // Initialize vectors on the host
    initArray(A, vectorLength);
    initArray(B, vectorLength);

    // start-allocate-and-copy
    // Allocate memory on the GPU
    cudaMalloc(&devA, vectorLength*sizeof(float));
    cudaMalloc(&devB, vectorLength*sizeof(float));
    cudaMalloc(&devC, vectorLength*sizeof(float));

    // Copy data to the GPU
    cudaMemcpy(devA, A, vectorLength*sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(devB, B, vectorLength*sizeof(float), cudaMemcpyDefault);
    cudaMemset(devC, 0, vectorLength*sizeof(float));
    // end-allocate-and-copy

    // Launch the kernel
    int threads = 256;
    int blocks = cuda::ceil_div(vectorLength, threads);
    vecAdd<<<blocks, threads>>>(devA, devB, devC, vectorLength);
    // wait for kernel execution to complete
    cudaDeviceSynchronize();

    // Copy results back to host
    cudaMemcpy(C, devC, vectorLength*sizeof(float), cudaMemcpyDefault);

    // Perform computation serially on CPU for comparison
    serialVecAdd(A, B, comparisonResult, vectorLength);

    // Confirm that CPU and GPU got the same answer
    if(vectorApproximatelyEqual(C, comparisonResult, vectorLength))
    {
        printf("Explicit Memory: CPU and GPU answers match\n");
    }
    else
    {
        printf("Explicit Memory: Error - CPU and GPU answers to not match\n");
    }

    // clean up
    cudaFree(devA);
    cudaFree(devB);
    cudaFree(devC);
    cudaFreeHost(A);
    cudaFreeHost(B);
    cudaFreeHost(C);
    free(comparisonResult);
}
```

**`cudaMemcpy`** API 用于在 CPU 缓冲区与 GPU 缓冲区之间拷贝数据。除目标指针、源指针及拷贝字节数外，`cudaMemcpy` 的最后一个参数为 `cudaMemcpyKind_t` 枚举类型，常见取值包括：

- `cudaMemcpyHostToDevice`：从 CPU 拷贝到 GPU；
- `cudaMemcpyDeviceToHost`：从 GPU 拷贝到 CPU；
- `cudaMemcpyDeviceToDevice`：在同一 GPU 内部或不同 GPU 之间拷贝。

本例中最后一个参数传入了 **`cudaMemcpyDefault`**。该选项指示 CUDA 根据源指针与目标指针所在的虚拟地址空间自动推断本次拷贝的方向类型。

`cudaMemcpy` 是**同步**接口——在数据传输完全结束之前，该函数不会返回。异步内存拷贝接口将在「2.5 异步执行模型（在 CUDA 流中启动内存传输）」中介绍。

此外，上述代码使用 **`cudaMallocHost`** 在 CPU 端分配主机内存（对应使用 **`cudaFreeHost`** 释放）。该接口分配的是**页锁定内存（page-locked / pinned memory）**，能够显著提升主机与设备间的拷贝带宽，同时也是执行异步内存传输的必要前提。通常而言，对于需要与 GPU 往返传输数据的 CPU 缓冲区，采用页锁定内存是推荐的工程实践。不过需要注意的是，在部分系统上锁定过多主机物理内存可能导致操作系统整体性能下降，因此最佳实践是**仅对确实参与 GPU 数据收发的缓冲区进行页锁定**。

### 2.1.3.3. 内存管理与应用程序性能（Memory Management and Application Performance）

如前例所示，显式内存管理的代码更加繁琐，需要程序员手动编排主机与设备之间的每一次拷贝。这既是显式内存管理的劣势，也是其核心优势：程序员对“数据何时在主机与设备间传输、驻留在哪块物理内存中、以及在何处精确分配何种内存”拥有完全控制权，从而能够精细调度数据传输并使其与其他计算任务重叠执行。

而在使用统一内存时，CUDA 也提供了一系列优化提示 API（将在后续「Memory Advise 与 Prefetch」章节详细介绍），允许开发者向负责管理内存的 NVIDIA 驱动提供访问模式提示，从而在使用统一内存的同时获得接近显式内存管理的部分性能收益。

## 2.1.4. 同步 CPU 与 GPU（Synchronizing CPU and GPU）

如「2.1.2.2 启动核函数」所述，核函数启动相对于发起调用的 CPU 线程是异步的。这意味着在核函数尚未完成执行、甚至尚未在 GPU 上启动之前，CPU 线程的控制流就已经继续向下推进了。为了确保主机代码在继续执行之前核函数已经运行完毕，必须引入同步机制。

同步 GPU 与主机线程最简单的方法是调用 **`cudaDeviceSynchronize()`**，它会阻塞当前主机线程，直到此前向该 GPU 提交的所有工作全部执行完毕。在本章的简单示例中，由于 GPU 上只执行单一操作，这种方式完全够用；但在大型应用中，GPU 上可能存在多个并发执行任务的流（Streams），而 `cudaDeviceSynchronize()` 会强制等待**所有流**中的任务全部完成。在这些场景下，推荐使用流同步 API（Stream Synchronization APIs）或 CUDA 事件（CUDA Events），仅针对特定流或特定同步点进行细粒度同步。这些机制将在「2.5 异步执行模型」中深入展开。

## 2.1.5. 完整示例整合（Putting it All Together）

下面两份完整代码清单展示了本章引入的向量加法核函数，以及完整的主机端代码与结果校验辅助函数。这两个程序默认向量长度为 `1024`，并支持通过命令行参数指定自定义向量长度。

### 完整清单 1：统一内存版本（Unified Memory）

```cpp
#include <cuda_runtime_api.h>
#include <memory.h>
#include <cstdlib>
#include <ctime>
#include <stdio.h>
#include <cuda/cmath>

__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
    int workIndex = threadIdx.x + blockIdx.x*blockDim.x;
    if(workIndex < vectorLength)
    {
        C[workIndex] = A[workIndex] + B[workIndex];
    }
}

void initArray(float* A, int length)
{
     std::srand(std::time({}));
    for(int i=0; i<length; i++)
    {
        A[i] = rand() / (float)RAND_MAX;
    }
}

void serialVecAdd(float* A, float* B, float* C,  int length)
{
    for(int i=0; i<length; i++)
    {
        C[i] = A[i] + B[i];
    }
}

bool vectorApproximatelyEqual(float* A, float* B, int length, float epsilon=0.00001)
{
    for(int i=0; i<length; i++)
    {
        if(fabs(A[i] -B[i]) > epsilon)
        {
            printf("Index %d mismatch: %f != %f", i, A[i], B[i]);
            return false;
        }
    }
    return true;
}

//unified-memory-begin
void unifiedMemExample(int vectorLength)
{
    // Pointers to memory vectors
    float* A = nullptr;
    float* B = nullptr;
    float* C = nullptr;
    float* comparisonResult = (float*)malloc(vectorLength*sizeof(float));

    // Use unified memory to allocate buffers
    cudaMallocManaged(&A, vectorLength*sizeof(float));
    cudaMallocManaged(&B, vectorLength*sizeof(float));
    cudaMallocManaged(&C, vectorLength*sizeof(float));

    // Initialize vectors on the host
    initArray(A, vectorLength);
    initArray(B, vectorLength);

    // Launch the kernel. Unified memory will make sure A, B, and C are
    // accessible to the GPU
    int threads = 256;
    int blocks = cuda::ceil_div(vectorLength, threads);
    vecAdd<<<blocks, threads>>>(A, B, C, vectorLength);
    // Wait for the kernel to complete execution
    cudaDeviceSynchronize();

    // Perform computation serially on CPU for comparison
    serialVecAdd(A, B, comparisonResult, vectorLength);

    // Confirm that CPU and GPU got the same answer
    if(vectorApproximatelyEqual(C, comparisonResult, vectorLength))
    {
        printf("Unified Memory: CPU and GPU answers match\n");
    }
    else
    {
        printf("Unified Memory: Error - CPU and GPU answers do not match\n");
    }

    // Clean Up
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    free(comparisonResult);

}
//unified-memory-end

int main(int argc, char** argv)
{
    int vectorLength = 1024;
    if(argc >=2)
    {
        vectorLength = std::atoi(argv[1]);
    }
    unifiedMemExample(vectorLength);		
    return 0;
}
```

### 完整清单 2：显式内存管理版本（Explicit Memory Management）

```cpp
#include <cuda_runtime_api.h>
#include <memory.h>
#include <cstdlib>
#include <ctime>
#include <stdio.h>
#include <cuda/cmath>

__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
    int workIndex = threadIdx.x + blockIdx.x*blockDim.x;
    if(workIndex < vectorLength)
    {
        C[workIndex] = A[workIndex] + B[workIndex];
    }
}

void initArray(float* A, int length)
{
     std::srand(std::time({}));
    for(int i=0; i<length; i++)
    {
        A[i] = rand() / (float)RAND_MAX;
    }
}

void serialVecAdd(float* A, float* B, float* C,  int length)
{
    for(int i=0; i<length; i++)
    {
        C[i] = A[i] + B[i];
    }
}

bool vectorApproximatelyEqual(float* A, float* B, int length, float epsilon=0.00001)
{
    for(int i=0; i<length; i++)
    {
        if(fabs(A[i] -B[i]) > epsilon)
        {
            printf("Index %d mismatch: %f != %f", i, A[i], B[i]);
            return false;
        }
    }
    return true;
}

//explicit-memory-begin
void explicitMemExample(int vectorLength)
{
    // Pointers for host memory
    float* A = nullptr;
    float* B = nullptr;
    float* C = nullptr;
    float* comparisonResult = (float*)malloc(vectorLength*sizeof(float));
    
    // Pointers for device memory
    float* devA = nullptr;
    float* devB = nullptr;
    float* devC = nullptr;

    //Allocate Host Memory using cudaMallocHost API. This is best practice
    // when buffers will be used for copies between CPU and GPU memory
    cudaMallocHost(&A, vectorLength*sizeof(float));
    cudaMallocHost(&B, vectorLength*sizeof(float));
    cudaMallocHost(&C, vectorLength*sizeof(float));

    // Initialize vectors on the host
    initArray(A, vectorLength);
    initArray(B, vectorLength);

    // start-allocate-and-copy
    // Allocate memory on the GPU
    cudaMalloc(&devA, vectorLength*sizeof(float));
    cudaMalloc(&devB, vectorLength*sizeof(float));
    cudaMalloc(&devC, vectorLength*sizeof(float));

    // Copy data to the GPU
    cudaMemcpy(devA, A, vectorLength*sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(devB, B, vectorLength*sizeof(float), cudaMemcpyDefault);
    cudaMemset(devC, 0, vectorLength*sizeof(float));
    // end-allocate-and-copy

    // Launch the kernel
    int threads = 256;
    int blocks = cuda::ceil_div(vectorLength, threads);
    vecAdd<<<blocks, threads>>>(devA, devB, devC, vectorLength);
    // wait for kernel execution to complete
    cudaDeviceSynchronize();

    // Copy results back to host
    cudaMemcpy(C, devC, vectorLength*sizeof(float), cudaMemcpyDefault);

    // Perform computation serially on CPU for comparison
    serialVecAdd(A, B, comparisonResult, vectorLength);

    // Confirm that CPU and GPU got the same answer
    if(vectorApproximatelyEqual(C, comparisonResult, vectorLength))
    {
        printf("Explicit Memory: CPU and GPU answers match\n");
    }
    else
    {
        printf("Explicit Memory: Error - CPU and GPU answers to not match\n");
    }

    // clean up
    cudaFree(devA);
    cudaFree(devB);
    cudaFree(devC);
    cudaFreeHost(A);
    cudaFreeHost(B);
    cudaFreeHost(C);
    free(comparisonResult);
}
//explicit-memory-end

int main(int argc, char** argv)
{
    int vectorLength = 1024;
    if(argc >=2)
    {
        vectorLength = std::atoi(argv[1]);
    }
    explicitMemExample(vectorLength);		
    return 0;
}
```

使用 `nvcc` 编译并运行上述两个示例的命令如下：

```bash
$ nvcc vecAdd_unifiedMemory.cu -o vecAdd_unifiedMemory
$ ./vecAdd_unifiedMemory
Unified Memory: CPU and GPU answers match
$ ./vecAdd_unifiedMemory 4096
Unified Memory: CPU and GPU answers match
```

```bash
$ nvcc vecAdd_explicitMemory.cu -o vecAdd_explicitMemory
$ ./vecAdd_explicitMemory
Explicit Memory: CPU and GPU answers match
$ ./vecAdd_explicitMemory 4096
Explicit Memory: CPU and GPU answers match
```

在上述示例中，所有线程执行的都是相互独立的工作，彼此之间无需协调或同步。然而在实际并行算法中，线程经常需要相互协作与通信才能完成计算任务。同一线程块内的线程可以通过**共享内存（shared memory）**交换数据，并通过同步原语协调内存访问次序。

线程块级最基础的同步机制是 **`__syncthreads()`** 内建函数：它充当一道屏障（barrier），线程块内的所有线程都必须到达此处并相互等待，之后才允许任意线程继续执行后续指令。关于共享内存的具体用法示例，请参阅后续「Shared Memory」章节。

为了实现高效协作，共享内存被设计为紧邻各个处理器核心的低延迟片上存储（类似 L1 缓存），且 `__syncthreads()` 具有极低的硬件同步开销。需要注意的是，**`__syncthreads()` 仅同步单个线程块内的线程**。

跨线程块同步仅在特定机制下受支持：例如，**线程块簇（Thread Block Clusters）**允许同一簇内的线程块进行硬件同步，而 **Cooperative Groups API** 也提供了构建跨块同步域的机制。

通常来说，将同步局限在单个线程块内部能够获得最佳性能。若多个线程块仍需共同更新共享结果，可借助后续章节将介绍的**原子内存函数（atomic memory functions）**实现。此外，「3.2.4 节」将系统介绍 CUDA 的细粒度同步原语，帮助开发者在性能与资源利用率之间取得最优平衡。

## 2.1.6. 运行时初始化（Runtime Initialization）

CUDA 运行时会为系统中的每一台设备创建一个 **CUDA 上下文（CUDA context）**。该上下文即此设备的**主上下文（primary context）**，会在首次调用需要该设备活跃上下文的运行时函数时完成初始化，并由该应用程序中的所有主机线程共享。作为上下文创建过程的一部分，设备代码会在必要时进行即时编译（JIT compilation）并加载到设备显存中；这一切对开发者完全透明。CUDA 运行时创建的主上下文也可从 Driver API 访问，实现两套接口的互操作（详见「3.3 CUDA Driver API 底层接口」）。

自 **CUDA 12.0** 起，调用 **`cudaInitDevice`** 和 **`cudaSetDevice`** 会直接初始化运行时及指定设备关联的主上下文。若在调用这两个函数之前就发起了其他运行时 API 请求，运行时将隐式选择 `device 0` 并按需完成自初始化。这一行为在对运行时函数进行计时分析、以及解读首次调用运行时 API 返回的错误码时尤为关键。在 CUDA 12.0 之前的版本中，`cudaSetDevice` 并不会触发运行时初始化。

调用 **`cudaDeviceReset`** 会销毁当前设备的主上下文。若在主上下文被销毁后再次调用 CUDA 运行时 API，运行时将为该设备重新创建一个新的主上下文。

<div class="callout" markdown="1">
**注意（Note）**  
CUDA 接口依赖全局状态，这些全局状态在主机程序启动阶段初始化，并在主机程序终止阶段销毁。在 `main()` 执行之前（全局静态对象构造期）或 `main()` 返回之后（全局静态对象析构期），以显式或隐式方式调用任何 CUDA 接口都将导致**未定义行为（undefined behavior）**。
</div>

自 CUDA 12.0 起，`cudaSetDevice` 在为当前主机线程切换目标设备后，如果该设备的运行时尚未初始化，就会**立即显式执行初始化**；而旧版 CUDA 会将新设备的运行时初始化延迟到 `cudaSetDevice` 之后的第一次运行时 API 调用。因此，**务必检查 `cudaSetDevice` 的返回值**以捕获潜在的初始化错误。

此外，参考手册中属于**错误处理（error handling）**与**版本管理（version management）**分类的运行时函数**不会**触发 CUDA 运行时初始化。

<div class="callout" markdown="1">
**【工程补充：查询设备属性（Device Properties）】**  
在运行时初始化后，生产代码通常通过 `cudaGetDeviceCount`、`cudaGetDeviceProperties` 或更轻量的 `cudaDeviceGetAttribute` 查询硬件规格（如 `maxThreadsPerBlock`、`maxThreadsDim[3]`、`maxGridSize[3]`、`multiProcessorCount`、`sharedMemPerBlock`、计算能力 `major`/`minor`），从而动态决定合法的执行配置而无需硬编码硬件上限。完整属性表与查询实践见「3.1 高级主机端 CUDA 编程」及本节精学版。
</div>

## 2.1.7. CUDA 中的错误检查（Error Checking in CUDA）

每个 CUDA API 函数都会返回一个枚举类型 **`cudaError_t`** 的状态码。在教学示例代码中，为了篇幅简洁往往省略了错误检查；但在生产级应用中，**始终检查并处理每一个 CUDA API 调用的返回值**是必不可少的工程实践。当调用成功且无错误时，返回值为 **`cudaSuccess`**。许多应用程序会定义如下所示的辅助宏来统一封装检查逻辑：

```cpp
#define CUDA_CHECK(expr_to_check) do {            \
    cudaError_t result  = expr_to_check;          \
    if(result != cudaSuccess)                     \
    {                                             \
        fprintf(stderr,                           \
                "CUDA Runtime Error: %s:%i:%d = %s\n", \
                __FILE__,                         \
                __LINE__,                         \
                result,\
                cudaGetErrorString(result));      \
    }                                             \
} while(0)
```

该宏调用了 **`cudaGetErrorString`** API，可将指定的 `cudaError_t` 枚举值转换为人类可读的错误描述字符串。借助此宏，应用程序可将每个 CUDA 运行时 API 调用包裹在 `CUDA_CHECK(expression)` 中，如下所示：

```cpp
    CUDA_CHECK(cudaMalloc(&devA, vectorLength*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&devB, vectorLength*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&devC, vectorLength*sizeof(float)));
```

若其中任意一次调用检测到错误，该宏便会将错误所在的文件名、行号、错误码及可读信息打印到 `stderr`。这种写法在小型项目中十分常见；在大型工程中，可将其改造为接入统一日志系统或异常/恢复处理机制。

<div class="callout" markdown="1">
**注意（Note）**  
务必牢记：任意一个 CUDA API 调用返回的错误状态，都有可能来源于**此前某次已提交的异步操作**所产生的错误。详见「异步错误处理」小节。
</div>

### 2.1.7.1. 错误状态（Error State）

CUDA 运行时会为**每一个主机线程**独立维护一个 `cudaError_t` 类型的错误状态变量。其默认值为 `cudaSuccess`，每当发生错误时便会被覆写为最新的错误码：

- **`cudaGetLastError()`**：返回当前错误状态，并**将其重置为 `cudaSuccess`**；
- **`cudaPeekAtLastError()`**：返回当前错误状态，但**不重置**该状态。

使用三重尖括号语法启动核函数时，语法本身不返回 `cudaError_t`。因此良好的工程习惯是在核函数启动语句之后**立即检查错误状态**，以捕获本次启动立刻产生的错误，或捕获此前遗留的异步错误。需要特别指出的是：**在核函数启动后立即检查得到 `cudaSuccess`，并不代表该核函数已经执行成功，甚至不代表它已经开始执行**——它仅验证了传递给运行时的启动参数与执行配置本身未触发错误，且在本次启动前错误状态中不存在未处理的先前异步错误。

### 2.1.7.2. 异步错误（Asynchronous Errors）

CUDA 核函数启动及许多运行时 API 都是异步执行的（详见「2.5 异步执行模型」）。由于 CUDA 的错误状态仅在错误发生时被写入或覆写，因此在异步操作执行期间发生的错误，只会在下一次检查错误状态时才被报告出来——无论是通过 `cudaGetLastError`、`cudaPeekAtLastError`，还是通过任何其他返回 `cudaError_t` 的 CUDA API。

当普通 CUDA 运行时 API 返回错误时，**运行时内部的错误状态不会被自动清除**。这意味着某个异步错误（例如核函数执行期间发生非法内存访问）产生的错误码，将会被后续的**每一个** CUDA 运行时 API 持续返回，直到程序显式调用 `cudaGetLastError` 将其清除（注：对于破坏上下文的粘性错误如非法访存，详见精学版剖析）。

```cpp
    vecAdd<<<blocks, threads>>>(devA, devB, devC);
    // check error state after kernel launch
    CUDA_CHECK(cudaGetLastError());
    // wait for kernel execution to complete
    // The CUDA_CHECK will report errors that occurred during execution of the kernel
    CUDA_CHECK(cudaDeviceSynchronize());
    
```

<div class="callout" markdown="1">
**注意（Note）**  
由 `cudaStreamQuery` 和 `cudaEventQuery` 可能返回的 `cudaError_t` 值 **`cudaErrorNotReady`** 并不被视为错误，也不会被 `cudaPeekAtLastError` 或 `cudaGetLastError` 报告。
</div>

### 2.1.7.3. `CUDA_LOG_FILE` 环境变量

定位 CUDA 错误的另一项利器是 **`CUDA_LOG_FILE`** 环境变量。设置该环境变量后，CUDA 驱动会将运行过程中捕获的错误详情写入该环境变量所指定的文件路径。例如，考虑下面这段存在错误的 CUDA 代码，它试图启动一个超过任何架构硬件上限的线程块（4096 线程）：

```cpp
__global__ void k()
{ }

int main()
{
        k<<<8192, 4096>>>(); // Invalid block size
        CUDA_CHECK(cudaGetLastError());
        return 0;
}
```

编译并直接运行该程序，启动后的错误检查宏会按「2.1.7 节」的方式捕获并打印通用错误码：

```bash
$ nvcc errorLogIllustration.cu -o errlog
$ ./errlog
CUDA Runtime Error: /home/cuda/intro-cpp/errorLogIllustration.cu:24:1 = invalid argument
```

而当设置 `CUDA_LOG_FILE` 指向一个文本文件再运行时，该日志文件会记录详尽得多的底层诊断信息：

```bash
$ env CUDA_LOG_FILE=cudaLog.txt ./errlog
CUDA Runtime Error: /home/cuda/intro-cpp/errorLogIllustration.cu:24:1 = invalid argument
$ cat cudaLog.txt
[12:46:23.854][137216133754880][CUDA][E] One or more of block dimensions of (4096,1,1) exceeds corresponding maximum value of (1024,1024,64)
[12:46:23.854][137216133754880][CUDA][E] Returning 1 (CUDA_ERROR_INVALID_VALUE) from cuLaunchKernel
```

若将 `CUDA_LOG_FILE` 设置为 `stdout` 或 `stderr`，日志将分别直接输出到标准输出或标准错误流。借助 `CUDA_LOG_FILE`，即便应用程序代码中没有对 CUDA API 返回值进行妥善检查，开发者也能捕获并定位 CUDA 底层错误。这在调试阶段极其强大，但仅靠环境变量无法让程序在运行时自主处理与恢复错误。为此，CUDA 的**错误日志管理（Error Log Management）**特性还允许向驱动注册回调函数（callback），每当检测到错误时即触发回调，从而实现运行时错误捕获处理，并将 CUDA 错误日志无缝集成到应用现有的日志系统中。

「4.10 错误日志管理」展示了该特性的更多示例。错误日志管理功能与 `CUDA_LOG_FILE` 需要 **NVIDIA Driver r570 及以上版本**支持。

## 2.1.8. 设备函数与主机函数（Device and Host Functions）

- **`__global__`** 修饰符用于标识核函数的入口点，即将在 GPU 上并行执行的函数。核函数通常由主机端启动，但也可以通过**动态并行（dynamic parallelism）**在另一个核函数内部启动。
- **`__device__`** 修饰符指示编译器为 GPU 编译该函数，且该函数仅能从其他 `__device__` 或 `__global__` 函数中调用。
- 一个函数——包括类成员函数、仿函数（functors）以及 Lambda 表达式——可以同时使用 **`__host__`** 和 **`__device__`** 修饰，表示编译器会同时为其生成主机端与设备端两份目标代码（仅带 `__host__` 或不带任何执行空间修饰符的函数默认仅在主机端编译与调用）。

<div class="callout" markdown="1">
**【译者补充示例：`__host__ __device__` 双端函数】**  
（注：官方原文此处提及“as in the example below”但遗漏了代码块，以下补全对应的标准语法示例。）

```cpp
// 同时为 CPU 与 GPU 编译，既可在主机函数调用，也可在 __global__/__device__ 函数调用
__host__ __device__ float clampUnit(float x)
{
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}

// 仅在 GPU 上编译与调用的辅助函数
__device__ float fmaScaled(float a, float b, float c)
{
    return clampUnit(a * b + c);
}
```
</div>

## 2.1.9. 变量修饰符（Variable Specifiers）

CUDA 内存空间修饰符可用于静态变量声明，以控制变量驻留的物理内存空间：

- **`__device__`**：指定变量存储在**全局内存（Global Memory）**中；
- **`__constant__`**：指定变量存储在**常量内存（Constant Memory）**中；
- **`__managed__`**：指定变量作为**统一内存（Unified Memory）**分配；
- **`__shared__`**：指定变量存储在**共享内存（Shared Memory）**中。

在 `__device__` 或 `__global__` 函数内部，未添加任何修饰符声明的局部变量将优先分配到**寄存器（registers）**中；当寄存器不足或发生动态索引等无法入寄存器的情形时，会溢出至**局部内存（local memory）**。在 `__device__` 或 `__global__` 函数外部未添加修饰符声明的任何变量，都将分配在主机**系统内存（system memory）**中。

### 2.1.9.1. 检测设备端编译（Detecting Device Compilation）

当函数同时被 `__host__ __device__` 修饰时，编译器会分别为该函数生成一份 GPU 代码和一份 CPU 代码。在这类双端函数中，有时需要借助预处理器指令区分仅在 GPU 侧生效或仅在 CPU 侧生效的代码路径。最常见的做法是检查 **`__CUDA_ARCH__`** 宏是否已被定义（注：官方原文此处拼写漏掉末尾一个下划线写作 `__CUDA_ARCH_`，实际规范宏名为双下划线 **`__CUDA_ARCH__`**，其值为三位数架构版本号，如 `sm_90` 对应 `900`）。

<div class="callout" markdown="1">
**【译者补充示例：基于 `__CUDA_ARCH__` 的条件编译】**  
（注：官方原文此处同样提及“as illustrated in the example below”但未嵌入代码块，以下补全标准用法。）

```cpp
__host__ __device__ float fastInvSqrt(float x)
{
#ifdef __CUDA_ARCH__
    // 仅在设备端编译阶段生效：调用 GPU 硬件快速倒数平方根内建指令
    return rsqrtf(x);
#else
    // 仅在主机端编译阶段生效：调用标准 C++ 数学库
    return 1.0f / std::sqrt(x);
#endif
}
```
</div>

## 2.1.10. 线程块簇（Thread Block Clusters）

自**计算能力 9.0（Compute Capability 9.0，Hopper 架构）**起，CUDA 编程模型引入了一个可选的新层级——**线程块簇（Thread Block Clusters）**，它由多个线程块组成。正如同一线程块中的所有线程保证被协同调度（co-scheduled）到同一个流多处理器（SM）上一样，同一线程块簇中的所有线程块也保证被协同调度到 GPU 上的同一个 **GPU 处理簇（GPU Processing Cluster, GPC）**中。

与线程块类似，线程块簇同样按一维、二维或三维网格的形式组织，即形成“线程块簇构成的网格”（如下方结构示意图所示）：

![图 5：线程块簇网格结构（Grid of Thread Block Clusters），展示网格、线程块簇（Cluster，驻留于同一 GPC）与线程块（Thread Block，驻留于 SM）的层次关系](/assets/images/grid-of-clusters.png)

单个簇包含的线程块数量可由用户自定义；在 CUDA 中，**最多 8 个线程块**构成的簇尺寸被作为可移植的簇大小上限（portable cluster size）提供支持。请注意，若底层 GPU 硬件或 MIG（Multi-Instance GPU）分区实例过小而不足以容纳 8 个 SM，最大可用簇大小会相应缩减。检测这类更小配置以及支持超过 8 个线程块簇的特定架构配置均与硬件架构相关，可通过 **`cudaOccupancyMaxPotentialClusterSize`** API 在运行时查询。

同一簇内的所有线程块保证在单个 GPC 上**同时驻留并并发执行**，这使得簇内线程块能够借助 Cooperative Groups API 中的 **`cluster.sync()`** 执行硬件支持的跨块同步。簇线程组对象（`cluster_group`）还提供成员函数用于查询簇规模与成员编号：

- `num_threads()` / `num_blocks()`：分别查询簇内的总线程数与总线程块数；
- `dim_threads()` / `dim_blocks()`：分别查询线程或线程块在簇维度上的形状（注：原文提及 rank 查询，实际在 Cooperative Groups 中通过 `block_rank()` / `thread_rank()` 获取线性秩，通过 `dim_blocks()` / `dim_threads()` 获取三维尺寸）。

属于同一簇的线程块还可以访问**分布式共享内存（Distributed Shared Memory）**——即该簇内所有线程块的共享内存共同组成的统一地址空间。簇内任意线程块均可对分布式共享内存中的任意地址执行读、写和原子操作。关于利用分布式共享内存实现直方图统计的完整示例，请参阅后续「Distributed Shared Memory」章节。

<div class="callout" markdown="1">
**注意（Note）**  
为保持向后兼容性，在启用线程块簇启动的核函数中，内建变量 `gridDim` 仍然表示**以线程块为单位的网格维度大小**（而非簇的数量）。线程块在其所属簇内的秩（rank）应通过 Cooperative Groups API 查询。
</div>

### 2.1.10.1. 在三重尖括号语法中启动线程块簇（Launching with Clusters in Triple Chevron Notation）

在核函数中启用线程块簇有两种途径：一是使用编译期核函数属性 **`__cluster_dims__(X, Y, Z)`**，二是使用运行时启动接口 **`cudaLaunchKernelEx`**。下方示例演示了如何通过编译期核函数属性启动线程块簇：簇维度在编译期固定后，核函数仍可使用经典的三重尖括号 `<<< , >>>` 语法启动。需要留意的是，一旦核函数使用了编译期簇维度属性，在启动时便不能动态修改簇大小。

```cpp
// Kernel definition
// Compile time cluster size 2 in X-dimension and 1 in Y and Z dimension
__global__ void __cluster_dims__(2, 1, 1) cluster_kernel(float *input, float* output)
{

}

int main()
{
    float *input, *output;
    // Kernel invocation with compile time cluster size
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks(N / threadsPerBlock.x, N / threadsPerBlock.y);

    // The grid dimension is not affected by cluster launch, and is still enumerated
    // using number of blocks.
    // The grid dimension must be a multiple of cluster size.
    cluster_kernel<<<numBlocks, threadsPerBlock>>>(input, output);
}
```
