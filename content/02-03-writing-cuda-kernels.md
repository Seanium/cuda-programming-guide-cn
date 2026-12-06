编写 CUDA 核函数（Kernel）在很大程度上与为同一问题编写传统 CPU 代码的方式相同。然而，GPU 具备一些可用于提升性能的独特特性。此外，深入理解 GPU 上线程如何调度、如何访问内存以及指令如何执行，能够帮助开发者编写出充分利用可用计算资源的核函数。

本章进一步介绍在 C++ 和 Python 中使用 SIMT 编程模型编写核函数的相关细节。

## 2.3.1. SIMT 基础

从开发者的视角来看，CUDA 线程（Thread）是并行的基本单元。第 1.2.2.2 节介绍了 GPU 执行的基本 SIMT 模型，SIMT 执行模型章节则提供了关于该模型的更多细节。SIMT 模型允许每个线程维护各自独立的状态与控制流。从功能正确性的角度而言，每个线程都可以执行各自独立的代码路径。然而，在编写核函数代码时，若能尽量减少同一线程束（Warp）内的线程走入分歧（Divergent）代码路径的情况，即可获得显著的性能提升。

## 2.3.2. 线程层次结构

线程被组织为线程块（Thread Block），线程块进一步被组织为网格（Grid）。网格可以是一维、二维或三维的，在核函数内部可通过内置变量 `gridDim` 查询网格尺寸。线程块同样可以是一维、二维或三维的，其尺寸可通过内置变量 `blockDim` 查询。线程块在网格中的索引可通过内置变量 `blockIdx` 获取，而线程在所属线程块内的索引可通过内置变量 `threadIdx` 获取。这些内置变量用于为每个线程计算唯一的全局线程索引，从而使每个线程能够从全局内存中加载或存储特定数据，并按需执行各自的代码路径。

**C++**

- `gridDim.[x|y|z]`：网格分别在 `x`、`y` 和 `z` 维度上的尺寸。这些值对所有线程相同，属于核函数启动时设置的执行配置的一部分。
- `blockDim.[x|y|z]`：线程块分别在 `x`、`y` 和 `z` 维度上的尺寸。这些值对所有线程相同，属于核函数启动时设置的执行配置的一部分。
- `blockIdx.[x|y|z]`：线程块分别在 `x`、`y` 和 `z` 维度上的索引。这些值在不同线程块之间各不相同，用于标识当前正在执行的是哪一个线程块。
- `threadIdx.[x|y|z]`：线程分别在 `x`、`y` 和 `z` 维度上的索引。这些值在线程块内的不同线程之间各不相同，用于标识当前正在执行的是哪一个线程。

**Python**

- `cuda.gridDim.[xyz]`：网格分别在 `x`、`y` 和 `z` 维度上的尺寸。这些值对所有线程相同，属于核函数启动时设置的执行配置的一部分。
- `cuda.blockDim.[xyz]`：线程块分别在 `x`、`y` 和 `z` 维度上的尺寸。这些值对所有线程相同，属于核函数启动时设置的执行配置的一部分。
- `cuda.blockIdx.[xyz]`：线程块分别在 `x`、`y` 和 `z` 维度上的索引。这些值在不同线程块之间各不相同，用于标识当前正在执行的是哪一个线程块。
- `cuda.threadIdx.[xyz]`：线程分别在 `x`、`y` 和 `z` 维度上的索引。这些值在线程块内的不同线程之间各不相同，用于标识当前正在执行的是哪一个线程。

使用多维线程块和多维网格仅是为了编程便利，本身并不会影响性能。线程块内的线程会以可预测的方式线性化（Linearized）：第一个索引 `x` 变化最快，其次是 `y`，最后是 `z`。这意味着在线性化线程索引时，连续的 `threadIdx.x` 值对应连续的线程，`threadIdx.y` 的步幅为 `blockDim.x`，而 `threadIdx.z` 的步幅为 `blockDim.x * blockDim.y`。这一线性化顺序直接影响线程如何被分配到各个 Warp 中（详见硬件多线程章节）。

图 11 展示了一个由二维网格与一维线程块构成的简单示例。

![图 11：由二维网格与线程块组成的 CUDA 线程层次结构示意图](/assets/images/grid-of-thread-blocks.png)

*图 11：线程块网格（Grid of Thread Blocks）*

### 2.3.2.1. 线程块同步

在先前展示的简单示例中，线程块内的线程之间并不需要同步。但当同一线程块内的线程需要协作或访问相同的内存地址（尤其是下文将介绍的共享内存）时，必须进行同步，以避免数据竞争（Race Condition）和内存冒险（Memory Hazard）。

线程块内最基本的同步形式称为 `syncthreads`。

## 2.3.3. GPU 设备内存空间

CUDA 设备提供了多种可供核函数内 CUDA 线程访问的内存空间。表 1 汇总了常见内存类型及其线程作用域、生命周期和物理位置。随后的各小节将对每种内存类型展开详细说明。

| 内存类型 | 作用域（Scope） | 生命周期（Lifetime） | 物理位置（Location） |
| --- | --- | --- | --- |
| 全局内存（Global） | 网格（Grid） | 应用程序（Application） | 设备端（Device） |
| 常量内存（Constant） | 网格（Grid） | 应用程序（Application） | 设备端（Device） |
| 共享内存（Shared） | 线程块（Block） | 核函数（Kernel） | 流式多处理器（SM） |
| 局部内存（Local） | 线程（Thread） | 核函数（Kernel） | 设备端（Device） |
| 寄存器（Register） | 线程（Thread） | 核函数（Kernel） | 流式多处理器（SM） |

*表 1：CUDA 设备常见内存空间特性汇总*

### 2.3.3.1. 全局内存

全局内存（Global Memory，亦称设备内存 / Device Memory）是用于存储可供核函数中所有线程访问的数据的主要内存空间，其角色类似于 CPU 系统中的系统内存（RAM）。运行在 GPU 上的核函数可直接访问全局内存，正如 CPU 代码可直接访问系统内存一样。

全局内存具有持久性（Persistent）。也就是说，在全局内存中进行的内存分配及其存储的数据会一直保留，直到该分配被显式释放或应用程序终止为止；调用 `cudaDeviceReset` 也会释放所有分配。

全局内存通过 `cudaMalloc` 和 `cudaMallocManaged` 等 CUDA API 调用进行分配，可使用 `cudaMemcpy` 等 CUDA Runtime API 将数据从 CPU 内存拷贝到全局内存，并使用 `cudaFree` 释放通过 CUDA API 分配的全局内存。

在核函数启动之前，全局内存由 CUDA API 负责分配与初始化。在核函数执行期间，CUDA 线程可以从全局内存读取数据，并将计算结果写回全局内存。核函数执行完毕后，其写入全局内存的结果可被拷贝回主机端，或供 GPU 上的其他核函数继续使用。

由于全局内存对网格中的所有线程可见，开发者必须注意避免线程间的数据竞争。又因为从主机端启动的 CUDA 核函数返回类型为 `void`，核函数计算出的数值结果返回给主机端的唯一途径，就是将这些结果写入全局内存。

下面展示了一个演示全局内存使用的简单示例——向量加法核函数，其中三个数组 `A`、`B` 和 `C` 均位于全局内存中并由该核函数访问。

**C++**

```cpp
__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
    int workIndex = threadIdx.x + blockIdx.x*blockDim.x;
    if(workIndex < vectorLength)
    {
        C[workIndex] = A[workIndex] + B[workIndex];
    }
}
```

**Python**

```python
@cuda.jit
def vecadd(A, B, C):
    work_index = cuda.grid(1)
    C[work_index] = A[work_index] + B[work_index]
```

### 2.3.3.2. 共享内存

共享内存（Shared Memory）是可供同一线程块内所有线程访问的内存空间。它物理上位于每个 SM 内部，与 L1 缓存共享同一片物理存储资源——统一数据缓存（Unified Data Cache）。共享内存中的数据在整个核函数（该线程块）执行期间持续有效。可以将共享内存视为核函数执行期间由用户显式管理的片上暂存器（Scratchpad）。虽然与全局内存相比其容量较小，但由于位于 SM 片上，共享内存具备远高于全局内存的带宽和远低于全局内存的延迟。

由于共享内存对同一线程块内的所有线程可见，必须小心避免块内线程之间的数据竞争。同一线程块内的线程同步在 C++ 中通过 `__syncthreads()` 实现，在 Python 中则通过 `cuda.syncthreads()` 实现。该函数会阻塞线程块中的所有线程，直到块内所有线程均执行到 `__syncthreads()` 或 `cuda.syncthreads()` 调用处为止。

**C++**

```cpp
// assuming blockDim.x is 128
__global__ void example_syncthreads(int* input_data, int* output_data) 
{
    __shared__ int shared_data[128];
    shared_data[threadIdx.x] = input_data[blockDim.x*blockIdx.x + threadIdx.x];

    // All threads synchronize, guaranteeing all writes to 'shared_data' are ordered 
    // before any thread is unblocked from '__syncthreads()':
    __syncthreads();

    // A single thread safely reads 'shared_data':
    if (threadIdx.x == 0) {
        float sum = 0;
        for (int i = 0; i < blockDim.x; ++i) {
            sum += shared_data[i];
        }
        output_data[blockIdx.x] = sum;
    }
}
```

**Python**

```python
import numpy as np
from numba import cuda
import cupy as cp
```

```python
@cuda.jit
def example_syncthreads(input_data, output_data):
    shared_data = cuda.shared.array(shape=128, dtype=np.int32)
    
    shared_data[cuda.threadIdx.x] = input_data[cuda.blockIdx.x*cuda.blockDim.x + cuda.threadIdx.x]
    cuda.syncthreads()

    if cuda.threadIdx.x == 0:
        sum = 0.0
        for x in shared_data: 
            sum = sum + x
        output_data[cuda.blockIdx.x] = sum
```

共享内存的容量因 GPU 架构而异。由于共享内存和 L1 缓存共用同一物理存储空间，核函数使用共享内存会减少可用的 L1 缓存容量；反之，若核函数不使用任何共享内存，全部物理空间都将分配给 L1 缓存。CUDA Runtime API 提供了 `cudaGetDeviceProperties` 函数，可通过查询设备属性结构体中的 `cudaDeviceProp.sharedMemPerMultiprocessor` 和 `cudaDeviceProp.sharedMemPerBlock` 字段，分别获取单个 SM 和单个线程块可用的共享内存大小。

CUDA Runtime API 还提供了 `cudaFuncSetCacheConfig` 函数，用于向运行时表明偏好将更多物理空间分配给共享内存还是分配给 L1 缓存。该函数仅向运行时传递偏好提示，并不保证一定会被采纳；运行时有权根据可用硬件资源与核函数需求自行决定划分方案。

共享内存既可以静态分配，也可以动态分配。

#### 2.3.3.2.1. 共享内存的静态分配

要静态分配共享内存，程序员必须在核函数内部使用 `__shared__` 说明符（C++）或 `cuda.shared.array()`（Python）声明变量。该数组将分配在共享内存中，并在核函数执行期间持续存在。以此方式声明的共享内存尺寸必须在编译期确定。例如，以下代码片段位于核函数体内部，声明了一个包含 1024 个 `float` 元素的共享内存数组：

**C++**

```cpp
__shared__ float sharedArray[1024];
```

**Python**

```python
from numba import cuda
import numpy as np

shared_array = cuda.shared.array(shape=1024, dtype=np.float32)
```

完成上述声明后，线程块内的所有线程均可访问该共享内存数组。

#### 2.3.3.2.2. 共享内存的动态分配

在 C++ 中动态分配共享内存时，程序员可以在三尖括号核函数启动语法的第三个（可选）参数中指定每个线程块所需的共享内存字节数，形式为 `functionName<<<grid, block, sharedMemoryBytes>>>()`。若未指定该参数，其默认值为 `0`。

在 Python 中，则必须使用 `cuda.core.launch()` 启动核函数。其 `LaunchConfig` 参数接收一个 `cuda.core.LaunchConfig` 对象，其中的 `shmem_size` 字段与 C++ 三尖括号语法中的第三个参数功能相同。

在核函数内部，C++ 程序员使用带空方括号 `[]` 的 `extern __shared__` 说明符声明在核函数启动时动态分配的数组；在 Python 中，则使用与静态分配相同的 `cuda.shared.array` 方法，并将 `shape` 参数设为 `0`。

**C++**

```cpp
extern __shared__ float sharedArray[];
```

**Python**

```python
from numba import cuda
import numpy as np

## setting shape=0 indicates that this array will be dynamically sized by the kernel launch's execution configuration
shared_array = cuda.shared.array(shape=0, type=np.float32)
```

需要注意的一点是：一个核函数只能声明**一个**动态分配的共享内存数组。如果希望使用多个动态分配的共享内存数组，必须先分配一块足够容纳所有目标数组的单一动态共享内存数组，再在核函数内部手动划分。例如在 C++ 中，若想在动态共享内存中实现如下三个数组的效果：

**C++**

```cpp
short array0[128];
float array1[64];
int   array2[256];
```

可以采用如下方式声明并初始化指针：

**C++**

```cpp
extern __shared__ float array[];

short* array0 = (short*)array;
float* array1 = (float*)&array0[128];
int*   array2 =   (int*)&array1[64];
```

务必注意，每个指针都必须满足其所指向数据类型的对齐要求。例如下面这段代码无法正常工作，因为 `array1` 没有按 4 字节对齐（`&array0[127]` 的字节偏移为 $127 \times 2 = 254$ 字节，不能被 4 整除）：

**C++**

```cpp
extern __shared__ float array[];
short* array0 = (short*)array;
float* array1 = (float*)&array0[127];
```

在 Python 中，由于语言本身不支持指针操作，因此无法使用此类指针类型双关（Type Punning）方式进行手动划分。

### 2.3.3.3. 寄存器

寄存器（Registers）位于 SM 片上，具有线程局部作用域（Thread Local Scope）。寄存器的分配与使用由编译器自动管理，用于在核函数执行期间保存线程私有数据。每个 SM 和每个线程块可用的 32 位寄存器数量可通过 GPU 设备属性 `regsPerMultiprocessor` 和 `regsPerBlock` 查询。

编译 C++ 代码时，NVCC 允许开发者通过 `-maxrregcount` 编译选项指定单个核函数所能使用的最大寄存器数。使用该选项限制核函数的寄存器用量，可能会让更多线程块得以在同一 SM 上并发调度，但也可能导致更多的**寄存器溢出（Register Spilling）**。寄存器溢出是指原本保存在片上寄存器中的数值不得不被写出到全局内存（即局部内存空间），随后在需要时再读回，以腾出寄存器供其他变量使用。

### 2.3.3.4. 局部内存

局部内存（Local Memory）与寄存器类似，是受 NVCC 管理的线程局部存储，但局部内存的**物理位置位于全局内存空间中**。“局部（Local）”一词指的是其**逻辑作用域**（仅对单个线程可见），而非其物理位置。局部内存用于在核函数执行期间存放线程私有数据。编译器通常会将以下自动变量放置到局部内存中：

- 编译器无法确定是否仅用编译期常量下标索引的数组；
- 会消耗过多寄存器空间的大型结构体或数组；
- 当核函数所需寄存器超过硬件可用上限时发生的寄存器溢出变量。

由于局部内存驻留在设备内存中，局部内存访问与全局内存访问具有相同的延迟与带宽特性，并同样受限于“合并全局内存访问”一节所述的合并访问要求。不过，局部内存的物理布局经过特殊交错组织，使得连续的 32 位字对应连续的线程 ID。因此，只要同一 Warp 中的所有线程访问相同的相对地址（例如数组变量中的相同下标，或结构体变量中的同一成员），局部内存访问就是完全合并的。

### 2.3.3.5. 常量内存

常量内存（Constant Memory）具有网格作用域，在整个应用程序生命周期内可访问。常量内存位于设备端，对核函数而言是只读的。

在 C++ 中，常量变量或数组需在任何核函数和函数外部使用 `__constant__` 说明符声明。

在 Python 中，则需**在核函数代码内部**调用 `const_array = numba.cuda.const.array_like(ary)`，以创建一个包含主机数组 `ary` 数据的常量内存数组。

声明为常量内存意味着该变量：

- 驻留在常量内存空间中；
- 在每个 GPU 设备上拥有独立的对象实例；
- 对网格中的所有线程可见，且在 C++ 中主机端可通过运行时库函数（`cudaGetSymbolAddress()`、`cudaGetSymbolSize()`、`cudaMemcpyToSymbol()`、`cudaMemcpyFromSymbol()`）对其进行访问。

在 C++ 中，常量内存的生命周期与创建它的 CUDA 上下文（Context）一致；在 Python 中，常量内存的生命周期与声明它的核函数一致。

设备常量内存的总容量可通过设备属性 `totalConstMem` 查询。

常量内存适用于容量较小、且会被每个线程以只读方式访问的数据。与其他内存相比，常量内存容量较小，通常每台设备为 64 KB。

下面给出了声明和使用常量内存的示例代码：

**C++**

```cpp
// In your .cu file
__constant__ float coeffs[4];

__global__ void compute(float *out) {
    int idx = threadIdx.x;
    out[idx] = coeffs[0] * idx + coeffs[1];
}

// In your host code
float h_coeffs[4] = {1.0f, 2.0f, 3.0f, 4.0f};
cudaMemcpyToSymbol(coeffs, h_coeffs, sizeof(h_coeffs));
compute<<<1, 10>>>(device_out);
```

**Python**

```python
from numba import cuda
import numpy as np

host_array = np.zeros(128, dtype=np.float32)
## fill host_array with other data

@cuda.jit
def kernel(args):
    ...

    const_array = cuda.const.array_like(a)

    # this access now goes through constant memory
    a = const_array[cuda.threadIdx.x]
```

### 2.3.3.6. 缓存

GPU 设备具备包含 L2 缓存和 L1 缓存在内的多级缓存层次结构。

L2 缓存位于设备端并由所有 SM 共享，其容量可通过 `cudaGetDeviceProperties` 返回的 `l2CacheSize` 字段查询。

如上文“共享内存”一节所述，L1 缓存物理上位于每个 SM 内部，并与共享内存共用同一片物理存储空间。如果核函数未使用共享内存，整片物理空间都将用作 L1 缓存。

开发者可以通过特定函数对 L2 和 L1 缓存行为进行控制与提示，相关细节可参阅“配置 L1/共享内存配比”、“L2 缓存控制”以及“底层加载与存储函数”章节。

如果未显式提供这些提示，编译器和运行时会自动尽可能高效地利用各级缓存。

### 2.3.3.7. 纹理内存与表面内存

<div class="callout" markdown="1">
**注：** 部分较老的 CUDA 代码可能会使用纹理内存（Texture Memory），因为在早期的 NVIDIA GPU 上这样做在某些场景下能带来性能优势。在当前所有受支持的 GPU 上，这些场景均可直接使用普通的加载（Load）和存储（Store）指令处理，对非纹理数据使用纹理和表面内存指令已不再提供任何性能收益。
</div>

GPU 可能配备用于从图像中加载 3D 渲染纹理数据的专用指令。CUDA 通过纹理对象 API（Texture Object API）和表面对象 API（Surface Object API）向开发者暴露了这些指令及相关机制。

在当前所有受支持的 NVIDIA GPU 上，纹理和表面内存不会为非图形类 CUDA 应用带来性能优势。不过，当需要读取纹理或表面数据进行图形渲染时（例如为以 CUDA 作为着色器语言的 NVIDIA OptiX 编写命中着色器 Hit Shader），这些 API 依然非常有用。

对于仍在维护使用此类 API 处理非纹理加载的存量代码库的开发者，仍可在旧版《CUDA C++ Programming Guide》中查阅这些 API 的详细说明。

### 2.3.3.8. 分布式共享内存

<div class="callout" markdown="1">
**注：** 分布式共享内存（Distributed Shared Memory）是在使用线程块簇（Thread Block Cluster）时可用的特性。线程块簇依赖于 `cooperative_groups` API，目前仅在 C++ 中提供支持。
</div>

计算能力 9.0（Compute Capability 9.0）引入了线程块簇（Thread Block Clusters），并借助协作组（Cooperative Groups）提供支持，使同一簇内的线程能够访问该簇中所有参与线程块的共享内存。这种分区式的共享内存称为**分布式共享内存（Distributed Shared Memory）**，其对应的地址空间称为分布式共享内存地址空间。设备是否支持线程块簇可通过 `cuda::arch_traits` 中的 `cluster_supported` 字段查询。属于同一线程块簇的线程可以在分布式地址空间中执行读、写或原子操作，无论目标地址位于本地线程块还是远程线程块。无论核函数是否使用分布式共享内存，静态或动态共享内存大小的指定依然是以**单个线程块**为单位的；整个分布式共享内存的总容量等于簇内线程块数量乘以每个线程块的共享内存大小。

访问分布式共享内存中的数据要求簇内的所有线程块都处于存活状态。用户可通过 `cluster_group` 类的 `cluster.sync()` 来保证簇内所有线程块均已开始执行。此外，用户还必须确保所有分布式共享内存操作均在任何线程块退出之前完成——例如，若远程线程块正在读取某个线程块的共享内存，程序必须保证远程读取完全结束后，被读取的线程块才能退出。

下面以一个简单的直方图（Histogram）计算为例，说明如何利用线程块簇在 GPU 上进行优化。计算直方图的标准做法是在每个线程块的共享内存中先累加局部直方图，最后再向全局内存执行原子操作汇总。该方法的局限在于单个线程块的共享内存容量有限；一旦直方图的桶（Bin）数量超出单块共享内存容量，开发者就不得不退回直接在全局内存中执行原子累加。借助分布式共享内存，CUDA 提供了一个中间层级：根据直方图桶的数量，直方图可以灵活地在单块共享内存、分布式共享内存或全局内存中计算。

下面的 CUDA 核函数示例展示了如何根据直方图桶的数量在共享内存或分布式共享内存中计算直方图：

**C++**

```cpp
#include <cooperative_groups.h>

// Distributed Shared memory histogram kernel
__global__ void clusterHist_kernel(int *bins, const int nbins, const int bins_per_block, const int *__restrict__ input,
                                    size_t array_size)
{
    extern __shared__ int smem[];
    namespace cg = cooperative_groups;
    int tid = cg::this_grid().thread_rank();

    // Cluster initialization, size and calculating local bin offsets.
    cg::cluster_group cluster = cg::this_cluster();
    unsigned int clusterBlockRank = cluster.block_rank();
    int cluster_size = cluster.dim_blocks().x;

    for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x)
    {
    smem[i] = 0; //Initialize shared memory histogram to zeros
    }

    // cluster synchronization ensures that shared memory is initialized to zero in
    // all thread blocks in the cluster. It also ensures that all thread blocks
    // have started executing and they exist concurrently.
    cluster.sync();

    for (int i = tid; i < array_size; i += blockDim.x * gridDim.x)
    {
    int ldata = input[i];

    //Find the right histogram bin.
    int binid = ldata;
    if (ldata < 0)
        binid = 0;
    else if (ldata >= nbins)
        binid = nbins - 1;

    //Find destination block rank and offset for computing
    //distributed shared memory histogram
    int dst_block_rank = (int)(binid / bins_per_block);
    int dst_offset = binid % bins_per_block;

    //Pointer to target block shared memory
    int *dst_smem = cluster.map_shared_rank(smem, dst_block_rank);

    //Perform atomic update of the histogram bin
    atomicAdd(dst_smem + dst_offset, 1);
    }

    // cluster synchronization is required to ensure all distributed shared
    // memory operations are completed and no thread block exits while
    // other thread blocks are still accessing distributed shared memory
    cluster.sync();

    // Perform global memory histogram, using the local distributed memory histogram
    int *lbins = bins + cluster.block_rank() * bins_per_block;
    for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x)
    {
    atomicAdd(&lbins[i], smem[i]);
    }
}
```

上述核函数可在运行时根据所需的分布式共享内存大小动态指定簇尺寸来启动。如果整个直方图小到足以放入单个线程块的共享内存中，用户只需将簇尺寸设为 `1` 启动即可。下面两段代码展示了如何依据共享内存需求动态启动簇核函数。

第二个示例使用了 CUDA C++ 标准库中的 `cuda::arch_traits`（参阅“查询特性与技术规格”章节）来检查当前架构是否支持线程块簇（`cluster_supported`）以及单块所需的共享内存是否不超过可选上限（`max_shared_memory_per_block_optin`），接着调用 `cudaFuncSetAttribute` 显式申请超过 48 KB 的动态共享内存配额，最后通过 `cudaLaunchKernelEx` 携带簇维度属性启动核函数。

**C++（可扩展启动接口）**

```cpp
// Launch via extensible launch
{
    cudaLaunchConfig_t config = {0};
    config.gridDim = array_size / threads_per_block;
    config.blockDim = threads_per_block;

    // cluster_size depends on the histogram size.
    // ( cluster_size == 1 ) implies no distributed shared memory, just thread block local shared memory
    int cluster_size = 2; // size 2 is an example here
    int nbins_per_block = nbins / cluster_size;

    //dynamic shared memory size is per block.
    //Distributed shared memory size =  cluster_size * nbins_per_block * sizeof(int)
    config.dynamicSmemBytes = nbins_per_block * sizeof(int);

    CUDA_CHECK(::cudaFuncSetAttribute((void *)clusterHist_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, config.dynamicSmemBytes));

    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeClusterDimension;
    attribute[0].val.clusterDim.x = cluster_size;
    attribute[0].val.clusterDim.y = 1;
    attribute[0].val.clusterDim.z = 1;

    config.numAttrs = 1;
    config.attrs = attribute;

    cudaLaunchKernelEx(&config, clusterHist_kernel, bins, nbins, nbins_per_block, input, array_size);
}
```

**CUDA Runtime API 结合 `cuda::arch_traits` 架构特性检查**

```cpp
#include <cuda/devices>
#include <cuda_runtime.h>

// Launch via the CUDA Runtime API after checking architecture traits.
cudaError_t launch_cluster_histogram(int* bins, int nbins, const int* input,
                                    size_t array_size, int threads_per_block)
{
    int device_id;
    cudaError_t status = cudaGetDevice(&device_id);
    if (status != cudaSuccess) {
        return status;
    }
    auto compute_capability = cuda::device_attributes::compute_capability(device_id);
    auto traits             = cuda::arch_traits_for(compute_capability);
    if (!traits.cluster_supported) {
        return cudaErrorNotSupported;
    }
    // cluster_size depends on the histogram size.
    // ( cluster_size == 1 ) implies no distributed shared memory, just thread block
    // local shared memory
    int cluster_size    = 2; // size 2 is an example here
    int nbins_per_block = nbins / cluster_size;

    cudaLaunchConfig_t config = {};
    // The grid dimension is the number of blocks, a multiple of cluster_size.
    config.gridDim  = array_size / threads_per_block;
    config.blockDim = threads_per_block;
    // Dynamic shared memory size is per block.
    config.dynamicSmemBytes = nbins_per_block * sizeof(int);
    if (config.dynamicSmemBytes > traits.max_shared_memory_per_block_optin) {
        return cudaErrorInvalidValue;
    }
    // Explicitly opt in to dynamic shared memory above 48 KB per block.
    status = cudaFuncSetAttribute(clusterHist_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(config.dynamicSmemBytes));
    if (status != cudaSuccess) {
        return status;
    }

    cudaLaunchAttribute attribute = {};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim.x = cluster_size;
    attribute.val.clusterDim.y = 1;
    attribute.val.clusterDim.z = 1;
    config.numAttrs = 1;
    config.attrs = &attribute;

    return cudaLaunchKernelEx(&config, clusterHist_kernel, bins, nbins, nbins_per_block,
                              input, array_size);
}
```

## 2.3.4. 内存性能

合理高效地使用内存是编写高性能 CUDA 核函数的关键。本节介绍在 CUDA 核函数中实现高全局内存吞吐与高共享内存吞吐的通用原则与实例。对大多数核函数而言，全局内存性能都是首要的性能考量因素；而当线程需要处理并非由自身直接加载或生成的数据时，通常会借助共享内存，因此理解共享内存的性能特征同样至关重要。

接下来的各小节将通过逐步优化一个矩阵转置核函数对全局内存与共享内存的访问，来阐明内存访问的核心优化要点。

### 2.3.4.1. 合并全局内存访问

全局内存是以 32 字节内存事务（32-byte Memory Transaction）为单位进行访问的。当某个 CUDA 线程向全局内存请求一个数据字时，其所属的 Warp 会将该 Warp 内所有线程的内存请求**合并（Coalesce）**为满足这些请求所需的最少内存事务数量，具体事务数取决于每个线程访问的字长以及各线程所访问内存地址的分布情况。例如，即使单个线程仅请求一个 4 字节字，Warp 实际向全局内存发起的内存事务总量仍为 32 字节。为了最高效地利用内存子系统，Warp 应当充分利用单次内存事务取回的全部字节。也就是说，如果一个线程向全局内存请求 4 字节数据而单次事务粒度为 32 字节，只要同一 Warp 中的其他线程恰好使用了该 32 字节事务中的其余 4 字节字，就能实现对内存系统的最高效利用。

以一个简单例子说明：若 Warp 内连续的线程请求内存中连续的 4 字节字，整个 Warp 共需 128 字节数据，这 128 字节可通过 4 次 32 字节内存事务一次性取回，内存事务的有效利用率达到 100%。图 12 展示了这种完美合并访问的情形。

![图 12：Warp 内 32 个线程请求连续 4 字节字并合并为 4 个 32 字节内存事务的完美合并访问示意图](/assets/images/perfect_coalescing_32byte_segments.png)

*图 12：合并内存访问（Coalesced Memory Access）*

相反，最极端病态的最坏情形是：连续线程访问的内存元素之间相距 32 字节或更远。此时，Warp 被迫为每个线程单独发起一次 32 字节内存事务，总内存传输流量高达 $32\text{ 字节} \times 32\text{ 线程/Warp} = 1024\text{ 字节}$。然而，Warp 实际使用的有效数据量仅为 128 字节（每个线程 4 字节），因此内存事务利用率骤降至 $128 / 1024 = 12.5\%$，对内存带宽造成了严重浪费。图 13 展示了这种非合并内存访问的情形。

![图 13：Warp 内线程跨步访问导致每个线程触发独立 32 字节事务的非合并访问示意图](/assets/images/no_coalescing_32byte_segments.png)

*图 13：非合并内存访问（Uncoalesced Memory Access）*

实现合并内存访问最直观的方法，就是让连续线程访问内存中的连续元素。例如，对于以一维线程块启动的核函数，前文展示的向量加法核函数即可自动实现合并访问。观察线程访问三个数组的方式可见，连续的线程（由连续的 `workIndex` 值表示）正好访问数组中的连续元素：

**C++**

```cpp
__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
    int workIndex = threadIdx.x + blockIdx.x*blockDim.x;
    if(workIndex < vectorLength)
    {
        C[workIndex] = A[workIndex] + B[workIndex];
    }
}
```

**Python**

```python
## Defines a CUDA kernel to perform C = A + B vector addition
@cuda.jit
def vecadd(A, B, C):
    work_index = cuda.grid(1)
    C[work_index] = A[work_index] + B[work_index]
```

需要指出的是，实现合并内存访问并不强制要求连续线程严格按顺序访问连续地址，这只是最常见的达成方式。只要同一 Warp 中的不同线程以某种线性或置换（Permuted）方式访问相同的 32 字节内存段中的元素，依然能够发生合并访问。换言之，实现合并访问的核心准则是**最大化“实际使用字节数与实际传输字节数之比”**。

另一种等价的理解方式是：考察满足单个 Warp 中一条加载指令所请求的 32 个地址需要多少次全局内存事务。在理论最优情况下，只需 1 次全局内存事务即可满足所有加载请求（例如全 Warp 访问同一 32 字节段）；对于 4 字节元素的完美合并访问，需要 4 次全局内存事务；而在最坏情况下，满足单个 Warp 的一次加载指令可能需要多达 32 次全局内存事务。总体而言，满足单次加载所需的全局内存事务数量越少，性能就越好。

<div class="callout" markdown="1">
**注：** 确保全局内存访问正确合并，是编写高性能 CUDA 核函数最重要的考量因素之一。应用程序必须尽可能高效地利用内存子系统。
</div>

#### 2.3.4.1.1. 使用全局内存的矩阵转置示例

作为一个简单示例，考虑一个异地（Out-of-place）矩阵转置核函数，将 $N \times N$ 的 32 位单精度浮点方阵从矩阵 `a` 转置到矩阵 `c`。该示例使用二维网格，并假设启动尺寸为 $32 \times 32$ 的二维线程块（即 `blockDim.x = 32` 且 `blockDim.y = 32`），因此每个二维线程块负责处理矩阵中的一个 $32 \times 32$ 分块（Tile）。由于每个线程仅操作矩阵中的一个唯一元素，不需要显式线程同步。图 14 展示了该矩阵转置操作，随后给出了核函数源码。

![图 14：基于全局内存的二维分块矩阵转置示意图，展示 32x32 线程块在输入与输出矩阵中的分块映射](/assets/images/global_transpose.png)

*图 14：使用全局内存的矩阵转置。矩阵顶部和左侧的标注为二维线程块索引（亦可视为分块索引），每个小方格代表一个由二维线程块处理的 $32 \times 32$ 矩阵分块，绿色阴影方格标示了某一示例分块在转置前后的位置。*

**C++**

```cpp
/* macro to index a 1D memory array with 2D indices in row-major order */
/* ld is the leading dimension, i.e. the number of columns in the matrix     */

#define INDX( row, col, ld ) ( ( (row) * (ld) ) + (col) )

/* CUDA kernel for matrix transpose */

__global__ void cuda_transpose(int m, float *a, float *c )
{
    int myCol = blockDim.x * blockIdx.x + threadIdx.x;
    int myRow = blockDim.y * blockIdx.y + threadIdx.y;

    if( myRow < m && myCol < m )
    {
        c[INDX( myCol, myRow, m )] = a[INDX( myRow, myCol, m )];
    } /* end if */
    return;
} /* end cuda_transpose */
```

**Python**

```python
import numpy as np
from numba import cuda
import cupy as cp

## Matrix transpose kernel, one thread per matrix element launched with 
## 2D thread block on 2D grid to match matrix size
@cuda.jit
def transpose(a, c):
    col = cuda.blockDim.x * cuda.blockIdx.x + cuda.threadIdx.x
    row = cuda.blockDim.y * cuda.blockIdx.y + cuda.threadIdx.y
    c[(col,row)] = a[(row,col)]
```

要判断该核函数是否实现了合并内存访问，需要检查连续的线程是否访问连续的内存元素。在二维线程块中，`x` 索引变化最快，因此连续的 `threadIdx.x` 值应当对应访问连续的内存地址。可以看到 `threadIdx.x` 出现在 `myCol` 中：当 `myCol` 作为 `INDX` 宏的第二个参数时，连续线程读取的是 `a` 中的连续元素，因此对 `a` 的读取是完美合并的。

然而，对 `c` 的写入则是**非合并**的：因为连续的 `threadIdx.x` 值（同样体现在 `myCol` 中）写入 `c` 的元素彼此相隔 `ld`（Leading Dimension，主维度）个元素——此时 `myCol` 位于 `INDX` 宏的第一个参数位置，每递增 1，内存地址就跳变 `ld` 个元素。只要 `ld` 大于 32（即矩阵尺寸大于 32 时），这便退化为图 13 所示的最坏病态情形。

为了消除此类非合并写入，可以引入共享内存，下一节将详细阐述这一技术。

### 2.3.4.2. 共享内存访问模式

共享内存由 32 个独立的存储体（Bank）构成，其组织方式使得连续的 32 位字（4 字节）依次映射到连续的存储体中。每个 Bank 的带宽为每个时钟周期 32 位。

当同一 Warp 中的多个线程试图访问**同一 Bank 中的不同元素**时，就会发生**存储体冲突（Bank Conflict）**。此时，对该 Bank 的数据访问将被串行化（Serialized），直至所有请求该 Bank 的线程都获取到所需数据为止。这种访问串行化会导致明显的性能惩罚。

存在两种不触发存储体冲突的例外情形——即当同一 Warp 中的多个线程访问（读或写）**同一个共享内存地址**时：

- 对于读访问，该 32 位字会通过**广播（Broadcast）**机制同时分发给所有请求它的线程；
- 对于写访问，每个共享内存地址只会被其中一个线程写入（具体由哪个线程胜出写入是未定义的）。

图 15 展示了几种跨步（Strided）访问的示例，图中 Bank 内的红色方框表示共享内存中的唯一位置。

![图 15：32 位存储体模式下跨步访问共享内存的示例（步长 1 无冲突、步长 2 为 2 路冲突、步长 3 无冲突）](/assets/images/examples-of-strided-shared-memory-accesses.png)

*图 15：32 位存储体模式下的跨步共享内存访问。左：步长为 1 个 32 位字的线性寻址（无存储体冲突）；中：步长为 2 个 32 位字的线性寻址（2 路存储体冲突）；右：步长为 3 个 32 位字的线性寻址（无存储体冲突）。*

图 16 展示了涉及广播机制的不规则内存读访问示例。Bank 内的红色方框同样表示共享内存中的唯一位置；若有多条箭头指向同一位置，数据将广播给所有请求它的线程。

![图 16：不规则共享内存访问示例（随机置换无冲突、多播同一字无冲突、全广播无冲突）](/assets/images/examples-of-irregular-shared-memory-accesses.png)

*图 16：不规则共享内存访问。左：通过随机置换实现的无冲突访问；中：由于线程 3、4、6、7、9 访问的是 Bank 5 中的同一个字，因此无冲突；右：无冲突广播访问（线程访问同一 Bank 中的同一个字）。*

<div class="callout" markdown="1">
**注：** 避免存储体冲突是编写使用共享内存的高性能 CUDA 核函数时的一项重要性能考量。
</div>

#### 2.3.4.2.1. 使用共享内存的矩阵转置示例

在前一小节“使用全局内存的矩阵转置示例”中，尽管实现了功能正确的矩阵转置，但由于对矩阵 `c` 的写入未能正确合并，未能高效利用全局内存。在本示例中，我们将把共享内存当作用户显式管理的片上缓存，用于中转全局内存的加载与存储，从而使全局内存的读与写**双方均实现合并访问**。

**C++**

```cpp
#define THREADS_PER_BLOCK_X 32
#define THREADS_PER_BLOCK_Y 32

/* macro to index a 1D memory array with 2D indices in column-major order */
/* ld is the leading dimension, i.e. the number of rows in the matrix     */

#define INDX( row, col, ld ) ( ( (col) * (ld) ) + (row) )

/* CUDA kernel for shared memory matrix transpose */
__global__ void smem_transpose(int m,
                                    float *a,
                                    float *c )
{

    /* declare a statically allocated shared memory array */

    __shared__ float smemArray[THREADS_PER_BLOCK_X][THREADS_PER_BLOCK_Y];

    /* determine my row and column indices for the error checking code */

    const int myRow = blockDim.x * blockIdx.x + threadIdx.x;
    const int myCol = blockDim.y * blockIdx.y + threadIdx.y;

    /* determine my row tile and column tile index */

    const int tileX = blockDim.x * blockIdx.x;
    const int tileY = blockDim.y * blockIdx.y;

    if( myRow < m && myCol < m )
    {
        /* read from global memory into shared memory array */
        smemArray[threadIdx.x][threadIdx.y] = a[INDX( tileX + threadIdx.x, tileY + threadIdx.y, m )];
    } /* end if */

    /* synchronize the threads in the thread block */
    __syncthreads();

    if( myRow < m && myCol < m )
    {
        /* write the result from shared memory to global memory */
        c[INDX( tileY + threadIdx.x, tileX + threadIdx.y, m )] = smemArray[threadIdx.y][threadIdx.x];
    } /* end if */
    return;

} 
```

**Python**

```python
import numpy as np
from numba import cuda
import cupy as cp

## Matrix transpose kernel, one thread per matrix element launched with 
## 2D thread block on 2D grid to match matrix size
## Stages input to shared memory
@cuda.jit
def smem_transpose(a, c):
    smemArray = cuda.shared.array(shape=(32, 32), dtype=np.float32)

    tile_col = cuda.blockDim.x * cuda.blockIdx.x
    tile_row = cuda.blockDim.y * cuda.blockIdx.y

    smemArray[(cuda.threadIdx.x, cuda.threadIdx.y)] = a[(tile_row + cuda.threadIdx.y, tile_col + cuda.threadIdx.x)]

    cuda.syncthreads()
    
    c[(tile_col + cuda.threadIdx.y, tile_row + cuda.threadIdx.x)] = smemArray[(cuda.threadIdx.y, cuda.threadIdx.x)]
```

本示例阐明的核心性能优化原则，是确保访问全局内存时所有读写操作都能正确合并。在拷贝开始之前，每个线程先根据所属线程块的索引计算其 `tileRow` 和 `tileCol` 索引，它们对应当前线程块所负责处理的特定分块坐标。同一线程块中的所有线程拥有相同的 `tileRow` 和 `tileCol` 值，可将其视为该线程块操作分块的起始坐标。

随后，每个线程块执行如下语句，将矩阵的一个 $32 \times 32$ 分块从全局内存拷贝到共享内存中。由于一个 Warp 包含 32 个线程，该拷贝操作由 32 个 Warp 共同执行，且各 Warp 之间的执行顺序没有保证：

**C++**

```cpp
smemArray[threadIdx.x][threadIdx.y] = a[INDX( tileRow + threadIdx.y, tileCol + threadIdx.x, m )];
```

**Python**

```python
smemArray[(cuda.threadIdx.x, cuda.threadIdx.y)] = a[(tile_row + cuda.threadIdx.y, tile_col + cuda.threadIdx.x)]
```

注意，由于 `threadIdx.x` 出现在（行主序）`INDX` 宏的第二个参数位置，连续线程访问的是内存中连续的元素，因此对 `a` 的读取是完美合并的。在 Python 中，将 `cuda.threadIdx.x` 置于索引元组的最后一个维度具有完全相同的效果：对 `a` 的访问完美合并。

核函数的下一步是调用 `__syncthreads()` / `cuda.syncthreads()`。这保证了线程块中的所有线程在继续往下执行之前都已完成先前的代码，即确保将 `a` 写入共享内存的操作全部完成后再进入下一步。这一点至关重要，因为下一步线程需要从共享内存中读取数据；若缺少 `__syncthreads()` / `cuda.syncthreads()`，在部分 Warp 提前开始读取共享内存数组时，无法保证块内所有 Warp 都已完成将 `a` 加载进共享内存的操作。只要某个线程要处理或写回并非由它自己加载的数据，就必须使用同步来确保目标元素的加载已经完成。

执行到此处时，每个线程块的共享内存数组中已存放了一个与原矩阵排列一致的 $32 \times 32$ 分块。为了在分块内部正确完成转置，读取 `smemArray` 时需要交换 `threadIdx.x` 和 `threadIdx.y`；为了将整个分块写入矩阵 `c` 中的正确位置，写回 `c` 时也需要交换 `tileRow` 和 `tileCol`。同时，为了确保写回 `c` 的操作实现合并访问，依然将 `threadIdx.x` 放在 `INDX` 宏的第二个参数位置（Python 中则置于索引元组的最后一个维度），如下所示：

**C++**

```cpp
c[INDX( tileCol + threadIdx.y, tileRow + threadIdx.x, m )] = smemArray[threadIdx.y][threadIdx.x];
```

**Python**

```python
c[(tile_col + cuda.threadIdx.y, tile_row + cuda.threadIdx.x)] = smemArray[(cuda.threadIdx.y, cuda.threadIdx.x)]
```

该核函数演示了共享内存的两种典型用途：

- 将共享内存作为全局内存数据的中转暂存区，确保全局内存的读与写都能正确合并；
- 允许同一线程块内的不同线程彼此共享和交换数据。

#### 2.3.4.2.2. 共享内存存储体冲突

第 2.3.4.2 节介绍了共享内存的 Bank 结构。在上一节的共享内存矩阵转置示例中，虽然已经实现了全局内存读写的完美合并，但尚未考察是否存在共享内存存储体冲突。考虑如下二维共享内存数组声明：

**C++**

```cpp
__shared__ float smemArray[32][32];
```

**Python**

```python
from numba import cuda
import numpy as np

smemArray = cuda.shared.array(shape=(32,32), dtype=np.float32)
```

假设核函数以 $32 \times 32$ 的二维线程块启动。由于每个 Warp 包含 32 个线程，同一 Warp 内的所有线程都具有相同的 `threadIdx.y` 值，而 `threadIdx.x` 取值范围为 $0 \le \text{threadIdx.x} < 32$。

图 17 左图展示了 Warp 内线程按**列**访问 `smemArray` 的情形：Warp 0 访问内存位置 `smemArray[0][0]` 至 `smemArray[31][0]`（Python 中为 `smemArray[(0,0)]` 至 `smemArray[(31,0)]`）。无论在 C++ 还是 Python 的多维数组行主序存储中，最后一个下标变化最快，因此 Warp 0 中连续线程访问的内存位置相隔 32 个元素。如图中用颜色标识的存储体编号所示，Warp 0 沿整列访问全部落入同一个 Bank，引发了严重的 **32 路存储体冲突（32-way Bank Conflict）**。

图 17 右图展示了 Warp 内线程按**行**访问 `smemArray` 的情形：Warp 0 访问 `smemArray[0][0]` 至 `smemArray[0][31]`（Python 中为 `smemArray[(0,0)]` 至 `smemArray[(0,31)]`）。此时 Warp 0 中的连续线程访问相邻的内存元素；如图中颜色所示，每个线程分别落入不同的 Bank，因此沿整行访问**完全没有存储体冲突**。最理想的访问模式是同一 Warp 中的每个线程都访问不同颜色（不同 Bank）的共享内存位置。

![图 17：32x32 共享内存数组中的存储体分布，对比沿列访问（32 路冲突）与沿行访问（无冲突）](/assets/images/bank-conflicts-shared-mem.png)

*图 17：$32 \times 32$ 共享内存数组中的存储体结构。方格中的数字代表 Warp 索引，颜色代表该共享内存位置所属的存储体（Bank）。*

回到第 2.3.4.2.1 节的矩阵转置示例，我们可以逐一检查其两次共享内存访问是否存在存储体冲突。第一次共享内存访问是将数据从全局内存存入共享内存：

**C++**

```cpp
smemArray[threadIdx.x][threadIdx.y] = a[INDX( tileRow + threadIdx.y, tileCol + threadIdx.x, m )];
```

**Python**

```python
smemArray[(cuda.threadIdx.x, cuda.threadIdx.y)] = a[(tile_row + cuda.threadIdx.y, tile_col + cuda.threadIdx.x)]
```

由于数组按行主序存储，而 `threadIdx.x` 作为 `smemArray` 的第一个下标，同一 Warp 内连续线程（连续的 `threadIdx.x`）访问 `smemArray` 时的元素步长为 32。这导致了 **32 路存储体冲突**，正如图 17 左图所示。

第二次共享内存访问是将数据从共享内存读出并写回全局内存：

**C++**

```cpp
c[INDX( tileCol + threadIdx.y, tileRow + threadIdx.x, m )] = smemArray[threadIdx.y][threadIdx.x];
```

**Python**

```python
c[(tile_col + cuda.threadIdx.y, tile_row + cuda.threadIdx.x)] = smemArray[(cuda.threadIdx.y, cuda.threadIdx.x)]
```

此时 `threadIdx.x` 作为 `smemArray` 的第二个下标，同一 Warp 内连续线程访问 `smemArray` 的步长为 1，因此**不存在存储体冲突**，如图 17 右图所示。

可见，第 2.3.4.2.1 节的矩阵转置核函数中，一次共享内存访问无冲突，而另一次则存在 32 路存储体冲突。消除此类存储体冲突的常见技巧是在共享内存数组的列维度上填充（Pad）1 个元素，声明如下：

**C++**

```cpp
__shared__ float smemArray[THREADS_PER_BLOCK_X][THREADS_PER_BLOCK_Y+1];
```

**Python**

```python
smemArray = cuda.shared.array(shape=(32, 32 + 1), dtype=np.float32)
```

仅需对 `smemArray` 的声明作这一微小改动，即可彻底消除存储体冲突。如图 18 所示，当共享内存数组声明为 $32 \times 33$ 时，无论同一 Warp 中的线程沿整列访问还是沿整行访问，所有线程访问的位置均对应不同的颜色（不同的 Bank），存储体冲突被完全消除。

![图 18：32x33 填充后共享内存数组中的存储体分布，沿列访问与沿行访问均完全无存储体冲突](/assets/images/no-bank-conflicts-shared-mem.png)

*图 18：$32 \times 33$ 共享内存数组中的存储体结构。方格中的数字代表 Warp 索引，颜色代表该共享内存位置所属的存储体（Bank）。*

## 2.3.5. 原子操作

高性能 CUDA 核函数依赖于尽可能充分地暴露算法并行度。GPU 核函数执行的异步特性要求各线程尽可能独立运行。但完全的线程独立并不总是可行的——正如在“共享内存”一节中所见，CUDA 为同一线程块内的线程提供了数据交换与同步机制。

而在整个网格（Grid）层面上，基础执行模型并未提供同步所有线程的内置机制。不过，CUDA 提供了通过**原子函数（Atomic Functions）**对全局内存位置进行同步访问的机制。原子函数允许线程获取某一全局内存位置的锁，并对其执行不可分割的“读-改-写（Read-Modify-Write）”操作；在锁被持有期间，其他任何线程都无法访问该内存位置。

### 2.3.5.1. 类 C++ `std::atomic` 原子操作

在 C++ 中，CUDA 提供了与 C++ 标准库同名类型语法和语义一致的原子操作 `cuda::std::atomic` 和 `cuda::std::atomic_ref`。此外，CUDA 还提供了扩展的 C++ 原子类型 `cuda::atomic` 和 `cuda::atomic_ref`，允许用户显式指定原子操作的**线程作用域（Thread Scope）**。有关原子函数的更多细节请参阅“原子函数”章节。

以下示例展示了如何使用 `cuda::atomic_ref` 执行设备级（Device-wide）原子加法，其中 `array` 为浮点数组，`result` 为指向全局内存中累加结果位置的浮点指针：

**C++**

```cpp
__global__ void sumReduction(int n, float *array, float *result) {
...
tid = threadIdx.x + blockIdx.x * blockDim.x;

cuda::atomic_ref<float, cuda::thread_scope_device> result_ref(result);
result_ref.fetch_add(array[tid]);
...
}
```

由于原子函数会强制引入线程同步并串行化竞争访问，可能影响性能，因此应当谨慎、克制地使用。

### 2.3.5.2. Python 中的内存原子操作

在 Python 中，内存原子操作由 GPU 核函数内可用的 `numba.cuda.atomic` 命名空间提供，涵盖 `add`、`sub`、`max`、`min` 以及 `compare_and_swap` 等常用操作。完整的受支持原子操作列表可参阅 Numba CUDA 文档。

下面的示例代码展示了如何利用原子内存访问计算数组中所有元素之和：每个线程块先将数组的一个切片加载到共享内存中，随后由每个线程块的单个线程计算块内局部和，再通过原子加法累加到全局结果数组 `s` 中。由于数据位于靠近 SM 计算单元的共享内存中，由单个线程执行局部累加通常仍具备尚可接受的性能。

**Python**

```python
import numpy as np
from numba import cuda
import cupy as cp

@cuda.jit
def sum_reduce(a, s):
    ## create a shared array to support a block size up to 512 threads
    ## even though we'll use fewer in this example
    shared_staging = cuda.shared.array(shape=512, dtype=np.float32)

    ## Load values into shared memory and then synchronize to make sure all loads completed
    shared_staging[cuda.threadIdx.x] = a[cuda.blockIdx.x*cuda.blockDim.x + cuda.threadIdx.x]
    cuda.syncthreads()

    ## only thread 0 of each block does the local additions, followed by a single
    ## atomic operation per thread block
    local_sum = float(0.0)
    if cuda.threadIdx.x == 0:
        for i in range(cuda.blockDim.x):
            local_sum = local_sum + shared_staging[i]
        cuda.atomic.add(s, 0, local_sum)
    

array_length = 2**18

a = cp.ones(array_length)
s = cp.zeros(1, dtype=np.float32)

block_size = 256
grid_size = int(array_length/block_size)
sum_reduce[grid_size, block_size](a, s)

s_host = cp.asnumpy(s)
print(f"Sum is {int(s_host[0])}, expected {array_length}")
```

在这个简单示例中，输入数组全为 `1`，因此正确的求和结果应等于 `array_length`。

如果将代码中的：

```python
cuda.atomic.add(s, 0, local_sum)
```

替换为非原子加法：

```python
s[0] = s[0] + local_sum
```

对 `s[0]` 的访问便不再具备原子性，`s[0]` 的最终值将小于 `array_length`；不仅如此，结果在不同次运行之间、以及在不同 SM 数量的 GPU 上运行时都可能发生变化。这充分说明了原子内存访问在此类代码正确性保障中的必要性。

<div class="callout" markdown="1">
**注：** 上述示例仅用于演示功能正确性，并非展示如何在 GPU 上编写峰值性能的归约（Reduction）算子。NVIDIA 提供的 CUDA 核心计算库（CCCL，CUDA Core Compute Libraries）为包括归约在内的众多原语提供了高度调优的高性能实现。出于开发效率与性能的双重考量，开发者应尽可能优先使用这些库原语，而非重复造轮子。在 Python 中，可通过 `cuda.coop` 包调用这些原语。
</div>

C++ 中也提供了类似的传统原子函数（详见第 5.4.5.1 节），但在现代 CUDA C++ 中，推荐使用类 `std::atomic` 风格的原子操作并将其视为最佳实践。

## 2.3.6. 协作组

协作组（Cooperative Groups）是 CUDA C++ 中提供的一套软件工具，允许应用程序自定义能够相互同步的线程分组，即便该线程分组跨越多个线程块、同一 GPU 上的多个网格，乃至跨越多个 GPU。通用 CUDA 编程模型允许同一线程块或线程块簇内的线程高效同步，但并未直接提供定义小于单个线程块或线程块簇的子分组的机制，也未提供跨线程块同步的原生机制与保证。

协作组通过软件抽象同时补齐了这两方面的能力：它使应用程序能够创建跨越线程块与线程块簇边界的线程组（以及子块级线程组）。不过，跨块同步会伴随一定的语义限制和性能开销，具体细节将在“协作组”特性章节中详述。

## 2.3.7. 核函数启动与占用率

当启动一个 CUDA 核函数时，CUDA 线程依据启动时指定的执行配置被划分为线程块和网格。核函数一旦启动，硬件调度器就会开始将线程块分配给各个 SM 执行。具体哪个线程块被调度到哪个 SM 上执行，应用程序既无法控制也无法查询，且调度器不提供任何执行顺序保证；因此，程序绝对不能依赖特定的线程块调度顺序或方案来保证功能正确性。

单个 SM 上能同时调度驻留的线程块数量，取决于每个线程块所需的硬件资源以及该 SM 所拥有的硬件资源上限。核函数刚启动时，只要 SM 还有未被其他线程块占用的足够硬件资源，调度器就会持续向各 SM 派发线程块。一旦所有 SM 均已达到容量上限、无法再接纳新的线程块，调度器就会等待，直到某些 SM 完成先前分配的线程块并释放资源，再继续向空出的 SM 派发后续线程块。如此往复，直至网格中的所有线程块全部调度并执行完毕。

应用程序可通过 `cudaGetDeviceProperties` 查询每个 SM 和每个线程块的硬件资源上限。注意，以下限制分为**每 SM 上限**和**每线程块上限**两类：

- `maxBlocksPerMultiProcessor`：单个 SM 可同时驻留的最大线程块数量；
- `sharedMemPerMultiprocessor`：单个 SM 可用的共享内存总量（字节）；
- `regsPerMultiprocessor`：单个 SM 可用的 32 位寄存器总数；
- `maxThreadsPerMultiProcessor`：单个 SM 可同时驻留的最大线程总数；
- `sharedMemPerBlock`：单个线程块可分配的最大共享内存量（字节）；
- `regsPerBlock`：单个线程块可分配的最大 32 位寄存器数；
- `maxThreadsPerBlock`：单个线程块可包含的最大线程数。

GPU 架构的资源限制也可以通过 CUDA C++ 标准库中的 `cuda::arch_traits` 在编译期和运行期同时获取（参阅“查询特性与技术规格”章节）。

CUDA 核函数的**占用率（Occupancy）**定义为：**SM 上当前活跃的 Warp 数量与该 SM 硬件支持的最大活跃 Warp 数量之比**。通常而言，尽可能提高占用率是一项良好的工程实践，因为更高的占用率有助于隐藏指令与访存延迟，进而提升性能。

计算占用率需要同时掌握两项信息：上述 SM 硬件资源上限，以及目标 CUDA 核函数所需的资源量。要在编译阶段确定单个核函数的资源消耗，可向 `nvcc` 传入 `--resource-usage` 编译选项，编译器将打印该核函数所需的寄存器数与共享内存大小。

作为示例，考虑计算能力 10.0（Compute Capability 10.0）的设备，其设备属性如表 2 所列：

| 硬件资源属性 | 数值 |
| --- | --- |
| `maxBlocksPerMultiProcessor` | 32 |
| `sharedMemPerMultiprocessor` | 233472 |
| `regsPerMultiprocessor` | 65536 |
| `maxThreadsPerMultiProcessor` | 2048 |
| `sharedMemPerBlock` | 49152 |
| `regsPerBlock` | 65536 |
| `maxThreadsPerBlock` | 1024 |

*表 2：计算能力 10.0（`sm_100`）设备的每 SM 与每线程块资源上限*

同样的数值也可通过 `cuda::arch_traits` 在编译期获取：

```cpp
#include <cuda/devices>

constexpr auto traits = cuda::arch_traits<cuda::arch_id::sm_100>();

static_assert(traits.max_blocks_per_multiprocessor == 32);
static_assert(traits.max_shared_memory_per_multiprocessor == 233472);
static_assert(traits.max_registers_per_multiprocessor == 65536);
static_assert(traits.max_threads_per_multiprocessor == 2048);
static_assert(traits.max_shared_memory_per_block == 49152);
static_assert(traits.max_registers_per_block == 65536);
static_assert(traits.max_threads_per_block == 1024);
```

下面通过三个具体配置演示占用率计算：

1. **受每 SM 最大线程数限制**：如果核函数以 `testKernel<<<512, 768>>>()` 启动（每个线程块 768 个线程），每个 SM 一次最多只能执行 2 个线程块。由于 `maxThreadsPerMultiProcessor` 为 2048，第 3 个线程块会使总线程数达到 $768 \times 3 = 2304 > 2048$，调度器无法再分配第 3 个块。因此，占用率为 $(768 \times 2) / 2048 = 75\%$。
2. **受每 SM 最大线程块数限制**：如果核函数以 `testKernel<<<512, 32>>>()` 启动（每个线程块 32 个线程），SM 不会触及 `maxThreadsPerMultiProcessor` 上限，但因为 `maxBlocksPerMultiProcessor` 为 32，调度器最多只能向每个 SM 分配 32 个线程块。每个块 32 个线程，因此单个 SM 上驻留的总线程数为 $32 \times 32 = 1024$。考虑到计算能力 10.0 的 SM 最多支持 2048 个驻留线程，此时的占用率为 $1024 / 2048 = 50\%$。
3. **受每 SM 共享内存总量限制**：同样的分析适用于共享内存。例如，若一个核函数每个线程块使用 100 KB（102,400 字节）共享内存，调度器在每个 SM 上最多只能驻留 2 个线程块——因为第 3 个线程块会使总共享内存需求达到 300 KB，超出了 SM 可用的 233,472 字节上限。

每个线程块的线程数和共享内存用量均由程序员显式控制，可以通过调整它们来达到期望的占用率。程序员对寄存器用量的直接控制相对有限，通常由编译器和运行时自动优化寄存器分配。不过，程序员仍可通过向 `nvcc` 传递 `--maxrregcount` 选项来限定寄存器使用上限。若核函数实际所需寄存器超过该上限，编译器很可能会将部分变量溢出到局部内存，从而改变核函数的性能特征。在某些情况下，尽管发生了寄存器溢出，限制寄存器数量允许 SM 同时调度更多线程块、显著提升占用率，最终仍可能带来净性能提升。
