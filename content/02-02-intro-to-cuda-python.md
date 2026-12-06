本章介绍如何在 Python 中进行 CUDA 核函数（Kernel）编程。CUDA Python 生态涵盖了庞大且持续演进的工具与加速库体系。本章将首先梳理该生态中的核心组件，随后选取其中若干关键组件，演示在 Python 中编写与执行 GPU 代码的完整方法。

在 Python 中利用 GPU 计算的途径多种多样，其中许多方式并不需要显式编写 GPU 核函数。CUDA Python 生态中的部分组件直接提供在 GPU 上执行运算的函数，开发者无需进行底层 GPU 控制或内核编码即可获得加速。NVIDIA 加速计算中心（NVIDIA Accelerated Computing Hub）提供了《加速 Python 用户指南》（*Accelerated Python User’s Guide*），系统介绍了各类支持 Python GPU 加速计算的库与工具。对于希望尽可能快速、便捷地在 Python 中使用 GPU 而无需直接编写底层 GPU 代码的用户，该指南是一个理想的起点。

相比之下，本章聚焦于对 GPU 的**直接控制**，以及在 Python 中编写并在 GPU 上执行的核函数，重点围绕 Python 下的 CUDA **单指令多线程（Single Instruction Multiple Thread, SIMT）**编程模型展开。

## 2.2.1 CUDA Python 生态体系

CUDA Python 是一个使能 Python GPU 计算的工具与库生态系统。以下列表介绍了 CUDA Python 的主要组成模块（本章内容并不要求全部使用这些模块），该列表整理自 CUDA Python 官方 GitHub 仓库的完整清单。

**核心组件（Main Components）**——用于 GPU 控制与调用库提供的 GPU 代码：

- `cuda.core`：面向 CUDA 控制功能（如内存管理、设备管理与流调度）的 Pythonic 接口，为 Python 提供与 CUDA C++ 中 CUDA Runtime 对等的能力。
- `cuda.compute`：提供由 CUDA 核心计算库（CUDA Core Compute Library, CCCL）实现的 GPU 加速算法函数的 Python 模块。
- `CuPy`：提供 NumPy 例程 GPU 加速版本以及 GPU 加速版 `ndarray` 数据容器的 Python 库。

**核函数编写组件（Kernel Authoring Components）**：

- `cuda.lang`：一种 Python 领域特定语言（Domain-Specific Language, DSL），支持使用 Python 语言子集以 SIMT 编程模型编写 CUDA 核函数与设备函数。
- `cuda.coop`：提供可通过 `cuda.lang` 在设备端调用的 CCCL 协作原语的 Python 模块。
- `cuda.tile`：一种 Python DSL，支持以 Tile 编程模型编写 CUDA 核函数与设备函数。

**其他组件（Other Components）**：

- `cuda.pathfinder`：用于定位 Python 环境中已安装的各类 CUDA 组件的实用工具。
- `cuda.bindings`：面向 CUDA 底层库与工具的低级 Python 绑定，涵盖 CUDA Driver API、CUDA Runtime API、NVRTC、NVVM 等。`cuda.bindings` 通过 CUDA Driver 和 CUDA Runtime 组件提供与 `cuda.core` 相同的功能，但其形式是对 C 语言 API 的直接 Python 封装，而非原生 Pythonic 接口。

### 2.2.1.1 在 Python 中使用 CUDA 加速库

CUDA C++ 拥有丰富的加速库生态，使开发者无需直接编写核函数或 GPU 底层代码即可获得 GPU 加速。当 CUDA C++ 于 2006 年问世时，可用加速库寥寥无几，开发者在很大程度上必须自行编写 GPU 核函数代码。此后，大量加速库相继推出，使 C++ 开发者只需极少甚至无需编写 GPU 代码即可充分利用 GPU 算力。

CUDA Python 生态的演进路径则恰好相反：在能够直接使用 Python 语法和语义编写自定义核函数之前，CuPy 等 Python 库就已经为 Python 开发者提供了各类计算与算法的 GPU 加速实现。其中许多库本质上是对由 CUDA C++ 实现的 GPU 代码提供 Python 绑定。

在现代 CUDA 开发时代，只要 GPU 加速库能够满足所需的表达能力，几乎总是建议优先使用加速库——这些库通常内置了由 GPU 计算专家深度调优的实现。当现有库不可用或无法满足定制需求时，Python 与 C++ 一样支持直接编写 GPU 核函数与设备函数。

### 2.2.1.2 本章范围

尽管应尽可能优先使用加速库，本章余下部分将介绍在确实需要用 Python 编写自定义 GPU 代码时的完整开发流程。本章沿用第 2.1 节介绍 CUDA C++ 的结构来讲解 Python 中的 GPU 代码编写与运行：首先说明如何定义与启动 GPU 核函数，然后演示如何使用 CuPy 提供的 GPU 加速 `ndarray` 在显存中分配内存，并管理 CPU 与 GPU 之间的数据通信。

### 2.2.1.3 环境配置

通常情况下，CUDA Python 生态中的大多数组件均已发布至 PyPI，可通过 `pip` 或任何主流 Python 包管理器直接安装。所有包均要求系统已安装较新版本的 NVIDIA 显卡驱动程序（NVIDIA Driver）；而编写或运行 CUDA Python 应用程序通常**不需要**额外安装完整的 CUDA Toolkit。

关于不同平台上安装与配置 CUDA Python 的详细说明，请参阅 NVIDIA Developer Zone 上的 CUDA Python 官方文档。

### 2.2.1.4 运行 CUDA Python 应用程序

无论是调用 CUDA 加速库，还是包含用户自定义编写的 GPU 代码，CUDA Python 应用程序的运行方式与常规 Python 程序完全一致。在本节中，所有示例均通过命令行调用 `python3` 执行，例如运行名为 `cuda-python-app.py` 的程序：

```bash
$ python3 cuda-python-app.py
```

## 2.2.2 Python 中的 SIMT 核函数

正如 CUDA 编程模型导论所述，在 GPU 上执行且可由主机端（Host）调用的函数称为**核函数（Kernel）**。CUDA 提供两种不同的编程模型：**单指令多线程（SIMT）**模型和 **CUDA Tile** 模型。SIMT 核函数面向大量并行线程同时执行而编写，这一概念在 CUDA Python 与 CUDA C++ 中完全一致。本章基于 SIMT 核函数来介绍 CUDA Python 编程。

### 2.2.2.1 定义核函数

在 CUDA Python 中定义核函数之前，必须先导入 `numba.cuda` 包。常见导入方式如下：

```python
from numba import cuda
```

该语句导入 `numba.cuda` 包，使我们能够使用该包提供的 `cuda` 命名空间下的各类组件。

要在 CUDA Python 中将一个函数指定为核函数，只需在函数定义上方添加 `@cuda.jit` 装饰器：

```python
from numba import cuda

@cuda.jit
def function(input_array, output_array):
    ...
```

该装饰器会使得核函数在**首次启动时**针对当前活跃的 GPU 进行即时编译（Just-In-Time, JIT）。若未显式指定其他 GPU，则会使用默认的 CUDA 设备，本节所有示例均遵循此默认行为。

### 2.2.2.2 启动核函数

执行核函数的线程数量作为核函数启动的一部分进行指定，这称为**执行配置（Execution Configuration）**。同一核函数的每次调用都可以指定不同的执行配置，例如采用不同的线程块大小或线程块数量。

#### 2.2.2.2.1 核函数启动语法

启动核函数时，需要将执行配置放在核函数名之后、函数实参列表之前的方括号 `[ ]` 中。其配置参数的顺序与第 2.1.2.2.1 节介绍的 C++ 三尖括号 `<<< >>>` 语法完全一致，具体形式如下：

```python
kernel_name[number_of_thread_blocks, threads_per_block](arguments, ...)
```

以下代码片段展示了如何在 Python 源文件中定义一个核函数并发起调用：

```python
from numba import cuda

@cuda.jit
def my_kernel(input, output):
    ...

## launch the kernel
my_kernel[num_thread_blocks, threads_per_block](in_array, out_array)
```

每个线程块包含的线程数存在硬件上限，因为同一线程块中的所有线程均驻留在同一个流多处理器（Streaming Multiprocessor, SM）上，并必须共享该 SM 的硬件资源。在当前架构的 GPU 上，单个线程块最多可包含 **1024 个线程**。在 SM 资源允许的情况下，多个线程块可以同时调度到同一个 SM 上并发执行。

#### 2.2.2.2.2 多维网格与线程块

在 CUDA 中，线程块（Thread Block）以及由线程块组成的网格（Grid）均可为 1 维、2 维或 3 维。当网格或线程块为一维时，在核函数启动的执行配置中可以直接使用单个整数；当网格或线程块为二维或三维时，则使用二元组或三元组指定。如下示例展示了一个二维网格与二维线程块的启动方式，其中 `gridX` 与 `gridY` 分别为网格的 $x$、$y$ 维度大小，`blockX` 与 `blockY` 分别为每个线程块的 $x$、$y$ 维度大小：

```python
from numba import cuda

@cuda.jit
def function(input, output):
    ...

## launch the kernel
function[(gridX, gridY), (blockX, blockY)](in_array, out_array)
```

### 2.2.2.3 线程与网格索引内建变量

第 1.2.2.1 节介绍了线程与网格的概念，第 2.2.2.2 节展示了如何在核函数启动时指定网格与线程块的尺寸。在核函数内部，每个线程都可以读取当前执行配置的参数，以及自身在线程块内的索引和所属线程块在网格内的索引。

在核函数内部可访问以下内建变量来确定线程的唯一身份：

- `cuda.threadIdx.[xyz]`：返回线程在其所属线程块内的索引。同一线程块内的每个线程都拥有互不相同的索引。
- `cuda.blockDim.[xyz]`：返回线程块的维度大小，由核函数启动时的执行配置指定。
- `cuda.blockIdx.[xyz]`：返回当前线程块在网格内的索引。同一网格内的每个线程块都拥有互不相同的索引。
- `cuda.gridDim.[xyz]`：返回网格的维度大小，由核函数启动时的执行配置指定。

上述每个变量都是包含 `.x`、`.y` 和 `.z` 三个分量的三维向量。如果在启动执行配置中未显式指定某个维度，则尺寸变量（`blockDim`、`gridDim`）在该维度上默认为 `1`，索引变量（`threadIdx`、`blockIdx`）在该维度上默认为 `0`。

`cuda.threadIdx` 与 `cuda.blockIdx` 均从 `0` 开始编号（Zero-Indexed）。也就是说，`cuda.threadIdx.x` 的取值范围为 `0` 到 `cuda.blockDim.x - 1`（含两端）；`.y` 与 `.z` 分量在各自维度上遵循相同规则。

下面给出一个简单的向量加法核函数，用于对两个向量执行逐元素相加。该函数接收三个数组 `A`、`B` 和 `C`，计算逐元素向量和 $C = A + B$：

```python
# C = A + B vector addition
@cuda.jit
def vecadd(A, B, C):
    idx = cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x
    C[idx] = A[idx] + B[idx]
```

该核函数首先计算当前线程在整个网格中的全局唯一索引。这里假定核函数以一维网格与一维线程块启动。变量 `idx` 是取值范围为 $0$ 到 $N - 1$ 的唯一索引，其中 $N$ 为网格中的总线程数，即：

$$
N = \texttt{cuda.gridDim.x} \times \texttt{cuda.blockDim.x}
$$

由于上述线程全局索引计算模式极为常见，Numba 提供了简写语法 `cuda.grid(n)`，其中 `n` 表示网格的维数。因此，上例中的语句：

```python
idx = cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x
```

可以替换为更简洁的写法：

```python
idx = cuda.grid(1)
```

该核函数的一个显著特点是它没有显式编写针对 `A`、`B` 或 `C` 的越界访问检查。在本章中，我们假定这些参数均为由 CuPy 创建的 `ndarray`（将在第 2.2.3.3 节介绍）。官方原文指出，在使用 CuPy `ndarray` 时，边界检查由数组类型隐式实现。<d-footnote>工程勘误提示：在实际的 `numba.cuda` 运行时中，`@cuda.jit` 接收 CuPy `ndarray` 后默认**不会**自动插入越界保护分支；当网格总线程数略大于数组长度（例如第 2.2.5 节的 `2**24 + 11`）时，生产代码中仍务必显式加上 `if idx < C.shape[0]:` 守卫，以避免越界访存或非法地址错误。详见《精学版》的边界计算与错误分析。</d-footnote>

## 2.2.3 GPU 计算中的内存管理

<div class="callout" markdown="1">
**注（Note）**

CuPy 等 Python 包本质上直接调用 CUDA C++ API（如第 2.1.3.2 节所介绍的接口）来完成 GPU 内存管理。有多个 Python 包都提供了用于控制 GPU 内存分配的封装与工具。本指南仅以 CuPy 为例进行说明；大多数包的概念相近，除特别说明外，其行为与对应的 C++ 接口基本一致。
</div>

正如第 1.2.3 节所述，GPU 配备有专用的片外 DRAM（显存）。供核函数访问的数据数组通常必须在核函数读取之前预先驻留在 GPU 的 DRAM 中。在 Python 中，控制数据在内存中的驻留位置（即在 CPU 内存与 GPU 显存之间搬运数据）由程序员显式负责。这与第 2.1.3.2 节中介绍的 CUDA C++ 显式内存管理机制完全一致。

### 2.2.3.1 在 GPU 上实例化数组

CuPy 提供了用于在 GPU 上按指定数据类型与形状创建 `ndarray` 对象的函数，同时也支持在 CPU 与 GPU 之间拷贝数据。CuPy 中的许多函数在签名上与 NumPy 创建 `ndarray` 的函数保持高度一致。以下示例展示了使用 CuPy 在 GPU 显存中创建并填充数组的几种常见方式：<d-footnote>注：以下两段代码严格保留官方原文原貌；在当前版本的 CuPy 中，随机数模块名称为 `cp.random.random`（原文误写为 `cp.rand.random`），且第 3 行 `cp.zeros_like(A)` 在独立运行时需替换为已定义的 `A_device`。此外，`cp.zeros` 的默认 dtype 与 NumPy 一致为 `float64`，若需 `float32` 建议显式传入 `dtype=cp.float32`。</d-footnote>

```python
import cupy as cp
import numpy as np

## create a matrix of zeros on the GPU
## when a datatype is not specified, float32 is used by default
A_device = cp.zeros((1024, 1024))

## create an array of 2^20 random doubles on the GPU
B_device = cp.rand.random((2**20), dtype=np.double)

## create an array of zeroes with the same shape and datatype as an existing array
C_device = cp.zeros_like(A)
```

### 2.2.3.2 在主机内存与 GPU 显存之间拷贝数组

CuPy 还可用于将驻留在 CPU 主机内存中的 NumPy `ndarray` 数据拷贝至驻留在 GPU 显存中的 CuPy 数组，或反向拷回主机内存：

```python
import cupy as cp
import numpy as np

## Create an array in host memory
A_host = np.zeros((1024, 1024))
## Copy the array to the GPU
A_device = cp.array(A_host)

## Create an array in GPU memory
B_device = cp.rand.random((1024, 1024))
## copy the array to host memory
B_host = cp.asnumpy(B_device)
```

### 2.2.3.3 `ndarray` 对象类型

上述示例中的 `ndarray` 对象要么驻留在主机内存中（NumPy `ndarray`），要么驻留在 GPU 显存中（CuPy `ndarray`），而不会同时存在于两处。将驻留在主机内存中的数组直接作为参数传递给 GPU 核函数会导致错误；同样，将驻留在 GPU 显存中的数组直接传递给普通的 Python/CPU 函数（非核函数）也会导致错误。CuPy 不会在后台隐式执行 CPU 与 GPU 之间的数据拷贝，因为跨总线拷贝开销高昂，过度的数据搬运会严重损害性能。因此，CuPy 要求程序员明确、有意识地决定何时在主机与设备之间搬运数据。

在 GPU 核函数中使用 `ndarray` 类型的优势之一是数组对象本身携带了各维度的长度信息（extents）。如第 2.2.2.3 节所述，当实际需要的总线程数略小于执行块或网格的总线程容量时，数组元数据使得核函数能够知晓各维边界（官方原文在此处认为边界检查会自动完成）。

<div class="callout" markdown="1">
**零拷贝互操作补充：`__cuda_array_interface__` 与 DLPack**

之所以能将 CuPy 创建的 `ndarray` 直接传入 `numba.cuda` 的 `@cuda.jit` 核函数（或与 PyTorch、JAX、`cuda.core` 缓冲区交互）而**不触发任何显存拷贝**，底层依赖两套标准化的设备内存交换协议：

1. **`__cuda_array_interface__`（CAI）**：由 Numba 与 CuPy 共同主导的 Python 字典协议，暴露原始设备指针 `data`（含只读标记）、`shape`、`strides`、`typestr`、`version` 以及用于跨库排序的 `stream` 字段。`numba.cuda` 启动核函数时直接读取 CuPy 对象的 `__cuda_array_interface__`，将底层显存地址零拷贝地传递给设备内核。
2. **DLPack（`__dlpack__` / `__dlpack_device__`）**：面向全框架（PyTorch、CuPy、JAX、TensorFlow、`cuda.core` 等）的跨语言 C 结构体协议（`DLManagedTensor`），通过 Python Array API 标准 `from_dlpack()` 完成零拷贝张量视图交换，并在协议层内建了跨 CUDA Stream 的事件同步契约。关于两者的流同步语义差异与竞态风险，参见《精学版》深度解析。
</div>

## 2.2.4 CPU 与 GPU 的同步

与 CUDA C++ 一样，CUDA Python 中的核函数启动相对于主机线程是**异步（Asynchronous）**的。也就是说，主机代码在发起核函数启动调用后会立即在 CPU 上继续执行后续语句，此时并不保证核函数已经执行完毕，甚至不保证其已经开始在 GPU 上执行。为了确保 GPU 核函数已经执行完成，主机线程必须与 GPU 执行某种形式的同步。

最简单的同步方式是对整个 GPU 执行**设备级同步（Device-Wide Synchronization）**。这一操作由 CUDA Driver 提供，并由 CuPy 与 `numba.cuda` 共同以 `synchronize()` 方法的形式暴露给 Python：

```python
import cupy as cp
from numba import cuda

..

## Wait on host thread for all pending GPU work to complete
## this uses the interface provided by cupy
cp.synchronize()

## Wait on host thread for all pending GPU work to complete
## this uses the interface provided by numba.cuda
cuda.synchronize()
```

设备级同步会阻塞主机线程，直到此前提交至 GPU 的所有任务全部执行完毕。更细粒度的同步可通过第 2.5 节将介绍的 **CUDA 流（CUDA Streams）**实现。在 Python 中使用流时，官方推荐的最佳实践是通过 `cuda.core` 创建 CUDA 流，并仅在需要时针对特定的流执行同步。

## 2.2.5 综合示例：完整并行向量加法

下面给出了经典的第一个 GPU 并行向量加法核函数的完整 Python 实现：

```python
import numpy as np
from numba import cuda
import cupy as cp

## Defines a CUDA kernel to perform C = A + B vector addition
@cuda.jit
def vecadd(A, B, C):
    work_index = cuda.grid(1)
    C[work_index] = A[work_index] + B[work_index]

# note that vector size is not a power of 2 nor a multiple of the block_size defined below
vector_size = 2**24 + 11

device = cp.cuda.Device()
## Create device arrays of uniform random float32 values as input, and an array of zeros 
## as the result vector
a = cp.random.uniform(-1, 1, vector_size)
b = cp.random.uniform(-1, 1, vector_size)
c = cp.zeros_like(a)

block_size = 256
grid_size = int(np.ceil(vector_size/block_size))
vecadd[grid_size, block_size](a, b, c)

## synchronize the CPU thread and the GPU to ensure that the kernel has completed
## this is included to illustrate good practices, even though the copy below would implicitly wait for
## the kernel to complete
device.synchronize()

## Copy all 3 arrays to the CPU as ndarrays
a_np = cp.asnumpy(a)
b_np = cp.asnumpy(b)
c_np = cp.asnumpy(c)

## Perform the copy on the CPU to verify the answer
expected = a_np + b_np

## Test that the answer is correct, within floating point epsilon
np.testing.assert_array_almost_equal(c_np, expected)

## The assert will print diagnostics and abort
## so this only prints if the assertion passes
print("Test succeeded")
```

在该示例中，输入数组 `A` 和 `B` 直接由 CuPy 在 GPU 显存上创建并初始化为均匀分布的随机值。代码末尾将三个数组拷贝回 CPU，纯粹是为了在 CPU 上再次计算向量加法，从而验证 GPU 计算结果与 CPU 参考结果在浮点精度容差内完全一致。

## 2.2.6 CUDA Python 中的错误检查

任何涉及 GPU 的操作——从显存分配、数据拷贝到核函数启动——都有可能触发错误条件。正如第 2.1.7 节在 CUDA C++ 中所强调的，在与 GPU 交互的过程中确保检查并捕获错误是工程上的最佳实践。

在 Python 中，CUDA 错误会以**异常（Exception）**的形式抛出；如果未被捕获，程序将直接终止。开发者可以使用标准的 Python `try` / `except` 语法捕获这些异常。以下示例基于上面的向量加法程序，但故意引入了一个非法配置错误：将每个线程块的线程数 `block_size` 设为 `2048`，超出了当前任何 GPU 硬件所支持的单块线程上限（1024）。这将导致核函数启动失败并抛出异常，而代码中的 `except` 块会捕获并打印该异常：

```python
import numpy as np
from numba import cuda
import cupy as cp

## Defines a CUDA kernel to perform C = A + B vector addition
@cuda.jit
def vecadd(A, B, C):
    work_index = cuda.grid(1)
    C[work_index] = A[work_index] + B[work_index]

try:
    vector_size = 2**24 + 11

    device = cp.cuda.Device()
    a = cp.random.uniform(-1, 1, vector_size)
    b = cp.random.uniform(-1, 1, vector_size)
    c = cp.zeros_like(a)

    ## this block size is too large for any current GPUs
    block_size = 2048
    grid_size = int(np.ceil(vector_size/block_size))
    # Error: launching kernel with invalid block size
    vecadd[grid_size, block_size](a, b, c)

    device.synchronize()
    print("Test did not encounter any errors")

except Exception as e:
    print(f"Exception occurred: {e}")
```

运行上述程序后，异常会被捕获并输出如下信息：

```bash
$ python3 vecadd_error.py
Exception occurred: CUDA_ERROR_INVALID_VALUE: This indicates that one or more of the parameters passed to the API call is not within an acceptable range of values.
```

程序在捕获异常后得以正常退出。如果不使用 `try:` 与 `except:` 语句，程序将异常中止，并在控制台打印包含相同错误信息的完整堆栈回溯（Traceback）。
