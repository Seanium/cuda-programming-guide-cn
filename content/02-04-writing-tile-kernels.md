与前面章节介绍的单指令多线程（Single Instruction Multiple Thread，SIMT）编程模型不同，**CUDA Tile** 提供了一种全新的 GPU 核函数编写范式。Tile 编程允许开发者以不同的抽象粒度表达并行性，将最底层的线程级并行交给编译器与内置原语处理。借助这一模型，开发者能够以更简洁的方式调用 NVIDIA GPU 的现代硬件加速特性，例如**张量内存加速器（Tensor Memory Accelerator，TMA）**单元与**张量核心（Tensor Cores）**。

- 在 Python 中，CUDA Tile 编程通过 cuTile Python 包 `cuda.tile` 提供。
- 在 C++ 中，CUDA Tile C++ 自 CUDA Toolkit 13.3 版本起提供。

围绕 Tile 核函数的外围宿主端应用代码——例如分配设备内存、在主机与设备间传输数据以及编排核函数启动序列——与前文针对 SIMT 核函数所介绍的内容完全一致。Tile 核函数直接操作由标准 CUDA API 分配的全局内存，其计算结果也以相同方式拷回主机。唯一发生改变的，是开发者在核函数内部编写代码的方式。

在 SIMT 核函数中，开发者以**单个线程**为思考单位：计算全局线程索引、加载该线程负责的元素、对其执行运算，再将结果写回内存。而在 Tile 核函数中，开发者以**整个线程块（Block）**为思考单位：一次性加载包含大量元素的 Tile（分块）、对整个 Tile 执行批量运算，并将结果 Tile 写回内存。编译器全权负责将 Tile 级操作映射到每个块内的硬件线程上——而在 SIMT 模型中，这部分映射工作需要开发者显式编写。

本章聚焦于这一核心差异：如何编写 Tile 核函数入口以及其中的各类 Tile 操作。每一种编程模式都将同时给出 **cuTile Python**（`cuda.tile`）与 **CUDA Tile C++**（`cuda::tiles`）双语示例；两者共享同一个编译器后端（**CUDA Tile IR**），因此具备完全一致的执行语义。

按照惯例，两种语言均将 Tile API 别名为 `ct`：

- 在 Python 中：`import cuda.tile as ct`
- 在 C++ 中：`namespace ct = cuda::tiles;`

在 Python 中，Tile API 位于 `cuda.tile` 模块内，通过上述方式导入。在 C++ 中，Tile API 位于 `cuda::tiles` 命名空间内，由头文件 `cuda_tile.h` 暴露：

```cpp
#include "cuda_tile.h"
namespace ct = cuda::tiles;
```

下文代码示例中的 `ct.` 与 `ct::` 前缀分别指代对应语言中的 Tile API。

## 2.4.1. 核函数与函数声明

Tile 核函数（Tile Kernel）是 GPU 执行的入口点，在启动网格（Grid）中的每个块上各执行一次。Tile 函数（Tile Function）可被 Tile 核函数或其他 Tile 函数调用，但自身不是入口点。与 SIMT 核函数一样，Tile 核函数不能从主机端代码直接调用，而必须通过启动机制（Launch）发起执行。

在 CUDA Tile C++ 中：

- `__tile_global__` 是 SIMT 中 `__global__` 的 Tile 对应修饰符，用于标记一个 Tile 核函数入口点。
- `__tile__` 是 SIMT 中 `__device__` 的 Tile 对应修饰符，表示该函数应面向 GPU 编译，且可供其他 `__tile__` 或 `__tile_global__` 函数调用。

数组与标量参数的传递方式与 SIMT 核函数一致。Tile 代码与 SIMT 代码可以共存：同一个 `.cu` 源文件可以同时定义 `__tile_global__` 与 `__global__` 核函数，同一个主机端程序也可以同时启动这两类核函数。

<div class="callout" markdown="1">
**注意**：目前无法从 `__global__` 或 `__device__` 函数中调用 `__tile__` 函数；同样，也无法从 `__tile_global__` 或 `__tile__` 函数中调用 `__device__` 函数。此限制可能会在未来的 CUDA 版本中放宽。
</div>

在 cuTile Python 中：

- `@ct.kernel` 装饰器将函数标记为 Tile 核函数入口点。
- `@ct.function` 装饰器将函数标记为可供 Tile 核函数或其他 Tile 函数调用的 Tile 函数。

在实际使用中，任何在 Tile 核函数内部被调用的函数都会自动编译为 Tile 代码，因此 `@ct.function` 装饰器是可选的。数组参数接受任何暴露 DLPack 或 CUDA Array Interface 的设备驻留数组（例如 PyTorch 张量和 CuPy 数组）；标量参数则直接传入。

**C++**

```cpp
#include "cuda_tile.h"

// Tile kernel entry point. Cannot be called directly; must be launched.
__tile_global__ void my_kernel(float* a, float* b, float* c) {
    ...
}

// Tile function. Callable from tile kernels and tile functions.
__tile__ float helper(float x, float y) {
    return x + y;
}
```

**Python**

```python
import cuda.tile as ct

# Tile kernel entry point. Cannot be called directly; must be launched.
@ct.kernel
def my_kernel(a, b, c):
    ...

# Tile function. Callable from tile kernels and tile functions.
# @ct.function is optional, any function called from tile code
# is automatically compiled as tile code.
@ct.function
def helper(x, y):
    return x + y
```

## 2.4.2. 启动核函数

与 SIMT 核函数在线程块网格（Grid of Thread Blocks）上启动类似，Tile 核函数在 **Tile 块网格（Grid of Tile Blocks）**上启动。开发者可以指定最多三维的网格形状。从开发者的视角来看，每个 Tile 块由**单一逻辑线程**执行，而块内部的并行性完全由编译器管理。

在 C++ 中，Tile 核函数沿用了 SIMT 熟悉的三尖括号 `<<<...>>>` 启动语法。第一个参数为网格形状（Tile 块数量）；第二个参数在 SIMT 中表示每块的线程数，但在 Tile 核函数中，硬件线程数由编译器内部决定，因此第二个参数**必须为 `1`**。Tile 核函数本质上也是常规 CUDA 核函数，因此同样支持通过运行时 API `cudaLaunchKernel` 与 `cudaLaunchKernelEx`（使用相同的 `grid, 1` 配置）发起启动，便于将 Tile 核函数无缝集成到已通过这些 API 管理启动的代码库中。

在 Python 中，`ct.launch` 接受四个位置参数：一个 CUDA 流（Stream）对象、一个指定各维度 Tile 块数量的网格元组、核函数对象，以及核函数参数元组。

**C++**

```cpp
my_kernel<<<dim3(num_blocks_x, num_blocks_y), 1>>>(a, b, c);  // second arg must be 1
```

**Python**

```python
import torch

stream = torch.cuda.current_stream()     # CUDA stream object
grid = (num_blocks_x, num_blocks_y, 1)   # tile-block grid (x, y, z)
ct.launch(stream, grid, my_kernel, (a, b, c))
```

### 2.4.2.1. 网格尺寸计算模式

常见做法是启动足够多的块以覆盖整个数组，其中包括最后一个可能在一个或多个维度上超出数组实际长度的尾部块（Partial Tail）：

**C++**

```cpp
int num_blocks = (N + tile_size - 1) / tile_size;   // ceil division -> covers partial tail
kernel<<<num_blocks, 1>>>(in, out, N);
```

**Python**

```python
import math

grid = (math.ceil(N / TILE),)   # ceil division -> covers partial tail
ct.launch(stream, grid, my_kernel, (arr_in, arr_out, TILE))
```

关于数组长度不能被 Tile 尺寸整除时的边界处理机制，将在 2.4.6 节的各小节中详细讨论。

## 2.4.3. 查询块位置

每个块需要知道自己在网格中的坐标，以决定应处理数据的哪一部分。在 SIMT 中，开发者需要组合 `blockIdx` 与 `threadIdx` 来计算全局线程索引；而在 Tile 代码中，只需要块索引（Block Index），块内的所有线程级索引均由编译器自动处理。

在 C++ 中，`ct::bid()` 返回一个 `uint3`，包含当前块在三个维度上的索引；`ct::num_blocks()` 返回一个 `dim3`，包含各维度上的总块数（由核函数启动参数决定）。各分量通过 `.x`、`.y`、`.z` 访问。

在 Python 中，`ct.bid(axis)` 以 `int32` 标量形式返回当前块沿指定轴（`0`、`1` 或 `2`）的索引；`ct.num_blocks(axis)` 返回该轴上的总块数，常用于边界检查与循环计数。

**C++**

```cpp
#include "cuda_tile.h"

__tile_global__ void my_kernel(float* a, float* b, float* c) {
    namespace ct = cuda::tiles;
    int bid_x = ct::bid().x;          // block index along .x
    int bid_y = ct::bid().y;          // block index along .y
    int num_x = ct::num_blocks().x;   // total blocks along .x
}
```

**Python**

```python
@ct.kernel
def my_kernel(a, b, c):
    bid_x = ct.bid(0)          # block index along axis 0
    bid_y = ct.bid(1)          # block index along axis 1
    num_x = ct.num_blocks(0)   # total blocks along axis 0
```

## 2.4.4. 创建 Tile

确定块身份之后，下一个问题是 Tile 核函数实际操作的对象是什么。那就是 **Tile**：一种固定尺寸的多维标量元素数组，其形状（Shape）和元素类型（Element Type）在**编译期**即已确定。Tile 的**每一个维度长度都必须是 2 的幂（Power of Two）**。Tile 具有**值语义（Value Semantics）**：复制一个 Tile 会拷贝其元素，两个副本彼此完全独立。尽管如此，拷贝的开销非常低廉，因为编译器掌控着 Tile 在硬件内部的物理表示方式；开发者无需手动为 Tile 分配或释放内存。

在实践中，Tile 通常通过两种方式创建：从全局数组加载数据（见 2.4.6.1 节“Tile 空间加载与存储”），或调用工厂函数生成按指定模式填充的 Tile。

在 C++ 中，Tile 类型是显式声明的：`ct::tile<T, ct::shape<dims...>>`，其中 `T` 为元素类型，`ct::shape<dims...>` 将各轴编译期尺寸编码为模板参数。例如，`ct::tile<float, ct::shape<8>>` 表示含 8 个 `float` 的一维 Tile，`ct::tile<float, ct::shape<4, 4>>` 表示 $4 \times 4$ 的 `float` 二维 Tile。由于形状是类型的一部分，它在编译期始终已知。

C++ 工厂函数接受完整的 Tile 类型（下称 `Tile`）作为模板参数：

- `ct::zeros<Tile>()` 与 `ct::ones<Tile>()`：生成全 0 或全 1 的 Tile。
- `ct::full<Tile>(val)`：生成所有元素均等于 `val` 的 Tile。
- `ct::iota<Tile>()`：生成包含序列 `(0, 1, ..., N-1)` 的 Tile，其中 `N` 为 Tile 的元素总数。

本章的 C++ 示例统一使用 `using` 类型别名（如 `using f32x4x4 = ct::tile<float, ct::shape<4, 4>>;`），以保持调用点的可读性。

在 Python 中，传给 Tile 工厂函数的 `shape` 元组和 `dtype` 参数都必须是编译期常量。Python 字面量（如 `(64, 64)` 和 `ct.float32`）天然满足这一要求；也可以通过下文 2.4.5.1 节介绍的 `Constant` 注解核函数参数传入。生成的 Tile 对象暴露 `.shape`、`.dtype` 和 `.ndim` 属性，反映其编译期元信息。

Python 工厂函数包括：

- `ct.zeros(shape, dtype)` 与 `ct.ones(shape, dtype)`：生成全 0 或全 1 的 Tile。
- `ct.full(shape, fill_value, dtype)`：生成填充任意常量的 Tile。
- `ct.arange(size, dtype=...)`：生成包含 `[0, 1, ..., size-1]` 的一维 Tile。

**C++**

```cpp
#include "cuda_tile.h"

__tile__ void factories() {
    namespace ct = cuda::tiles;

    using i32x8   = ct::tile<int,   ct::shape<8>>;      // 1-D: 8 ints
    using f32x4x4 = ct::tile<float, ct::shape<4, 4>>;   // 2-D: 4x4 floats

    auto z      = ct::zeros<f32x4x4>();       // all zeros
    auto o      = ct::ones<f32x4x4>();        // all ones
    auto filled = ct::full<f32x4x4>(3.14f);   // all 3.14
    auto seq    = ct::iota<i32x8>();          // {0, 1, 2, 3, 4, 5, 6, 7}
}
```

**Python**

```python
import cuda.tile as ct

@ct.function
def factories():
    zeros  = ct.zeros((64, 64), dtype=ct.float32)            # 64x64 tile of 0.0
    ones   = ct.ones((128,), dtype=ct.float16)               # 128-element tile of 1.0
    filled = ct.full((32, 32), 3.14, dtype=ct.float32)       # 32x32 tile of 3.14
    seq    = ct.arange(8, dtype=ct.int32)                    # [0, 1, 2, 3, 4, 5, 6, 7]
```

## 2.4.5. 编译期常量

Tile 编译器会针对每一种 Tile 形状、数据类型及其他结构化参数的组合生成特化机器码。因此，凡是影响代码生成的数值都必须在编译期已知——尤其是 Tile 的形状与数据类型。2.4.4 节直接使用字面量指定了形状与类型（如 `ct.zeros((64, 64), dtype=ct.float32)` 与 `ct::tile<int, ct::shape<8>>`），但形状同样可以通过核函数接口作为编译期已知值传入，具体做法见下文。

### 2.4.5.1. Python 中的 `Constant[T]`

在核函数参数上使用 `ct.Constant[T]` 类型注解，可将该参数标记为**常量嵌入（Constant-Embedded）**。这意味着核函数体内对该参数的每一次引用，其行为都等同于直接在该处写下了对应的字面量值。类型参数 `T` 是可选的：不带类型参数的 `ct.Constant` 可嵌入任意类型的常量。最常见的用法是将 `ct.Constant[int]` 标注于驱动 Tile 形状和循环边界的整型参数上。

**Python**

```python
import cuda.tile as ct

@ct.kernel
def my_kernel(TILE: ct.Constant[int]):
    # TILE is constant-embedded: wherever TILE appears, the compiler sees its
    # literal value (e.g., 128) and generates specialized code. Here TILE drives
    # the shape of a factory-built tile.
    zeros = ct.zeros((TILE,), dtype=ct.float32)
```

### 2.4.5.2. C++ 中的 `integral_constant` 与 `_ic` 字面量

在 CUDA Tile C++ 中，编译期数值通过 `ct::integral_constant` 表达，它将整型数值本身编码进 C++ 类型中。`ct::literals` 命名空间提供的 `_ic` 自定义字面量后缀是一种简洁写法：例如 `0_ic` 会生成一个 `ct::integral_constant<0>` 类型的值。

所有接受编译期数值的 API 都同时支持**非类型模板参数（Non-Type Template Parameter，NTTP）形式**与 **`_ic` 字面量值形式**。例如，`ct::cat` 沿指定轴拼接两个 Tile，该轴索引必须在编译期已知。下面两行代码以相同的编译期轴调用 `ct::cat`，区别仅在于编译期常量的书写位置：

**C++**

```cpp
#include "cuda_tile.h"

__tile__ void concat_demo() {
    namespace ct = cuda::tiles;
    using namespace ct::literals;

    using T = ct::tile<int, ct::shape<4, 8>>;
    T lhs = ct::full<T>(0);
    T rhs = ct::full<T>(1);

    auto a = ct::cat<0>(lhs, rhs);     // NTTP form
    auto b = ct::cat(lhs, rhs, 0_ic);  // _ic form
}
```

`_ic` 字面量还广泛出现在另一类场景中：`ct::extents` 与 `ct::shape` 均提供 NTTP 形式（如 `ct::extents<std::uint32_t, 4, 8>`）和花括号构造形式（Brace Form）。与 NTTP 形式不同，花括号形式允许传入运行期变量——当一个或多个维度仅在核函数启动时才确定时，使用 `_ic` 字面量表达编译期维度，用普通变量表达运行期维度。`ct::tensor_span` 与 `ct::partition_view` 等 Tile 空间 API（见 2.4.6.1 节）正是通过这种形式封装混合维度的数组：

**C++**

```cpp
auto shape2d = ct::extents{8_ic, length};  // 8 is compile-time; length is runtime
```

总而言之，凡是值形式（Value-Form）API 参数需要编译期常量之处——无论是 `ct::cat` 的拼接轴，还是 `extents` 与 `shape` 的维度分量——`_ic` 字面量都是统一的简洁写法。

## 2.4.6. 加载与存储 Tile

如 1.2.2.3.1 节初次引入的那样，CUDA Tile 编程模型中有两类核心内存对象：**数组（Array）**与 **Tile**。数组是驻留在全局内存中、对 Tile 核函数的所有块均可见的多维元素容器；Tile 同样是多维元素容器，但它是单个 CUDA Tile 块私有的局部对象，通常对应于数组的一个元素子集。本节介绍如何将数据从数组加载到 Tile 中以供计算，以及如何将 Tile 写回数组。

下文将涵盖两种加载与存储 Tile 的方式：

- **Tile 空间加载与存储（Tile-Space Loads and Stores）**：通过视图对象（View Object）以 Tile 空间坐标进行读写，视图预先规定了数组元素到 Tile 的规则映射模式。
- **聚集与散射（Gather and Scatter）**：使用索引 Tile 或指针 Tile 显式指明每个 Tile 元素在数组中的源地址或目标地址。

<div class="callout" markdown="1">
**性能提示**：在支持的硬件上，编译器可以将 Tile 空间加载/存储直接降级（Lower）为**张量内存加速器（TMA）**硬件指令，其吞吐显著高于逐元素 Gather/Scatter。（C++ 侧的配套要求请参见 2.4.12 节“C++ 性能优化建议”。）
</div>

在加载操作中，开发者需要明确越界（Out-of-Bounds，OOB）元素应取得什么值；对于存储操作，越界写入在 Python 中默认会被静默丢弃，在 C++ 中使用掩码（Masked）变体时同样会被静默丢弃。

### 2.4.6.1. Tile 空间加载与存储

使用 Tile 空间加载时，首先需要创建一个视图对象，声明数组如何被划分为由 Tile 尺寸区域构成的网格。这种映射关系称为 **Tile 空间（Tile-Space）**，Tile 核函数可以按 Tile 空间索引每次加载或存储其中一个区域。

Tile 空间加载的核心概念是数组的 **Tile 视图（Tiled View）**，它定义了数组元素向指定尺寸 Tile 的映射规则。图 19 展示了其中的**分区视图（Partition View）**——一种 Tile 彼此互不重叠、且 Tile 之间没有任何空隙的 Tile 空间划分。

![Tile 空间索引示意图：10×16 的二维数组按 2×4 的 Tile 划分为 5×4 的 Tile 网格](/assets/images/cutile-tile-space-indexing.png)

*图 19：分区视图的 Tile 空间索引。形状为 `(10, 16)` 的二维数组按形状为 `(2, 4)` 的 Tile 进行划分，得到形状为 `(5, 4)` 的 Tile 网格。每个单元格标注其 Tile 空间索引 `(i, j)`。高亮显示的 Tile 空间索引 `(1, 2)` 覆盖了原始数组中从 `(2, 8)` 到 `(3, 11)` 的元素索引区域。*

当数组维度无法被 Tile 尺寸整除时，在一个或多个维度上跨越数组边界的 Tile 将只被部分填充。开发者可以显式指定加载此类边界 Tile 时的行为，详见 2.4.6.1.3 节。

分区视图只是可定义在数组上的多种 Tile 空间之一。两种语言均还支持另外两类 Tile 空间：

- **跨步视图**：由固定步长分隔的定形数据块，块之间可以存在空隙或重叠。C++ 中称为 `ct::strided_view`；Python 中通过向 `Array.tiled_view` 传入 `traversal_steps` 参数构造。
- **聚集/散射视图**：沿某一维度由元素索引 Tile 挑选数据块，用于 2.4.6.2 节所述的不规则访存模式。C++ 中称为 `ct::gather_scatter_view`；Python 中通过 `ct.load_advanced_indexing` 和 `ct.store_advanced_indexing` 实现。

本章仅演示分区视图（也是 Python 中 `Array.tiled_view` 的默认行为）。其余视图类型请参阅各语言的 API 参考手册（CUDA Tile C++ API Reference、cuTile Python Tiled Views 与 Advanced Indexing）。

#### 2.4.6.1.1. 分区视图的加载与存储

结构化的 Tile 空间加载是在全局内存与 Tile 之间搬运数据的首选方式。核函数需先构建定义 Tile 空间的视图对象，再通过 Tile 空间索引逐块加载或存储。

在 C++ 中，分区视图分两步构造：

1. `ct::tensor_span`：将裸指针与 `ct::extents` 绑定，赋予裸指针多维张量结构。
2. `ct::partition_view`：将张量跨度划分为固定尺寸的 Tile 网格，并暴露操作于 Tile 空间坐标的 `.load(idx...)` 与 `.store(tile, idx...)` 方法。

在 Python 中，`Array.tiled_view(tile_shape)` 返回一个按给定形状划分数组的 `TiledView` 对象，其 `.load(index)` 与 `.store(index, tile)` 方法接受 Tile 空间索引，与 C++ 的 `partition_view` 直接对应。

<div class="callout" markdown="1">
**注意**：本章的 C++ 示例均对指针参数标注了 `__restrict__`，并在核函数体顶部调用 `ct::assume_aligned(ptr, 16_ic)`。这些是至关重要的性能标注，将在 2.4.12 节详细阐述。数字字面量后的 `_ic` 后缀（如 `128_ic`、`8_ic`）将其标记为编译期常量（见 2.4.5 节）。
</div>

**C++**

```cpp
__tile_global__ void vec_add(float* __restrict__ a, float* __restrict__ b, float* __restrict__ out) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;

    a   = ct::assume_aligned(a,   16_ic);
    b   = ct::assume_aligned(b,   16_ic);
    out = ct::assume_aligned(out, 16_ic);

    // Step 1: attach a shape to each raw pointer. 128_ic marks 128 as a compile-time constant.
    auto aSpan = ct::tensor_span{a,   ct::extents{128_ic}};
    auto bSpan = ct::tensor_span{b,   ct::extents{128_ic}};
    auto oSpan = ct::tensor_span{out, ct::extents{128_ic}};

    // Step 2: partition each span into a tile space of fixed 8-element tiles.
    auto aView = ct::partition_view{aSpan, ct::shape{8_ic}};
    auto bView = ct::partition_view{bSpan, ct::shape{8_ic}};
    auto oView = ct::partition_view{oSpan, ct::shape{8_ic}};

    int  bx    = ct::bid().x;             // this block's tile-space index along .x
    auto aTile = aView.load(bx);          // pick the bx-th tile of a
    auto bTile = bView.load(bx);
    oView.store(aTile + bTile, bx);       // write the tile back at the bx-th position of out
}
```

**Python**

```python
@ct.kernel
def vec_add(a, b, c, TILE: ct.Constant[int]):
    a_view = a.tiled_view((TILE,))
    b_view = b.tiled_view((TILE,))
    c_view = c.tiled_view((TILE,))

    bid = ct.bid(0)
    a_tile = a_view.load((bid,))
    b_tile = b_view.load((bid,))
    c_view.store((bid,), a_tile + b_tile)
```

#### 2.4.6.1.2. Python 单次调用式加载与存储

Python 还额外提供了一种无需显式创建视图对象的单次调用形式，在每次加载或存储时内联传入 Tile 形状：`ct.load(array, index, shape)` 从指定 Tile 空间索引读取给定形状的 Tile；`ct.store(array, index, tile)` 执行对应的写回操作。

`ct.load`/`ct.store` 与 `Array.tiled_view` 表达的是完全相同的 Tile 空间访存模式，区别仅在于 Tile 形状绑定在哪里：`Array.tiled_view` 将形状一次性绑定到视图对象上；`ct.load`/`ct.store` 则在每次调用处内联提供形状。当同一划分方案在多次加载与存储之间复用时，推荐使用 `tiled_view`；当单次独立加载更追求简洁时，使用 `ct.load`/`ct.store`。

**Python**

```python
@ct.kernel
def vec_add(a, b, c, TILE: ct.Constant[int]):
    bid = ct.bid(0)                                    # this block's tile-space index along axis 0
    a_tile = ct.load(a, index=(bid,), shape=(TILE,))   # (index, shape) = pick the bid-th TILE-sized region of a
    b_tile = ct.load(b, index=(bid,), shape=(TILE,))
    ct.store(c, index=(bid,), tile=a_tile + b_tile)    # write the tile back to the bid-th region of c
```

#### 2.4.6.1.3. Tile 空间边界处理

在 C++ 中，`partition_view` 提供无掩码（Unmasked）与掩码（Masked）两类变体：

- `.load(idx...)` / `.store(tile, idx...)`：假设整个 Tile 完全处于数组边界之内；若发生部分越界访问，属于**未定义行为（Undefined Behavior）**。
- `.load_masked(idx...)` / `.store_masked(tile, idx...)`：安全处理部分越界的边缘 Tile：
  - `.load_masked()` 默认以 `0` 填充越界位置，也可选用其他填充模式（例如浮点 Tile 的 `NaN`）。
  - `.store_masked()` 静默丢弃所有越界写入。

当数组长度能被 Tile 尺寸整除时，优先使用无掩码版本；当必须处理边界条件时，即使是对完全处于边界内的 Tile，也可以统一调用掩码版本。

下面也是本指南中首个数组维度为**运行期值**的 C++ 示例：`ct::extents{N}` 接受运行期维度，且 `ct::extents` 支持任意编译期（`_ic`）与运行期值的组合，因此张量跨度与分区视图能够封装尺寸直到核函数启动时才确定的数组。

在 Python 中，`ct.load` 接受 `padding_mode` 参数以控制越界元素的填充值。最常用的两种模式为：

- `PaddingMode.UNDETERMINED`（默认）：越界元素的具体数值由底层实现决定。该加载仍然会执行边界检查，因此绝不会读取数组外的内存；只是越界通道（Lane）收到的值未指定。这适用于后续计算不会读取越界通道的场景。
- `PaddingMode.ZERO`：越界元素统一填充为 `0`。

对于存储操作，`ct.store` 不需要 `padding_mode` 参数：它默认对 Tile 执行边界检查，并静默丢弃越界位置的写入。同样规则也适用于 `tiled_view`，后者在创建视图时即固定其 `padding_mode`。

`ct.load` 与 `ct.store` 还接受默认为 `True` 的 `check_bounds` 参数。如果说 `padding_mode` 决定了越界通道里装入什么值，那么 `check_bounds` 则决定了**是否执行边界检测本身**：当设为 `check_bounds=False` 时，超出数组边界的访问属于未定义行为，可能会读取或覆写相邻内存。它是 C++ 无掩码 `.load()` / `.store()` 在 Python 中的直接对应物，使用建议也完全相同。`TiledView.load` 与 `TiledView.store` 同样支持该关键字参数。

**C++**

```cpp
__tile_global__ void edge_safe(float* __restrict__ in, float* __restrict__ out, int N) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;

    in  = ct::assume_aligned(in,  16_ic);
    out = ct::assume_aligned(out, 16_ic);

    // ct::extents{N} uses a runtime dimension; 128_ic stays compile-time.
    auto inView  = ct::partition_view{ct::tensor_span{in,  ct::extents{N}}, ct::shape{128_ic}};
    auto outView = ct::partition_view{ct::tensor_span{out, ct::extents{N}}, ct::shape{128_ic}};

    int  bx   = ct::bid().x;
    auto tile = inView.load_masked(bx);    // masked load: OOB lanes default to 0
    outView.store_masked(tile, bx);        // masked store: OOB writes silently discarded
}
```

**Python**

```python
@ct.kernel
def edge_safe(arr_in, arr_out, TILE: ct.Constant[int]):
    bid = ct.bid(0)
    tile = ct.load(arr_in, index=(bid,), shape=(TILE,),
                   padding_mode=ct.PaddingMode.ZERO)   # OOB lanes of a partial edge tile become 0
    ct.store(arr_out, index=(bid,), tile=tile)         # OOB writes are silently discarded
```

在上述 C++ 核函数中，`.load_masked()` 与 `.store_masked()` 负责处理部分越界的边缘 Tile；而在 Python 核函数中，`PaddingMode.ZERO` 确保边缘 Tile 补零，带默认边界检查的 `ct.store` 则静默丢弃超出数组范围的写操作。关于所有填充模式、掩码选项与填充值的完整清单，请参考对应语言的 API 文档（CUDA Tile C++ View Padding、cuTile Python Padding Modes）。

<div class="callout" markdown="1">
**重要约束**：加载或存储一个**完全落在数组外部**的 Tile 属于未定义行为。本节讨论的边界处理仅适用于在一个或多个维度上**部分越界**的 Tile。
</div>

### 2.4.6.2. 聚集与散射（Gather and Scatter）

2.4.6.1 节的 Tile 空间加载依赖分区视图，定义了规则的、按块对齐的数组划分。但当访存模式是不规则或数据依赖的（例如查找表或置换操作）时，**聚集（Gather）与散射（Scatter）**允许按任意索引或地址，从数组中非均匀、非连续的元素加载 Tile 或将其写回数组。

Gather 与 Scatter 操作在 C++ 和 Python 中的写法略有差异：

- **Python**：将整型索引 Tile 传给 `ct.gather()` / `ct.scatter()`，内置自动边界检查。
- **C++**：将**指针 Tile** 传给 `ct::load()` / `ct::store()`，并通过接受布尔掩码 Tile 的掩码变体 `ct::load_masked()` 与 `ct::store_masked()` 处理数组边界。

在 C++ 中，Gather 与 Scatter 通过构造一个“每个元素对应一个指针”的指针 Tile，再将其传给 `ct::load()` 或 `ct::store()` 实现。**标量指针与整型 Tile 之间的算术运算会逐元素执行，生成一个指针 Tile**——这是 C++ 中构造 Gather/Scatter 索引地址的标准惯用法。

在 Python 中，`ct.gather` 加载索引 Tile 中每个索引对应的元素。边界检查默认开启：越界索引返回填充值（默认为 `0`，可通过 `padding_value=` 配置），也可以用 `check_bounds=False` 关闭。`ct.scatter` 按每个索引写入一个值；越界写入会被静默丢弃，同样支持 `check_bounds=False`。

**C++**

```cpp
__tile_global__ void vec_add_gather(int* __restrict__ a, int* __restrict__ b, int* __restrict__ out) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;
    using i32x8 = ct::tile<int, ct::shape<8>>;

    a   = ct::assume_aligned(a,   16_ic);
    b   = ct::assume_aligned(b,   16_ic);
    out = ct::assume_aligned(out, 16_ic);

    int bx       = ct::bid().x;
    auto offsets = 8 * bx + ct::iota<i32x8>();   // element-level offsets, one per lane

    // scalar pointer + int tile = tile of pointers (one pointer per offset).
    auto aPtrs = a + offsets;
    auto bPtrs = b + offsets;

    auto aTile = ct::load(aPtrs);                // gather: one load per pointer
    auto bTile = ct::load(bPtrs);
    ct::store(out + offsets, aTile + bTile);     // scatter: one store per pointer
}
```

**Python**

```python
@ct.kernel
def vec_add_gather(a, b, c, TILE: ct.Constant[int]):
    bid = ct.bid(0)
    indices = bid * TILE + ct.arange(TILE, dtype=ct.int32)   # one element index per lane

    a_tile = ct.gather(a, indices)                           # load a[indices[i]] per lane
    b_tile = ct.gather(b, indices)
    ct.scatter(c, indices, a_tile + b_tile)                  # store one value per index into c
```

#### 2.4.6.2.1. Gather 与 Scatter 的边界处理

Gather 与 Scatter 操作的边界处理遵循不同于 Tile 空间视图的规则。

在 Python 中，`ct.gather` 与 `ct.scatter` 默认是边界安全的：越界读取返回填充值（默认为 `0`），越界写入被静默丢弃。当你能严格证明所有索引均在合法范围内时，可以关闭边界检查，但一旦发生越界访问即构成未定义行为。可选掩码与填充值参数详见 API 参考手册（CUDA Tile C++ Load Operations、cuTile Python Load/Store Operations）。

在 C++ 中，边界检查**不是自动的**。开发者需显式构造一个布尔掩码 Tile（例如将偏移量与数组长度比较），再将其传给 `ct::load_masked` 或 `ct::store_masked`：

**C++**

```cpp
__tile_global__ void gather_safe(int* __restrict__ arr, int* __restrict__ out, int N) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;
    using i32x8 = ct::tile<int, ct::shape<8>>;

    arr = ct::assume_aligned(arr, 16_ic);
    out = ct::assume_aligned(out, 16_ic);

    int bx       = ct::bid().x;
    auto offsets = 8 * bx + ct::iota<i32x8>();   // element-level offsets, one per lane
    auto mask    = offsets < N;                  // boolean tile: true where the offset is in-bounds

    auto ptrs = arr + offsets;                   // tile of pointers, one per offset
    auto tile = ct::load_masked(ptrs, mask, 0);  // masked lanes get the pad value 0
    ct::store_masked(out + offsets, tile, mask); // masked lanes are skipped on the store
}
```

## 2.4.7. 控制流

从开发者的视角看，每个 Tile 块沿着**单一控制流路径**执行。条件表达式和循环边界由标量值驱动，而控制流主体内的 Tile 操作则由编译器自动分发到硬件线程上。

并非所有通用控制流结构都受支持。例如，Tile 代码中不允许在循环体内部执行 `return`。完整限制列表请参阅对应语言的 API 参考手册（CUDA Tile C++ General Principles、cuTile Python Control Flow）。

### 2.4.7.1. 循环

迭代遍历数组中的各个 Tile 并依次处理是极为常见的模式。

在 C++ 中，`ct::irange` 表示一个前向递增整数区间，从下界开始直至（不含）上界，并可指定可选步长。使用 `ct::irange` 能够向编译器暴露结构化的迭代边界信息，有助于编译器应用更深层次的代码优化。要使该优化生效，循环变量必须通过基于 `ct::irange` 的范围 `for`（Range-For）表达式绑定。

在 Python 中，内置的 `range()`、`for`、`while` 以及嵌套循环在 Tile 代码中均受原生支持。

步长（Step）参数必须严格为正数；**不支持负步长区间**。

下面两个单块核函数将一维数组中的所有 Tile 累加求和：

**C++**

```cpp
__tile_global__ void tile_sum(float* __restrict__ arr, float* __restrict__ out, int num_tiles) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;
    using f32x8 = ct::tile<float, ct::shape<8>>;

    arr = ct::assume_aligned(arr, 16_ic);
    out = ct::assume_aligned(out, 16_ic);

    auto inView  = ct::partition_view{ct::tensor_span{arr, ct::extents{8 * num_tiles}},
                                      ct::shape{8_ic}};
    auto outView = ct::partition_view{ct::tensor_span{out, ct::extents{8_ic}},
                                      ct::shape{8_ic}};

    auto acc = ct::full<f32x8>(0.0f);
    // range-for over ct::irange gives the compiler structured iteration bounds.
    for (auto k : ct::irange(0, num_tiles)) {
        auto tile = inView.load(k);
        acc = acc + tile;                               // accumulate the k-th tile into acc
    }
    outView.store(acc, 0);                              // write the final result as the 0-th tile of out
}
```

**Python**

```python
@ct.kernel
def tile_sum(arr, out, TILE: ct.Constant[int], N_TILES: ct.Constant[int]):
    # Intended grid: (1,) -- a single block sums all tiles of arr.
    acc = ct.zeros((TILE,), dtype=ct.float32)
    for k in range(N_TILES):                            # range() works natively in tile code
        tile = ct.load(arr, index=(k,), shape=(TILE,))
        acc = acc + tile                                # accumulate the k-th tile into acc
    ct.store(out, index=(0,), tile=acc)                 # write the final result as the 0-th tile of out
```

### 2.4.7.2. 条件分支

标准的 `if` / `else` 条件语句可以照常使用。由于每个块遵循单一标量控制流路径，SIMT 编程中需要重点关注的 **Warp 内分支发散（Branch Divergence）问题在 Tile 核函数中并不适用**。

**C++**

```cpp
__tile_global__ void conditional_load(float* __restrict__ arr, float* __restrict__ out, int N) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;
    using f32x8 = ct::tile<float, ct::shape<8>>;

    arr = ct::assume_aligned(arr, 16_ic);
    out = ct::assume_aligned(out, 16_ic);

    auto inView  = ct::partition_view{ct::tensor_span{arr, ct::extents{N}}, ct::shape{8_ic}};
    auto outView = ct::partition_view{ct::tensor_span{out, ct::extents{N}}, ct::shape{8_ic}};

    int bx   = ct::bid().x;
    int nb_x = ct::num_blocks().x;

    auto tile = ct::full<f32x8>(0.0f);    // default for the last-block branch
    // Scalar condition -> one control-flow path per block; no divergence to reason about.
    if (bx < nb_x - 1) {
        tile = inView.load(bx);           // all blocks except the last
    }
    outView.store_masked(tile, bx);       // masked to handle a potentially partial final tile
}
```

**Python**

```python
@ct.kernel
def conditional_load(arr, out, TILE: ct.Constant[int]):
    bid = ct.bid(0)
    # Scalar condition -> one control-flow path per block; no divergence to reason about.
    if bid < ct.num_blocks(0) - 1:
        tile = ct.load(arr, index=(bid,), shape=(TILE,))    # all blocks except the last
    else:
        tile = ct.zeros((TILE,), dtype=ct.float32)          # last block: emit zeros
    ct.store(out, index=(bid,), tile=tile)
```

## 2.4.8. 逐元素算术与广播

Tile 支持标准的逐元素算术运算。当两个操作数形状不同但相互兼容时，较小的操作数会先广播（Broadcast）至匹配形状，然后再执行运算。

### 2.4.8.1. 广播规则

广播遵循 NumPy 语义：标量会被复制到整个 Tile 的每个元素上；长度为 1 的单一维度（Singleton Dimension）会被拉伸以匹配另一操作数的对应维度；较低秩（Rank）的操作数会右对齐到较高秩操作数的尾部维度，缺失的前导维度视为长度 1。若两个对应维度既均不为 1 又不相等，则该运算是非良构的（Ill-Formed）。

以下示例在同一次加法中同时触发了**秩提升（Rank Promotion）**与**单一维度拉伸**：形状为 $8 \times 2$ 的 2 阶 Tile 首先提升为 $1 \times 8 \times 2$，再与形状为 $4 \times 1 \times 2$ 的 3 阶 Tile 广播至公共形状 $4 \times 8 \times 2$。

**C++**

```cpp
auto x = ct::iota<ct::tile<int, ct::shape<8, 2>>>();      // 8x2   (rank 2)
auto y = ct::iota<ct::tile<int, ct::shape<4, 1, 2>>>();   // 4x1x2 (rank 3)
auto z = x + y;                                           // x promoted to 1x8x2, then broadcasts to 4x8x2
```

**Python**

```python
x = ct.full((8, 2),    3, dtype=ct.int32)   # 8x2   (rank 2)
y = ct.full((4, 1, 2), 5, dtype=ct.int32)   # 4x1x2 (rank 3)
z = x + y                                    # x promoted to 1x8x2, then broadcasts to 4x8x2
```

### 2.4.8.2. 算术运算符

所有受支持的算术运算符均逐元素作用于 Tile，并返回广播后形状的新 Tile。标量与 Tile 运算时，标量广播至每个元素。当操作数类型不同时，优先保留更多信息的类型：

- **Tile 与 Tile 组合**：结果 Tile 采用精度更高或表示范围更广的类型。例如：
  - `int + float` 得到 `float`
  - `int16 + int32` 得到 `int32`
- **标量与 Tile 组合**：当标量类型可由 Tile 的元素类型无损表示时（例如整型字面量 `2` 与 `int` Tile 运算，或 `2.0f` 与 `float` Tile 运算），运算直接保持在 Tile 的元素类型中进行。但当标量必须发生窄化（Narrowing）才能放进 Tile 元素类型时（例如字面量 `2.5` 与 `int` Tile 运算），两种语言的行为不同：
  - **Python** 会将结果提升至能同时容纳两者的类型；
  - **C++** 将该表达式视为非法（编译报错）。

下面两段代码展示了标量与 Tile 混合运算的这一语言差异：

**C++**

```cpp
using i32x8 = ct::tile<int, ct::shape<8>>;
i32x8 x = ct::full<i32x8>(3);

x + 2;       // OK - int literal matches int tile element type
x + 2.5;     // ill-formed - 2.5 would narrow to int
```

**Python**

```python
x = ct.full((8,), 3, dtype=ct.int32)

x + 2          # int32 - int literal matches int32 tile dtype
x + 2.5        # float32 - result promoted to hold both
```

工程实践中，应尽量让标量字面量的类型与 Tile 元素类型保持一致；若确实需要不同精度，请显式执行类型转换。同样的规则也适用于核函数中对已加载 Tile 的运算：

**C++**

```cpp
__tile_global__ void elementwise(float* __restrict__ a, float* __restrict__ b, float* __restrict__ out, int N) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;

    a   = ct::assume_aligned(a,   16_ic);
    b   = ct::assume_aligned(b,   16_ic);
    out = ct::assume_aligned(out, 16_ic);

    auto aView = ct::partition_view{ct::tensor_span{a,   ct::extents{N}}, ct::shape{8_ic}};
    auto bView = ct::partition_view{ct::tensor_span{b,   ct::extents{N}}, ct::shape{8_ic}};
    auto cView = ct::partition_view{ct::tensor_span{out, ct::extents{N}}, ct::shape{8_ic}};

    int  bx = ct::bid().x;
    auto x  = aView.load(bx);
    auto y  = bView.load(bx);
    // 2.0f matches the float tiles' element type, so no narrowing conversion is required.
    // The scalar is broadcast across every element; + then runs elementwise.
    auto z  = 2.0f * x + y;
    cView.store(z, bx);
}
```

**Python**

```python
@ct.kernel
def elementwise(a, b, c, TILE: ct.Constant[int]):
    bid = ct.bid(0)
    x = ct.load(a, index=(bid,), shape=(TILE,))
    y = ct.load(b, index=(bid,), shape=(TILE,))
    # 2.0 is a loosely typed float constant; with float tiles, the result stays float.
    # Scalars are broadcast across every element of the tile, then + runs elementwise.
    z = 2.0 * x + y
    ct.store(c, index=(bid,), tile=z)
```

当需要对舍入模式（Rounding Mode）或次正规数（Subnormal）处理进行显式控制时，CUDA Tile API 为逐元素算术（如 `ct.add`、`ct::add`）和超越函数（如 `exp`、`tanh`）都提供了暴露相应选项的数学函数接口。

## 2.4.9. Tile 原语

前文介绍的工厂函数（2.4.4 节）、加载与存储（2.4.6.1 节）以及逐元素算术（2.4.8 节）都属于 **Tile 原语（Tile Primitives）**——即内置于语言本身的操作。开发者以 Tile 粒度书写这些原语，编译器负责将其映射到硬件指令，并在硬件支持时自动调度至 Tensor Core。本节介绍 CUDA Tile 提供的其他核心原语。

### 2.4.9.1. 矩阵乘法

两个 Tile 之间的矩阵乘法，是实现两个全局数组间分块矩阵乘法（GEMM）的基石。CUDA Tile 提供两种 Tile 矩阵乘法形式：纯矩阵乘法（`matmul`），写作 `a @ b`；以及**矩阵乘加（`mma`）**，即 `a @ b + acc`。在 `mma` 中，累加器 `acc` 负责将部分积从一个 $K$ 维分块传递到下一个 $K$ 维分块，这在分块矩阵乘法的内层循环中尤为高效。`matmul` 与 `mma` 均支持 2D 矩阵乘法和 3D 批量矩阵乘法（Batched Matmul），也支持操作数与累加器之间的混合精度。具体的秩与元素类型约束见对应 API 手册（CUDA Tile C++ Matrix Multiplication、cuTile Python Matmul）。

如下方核函数所示，一种常见工程范式是：无论输入精度如何，统一在 FP32 中累加，写回时再转换为输出数组的数据类型。在 Python 中通过传入 FP32 类型的 `acc` 调用 `ct.mma(a, b, acc)`；在 C++ 中通过显式声明 FP32 累加器类型调用 `ct::mma(a, b, acc)`。$K$ 维循环迭代 $\lceil K / t_k \rceil$ 次，确保覆盖矩阵 $A$ 的右边界与矩阵 $B$ 的下边界；部分越界的 $K$ 维分块在加载时补零（Python 使用 `PaddingMode.ZERO`，C++ 使用 `.load_masked()`），而输出矩阵 $C$ 在 $M/N$ 方向上的部分越界边缘块则由存储端的越界丢弃机制处理（Python 使用 `ct.store`，C++ 使用 `.store_masked()`）。

**C++**

```cpp
__tile_global__ void gemm(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C,
                          std::size_t M, std::size_t K, std::size_t N) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;
    using f32_acc = ct::tile<float, ct::shape<32, 32>>;

    A = ct::assume_aligned(A, 16_ic);
    B = ct::assume_aligned(B, 16_ic);
    C = ct::assume_aligned(C, 16_ic);

    constexpr auto tm = 32_ic;
    constexpr auto tn = 32_ic;
    constexpr auto tk = 16_ic;

    auto aView = ct::partition_view{ct::tensor_span{A, ct::extents{M, K}}, ct::shape{tm, tk}};
    auto bView = ct::partition_view{ct::tensor_span{B, ct::extents{K, N}}, ct::shape{tk, tn}};
    auto cView = ct::partition_view{ct::tensor_span{C, ct::extents{M, N}}, ct::shape{tm, tn}};

    auto [bx, by, bz] = ct::bid();
    auto acc = ct::full<f32_acc>(0.0f);                 // FP32 accumulator

    std::size_t num_k = (K + tk - 1) / tk;
    for (auto k : ct::irange(std::size_t{0}, num_k)) {
        acc = ct::mma(aView.load_masked(bx, k),         // zero-pad partial K-tile
                      bView.load_masked(k, by),
                      acc);                             // acc += a @ b
    }
    cView.store_masked(acc, bx, by);                    // drop OOB edge lanes
}
```

**Python**

```python
@ct.kernel
def gemm(A, B, C,
         tm: ct.Constant[int], tn: ct.Constant[int], tk: ct.Constant[int]):
    bx, by = ct.bid(0), ct.bid(1)
    num_k  = ct.num_tiles(A, axis=1, shape=(tm, tk))    # number of K-tiles

    acc = ct.full((tm, tn), 0, dtype=ct.float32)        # FP32 accumulator
    for k in range(num_k):
        a = ct.load(A, index=(bx, k), shape=(tm, tk),
                    padding_mode=ct.PaddingMode.ZERO)   # zero-pad partial K-tile
        b = ct.load(B, index=(k, by), shape=(tk, tn),
                    padding_mode=ct.PaddingMode.ZERO)
        acc = ct.mma(a, b, acc)                         # acc += a @ b

    ct.store(C, index=(bx, by), tile=acc.astype(C.dtype))  # cast + store
```

### 2.4.9.2. 归约与扫描

**归约（Reduction）**用于将一个 Tile 折叠为单个标量或一行标量。计算 Softmax 的分母、LayerNorm 的均值与方差，或注意力机制得分的最大值，都会用到归约操作。

需要第一时间牢记的关键差异在于**输出形状**：Python 默认会丢弃被归约的轴（传入 `keepdims=True` 则保留为长度 `1`）；而 C++ 始终保留该轴，维持 Tile 的原始秩不变。下面两段代码均对一个 $2 \times 4$ 的 Tile 沿第 1 轴求和，直观体现了两者在输出形状上的差别：

**C++**

```cpp
using namespace ct::literals;
using i32x2x4 = ct::tile<int, ct::shape<2, 4>>;

auto x = ct::iota<i32x2x4>();                         // [[0,1,2,3],[4,5,6,7]]
auto row_sums = ct::sum(x, 1_ic);                     // shape (2, 1) - axis kept
// row_sums == [[6], [22]]
```

**Python**

```python
x   = ct.arange(8, dtype=ct.int32).reshape((2, 4))    # [[0,1,2,3],[4,5,6,7]]
s   = ct.sum(x, axis=1)                               # shape (2,)    - axis dropped
s_k = ct.sum(x, axis=1, keepdims=True)                # shape (2, 1)  - axis kept
# s == [6, 22];  s_k == [[6], [22]]
```

**扫描（Scan）**是归约的累积运行版本，沿指定轴生成逐步累加的序列结果。例如，前缀和（`cumsum`）的输出与输入形状完全相同，其中沿指定轴的每个索引位置等于从起始位置到该索引（含）为止所有元素的和。各语言支持的完整归约与扫描算子集合请查阅 API 手册（CUDA Tile C++ Reductions and Scans、cuTile Python Reductions and Scans）。

### 2.4.9.3. 转置与维度重排

两个相关原语可在不修改元素数值的前提下重新排列 Tile 的轴顺序：`transpose` 交换两个轴，而 `permute` 执行任意轴重排。它们广泛出现在需要改变 Tile 逻辑布局的场景中，例如具象化矩阵乘法操作数的转置、在注意力计算块中交换行列，或在广播前对齐维度轴。

在 Python 中，对 2 阶 Tile 调用 `ct.transpose(x)` 会交换其两个轴；对更高阶 Tile，则需显式传入 `axis0` / `axis1` 参数。`ct.permute(x, axes)` 接受一个由目标轴索引组成的元组。在 C++ 中，`ct::transpose(x)` 交换前两个维度（保留其余尾部维度），而 `ct::permute(x, map)` 接受一个描述新轴顺序的 `ct::dimension_map`。

**C++**

```cpp
using namespace ct::literals;
using t2d = ct::tile<int, ct::shape<2, 4>>;
using t3d = ct::tile<int, ct::shape<2, 2, 2>>;

auto tx = ct::iota<t2d>();
auto ty = ct::transpose(tx);                                     // shape (4, 2)

auto tz = ct::iota<t3d>();
auto tw = ct::permute(tz, ct::dimension_map{2_ic, 0_ic, 1_ic});  // axes (0,1,2) -> (2,0,1)
```

**Python**

```python
tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
ty = ct.transpose(tx)                                            # shape (4, 2)

tz = ct.arange(8, dtype=ct.int32).reshape((2, 2, 2))
tw = ct.permute(tz, (2, 0, 1))                                   # axes (0,1,2) -> (2,0,1)
```

### 2.4.9.4. 逐元素选择

逐元素选择是条件运算的 Tile 形式：给定一个布尔 Tile 与两个操作数 Tile，输出的每个元素依据对应位置的布尔值从两个操作数中择一选取。条件 Tile 会广播至操作数形状；两个操作数的数据类型必须兼容（精确规则见 API 参考手册：CUDA Tile C++ Select、cuTile Python Selection）。Python 中写作 `ct.where(cond, x, y)`，C++ 中写作 `ct::select(cond, lhs, rhs)`。

**C++**

```cpp
using namespace ct::literals;
auto cond = ct::iota<ct::tile<int, ct::shape<4>>>() < 2;   // {T, T, F, F}
auto t    = ct::full<ct::tile<float, ct::shape<4>>>( 1.0f);
auto f    = ct::full<ct::tile<float, ct::shape<4>>>(-1.0f);
auto r    = ct::select(cond, t, f);                        // {1, 1, -1, -1}
```

**Python**

```python
cond    = ct.arange(4, dtype=ct.int32) < 2                 # [T, T, F, F]
x_true  = ct.full((4,),  1.0, dtype=ct.float32)
x_false = ct.full((4,), -1.0, dtype=ct.float32)
result  = ct.where(cond, x_true, x_false)                  # [1, 1, -1, -1]
```

### 2.4.9.5. 数学函数

常见的逐元素数学运算均以函数形式提供于 `ct` 命名空间中：

- `add`、`sub`、`mul`
- `truediv`、`floordiv`、`cdiv`
- `mod`
- `pow`
- `exp`、`exp2`、`log`、`log2`
- `sqrt`、`rsqrt`
- `sin`、`cos`、`tan`
- `sinh`、`cosh`、`tanh`
- `minimum`、`maximum`
- `negative`
- `floor`、`ceil`

每个函数都对输入 Tile 逐元素执行运算，并返回同形状的新 Tile；这些函数在 Tile 代码中也同样适用于标量。完整算子列表与精确定义请查阅 cuTile Python Math Operations 与 CUDA Tile C++ Math Operations 文档。

## 2.4.10. 原子内存操作

Tile 代码中有两类场景需要使用原子内存操作：

- **跨块竞争（Cross-block Contention）**：每个块产生一个局部结果，并通过原子操作将其合并到全局内存的共享位置中。
- **块内竞争（Intra-block Contention）**：同一个 Tile 中的多个元素写入同一个内存地址。

作用于 Tile 上的原子操作会对 Tile 的**每一个元素分别执行一次原子更新**。单个元素上的更新具有原子性，但**整个 Tile 调用并非作为一个整体原子执行**，且各元素原子操作的执行顺序是未指定的。

在 Python 中，原子操作沿用 `ct.gather` 与 `ct.scatter` 的约定，通过数组索引定位目标地址。可选参数用于控制边界检查、内存序（Memory Order）与线程作用域（Thread Scope）；默认配置（开启边界检查、`ACQ_REL` 内存序、设备级作用域）使常规调用只需传入数组、索引和更新值。此外，`TiledView` 还将归约类原子操作以实例方法暴露，命名带有 `atomic_store_` 前缀（例如 `TiledView.atomic_store_add(index, update)`）：这类方法按 Tile 空间索引寻址、**无返回值**，并在 PTX 层直接降级为硬件原子归约指令（`red`）。当无需读取更新前的旧值时，优先使用 `TiledView` 形式以获取更高性能。

在 C++ 中，原子自由函数接受指针与对应值：可以是单个裸指针与标量，也可以是指针 Tile 与值 Tile。内存序在调用点以编译期类型标签（Type Tag）传递，如 `ct::memory_order_relaxed_t{}`；线程作用域同样采用类型标签形式，省略时默认为系统级可见性（System-Wide Visibility）。

`ct::partition_view` 与 `ct::strided_view` 还以成员函数形式提供了归约型原子操作（`atomic_add`、`atomic_sub`、`atomic_and`、`atomic_or`、`atomic_xor`、`atomic_max` 和 `atomic_min`）。与 `.store()` 一致，它们通过 Tile 空间索引（而非指针）寻址，参数顺序为“值 Tile 在前、索引在后”。与返回旧值的自由函数不同，这些成员函数没有返回值。与 Python 相同，不需要旧值时应优先使用成员函数形式：它能降级为硬件归约指令，而基于指针 Tile 的自由函数则会逐元素生成独立原子操作。需要注意的是，`ct::gather_scatter_view` 不提供此类成员函数。

### 2.4.10.1. 跨块竞争

在下例中，多个并发执行的块都会向同一内存地址 `out` 写入，形成跨块竞争。若不使用原子操作，并行块之间的数据竞争将导致错误结果。由于该写入结果必须对同一设备上运行的所有块可见，示例指定了设备级线程作用域（C++ 中为 `ct::thread_scope_device_t{}`，Python 中默认为设备作用域）。Python 版本使用了 `TiledView.atomic_store_add`，因为每个块只需将局部和累加进 `out[0]`，无需获取旧值。

**C++**

```cpp
__tile_global__ void block_sum(int* __restrict__ arr, int* __restrict__ out, std::size_t N) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;
    constexpr auto TILE = 16_ic;

    arr = ct::assume_aligned(arr, 16_ic);
    out = ct::assume_aligned(out, 16_ic);

    auto aView = ct::partition_view{ct::tensor_span{arr, ct::extents{N}},
                                    ct::shape{TILE}};
    int bid = ct::bid().x;
    auto tile    = aView.load_masked(bid);        // partial final tile -> OOB lanes default to 0
    auto partial = ct::sum(tile, 0_ic);           // reduce to a 1-element tile

    ct::atomic_add(out, (int)partial,             // accumulate the scalar into out[0]
                   ct::memory_order_relaxed_t{},  // single-location accumulator -> relaxed suffices
                   ct::thread_scope_device_t{});  // visible across the device
}
```

**Python**

```python
@ct.kernel
def block_sum(arr, out, TILE: ct.Constant[int]):
    bid = ct.bid(0)
    # partial final tile -> OOB lanes default to 0
    tile    = ct.load(arr, index=(bid,), shape=(TILE,),
                      padding_mode=ct.PaddingMode.ZERO)
    partial = ct.sum(tile)                               # reduce to a scalar
    out.tiled_view((1,)).atomic_store_add((0,), partial)  # atomically accumulate into out[0]
```

### 2.4.10.2. 块内竞争

在下方的代码片段中，单个 Tile 内的所有元素都会原子累加到同一内存位置，形成块内竞争。

`ptrs` 中的每一个指针元素都指向同一地址 `slot`，由 `ct::iota<i32x16>()` 生成的 16 个元素逐一原子加到该地址存储的值上。这 16 次原子操作的执行顺序未定义（但由于加法满足交换律，最终总和不受影响）。由于竞争仅限于当前块内部，此处使用块级线程作用域 `ct::thread_scope_block_t{}` 声明其可见性仅需限于本线程块即可。

**C++**

```cpp
using i32x16 = ct::tile<int, ct::shape<16>>;

int* slot = /* pointer to the contended location */;

// 16 lanes all aim at the same address. Add is commutative, so the
// unspecified ordering doesn't affect this sum; block scope suffices
// since contention stays within one block.
auto ptrs = ct::full<ct::tile<int*, ct::shape<16>>>(slot);
ct::atomic_add(ptrs, ct::iota<i32x16>(),
            ct::memory_order_relaxed_t{},
            ct::thread_scope_block_t{});
```

<div class="callout" markdown="1">
**注意**：上述代码仅作机制演示之用。若要在一个块内将整个 Tile 求和为单个标量，应优先使用 2.4.9.2 节介绍的 Tile 归约操作（`ct::sum`）。
</div>

### 2.4.10.3. 支持的原子操作

Tile 代码支持多种按不同规则组合待写入值与内存原有值的原子操作：

- `atomic_and`：对待写入值与内存原值执行逐元素原子按位与。
- `atomic_or`：对待写入值与内存原值执行逐元素原子按位或。
- `atomic_xor`：对待写入值与内存原值执行逐元素原子按位异或。
- `atomic_max`：逐元素比较待写入值与内存原值，并将较大者存回内存。
- `atomic_min`：逐元素比较待写入值与内存原值，并将较小者存回内存。
- `atomic_add`：将待写入值累加到内存原值并存回内存。
- `atomic_sub`（仅限 C++）：从内存原值中减去待写入值并存回内存。
- `atomic_xchg`：将待写入值写入内存，并返回写入前内存中的旧值。
- `atomic_cas`（C++ 中为 `atomic_compare_exchange`）：逐元素比较内存当前值与期望值（Expected）；若匹配，则用目标值（Desired）替换内存中的值。

所有受支持原子内存操作的完整规范，请参见 CUDA Tile C++ API Reference 与 cuTile Python API Reference 的内存操作章节。

## 2.4.11. 优化提示（Optimization Hints）

**优化提示（Optimization Hint）**是附加在源码结构（如 Tile 核函数、加载/存储调用点等）上的元数据，用于指导编译器的代码生成策略。提示**不会改变程序语义**：无论添加、删除还是修改提示，核函数的编译与运行结果在逻辑上完全一致，因此可以安全地自由调优而不影响正确性；编译器也有权忽略任何提示。

所有优化提示都具有两项通用属性：

- **按结构粒度生效（Per-construct）**：提示仅作用于其附着的具体核函数或具体调用表达式，不影响周围其他代码。
- **可按架构分别指定（Per-architecture）**：同一提示可针对不同 GPU 架构设置不同值，也可设置一个适用于所有目标架构的统一值。

两种语言暴露提示的语法不同：

- **C++** 使用放置在对应声明或语句前的 C++ 属性（Attribute）。
- **Python** 使用 `@ct.kernel` 装饰器的关键字参数，以及单个内存操作调用点的关键字参数。

两种语言共享完全相同的提示种类与语义，详见 2.4.11.3 节。

### 2.4.11.1. C++：`cutile::hint` 属性

在 C++ 中，提示通过 `cutile::hint` 属性表达：

```cpp
[[ cutile::hint(arch, kind1=value1, kind2=value2, ...) ]]
```

第一个参数为目标架构，其整数编码遵循 `__CUDA_ARCH__` 宏的约定（例如 `900` 表示 `sm_90`，`1000` 表示 `sm_100`）；特殊值 `0` 表示**架构无关（Architecture-Agnostic）**提示，适用于所有目标架构。其余每个参数均为 `kind=value` 键值对，指定提示类别与设定值。

`cutile::hint` 属性作用于紧随其后的语法结构：

- 对于 Tile 核函数，将属性置于函数声明之前。
- 对于 `ct::load`、`ct::store` 及 `ct::partition_view` 的加载/存储等内存操作，将属性置于包含该调用的表达式语句（Expression-Statement）之前。

其他放置位置存在限制，完整规则见 CUDA Tile C++ Hint 规范。

下例同时演示了两种放置方式：核函数级提示分别为 `sm_90` 与 `sm_100` 设定了不同的 `num_cta_in_cga`，而表达式语句级提示将一次特定加载标记为高带宽延迟敏感型。

**C++**

```cpp
[[ cutile::hint(900,  num_cta_in_cga=4),    // sm_90:  prefer 4 CTAs per cluster
   cutile::hint(1000, num_cta_in_cga=8) ]]  // sm_100: prefer 8 CTAs per cluster
__tile_global__ void optimization_hints(float* __restrict__ in,
                                        float* __restrict__ out) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;

    in  = ct::assume_aligned(in,  16_ic);
    out = ct::assume_aligned(out, 16_ic);

    auto inSpan  = ct::tensor_span{in,  ct::extents{128_ic}};
    auto outSpan = ct::tensor_span{out, ct::extents{128_ic}};
    auto inView  = ct::partition_view{inSpan,  ct::shape{8_ic}};
    auto outView = ct::partition_view{outSpan, ct::shape{8_ic}};

    int bx = ct::bid().x;

    // Expression-statement hint: tag this particular load as bandwidth-heavy.
    ct::tile<float, ct::shape<8>> tile;
    [[ cutile::hint(0, latency=8) ]]
    tile = inView.load(bx);

    outView.store(tile, bx);
}
```

当多个同类提示同时作用于同一结构时，**特定架构提示会覆盖架构无关提示**。

### 2.4.11.2. Python：装饰器参数与调用点关键字

Python 通过两种方式暴露优化提示：

- **核函数级提示**：作为关键字参数传给 `@ct.kernel(...)` 装饰器。已编译的核函数对象还提供 `.replace_hints(**hints)` 方法，用于返回一个覆盖了指定提示的新核函数对象；该新核函数拥有独立的 JIT 缓存，使 `replace_hints` 成为自动调优（Autotuning）循环的天然构建块。
- **逐调用点提示**：作为关键字参数传给具体内存操作调用点，包括 `ct.load` / `ct.store`、`TiledView.load` / `TiledView.store` 以及 `ct.gather` / `ct.scatter`。

若需按架构分别取值，可用 `cuda.tile.ByTarget(*, default=..., sm_XXX=..., sm_YYY=...)` 包装提示值。架构键必须采用 `"sm_<major><minor>"` 格式（如 `"sm_100"` 或 `"sm_120"`）。直接传入普通值（不用 `ByTarget`）则适用于所有目标架构，等价于 C++ 中 `arch=0` 的架构无关提示。

下方核函数是上述 C++ 示例的直接 Python 对应版本：`ByTarget` 承载核函数级提示，`latency=8` 承载逐调用点提示，`replace_hints` 则在不修改源码的情况下生成重新调优的核函数。

**Python**

```python
@ct.kernel(num_ctas=ByTarget(sm_90=4, sm_100=8))
def optimization_hints(in_, out, TILE: ct.Constant[int]):
    bid = ct.bid(0)

    # Per-call hint: this particular load is bandwidth-heavy.
    tile = ct.load(in_, index=(bid,), shape=(TILE,), latency=8)

    ct.store(out, index=(bid,), tile=tile)

# Autotuning: produce a new kernel with overridden hints without editing the
# source. The new kernel has its own JIT cache.
tuned_kernel = optimization_hints.replace_hints(num_ctas=8)
```

### 2.4.11.3. 提示种类详解

以下优化提示在 C++ 与 Python 之间共享。每项提示除语言侧名称拼写不同外，适用位置、合法取值与硬件含义均完全一致。

#### 2.4.11.3.1. 每集群 CTA 数量（CTAs per Cluster）

- **C++ 名称**：`num_cta_in_cga`（核函数属性）。
- **Python 名称**：`num_ctas`（`@ct.kernel` 装饰器参数）。
- **合法取值**：`1`、`2`、`4`、`8`、`16`（在 `sm_80` 上仅支持 `1`）。
- **含义**：建议编译器在启动核函数时，每个协作组阵列（Cooperative Group Array，CGA / Thread Block Cluster）优先配置的协作线程阵列（CTA）数量。

#### 2.4.11.3.2. 占用率（Occupancy）

- **C++ 名称**：`occupancy`（核函数属性）。
- **Python 名称**：`occupancy`（`@ct.kernel` 装饰器参数）。
- **合法取值**：闭区间 `[1, 32]` 内的任意整数。
- **含义**：每个流式多处理器（SM）上的目标活跃 CTA 数量。编译器将其作为参考建议，在代码生成（如寄存器分配与共享内存预算）时尽量满足。

#### 2.4.11.3.3. 访存延迟权重（Memory Access Latency）

- **C++ 名称**：`latency`（附着于包含该调用的表达式语句属性）。
- **Python 名称**：`latency`（调用点关键字参数）。
- **适用范围**：Tile 空间加载/存储（C++ `ct::partition_view`；Python `Array.tiled_view` 与 `ct.load` / `ct.store`）以及 Gather/Scatter（C++ 基于指针 Tile 的 `ct::load` / `ct::store`；Python `ct.gather` / `ct.scatter`）。
- **合法取值**：闭区间 `[1, 10]` 内的任意整数，其中 `1` 表示轻量级 DRAM 流量，`10` 表示极重带宽压力的访存流量。更大的取值通常会促使编译器调度更深的预取流水线深度（Prefetch Depth）。

#### 2.4.11.3.4. 允许使用 TMA（Allow TMA）

- **C++ 名称**：`allow_tma`（附着于包含该调用的表达式语句属性）。
- **Python 名称**：`allow_tma`（调用点关键字参数）。
- **适用范围**：仅适用于 Tile 空间加载/存储（C++ `ct::partition_view`；Python `Array.tiled_view` 与 `ct.load` / `ct.store`）；Gather 与 Scatter 不接受此提示。
- **合法取值**：`true` / `false`（C++）或 `True` / `False`（Python）。默认允许使用 TMA；设为 `false`/`False` 将指示编译器在支持 TMA 的硬件上不要将此次加载或存储降级为 TMA 指令。

## 2.4.12. C++ 性能优化建议

本指南中的所有 C++ Tile 核函数都遵循了一组固定的标注与惯用法。本节解释它们背后的编译器原理与性能意义。

### 2.4.12.1. 为内存数组指针添加 `__restrict__`

`__restrict__` 关键字向编译器承诺：在其生命周期内，该指针所指向的内存区域不会通过任何其他指针别名访问（参见 5.4.1.4 节）。

在 CUDA Tile C++ 中，确保数组内存互不重叠并为指针加上 `__restrict__` 修饰，是获得理想访存性能的关键。为了理解原因，考察下面这个**未使用 `__restrict__`** 的逐元素拷贝核函数：

**C++**

```cpp
__tile_global__ void tile_elementwise_copy(float* out, float const* in) {
    namespace ct = cuda::tiles;

    using f32x64 = ct::tile<float, ct::shape<64>>;
    using i32x64 = ct::tile<int, ct::shape<64>>;

    auto inPtrs  = in  + 64 * ct::bid().x + ct::iota<i32x64>();
    auto outPtrs = out + 64 * ct::bid().x + ct::iota<i32x64>();

    auto data = ct::load(inPtrs);   // (1)
    ct::store(outPtrs, data);       // (2)
}
```

尽管在编写 CUDA Tile 程序时通常无需关心编译器如何并行化 Tile 操作，但这里不妨剖析一下底层行为，以理解为何互不重叠的数组能让编译器生成更高效的代码。

考察编译器如何并行化上述 `load` 和 `store` 两个 Tile 操作：

- 如果输入数组与输出数组**互不重叠**，`load` 可并行展开为一组相互独立的内存读操作，而 `store` 也可并行展开为多个写操作，每个写操作仅依赖于其待写元素对应的读操作，读写得以高度重叠交错（Interleaving）。
- 反之，如果输入与输出数组**可能存在内存重叠**，编译器为了维护正确的程序语义，就必须强制保证**整个 Tile 的所有读操作全部完成后，才能发射任何一条写操作**——否则某次写操作可能会抢在对应元素的读操作之前将其覆写，造成错误结果。这种隐式栅栏严重限制了编译器对读写指令的交错调度与延迟隐藏能力。

简言之，当编译器无法证明数组不重叠时，只能生成更保守的代码。因此，在确认数组互不重叠的前提下为指针标注 `__restrict__`，是释放 Tile 访存性能的必要手段。请注意：若对实际存在指针别名的内存区域错误标注 `__restrict__`，将导致未定义行为。

### 2.4.12.2. 标记数组指针为 16 字节对齐

使用 `ct::assume_aligned` 将数组指针声明为 16 字节对齐：

```cpp
__tile_global__ void foo(float* __restrict__ in) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;

    in = ct::assume_aligned(in, 16_ic);

    ct::tensor_span t{in, ct::extents{256_ic, 256_ic}};
    ct::partition_view{t, ct::shape{4_ic, 4_ic}};

    // ...
}
```

这一对齐保证是 `ct::partition_view` 能够降级至**张量内存加速器（TMA）**的必要前提。使用该标注时，调用方必须在运行期确保传入的指针确实满足 16 字节对齐，否则行为未定义。由 `cudaMalloc` 等标准 CUDA 内存分配器返回的指针天然保证至少 16 字节对齐。

### 2.4.12.3. 优先使用 `ct::partition_view` 访问内存

对于结构化内存访问，应优先使用 `ct::partition_view`，而非基于指针 Tile 的 Gather/Scatter 形式（`ct::load` / `ct::store`）。视图形式在支持的硬件上可以降级为 TMA 硬件异步张量搬运，吞吐显著优于逐元素 Gather（参见 2.4.6.2 节）。

### 2.4.12.4. 对有界循环使用 `ct::irange`

在固定区间上迭代时，应使用 `ct::irange` 替代普通 `for` 循环。结构化的区间表达使编译器能够应用软件流水线（Pipelining）与向量化（Vectorization）等高级优化；而在循环边界和步长由不透明整型表达式构成时，编译器往往无法安全实施这些优化（参见 2.4.7 节）：

```cpp
for (auto idx : ct::irange(lowerBound, upperBound, step)) {
    // ...
}
```
