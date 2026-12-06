本节系统规范了 CUDA 对标准 C/C++ 的语言扩展，涵盖函数与变量注解、内置类型与变量、核函数执行配置、同步原语、原子函数、Warp 级原语、CUDA 专用宏与内建函数、编译器优化提示、调试诊断以及 Warp 矩阵函数（WMMA）。

## 5.4.1. 函数与变量注解

### 5.4.1.1. 执行空间限定符（Execution Space Specifiers）

执行空间限定符 `__host__`、`__device__`、`__tile__`、`__global__` 和 `__tile_global__` 用于指明函数是在主机（Host）、SIMT 还是 Tile 上下文中执行。

| 执行空间限定符 | 执行于：Host | 执行于：SIMT | 执行于：Tile | 可调用自：Host | 可调用自：SIMT | 可调用自：Tile |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `__host__` 或无限定符 | ✅ | ❌ | ❌ | ✅ | ❌ | ❌ |
| `__device__` | ❌ | ✅ | ❌ | ❌ | ✅ | ❌ |
| `__global__` | ❌ | ✅ | ❌ | ✅ | ✅ | ❌ |
| `__tile__` | ❌ | ❌ | ✅ | ❌ | ❌ | ✅ |
| `__tile_global__` | ❌ | ❌ | ✅ | ✅ | ❌ | ❌ |
| `__host__ __device__ __tile__` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

`__global__` 和 `__tile_global__` 函数的约束条件：

- 必须返回 `void`。
- 不能是 `class`、`struct` 或 `union` 的成员函数。
- 必须指定执行配置（参见「5.4.3. 核函数配置」）。
- 不支持递归调用。
- 其他关于参数的限制请参见 `__global__` 函数参数相关规范。

对 `__global__` 和 `__tile_global__` 函数的调用是异步的，它们会在设备完成执行之前即返回主机线程。

同时声明了多个执行空间的函数（例如 `__host__ __device__`）会针对每个上下文分别编译。可以使用 `__CUDA_ARCH__` 宏来区分主机与设备代码路径：

```cpp
__host__ __device__ void func() {
#if defined(__CUDA_ARCH__)
    // Device code path
#else
    // Host code path
#endif
}
```

### 5.4.1.2. 内存空间限定符（Memory Space Specifiers）

内存空间限定符 `__device__`、`__tile__`、`__managed__`、`__constant__` 和 `__shared__` 用于指明变量在设备上的存储位置。

下表汇总了各内存空间的属性：

| 内存空间限定符 | 存储位置 | 访问者 | 生命周期 | 唯一实例范围 |
| --- | --- | --- | --- | --- |
| `__device__` | 设备全局内存（Global Memory） | 设备线程（网格）/ CUDA Runtime API | 程序 / CUDA 上下文 | 每个设备 |
| `__tile__` | 设备全局内存（Global Memory） | Tile 块 / CUDA Runtime API | 程序 / CUDA 上下文 | 每个设备 |
| `__constant__` | 设备常量内存（Constant Memory） | 设备线程（网格）/ CUDA Runtime API | 程序 / CUDA 上下文 | 每个设备 |
| `__managed__` | 主机与设备（自动迁移） | 主机 / 设备线程 | 程序 | 每个程序 |
| `__shared__` | 设备（流式多处理器 SM） | 线程块内线程 | 线程块 | 每个线程块 |
| 无限定符 | 设备（寄存器） | 单个线程 | 单个线程 | 每个线程 |

- `__device__`、`__tile__` 和 `__constant__` 变量可通过 CUDA Runtime API 函数 `cudaGetSymbolAddress()`、`cudaGetSymbolSize()`、`cudaMemcpyToSymbol()` 和 `cudaMemcpyFromSymbol()` 从主机端访问。
- `__constant__` 变量在设备代码中是只读的，只能从主机端通过 CUDA Runtime API 进行修改。

以下示例展示了如何使用这些 API：

```cpp
__device__   float device_var       = 4.0f; // Variable in device memory
__constant__ float constant_mem_var = 4.0f; // Variable in constant memory
                                            // For readability, the following example focuses on a device variable.
int main() {
    float* device_ptr;
    cudaGetSymbolAddress((void**) &device_ptr, device_var);        // Gets address of device_var

    size_t symbol_size;
    cudaGetSymbolSize(&symbol_size, device_var);                   // Retrieves the size of the symbol (4 bytes).

    float host_var;
    cudaMemcpyFromSymbol(&host_var, device_var, sizeof(host_var)); // Copies from device to host.

    host_var = 3.0f;
    cudaMemcpyToSymbol(device_var, &host_var, sizeof(host_var));   // Copies from host to device.
}
```

#### 5.4.1.2.1. `__shared__` 内存

`__shared__` 内存变量既可以是编译期确定的静态大小，也可以是核函数启动时确定的动态大小。关于在运行时指定共享内存大小的详细方法，请参见「5.4.3. 核函数配置」。

共享内存的约束条件：

- 动态大小的共享内存变量必须声明为外部数组（`extern __shared__` 数组）或指针。
- 静态大小的共享内存变量不能在声明时直接初始化。

以下示例演示了如何声明及指定 `__shared__` 变量的大小：

```cpp
extern __shared__ char dynamic_smem_pointer[];
// extern __shared__ char* dynamic_smem_pointer; alternative syntax

__global__ void kernel() { // or a __device__ function
    __shared__ int smem_var1[4];                  // static size
    auto smem_var2 = (int*) dynamic_smem_pointer; // dynamic size
}

int main() {
    size_t shared_memory_size = 16;
    kernel<<<1, 1, shared_memory_size>>>();
    cudaDeviceSynchronize();
}
```

#### 5.4.1.2.2. `__managed__` 内存

`__managed__` 变量具有以下限制：

- `__managed__` 变量的地址不是常量表达式。
- `__managed__` 变量不得为引用类型 `T&`。
- 在 CUDA 运行时可能尚未处于有效状态的情况下，不得使用 `__managed__` 变量的地址或值，包括以下情形：
  - 具有 `static` 或 `thread_local` 存储期的对象的静态/动态初始化或析构过程中。
  - 在调用 `exit()` 之后执行的代码中，例如带有 `__attribute__((destructor))` 标记的函数。
  - 在 CUDA 运行时可能尚未初始化时执行的代码中，例如带有 `__attribute__((constructor))` 标记的函数。
- `__managed__` 变量不能作为未加括号的标识符表达式（unparenthesized id-expression）参数传递给 `decltype()` 表达式。
- `__managed__` 变量具有与动态分配的托管内存（Managed Memory）相同的一致性（Coherence）与内存序（Consistency）行为。
- 另请参见局部变量的相关限制。

以下示例展示了 `__managed__` 变量的合法与非法用法：

```cpp
#include <cassert>

__device__ __managed__ int global_var = 10; // OK

int* ptr = &global_var;                     // ERROR: use of a managed variable in static initialization

struct MyStruct1 {
    int field;
    MyStruct1() : field(global_var) {};
};

struct MyStruct2 {
    ~MyStruct2() { global_var = 10; }
};

MyStruct1 temp1; // ERROR: use of managed variable in dynamic initialization

MyStruct2 temp2; // ERROR: use of managed variable in the destructor of
                 //        object with static storage duration

__device__ __managed__ const int const_var = 10;         // ERROR: const-qualified type

__device__ __managed__ int&      reference = global_var; // ERROR: reference type

template <int* Addr>
struct MyStruct3 {};

MyStruct3<&global_var> temp;     // ERROR: address of managed variable is not a constant expression

__global__ void kernel(int* ptr) {
    assert(ptr == &global_var);  // OK
    global_var = 20;             // OK
}

int main() {
    int* ptr = &global_var;      // OK
    kernel<<<1, 1>>>(ptr);
    cudaDeviceSynchronize();
    global_var++;                // OK
    decltype(global_var) var1;   // ERROR: managed variable used as unparenthesized argument to decltype

    decltype((global_var)) var2; // OK
}
```

#### 5.4.1.2.3. `__tile__` 变量

`__tile__` 内存空间限定符与 `__device__` 类似。标记为 `__tile__` 的变量分配在设备全局内存中，并可通过 CUDA Runtime API 函数访问。与 `__device__` 变量不同的是，`__tile__` 变量可直接从 Tile 代码中按名称访问。

一般而言，`__device__` 变量不能在 `__tile__` 或 `__tile_global__` 代码中按名称直接访问，`__tile__` 变量也不能在 `__device__` 或 `__global__` 代码中按名称直接访问。但由于两者都分配在设备全局内存中，指向该内存的指针可在任一上下文中访问。

以下示例展示了 `__tile__` 变量的合法与非法用法：

```cpp
__device__ int x_device = 0;
__tile__   int x_tile = 0;

// ERROR: Variable cannot be both device and tile
__device__ __tile__ int x_device_tile = 0;

__global__ void simt_function(int* in) {
  x_device = 1; // OK: __device__ variable accessed from SIMT code
  x_tile = 1;   // ERROR: __tile__ variable accessed from SIMT code

  *in = 1; // OK: May point to any device global memory, including x_tile.
}

__tile_global__ void tile_function(int* in) {
  x_device = 1; // ERROR: __device__ variable accessed from tile code
  x_tile = 1;   // OK: __tile__ variable accessed from tile code

  *in = 1; // OK: May point to any device global memory, including x_device.
}

int main() {
  int* x_device_ptr;
  cudaGetSymbolAddress((void**) &x_device_ptr, x_device);    // Gets address of x_device

  int* x_tile_ptr;
  cudaGetSymbolAddress((void**) &x_tile_ptr, x_tile);        // Gets address of x_tile

  // OK: Passing pointer to tile variable into SIMT kernel
  simt_function<<<1,1>>>(x_tile_ptr);
  cudaDeviceSynchronize();

  // OK: Passing pointer to device variable into tile kernel
  tile_function<<<1,1>>>(x_device_ptr);
  cudaDeviceSynchronize();
}
```

`__tile__` 变量不得包含指针或引用类型的子对象。例如：

```cpp
__tile__ int* ptr; // ERROR

struct S1 { int* ptr; };
__tile__ S1 val; // ERROR
```

### 5.4.1.3. 内联限定符（Inlining Specifiers）

以下限定符可用于控制 `__host__` 和 `__device__` 函数的内联行为：

- `__noinline__`：指示 `nvcc` 不要内联该函数。
- `__forceinline__`：强制 `nvcc` 在单个翻译单元内内联该函数。
- `__inline_hint__`：在使用链接时优化（Link-Time Optimization, LTO）时，启用跨翻译单元的激进内联。

上述限定符彼此互斥。当应用于 `__tile__` 函数时，这些限定符会被忽略。

### 5.4.1.4. `__restrict__` 指针

`nvcc` 通过 `__restrict__` 关键字支持受限指针（Restricted Pointers）。

当两个或多个指针指向重叠的内存区域时，就会发生指针别名（Pointer Aliasing）。这会抑制指令重排、公共子表达式消除（Common Sub-expression Elimination, CSE）等编译器优化。

带有 `__restrict__` 修饰的指针代表程序员向编译器作出的承诺：在该指针的生命周期内，其所指向的内存区域仅通过该指针进行访问，从而允许编译器实施更激进的优化。具体满足以下条件之一：

- 访问该设备函数的所有线程仅对该内存区域执行读操作；或
- 最多只有一个线程向其写入，且没有其他线程读取该区域。

以下示例演示了指针别名问题，以及受限指针如何帮助编译器减少指令数：

```cpp
__device__
void device_function(const float* a, const float* b, float* c) {
    c[0] = a[0] * b[0];
    c[1] = a[0] * b[0];
    c[2] = a[0] * b[0] * a[1];
    c[3] = a[0] * a[1];
    c[4] = a[0] * b[0];
    c[5] = b[0];
    ...
}
```

由于指针 `a`、`b` 和 `c` 可能存在别名，任何通过 `c` 执行的写操作都可能修改 `a` 或 `b` 的元素。为保证功能正确性，编译器不能先将 `a[0]` 和 `b[0]` 加载到寄存器中、相乘后再将结果同时写入 `c[0]` 和 `c[1]`——因为如果 `a[0]` 与 `c[0]` 指向同一地址，结果就会与抽象执行模型不一致。因此，编译器无法利用公共子表达式消除。同样，编译器也不能将 `c[4]` 的计算重排到 `c[0]` 和 `c[1]` 附近，因为此前对 `c[3]` 的写入可能改变 `c[4]` 的输入值。

通过将 `a`、`b` 和 `c` 声明为受限指针，程序员即可告知编译器这些指针互不别名，即向 `c` 写入绝不会覆盖 `a` 或 `b` 的元素。函数原型修改如下：

```cpp
__device__
void device_function(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c);
```

注意，所有指针参数都必须加上 `__restrict__` 限定符，编译器优化器才能有效发挥作用。添加 `__restrict__` 后，编译器即可自由进行指令重排与公共子表达式消除，同时保持与抽象执行模型完全一致的语义：

```cpp
__device__
void device_function(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c) {
    float t0 = a[0];
    float t1 = b[0];
    float t2 = t0 * t1;
    float t3 = a[1];
    c[0]     = t2;
    c[1]     = t2;
    c[4]     = t2;
    c[2]     = t2 * t3;
    c[3]     = t0 * t3;
    c[5]     = t1;
    ...
}
```

这种优化减少了访存次数和计算指令数，但代价是需要在寄存器中缓存加载值和公共子表达式，从而增加了寄存器压力。

由于寄存器压力在许多 CUDA 程序中都是关键瓶颈，使用受限指针有时反而可能因降低占用率（Occupancy）而对性能产生负面影响。

此外，对 `__global__` 函数中带有 `__restrict__` 修饰的 `const` 指针的访问，会被编译为只读缓存加载指令（类似 PTX 的 `ld.global.nc` 或底层加载函数 `__ldg()`）：

```cpp
__global__
void kernel1(const float* in, float* out) {
    *out = *in; // PTX: ld.global
}

__global__
void kernel2(const float* __restrict__ in, float* out) {
    *out = *in;  // PTX: ld.global.nc
}
```

### 5.4.1.5. `__grid_constant__` 参数

使用 `__grid_constant__` 注解 `__global__` 函数参数可防止编译器为该参数创建每线程私有副本；相反，网格中的所有线程都通过同一个地址访问该参数，从而提升性能。

`__grid_constant__` 参数具有以下属性：

- 生命周期与核函数一致。
- 对单个核函数私有，即其他网格（包括子网格）中的线程无法访问该对象。
- 核函数中的所有线程看到相同的地址。
- 为只读对象；修改 `__grid_constant__` 对象或其任何子对象（包括 `mutable` 成员）属于未定义行为。

使用要求：

- 使用 `__grid_constant__` 注解的核函数参数必须是 `const` 限定的非引用类型。
- 函数的所有声明在 `__grid_constant__` 参数上必须保持一致。
- 函数模板特化必须与主模板声明在 `__grid_constant__` 参数上保持一致。
- 函数模板实例化也必须与主模板声明在 `__grid_constant__` 参数上保持一致。
- 在 `__tile_global__` 函数参数中，`__grid_constant__` 注解会被忽略。

示例：

```cpp
struct MyStruct {
    int         x;
    mutable int y;
};

__device__ void external_function(const MyStruct&);

__global__ void kernel(const __grid_constant__ MyStruct s) {
    // s.x++; // Compile error: tried to modify read-only memory
    // s.y++; // Undefined Behavior: tried to modify read-only memory

    // Compiler will NOT create a per-thread local copy of "s":
    external_function(s);
}
```

### 5.4.1.6. 注解汇总

下表汇总了各类 CUDA 注解及其适用的执行空间与有效位置：

| 注解 | `__host__` / `__device__` / `__host__ __device__` | `__global__` |
| --- | --- | --- |
| `__noinline__`、`__forceinline__`、`__inline_hint__` | 函数 | ❌ |
| `__restrict__` | 指针参数 | 指针参数 |
| `__grid_constant__` | ❌ | 参数 |
| `__launch_bounds__` | ❌ | 函数 |
| `__maxnreg__` | ❌ | 函数 |
| `__cluster_dims__` | ❌ | 函数 |

## 5.4.2. 内置类型与变量

### 5.4.2.1. 主机编译器类型扩展

只要主机编译器支持，CUDA 允许使用非标准算术类型，目前支持以下类型：

- **128 位整数类型 `__int128`**：
  - 当主机编译器在 Linux 平台上定义了 `__SIZEOF_INT128__` 宏时受支持。
- **128 位浮点类型 `__float128` 与 `_Float128`**：在计算能力 10.0 及以上的 GPU 设备上可用。`__float128` 类型的常量表达式在编译期可能会以较低精度的浮点表示进行处理。
  - 当主机编译器在 Linux x86 平台上定义了 `__SIZEOF_FLOAT128__` 或 `__FLOAT128__` 宏时受支持。
- **`_Complex` 类型**：仅在主机代码中受支持。

128 位整数和浮点类型在 Tile 代码中不受支持。

### 5.4.2.2. 内置变量

用于指定和获取网格与线程块在 `x`、`y`、`z` 维度上配置的值的类型为 `dim3`；用于获取线程块索引和线程索引的变量类型为 `uint3`。`dim3` 和 `uint3` 都是包含三个无符号整型成员 `x`、`y`、`z` 的平凡结构体。在 C++11 及更高版本中，`dim3` 所有分量的默认值为 `1`。

仅限设备端使用的内置变量：

- `dim3 gridDim`：包含网格在 `x`、`y`、`z` 维度上的尺寸，即线程块的数量。
- `dim3 blockDim`：包含线程块在 `x`、`y`、`z` 维度上的尺寸，即每个线程块中的线程数量。
- `uint3 blockIdx`：包含当前线程块在网格中沿 `x`、`y`、`z` 维度的索引。
- `uint3 threadIdx`：包含当前线程在线程块中沿 `x`、`y`、`z` 维度的索引。
- `int warpSize`：运行时常量值，定义单个 Warp 中的线程数，通常为 `32`（详见「Warps 与 SIMT」）。

上述变量在 Tile 代码中不受支持。在 Tile 代码中获取块 ID 或网格尺寸请使用 `cuda::tiles::bid()` 和 `cuda::tiles::num_blocks()` API。

### 5.4.2.3. 内置类型

CUDA 提供了衍生自基本整型和浮点型的向量类型，同时支持主机端和设备端代码。下表列出了可用的向量类型：

| C++ 基本类型 | 1 分量向量 | 2 分量向量 | 3 分量向量 | 4 分量向量 |
| --- | --- | --- | --- | --- |
| `signed char` | `char1` | `char2` | `char3` | `char4` |
| `unsigned char` | `uchar1` | `uchar2` | `uchar3` | `uchar4` |
| `signed short` | `short1` | `short2` | `short3` | `short4` |
| `unsigned short` | `ushort1` | `ushort2` | `ushort3` | `ushort4` |
| `signed int` | `int1` | `int2` | `int3` | `int4` |
| `unsigned` | `uint1` | `uint2` | `uint3` | `uint4` |
| `signed long` | `long1` | `long2` | `long3` | `long4_16a` / `long4_32a` |
| `unsigned long` | `ulong1` | `ulong2` | `ulong3` | `ulong4_16a` / `ulong4_32a` |
| `signed long long` | `longlong1` | `longlong2` | `longlong3` | `longlong4_16a` / `longlong4_32a` |
| `unsigned long long` | `ulonglong1` | `ulonglong2` | `ulonglong3` | `ulonglong4_16a` / `ulonglong4_32a` |
| `float` | `float1` | `float2` | `float3` | `float4` |
| `double` | `double1` | `double2` | `double3` | `double4_16a` / `double4_32a` |

注意：`long4`、`ulong4`、`longlong4`、`ulonglong4` 和 `double4` 已在 CUDA 13 中弃用，可能会在未来版本中移除。

下表详述了各向量类型的字节大小与对齐要求：

| 类型 | 大小（字节） | 对齐（字节） |
| --- | --- | --- |
| `char1`, `uchar1` | 1 | 1 |
| `char2`, `uchar2` | 2 | 2 |
| `char3`, `uchar3` | 3 | 1 |
| `char4`, `uchar4` | 4 | 4 |
| `short1`, `ushort1` | 2 | 2 |
| `short2`, `ushort2` | 4 | 4 |
| `short3`, `ushort3` | 6 | 2 |
| `short4`, `ushort4` | 8 | 8 |
| `int1`, `uint1` | 4 | 4 |
| `int2`, `uint2` | 8 | 8 |
| `int3`, `uint3` | 12 | 4 |
| `int4`, `uint4` | 16 | 16 |
| `long1`, `ulong1` | 4 / 8 * | 4 / 8 * |
| `long2`, `ulong2` | 8 / 16 * | 8 / 16 * |
| `long3`, `ulong3` | 12 / 24 * | 4 / 8 * |
| `long4`, `ulong4`（已弃用） | 16 / 32 * | 16 * |
| `long4_16a`, `ulong4_16a` | 16 / 32 * | 16 |
| `long4_32a`, `ulong4_32a` | 16 / 32 * | 32 |
| `longlong1`, `ulonglong1` | 8 | 8 |
| `longlong2`, `ulonglong2` | 16 | 16 |
| `longlong3`, `ulonglong3` | 24 | 8 |
| `longlong4`, `ulonglong4`（已弃用） | 32 | 16 |
| `longlong4_16a`, `ulonglong4_16a` | 32 | 16 |
| `longlong4_32a`, `ulonglong4_32a` | 32 | 32 |
| `float1` | 4 | 4 |
| `float2` | 8 | 8 |
| `float3` | 12 | 4 |
| `float4` | 16 | 16 |
| `double1` | 8 | 8 |
| `double2` | 16 | 16 |
| `double3` | 24 | 8 |
| `double4`（已弃用） | 32 | 16 |
| `double4_16a` | 32 | 16 |
| `double4_32a` | 32 | 32 |

\* 注：在 C++ LLP64 数据模型（Windows 64 位）中 `long` 为 4 字节，而在 C++ LP64 数据模型（Linux 64 位）中 `long` 为 8 字节。

向量类型本质上是结构体，其第 1、第 2、第 3 和第 4 个分量分别通过成员 `x`、`y`、`z` 和 `w` 访问：

```cpp
int sum(int4 value) {
    return value.x + value.y + value.z + value.w;
}
```

所有向量类型都提供形如 `make_<type_name>()` 的工厂构造函数，例如：

```cpp
int4 add_one(int x, int y, int z, int w) {
    return make_int4(x + 1, y + 1, z + 1, w + 1);
}
```

如果主机代码不使用 `nvcc` 编译，可通过包含 CUDA 工具包提供的 `cuda_runtime.h` 头文件来引入向量类型及其相关函数。

## 5.4.3. 核函数配置（Kernel Configuration）

任何对 `__global__` 或 `__tile_global__` 函数的调用都必须指定该次调用的**执行配置（Execution Configuration）**。执行配置定义了在设备上执行该函数所使用的网格和线程块维度以及关联的流（Stream）。

执行配置通过在函数名与括号参数列表之间插入形如 `<<<grid_dim, block_dim, dynamic_smem_bytes, stream>>>` 的表达式来指定，其中：

- `grid_dim`：类型为 `dim3`，指定网格的维度和大小，使得 `grid_dim.x * grid_dim.y * grid_dim.z` 等于启动的线程块总数。
- `block_dim`：类型为 `dim3`，指定每个线程块的维度和大小，使得 `block_dim.x * block_dim.y * block_dim.z` 等于每个线程块中的线程总数。对于 `__tile_global__` 核函数，`block_dim` 必须为 `1`，因为启动 Tile 核函数时由编译器决定调度多少个线程。
- `dynamic_smem_bytes`：可选参数，类型为 `size_t`，默认为 `0`。指定本次调用中除静态分配共享内存之外，为每个线程块动态分配的共享内存字节数。该内存供 `extern __shared__` 数组使用（参见「5.4.1.2.1. `__shared__` 内存」）。
- `stream`：可选参数，类型为 `cudaStream_t`（指针），指定关联的流，默认为 `NULL`。

以下示例展示了核函数声明与调用：

```cpp
__global__ void kernel(float* parameter);

kernel<<<grid_dim, block_dim, dynamic_smem_bytes>>>(parameter);
```

执行配置中的参数先于核函数实际参数求值。

如果 `grid_dim` 或 `block_dim` 超过设备允许的最大尺寸（详见「计算能力」规范），或者 `dynamic_smem_bytes` 大于扣除静态分配共享内存后剩余的可用共享内存容量，核函数调用将会失败。

### 5.4.3.1. 线程块簇（Thread Block Cluster）

计算能力 9.0 及以上架构允许用户指定编译期线程块簇（Thread Block Cluster）维度，以便核函数利用 CUDA 中的 Cluster 层级结构。编译期簇维度可通过 `__cluster_dims__` 属性指定，语法为 `__cluster_dims__([x, [y, [z]]])`。下例指定了 X 维度大小为 2、Y 和 Z 维度大小为 1 的编译期簇维度：

```cpp
__global__ void __cluster_dims__(2, 1, 1) kernel(float* parameter);
```

不带参数的默认形式 `__cluster_dims__()` 表明核函数将以网格簇（Grid Cluster）方式启动；若未在编译期指定簇维度，用户可在启动时指定，但若启动时也未指定，则会触发启动时错误。`__cluster_dims__` 属性不能用于 `__tile_global__` 核函数，因为 Tile 核函数跨簇的调度由编译器决定。

线程块簇的维度也可以在运行时指定，并通过 `cudaLaunchKernelEx` API 启动带簇配置的核函数。该 API 接受 `cudaLaunchConfig_t` 类型的配置参数、核函数指针以及核函数参数。以下示例展示了运行时簇配置方式：

```cpp
__global__ void kernel(float parameter1, int parameter2) {}

int main() {
    cudaLaunchConfig_t config = {0};
    // The grid dimension is not affected by cluster launch, and is still enumerated
    // using the number of blocks.
    // The grid dimension should be a multiple of cluster size.
    config.gridDim          = dim3{4};  // 4 blocks
    config.blockDim         = dim3{32}; // 32 threads per block
    config.dynamicSmemBytes = 1024;     // 1 KB

    cudaLaunchAttribute attribute[1];
    attribute[0].id               = cudaLaunchAttributeClusterDimension;
    attribute[0].val.clusterDim.x = 2; // Cluster size in X-dimension
    attribute[0].val.clusterDim.y = 1;
    attribute[0].val.clusterDim.z = 1;
    config.attrs    = attribute;
    config.numAttrs = 1;

    float parameter1 = 3.0f;
    int   parameter2 = 4;
    cudaLaunchKernelEx(&config, kernel, parameter1, parameter2);
}
```

### 5.4.3.2. 启动边界（Launch Bounds）

如「核函数启动与占用率」一节所述，使用更少的寄存器可以让更多线程和线程块常驻在同一流式多处理器（SM）上，从而提升性能。

为此，编译器采用启发式策略，在尽量避免寄存器溢出（Register Spilling）和指令数膨胀的前提下最小化寄存器使用量。应用程序也可以在 `__global__` 函数定义中使用 `__launch_bounds__()` 限定符，向编译器提供额外的启动边界信息以辅助启发式决策：

```cpp
__global__ void
__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor, maxBlocksPerCluster)
MyKernel(...) {
    ...
}
```

- `maxThreadsPerBlock`：指定应用程序启动 `MyKernel()` 时每个线程块可能使用的最大线程数；编译后对应 PTX 指令 `.maxntid`。
- `minBlocksPerMultiprocessor`：可选参数，指定期望常驻于单个 SM 上的最小线程块数；编译后对应 PTX 指令 `.minnctapersm`。
- `maxBlocksPerCluster`：可选参数，指定应用程序启动 `MyKernel()` 时每个线程块簇中允许的最大线程块数；编译后对应 PTX 指令 `.maxclusterrank`。

当指定了启动边界后，编译器首先推导出核函数可使用的寄存器上限 $L$，以确保至少 `minBlocksPerMultiprocessor` 个（若未指定则为 1 个）包含 `maxThreadsPerBlock` 个线程的线程块能够同时常驻于同一个 SM（关于核函数单线程寄存器数与每块寄存器分配量的关系，请参见占用率章节）。随后，编译器按以下规则优化寄存器使用：

- 如果初始寄存器使用量超过 $L$，编译器会持续缩减寄存器占用直至 $\le L$；这通常会导致局部内存（Local Memory）使用量增加和/或指令数增多。
- 如果初始寄存器使用量低于 $L$：
  - 若指定了 `maxThreadsPerBlock` 但未指定 `minBlocksPerMultiprocessor`，编译器会利用 `maxThreadsPerBlock` 计算常驻块数在 $n$ 与 $n+1$ 之间发生跃迁的寄存器阈值（即减少 1 个寄存器即可容纳多一个常驻块的临界点），随后采用与未指定启动边界时类似的启发式策略。
  - 若同时指定了 `minBlocksPerMultiprocessor` 和 `maxThreadsPerBlock`，编译器可将寄存器使用量提升至上限 $L$，以减少总指令数并更好地隐藏单线程指令延迟。

若核函数在执行时满足以下任一情况，则会启动失败：

- 每个线程块的线程数超过其启动边界 `maxThreadsPerBlock`；
- 每个线程块簇的线程块数超过其启动边界 `maxBlocksPerCluster`。

CUDA 核函数的单线程资源需求可能会以非预期的方式限制最大线程块大小。为了保持对未来硬件与工具包的前向兼容性，并确保 SM 上至少能运行一个线程块，开发者应当为核函数添加单参数形式的 `__launch_bounds__(maxThreadsPerBlock)`，以显式声明最大启动块大小；否则在部分配置下可能触发 `too many resources requested for launch` 错误。在某些场景下，提供双参数形式 `__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)` 可以进一步提升性能，但最佳 `minBlocksPerMultiprocessor` 值应通过针对具体核函数的详细性能剖析来确定。

核函数的最优启动边界通常随主要架构版本而变化。以下代码示例演示了如何在设备代码中使用 `__CUDA_ARCH__` 宏按架构管理启动边界：

```cpp
#define THREADS_PER_BLOCK  256

#if __CUDA_ARCH__ >= 900
    #define MY_KERNEL_MAX_THREADS  (2 * THREADS_PER_BLOCK)
    #define MY_KERNEL_MIN_BLOCKS   3
#else
    #define MY_KERNEL_MAX_THREADS  THREADS_PER_BLOCK
    #define MY_KERNEL_MIN_BLOCKS   2
#endif

__global__ void
__launch_bounds__(MY_KERNEL_MAX_THREADS, MY_KERNEL_MIN_BLOCKS)
MyKernel(...) {
    ...
}
```

当需要以 `__launch_bounds__()` 第一个参数所声明的最大每块线程数来调用 `MyKernel` 时，开发者很容易误将 `MY_KERNEL_MAX_THREADS` 直接用于主机端的执行配置中：

```cpp
// Host code
MyKernel<<<blocksPerGrid, MY_KERNEL_MAX_THREADS>>>(...);
```

然而这并不能按预期工作，因为如「5.4.1.1. 执行空间限定符」所述，`__CUDA_ARCH__` 在主机代码中是未定义的，因此 `MyKernel` 始终会以 256 个线程/块启动。正确的做法是采用以下两种方式之一来确定每块线程数：

- 在编译期使用不依赖 `__CUDA_ARCH__` 的宏或常量，例如：

```cpp
// Host code
MyKernel<<<blocksPerGrid, THREADS_PER_BLOCK>>>(...);
```

- 或在运行时根据设备的计算能力动态决定：

**CUDA Runtime API 写法**

```cpp
// Host code
cudaGetDeviceProperties(&deviceProp, device);
int threadsPerBlock = (deviceProp.major >= 9) ? 2 * THREADS_PER_BLOCK : THREADS_PER_BLOCK;
MyKernel<<<blocksPerGrid, threadsPerBlock>>>(...);
```

**CUDA C++ 标准库写法**

```cpp
#include <cuda/devices>

// Host code
int major           = cuda::device_attributes::compute_capability_major(device);
int threadsPerBlock = (major >= 9) ? 2 * THREADS_PER_BLOCK : THREADS_PER_BLOCK;
MyKernel<<<blocksPerGrid, threadsPerBlock>>>(...);
```

编译选项 `--resource-usage` 可报告寄存器使用情况，CUDA Profiler 则会报告占用率，进而可据此推导出常驻线程块数量。

### 5.4.3.3. 单线程最大寄存器数（`__maxnreg__`）

为了支持底层性能调优，CUDA C++ 提供了 `__maxnreg__()` 函数限定符，用于向后端优化编译器传递调优信息。`__maxnreg__()` 指定可分配给线程块中单个线程的最大寄存器数量。在 `__global__` 函数定义中的写法如下：

```cpp
__global__ void
__maxnreg__(maxNumberRegistersPerThread)
MyKernel(...) {
    ...
}
```

参数 `maxNumberRegistersPerThread` 指定了核函数 `MyKernel()` 中单个线程可分配的最大寄存器数，编译后对应 PTX 指令 `.maxnreg`。

`__launch_bounds__()` 与 `__maxnreg__()` 限定符不能同时应用于同一个核函数。

编译器选项 `--maxrregcount <N>` 可用于统一控制单个翻译单元内所有 `__global__` 函数的寄存器使用量，但该选项对已标注 `__maxnreg__` 限定符的核函数无效。

## 5.4.4. 同步原语（Synchronization Primitives）

### 5.4.4.1. 线程块同步函数

```cpp
void __syncthreads();
int  __syncthreads_count(int predicate);
int  __syncthreads_and(int predicate);
int  __syncthreads_or(int predicate);
```

这些内建函数用于协调同一线程块内线程之间的通信。当块内多个线程访问共享内存或全局内存中的相同地址时，可能产生写后读（RAW）、读后写（WAR）或写后写（WAW）数据冒险（Hazard）。在这些访存操作之间插入线程同步即可消除此类冒险。

其语义如下：

- `__syncthreads*()` 会阻塞等待，直到线程块中所有未退出的线程同时到达程序中的同一处 `__syncthreads*()` 调用点，或者已退出。
- `__syncthreads*()` 在参与线程之间建立内存序保证：对 `__syncthreads*()` 的调用严格先于（strongly happens before，参见 C++ 标准 `[intro.races]`）任何参与线程从该等待中解除阻塞或退出。

以下示例演示如何使用 `__syncthreads()` 同步线程块内线程，并安全地对共享数组求和：

```cpp
#include <cuda_runtime_api.h>
#include <memory.h>
#include <cstdlib>
#include <ctime>
#include <stdio.h>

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

void initArray(int* A, int length)
{
     std::srand(std::time({}));
    for(int i=0; i<length; i++)
    {
        A[i] = int(10.f * (rand() / (float)RAND_MAX));
    }
}

int main(int argc, char** arg)
{
    constexpr int block_size = 128;
    constexpr int input_length = 1024;
    constexpr int output_length = input_length / block_size;

    // Pointers to memory vectors
    int* input = nullptr;
    int* output = nullptr;
    int* comparisonResult = (int*)malloc(output_length*sizeof(int));

    // Use unified memory to allocate buffers
    cudaMallocManaged(&input, input_length*sizeof(int));
    cudaMallocManaged(&output, output_length*sizeof(int));
    
    initArray(input, input_length);
    int grid_size = input_length / block_size;

    example_syncthreads<<<grid_size, block_size>>>(input, output);
    cudaDeviceSynchronize();

    for(int i=0; i<output_length; i++)
    {
        comparisonResult[i] = 0;
        for(int j=0; j < block_size; j++)
        {
            comparisonResult[i] += input[i*block_size + j];
        }
    }
    
    for(int i=0; i< output_length; i++)
    {
        if(output[i] != comparisonResult[i])
        {
            printf("Results do not match at index %d: %d != %d\n", i, output[i], comparisonResult[i]);
            exit(-1);
        }
    }
    printf("Test passed\n");

    return 0;
}
```

`__syncthreads*()` 允许出现在条件分支代码中，但前提是该条件在整个线程块内求值结果一致（Uniform）。否则，程序执行可能挂起（死锁）或产生未预期的副作用。

以下示例为合法用法：

```cpp
// assuming blockDim.x is 128
__global__ void syncthreads_valid_behavior(int* input_data, int* output_data) {
    __shared__ int shared_data[128];
    shared_data[threadIdx.x] = input_data[threadIdx.x];
    if (blockIdx.x > 0) { // CORRECT, uniform condition across all block threads
        __syncthreads();
        output_data[threadIdx.x] = shared_data[128 - threadIdx.x];
    }
}
```

而以下两个示例均属于非法用法，会导致核函数挂起或未定义行为：

```cpp
// assuming blockDim.x is 128
__global__ void syncthreads_invalid_behavior1(int* input_data, int* output_data) {
    __shared__ int shared_data[256];
    shared_data[threadIdx.x] = input_data[threadIdx.x];
    if (threadIdx.x > 0) { // WRONG, non-uniform condition
        __syncthreads();   // Undefined Behavior
        output_data[threadIdx.x] = shared_data[128 - threadIdx.x];
    }
}
```

```cpp
// assuming blockDim.x is 128
__global__ void syncthreads_invalid_behavior2(int* input_data, int* output_data) {
    __shared__ int shared_data[256];
    shared_data[threadIdx.x] = input_data[threadIdx.x];
    for (int i = 0; i < blockDim.x; ++i) {
        if (i == threadIdx.x) { // WRONG, non-uniform condition
            __syncthreads();    // Undefined Behavior
        }
    }
    output_data[threadIdx.x] = shared_data[128 - threadIdx.x];
}
```

**带谓词的 `__syncthreads()` 变体**：

```cpp
int __syncthreads_count(int predicate);
```

与 `__syncthreads()` 相同，但会对线程块内所有未退出线程的 `predicate` 进行求值，并返回 `predicate` 为非零值的线程数量。

```cpp
int __syncthreads_and(int predicate);
```

与 `__syncthreads()` 相同，但会对线程块内所有未退出线程的 `predicate` 进行求值；当且仅当所有未退出线程的 `predicate` 均为非零值时返回非零值。

```cpp
int __syncthreads_or(int predicate);
```

与 `__syncthreads()` 相同，但会对线程块内所有未退出线程的 `predicate` 进行求值；当且仅当至少有一个未退出线程的 `predicate` 为非零值时返回非零值。

### 5.4.4.2. Warp 同步函数

```cpp
void __syncwarp(unsigned mask = 0xFFFFFFFF);
```

内建函数 `__syncwarp()` 用于协调同一 Warp 内线程之间的通信。当同一 Warp 内的部分线程访问共享内存或全局内存中的相同地址时，可能发生写后读（RAW）、读后写（WAR）或写后写（WAW）数据冒险，在这些访问之间同步线程可避免数据竞争。

调用 `__syncwarp(mask)` 会在 `mask` 所指定的 Warp 参与线程之间建立内存序保证：对 `__syncwarp(mask)` 的调用严格先于（strongly happens before，参见 C++ 标准 `[intro.races]`）`mask` 中指定的任意 Warp 线程从等待中解除阻塞或退出。

该函数受「5.4.6.6. Warp `__sync` 内建函数约束」的制约。

以下示例展示了如何使用 `__syncwarp()` 同步 Warp 内线程以安全访问共享内存数组：

```cpp
__global__ void example_syncwarp(int* input_data, int* output_data) {
    if (threadIdx.x < warpSize) {
        __shared__ int shared_data[warpSize];
        shared_data[threadIdx.x] = input_data[threadIdx.x];

        __syncwarp(); // equivalent to __syncwarp(0xFFFFFFFF)
        if (threadIdx.x == 0)
            output_data[0] = shared_data[1];
    }
}
```

### 5.4.4.3. 内存栅栏函数（Memory Fence Functions）

CUDA 编程模型采用弱序内存模型（Weakly Ordered Memory Model）。换言之，一个 CUDA 线程向共享内存、全局内存、页锁定主机内存或对等设备内存写入数据的顺序，并不必然等同于另一个 CUDA 线程或主机线程观察到这些写入的顺序。在没有内存栅栏或同步机制的情况下并发读写同一内存位置将导致未定义行为。

在以下示例中，线程 1 执行 `writeXY()`，线程 2 执行 `readXY()`：

```cpp
__device__ int X = 1, Y = 2;

__device__ void writeXY() {
    X = 10;
    Y = 20;
}

__device__ void readXY() {
    int B = Y;
    int A = X;
}
```

两个线程同时对相同内存位置 `X` 和 `Y` 进行读写。任何数据竞争都会导致未定义行为且没有确定语义，因此 `A` 和 `B` 最终可能取任意值。

内存栅栏和同步函数用于强制实施顺序一致（Sequentially Consistent）的访存序。这些函数的差异在于强制保序的线程作用域（Thread Scope），而与被访问的内存空间无关（涵盖共享内存、全局内存、页锁定主机内存以及对等设备内存）。

> **提示**：出于安全性与可移植性考虑，建议尽可能优先使用 `libcu++` 提供的 `cuda::atomic_thread_fence`。

**线程块级内存栅栏（Block-level memory fence）**

- **CUDA C++**

```cpp
// <cuda/atomic> header
cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_block);
```

保证：
- 调用线程在 `cuda::atomic_thread_fence()` 之前对所有内存执行的写操作，在调用线程所在线程块的所有线程看来，均发生在该线程在 `cuda::atomic_thread_fence()` 之后对所有内存执行的写操作之前；
- 调用线程在 `cuda::atomic_thread_fence()` 之前对所有内存执行的读操作，均排序在该线程在 `cuda::atomic_thread_fence()` 之后对所有内存执行的读操作之前。

- **Intrinsics**

```cpp
void __threadfence_block();
```

保证：
- 调用线程在 `__threadfence_block()` 之前对所有内存执行的写操作，在调用线程所在线程块的所有线程看来，均发生在该线程在 `__threadfence_block()` 之后对所有内存执行的写操作之前；
- 调用线程在 `__threadfence_block()` 之前对所有内存执行的读操作，均排序在该线程在 `__threadfence_block()` 之后对所有内存执行的读操作之前。

**设备级内存栅栏（Device-level memory fence）**

- **CUDA C++**

```cpp
cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);
```

保证：
- 调用线程在 `cuda::atomic_thread_fence()` 之后对所有内存执行的写操作，在设备内的任意线程看来，绝不会发生在该线程在 `cuda::atomic_thread_fence()` 之前对所有内存执行的写操作之前。

- **Intrinsics**

```cpp
void __threadfence();
```

保证：
- 调用线程在 `__threadfence()` 之后对所有内存执行的写操作，在设备内的任意线程看来，绝不会发生在该线程在 `__threadfence()` 之前对所有内存执行的写操作之前。

**系统级内存栅栏（System-level memory fence）**

- **CUDA C++**

```cpp
cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_system);
```

保证：
- 调用线程在 `cuda::atomic_thread_fence()` 之前对所有内存执行的写操作，在设备内所有线程、主机线程以及所有对等设备线程看来，均发生在该线程在 `cuda::atomic_thread_fence()` 之后对所有内存执行的写操作之前。

- **Intrinsics**

```cpp
void __threadfence_system();
```

保证：
- 调用线程在 `__threadfence_system()` 之前对所有内存执行的写操作，在设备内所有线程、主机线程以及所有对等设备线程看来，均发生在该线程在 `__threadfence_system()` 之后对所有内存执行的写操作之前。

回到前面的代码示例，可按如下方式插入内存栅栏：

- **CUDA C++**

```cpp
#include <cuda/atomic>

__device__ int X = 1, Y = 2;

__device__ void writeXY() {
    X = 10;
    cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);
    Y = 20;
}

__device__ void readXY() {
    int B = Y;
    cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);
    int A = X;
}
```

- **Intrinsics**

```cpp
__device__ int X = 1, Y = 2;

__device__ void writeXY() {
    X = 10;
    __threadfence();
    Y = 20;
}

__device__ void readXY() {
    int B = Y;
    __threadfence();
    int A = X;
}
```

对于上述代码，可能观察到的结果包括：

- `A == 1` 且 `B == 2`（即 `readXY()` 在 `writeXY()` 之前执行）；
- `A == 10` 且 `B == 20`（即 `writeXY()` 在 `readXY()` 之前执行）；
- `A == 10` 且 `B == 2`；
- 不可能出现 `A == 1` 且 `B == 20` 的情形，因为内存栅栏保证了 `X` 的写入先于 `Y` 的写入变为可见。

若线程 1 与线程 2 属于同一线程块，使用块级栅栏即可；若不属于同一线程块但位于同一设备，则必须使用设备级栅栏；若属于两个不同设备的 CUDA 线程，则必须使用系统级栅栏。

下面的典型示例展示了多线程生产者-消费者模式：单次核函数调用完成包含 $N$ 个元素的数组求和。

- 每个线程块先计算数组子集的部分和，并将结果写入全局内存；
- 当所有线程块均完成时，最后一个完成的线程块从全局内存读取各部分和并汇总出最终总和；
- 为了判断哪个线程块最后完成，每个线程块在计算并存回部分和之后，对全局计数器执行原子自增（详见「5.4.5. 原子函数」）；收到计数器旧值等于 `gridDim.x - 1` 的线程块即为最后一个完成的块。

若在写入部分和与原子自增计数器之间缺少内存栅栏，计数器可能在部分和真正写入内存之前就被递增，导致计数器达到 `gridDim.x - 1` 后最后一个线程块提前读取了尚未更新的旧数据。

> **注意**：内存栅栏仅约束内存操作的执行顺序，并不单独保证这些操作对其他线程的缓存可见性。

在下面的代码中，通过将 `result` 声明为 `volatile` 来确保内存操作绕过 L1 缓存以获得可见性（详见 `volatile` 限定变量相关规范）：

```cpp
#include <cuda/atomic>

__device__ int count = 0;

__global__ void sum(const float*    array,
                    int             N,
                    volatile float* result) {
    __shared__ bool isLastBlockDone;
    // Each block sums a subset of the input array.
    float partialSum = calculatePartialSum(array, N);

    if (threadIdx.x == 0) {
        // Thread 0 of each block stores the partial sum to global memory.
        // The compiler will use a store operation that bypasses the L1 cache
        // since the "result" variable is declared as volatile.
        // This ensures that the threads of the last block will read the correct
        // partial sums computed by all other blocks.
        result[blockIdx.x] = partialSum;

        // Thread 0 makes sure that the increment of the "count" variable is
        // only performed after the partial sum has been written to global memory.
        cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);

        // Thread 0 signals that it is done.
        int count_old = atomicInc(&count, gridDim.x);

        // Thread 0 determines if its block is the last block to be done.
        isLastBlockDone = (count_old == (gridDim.x - 1));
    }
    // Synchronize to make sure that each thread reads the correct value of
    // isLastBlockDone.
    __syncthreads();

    if (isLastBlockDone) {
        // The last block sums the partial sums stored in result[0 .. gridDim.x-1]
        float totalSum = calculateTotalSum(result);

        if (threadIdx.x == 0) {
            // Thread 0 of last block stores the total sum to global memory and
            // resets the count variable, so that the next kernel call works
            // properly.
            result[0] = totalSum;
            count     = 0;
        }
    }
}
```

## 5.4.5. 原子函数（Atomic Functions）

原子函数对共享数据执行读-改-写（Read-Modify-Write）操作，使其在逻辑上呈现为单个不可分割的步骤。原子性保证每个操作要么完整执行，要么完全不执行，从而为所有参与线程提供一致的数据视图。

CUDA 通过以下五种方式提供原子函数：

1. **扩展 CUDA C++ 原子函数（`cuda::atomic` 与 `cuda::atomic_ref`）**：
   - 允许在主机端和设备端代码中使用；
   - 遵循 C++ 标准原子操作语义；
   - 允许显式指定原子操作的线程作用域（Thread Scope）。
2. **标准 C++ 原子函数（`cuda::std::atomic` 与 `cuda::std::atomic_ref`）**：
   - 允许在主机端和设备端代码中使用；
   - 遵循 C++ 标准原子操作语义；
   - 不允许指定原子操作的线程作用域。
3. **编译器内建原子函数（`__nv_atomic_<op>()`）**：
   - 自 CUDA 12.8 起提供；
   - 仅允许在设备端代码中使用；
   - 遵循 C++ 标准原子内存序语义；
   - 允许指定原子操作的线程作用域；
   - 具有与 C++ 标准原子操作相同的内存序语义；
   - 支持 `cuda::std::atomic` 和 `cuda::std::atomic_ref` 所允许数据类型的一个子集（不包括 128 位数据类型，除特定交换/CAS/加载存储外，详见各接口说明）；
   - 不支持在 Tile 代码中使用。
4. **CUDA Tile C++ 原子函数（例如 `cuda::tiles::atomic_load`）**：
   - 仅允许在 Tile 代码中使用；
   - 遵循 C++ 标准原子内存序语义；
   - 允许通过 `cuda::tiles::thread_scope` 指定线程作用域。
5. **传统原子函数（Legacy Atomic Functions，`atomic<Op>()`）**：
   - 仅允许在设备端代码中使用；
   - 仅支持 `memory_order_relaxed` 的 C++ 原子内存序语义；
   - 通过函数名后缀指定原子操作的线程作用域；
   - 与编译器内建原子函数不同，传统原子函数仅保证操作本身的原子性，不引入同步点（内存栅栏）；
   - 支持编译器内建原子函数数据类型的一个子集，但原子加法（`atomicAdd`）支持更多数据类型。

> **提示**：出于效率、安全性和可移植性考虑，建议优先使用 `libcu++` 提供的扩展 CUDA C++ 原子函数（`cuda::atomic` / `cuda::atomic_ref`）。

### 5.4.5.1. 传统原子函数（Legacy Atomic Functions）

传统原子函数对存储在全局内存或共享内存中的 32 位、64 位或 128 位字执行原子读-改-写操作。例如，`atomicAdd()` 函数从全局内存或共享内存的指定地址读取一个字，加上给定数值后再写回同一地址。

- 传统原子函数只能在设备函数中使用。
- 对于向量类型（如 `__half2`、`__nv_bfloat162`、`float2` 和 `float4`），读-改-写操作是分别针对向量的各个分量执行的，不保证整个向量在单次访问中具备整体原子性。

本节描述的传统原子函数均采用 `cuda::std::memory_order_relaxed` 内存序，并仅在特定的线程作用域内保证原子性：

- 无后缀的原子 API（例如 `atomicAdd`）：在 `cuda::thread_scope_device` 作用域内具有原子性。
- 带 `_block` 后缀的原子 API（例如 `atomicAdd_block`）：在 `cuda::thread_scope_block` 作用域内具有原子性。
- 带 `_system` 后缀的原子 API（例如 `atomicAdd_system`）：在满足特定条件时，在 `cuda::thread_scope_system` 作用域内具有原子性。

以下示例演示了 CPU 与 GPU 并发对地址 `addr` 处的整数执行系统级原子更新：

```cpp
#include <cuda_runtime.h>

__global__ void atomicAdd_kernel(int* addr) {
    atomicAdd_system(addr, 10);
}

void test_atomicAdd(int device_id) {
    int* addr;
    cudaMallocManaged(&addr, 4);
    *addr = 0;

    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, device_id);
    if (deviceProp.concurrentManagedAccess != 1) {
        return; // the device does not coherently access managed memory concurrently with the CPU
    }

    atomicAdd_kernel<<<...>>>(addr);
    __sync_fetch_and_add(addr, 10);  // CPU atomic operation
}
```

任何原子操作都可以基于 `atomicCAS()`（比较并交换，Compare and Swap）构造实现。例如，单精度浮点数的 `atomicAdd()` 可按如下方式实现：

```cpp
#include <cuda/memory>
#include <cuda/std/bit>

__device__ float customAtomicAdd(float* d_ptr, float value) {
    volatile unsigned* d_ptr_unsigned = reinterpret_cast<unsigned*>(d_ptr);
    unsigned  old_value      = *d_ptr_unsigned;
    unsigned  assumed;
    do {
        assumed                          = old_value;
        float    assumed_float           = cuda::std::bit_cast<float>(assumed);
        float    expected_value          = assumed_float + value;
        unsigned expected_value_unsigned = cuda::std::bit_cast<unsigned>(expected_value);
        old_value                        = atomicCAS(d_ptr_unsigned, assumed, expected_value_unsigned);
    // Note: uses integer comparison to avoid hang in case of NaN (since NaN != NaN)
    } while (assumed != old_value);
    return cuda::std::bit_cast<float>(old_value);
}
```

#### 5.4.5.1.1. `atomicAdd()`

```cpp
T atomicAdd(T* address, T val);
```

该函数在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old + val`；
- 将结果写回同一地址。

函数返回 `old`。

`atomicAdd()` 支持以下数据类型：

- `int`、`unsigned`、`unsigned long long`、`float`、`double`、`__half2`、`__half`；
- 计算能力 8.x 及以上的设备支持 `__nv_bfloat16`、`__nv_bfloat162`；
- 计算能力 9.x 及以上的设备支持 `float2`、`float4`，且仅支持全局内存地址。

对向量类型（如 `__half2` 或 `float4`）调用 `atomicAdd()` 时，原子性分别针对各个分量保证，不保证整个向量作为单次访问的整体原子性。

#### 5.4.5.1.2. `atomicSub()`

```cpp
T atomicSub(T* address, T val);
```

该函数在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old - val`；
- 将结果写回同一地址。

函数返回 `old`。

`atomicSub()` 支持以下数据类型：

- `int`、`unsigned`。

#### 5.4.5.1.3. `atomicInc()`

```cpp
unsigned atomicInc(unsigned* address, unsigned val);
```

该函数在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old >= val ? 0 : (old + 1)`；
- 将结果写回同一地址。

函数返回 `old`。

#### 5.4.5.1.4. `atomicDec()`

```cpp
unsigned atomicDec(unsigned* address, unsigned val);
```

该函数在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `(old == 0 || old > val) ? val : (old - 1)`；
- 将结果写回同一地址。

函数返回 `old`。

#### 5.4.5.1.5. `atomicAnd()`

```cpp
T atomicAnd(T* address, T val);
```

该函数在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old & val`；
- 将结果写回同一地址。

函数返回 `old`。

`atomicAnd()` 支持以下数据类型：

- `int`、`unsigned`、`unsigned long long`。

#### 5.4.5.1.6. `atomicOr()`

```cpp
T atomicOr(T* address, T val);
```

该函数在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old | val`；
- 将结果写回同一地址。

函数返回 `old`。

`atomicOr()` 支持以下数据类型：

- `int`、`unsigned`、`unsigned long long`。

#### 5.4.5.1.7. `atomicXor()`

```cpp
T atomicXor(T* address, T val);
```

该函数在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old ^ val`；
- 将结果写回同一地址。

函数返回 `old`。

`atomicXor()` 支持以下数据类型：

- `int`、`unsigned`、`unsigned long long`。

#### 5.4.5.1.8. `atomicMin()`

```cpp
T atomicMin(T* address, T val);
```

该函数在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old` 与 `val` 的最小值；
- 将结果写回同一地址。

函数返回 `old`。

`atomicMin()` 支持以下数据类型：

- `int`、`unsigned`、`unsigned long long`、`long long`。

#### 5.4.5.1.9. `atomicMax()`

```cpp
T atomicMax(T* address, T val);
```

该函数在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old` 与 `val` 的最大值；
- 将结果写回同一地址。

函数返回 `old`。

`atomicMax()` 支持以下数据类型：

- `int`、`unsigned`、`unsigned long long`、`long long`。

#### 5.4.5.1.10. `atomicExch()`

```cpp
T atomicExch(T* address, T val);
```

```cpp
template<typename T>
T atomicExch(T* address, T val); // only 128-bit types, compute capability 9.x and higher
```

该函数在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 将 `val` 写回同一地址。

函数返回 `old`。

`atomicExch()` 支持以下数据类型：

- `int`、`unsigned`、`unsigned long long`、`float`。

C++ 模板版本的 `atomicExch()` 支持 128 位类型，需满足以下要求：

- 计算能力 9.x 及以上；
- `T` 必须满足 16 字节对齐，即 `alignof(T) >= 16`；
- `T` 必须可平凡复制，即 `std::is_trivially_copyable_v<T>`；
- 对于 C++03 及更早标准：`T` 必须可平凡默认构造，即 `std::is_default_constructible_v<T>`。

#### 5.4.5.1.11. `atomicCAS()`

```cpp
T atomicCAS(T* address, T compare, T val);
```

```cpp
template<typename T>
T atomicCAS(T* address, T compare, T val);  // only 128-bit types, compute capability 9.x and higher
```

该函数在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old == compare ? val : old`；
- 将结果写回同一地址。

函数返回 `old`。

`atomicCAS()` 支持以下数据类型：

- `int`、`unsigned`、`unsigned long long`、`unsigned short`。

C++ 模板版本的 `atomicCAS()` 支持 128 位类型，需满足以下要求：

- 计算能力 9.x 及以上；
- `T` 必须满足 16 字节对齐，即 `alignof(T) >= 16`；
- `T` 必须可平凡复制，即 `std::is_trivially_copyable_v<T>`；
- 对于 C++03 及更早标准：`T` 必须可平凡默认构造，即 `std::is_default_constructible_v<T>`。

### 5.4.5.2. 编译器内建原子函数（Built-in Atomic Functions）

CUDA 12.8 及更高版本支持面向原子操作的 CUDA 编译器内建函数，其内存序语义与 C++ 标准原子操作一致，并支持 CUDA 线程作用域。这类函数沿用 GNU 原子内建函数的签名风格，同时增加了一个表示线程作用域的额外参数。

当支持内建原子函数时，`nvcc` 会定义宏 `__CUDACC_DEVICE_ATOMIC_BUILTINS__`。

以下列出了用于内建原子函数 `order` 和 `scope` 参数的原始枚举值：

```cpp
// atomic memory orders
enum {
   __NV_ATOMIC_RELAXED,
   __NV_ATOMIC_CONSUME,
   __NV_ATOMIC_ACQUIRE,
   __NV_ATOMIC_RELEASE,
   __NV_ATOMIC_ACQ_REL,
   __NV_ATOMIC_SEQ_CST
};
```

```cpp
// thread scopes
enum {
   __NV_THREAD_SCOPE_THREAD,
   __NV_THREAD_SCOPE_BLOCK,
   __NV_THREAD_SCOPE_CLUSTER,
   __NV_THREAD_SCOPE_DEVICE,
   __NV_THREAD_SCOPE_SYSTEM
};
```

- 内存序枚举值与 C++ 标准原子操作的内存序一一对应。
- 线程作用域枚举值遵循 `cuda::thread_scope` 的定义。
- `__NV_ATOMIC_CONSUME` 内存序当前通过更强的 `__NV_ATOMIC_ACQUIRE` 内存序实现。
- `__NV_THREAD_SCOPE_THREAD` 线程作用域当前通过更宽的 `__NV_THREAD_SCOPE_BLOCK` 线程作用域实现。

示例：

```cpp
__device__ T __nv_atomic_load_n(T*  pointer,
                                int memory_order,
                                int thread_scope = __NV_THREAD_SCOPE_SYSTEM);
```

编译器内建原子函数具有以下限制：

- 只能在设备函数中使用；
- 不能作用于局部内存（Local Memory）；
- 不能对这些内建函数取地址；
- `order` 和 `scope` 参数必须是整型字面量（编译期常量），不能是运行时变量；
- `__NV_THREAD_SCOPE_CLUSTER` 线程作用域在 `sm_90` 及更高架构上受支持。

不支持用法示例：

```cpp
 // Not permitted in a host function
 __host__ void bar() {
     unsigned u1 = 1, u2 = 2;
     __nv_atomic_load(&u1, &u2, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_SYSTEM);
 }

 // Not permitted to be applied to local memory
__device__ void foo() {
   unsigned a = 1, b;
   __nv_atomic_load(&a, &b, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_SYSTEM);
}

 // Not permitted as a template default argument.
 // The function address cannot be taken.
 template<void *F = __nv_atomic_load_n>
 class X {
     void *f = F; // The function address cannot be taken.
 };

 // Not permitted to be called in a constructor initialization list.
 class Y {
     int a;
 public:
     __device__ Y(int *b): a(__nv_atomic_load_n(b, __NV_ATOMIC_RELAXED)) {}
 };
```

#### 5.4.5.2.1. `__nv_atomic_fetch_add()`、`__nv_atomic_add()`

```cpp
__device__ T    __nv_atomic_fetch_add(T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
__device__ void __nv_atomic_add      (T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
```

在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old + val`；
- 将结果写回同一地址。

返回值说明：

- `__nv_atomic_fetch_add` 返回 `old`；
- `__nv_atomic_add` 无返回值。

支持的数据类型：`int`、`unsigned`、`unsigned long long`、`float`、`double`。

#### 5.4.5.2.2. `__nv_atomic_fetch_sub()`、`__nv_atomic_sub()`

```cpp
__device__ T    __nv_atomic_fetch_sub(T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
__device__ void __nv_atomic_sub      (T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
```

在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old - val`；
- 将结果写回同一地址。

返回值说明：

- `__nv_atomic_fetch_sub` 返回 `old`；
- `__nv_atomic_sub` 无返回值。

支持的数据类型：`int`、`unsigned`、`unsigned long long`、`float`、`double`。

#### 5.4.5.2.3. `__nv_atomic_fetch_and()`、`__nv_atomic_and()`

```cpp
__device__ T    __nv_atomic_fetch_and(T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
__device__ void __nv_atomic_and      (T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
```

在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old & val`；
- 将结果写回同一地址。

返回值说明：

- `__nv_atomic_fetch_and` 返回 `old`；
- `__nv_atomic_and` 无返回值。

支持的数据类型：任意 4 字节或 8 字节整型。

#### 5.4.5.2.4. `__nv_atomic_fetch_or()`、`__nv_atomic_or()`

```cpp
__device__ T    __nv_atomic_fetch_or(T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
__device__ void __nv_atomic_or      (T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
```

在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old | val`；
- 将结果写回同一地址。

返回值说明：

- `__nv_atomic_fetch_or` 返回 `old`；
- `__nv_atomic_or` 无返回值。

支持的数据类型：任意 4 字节或 8 字节整型。

#### 5.4.5.2.5. `__nv_atomic_fetch_xor()`、`__nv_atomic_xor()`

```cpp
__device__ T    __nv_atomic_fetch_xor(T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
__device__ void __nv_atomic_xor      (T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
```

在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old ^ val`；
- 将结果写回同一地址。

返回值说明：

- `__nv_atomic_fetch_xor` 返回 `old`；
- `__nv_atomic_xor` 无返回值。

支持的数据类型：任意 4 字节或 8 字节整型。

#### 5.4.5.2.6. `__nv_atomic_fetch_min()`、`__nv_atomic_min()`

```cpp
__device__ T    __nv_atomic_fetch_min(T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
__device__ void __nv_atomic_min      (T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
```

在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old` 与 `val` 的最小值；
- 将结果写回同一地址。

返回值说明：

- `__nv_atomic_fetch_min` 返回 `old`；
- `__nv_atomic_min` 无返回值。

支持的数据类型：`unsigned`、`int`、`unsigned long long`、`long long`。

#### 5.4.5.2.7. `__nv_atomic_fetch_max()`、`__nv_atomic_max()`

```cpp
__device__ T    __nv_atomic_fetch_max(T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
__device__ void __nv_atomic_max      (T* address, T val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
```

在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 计算 `old` 与 `val` 的最大值；
- 将结果写回同一地址。

返回值说明：

- `__nv_atomic_fetch_max` 返回 `old`；
- `__nv_atomic_max` 无返回值。

支持的数据类型：`unsigned`、`int`、`unsigned long long`、`long long`。

#### 5.4.5.2.8. `__nv_atomic_exchange()`、`__nv_atomic_exchange_n()`

```cpp
__device__ T    __nv_atomic_exchange_n(T* address, T val,          int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
__device__ void __nv_atomic_exchange  (T* address, T* val, T* ret, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
```

在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- `__nv_atomic_exchange_n` 将 `val` 写入 `address` 所指位置；`__nv_atomic_exchange` 将 `old` 存入 `ret` 所指位置，并将 `val` 所指地址处的值写入 `address` 所指位置。

返回值说明：

- `__nv_atomic_exchange_n` 返回 `old`；
- `__nv_atomic_exchange` 无返回值。

支持的数据类型：

- 任意 4 字节、8 字节或 16 字节数据类型；
- 16 字节数据类型在计算能力 9.x 及以上的设备上受支持。

#### 5.4.5.2.9. `__nv_atomic_compare_exchange()`、`__nv_atomic_compare_exchange_n()`

```cpp
__device__ bool __nv_atomic_compare_exchange  (T* address, T* expected, T* desired, bool weak, int success_order, int failure_order,
                                               int scope = __NV_THREAD_SCOPE_SYSTEM);

__device__ bool __nv_atomic_compare_exchange_n(T* address, T* expected, T desired, bool weak, int success_order, int failure_order,
                                               int scope = __NV_THREAD_SCOPE_SYSTEM);
```

在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- 将 `old` 与 `expected` 指向的值进行比较；
- 若相等，则返回 `true` 并将 `desired` 写入 `address` 指向的位置；否则返回 `false` 并将 `old` 写回 `expected` 指向的位置。

参数 `weak` 会被忽略，函数会在 `success_order` 与 `failure_order` 中选取更强的内存序来执行比较并交换操作。

支持的数据类型：

- 任意 2 字节、4 字节、8 字节或 16 字节数据类型；
- 16 字节数据类型在计算能力 9.x 及以上的设备上受支持。

#### 5.4.5.2.10. `__nv_atomic_load()`、`__nv_atomic_load_n()`

```cpp
__device__ void __nv_atomic_load  (T* address, T* ret, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
__device__ T    __nv_atomic_load_n(T* address,         int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
```

在单次原子事务中执行以下操作：

- 从全局内存或共享内存的地址 `address` 读取旧值 `old`；
- `__nv_atomic_load` 将 `old` 存入 `ret` 指向的位置；`__nv_atomic_load_n` 直接返回 `old`。

支持的数据类型：任意 1、2、4、8 或 16 字节数据类型。

`order` 不能为 `__NV_ATOMIC_RELEASE` 或 `__NV_ATOMIC_ACQ_REL`。

#### 5.4.5.2.11. `__nv_atomic_store()`、`__nv_atomic_store_n()`

```cpp
__device__ void __nv_atomic_store  (T* address, T* val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
__device__ void __nv_atomic_store_n(T* address, T  val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
```

在单次原子事务中执行以下操作：

- 对位于全局内存或共享内存地址 `address` 处的数据执行原子存储事务（原文注：访问 `address` 所指旧值位置并原子更新）；
- `__nv_atomic_store` 读取 `val` 指向的值并写入 `address` 指向的位置；`__nv_atomic_store_n` 直接将 `val` 写入 `address` 指向的位置。

`order` 不能为 `__NV_ATOMIC_CONSUME`、`__NV_ATOMIC_ACQUIRE` 或 `__NV_ATOMIC_ACQ_REL`。

#### 5.4.5.2.12. `__nv_atomic_thread_fence()`

```cpp
__device__ void __nv_atomic_thread_fence(int order, int scope = __NV_THREAD_SCOPE_SYSTEM);
```

该原子函数根据指定的内存序在当前线程发起的访存请求之间建立排序关系，线程作用域参数则指定哪些线程集合能够观察到此次栅栏的保序效果。

## 5.4.6. Warp 函数（Warp Functions）

本节介绍允许同一 Warp 内线程相互通信并协同计算的 Warp 级函数。

> **提示**：出于效率、安全性和可移植性考虑，建议尽可能优先使用 `CUB` 的 Warp 级“集合（Collective）”原语来执行 Warp 操作。

### 5.4.6.1. Warp 活跃掩码（Warp Active Mask）

```cpp
unsigned __activemask();
```

该函数返回一个 32 位整型掩码，表示调用时当前 Warp 中所有处于活跃（Active）状态的线程。若调用 `__activemask()` 时 Warp 的第 $N$ 条 Lane 处于活跃状态，则第 $N$ 位被置为 `1`；非活跃线程对应位为 `0`。已退出程序的线程始终标记为非活跃。

> **警告**：`__activemask()` 不能用于判定哪些 Warp Lane 执行了某个分支。该函数仅面向机会式（Opportunistic）Warp 级编程，只提供调用瞬间 Warp 内活跃线程的瞬时快照。

```cpp
// Check whether at least one thread's predicate evaluates to true
if (pred) {
    // Invalid: the value of 'at_least_one' is non-deterministic
    // and could vary between executions.
    at_least_one = __activemask() > 0;
}
```

需要注意，在 `__activemask()` 调用点处收敛的线程并不保证在后续指令中依然保持收敛，除非后续指令本身就是带同步语义的 Warp 内建函数（`__sync`）。例如，编译器可能重排指令，从而无法保证活跃线程集合维持不变：

```cpp
unsigned mask      = __activemask();              // Assume mask == 0xFFFFFFFF (all bits set, all threads active)
int      predicate = threadIdx.x % 2 == 0;        // 1 for even threads, 0 for odd threads
int      result    = __any_sync(mask, predicate); // Active threads might not be preserved
```

### 5.4.6.2. Warp 投票函数（Warp Vote Functions）

```cpp
int      __all_sync   (unsigned mask, int predicate);
int      __any_sync   (unsigned mask, int predicate);
unsigned __ballot_sync(unsigned mask, int predicate);
```

Warp 投票函数允许同一 Warp 内的线程执行归约并广播（Reduction-and-Broadcast）操作。它们从 Warp 中每个未退出线程接收整型参数 `predicate`，将其与零比较，然后跨活跃线程按以下规则组合（归约），并将单个返回值广播给所有参与线程：

- **`__all_sync(unsigned mask, predicate)`**：对 `mask` 中所有未退出线程的 `predicate` 求值；当且仅当所有这些线程的 `predicate` 均为非零值时返回非零值。
- **`__any_sync(unsigned mask, predicate)`**：对 `mask` 中所有未退出线程的 `predicate` 求值；当且仅当至少有一个线程的 `predicate` 为非零值时返回非零值。
- **`__ballot_sync(unsigned mask, predicate)`**：对 `mask` 中所有未退出线程的 `predicate` 求值并返回一个 32 位无符号整数，当且仅当第 $N$ 个线程处于活跃状态且其 `predicate` 为非零值时，返回值的第 $N$ 位置为 `1`，否则为 `0`。

这些函数受「5.4.6.6. Warp `__sync` 内建函数约束」的制约。

> **警告**：上述内建函数不提供任何内存序（Memory Ordering）保证。

### 5.4.6.3. Warp 匹配函数（Warp Match Functions）

> **提示**：建议使用 `libcu++` 提供的 `cuda::device::warp_match_all()` 函数，作为 `__match_all_sync` 更通用、更安全的替代方案。

```cpp
unsigned __match_any_sync(unsigned mask, T value);
unsigned __match_all_sync(unsigned mask, T value, int *pred);
```

Warp 匹配函数在 Warp 内未退出线程之间对某个变量执行广播并比较（Broadcast-and-Compare）操作：

- **`__match_any_sync`**：返回 `mask` 中与当前线程持有按位相同 `value` 的所有未退出线程所组成的掩码。
- **`__match_all_sync`**：若 `mask` 中所有未退出线程持有的 `value` 按位完全相同，则返回 `mask`，并将谓词 `*pred` 置为 `true`（非零）；否则返回 `0`，并将 `*pred` 置为 `false`（0）。

`T` 可以是 `int`、`unsigned`、`long`、`unsigned long`、`long long`、`unsigned long long`、`float` 或 `double`。

这些函数受「5.4.6.6. Warp `__sync` 内建函数约束」的制约。

> **警告**：上述内建函数不提供任何内存序保证。

### 5.4.6.4. Warp 归约函数（Warp Reduce Functions）

> **提示**：出于效率、安全性和可移植性考虑，建议尽可能优先使用 `CUB` 的 Warp 级“集合”原语来执行 Warp 归约。

仅在计算能力 8.x 及以上设备上受支持。

```cpp
T        __reduce_add_sync(unsigned mask, T value);
T        __reduce_min_sync(unsigned mask, T value);
T        __reduce_max_sync(unsigned mask, T value);

unsigned __reduce_and_sync(unsigned mask, unsigned value);
unsigned __reduce_or_sync (unsigned mask, unsigned value);
unsigned __reduce_xor_sync(unsigned mask, unsigned value);
```

`__reduce_<op>_sync` 内建函数在同步 `mask` 所指定的全部未退出线程之后，对各线程提供的 `value` 执行硬件归约操作：

- **`__reduce_add_sync`、`__reduce_min_sync`、`__reduce_max_sync`**：对 `mask` 中每个未退出线程提供的 `value` 执行算术加法、最小值或最大值归约并返回结果。`T` 可为 `unsigned` 或 `signed` 整数类型（`int` / `unsigned`）。
- **`__reduce_and_sync`、`__reduce_or_sync`、`__reduce_xor_sync`**：对 `mask` 中每个未退出线程提供的 `value` 执行按位与、按位或或按位异或归约并返回结果。

这些函数受「5.4.6.6. Warp `__sync` 内建函数约束」的制约。

> **警告**：上述内建函数不提供任何内存序保证。

### 5.4.6.5. Warp 洗牌函数（Warp Shuffle Functions）

> **提示**：建议使用 `libcu++` 的 `cuda::device::warp_shuffle()` 函数作为 `__shfl_sync()` 和 `__shfl_<op>_sync()` 内建函数更通用、更安全的替代方案。

```cpp
T __shfl_sync     (unsigned mask, T value, int      srcLane,  int width=warpSize);
T __shfl_up_sync  (unsigned mask, T value, unsigned delta,    int width=warpSize);
T __shfl_down_sync(unsigned mask, T value, unsigned delta,    int width=warpSize);
T __shfl_xor_sync (unsigned mask, T value, int      laneMask, int width=warpSize);
```

Warp 洗牌函数允许 Warp 内的未退出线程在不经过共享内存的情况下直接交换寄存器中的数值：

- **`__shfl_sync()`（从索引 Lane 直接拷贝）**：返回由 `srcLane` 指定的线程所持有的 `value`。
  - 若 `width` 小于 `warpSize`，则 Warp 被划分为若干长度为 `width` 的独立子段，每个子段拥有从 `0` 开始的逻辑 Lane ID。
  - 若 `srcLane` 超出 `[0, width - 1]` 范围，则结果取自同一子段内 `srcLane % width` 所对应的 Lane。
- **`__shfl_up_sync()`（从更低 ID 的 Lane 拷贝）**：将调用线程的 Lane ID 减去 `delta` 得到源 Lane ID，并返回该源 Lane 所持有的 `value`——效果相当于将 `value` 沿 Warp 向上平移 `delta` 条 Lane。
  - 若 `width` 小于 `warpSize`，每个长度为 `width` 的子段作为独立实体运行，逻辑 Lane ID 从 `0` 开始。
  - 源 Lane 索引不会在 `width` 边界处回绕，因此子段内最低的 `delta` 条 Lane 保持原值不变。
- **`__shfl_down_sync()`（从更高 ID 的 Lane 拷贝）**：将调用线程的 Lane ID 加上 `delta` 得到源 Lane ID，并返回该源 Lane 所持有的 `value`——效果相当于将 `value` 沿 Warp 向下平移 `delta` 条 Lane。
  - 若 `width` 小于 `warpSize`，每个长度为 `width` 的子段作为独立实体运行，逻辑 Lane ID 从 `0` 开始。
  - 与 `__shfl_up_sync()` 类似，源 Lane 索引不会在 `width` 边界回绕，因此子段内最高的 `delta` 条 Lane 保持原值不变。
- **`__shfl_xor_sync()`（基于自身 Lane ID 按位异或拷贝）**：将调用线程的 Lane ID 与 `laneMask` 按位异或得到源 Lane ID，并返回该源 Lane 所持有的 `value`。该模式实现了蝶形（Butterfly）寻址拓扑，广泛用于树形归约和广播。
  - 若 `width` 小于 `warpSize`，每组 `width` 个连续线程能够访问前面分组的元素，但若试图访问后面分组的元素，则会返回其自身原有的 `value`。

支持的数据类型 `T` 包括：

- `int`、`unsigned`、`long`、`unsigned long`、`long long`、`unsigned long long`、`float`、`double`；
- 包含头文件 `cuda_fp16.h` 后支持 `__half` 和 `__half2`；
- 包含头文件 `cuda_bf16.h` 后支持 `__nv_bfloat16` 和 `__nv_bfloat162`。

线程只能从同样活跃参与该内建函数调用的另一线程读取数据；如果目标线程非活跃，读取到的结果是未定义的。

`width` 必须是区间 `[1, warpSize]` 内的 2 的幂（即 `1`、`2`、`4`、`8`、`16` 或 `32`），否则会产生未定义结果。

这些函数受「5.4.6.6. Warp `__sync` 内建函数约束」的制约。

合法 Warp 洗牌用法示例：

```cpp
int laneId = threadIdx.x % warpSize;
int data   = ...

// all warp threads get 'data' from lane 0
int result1 = __shfl_sync(0xFFFFFFFF, data, 0);

if (laneId < 4) {
    // lanes 0, 1, 2, 3 get 'data' from lane 1
    int result2 = __shfl_sync(0xb1111, data, 1);
}

// lanes [0 - 15] get 'data' from lane 0
// lanes [16 - 31] get 'data' from lane 16
int result3 = __shfl_sync(0xFFFFFFFF, value, warpSize / 2);

// each lane gets 'data' from the lane two positions above
// lanes 30, 31 get their original value
int result4 = __shfl_down_sync(0xFFFFFFFF, data, 2);
```

非法 Warp 洗牌用法示例：

```cpp
int laneId = threadIdx.x % warpSize;
int value  = ...
 // undefined behavior: lane 0 does not participate in the call
int result = (laneId > 0) ? __shfl_sync(0xFFFFFFFF, value, 0) : 0;

if (laneId <= 4) {
    // undefined behavior: destination lanes 5, 6 are not active for lanes 3, 4
    result = __shfl_down_sync(0b11111, value, 2);
}

// undefined behavior: width is not a power of 2
__shfl_sync(0xFFFFFFFF, value, 0, /*width=*/31);
```

> **警告**：上述内建函数不隐含内存屏障（Memory Barrier），也不保证任何内存序。

**示例 1：在 Warp 内广播单个数值**

- **CUDA C++**

```cpp
#include <cassert>
#include <cuda/warp>

__global__ void warp_broadcast_kernel(int input) {
    int laneId = threadIdx.x % 32;
    int value;
    if (laneId == 0) { // unused variable for all threads except lane 0
        value = input;
    }
    value = cuda::device::warp_shuffle_idx(value, 0); // Synchronize all threads in warp, and get "value" from lane 0
    assert(value == input);
}

int main() {
    warp_broadcast_kernel<<<1, 32>>>(1234);
    cudaDeviceSynchronize();
    return 0;
}
```

- **Intrinsics**

```cpp
#include <assert.h>

__global__ void warp_broadcast_kernel(int input) {
    int laneId = threadIdx.x % 32;
    int value;
    if (laneId == 0) { // unused variable for all threads except lane 0
        value = input;
    }
    value = __shfl_sync(0xFFFFFFFF, value, 0); // Synchronize all threads in warp, and get "value" from lane 0
    assert(value == input);
}

int main() {
    warp_broadcast_kernel<<<1, 32>>>(1234);
    cudaDeviceSynchronize();
    return 0;
}
```

**示例 2：跨 8 线程子分区的包含式前缀和扫描（Inclusive Plus-Scan）**

> **提示**：建议使用 `cub::WarpScan` 以获得高效且通用的 Warp 扫描实现。

- **CUDA C++**

```cpp
#include <cstdio>
#include <cub/cub.cuh>

__global__ void scan_sub_partition_with_8_threads_kernel() {
    using WarpScan    = cub::WarpScan<int, 8>;
    using TempStorage = typename WarpScan::TempStorage;
    __shared__ TempStorage temp_storage;

    int laneId = threadIdx.x % 32;
    int value  = 31 - laneId; // starting value to accumulate
    int partial_sum;
    WarpScan(temp_storage).InclusiveSum(value, partial_sum);
    printf("Thread %d final value = %d\n", threadIdx.x, partial_sum);
}

int main() {
    scan_sub_partition_with_8_threads_kernel<<<1, 32>>>();
    cudaDeviceSynchronize();
    return 0;
}
```

- **Intrinsics**

```cpp
#include <stdio.h>

__global__ void scan_sub_partition_with_8_threads_kernel() {
    int laneId = threadIdx.x % 32;
    int value  = 31 - laneId; // starting value to accumulate
    // Loop to accumulate scan within my partition.
    // Scan requires log2(8) == 3 steps for 8 threads
    for (int delta = 1; delta <= 4; delta *= 2) {
        int tmp         = __shfl_up_sync(0xFFFFFFFF, value, delta, /*width=*/8); // read from laneId - delta
        int source_lane = laneId % 8 - delta;
        if (source_lane >= 0) // lanes with 'source_lane < 0' have their value unchanged
            value += tmp;
    }
    printf("Thread %d final value = %d\n", threadIdx.x, value);
}

int main() {
    scan_sub_partition_with_8_threads_kernel<<<1, 32>>>();
    cudaDeviceSynchronize();
    return 0;
}
```

**示例 3：跨整个 Warp 的归约（Reduction）**

> **提示**：建议使用 `cub::WarpReduce` 以获得高效且通用的 Warp 归约实现。

- **CUDA C++**

```cpp
#include <cstdio>
#include <cub/cub.cuh>
#include <cuda/warp>

__global__ void warp_reduce_kernel() {
    using WarpReduce  = cub::WarpReduce<int>;
    using TempStorage = typename WarpReduce::TempStorage;
    __shared__ TempStorage temp_storage;

    int laneId     = threadIdx.x % 32;
    int value      = 31 - laneId; // starting value to accumulate
    auto aggregate = WarpReduce(temp_storage).Sum(value);
    aggregate      = cuda::device::warp_shuffle_idx(aggregate, 0);
    printf("Thread %d final value = %d\n", threadIdx.x, aggregate);
}

int main() {
    warp_reduce_kernel<<<1, 32>>>();
    cudaDeviceSynchronize();
    return 0;
}
```

- **Intrinsics**

```cpp
#include <stdio.h>

__global__ void warp_reduce_kernel() {
    int laneId = threadIdx.x % 32;
    int value  = 31 - laneId; // starting value to accumulate
    // Use XOR mode to perform butterfly reduction
    // A full-warp reduction requires log2(32) == 5 steps
    for (int i = 1; i <= 16; i *= 2)
        value += __shfl_xor_sync(0xFFFFFFFF, value, i);
    // "value" now contains the sum across all threads
    printf("Thread %d final value = %d\n", threadIdx.x, value);
}

int main() {
    warp_reduce_kernel<<<1, 32>>>();
    cudaDeviceSynchronize();
    return 0;
}
```

### 5.4.6.6. Warp `__sync` 内建函数约束

所有带 `_sync` 后缀的 Warp 内建函数，例如：

- `__shfl_sync`、`__shfl_up_sync`、`__shfl_down_sync`、`__shfl_xor_sync`
- `__match_any_sync`、`__match_all_sync`
- `__reduce_add_sync`、`__reduce_min_sync`、`__reduce_max_sync`、`__reduce_and_sync`、`__reduce_or_sync`、`__reduce_xor_sync`
- `__syncwarp`

（以及带 `_sync` 的 Warp 投票函数 `__all_sync`、`__any_sync`、`__ballot_sync`）均通过 `mask` 参数指明参与此次调用的 Warp 线程集合，以确保硬件执行该内建指令前完成正确的线程收敛。`mask` 中的每一位对应线程的 Lane ID（`threadIdx.x % warpSize`）。内建函数会等待 `mask` 中指定的所有未退出 Warp 线程到达调用点。正确执行必须满足以下约束：

- 每个执行调用的线程，其在 `mask` 中的对应位必须为 `1`；
- 每个未执行调用的线程，其在 `mask` 中的对应位必须为 `0`（已退出的线程会被忽略）；
- `mask` 中指定的所有未退出线程必须使用完全相同的 `mask` 值执行该内建函数；
- Warp 内线程可以使用不同的 `mask` 值并发调用内建函数，前提是这些 `mask` 彼此互不相交（Disjoint）——即使在分化控制流中这也是合法的。

如果出现以下任一情况，Warp `__sync` 函数的行为即属非法（可能导致核函数挂起或未定义行为）：

- 调用线程自身未包含在 `mask` 中；
- `mask` 中指定的某个未退出线程既未最终退出，也未在相同程序点以相同 `mask` 值调用该内建函数；
- 在条件分支代码中，分支条件未能对 `mask` 中指定的所有未退出线程求得相同结果。

> **注意**：当 Warp 中所有线程都参与调用（即 `mask` 为 `0xFFFFFFFF`）时，这些内建函数能达到最高执行效率。

合法 Warp 内建函数用法示例：

```cpp
__global__ void valid_examples() {
    if (threadIdx.x < 4) {        // threads 0, 1, 2, 3 are active
        __all_sync(0b1111, pred); // CORRECT, threads 0, 1, 2, 3 participate in the call
    }

    if (threadIdx.x == 0)
        return; // exit
    // CORRECT, all non-exited threads participate in the call
    __all_sync(0xFFFFFFFF, pred);
}
```

互不相交 `mask`（Disjoint `mask`）示例：

```cpp
__global__ void example_syncwarp_with_mask(int* input_data, int* output_data) {
    if (threadIdx.x < warpSize) {
        __shared__ int shared_data[warpSize];
        shared_data[threadIdx.x] = input_data[threadIdx.x];

        unsigned mask = threadIdx.x < 16 ? 0xFFFF : 0xFFFF0000; // CORRECT
        __syncwarp(mask);
        if (threadIdx.x == 0 || threadIdx.x == 16)
            output_data[threadIdx.x] = shared_data[threadIdx.x + 1];
    }
}
```

```cpp
__global__ void example_syncwarp_with_mask_branches(int* input_data, int* output_data) {
    if (threadIdx.x < warpSize) {
        __shared__ int shared_data[warpSize];
        shared_data[threadIdx.x] = input_data[threadIdx.x];

        if (threadIdx.x < 16) {
            unsigned mask = 0xFFFF; // CORRECT
            __syncwarp(mask);
            output_data[threadIdx.x] = shared_data[15 - threadIdx.x];
        }
        else {
            unsigned mask = 0xFFFF0000; // CORRECT
            __syncwarp(mask);
            output_data[threadIdx.x] = shared_data[31 - threadIdx.x];
        }
    }
}
```

非法 Warp 内建函数用法示例：

```cpp
if (threadIdx.x < 4) {           // threads 0, 1, 2, 3 are active
    __all_sync(0b0000011, pred); // WRONG, threads 2, 3 are active but not set in mask
    __all_sync(0b1111111, pred); // WRONG, threads 4, 5, 6 are not active but set in mask
}

// WRONG, participating threads have a different and overlapping mask
__all_sync(threadIdx.x == 0 ? 1 : 0xFFFFFFFF, pred);
```

## 5.4.7. CUDA 专用宏（CUDA-Specific Macros）

### 5.4.7.1. `__CUDA_ARCH__`

宏 `__CUDA_ARCH__` 表示当前代码正在编译的目标 NVIDIA GPU 虚拟架构，其值可能不同于运行时设备的实际计算能力。借助该宏可以针对特定 GPU 架构编写专用代码路径，从而获得最优性能或使用架构特有的特性与指令；该宏也可用于区分主机代码和设备代码。

`__CUDA_ARCH__` 仅在设备代码（即 `__device__`、`__host__ __device__` 和 `__global__` 函数）中定义。该宏的值与 `nvcc` 编译选项 `compute_<version>` 相关联，满足关系 `__CUDA_ARCH__ = <version> * 10`。

示例：

```bash
nvcc --generate-code arch=compute_80,code=sm_90 prog.cu
```

此时 `__CUDA_ARCH__` 被定义为 `800`。

**`__CUDA_ARCH__` 的使用约束**

**1.** 以下实体的类型签名不得依赖 `__CUDA_ARCH__` 是否定义或其取值：

- `__global__` 函数与函数模板；
- `__device__` 和 `__constant__` 变量；
- 纹理（Textures）与表面（Surfaces）。

示例：

```cpp
#if !defined(__CUDA_ARCH__)
    typedef int my_type;
#else
    typedef double my_type;
#endif

__device__ my_type my_var;           // ERROR: my_var's type depends on __CUDA_ARCH__

__global__ void kernel(my_type in) { // ERROR: kernel's type depends on __CUDA_ARCH__
    ...
}
```

**2.** `__global__` 函数模板的实例化不得依赖 `__CUDA_ARCH__` 是否定义或其取值。也就是说，相同的模板实例化（及等价的模板参数）必须同时出现在**所有**设备程序和主机程序中（无论这些实例化在运行时是否真的会被启动）。

示例：

```cpp
__device__ int result;

template <typename T>
__global__ void kernel(T in) {
    result = in;
}

__host__ __device__ void host_device_function(void) {
#if !defined(__CUDA_ARCH__)
    kernel<<<1, 1>>>(1); // ERROR: "kernel<int>" instantiation only
                            //        when __CUDA_ARCH__ is undefined!
#endif
}

int main(void) {
    host_device_function();
    cudaDeviceSynchronize();
    return 0;
}
```

可通过将核心计算逻辑从 `__global__` 函数移入被其调用的 `__device__` 函数模板来规避该问题；在 `__global__` 函数体内，即可安全地依据 `__CUDA_ARCH__` 以不同参数条件实例化该 `__device__` 函数模板。

**3.** 在分离编译（Separate Compilation）模式下，具有外部链接（External Linkage）的函数或变量定义是否存在，不得依赖 `__CUDA_ARCH__` 是否定义或其取值。

示例：

```cpp
#if !defined(__CUDA_ARCH__)
    void host_function(void) {} // ERROR: The definition of host_function()
                                //        is only present when __CUDA_ARCH__
                                //        is undefined
#endif
```

**4.** 在分离编译模式下，不应在头文件中使用预处理宏 `__CUDA_ARCH__` 以免不同目标文件产生不一致行为；否则所有目标文件必须针对同一虚拟架构编译。如果头文件中定义的弱链接函数或模板函数的行为依赖于 `__CUDA_ARCH__`，而包含该头文件的多个目标文件分别以不同计算架构编译，那么链接时这些函数实例之间就会发生冲突。

例如，假设头文件 `a.h` 包含如下代码：

```cpp
template<typename T>
__device__ T* get_ptr() {
#if __CUDA_ARCH__ == 900
    return nullptr; /* no address */
#else
    __shared__ T arr[256];
    return arr;
#endif
}
```

若 `a.cu` 和 `b.cu` 均包含 `a.h` 并以相同类型实例化 `get_ptr()`，且 `b.cu` 期望返回非 `NULL` 地址，并按如下命令编译：

```bash
nvcc -arch=compute_70 -dc a.cu
nvcc -arch=compute_80 -dc b.cu
nvcc -arch=sm_80 a.o b.o
```

链接时只会保留某一个版本的 `get_ptr()` 函数，因此程序行为将取决于链接器选择了哪个版本。为避免此问题，必须保证 `a.cu` 与 `b.cu` 针对相同的计算架构编译，或者不要在共享头文件函数中使用 `__CUDA_ARCH__`。

编译器不保证对上述所有不受支持的 `__CUDA_ARCH__` 用法都发出诊断信息。

### 5.4.7.2. `__CUDA_ARCH_SPECIFIC__` 与 `__CUDA_ARCH_FAMILY_SPECIFIC__`

宏 `__CUDA_ARCH_SPECIFIC__` 和 `__CUDA_ARCH_FAMILY_SPECIFIC__` 分别用于标识具备特定架构专属特性（Architecture-Specific）和家族专属特性（Family-Specific）的 GPU 设备（详见「特性集编译器目标」章节）。

与 `__CUDA_ARCH__` 类似，`__CUDA_ARCH_SPECIFIC__` 和 `__CUDA_ARCH_FAMILY_SPECIFIC__` 仅在设备代码（`__device__`、`__host__ __device__` 和 `__global__` 函数）中定义，分别关联 `nvcc` 选项 `compute_<version>a` 和 `compute_<version>f`。

```bash
nvcc --generate-code arch=compute_100a,code=sm_100a prog.cu
```

- `__CUDA_ARCH__ == 1000`
- `__CUDA_ARCH_SPECIFIC__ == 1000`
- `__CUDA_ARCH_FAMILY_SPECIFIC__ == 1000`

```bash
nvcc --generate-code arch=compute_100f,code=sm_103f prog.cu
```

- `__CUDA_ARCH__ == 1000`
- `__CUDA_ARCH_FAMILY_SPECIFIC__ == 1000`
- `__CUDA_ARCH_SPECIFIC__` 未定义

```bash
nvcc -arch=sm_100 prog.cu
```

- `__CUDA_ARCH__ == 1000`
- `__CUDA_ARCH_FAMILY_SPECIFIC__` 未定义
- `__CUDA_ARCH_SPECIFIC__` 未定义

```bash
nvcc -arch=sm_100a prog.cu
# equivalent to:
nvcc --generate-code arch=sm_100a,compute_100,compute_100a prog.cu
```

- `__CUDA_ARCH__ == 1000`
- `__CUDA_ARCH_FAMILY_SPECIFIC__` 未定义
- 同时生成 `__CUDA_ARCH_SPECIFIC__ == 1000` 与 `__CUDA_ARCH_SPECIFIC__` 未定义两份设备代码路径

### 5.4.7.3. CUDA 特性测试宏（Feature Testing Macros）

`nvcc` 提供以下预处理宏用于特性检测；当 CUDA 前端编译器支持对应特性时，这些宏即被定义：

- `__CUDACC_DEVICE_ATOMIC_BUILTINS__`：支持设备端原子编译器内建函数。
- `__NVCC_DIAG_PRAGMA_SUPPORT__`：支持诊断控制编译指示（Diagnostic Pragmas）。
- `__CUDACC_EXTENDED_LAMBDA__`：支持扩展 Lambda（由 `--expt-extended-lambda` 或 `--extended-lambda` 标志启用）。
- `__CUDACC_RELAXED_CONSTEXPR__`：支持放宽限制的 `constexpr` 函数（由 `--expt-relaxed-constexpr` 标志启用）。

### 5.4.7.4. `__nv_pure__` 属性

在 C/C++ 中，纯函数（Pure Function）对其参数没有副作用，可以读取全局变量但不会修改它们。

CUDA 提供 `__nv_pure__` 属性，同时支持主机函数和设备函数。编译器会将 `__nv_pure__` 转换为 GNU 的 `pure` 属性或 Microsoft Visual Studio 的 `noalias` 属性。

```cpp
__device__ __nv_pure__
int add(int a, int b) {
    return a + b;
}
```

## 5.4.8. CUDA 专用函数（CUDA-Specific Functions）

### 5.4.8.1. 地址空间谓词函数（Address Space Predicate Functions）

地址空间谓词函数用于判断一个指针所属的地址空间。

> **提示**：建议使用 `libcu++` 提供的 `cuda::device::is_address_from()` 和 `cuda::device::is_object_from()` 函数，作为地址空间谓词内建函数更安全、更具可移植性的替代方案。

```cpp
__device__ unsigned __isGlobal      (const void* ptr);
__device__ unsigned __isShared      (const void* ptr);
__device__ unsigned __isConstant    (const void* ptr);
__device__ unsigned __isGridConstant(const void* ptr);
__device__ unsigned __isLocal       (const void* ptr);
```

若 `ptr` 包含指向指定地址空间中对象的通用地址（Generic Address），函数返回 `1`，否则返回 `0`。当参数为 `NULL` 指针时，其行为未作规定。

- `__isGlobal()`：全局内存空间；
- `__isShared()`：共享内存空间；
- `__isConstant()`：常量内存空间；
- `__isGridConstant()`：带有 `__grid_constant__` 注解的核函数参数；
- `__isLocal()`：局部内存空间。

### 5.4.8.2. 地址空间转换函数（Address Space Conversion Functions）

CUDA 指针（`T*`）可以访问存储在任意地址空间中的对象。例如，`int*` 既可以访问位于全局内存中的 `int` 对象，也可以访问位于共享内存中的 `int` 对象。

地址空间转换函数用于在通用地址（Generic Address）与特定地址空间内的地址之间进行转换。当编译器无法静态确定指针的地址空间时（例如跨翻译单元调用或与内联 PTX 指令交互时），这些函数尤为有用：

```cpp
__device__ size_t __cvta_generic_to_global  (const void* ptr); // PTX: cvta.to.global
__device__ size_t __cvta_generic_to_shared  (const void* ptr); // PTX: cvta.to.shared
__device__ size_t __cvta_generic_to_constant(const void* ptr); // PTX: cvta.to.const
__device__ size_t __cvta_generic_to_local   (const void* ptr); // PTX: cvta.to.local
```

```cpp
__device__ void* __cvta_global_to_generic  (size_t raw_ptr); // PTX: cvta.global
__device__ void* __cvta_shared_to_generic  (size_t raw_ptr); // PTX: cvta.shared
__device__ void* __cvta_constant_to_generic(size_t raw_ptr); // PTX: cvta.const
__device__ void* __cvta_local_to_generic   (size_t raw_ptr); // PTX: cvta.local
```

以与 PTX 指令交互为例：PTX 指令 `ld.shared.s32 r0, [ptr];` 要求 `ptr` 为共享内存地址空间中的地址。若 CUDA 程序持有指向 `__shared__` 对象的普通 `int*` 指针，则需先调用 `__cvta_generic_to_shared` 将其转换为共享内存空间地址，再传入内联 PTX 指令：

```cpp
__shared__ int smem_var;
smem_var        = 42;
size_t smem_ptr = __cvta_generic_to_shared(&smem_var);
int    output;
asm volatile("ld.shared.s32 %0, [%1];" : "=r"(output) : "l"(smem_ptr) : "memory");
assert(output == 42);
```

利用这类地址表示的常见优化之一是缩减数据结构尺寸：由于共享内存、局部内存和常量内存的地址范围均小于 32 位，因此可以存储 32 位地址而非 64 位通用指针以节省寄存器，同时 32 位整数算术也比 64 位算术更快。将 64 位无符号整数截断为 32 位无符号整数即可得到该地址的 32 位表示：

```cpp
__shared__ int smem_var;
uint32_t       smem_ptr_32bit = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_var));
```

要从 32 位表示恢复通用地址，只需先将其零扩展回 64 位无符号整数，再调用对应的地址空间转换函数：

```cpp
size_t smem_ptr_64bit = static_cast<size_t>(smem_ptr_32bit); // zero-extend to 64 bits
void*  generic_ptr    = __cvta_shared_to_generic(smem_ptr_64bit);
assert(generic_ptr == &smem_var);
```

### 5.4.8.3. 底层加载与存储函数（Low-Level Load and Store Functions）

```cpp
T __ldg(const T* address);
```

`__ldg()` 执行只读 L1/纹理缓存加载操作。它支持所有 C++ 基本类型、CUDA 向量类型（不含 3 分量向量类型）以及扩展浮点类型（如 `__half`、`__half2`、`__nv_bfloat16` 和 `__nv_bfloat162`）。

```cpp
T __ldcg(const T* address);
T __ldca(const T* address);
T __ldcs(const T* address);
T __ldlu(const T* address);
T __ldcv(const T* address);
```

上述函数使用 PTX ISA 指南中定义的缓存操作符执行加载操作，支持所有 C++ 基本类型、CUDA 向量类型（不含 3 分量向量类型）以及扩展浮点类型（`__half`、`__half2`、`__nv_bfloat16`、`__nv_bfloat162`）。

```cpp
void __stwb(T* address, T value);
void __stcg(T* address, T value);
void __stcs(T* address, T value);
void __stwt(T* address, T value);
```

上述函数使用 PTX ISA 指南中定义的缓存操作符执行存储操作，支持所有 C++ 基本类型、CUDA 向量类型（不含 3 分量向量类型）以及扩展浮点类型（`__half`、`__half2`、`__nv_bfloat16`、`__nv_bfloat162`）。

### 5.4.8.4. `__trap()`

> **提示**：建议使用 `libcu++` 提供的 `cuda::std::terminate()` 作为 `__trap()` 的可移植替代方案。

任意设备线程均可通过调用 `__trap()` 函数触发陷阱（Trap）操作：

```cpp
__device__ __tile__ void __trap();
```

调用后核函数执行将立即中止，并向主机程序引发中断。调用 `__trap()` 会导致当前 CUDA 上下文损坏，使后续的所有 CUDA API 调用与核函数启动均失败。

自 CUDA 13.5 起支持在 `__tile__` 函数中调用 `__trap()`。

### 5.4.8.5. `__nanosleep()`

```cpp
__device__ void __nanosleep(unsigned nanoseconds);
```

`__nanosleep(ns)` 将当前线程挂起休眠大约 `ns` 纳秒，最大休眠时长约为 1 毫秒。

示例：以下代码使用 `__nanosleep()` 实现了带指数退避（Exponential Back-off）的互斥锁：

```cpp
__device__ void mutex_lock(unsigned* mutex) {
    unsigned ns = 8;
    while (atomicCAS(mutex, 0, 1) == 1) {
        __nanosleep(ns);
        if (ns < 256) {
            ns *= 2;
        }
    }
}

__device__ void mutex_unlock(unsigned *mutex) {
    atomicExch(mutex, 0);
}
```

### 5.4.8.6. 动态规划扩展指令（Dynamic Programming eXtension, DPX）

DPX 函数集支持针对最多三个 16 位或 32 位有符号/无符号整数参数执行求最值（min/max）以及融合加法与最值（fused add + min/max）操作，并支持可选的 ReLU（即向零截断，clamping to zero）功能。

**比较函数**：

- **三参数版本**，语义为 `max(a, b, c)`、`min(a, b, c)`：

```cpp
     int __vimax3_s32  (     int,      int,      int);
unsigned __vimax3_s16x2(unsigned, unsigned, unsigned);
unsigned __vimax3_u32  (unsigned, unsigned, unsigned);
unsigned __vimax3_u16x2(unsigned, unsigned, unsigned);

     int __vimin3_s32  (     int,      int,      int);
unsigned __vimin3_s16x2(unsigned, unsigned, unsigned);
unsigned __vimin3_u32  (unsigned, unsigned, unsigned);
unsigned __vimin3_u16x2(unsigned, unsigned, unsigned);
```

- **两参数带 ReLU 版本**，语义为 `max(a, b, 0)`、`max(min(a, b), 0)`：

```cpp
     int __vimax_s32_relu  (     int,      int);
unsigned __vimax_s16x2_relu(unsigned, unsigned);

     int __vimin_s32_relu  (     int,      int);
unsigned __vimin_s16x2_relu(unsigned, unsigned);
```

- **三参数带 ReLU 版本**，语义为 `max(a, b, c, 0)`、`max(min(a, b, c), 0)`：

```cpp
     int __vimax3_s32_relu  (     int,      int,      int);
unsigned __vimax3_s16x2_relu(unsigned, unsigned, unsigned);

     int __vimin3_s32_relu  (     int,      int,      int);
unsigned __vimin3_s16x2_relu(unsigned, unsigned, unsigned);
```

- **两参数并返回比较标志版本**（同时通过 `pred` 返回哪个参数更小/更大）：

```cpp
     int __vibmax_s32  (     int,      int, bool* pred);
unsigned __vibmax_u32  (unsigned, unsigned, bool* pred);
unsigned __vibmax_s16x2(unsigned, unsigned, bool* pred);
unsigned __vibmax_u16x2(unsigned, unsigned, bool* pred);

     int __vibmin_s32  (     int,      int, bool* pred);
unsigned __vibmin_u32  (unsigned, unsigned, bool* pred);
unsigned __vibmin_s16x2(unsigned, unsigned, bool* pred);
unsigned __vibmin_u16x2(unsigned, unsigned, bool* pred);
```

**融合加法与最值函数**：

- **三参数版本**，比较 `(first + second)` 与第三个参数，语义为 `max(a + b, c)`、`min(a + b, c)`：

```cpp
     int __viaddmax_s32  (     int,     int,       int);
unsigned __viaddmax_s16x2(unsigned, unsigned, unsigned);
unsigned __viaddmax_u32  (unsigned, unsigned, unsigned);
unsigned __viaddmax_u16x2(unsigned, unsigned, unsigned);

     int __viaddmin_s32  (     int,     int,       int);
unsigned __viaddmin_s16x2(unsigned, unsigned, unsigned);
unsigned __viaddmin_u32  (unsigned, unsigned, unsigned);
unsigned __viaddmin_u16x2(unsigned, unsigned, unsigned);
```

- **三参数带 ReLU 版本**，比较 `(first + second)`、第三个参数与 `0`，语义为 `max(a + b, c, 0)`、`max(min(a + b, c), 0)`：

```cpp
     int __viaddmax_s32_relu  (     int,      int,      int);
unsigned __viaddmax_s16x2_relu(unsigned, unsigned, unsigned);

     int __viaddmin_s32_relu  (     int,      int,      int);
unsigned __viaddmin_s16x2_relu(unsigned, unsigned, unsigned);
```

根据设备计算能力不同，上述指令将由硬件原生加速或由软件模拟实现（各计算能力的支持情况详见「算术指令」章节）。完整 API 请参阅 CUDA Math API 文档。

DPX 非常适用于实现动态规划算法，例如基因组学中的 Smith-Waterman 与 Needleman-Wunsch 序列比对算法，以及路径规划中的 Floyd-Warshall 最短路算法。

求三个 32 位有符号整数的最大值并应用 ReLU：

```cpp
int a           = -15;
int b           = 8;
int c           = 5;
int max_value_0 = __vimax3_s32_relu(a, b, c); // max(-15, 8, 5, 0) = 8
int d           = -2;
int e           = -4;
int max_value_1 = __vimax3_s32_relu(a, d, e); // max(-15, -2, -4, 0) = 0
```

求两个 32 位有符号整数之和、第三个 32 位有符号整数及 0 的最大值（ReLU）：

```cpp
int a           = -5;
int b           = 6;
int c           = -2;
int max_value_0 = __viaddmax_s32_relu(a, b, c); // max(-5 + 6, -2, 0) = max(1, -2, 0) = 1
int d           = 4;
int max_value_1 = __viaddmax_s32_relu(a, d, c); // max(-5 + 4, -2, 0) = max(-1, -2, 0) = 0
```

求两个 32 位无符号整数的最小值并记录比较结果：

```cpp
unsigned a = 9;
unsigned b = 6;
bool     smaller_value;
unsigned min_value = __vibmin_u32(a, b, &smaller_value); // min_value is 6, smaller_value is true
```

求三对打包的 16 位无符号整数的逐元素最大值：

```cpp
unsigned a         = 0x00050002;
unsigned b         = 0x00070004;
unsigned c         = 0x00020006;
unsigned max_value = __vimax3_u16x2(a, b, c); // max(5, 7, 2) and max(2, 4, 6), so max_value is 0x00070006
```

## 5.4.9. 编译器优化提示（Compiler Optimization Hints）

编译器优化提示通过向代码附带额外语义信息来辅助编译器生成更高效的代码。

- 相关内建函数在 SIMT 设备代码中始终可用，但在 Tile 代码中不受支持；
- 主机端代码的支持情况取决于主机编译器。

### 5.4.9.1. `#pragma unroll`

编译器默认会展开迭代次数已知的小循环。开发者也可以使用 `#pragma unroll` 编译指示精确控制任意循环的展开行为。该指令必须紧邻目标循环之前放置，且仅作用于紧随其后的单个循环。

指令后可选附带一个整型常量表达式：

- 若省略该表达式，当循环迭代次数为编译期常量时，循环将被完全展开；
- 若表达式求值为 `0` 或 `1`，则禁止展开该循环；
- 若表达式为非正整数（除 `0` 外）或大于 `INT_MAX`，则忽略该编译指示并发出警告。

示例：

```cpp
struct MyStruct {
    static constexpr int value = 4;
};

inline constexpr int Count = 4;

__device__ void foo(int* p1, int* p2) {
    // no argument specified, the loop will be completely unrolled
    #pragma unroll
    for (int i = 0; i < 12; ++i)
        p1[i] += p2[i] * 2;

    // unroll value = 5
    #pragma unroll (Count + 1)
    for (int i = 0; i < 12; ++i)
        p1[i] += p2[i] * 4;

    // unroll value = 1, loop unrolling disabled
    #pragma unroll 1
    for (int i = 0; i < 12; ++i)
        p1[i] += p2[i] * 8;

    // unroll value = 4
    #pragma unroll (MyStruct::value)
    for (int i = 0; i < 12; ++i)
        p1[i] += p2[i] * 16;

    // negative value, pragma unroll ignored
    #pragma unroll -1
    for (int i = 0; i < 12; ++i)
        p1[i] += p2[i] * 2;
}
```

### 5.4.9.2. `__builtin_assume_aligned()`

> **提示**：建议使用 `libcu++` 提供的 `cuda::std::assume_aligned()` 函数作为该内建函数更安全、更具可移植性的替代方案。

```cpp
void* __builtin_assume_aligned(const void* ptr, size_t align)
void* __builtin_assume_aligned(const void* ptr, size_t align, <integral type> offset)
```

该内建函数允许编译器假定返回的指针至少按 `align` 字节对齐：

- 三参数版本允许编译器假定 `(char*) ptr - offset` 至少按 `align` 字节对齐。

`align` 必须是 2 的幂且为整型字面量。

示例：

```cpp
void* res1 = __builtin_assume_aligned(ptr, 32);    // compiler can assume 'res1' is at least 32-byte aligned
void* res2 = __builtin_assume_aligned(ptr, 32, 8); // compiler can assume 'res2 = (char*) ptr - 8' is at least 32-byte aligned
```

### 5.4.9.3. `__builtin_assume()` 与 `__assume()`

```cpp
void __builtin_assume(bool predicate)
void __assume        (bool predicate) // only with Microsoft Compiler
```

该内建函数告知编译器布尔参数必然为 `true`。若该参数在运行时实际为 `false`，则程序行为未定义。注意：若参数表达式带有副作用，则行为未作规定。

示例：

```cpp
__device__ bool is_greater_than_zero(int value) {
    return value > 0;
}

__device__ bool f(int value) {
    __builtin_assume(value > 0);
    return is_greater_than_zero(value); // returns true, without evaluating the condition
}
```

### 5.4.9.4. `__builtin_constant_p()`

```cpp
int __builtin_constant_p(expression)
```

若编译器能确定 `expression` 为编译期常量，该内建函数返回 `1`，否则返回 `0`。`expression` 不会被求值，因此其中的副作用不会发生。

示例：

```cpp
__device__ int select(int value) {
    return __builtin_constant_p(value) ? value * 2 : value;
}

__global__ void kernel(int* out) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = select(i); // out[i] = i * 2
    }
}
```

### 5.4.9.5. `__builtin_expect()`

```cpp
long __builtin_expect(long input, long expected)
```

该内建函数告知编译器 `input` 预期等于 `expected`，并返回 `input` 的值，通常用于向编译器提供分支预测信息，行为类似于 C++20 的 `[[likely]]` 和 `[[unlikely]]` 属性。

示例：

```cpp
// indicate to the compiler that likely "var == 0"
if (__builtin_expect(var, 0))
    doit();
```

### 5.4.9.6. `__builtin_unreachable()`

```cpp
void __builtin_unreachable(void)
```

该内建函数告知编译器控制流绝不会到达该调用点。若运行时控制流实际到达此处，程序将产生未定义行为。该函数可用于避免为不可达分支生成代码，并消除关于不可达路径的编译器警告。

示例：

```cpp
// indicates to the compiler that the default case label is never reached.
switch (in) {
    case 1:  return 4;
    case 2:  return 10;
    default: __builtin_unreachable();
}
```

### 5.4.9.7. 自定义 ABI 编译指示（Custom ABI Pragmas）

`#pragma nv_abi` 编译指示通过在函数调用边界控制需要保存的寄存器数量，使分离编译模式下的应用程序能够获得接近全程序编译（Whole Program Compilation）的性能。

其语法如下（其中 `EXPR` 为任意整型常量表达式）：

```cpp
#pragma nv_abi preserve_n_data(EXPR) preserve_n_control(EXPR)
```

- `#pragma nv_abi` 后的参数均为可选且顺序任意，但至少必须提供一个参数；
- `preserve_n` 参数用于限制函数调用期间保留的寄存器数量：
  - `preserve_n_data(EXPR)` 限制保留的数据寄存器数量；
  - `preserve_n_control(EXPR)` 限制保留的控制寄存器数量。

`#pragma nv_abi` 可紧邻设备函数的声明或定义之前放置：

```cpp
#pragma nv_abi preserve_n_data(16)
__device__ void dev_func();

#pragma nv_abi preserve_n_data(16) preserve_n_control(8)
__device__ int dev_func() {
    return 0;
}
```

也可以直接放置在设备函数内部某个 C++ 表达式语句的间接函数调用之前。注意：仅支持对自由函数（Free Function）指针的间接调用，不支持对函数引用或类成员函数的间接调用：

```cpp
__device__ int dev_func1();

struct MyStruct {
    __device__ int member_func2();
};

__device__ void test() {
    auto* dev_func_ptr = &dev_func1; // type: int (*)(void)
    #pragma nv_abi preserve_n_control(8)
    int v1 = dev_func_ptr();         // CORRECT, indirect call

    #pragma nv_abi preserve_n_control(8)
    int v2 = dev_func1();            // WRONG, direct call; the pragma has no effect
                                     // dev_func1 has type: int(void)

    auto& dev_func_ref = &dev_func1; // type: int (&)(void)
    #pragma nv_abi preserve_n_control(8)
    int v3 = dev_func_ref();         // WRONG, call to a reference
                                     // the pragma has no effect

    auto member_function_ptr = &MyStruct::member_func2; // type: int (MyStruct::*)(void)
    #pragma nv_abi preserve_n_control(8)
    int v4 = member_function_ptr();  // WRONG, indirect call to member function
                                     // the pragma has no effect
}
```

当应用于设备函数的声明或定义时，该编译指示会修改对该函数所有调用的自定义 ABI 属性；当放置于间接调用点时，它仅影响该次特定调用的 ABI 属性（放在调用点时对直接调用无效）：

```cpp
#pragma nv_abi preserve_n_control(8)
__device__ int dev_func3();

__device__ int dev_func4();

__device__ void test() {
    int v1 = dev_func3();            // CORRECT, the pragma affects the direct call

    auto* dev_func_ptr = &dev_func4; // type: int (*)(void)
    #pragma nv_abi preserve_n_control(8)
    int v2 = dev_func_ptr();         // CORRECT, the pragma affects the indirect call

    int v3 = dev_func_ptr();         // WRONG, the pragma has no effect
}
```

注意：如果函数声明与其对应定义上的 `#pragma nv_abi` 参数不一致，则程序属于病式（Ill-formed）。

### 5.4.9.8. MMA 吞吐量编译指示（MMA Throughput Pragma）

`nv_mma_throughput` 编译指示用于启用专门针对矩阵乘加（Matrix Multiply–Accumulate, MMA）运算调优的编译器优化。它仅在入口函数作用域（即 `__global__` 函数上）有效，其优化效果可通过调用路径传播到该入口函数所调用的 `__device__` 函数中。

示例：

```cpp
#pragma nv_mma_throughput
__global__  void kernel(){
...
}
```

> **注意**：`nv_mma_throughput` 编译指示目前仍处于实验阶段，其启用的参数仅在有限的 NVIDIA 内部工作负载上做过调优，不保证对所有核函数都能带来性能提升。

## 5.4.10. 调试与诊断（Debugging and Diagnostics）

### 5.4.10.1. 断言（Assertion）

```cpp
#define assert(expression) /* unspecified */
```

当 `expression` 求值为 `0` 时，`assert()` 宏会中止核函数执行。若程序运行在调试器中，将触发断点，便于使用调试器检查设备当前状态；否则，在通过 `cudaDeviceSynchronize()`、`cudaStreamSynchronize()` 或 `cudaEventSynchronize()` 与主机同步后，每个满足 `expression == 0` 的线程都会向 `stderr` 输出一条诊断信息，格式如下：

```text
<filename>:<line number>:<function>:
block: [blockIdx.x,blockIdx.y,blockIdx.z],
thread: [threadIdx.x,threadIdx.y,threadIdx.z]
Assertion `<expression>` failed.
```

核函数执行会被中止并在主机程序中触发中断。`assert()` 失败会导致当前 CUDA 上下文损坏，后续任何 CUDA API 调用或核函数启动都将失败并返回 `cudaErrorAssert`。

若 `expression` 非零，核函数执行不受影响。

例如，源文件 `test.cu` 中的以下程序：

```cpp
#include <assert.h>

 __global__ void testAssert(void) {
     int is_one        = 1;
     int should_be_one = 0;

     // This will have no effect
     assert(is_one);

     // This will halt kernel execution
     assert(should_be_one);
 }

 int main(void) {
     testAssert<<<1,1>>>();
     cudaDeviceSynchronize();
     return 0;
 }
```

运行后将输出：

```text
test.cu:11: void testAssert(): block: [0,0,0], thread: [0,0,0] Assertion `should_be_one` failed.
```

断言仅用于调试目的；由于其可能影响性能，建议在生产代码中禁用。可以在包含 `assert.h` 或 `<cassert>` 之前定义预处理宏 `NDEBUG`，或使用编译器标志 `-DNDEBUG` 在编译期禁用断言。注意：断言表达式不应包含副作用，否则禁用断言会改变程序原有功能。

`assert()` 宏同时适用于 `__device__` 和 `__tile__` 代码。

### 5.4.10.2. 断点函数（Breakpoint Function）

任意设备线程均可通过调用 `__brkpt()` 函数暂停核函数执行：

```cpp
void __brkpt();
```

### 5.4.10.3. 诊断编译指示（Diagnostic Pragmas）

以下编译指示可用于管理特定诊断消息被触发时的严重级别：

```cpp
#pragma nv_diag_suppress
#pragma nv_diag_warning
#pragma nv_diag_error
#pragma nv_diag_default
#pragma nv_diag_once
```

使用语法如下：

```cpp
#pragma nv_diag_xxx <error_number1>, <error_number2> ...
```

受影响的诊断消息通过警告信息中显示的错误编号来指定。任意诊断消息都可以被升级为错误（Error），但只有警告（Warning）可以被抑制或在升级为错误后恢复原级别。`nv_diag_default` 将诊断消息的严重级别恢复至此前任何 pragma 生效之前的状态（即受命令行选项修饰后的默认级别）。以下示例抑制了 `foo()` 中的 `declared but never referenced` 警告：

```cpp
#pragma nv_diag_suppress 177 // "declared but never referenced"
void foo() {
    int i = 0;
}

#pragma nv_diag_default 177
void bar() {
    int i = 0;
}
```

以下编译指示可用于保存和恢复当前的诊断 pragma 状态栈：

```cpp
#pragma nv_diagnostic push
#pragma nv_diagnostic pop
```

示例：

```cpp
#pragma nv_diagnostic push
#pragma nv_diag_suppress 177 // "declared but never referenced"
void foo() {
    int i = 0;
}

#pragma nv_diagnostic pop
void bar() {
    int i = 0; // raise a warning
}
```

注意：这些编译指示仅作用于 `nvcc` CUDA 前端编译器，对主机编译器不生效。

当支持诊断编译指示时，`nvcc` 会定义宏 `__NVCC_DIAG_PRAGMA_SUPPORT__`。

## 5.4.11. Warp 矩阵函数（Warp Matrix Functions, WMMA）

C++ Warp 矩阵操作利用 Tensor Core 加速形如 $D = A \times B + C$ 的矩阵乘加运算。这些操作在计算能力 7.0 及以上的设备上支持混合精度浮点数据，并需要整个 Warp 内所有线程协同完成。此外，仅当条件表达式在整个 Warp 内求值完全一致时，才允许在条件分支中调用这些操作，否则代码执行极有可能发生死锁挂起。

### 5.4.11.1. 接口说明

以下所有函数与类型均定义在命名空间 `nvcuda::wmma` 中。亚字节（Sub-byte）操作属于预览（Preview）特性，其数据结构与 API 可能发生变更且不保证与未来版本兼容，定义于 `nvcuda::wmma::experimental` 命名空间。

```cpp
template<typename Use, int m, int n, int k, typename T, typename Layout=void> class fragment;

void load_matrix_sync(fragment<...> &a, const T* mptr, unsigned ldm);
void load_matrix_sync(fragment<...> &a, const T* mptr, unsigned ldm, layout_t layout);
void store_matrix_sync(T* mptr, const fragment<...> &a, unsigned ldm, layout_t layout);
void fill_fragment(fragment<...> &a, const T& v);
void mma_sync(fragment<...> &d, const fragment<...> &a, const fragment<...> &b, const fragment<...> &c, bool satf=false);
```

- **`fragment`**：一个重载模板类，用于保存分布在 Warp 内所有线程寄存器中的矩阵分片。矩阵元素到 `fragment` 内部存储的映射未作规范且可能在未来架构中发生变化。

  仅允许特定的模板参数组合。第一个模板参数 `Use` 指定该分片在矩阵运算中的角色，可取值为：
  - `matrix_a`：作为第一乘数矩阵 $A$；
  - `matrix_b`：作为第二乘数矩阵 $B$；
  - `accumulator`：作为源累加器 $C$ 或目标累加器 $D$。

  模板参数 `m`、`n` 和 `k` 描述参与乘加运算的 Warp 级矩阵瓦片（Tile）的形状：对于 `matrix_a` 维度为 $m \times k$，对于 `matrix_b` 维度为 $k \times n$，对于 `accumulator` 维度为 $m \times n$。数据类型 `T` 对于乘数可为 `double`、`float`、`__half`、`__nv_bfloat16`、`char` 或 `unsigned char`，对于累加器可为 `double`、`float`、`int` 或 `__half`（具体受支持的组合详见「5.4.11.6. 元素类型与矩阵尺寸」）。`matrix_a` 和 `matrix_b` 必须显式指定 `Layout` 参数：`row_major` 或 `col_major` 分别表示矩阵行内或列内元素在内存中连续排布。`accumulator` 的 `Layout` 参数应保持默认值 `void`，仅在加载或存储累加器时通过函数参数指定行列布局。

- **`load_matrix_sync`**：等待 Warp 内所有 Lane 到达 `load_matrix_sync` 后，从内存加载矩阵分片 `a`。`mptr` 必须是 256 位（32 字节）对齐的指针，指向内存中矩阵的首元素。`ldm` 表示相邻行（行主序）或相邻列（列主序）之间的元素跨度（Leading Dimension），对于 `__half` 类型必须是 `8` 的倍数，对于 `float` 类型必须是 `4` 的倍数（两种情况下均为 16 字节的倍数）。若分片角色为 `accumulator`，则必须显式指定 `layout` 参数为 `mem_row_major` 或 `mem_col_major`；若为 `matrix_a` 或 `matrix_b`，则布局自动从分片模板参数推断。Warp 内所有线程传入的 `mptr`、`ldm`、`layout` 及 `a` 的所有模板参数必须完全一致。该函数必须由 Warp 内全部线程共同调用，否则结果未定义。

- **`store_matrix_sync`**：等待 Warp 内所有 Lane 到达 `store_matrix_sync` 后，将矩阵分片 `a` 存储回内存。`mptr` 必须是 256 位对齐的指针，指向内存中目标矩阵的首元素；`ldm` 表示相邻行/列之间的元素跨度，对于 `__half` 必须是 `8` 的倍数，对于 `float` 必须是 `4` 的倍数（均为 16 字节的倍数）。必须将输出矩阵的布局指定为 `mem_row_major` 或 `mem_col_major`。Warp 内所有线程传入的 `mptr`、`ldm`、`layout` 及 `a` 的所有模板参数必须完全一致。

- **`fill_fragment`**：用常量值 `v` 填充矩阵分片。由于矩阵元素到每个线程分片的映射未作规定，通常由 Warp 内所有线程传入相同的 `v` 值调用该函数。

- **`mma_sync`**：等待 Warp 内所有 Lane 到达 `mma_sync` 后，执行 Warp 同步的矩阵乘加运算 $D = A \times B + C$（亦支持原地累加 $C = A \times B + C$）。Warp 内所有线程传入的 `satf` 及各分片模板参数必须完全一致，且分片 $A$、$B$、$C$、$D$ 的 `m`、`n`、`k` 参数必须匹配。该函数必须由 Warp 内全部线程调用，否则结果未定义。

当 `satf`（饱和至有限值，Saturate to Finite）模式设为 `true` 时，目标累加器满足以下附加数值特性：

- 若元素计算结果为 $+\infty$，对应累加器将存储 `+MAX_NORM`；
- 若元素计算结果为 $-\infty$，对应累加器将存储 `-MAX_NORM`；
- 若元素计算结果为 `NaN`，对应累加器将存储 `+0`。

由于矩阵元素在各线程 `fragment` 内部的布局映射未作规定，访问单个指定坐标的元素时必须先调用 `store_matrix_sync` 将矩阵写回共享内存或全局内存后再读取。但在特殊情形下——即 Warp 内所有线程都对分片中的全部元素统一施加相同的逐元素操作（Element-wise Operation）时，可以直接访问以下 `fragment` 类成员：

```cpp
enum fragment<Use, m, n, k, T, Layout>::num_elements;
T fragment<Use, m, n, k, T, Layout>::x[num_elements];
```

例如，以下代码将整个 `accumulator` 矩阵瓦片按系数 `0.5f` 缩放：

```cpp
wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag;
float alpha = 0.5f; // Same value for all threads in warp
/*...*/
for(int t=0; t<frag.num_elements; t++)
frag.x[t] *= alpha;
```

### 5.4.11.2. 替代浮点格式（Alternate Floating Point）

在计算能力 8.0 及以上的设备上，Tensor Core 支持以下替代浮点格式：

- **`__nv_bfloat16`**：一种替代 FP16 的 16 位浮点格式，具有与 FP32 相同的动态范围，但尾数精度较低（7 位）。可直接使用 `cuda_bf16.h` 中定义的 `__nv_bfloat16` 类型。使用 `__nv_bfloat16` 的矩阵分片必须搭配 `float` 类型的累加器，其支持的矩阵形状与操作同 `__half` 一致。
- **`tf32`**：Tensor Core 专用的特殊浮点格式，具有与 FP32 相同的动态范围和缩减精度（$\ge 10$ 位尾数），其内部布局由实现定义。要在 WMMA 操作中使用该格式，必须先将输入矩阵手动转换为 `tf32` 精度。

  为此，CUDA 提供了内建转换函数 `__float_to_tf32`：其输入和输出参数类型均为 `float`，但输出值在数值上已舍入为 `tf32` 精度。该精度仅限用于 Tensor Core；若与普通 `float` 运算混用，结果的精度与范围未定义。

  将输入矩阵（`matrix_a` 或 `matrix_b`）转换为 `tf32` 精度后，使用 `precision::tf32` 作为分片类型并将 `float*` 指针传入 `load_matrix_sync` 即可启用该硬件能力。源与目标累加器分片均须为 `float` 类型，唯一支持的矩阵尺寸为 `16x16x8`（`m-n-k`）。

  该分片的元素以 `float` 存储，因此从 `element_type<T>` 到 `storage_element_type<T>` 的映射为：

```cpp
precision::tf32 -> float
```

### 5.4.11.3. 双精度浮点（Double Precision）

计算能力 8.0 及以上的设备上的 Tensor Core 支持双精度浮点运算。使用时只需将 `fragment` 的数据类型指定为 `double`。`mma_sync` 运算默认采用 `.rn`（向最近偶数舍入，Round to Nearest Even）舍入修饰符执行。

### 5.4.11.4. 亚字节运算（Sub-byte Operations）

亚字节 WMMA 运算用于访问 Tensor Core 的低精度计算能力。它们属于预览特性，其数据结构与 API 可能在未来版本中变更而不保持兼容。相关接口位于 `nvcuda::wmma::experimental` 命名空间：

```cpp
namespace experimental {
    namespace precision {
        struct u4; // 4-bit unsigned
        struct s4; // 4-bit signed
        struct b1; // 1-bit
   }
    enum bmmaBitOp {
        bmmaBitOpXOR = 1, // compute_75 minimum
        bmmaBitOpAND = 2  // compute_80 minimum
    };
    enum bmmaAccumulateOp { bmmaAccumulateOpPOPC = 1 };
}
```

对于 4 位整数精度，API 保持不变，只需将 `experimental::precision::u4` 或 `experimental::precision::s4` 指定为分片数据类型。由于分片中的元素经过打包存储，因此 `num_storage_elements` 会小于该分片的 `num_elements`（`num_elements` 返回亚字节元素 `element_type<T>` 的个数）。单比特精度（`b1`）同理，从 `element_type<T>` 到 `storage_element_type<T>` 的打包映射关系如下：

```cpp
experimental::precision::u4 -> unsigned (8 elements in 1 storage element)
experimental::precision::s4 -> int (8 elements in 1 storage element)
experimental::precision::b1 -> unsigned (32 elements in 1 storage element)
T -> T  //all other types
```

亚字节分片允许的内存布局固定为：`matrix_a` 必须为 `row_major`，`matrix_b` 必须为 `col_major`。

在亚字节运算中，`load_matrix_sync` 的 `ldm` 参数对于 `experimental::precision::u4` 和 `experimental::precision::s4` 必须是 `32` 的倍数，对于 `experimental::precision::b1` 必须是 `128` 的倍数（两种情况下同样为 16 字节的倍数）。

> **注意**：以下 MMA 指令变体的支持已被弃用，并将在 `sm_90` 中移除：
> - `experimental::precision::u4`
> - `experimental::precision::s4`
> - 将 `bmmaBitOp` 设为 `bmmaBitOpXOR` 的 `experimental::precision::b1`

- **`bmma_sync`**：等待 Warp 内所有 Lane 执行到 `bmma_sync` 后，执行 Warp 同步的位矩阵乘加运算 $D = (A \text{ op } B) + C$，其中 `op` 由逻辑运算 `bmmaBitOp` 和紧随其后的累加运算 `bmmaAccumulateOp` 组成：
  - `bmmaBitOpXOR`：对 `matrix_a` 的 128 位行与 `matrix_b` 的 128 位列执行按位异或；
  - `bmmaBitOpAND`：对 `matrix_a` 的 128 位行与 `matrix_b` 的 128 位列执行按位与（需计算能力 8.0 及以上设备）。
  - 累加操作固定为 `bmmaAccumulateOpPOPC`（统计置位比特数，Population Count）。

### 5.4.11.5. 限制条件（Restrictions）

Tensor Core 所需的专用格式在不同主架构和次架构之间可能互不相同。此外，每个线程仅持有整个矩阵的一个分片（架构相关的不透明 ABI 数据结构），开发者不得对各矩阵元素如何映射到参与矩阵乘加的寄存器作任何假设。

由于分片布局与架构强相关，如果函数 A 与函数 B 分别针对两个链接兼容（Link-compatible）但分片布局不同的架构编译，随后链接到同一个设备可执行文件中，则在两者之间传递 `wmma::fragment` 是不安全的——分片大小与内部布局仅匹配其中一个架构，在另一侧调用 WMMA API 将导致计算错误甚至数据损坏。

`sm_70` 与 `sm_75` 即为一对链接兼容但分片布局不同的架构示例：

```cpp
fragA.cu: void foo() { wmma::fragment<...> mat_a; bar(&mat_a); }
fragB.cu: void bar(wmma::fragment<...> *mat_a) { // operate on mat_a }
```

```bash
// sm_70 fragment layout
$> nvcc -dc -arch=compute_70 -code=sm_70 fragA.cu -o fragA.o
// sm_75 fragment layout
$> nvcc -dc -arch=compute_75 -code=sm_75 fragB.cu -o fragB.o
// Linking the two together
$> nvcc -dlink -arch=sm_75 fragA.o fragB.o -o frag.o
```

此类未定义行为在编译期和运行时工具中都可能无法被检测到，因此必须格外小心地确保分片布局一致。这种链接隐患最常出现在链接旧版库时（该库针对不同但链接兼容的架构构建，且接口直接接收 WMMA `fragment` 参数）。

另外，在弱链接（例如 CUDA C++ `inline` 函数）场景下，链接器可能任选一份可用函数定义，从而在编译单元之间产生隐式分片传递。

为彻底避免此类问题，跨外部接口传递矩阵数据时应始终先通过 `wmma::store_matrix_sync(dst, ...)` 将分片写回内存，再以普通指针（如 `float *dst`）形式传递给 `bar()`。

注意：由于 `sm_70` 代码可以在 `sm_75` 上运行，将上述示例中的 `sm_75` 代码改为针对 `sm_70` 编译即可在 `sm_75` 上正确运行；但当与其它分离编译的 `sm_75` 二进制文件链接时，仍建议在应用中统一使用 `sm_75` 原生代码。

### 5.4.11.6. 元素类型与矩阵尺寸

Tensor Core 支持多种元素类型与矩阵尺寸组合。下表列出了受支持的 `matrix_a`、`matrix_b` 与 `accumulator` 组合：

| Matrix A | Matrix B | Accumulator | 矩阵尺寸（m-n-k） |
| --- | --- | --- | --- |
| `__half` | `__half` | `float` | 16x16x16 |
| `__half` | `__half` | `float` | 32x8x16 |
| `__half` | `__half` | `float` | 8x32x16 |
| `__half` | `__half` | `__half` | 16x16x16 |
| `__half` | `__half` | `__half` | 32x8x16 |
| `__half` | `__half` | `__half` | 8x32x16 |
| `unsigned char` | `unsigned char` | `int` | 16x16x16 |
| `unsigned char` | `unsigned char` | `int` | 32x8x16 |
| `unsigned char` | `unsigned char` | `int` | 8x32x16 |
| `signed char` | `signed char` | `int` | 16x16x16 |
| `signed char` | `signed char` | `int` | 32x8x16 |
| `signed char` | `signed char` | `int` | 8x32x16 |

替代浮点格式支持：

| Matrix A | Matrix B | Accumulator | 矩阵尺寸（m-n-k） |
| --- | --- | --- | --- |
| `__nv_bfloat16` | `__nv_bfloat16` | `float` | 16x16x16 |
| `__nv_bfloat16` | `__nv_bfloat16` | `float` | 32x8x16 |
| `__nv_bfloat16` | `__nv_bfloat16` | `float` | 8x32x16 |
| `precision::tf32` | `precision::tf32` | `float` | 16x16x8 |

双精度浮点支持：

| Matrix A | Matrix B | Accumulator | 矩阵尺寸（m-n-k） |
| --- | --- | --- | --- |
| `double` | `double` | `double` | 8x8x4 |

亚字节运算实验性支持：

| Matrix A | Matrix B | Accumulator | 矩阵尺寸（m-n-k） |
| --- | --- | --- | --- |
| `precision::u4` | `precision::u4` | `int` | 8x8x32 |
| `precision::s4` | `precision::s4` | `int` | 8x8x32 |
| `precision::b1` | `precision::b1` | `int` | 8x8x128 |

### 5.4.11.7. 示例

以下代码演示了在单个 Warp 内使用 WMMA 执行 $16 \times 16 \times 16$ 矩阵乘法：

```cpp
#include <mma.h>
using namespace nvcuda;

__global__ void wmma_ker(half *a, half *b, float *c) {
   // Declare the fragments
   wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a_frag;
   wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
   wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

   // Initialize the output to zero
   wmma::fill_fragment(c_frag, 0.0f);

   // Load the inputs
   wmma::load_matrix_sync(a_frag, a, 16);
   wmma::load_matrix_sync(b_frag, b, 16);

   // Perform the matrix multiplication
   wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

   // Store the output
   wmma::store_matrix_sync(c, c_frag, 16, wmma::mem_row_major);
}
```
