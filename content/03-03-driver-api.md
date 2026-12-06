本节系统介绍位于 CUDA Runtime 之下的底层接口——**CUDA Driver API**，阐述其句柄式（Handle-Based）命令模型、核心对象体系（`CUdevice`、`CUcontext`、`CUmodule`、`CUfunction` 等）、显式上下文与模块生命周期管理、核函数参数对齐与启动机制，以及 Driver API 与 Runtime API 之间的双向互操作规则。

本指南前序章节主要介绍了 CUDA Runtime。正如前文「CUDA Runtime API 与 CUDA Driver API」所述，CUDA Runtime 本身构建在更底层的 **CUDA Driver API** 之上。本节将重点说明 CUDA Runtime API 与 Driver API 之间的核心差异，以及如何在同一应用程序中混合使用两者。绝大多数应用程序无需直接调用 CUDA Driver API 即可发挥满额性能；然而，部分全新接口通常会先于 Runtime API 在 Driver API 中推出，且某些高级底层接口（例如**虚拟内存管理**，Virtual Memory Management，VMM）仅通过 Driver API 对外暴露。

Driver API 实现在设备驱动程序安装时部署至系统的 `cuda` 动态链接库中（Windows 平台为 `cuda.dll`，Linux 平台为 `libcuda.so` / `cuda.so`）。其所有入口函数名均以 `cu` 作为前缀。

Driver API 是一种**基于句柄的命令式 API**（Handle-Based, Imperative API）：绝大多数底层对象都通过不透明句柄（Opaque Handle）进行引用，开发者将句柄传入相应 API 函数以操纵这些对象。

表 6 汇总了 Driver API 中提供的核心对象及其句柄类型。

| 对象（Object） | 句柄类型（Handle） | 说明（Description） |
| --- | --- | --- |
| 设备（Device） | `CUdevice` | 支持 CUDA 的计算设备 |
| 上下文（Context） | `CUcontext` | 大致等价于 CPU 上的进程（Process） |
| 模块（Module） | `CUmodule` | 大致等价于动态链接库（Dynamic Library） |
| 函数（Function） | `CUfunction` | 设备端核函数（Kernel） |
| 堆内存（Heap memory） | `CUdeviceptr` | 指向设备内存的指针（整数形式表示的设备虚拟地址） |
| CUDA 数组（CUDA array） | `CUarray` | 设备端一维或二维数据的不透明容器，可通过纹理（Texture）或表面（Surface）引用进行读取 |
| 纹理对象（Texture object） | `CUtexref` | 描述如何解释纹理内存数据的对象 |
| 表面引用（Surface reference） | `CUsurfref` | 描述如何读写 CUDA 数组的对象 |
| 流（Stream） | `CUstream` | 描述 CUDA 执行流的对象 |
| 事件（Event） | `CUevent` | 描述 CUDA 事件的对象 |

*表 6：CUDA Driver API 核心对象与句柄一览*

在调用 Driver API 中的任何函数之前，必须先调用 `cuInit()` 对驱动接口进行初始化。随后，必须创建一个绑定到特定设备的 CUDA 上下文（Context），并将其设为当前主机线程的活动上下文（详见 3.3.1 节）。

在 CUDA 上下文内部，主机端代码必须将核函数作为 PTX 或二进制对象（cubin）显式加载（详见 3.3.2 节）。因此，使用 C++ 编写的核函数需要单独编译为 **PTX** 或二进制对象，再通过 3.3.3 节所述的启动入口函数发起核函数执行。

任何希望在未来新型号 GPU 架构上运行的应用程序都必须加载 **PTX** 而非设备原生二进制代码。这是因为二进制代码（cubin）与特定硬件架构强绑定，无法兼容未来架构；而 **PTX** 代码会在加载时由设备驱动程序即时编译（JIT Compile）为目标硬件的原生二进制指令。

以下代码展示了使用 Driver API 重写的「Kernels」示例（向量加法）的主机端代码：

```cpp
int main()
{
    int N = ...;
    size_t size = N * sizeof(float);

    // Allocate input vectors h_A and h_B in host memory
    float* h_A = (float*)malloc(size);
    float* h_B = (float*)malloc(size);

    // Initialize input vectors
    ...

    // Initialize
    cuInit(0);

    // Get number of devices supporting CUDA
    int deviceCount = 0;
    cuDeviceGetCount(&deviceCount);
    if (deviceCount == 0) {
        printf("There is no device supporting CUDA.\n");
        exit (0);
    }

    // Get handle for device 0
    CUdevice cuDevice;
    cuDeviceGet(&cuDevice, 0);

    // Create context
    CUcontext cuContext;
    cuCtxCreate(&cuContext, 0, cuDevice);

    // Create module from binary file
    CUmodule cuModule;
    cuModuleLoad(&cuModule, "VecAdd.ptx");

    // Allocate vectors in device memory
    CUdeviceptr d_A;
    cuMemAlloc(&d_A, size);
    CUdeviceptr d_B;
    cuMemAlloc(&d_B, size);
    CUdeviceptr d_C;
    cuMemAlloc(&d_C, size);

    // Copy vectors from host memory to device memory
    cuMemcpyHtoD(d_A, h_A, size);
    cuMemcpyHtoD(d_B, h_B, size);

    // Get function handle from module
    CUfunction vecAdd;
    cuModuleGetFunction(&vecAdd, cuModule, "VecAdd");

    // Invoke kernel
    int threadsPerBlock = 256;
    int blocksPerGrid =
            (N + threadsPerBlock - 1) / threadsPerBlock;
    void* args[] = { &d_A, &d_B, &d_C, &N };
    cuLaunchKernel(vecAdd,
                   blocksPerGrid, 1, 1, threadsPerBlock, 1, 1,
                   0, 0, args, 0);

    ...
}
```

完整源代码可在 CUDA 示例集的 `vectorAddDrv` 工程中查阅。

## 3.3.1 上下文（Context）

CUDA **上下文**（Context）在概念上类比于操作系统中的 CPU 进程。通过 Driver API 创建的所有资源与执行的所有操作均封装在一个 CUDA 上下文之内；当上下文被销毁时，系统会自动清理其关联的全部资源。除了模块（Module）、纹理引用或表面引用等对象之外，每个上下文还拥有彼此独立的虚拟地址空间（Address Space）。因此，来自不同上下文的 `CUdeviceptr` 值即使数值相同，也指向不同的物理显存位置。

任意时刻，单个主机线程只能拥有**一个**处于当前活动状态（Current）的设备上下文。使用 `cuCtxCreate()` 创建上下文时，该上下文会自动成为调用方主机线程的当前上下文。对于需要在上下文中执行的 CUDA 函数（即除设备枚举与上下文管理之外的大多数函数），若调用线程当前未绑定有效上下文，则会返回 `CUDA_ERROR_INVALID_CONTEXT`。

每个主机线程内部都维护着一个**当前上下文栈**（Stack of Current Contexts）：

- `cuCtxCreate()` 会将新创建的上下文压入当前线程的上下文栈顶；
- 调用 `cuCtxPopCurrent()` 可将栈顶上下文从当前主机线程中弹出并解除绑定。此时该上下文进入**浮动状态**（Floating），随后可被压入任意主机线程作为其当前上下文；同时，`cuCtxPopCurrent()` 会自动恢复栈中先前的上下文（如果存在）。

此外，系统还为每个上下文维护一个**引用计数**（Usage Count）：

- `cuCtxCreate()` 创建上下文时，其初始引用计数为 1；
- `cuCtxAttach()` 将引用计数加 1，`cuCtxDetach()` 将引用计数减 1；
- 当调用 `cuCtxDetach()` 使引用计数降至 0，或显式调用 `cuCtxDestroy()` 时，该上下文即被销毁。

Driver API 与 CUDA Runtime 之间支持互操作：开发者可以通过 `cuDevicePrimaryCtxRetain()` 从 Driver API 访问由 Runtime 管理的**主上下文**（Primary Context，参见「Runtime Initialization」章节）。

引用计数机制为多个第三方库在同一上下文中协同工作提供了便利。例如，若有三个独立库被加载并共用同一个上下文，每个库在接管时可调用 `cuCtxAttach()` 递增引用计数，并在使用完毕后调用 `cuCtxDetach()` 递减引用计数。对于大多数库而言，惯例是由上层应用程序在加载或初始化该库之前先创建好上下文——这样应用程序即可按自身策略配置上下文，而库只需在传入的现有上下文中直接执行操作。反之，如果某个库希望创建完全私有的上下文（对调用该库的客户端透明，且不影响客户端自身可能已创建或未创建的上下文），则应使用 `cuCtxPushCurrent()` 与 `cuCtxPopCurrent()` 对上下文栈进行现场保护与恢复，如图 23 所示。

![图 23：库的上下文管理机制（Library Context Management）——上方为库初始化阶段（cuCtxCreate 创建私有上下文、完成初始化后立即调用 cuCtxPopCurrent 弹出恢复调用方上下文）；下方为常规库函数调用阶段（入口处 cuCtxPushCurrent 压入私有上下文、执行设备操作、返回前 cuCtxPopCurrent 弹出恢复）](/assets/images/library-context-management.png)

## 3.3.2 模块（Module）

**模块**（Module）是由 `nvcc` 输出的、可动态加载的设备端代码与数据包（参见「Compilation with NVCC」章节），其角色类似于 Windows 下的 DLL 动态链接库。所有符号名称——包括设备函数、全局变量以及纹理或表面引用——均在**模块作用域**（Module Scope）内进行维护，从而允许不同第三方独立编写的模块在同一个 CUDA 上下文中安全共存与互操作，避免符号命名冲突。

以下示例代码演示了加载模块并获取指定核函数句柄的基本流程：

```cpp
CUmodule cuModule;
cuModuleLoad(&cuModule, "myModule.ptx");
CUfunction myKernel;
cuModuleGetFunction(&myKernel, cuModule, "MyKernel");
```

以下示例代码演示了从内存中的 PTX 代码即时编译并加载新模块，同时捕获并解析编译错误日志：

```cpp
#define BUFFER_SIZE 8192
CUmodule cuModule;
CUjit_option options[3];
void* values[3];
char* PTXCode = "some PTX code";
char error_log[BUFFER_SIZE];
int err;
options[0] = CU_JIT_ERROR_LOG_BUFFER;
values[0]  = (void*)error_log;
options[1] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
values[1]  = (void*)BUFFER_SIZE;
options[2] = CU_JIT_TARGET_FROM_CUCONTEXT;
values[2]  = 0;
err = cuModuleLoadDataEx(&cuModule, PTXCode, 3, options, values);
if (err != CUDA_SUCCESS)
    printf("Link error:\n%s\n", error_log);
```

以下示例代码演示了使用驱动链接器（`CUlinkState`）将多段 PTX 代码进行即时编译、链接并加载为一个新模块，同时收集耗时统计、信息日志与错误日志：

```cpp
#define BUFFER_SIZE 8192
CUmodule cuModule;
CUjit_option options[6];
void* values[6];
float walltime;
char error_log[BUFFER_SIZE], info_log[BUFFER_SIZE];
char* PTXCode0 = "some PTX code";
char* PTXCode1 = "some other PTX code";
CUlinkState linkState;
int err;
void* cubin;
size_t cubinSize;
options[0] = CU_JIT_WALL_TIME;
values[0] = (void*)&walltime;
options[1] = CU_JIT_INFO_LOG_BUFFER;
values[1] = (void*)info_log;
options[2] = CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES;
values[2] = (void*)BUFFER_SIZE;
options[3] = CU_JIT_ERROR_LOG_BUFFER;
values[3] = (void*)error_log;
options[4] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
values[4] = (void*)BUFFER_SIZE;
options[5] = CU_JIT_LOG_VERBOSE;
values[5] = (void*)1;
cuLinkCreate(6, options, values, &linkState);
err = cuLinkAddData(linkState, CU_JIT_INPUT_PTX,
                    (void*)PTXCode0, strlen(PTXCode0) + 1, 0, 0, 0, 0);
if (err != CUDA_SUCCESS)
    printf("Link error:\n%s\n", error_log);
err = cuLinkAddData(linkState, CU_JIT_INPUT_PTX,
                    (void*)PTXCode1, strlen(PTXCode1) + 1, 0, 0, 0, 0);
if (err != CUDA_SUCCESS)
    printf("Link error:\n%s\n", error_log);
cuLinkComplete(linkState, &cubin, &cubinSize);
printf("Link completed in %fms. Linker Output:\n%s\n", walltime, info_log);
cuModuleLoadData(cuModule, cubin);
cuLinkDestroy(linkState);
```

此外，还可以利用多线程来加速模块链接与加载过程中的部分阶段（包括加载预编译好的 cubin 二进制文件）。以下示例代码通过设置 `CU_JIT_BINARY_LOADER_THREAD_COUNT` 选项实现多线程并行加载：

```cpp
#define BUFFER_SIZE 8192
CUmodule cuModule;
CUjit_option options[3];
void* values[3];
char* cubinCode = "some cubin code";
char error_log[BUFFER_SIZE];
int err;
options[0] = CU_JIT_ERROR_LOG_BUFFER;
values[0]  = (void*)error_log;
options[1] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
values[1]  = (void*)BUFFER_SIZE;
options[2] = CU_JIT_BINARY_LOADER_THREAD_COUNT;
values[2]  = 0; // Use as many threads as CPUs on the machine
err = cuModuleLoadDataEx(&cuModule, cubinCode, 3, options, values);
if (err != CUDA_SUCCESS)
    printf("Link error:\n%s\n", error_log);
```

完整源代码可在 CUDA 示例集的 `ptxjit` 工程中查阅。

<div class="callout" markdown="1">
**补充说明（CUDA 12+ 现代 Driver API：`CUlibrary` 与上下文无关加载）**：传统的 `CUmodule` 强绑定于加载时所在的当前 `CUcontext`，在多 GPU 或多上下文（含 Green Contexts）场景下需要反复加载。自 CUDA 12.0 起，Driver API 引入了**上下文无关库对象** `CUlibrary`（配套接口如 `cuLibraryLoadData()`、`cuLibraryLoadFromFile()`、`cuLibraryGetKernel()` 与 `CUkernel` 句柄）。`CUlibrary` 在整个进程生命周期内只需加载一次，其导出的 `CUkernel` 可跨多个上下文与多张 GPU 直接启动（或通过 `cuKernelGetFunction()` 转换为特定上下文的 `CUfunction`），是现代大规模推理框架与多卡运行时的首选加载模型。
</div>

## 3.3.3 核函数执行（Kernel Execution）

`cuLaunchKernel()` 用于按照指定的执行配置（网格维度、线程块维度、动态共享内存字节数与执行流）启动一个核函数。

向核函数传递参数有两种方式：

1. **指针数组方式**（`cuLaunchKernel()` 的倒数第二个参数 `kernelParams`）：传入一个 `void*` 指针数组，其中第 $n$ 个指针对应核函数的第 $n$ 个形参，指向主机内存中存放该实参数值的区域，驱动启动时会从该地址拷贝参数内容。
2. **扩展选项缓冲区方式**（`cuLaunchKernel()` 的最后一个参数 `extra`）：通过 `CU_LAUNCH_PARAM_BUFFER_POINTER` 选项将全部参数打包为一段连续的单一内存缓冲区传入。使用此方式时，缓冲区内各参数之间的偏移量必须严格满足设备端代码对各参数类型的**内存对齐要求**（Alignment Requirement）。

设备端代码中内置向量类型（Built-in Vector Types）的对齐要求列于表 49（参见附录「C/C++ 语言扩展」）。对于其他所有基本类型，设备端对齐要求通常与主机端一致，因此可以直接使用 `__alignof()` 获取。唯一的例外是：当主机端编译器将 `double` 与 `long long`（以及 64 位系统上的 `long`）按单字边界（4 字节）而非双字边界（8 字节）对齐时（例如使用 `gcc` 编译选项 `-mno-align-double`），必须特别注意——因为在设备端代码中，这些类型**始终**按双字边界（8 字节）对齐。

`CUdeviceptr` 虽然在 C/C++ 类型定义中是一个整数，但它在语义上代表指针，因此其对齐要求为 `__alignof(void*)`。

以下示例代码定义了 `ALIGN_UP()` 宏以按对齐要求向上调整每个参数的偏移量，并定义了 `ADD_TO_PARAM_BUFFER()` 宏将各个参数依次写入缓冲区，最终通过 `CU_LAUNCH_PARAM_BUFFER_POINTER` 扩展选项传递给 `cuLaunchKernel()`：

```cpp
#define ALIGN_UP(offset, alignment) \
      (offset) = ((offset) + (alignment) - 1) & ~((alignment) - 1)

char paramBuffer[1024];
size_t paramBufferSize = 0;

#define ADD_TO_PARAM_BUFFER(value, alignment)                   \
    do {                                                        \
        paramBufferSize = ALIGN_UP(paramBufferSize, alignment); \
        memcpy(paramBuffer + paramBufferSize,                   \
               &(value), sizeof(value));                        \
        paramBufferSize += sizeof(value);                       \
    } while (0)

int i;
ADD_TO_PARAM_BUFFER(i, __alignof(i));
float4 f4;
ADD_TO_PARAM_BUFFER(f4, 16); // float4's alignment is 16
char c;
ADD_TO_PARAM_BUFFER(c, __alignof(c));
float f;
ADD_TO_PARAM_BUFFER(f, __alignof(f));
CUdeviceptr devPtr;
ADD_TO_PARAM_BUFFER(devPtr, __alignof(devPtr));
float2 f2;
ADD_TO_PARAM_BUFFER(f2, 8); // float2's alignment is 8

void* extra[] = {
    CU_LAUNCH_PARAM_BUFFER_POINTER, paramBuffer,
    CU_LAUNCH_PARAM_BUFFER_SIZE,    &paramBufferSize,
    CU_LAUNCH_PARAM_END
};
cuLaunchKernel(cuFunction,
               blockWidth, blockHeight, blockDepth,
               gridWidth, gridHeight, gridDepth,
               0, 0, 0, extra);
```

结构体的对齐要求等于其所有成员字段对齐要求的最大值。因此，包含内置向量类型、`CUdeviceptr` 或主机端未按 8 字节对齐的 `double`/`long long` 的结构体，在设备端与主机端的对齐要求可能并不相同，其内部字节填充（Padding）布局也可能存在差异。例如，下面定义的结构体在主机端代码中可能完全不包含填充字节，但在设备端代码中，由于成员 `f4` 要求 16 字节对齐，编译器会在成员 `f` 之后插入 **12 字节的填充**：

```cpp
typedef struct {
    float  f;
    float4 f4;
} myStruct;
```

<div class="callout" markdown="1">
**补充说明（扩展启动接口 `cuLaunchKernelEx`）**：在现代 CUDA 架构（Hopper / Blackwell 及以上）中，当核函数启动需要附带**线程块簇维度**（Thread Block Cluster Dimension）、**程序化依赖启动**（Programmatic Dependent Launch，PDL）、**内存同步域**（Memory Synchronization Domain）或协作启动等扩展属性时，应使用 `cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f, void **kernelParams, void **extra)`。该接口通过 `CUlaunchConfig` 结构体及其 `CUlaunchAttribute` 属性数组，以可扩展、ABI 稳定的方式统一表达基础执行配置与所有新硬件启动特性。
</div>

## 3.3.4 Runtime API 与 Driver API 的互操作性（Interoperability between Runtime and Driver APIs）

同一个应用程序可以自由混用 CUDA Runtime API 代码与 CUDA Driver API 代码。

- **Driver 优先初始化**：如果应用程序先通过 Driver API 创建了上下文并将其设为当前上下文，则后续的 Runtime API 调用将直接复用该上下文，而不会重新创建新的上下文。
- **Runtime 优先初始化**：如果 CUDA Runtime 已经完成初始化，则可以调用 `cuCtxGetCurrent()` 获取 Runtime 在初始化阶段创建的上下文，随后即可直接在 Driver API 调用中使用该上下文。

由 Runtime 隐式创建的上下文称为**主上下文**（Primary Context，参见「Runtime Initialization」章节）。在 Driver API 中，可以通过主上下文管理系列函数（Primary Context Management，如 `cuDevicePrimaryCtxRetain()`、`cuDevicePrimaryCtxRelease()`、`cuDevicePrimaryCtxSetFlags()` 等）对其进行显式管理。

设备内存可以由任意一套 API 分配并由另一套 API 释放，且 `CUdeviceptr` 与常规 C/C++ 设备指针之间可以直接进行强制类型转换：

```cpp
CUdeviceptr devPtr;
float* d_data;

// Allocation using driver API
cuMemAlloc(&devPtr, size);
d_data = (float*)devPtr;

// Allocation using runtime API
cudaMalloc(&d_data, size);
devPtr = (CUdeviceptr)d_data;
```

尤为重要的是，这种无缝互操作性意味着：使用 Driver API 编写的应用程序可以直接调用基于 Runtime API 实现的高性能加速库（例如 **cuFFT**、**cuBLAS** 等）。

此外，参考手册中「设备管理（Device Management）」与「版本管理（Version Management）」两节所涵盖的全部函数在两套 API 之间均可互换使用。
