计算设备的常规技术规格与功能特性取决于其**计算能力（Compute Capability）**（参见*计算能力*与*流多处理器版本*相关章节）。

表 32、表 33 与表 34 列出了当前受支持的各个计算能力版本所对应的功能特性与技术规格。

所有 NVIDIA GPU 架构均采用**小端序（little-endian）**字节表示。

## 5.1.1. 获取 GPU 计算能力

NVIDIA 官方的 CUDA GPU Compute Capability 页面提供了从各款 NVIDIA GPU 型号到其对应计算能力的完整映射表。

此外，也可以使用随 NVIDIA 驱动一同提供的 `nvidia-smi` 工具查询 GPU 的计算能力。例如，以下命令将输出系统中可用 GPU 的名称及对应的计算能力：

```bash
nvidia-smi --query-gpu=name,compute_cap
```

在运行时，可以通过 CUDA C++ 标准库（`libcu++`）、CUDA Runtime API `cudaDeviceGetAttribute()`、CUDA Driver API `cuDeviceGetAttribute()` 或 NVML API `nvmlDeviceGetCudaComputeCapability()` 获取计算能力：

**CUDA C++ 标准库（`libcu++`）**

```cpp
#include <cuda/devices>

int computeCapabilityMajor = cuda::device_attributes::compute_capability_major(device_id);
int computeCapabilityMinor = cuda::device_attributes::compute_capability_minor(device_id);

// single driver call
cuda::compute_capability computeCapability = cuda::device_attributes::compute_capability(device_id);
computeCapabilityMajor                     = computeCapability.major_cap();
computeCapabilityMinor                     = computeCapability.minor_cap();
```

**CUDA Runtime API**

```cpp
#include <cuda_runtime_api.h>

int computeCapabilityMajor, computeCapabilityMinor;
cudaDeviceGetAttribute(&computeCapabilityMajor, cudaDevAttrComputeCapabilityMajor, device_id);
cudaDeviceGetAttribute(&computeCapabilityMinor, cudaDevAttrComputeCapabilityMinor, device_id);
```

**CUDA Driver API**

```cpp
#include <cuda.h>

int computeCapabilityMajor, computeCapabilityMinor;
cuDeviceGetAttribute(&computeCapabilityMajor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_id);
cuDeviceGetAttribute(&computeCapabilityMinor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_id);
```

**NVML**

```cpp
#include <nvml.h> // requires linking with -lnvidia-ml

int computeCapabilityMajor, computeCapabilityMinor;
nvmlDeviceGetCudaComputeCapability(nvmlDevice, &computeCapabilityMajor, &computeCapabilityMinor);
```

## 5.1.2. 功能特性可用性

某一代计算架构引入的大多数计算特性均旨在向后续所有架构延续可用。在表 32 中，这一延续性通过在特性引入之后的各代计算能力列中标注“是（Yes）”来体现。

### 5.1.2.1. 架构专属特性（Architecture-Specific Features）

自计算能力 9.0 的设备起，某一代架构引入的专用计算特性可能不再保证在所有后续计算能力上均可用。这类特性被称为**架构专属（architecture-specific）**特性，主要面向特定专用计算（例如 Tensor Core 运算）的加速——这些操作并非针对所有类别的计算能力设计，或在未来世代中可能发生重大架构变更。要启用架构专属特性，代码必须使用架构专属编译目标进行编译（参见第 5.1.2.3 节“特性集编译目标”）。使用架构专属编译目标编译生成的代码，**仅能**在其编译所针对的精确计算能力设备上运行。

### 5.1.2.2. 家族专属特性（Family-Specific Features）

自计算能力 10.0 的设备起，部分架构专属特性会在多个不同计算能力的设备之间共享。包含这些共同特性的设备同属一个**家族（family）**，这些特性也被称为**家族专属（family-specific）**特性。家族专属特性保证在同一家族的所有设备上均可用。启用家族专属特性需要使用家族专属编译目标（参见第 5.1.2.3 节）。针对家族专属目标编译的代码，**仅能**在属于该家族成员的 GPU 上运行。

### 5.1.2.3. 特性集编译目标（Feature Set Compiler Targets）

编译器可以面向以下三类计算特性集进行编译：

- **基线特性集（Baseline Feature Set）**：占主体地位的计算特性集合，在引入时即旨在向所有后续计算架构延续可用。这些特性及其可用性汇总于表 32。
- **架构专属特性集（Architecture-Specific Feature Set）**：规模较小且高度专用的一组特性（即架构专属特性），用于加速特定专用计算，不保证在后续计算架构上继续可用，或可能在后续世代中发生显著变化。这些特性汇总于各自的“Compute Capability #.#”子节中。架构专属特性集是家族专属特性集的**超集**。架构专属编译目标自计算能力 9.0 设备起引入，通过在编译目标中添加 **`a`** 后缀来选择，例如指定 `compute_100a` 或 `compute_120a` 作为计算目标。
- **家族专属特性集（Family-Specific Feature Set）**：在多个不同计算能力的 GPU 之间共享的一部分架构专属特性，汇总于各自的“Compute Capability #.#”子节中。除少数例外情况外，具有相同主版本号（major compute capability）的较新世代设备同属一个家族。表 31 给出了家族专属目标与各设备计算能力的兼容性（包含例外情形）。家族专属特性集是基线特性集的**超集**。家族专属编译目标自计算能力 10.0 设备起引入，通过在编译目标中添加 **`f`** 后缀来选择，例如指定 `compute_100f` 或 `compute_120f` 作为计算目标。

从计算能力 9.0 开始，所有设备都拥有一组架构专属特性。若要在某款特定 GPU 上使用其完整的架构专属特性集，必须使用带 **`a`** 后缀的架构专属编译目标。此外，从计算能力 10.0 开始，存在多组同时出现在不同次版本号（minor compute capability）设备中的特性。这些指令集合被称为家族专属特性，共享这些特性的设备即归属同一家族。家族专属特性是该 GPU 家族全部成员共同拥有的架构专属特性子集；带 **`f`** 后缀的家族专属编译目标允许编译器生成使用该公共子集的代码。

例如：

- `compute_100` 编译目标**不允许**使用架构专属特性。该目标与所有计算能力 10.0 及更高版本的设备兼容。
- `compute_100f` **家族专属**编译目标允许使用跨该 GPU 家族共享的架构专属特性子集。该目标仅与同属该 GPU 家族的设备兼容。在此示例中，它与计算能力 **10.0、10.3 和 10.7** 的设备兼容。家族专属目标 `compute_100f` 可用的特性集合是基线目标 `compute_100` 可用特性集合的超集。
- `compute_100a` **架构专属**编译目标允许使用计算能力 10.0 设备的完整架构专属特性集。该目标**仅**与计算能力 **10.0** 的设备兼容，不兼容任何其他计算能力。`compute_100a` 目标可用的特性集合构成 `compute_100f` 目标可用特性集合的超集。

**表 31：家族专属编译目标兼容性（Family-Specific Compatibility）**

| 编译目标（Compilation Target） | 兼容的计算能力（Compatible with Compute Capability） |
| :--- | :--- |
| `compute_100f` | 10.0、10.3、10.7 |
| `compute_103f` | 10.3、10.7 |
| `compute_107f` | 10.7 [1] |
| `compute_110f` | 11.0 [1] |
| `compute_120f` | 12.0、12.1 |
| `compute_121f` | 12.1 [1] |

> **[1]** 某些家族在创建之初仅包含单一成员，未来可能会扩展以纳入更多设备。

## 5.1.3. 功能特性与技术规格

**表 32：各计算能力的功能特性支持矩阵（Feature Support per Compute Capability）**

*(未列出的特性在所有计算能力上均受支持)*

| 功能特性（Feature Support） | 7.x | 8.x | 9.0 | 10.x | 11.0 | 12.x |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 共享内存与全局内存上的 128 位整数原子操作（Atomic Functions） | 否 | 否 | 是 | 是 | 是 | 是 |
| 全局内存上针对 `float2` 与 `float4` 浮点向量的原子加（`atomicAdd()`） | 否 | 否 | 是 | 是 | 是 | 是 |
| Warp 归约函数（Warp Reduce Functions） | 否 | 是 | 是 | 是 | 是 | 是 |
| Bfloat16 精度浮点运算 | 否 | 是 | 是 | 是 | 是 | 是 |
| 128 位精度浮点运算 | 否 | 否 | 否 | 是 | 是 | 是 |
| 硬件加速 `memcpy_async`（Pipelines） | 否 | 是 | 是 | 是 | 是 | 是 |
| 硬件加速分离式 Arrive/Wait 屏障（Asynchronous Barriers） | 否 | 是 | 是 | 是 | 是 | 是 |
| L2 缓存驻留管理（L2 Cache Control） | 否 | 是 | 是 | 是 | 是 | 是 |
| 加速动态规划的 DPX 指令（Dynamic Programming eXtension Instructions） | 多指令模拟 | 多指令模拟 | 原生硬件 | 原生硬件 | 多指令模拟 | 多指令模拟 |
| 分布式共享内存（Distributed Shared Memory） | 否 | 否 | 是 | 是 | 是 | 是 |
| 线程块簇（Thread Block Clusters） | 否 | 否 | 是 | 是 | 是 | 是 |
| 张量内存加速器（Tensor Memory Accelerator，TMA）单元 | 否 | 否 | 是 | 是 | 是 | 是 |
| 批量异步拷贝的 TMA 数据有效性报告（TMA Data Validity Reporting）[2] | 否 | 否 | 否 | 仅 10.7 | 否 | 否 |

> **[2]** 需要使用 `compute_107f` 或 `compute_107a` 编译目标（参见第 5.1.2.2 节）。面向家族专属目标 `compute_107f` 编译的代码可在计算能力 10.7 及同一家族的后续成员设备上运行；面向架构专属目标 `compute_107a` 编译的代码仅可在计算能力 10.7 设备上运行。

请注意，下述各表中使用的单位 `KB` 与 `K` 分别对应 1024 字节（即 KiB）与 1024。

**表 33：各计算能力的设备与流多处理器（SM）规格（Device and SM Information per Compute Capability）**

| 技术规格 | 7.5 | 8.0 | 8.6 | 8.7 | 8.9 | 9.0 | 10.0 | 10.3 | 10.7 | 11.0 | 12.x |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 与 FP64 吞吐量之比 [3] | 32:1 | 2:1 | 64:1 | 64:1 | 64:1 | 2:1 | 2:1 | 64:1 | 4:1 | 64:1 | 64:1 |
| 每设备最大常驻 Grid 数量（并发核函数执行） | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 |
| Grid 最大维度 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| Grid 的 $x$ 维最大尺寸 | $2^{31}-1$ | $2^{31}-1$ | $2^{31}-1$ | $2^{31}-1$ | $2^{31}-1$ | $2^{31}-1$ | $2^{31}-1$ | $2^{31}-1$ | $2^{31}-1$ | $2^{31}-1$ | $2^{31}-1$ |
| Grid 的 $y$ 维或 $z$ 维最大尺寸 | 65535 | 65535 | 65535 | 65535 | 65535 | 65535 | 65535 | 65535 | 65535 | 65535 | 65535 |
| Thread Block 最大维度 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| Thread Block 的 $x$ 维或 $y$ 维最大尺寸 | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 |
| Thread Block 的 $z$ 维最大尺寸 | 64 | 64 | 64 | 64 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |
| 每 Thread Block 最大线程数 | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 |
| Warp 大小 | 32 | 32 | 32 | 32 | 32 | 32 | 32 | 32 | 32 | 32 | 32 |
| 每 SM 最大常驻 Thread Block 数 | 16 | 32 | 16 | 16 | 24 | 32 | 32 | 32 | 16 | 24 | 24 |
| 每 SM 最大常驻 Warp 数 | 32 | 64 | 48 | 48 | 48 | 64 | 64 | 64 | 32 | 48 | 48 |
| 每 SM 最大常驻线程数 | 1024 | 2048 | 1536 | 1536 | 1536 | 2048 | 2048 | 2048 | 1024 | 1536 | 1536 |
| Green Contexts：`useFlags` 为 0 时的最小 SM 分区大小 | 2 | 4 | 4 | 4 | 4 | 8 | 8 | 8 | 8 | 8 | 8 |
| Green Contexts：`useFlags` 为 0 时每分区的 SM 协同调度对齐粒度 | 2 | 2 | 2 | 2 | 2 | 8 | 8 | 8 | 8 | 8 | 8 |

> **[3]** 此处指非 Tensor Core（标量/向量 CUDA Core）吞吐量。有关指令吞吐量的更多信息，请参阅 *CUDA Best Practices Guide*。

**表 34：各计算能力的内存规格（Memory Information per Compute Capability）**

| 技术规格 | 7.5 | 8.0 | 8.6 | 8.7 | 8.9 | 9.0 | 10.0 | 10.3 | 10.7 | 11.0 | 12.x |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 每 SM 的 32 位寄存器数量 | 64 K | 64 K | 64 K | 64 K | 64 K | 64 K | 64 K | 64 K | 64 K | 64 K | 64 K |
| 每 Thread Block 最大 32 位寄存器数量 | 64 K | 64 K | 64 K | 64 K | 64 K | 64 K | 64 K | 64 K | 64 K | 64 K | 64 K |
| 每线程最大 32 位寄存器数量 | 255 | 255 | 255 | 255 | 255 | 255 | 255 | 255 | 255 | 255 | 255 |
| 每 SM 最大共享内存容量 | 64 KB | 164 KB | 100 KB | 164 KB | 100 KB | 228 KB | 228 KB | 228 KB | 328 KB | 228 KB | 100 KB |
| 每 Thread Block 最大共享内存容量 [4] | 64 KB | 163 KB | 99 KB | 163 KB | 99 KB | 227 KB | 227 KB | 227 KB | 327 KB | 227 KB | 99 KB |
| 共享内存 Bank 数量 | 32 | 32 | 32 | 32 | 32 | 32 | 32 | 32 | 32 | 32 | 32 |
| 每线程最大局部内存（Local Memory）容量 | 512 KB | 512 KB | 512 KB | 512 KB | 512 KB | 512 KB | 512 KB | 512 KB | 512 KB | 512 KB | 512 KB |
| 常量内存（Constant Memory）大小 | 64 KB | 64 KB | 64 KB | 64 KB | 64 KB | 64 KB | 64 KB | 64 KB | 64 KB | 64 KB | 64 KB |
| 每 SM 常量内存缓存工作集大小 | 8 KB | 8 KB | 8 KB | 8 KB | 8 KB | 8 KB | 8 KB | 8 KB | 8 KB | 8 KB | 8 KB |
| 每 SM 纹理内存缓存工作集大小 | 32 或 64 KB | 28 KB ~ 192 KB | 28 KB ~ 128 KB | 28 KB ~ 192 KB | 28 KB ~ 128 KB | 28 KB ~ 256 KB | 28 KB ~ 256 KB | 28 KB ~ 256 KB | 8 KB ~ 256 KB | 28 KB ~ 256 KB | 28 KB ~ 128 KB |

> **[4]** 若内核依赖单 Block 超过 48 KB 的共享内存分配，必须使用**动态共享内存（dynamic shared memory）**并执行显式启用（opt-in），参见*配置 L1 / 共享内存配比（Configuring L1/Shared Memory Balance）*。

**表 35：各计算能力的统一数据缓存与共享内存可配置容量（Shared Memory Capacity per Compute Capability）**

| 计算能力 | 统一数据缓存总大小（Unified Data Cache Size，KB） | 可配置的共享内存容量档位（SMEM Capacity Sizes，KB） |
| :---: | :---: | :--- |
| 7.5 | 96 | 32, 64 |
| 8.0 | 192 | 0, 8, 16, 32, 64, 100, 132, 164 |
| 8.6 | 128 | 0, 8, 16, 32, 64, 100 |
| 8.7 | 192 | 0, 8, 16, 32, 64, 100, 132, 164 |
| 8.9 | 128 | 0, 8, 16, 32, 64, 100 |
| 9.0 | 256 | 0, 8, 16, 32, 64, 100, 132, 164, 196, 228 |
| 10.0 | 256 | 0, 8, 16, 32, 64, 100, 132, 164, 196, 228 |
| 10.3 | 256 | 0, 8, 16, 32, 64, 100, 132, 164, 196, 228 |
| 10.7 [5] | 336 | 0, 8, 16, 32, 64, 100, 132, 164, 196, 228, 328 |
| 11.0 | 256 | 0, 8, 16, 32, 64, 100, 132, 164, 196, 228 |
| 12.x | 128 | 0, 8, 16, 32, 64, 100 |

> **[5]** 对于计算能力 10.7 的设备，使用 328 KB 共享内存配置的内核必须通过设置函数属性 `cudaFuncAttributeSharedMemoryMode` 或启动属性 `cudaLaunchAttributeSharedMemoryMode`，显式启用 `cudaSharedMemoryModeAllowOversizedSharedMemory`。

表 36 列出了 Tensor Core 加速所支持的输入数据类型。Tensor Core 特性集在 CUDA 编译工具链中可通过内联 PTX 调用。强烈建议应用程序通过 CUDA-X 加速库（例如 cuDNN、cuBLAS、cuFFT）或通过 **CUTLASS**（一套面向 CUDA 各层级高性能矩阵-矩阵乘法 GEMM 及相关计算的 CUDA C++ 模板抽象与 Python 领域特定语言 DSL 集合）来使用 Tensor Core 特性集。

**表 36：各计算能力下 Tensor Core 加速支持的输入数据类型（Input Data Types Supported by Tensor Core Acceleration）**

| 计算能力 | FP64 | TF32 | BF16 | FP16 | FP8 | FP6 | FP4 | INT8 | INT4 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 7.5 | — | — | — | 是 | — | — | — | 是 | 是 |
| 8.0 | 是 | 是 | 是 | 是 | — | — | — | 是 | 是 |
| 8.6 | — | 是 | 是 | 是 | — | — | — | 是 | 是 |
| 8.7 | — | 是 | 是 | 是 | — | — | — | 是 | 是 |
| 8.9 | — | 是 | 是 | 是 | 是 | — | — | 是 | 是 |
| 9.0 | 是 | 是 | 是 | 是 | 是 | — | — | 是 | — |
| 10.0 | 是 | 是 | 是 | 是 | 是 | 是 | 是 | 是 | — |
| 10.3 | — | 是 | 是 | 是 | 是 | 是 | 是 | 是 | — |
| 10.7 | 是 | 是 | 是 | 是 | 是 | 是 | 是 | — | — |
| 11.0 | — | 是 | 是 | 是 | 是 | 是 | 是 | 是 | — |
| 12.x | — | 是 | 是 | 是 | 是 | 是 | 是 | 是 | — |

### 5.1.3.1. 通过程序化接口检索功能特性与技术规格

可以使用 CUDA C++ 标准库（`libcu++`）以编程方式获取某一 GPU 架构的功能特性与技术规格。

头文件 `<cuda/devices>` 提供了以下函数用于检索架构特征（architecture traits）：

- `cuda::arch_traits<sm_id>()`：在**编译期**返回指定架构的特征。
- `cuda::arch_traits_for(sm_id)`：在**运行期**返回指定架构的特征。
- `cuda::device::current_arch_traits()`：返回当前代码编译所面向架构的特征。该函数**仅能**在设备端（device）代码中使用。

其中，`sm_id` 是形如 `cuda::arch_id::sm_XY` 的枚举值，`XY` 对应计算能力的主版本号与次版本号。

架构特征（Architecture traits）描述的是同一 GPU 架构下所有设备共有的上限与特性。`<cuda/devices>` 同时提供了 `cuda::device_attributes`，用于按设备序号查询特定物理设备的属性。特别地，`cuda::device_attributes::compute_capability(device_id)` 返回表示主/次版本号的 `cuda::compute_capability` 值，该值可直接传入 `cuda::arch_traits_for()`。

示例：

```cpp
#include <cuda/devices>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <exception>

int main() {
    int device_count;
    cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess) {
        std::printf("CUDA error: %s\n", cudaGetErrorString(status));
        return EXIT_FAILURE;
    }
    try {
        for (int device = 0; device < device_count; ++device) {
            auto compute_capability = cuda::device_attributes::compute_capability(device);
            auto traits             = cuda::arch_traits_for(compute_capability);
            std::printf("Device %d, compute capability %d.%d\n",
                        device, traits.compute_capability_major,
                        traits.compute_capability_minor);
            std::printf("  max_shared_memory_per_block_optin: %zu bytes\n",
                        traits.max_shared_memory_per_block_optin);
            std::printf("  total_constant_memory:             %zu bytes\n",
                        traits.total_constant_memory);
            std::printf("  max_blocks_per_multiprocessor:     %d\n",
                        traits.max_blocks_per_multiprocessor);
        }
    } catch (const std::exception& e) {
        // CCCL device queries and architecture traits lookup can throw.
        std::printf("%s\n", e.what());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
```

> **说明**：其他取决于具体物理设备的 GPU 属性（例如 SM 数量或核心时钟频率）可通过 `cuda::device_attributes` 获取。

以下各表将上述 GPU 规格参数映射到对应的 `cuda::arch_traits_t` 结构体字段。

**表 37：各计算能力功能特性支持对应的 `cuda::arch_traits_t` 字段**

| 功能特性（Feature） | `cuda::arch_traits_t` 字段 |
| :--- | :--- |
| Warp 归约函数（Warp Reduce Functions） | `redux_intrinsic` |
| 硬件加速 `memcpy_async`（Pipelines） | `cp_async_supported` |
| 线程块簇（Thread Block Clusters） | `cluster_supported` |
| 张量内存加速器（TMA）单元 | `tma_supported` |

**表 38：设备与流多处理器（SM）信息对应的 `cuda::arch_traits_t` 字段**

| 技术规格（Specification） | `cuda::arch_traits_t` 字段 |
| :--- | :--- |
| 每设备最大常驻 Grid 数量 | `max_resident_grids` |
| Grid 的 $x$ 维最大尺寸 | `max_grid_dim_x` |
| Grid 的 $y$ 维或 $z$ 维最大尺寸 | `max_grid_dim_y`, `max_grid_dim_z` |
| Thread Block 的 $x$ 维或 $y$ 维最大尺寸 | `max_block_dim_x`, `max_block_dim_y` |
| Thread Block 的 $z$ 维最大尺寸 | `max_block_dim_z` |
| 每 Thread Block 最大线程数 | `max_threads_per_block` |
| Warp 大小 | `warp_size` |
| 每 SM 最大常驻 Thread Block 数 | `max_blocks_per_multiprocessor` |
| 每 SM 最大常驻 Warp 数 | `max_warps_per_multiprocessor` |
| 每 SM 最大常驻线程数 | `max_threads_per_multiprocessor` |

**表 39：内存信息对应的 `cuda::arch_traits_t` 字段**

| 技术规格（Specification） | `cuda::arch_traits_t` 字段 |
| :--- | :--- |
| 每 SM 的 32 位寄存器数量 | `max_registers_per_multiprocessor` |
| 每 Thread Block 最大 32 位寄存器数量 | `max_registers_per_block` |
| 每线程最大 32 位寄存器数量 | `max_registers_per_thread` |
| 每 SM 最大共享内存容量 | `max_shared_memory_per_multiprocessor` |
| 显式 opt-in 后的每 Thread Block 最大共享内存容量（参见配置 L1 / 共享内存配比） | `max_shared_memory_per_block_optin` |
| 未 opt-in 时的每 Thread Block 最大共享内存容量（48 KB） | `max_shared_memory_per_block` |
| 常量内存大小 | `total_constant_memory` |
