*延迟加载*（Lazy Loading）通过将 CUDA 模块（CUDA Modules）的加载时机推迟到实际需要时，从而显著缩短程序的初始化时间并降低启动阶段的显存占用。对于仅使用所包含核函数（Kernel）中极小一部分的程序而言，延迟加载尤为有效——这在链接大型加速库的应用场景中非常普遍。只要应用程序遵循 CUDA 编程模型，延迟加载在设计上对用户是透明的；潜在边界情况详见 4.9.5 节“潜在风险”。自 CUDA 12.3 起，延迟加载已在所有平台上默认启用，但仍可通过 `CUDA_MODULE_LOADING` 环境变量进行控制。

## 4.9.1 简介（Introduction）

延迟加载通过等待至实际需要时再加载 CUDA 模块来减少程序初始化时间。对于仅使用其所包含核函数中一小部分的程序（这在使用外部库时十分常见），延迟加载的效果尤为显著。在遵循 CUDA 编程模型的前提下，延迟加载旨在对用户保持透明（详见 4.9.5 节“潜在风险”）。自 CUDA 12.3 起，延迟加载在所有平台上均默认开启，开发者也可以通过 `CUDA_MODULE_LOADING` 环境变量对其进行显式控制。

## 4.9.2 变更历史（Change History）

| CUDA 版本 | 变更内容 |
| --- | --- |
| 12.3 | 优化了延迟加载性能；在 Windows 平台上正式默认启用。 |
| 12.2 | 在 Linux 平台上默认启用延迟加载。 |
| 11.7 | 首次引入延迟加载特性，默认关闭。 |

## 4.9.3 延迟加载的系统要求（Requirements for Lazy Loading）

延迟加载是 CUDA 运行时（CUDA Runtime）与 CUDA 驱动程序（CUDA Driver）协同实现的特性。只有同时满足运行时版本和驱动版本要求时，延迟加载才会生效。

### 4.9.3.1 CUDA 运行时版本要求（CUDA Runtime Version Requirement）

延迟加载自 CUDA 运行时 11.7 版本起提供支持。由于 CUDA 运行时通常以静态方式（Statically）链接到应用程序和库中，因此只有来自或使用 CUDA 11.7 及更高版本工具包（Toolkit）编译的程序和库才能从延迟加载中受益。使用较旧版本 CUDA 运行时编译的库仍会以即时加载（Eager Loading）方式加载其所有模块。

### 4.9.3.2 CUDA 驱动版本要求（CUDA Driver Version Requirement）

延迟加载需要 515 或更高版本的 CUDA 驱动。即使使用的是 CUDA Toolkit 11.7 或更高版本，在低于 515 版本的驱动上也无法使用延迟加载。

### 4.9.3.3 编译器要求（Compiler Requirements）

延迟加载不依赖任何额外的编译器支持。使用 11.7 之前版本编译器生成的 SASS 与 PTX 代码，在启用延迟加载的环境下均可正常加载，并完整享受该特性带来的收益。不过，应用程序仍需满足前述 11.7+ CUDA 运行时的版本要求。

### 4.9.3.4 核函数与变量要求（Kernel Requirements）

延迟加载不会作用于包含统一内存托管变量（Managed Variables，即 `__managed__` 变量）的模块，这类模块仍会被即时加载（Eagerly Loaded）。

> **译注（工程补充）**：模块中包含 `__managed__` 变量时之所以必须即时加载，是因为主机侧代码可能在任何核函数启动之前直接读写该托管变量，CUDA 运行时必须在初始化阶段即完成相关模块与统一虚拟地址映射的注册。同样，当主机侧显式访问设备全局变量（`__device__` / `__constant__` 符号，如调用 `cudaMemcpyToSymbol` 或 `cudaGetSymbolAddress`）时，也会触发其所属模块的加载；在结合 CUDA Graphs（图捕获）使用时，若在流捕获期间首次触发尚未加载的模块或函数解析，可能导致捕获路径受阻或将加载开销推迟到图实例化与首次重放阶段，因此推荐在图捕获前完成显式预加载或预热（Warmup）。

## 4.9.4 使用方法（Usage）

### 4.9.4.1 启用与禁用（Enabling & Disabling）

将环境变量 `CUDA_MODULE_LOADING` 设置为 `LAZY` 即可启用延迟加载；将其设置为 `EAGER` 则可禁用延迟加载。自 CUDA 12.3 起，所有平台均默认启用延迟加载。

将 `CUDA_MODULE_LOADING` 设置为 `EAGER` 同时会禁用**延迟函数终结**（Lazy Function Finalization，LFF），除非额外将环境变量 `CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION` 设置为 `1`。

### 4.9.4.2 在运行时检查是否启用了延迟加载（Checking if Lazy Loading is Enabled at Runtime）

可以使用 CUDA 驱动 API（CUDA Driver API）中的 `cuModuleGetLoadingMode` 函数在运行时查询当前是否启用了延迟加载。请注意，在调用该函数之前必须先初始化 CUDA（例如调用 `cuInit(0)`）。示例代码如下所示：

```cpp
#include <cuda.h>
#include <assert.h>
#include <iostream>

int main() {
        CUmoduleLoadingMode mode;

        assert(CUDA_SUCCESS == cuInit(0));
        assert(CUDA_SUCCESS == cuModuleGetLoadingMode(&mode));

        std::cout << "CUDA Module Loading Mode is " << ((mode == CU_MODULE_LAZY_LOADING) ? "lazy" : "eager") << std::endl;

        return 0;
}
```

> **译注**：NVIDIA 官方文档原始排版中此处头文件误写为 `#include "<cuda.h>"`、`#include "<assert.h>"`、`#include "<iostream>"`，上述代码已修正为可直接通过 C++ 编译器编译的标准 `#include <...>` 语法，其余逻辑与官方示例完全一致。

### 4.9.4.3 在运行时强制即时加载模块（Forcing a Module to Load Eagerly at Runtime）

核函数与设备变量的加载是自动完成的，通常无需显式触发。如果希望在不执行核函数的前提下提前将其显式加载到设备内存中，可以采用以下方式：

- 调用 `cuModuleGetFunction()` 函数会触发其所属模块加载到设备内存中；
- 调用 `cudaFuncGetAttributes()` 函数会触发指定核函数加载到设备内存中。

> **注意（Note）**：调用 `cuModuleLoad()` 并**不能保证**模块会被立即加载到设备内存中。

## 4.9.5 潜在风险与注意事项（Potential Hazards）

延迟加载的设计目标是在无需修改现有应用程序的前提下直接启用。然而，当应用程序未完全遵循 CUDA 编程模型，或存在特定资源管理与性能评测假设时，仍需留意以下潜在风险。

### 4.9.5.1 对并发核函数执行的影响（Impact on Concurrent Kernel Execution）

部分程序错误地假设并发核函数执行（Concurrent Kernel Execution）在硬件与运行时层面是必然保证的。如果程序依赖跨核函数同步（Cross-Kernel Synchronization），而核函数的实际执行被串行化，就会发生死锁（Deadlock）。为最大限度降低延迟加载对并发核函数执行的影响，可以采取以下措施：

- 在启动希望并发执行的核函数之前，预先加载（Preload）所有相关核函数；或者
- 通过设置 `CUDA_MODULE_LOADING=EAGER` 运行应用程序，即时加载所有核函数与模块数据。

### 4.9.5.2 大规模显存分配（Large Memory Allocations）

延迟加载将 CUDA 模块所需的显存分配时机从程序初始化阶段推迟到了更接近实际执行的时间点。如果应用程序在启动阶段便将整张 GPU 的显存（VRAM）全部分配完毕，那么在运行期间需要加载新模块时，CUDA 可能会因无可用显存而分配失败（OOM）。可行的解决方案包括：

- 使用流有序内存分配器 `cudaMallocAsync()`，以替代在启动时一次性占用全部显存的分配器；
- 在启动分配显存时预留一定的缓冲区（Buffer）余量，以覆盖后续延迟加载核函数模块所需的显存开销；
- 在初始化自定义显存分配器之前，预先加载程序中将会用到的所有核函数。

### 4.9.5.3 对性能测量的影响（Impact on Performance Measurements）

延迟加载会将 CUDA 模块的初始化开销从程序启动阶段转移到被测量的执行时间窗口内，从而可能扭曲（Skew）性能测量结果。为避免这一问题，请采取以下做法：

- 在正式计时测量之前，至少执行一次预热（Warmup）迭代；
- 在启动待测核函数之前，预先加载（Preload）该核函数。
