本节系统介绍 **CUDA 驱动入口点访问 API（Driver Entry Point Access APIs）**，说明如何通过 CUDA Driver API（`cuGetProcAddress`）与 CUDA Runtime API（`cudaGetDriverEntryPointByVersion`）在运行时按版本动态检索驱动函数指针、利用 `cudaTypedefs.h` 等类型定义头文件保障跨版本 ABI 安全、按需获取每线程默认流（Per-thread Default Stream）变体，以及在旧版工具包与新版驱动程序组合下访问新增 CUDA 特性并精确诊断符号查询失败原因。

## 4.23.1. 概述

**驱动入口点访问 API（Driver Entry Point Access APIs）**提供了一种在运行时检索 CUDA 驱动函数地址的机制。自 CUDA 11.3 起，开发者可以通过这些 API 获取可用 CUDA 驱动 API 的函数指针并直接发起调用。

这组 API 提供的功能类似于 POSIX 平台上的 `dlsym` 以及 Windows 平台上的 `GetProcAddress`。借助这些 API，用户可以：

- 使用 **CUDA Driver API** 检索驱动函数的入口地址。
- 使用 **CUDA Runtime API** 检索驱动函数的入口地址。
- 请求 CUDA 驱动函数的**每线程默认流（Per-thread Default Stream）**版本（详见 4.23.3.3 节「检索每线程默认流版本」）。
- 在旧版 CUDA Toolkit 环境下，配合更新版本的 CUDA 驱动程序访问新增的 CUDA 特性。

## 4.23.2. 驱动函数类型定义（Driver Function Typedefs）

为了便于检索 CUDA Driver API 入口点，CUDA Toolkit 提供了包含所有 CUDA 驱动 API 函数指针类型定义的头文件。这些头文件随 CUDA Toolkit 一同安装，位于工具包的 `include/` 目录下。下表汇总了各个 CUDA API 头文件及其对应的函数指针 `typedef` 头文件：

| API 头文件（API header file） | API 类型定义头文件（API Typedef header file） |
| --- | --- |
| `cuda.h` | `cudaTypedefs.h` |
| `cudaGL.h` | `cudaGLTypedefs.h` |
| `cudaProfiler.h` | `cudaProfilerTypedefs.h` |
| `cudaVDPAU.h` | `cudaVDPAUTypedefs.h` |
| `cudaEGL.h` | `cudaEGLTypedefs.h` |
| `cudaD3D9.h` | `cudaD3D9Typedefs.h` |
| `cudaD3D10.h` | `cudaD3D10Typedefs.h` |
| `cudaD3D11.h` | `cudaD3D11Typedefs.h` |

上述头文件本身并不会定义实际的函数指针变量，而是定义函数指针的类型别名（`typedef`）。例如，`cudaTypedefs.h` 为驱动 API `cuMemAlloc` 提供了如下类型定义：

```cpp
typedef CUresult (CUDAAPI *PFN_cuMemAlloc_v3020)(CUdeviceptr_v2 *dptr, size_t bytesize);
typedef CUresult (CUDAAPI *PFN_cuMemAlloc_v2000)(CUdeviceptr_v1 *dptr, unsigned int bytesize);
```

CUDA 驱动符号采用基于版本的命名方案：除首个版本外，其余后续版本的符号名称均带有 `_v*` 后缀。每当特定 CUDA 驱动 API 的函数签名或行为语义发生变化时，NVIDIA 就会递增对应驱动符号的版本号。以 `cuMemAlloc` 驱动 API 为例，首个驱动符号名称为 `cuMemAlloc`，下一个版本的符号名称为 `cuMemAlloc_v2`。首个版本引入于 CUDA 2.0（`2000`），其类型定义为 `PFN_cuMemAlloc_v2000`；下一个版本引入于 CUDA 3.2（`3020`），其类型定义为 `PFN_cuMemAlloc_v3020`。

利用这些 `typedef`，开发者可以在代码中更便捷地声明对应正确签名的函数指针变量：

```cpp
PFN_cuMemAlloc_v3020 pfn_cuMemAlloc_v2;
PFN_cuMemAlloc_v2000 pfn_cuMemAlloc_v1;
```

## 4.23.3. 驱动函数检索

借助驱动入口点访问 API 与相应的函数指针 `typedef`，开发者可以获取任意 CUDA 驱动 API 的函数指针。

### 4.23.3.1. 使用 Driver API 检索

通过 Driver API 检索符号时，需要传入一个 CUDA 版本号参数，以便获取所请求驱动符号的 ABI 兼容版本。CUDA Driver API 采用按函数粒度划分的 ABI 版本控制机制，并以 `_v*` 后缀标识。以 `cuStreamBeginCapture` 的不同版本及其在 `cudaTypedefs.h` 中对应的 `typedef` 为例：

```cpp
// cuda.h
CUresult CUDAAPI cuStreamBeginCapture(CUstream hStream);
CUresult CUDAAPI cuStreamBeginCapture_v2(CUstream hStream, CUstreamCaptureMode mode);

// cudaTypedefs.h
typedef CUresult (CUDAAPI *PFN_cuStreamBeginCapture_v10000)(CUstream hStream);
typedef CUresult (CUDAAPI *PFN_cuStreamBeginCapture_v10010)(CUstream hStream, CUstreamCaptureMode mode);
```

从上述代码片段的 `typedef` 可以看出，版本后缀 `_v10000` 与 `_v10010` 分别表明这两个版本的 API 引入于 CUDA 10.0 与 CUDA 10.1。

```cpp
#include <cudaTypedefs.h>

// Declare the entry points for cuStreamBeginCapture
PFN_cuStreamBeginCapture_v10000 pfn_cuStreamBeginCapture_v1;
PFN_cuStreamBeginCapture_v10010 pfn_cuStreamBeginCapture_v2;

// Get the function pointer to the cuStreamBeginCapture driver symbol
cuGetProcAddress("cuStreamBeginCapture", &pfn_cuStreamBeginCapture_v1, 10000, CU_GET_PROC_ADDRESS_DEFAULT, &driverStatus);
// Get the function pointer to the cuStreamBeginCapture_v2 driver symbol
cuGetProcAddress("cuStreamBeginCapture", &pfn_cuStreamBeginCapture_v2, 10010, CU_GET_PROC_ADDRESS_DEFAULT, &driverStatus);
```

参照上述代码片段：为了检索 `cuStreamBeginCapture` 驱动 API 的 `_v1` 版本地址，传入的 CUDA 版本参数应当精确指定为 10.0（`10000`）；同理，为了检索该 API 的 `_v2` 版本地址，传入的 CUDA 版本参数应当精确指定为 10.1（`10010`）。如果为了检索特定版本的驱动 API 而指定更高的 CUDA 版本号，代码并不总是具备可移植性。例如，若在此处传入 `11030`，当前虽然仍会返回 `_v2` 符号，但假如未来的 CUDA 11.3 发布了假设中的 `_v3` 版本，那么在搭配 CUDA 11.3 驱动程序运行时，`cuGetProcAddress` 就会改为返回更新的 `_v3` 符号。由于 `_v2` 与 `_v3` 符号的 ABI 及函数签名可能存在差异，继续通过原本面向 `_v2` 符号的 `_v10010` 函数指针类型去调用 `_v3` 函数将会导致**未定义行为（Undefined Behavior）**。

需要注意，使用无效的 CUDA 版本号请求驱动 API 时，接口将返回错误码 `CUDA_ERROR_NOT_FOUND`。在上述代码示例中，传入小于 `10000`（CUDA 10.0）的版本号即属于无效参数。

### 4.23.3.2. 使用 Runtime API 检索

CUDA Runtime API `cudaGetDriverEntryPointByVersion` 采用与 `cuGetProcAddress` 完全相同的方式，依据传入的 CUDA 版本号获取所请求驱动符号的 ABI 兼容版本。在下方代码片段中，由于 `cuMemAllocAsync` 引入于 CUDA 11.2，因此所需的最低 CUDA 版本为 `11020`（CUDA 11.2）：

```cpp
#include <cudaTypedefs.h>

int cudaVersion;
// Ensure a CUDA driver >= 11.2 is installed or we will get an error from cuGetProcAddress
status = cuDriverGetVersion(&cudaVersion);
if (cudaVersion >= 11020) {

   // Declare the entry point
   PFN_cuMemAllocAsync_v11020 pfn_cuMemAllocAsync;

   // Initialize the entry point
   cudaGetDriverEntryPointByVersion("cuMemAllocAsync", &pfn_cuMemAllocAsync, 11020, cudaEnableDefault, &driverStatus);

   // Call the entry point
   if(driverStatus == cudaDriverEntryPointSuccess && pfn_cuMemAllocAsync) {
       pfn_cuMemAllocAsync(...);
   }
}
```

### 4.23.3.3. 检索每线程默认流版本

部分 CUDA 驱动 API 可配置为采用**默认流（Default Stream，即传统流）**语义或**每线程默认流（Per-thread Default Stream）**语义。具备每线程默认流语义的驱动 API 在其底层符号名称中带有 `_ptsz` 或 `_ptds` 后缀。例如，`cuLaunchKernel` 对应的每线程默认流变体名为 `cuLaunchKernel_ptsz`。通过驱动入口点访问 API，开发者可以按需请求驱动 API（如 `cuLaunchKernel`）的每线程默认流版本，而非传统的默认流版本。为 CUDA 驱动 API 配置默认流或每线程默认流语义将直接影响流同步行为（更多细节请参阅本指南中关于默认流同步行为的章节）。

可以通过以下两种方式之一获取驱动 API 的默认流版本或每线程默认流版本：

- 使用编译选项 `--default-stream per-thread`，或者定义宏 `CUDA_API_PER_THREAD_DEFAULT_STREAM`，以在默认检索标志下启用**每线程默认流**行为。
- 通过显式传入查询标志来强制指定流语义：传入 `CU_GET_PROC_ADDRESS_LEGACY_STREAM` / `cudaEnableLegacyStream` 强制获取传统默认流版本；传入 `CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM` / `cudaEnablePerThreadDefaultStream` 强制获取每线程默认流版本。

### 4.23.3.4. 访问新增 CUDA 特性

官方始终建议安装最新版 CUDA Toolkit 以使用最新的 CUDA 驱动特性；但如果由于某些原因，用户不便升级或无法获取最新版工具包，则只需升级 CUDA 驱动程序，即可借助驱动入口点访问 API 调用新增的 CUDA 特性。为便于说明，假设用户当前处于 CUDA 12.3 工具包环境，但希望调用 CUDA 12.5 驱动中新增的驱动 API `cuFoo`。下方代码片段展示了这一使用场景：

```cpp
int main()
{
    // Manually define the prototype as cudaTypedefs.h in CUDA 12.3 does not have the cuFoo typedef
    typedef CUresult (CUDAAPI *PFN_cuFoo_v12050)(...);
    PFN_cuFoo_v12050 pfn_cuFoo = NULL;
    CUdriverProcAddressQueryResult driverStatus;
    int cudaVersion;

    // Ensure a CUDA driver >= 12.5 is installed or we will get an error from cuGetProcAddress
    CUresult status = cuDriverGetVersion(&cudaVersion);
    if (cudaVersion >= 12050) {
        // Get the address for cuFoo API using cuGetProcAddress. Specify CUDA version as
        // 12050 since cuFoo was introduced then
        CUresult status = cuGetProcAddress("cuFoo", &pfn_cuFoo, 12050, CU_GET_PROC_ADDRESS_DEFAULT, &driverStatus);

        if (status == CUDA_SUCCESS && pfn_cuFoo) {
            pfn_cuFoo(...);
        }
        else {
            printf("Cannot retrieve the address to cuFoo - driverStatus = %d\n", driverStatus);
            assert(0);
        }
    }

    // rest of code here
}
```

下一个示例说明了如何获取在 CUDA Toolkit **次版本（Minor Version）**中发布的已有 API 的新版本。需要注意，在 `cuda.h` 头文件中，将 `cuDeviceGetUuid` 宏重映射至 `_v2` 的版本切换宏并不会在次版本更新中立刻生效，而是推迟至**主版本边界（Major Boundary）**才进行切换。因此，在 CUDA 11.4 及以上的 11.x 系列发行版中，若要调用 `cuDeviceGetUuid` 的 `_v2` 版本，可按如下方式进行动态检索。

注意，在此情形下，原始版本（非 `_v2` 版本）的 `typedef` 定义如下：

```cpp
typedef CUresult (CUDAAPI *PFN_cuDeviceGetUuid_v9020)(CUuuid *uuid, CUdevice_v1 dev);
```

而 `_v2` 版本的 `typedef` 定义如下：

```cpp
typedef CUresult (CUDAAPI *PFN_cuDeviceGetUuid_v11040)(CUuuid *uuid, CUdevice_v1 dev);
```

使用 `cuGetProcAddress` 在 CUDA 11.4 及以上驱动中显式获取并调用 `_v2` 版本的完整示例如下：

```cpp
#include <cudaTypedefs.h>

CUuuid uuid;
CUdevice dev;
CUresult status;
int cudaVersion;
CUdriverProcAddressQueryResult driverStatus;

status = cuDeviceGet(&dev, 0); // Get device 0
// handle status

// Ensure a CUDA driver >= 11.4 is installed or we will get an error from cuGetProcAddress
status = cuDriverGetVersion(&cudaVersion);
if (cudaVersion >= 11040) {
   PFN_cuDeviceGetUuid_v11040 pfn_cuDeviceGetUuid;
   status = cuGetProcAddress("cuDeviceGetUuid", &pfn_cuDeviceGetUuid, 11040, CU_GET_PROC_ADDRESS_DEFAULT, &driverStatus);
   if(CUDA_SUCCESS == status && pfn_cuDeviceGetUuid) {
      pfn_cuDeviceGetUuid(&uuid, dev);
   }
}
```

## 4.23.4. `cuGetProcAddress` 使用规范

在使用 `cuGetProcAddress` 时，应当牢记以下核心规范：

- 在代码中显式硬编码传入 `cuGetProcAddress` 的 CUDA 版本号，使其与所声明的函数指针 `typedef` 版本严格匹配（切勿传入编译期常量如 `CUDA_VERSION`，也切勿传入运行期动态查询值如 `cuDriverGetVersion` 返回的结果）。
- 在调用 `cuGetProcAddress` 之前，先检查当前已安装的驱动程序版本（例如通过 `cuDriverGetVersion` 查询）是否满足最低版本要求；否则调用将预期返回错误，或者可能返回不符合预期的符号版本。

### 4.23.4.1. Runtime API 使用规范

除非另有特别说明，由于 CUDA Runtime API `cudaGetDriverEntryPointByVersion` 同样允许用户按指定 CUDA 驱动版本检索符号，其遵循与驱动入口点 `cuGetProcAddress` 相同的使用规范。

## 4.23.5. 判定 `cuGetProcAddress` 失败原因

`cuGetProcAddress` 可能发生两类错误：（1）**API 调用/用法错误**；（2）**无法找到所请求的驱动 API**。第一类错误通过 API 自身的 `CUresult` 返回值上报，例如向 `pfn` 参数传入 `NULL` 指针，或者传入无效的 `flags` 标志位。

第二类错误则编码在输出参数 `CUdriverProcAddressQueryResult *symbolStatus` 中，可用于进一步区分驱动程序无法定位目标符号的具体原因。考察以下示例：

```cpp
// cuDeviceGetExecAffinitySupport was introduced in release CUDA 11.4
#include <cuda.h>
CUdriverProcAddressQueryResult driverStatus;
cudaVersion = ...;
status = cuGetProcAddress("cuDeviceGetExecAffinitySupport", &pfn, cudaVersion, 0, &driverStatus);
if (CUDA_SUCCESS == status) {
    if (CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT == driverStatus) {
        printf("We can use the new feature when you upgrade cudaVersion to 11.4, but CUDA driver is good to go!\n");
        // Indicating cudaVersion was < 11.4 but run against a CUDA driver >= 11.4
    }
    else if (CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND == driverStatus) {
        printf("Please update both CUDA driver and cudaVersion to at least 11.4 to use the new feature!\n");
        // Indicating driver is < 11.4 since string not found, doesn't matter what cudaVersion was
    }
    else if (CU_GET_PROC_ADDRESS_SUCCESS == driverStatus && pfn) {
        printf("You're using cudaVersion and CUDA driver >= 11.4, using new feature!\n");
        pfn();
    }
}
```

第一种情形返回状态码 `CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT`，表示驱动程序在内部符号表中找到了对应的 `symbol`，但该 API 是在高于传入参数 `cudaVersion` 的 CUDA 版本中才引入的。在上述示例中，当运行环境安装了 CUDA 11.4 或更新版本的驱动程序，而调用方传入的 `cudaVersion` 小于或等于 `11030` 时，就会得到 `CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT`。这是因为 `cuDeviceGetExecAffinitySupport` 是在 CUDA 11.4（`11040`）中才首次引入的。

第二种情形返回状态码 `CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND`，表示在当前 CUDA 驱动程序中根本未能查找到该 `symbol`。导致该结果的原因通常有两类：一是当前安装的驱动程序版本过旧而不支持该 CUDA 函数，二是传入的符号名称字符串存在拼写错误。对于后者，沿用上例，如果开发者将 `symbol` 误写为 `"CUDeviceGetExecAffinitySupport"`（注意开头的 `CU` 被误写成大写），`cuGetProcAddress` 会因为字符串无法匹配而找不到该 API。对于前者，典型场景是开发者在支持该新 API 的较新 CUDA 驱动上完成了程序开发，但将应用部署到了版本更旧的 CUDA 驱动环境中。同样以上例说明：若开发者在 CUDA 11.4 或更高版本的驱动上开发并测试通过，但实际部署目标机器上安装的是 CUDA 11.3 驱动，那么部署后 `cuGetProcAddress` 将不再成功，而是在 `driverStatus` 中返回 `CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND`。
