错误日志管理（Error Log Management）机制允许以通俗易懂的英文纯文本形式报告 CUDA API 错误，相比单纯依靠 API 返回值，能够提供关于错误根因的更丰富诊断信息。

## 4.10.1 背景（Background）

传统上，CUDA API 调用失败时的唯一指示是一个非零返回码。许多 CUDA 错误码仅描述了故障的大致类别，而无法指明究竟是哪一个参数或哪一条约束条件触发了该错误。错误日志管理通过附带描述性消息来补充这些返回码，旨在帮助开发者快速定位和诊断 API 使用错误。

## 4.10.2 启用方式（Activation）

将环境变量 `CUDA_LOG_FILE` 设置为 `stdout`、`stderr` 或某个可写文件的路径后，CUDA 会将生成的每一条日志消息写入指定目标。

此外，CUDA 还会将近期生成的消息保存在一个内部缓冲区中。即便在应用程序启动之前未设置 `CUDA_LOG_FILE`，应用程序仍然可以通过错误日志管理 API 注册回调函数或转储该内部缓冲区。未发生错误的正常执行过程可能不会产生任何日志消息。

## 4.10.3 输出格式（Output）

写入 `CUDA_LOG_FILE` 或通过转储（Dump）API 返回的日志消息采用以下格式：

```text
[Time][TID][Source][Severity] Message
```

例如，使用空指针缓冲区调用 `cuLogsDumpToMemory` 可能会生成类似如下的消息：

```text
[22:21:32.099][25642][CUDA][E] buffer cannot be NULL
[22:21:32.099][25642][CUDA][E] Returning 1 (CUDA_ERROR_INVALID_VALUE) from cuLogsDumpToMemory
```

如果不使用错误日志管理，该调用只会返回 `CUDA_ERROR_INVALID_VALUE`。调用 `cuGetErrorString` 也仅能获得通用的描述 `invalid argument`，而无法得知具体是哪一个参数无效。

## 4.10.4 API 说明（API Description）

错误日志管理同时通过 CUDA 驱动 API（Driver API）和运行时 API（Runtime API）提供。运行时接口可作用于由运行时 API 和驱动 API 共同生成的全部日志消息；两套接口底层共享同一个日志缓冲区。

### 4.10.4.1 回调注册（Callback Registration）

驱动 API 的回调类型及注册/注销函数如下：

```cpp
typedef void (CUDA_CB *CUlogsCallback)(
    void *data, CUlogLevel logLevel, char *message, size_t length);

CUresult CUDAAPI cuLogsRegisterCallback(
    CUlogsCallback callbackFunc,
    void *userData,
    CUlogsCallbackHandle *callback_out);

CUresult CUDAAPI cuLogsUnregisterCallback(
    CUlogsCallbackHandle callback);
```

对应的运行时 API 回调类型及注册/注销函数如下：

```cpp
typedef void (CUDART_CB *cudaLogsCallback_t)(
    void *data, cudaLogLevel logLevel, char *message, size_t length);

cudaError_t CUDARTAPI cudaLogsRegisterCallback(
    cudaLogsCallback_t callbackFunc,
    void *userData,
    cudaLogsCallbackHandle *callback_out);

cudaError_t CUDARTAPI cudaLogsUnregisterCallback(
    cudaLogsCallbackHandle callback);
```

驱动 API 回调使用 `CU_LOG_LEVEL_ERROR` 表示错误，使用 `CU_LOG_LEVEL_WARNING` 表示警告；对应的运行时 API 枚举值分别为 `cudaLogLevelError` 和 `cudaLogLevelWarning`。在格式化输出中，这两个严重级别分别显示为 `E` 和 `W`。

CUDA 会将 `userData` 原样传递给回调函数而不做任何修改。`callback_out` 参数为可选项，但如果应用程序后续需要注销该回调，则必须保留返回的句柄。

回调函数会接收到消息正文及其显式字节长度 `length`。回调接收到的消息**不包含**格式化文件输出与转储输出中附加的时间戳（`Time`）、线程 ID（`TID`）、来源（`Source`）及严重级别（`Severity`）前缀。除非 API 参考文档明确作出保证，否则应用程序不应依赖特定的回调执行线程或调用时机。

### 4.10.4.2 迭代器与日志转储（Iterators and Log Dumps）

日志迭代器（Log Iterator）用于标识内部缓冲区中的某个位置。调用 `cuLogsCurrent` 或 `cudaLogsCurrent` 会将迭代器设置为缓冲区的当前末尾位置，因此后续使用该迭代器执行转储时，只会返回在该时间点之后新生成的消息。

驱动 API 函数如下：

```cpp
CUresult CUDAAPI cuLogsCurrent(
    CUlogIterator *iterator_out, unsigned int flags);

CUresult CUDAAPI cuLogsDumpToFile(
    CUlogIterator *iterator,
    const char *pathToFile,
    unsigned int flags);

CUresult CUDAAPI cuLogsDumpToMemory(
    CUlogIterator *iterator,
    char *buffer,
    size_t *size,
    unsigned int flags);
```

对应的运行时 API 函数如下：

```cpp
cudaError_t CUDARTAPI cudaLogsCurrent(
    cudaLogIterator *iterator_out, unsigned int flags);

cudaError_t CUDARTAPI cudaLogsDumpToFile(
    cudaLogIterator *iterator,
    const char *pathToFile,
    unsigned int flags);

cudaError_t CUDARTAPI cudaLogsDumpToMemory(
    cudaLogIterator *iterator,
    char *buffer,
    size_t *size,
    unsigned int flags);
```

所有获取当前位置（`Current`）和转储（`Dump`）函数中的 `flags` 参数均为将来扩展保留，目前必须传入 `0`。

下面的运行时 API 示例先标记当前日志末尾，随后仅转储在该标记点之后生成的新消息：

```cpp
#include <cstdio>
#include <cuda_runtime_api.h>

cudaError_t printNewCudaLogs()
{
    cudaLogIterator iterator;
    cudaError_t status = cudaLogsCurrent(&iterator, 0);
    if (status != cudaSuccess) {
        return status;
    }

    int deviceCount;
    status = cudaGetDeviceCount(&deviceCount);
    cudaError_t deviceCountStatus = status;

    char buffer[25600];
    size_t size = sizeof(buffer);
    status = cudaLogsDumpToMemory(&iterator, buffer, &size, 0);
    if (status != cudaSuccess) {
        return status;
    }
    if (size != 0) {
        std::fwrite(buffer, 1, size, stderr);
    }
    return deviceCountStatus;
}
```

中间夹杂的 CUDA 调用依然需要按照常规方式检查和处理其返回码。该示例旨在演示如何利用迭代器划定一段日志消息窗口，并不要求刻意构造非法的 CUDA 调用。示例中的定长数组采用了文档规定的最大转储容量 25,600 字节。

### 4.10.4.3 转储行为（Dump Behavior）

如果传入的 `iterator` 为空指针（`NULL`），转储操作会请求当前内部缓冲区中保留的全部条目。如果提供了有效的迭代器，转储将从该迭代器指向的位置开始。一次成功的转储完成后，CUDA 会自动将传入的迭代器推进至当前日志末尾。

内部缓冲区最多保留 100 条日志条目。如果请求的消息已被覆盖而不再保留，CUDA 会在输出中添加一条提示截断的通知，并返回缓冲区中仍然可用的条目。

`cuLogsDumpToMemory` 和 `cudaLogsDumpToMemory` 还遵循以下附加约定：

- 调用前，`size` 指定 `buffer` 的总容量。
- CUDA 会对输出缓冲区添加空字符（`\0`）终止。各条日志记录之间以换行符（`\n`）分隔，而非以空字符分隔。
- 一个 25,600 字节的输出缓冲区足以容纳内部缓冲区中保留的全部日志数据。
- 调用成功时，`size` 被更新为实际写入的字节数，**不包含**末尾的空终止字符（`\0`）。
- 如果没有可转储的消息，函数返回成功，并将 `size` 设为 `0`。
- 如果缓冲区只能容纳部分而非全部请求的消息，CUDA 会在开头附加一条截断通知，丢弃放不下的最旧消息，并在输出中保留最新的消息。
- 如果缓冲区连任何一条消息都无法容纳，函数返回 `CUDA_ERROR_INVALID_VALUE` 或 `cudaErrorInvalidValue`，并将 `size` 设为 `0`。

## 4.10.5 局限性与已知问题（Limitations and Known Issues）

- 当内部缓冲区达到 100 条记录的上限时，CUDA 会覆盖最旧的条目。
- 目前并非所有 CUDA API 都已支持生成描述性日志消息，覆盖范围仍在持续扩展中。
- 在实际生成第一条日志消息之前，CUDA 不会校验 `CUDA_LOG_FILE` 指定的目标路径是否有效。
- 日志消息未做本地化翻译；CUDA 仅以美式英语（US English）提供日志文本。
