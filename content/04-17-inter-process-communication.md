由不同主机进程管理的多块 GPU 之间的通信，通过进程间通信（Interprocess Communication，IPC）API 与支持 IPC 共享的显存缓冲区来实现：程序先创建可跨进程传递的句柄（Process-Portable Handle），随后在目标进程中使用该句柄获取指向对端 GPU 设备显存的进程局部设备指针（Process-Local Device Pointer）。

由某个主机线程创建的任何设备显存指针或事件句柄（Event Handle），都可以被**同一进程内**的任何其他线程直接引用。然而，设备指针或事件句柄在创建它们的进程之外并不合法，因此无法被属于不同进程的线程直接引用。为了跨进程访问设备显存与 CUDA 事件，应用程序必须使用 **CUDA 进程间通信（IPC）API** 或**虚拟内存管理（Virtual Memory Management，VMM）API** 来创建可跨进程传递的句柄，并通过标准主机操作系统 IPC 机制（例如进程间共享内存或文件）将其共享给其他进程。一旦这些可跨进程传递的句柄在进程间完成交换，接收方必须通过 CUDA IPC 或 VMM API 从句柄中获取进程局部设备指针；此后，这些进程局部设备指针的使用方式便与单进程内的普通设备指针完全相同。

这种用于单节点、单一操作系统实例内 IPC 的可移植句柄方法，同样适用于多节点 NVLink 互联集群中各 GPU 之间的点对点（Peer-to-Peer）通信。在多节点场景下，参与通信的 GPU 由分别运行在各集群节点独立操作系统实例中的进程所管理，因此需要在操作系统实例之上引入额外一层抽象。多节点点对点通信通过在多节点 GPU 对端之间创建并交换所谓的**织物句柄**（“Fabric” Handle）来实现，随后在对应多节点 Rank 的各个参与进程与操作系统实例中，由该织物句柄获取进程局部设备指针。

关于建立与交换可跨进程、跨节点及跨操作系统实例传递的句柄，并借此获取用于 GPU 通信的进程局部设备指针的具体 API，请参阅下文（单节点 CUDA IPC）以及第 4.18 节“虚拟内存管理（Virtual Memory Management）”。

<div class="callout" markdown="1">
**注意（Note）**

- 在用于进程间通信时，CUDA IPC API 与虚拟内存管理（VMM）API 各自具有不同的优势与局限性。
- 传统 CUDA IPC API 目前**仅在 Linux 平台上受支持**。
- CUDA 虚拟内存管理（VMM）API 允许在显存分配时以单次分配（Per-Allocation）为粒度精确控制对端可访问性与共享属性，但要求使用 **CUDA Driver API**。
</div>

## 4.17.1. 使用传统进程间通信 API 实现 IPC

为了在多个进程之间共享设备显存指针和事件，应用程序可以使用传统 CUDA 进程间通信 API（完整函数原型与错误码详见《CUDA Runtime API Reference Manual》）。该 IPC API 允许应用程序调用 `cudaIpcGetMemHandle()` 为指定的设备显存指针获取一个 IPC 句柄；随后，应用程序可通过标准主机操作系统 IPC 机制（例如进程间共享内存、管道、套接字或文件）将该 CUDA IPC 句柄传递给另一个进程；接收方调用 `cudaIpcOpenMemHandle()`，利用该 IPC 句柄检索出一个在当前进程地址空间内有效的设备指针。当共享使用完毕时，接收方应调用 `cudaIpcCloseMemHandle()` 解除映射并释放句柄引用。CUDA 事件句柄可通过类似的入口函数（`cudaIpcGetEventHandle()` 与 `cudaIpcOpenEventHandle()`）实现跨进程共享。

使用 CUDA IPC API 的一个典型场景是：单个主进程（Primary Process）生成一批输入数据并写入设备显存，随后将其显存 IPC 句柄分发给多个从属进程（Secondary Processes），使所有从属进程无需重新生成或拷贝数据即可直接访问同一份设备显存数据。

### 传统 CUDA IPC 核心入口点速览

下表汇总了传统 Runtime IPC API 中用于跨进程共享设备显存与 CUDA 事件的核心函数：

| 函数接口 | 调用方 | 功能与关键约束 |
| --- | --- | --- |
| `cudaIpcGetMemHandle(cudaIpcMemHandle_t *handle, void *devPtr)` | 导出进程（Exporter） | 为 `cudaMalloc()` 分配的设备指针生成 64 字节不透明句柄 `cudaIpcMemHandle_t`，可通过任意字节通道传递给同节点其他进程 |
| `cudaIpcOpenMemHandle(void **devPtr, cudaIpcMemHandle_t handle, unsigned int flags)` | 导入进程（Importer） | 将 IPC 句柄映射为本进程有效的设备指针；`flags` 须设为 `cudaIpcMemLazyEnablePeerAccess`（按需启用 P2P 访问） |
| `cudaIpcCloseMemHandle(void *devPtr)` | 导入进程（Importer） | 关闭先前通过 `cudaIpcOpenMemHandle()` 打开的设备指针映射并递减底层物理显存的引用计数 |
| `cudaIpcGetEventHandle(cudaIpcEventHandle_t *handle, cudaEvent_t event)` | 导出进程（Exporter） | 为 CUDA 事件导出 64 字节跨进程事件句柄；该事件创建时必须指定 `cudaEventInterprocess \| cudaEventDisableTiming` 标志 |
| `cudaIpcOpenEventHandle(cudaEvent_t *event, cudaIpcEventHandle_t handle)` | 导入进程（Importer） | 将跨进程事件句柄打开为本进程可用的 `cudaEvent_t`，可用于跨进程 `cudaStreamWaitEvent()`、`cudaEventQuery()` 或 `cudaEventSynchronize()` |

<div class="callout" markdown="1">
**注意（Note）**

1. **平台限制**：传统 CUDA IPC API **仅在 Linux 平台上受支持**。
2. **统一内存限制**：传统 CUDA IPC API **不支持**由 `cudaMallocManaged()` 分配的托管显存（Managed Memory）。
3. **版本一致性**：使用 CUDA IPC 相互通信的各个应用程序应当使用**相同版本的 CUDA 驱动与运行时**（Driver & Runtime）进行编译、链接与运行。
4. **子分配（Sub-Allocation）与信息泄露风险**：出于性能优化的考虑，`cudaMalloc()` 分配的缓冲区可能是从一块更大的底层显存块中切分出来的子分配（Sub-Allocation）。在此情况下，CUDA IPC API 会共享**整个底层显存块**，这可能导致位于同一底层显存块中的其他子分配一并暴露给对端进程，从而引发潜在的跨进程信息泄露（Information Disclosure）。为避免这一行为，强烈建议**仅共享大小按 2 MiB 对齐的显存分配**。
5. **嵌入式 Tegra / L4T 平台限制**：在计算能力（Compute Capability）为 7.x 及以上的 L4T（Linux for Tegra）与嵌入式 Linux Tegra 设备上，**仅支持 IPC 事件共享 API**，**不支持 IPC 显存共享 API**。
</div>

## 4.17.2. 使用虚拟内存管理 API 实现 IPC

CUDA 虚拟内存管理（Virtual Memory Management，VMM）API 支持创建具备 IPC 共享能力的显存分配；借助与特定操作系统绑定的 IPC 句柄数据结构，VMM API 能够跨多种操作系统提供统一且安全的跨进程显存共享能力。

与传统 CUDA IPC 相比，现代 CUDA 提供了两种基于可共享句柄（Shareable Handle）的演进机制，分别对应 Driver API 的底层虚拟内存管理（详见第 4.18 节）与 Runtime/Driver API 的流序内存池（Stream-Ordered Memory Pools，详见第 4.3 节）：

### 1. VMM 可共享句柄类型（Driver API）

在调用 `cuMemCreate()` 分配物理显存句柄（`CUmemGenericAllocationHandle`）时，开发者可通过 `CUmemAllocationProp::requestedHandleTypes` 显式声明该物理块允许导出的句柄类型，随后调用 `cuMemExportToShareableHandle()` 导出句柄，并在接收进程调用 `cuMemImportFromShareableHandle()` 导入后再通过 `cuMemAddressReserve()`、`cuMemMap()` 与 `cuMemSetAccess()` 建立本地虚拟地址映射：

| 句柄类型枚举 | 句柄数据结构 | 适用平台与作用域 | 主机侧句柄传递方式与前置条件 |
| --- | --- | --- | --- |
| `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR` | Linux 文件描述符（`int`） | Linux 单节点跨进程 | 必须通过操作系统内核支持的 FD 传递机制（如 Unix Domain Socket 的 `SCM_RIGHTS` 辅助数据或 `pidfd_getfd`）传递，不可直接发送整数值 |
| `CU_MEM_HANDLE_TYPE_WIN32` | Windows NT 句柄（`HANDLE`） | Windows 单节点跨进程 | 通过 Windows `DuplicateHandle()` 或命名对象机制在进程间复制句柄 |
| `CU_MEM_HANDLE_TYPE_WIN32_KMT` | Windows KMT 句柄（`D3DKMT_HANDLE`） | Windows 单节点跨进程 | 可直接跨进程传递但安全性低于 NT 句柄（不推荐用于跨安全边界场景） |
| `CU_MEM_HANDLE_TYPE_FABRIC` | 织物句柄（`CUmemFabricHandle`） | Linux 单节点及多节点 NVLink 织物（MNNVL，CUDA 12.4+） | 纯字节结构，可通过任意带外通道（MPI、TCP 套接字、RDMA 等）传递；需设备支持 `CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED` 且宿主机启用 **NVIDIA IMEX** 守护进程与 IMEX 通道 |

### 2. 流序内存池 IPC（Stream-Ordered Memory Pool IPC）

对于使用 `cudaMallocAsync()` 的动态流序显存分配，传统 `cudaIpcGetMemHandle()` 无法直接生效，且设备默认内存池（Default Memory Pool）不支持 IPC。应用程序需通过 `cudaMemPoolCreate()` 显式创建指定 `handleTypes`（如 `cudaMemHandleTypePosixFileDescriptor` 或 `cudaMemHandleTypeFabric`）的显式内存池，并采用**两阶段导出/导入流程**：

1. **共享内存池访问权限**：导出方调用 `cudaMemPoolExportToShareableHandle()` 获取底层 OS 句柄或 Fabric 句柄并传递给接收方；接收方调用 `cudaMemPoolImportFromShareableHandle()` 创建导入内存池对象，借此建立进程间的安全访问边界。
2. **共享池内具体分配指针**：对于池内通过 `cudaMallocFromPoolAsync()` 分配的具体缓冲区，导出方调用 `cudaMemPoolExportPointer()` 生成轻量级指针导出数据 `cudaMemPoolPtrExportData`（可直接通过常规字节通道发送），接收方调用 `cudaMemPoolImportPointer()` 将其还原为本进程内可用的设备指针，无需为每次张量分配重复传递 OS 文件描述符。
