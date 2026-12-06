本节系统介绍 CUDA 底层面向大规模 NVLink 计算织物（NVLink Fabric）的**计算织物传输**（Compute Fabric Transport）编程模型。该模型以**逻辑端点**（Logical Endpoint）为核心抽象，为通信库及高性能定制通信核函数提供跨节点、资源导向（Resource-Centric）、显式完成状态与线程级错误报告的异步 GPU 间通信能力。

计算织物传输通过 NVLink 织物为通信库（例如 NCCL 和 NVSHMEM，通过 NCCL Device API 与 NVSHMEM 接口）提供大规模 GPU 间通信支持。当现有通信库能够匹配所需的通信模式时，绝大多数开发者仍应优先使用这些库。计算织物传输主要面向编写此类通信库的开发者，或需要针对通信库未能很好涵盖的通信模式进行细粒度控制的高级应用程序。定制通信核函数的作者也可以在需要比 NCCL 和 NVSHMEM 设备端 API 更直接的底层访问能力时，将织物操作（Fabric Operations）与这些设备端 API 结合使用。

单播（Unicast）与多播（Multicast）内存共享 API 允许应用程序将远端物理内存映射到本地虚拟地址空间中，从而跨 NVLink 织物访问对端 GPU 显存。一旦对端显存分配完成映射并授予访问权限，核函数即可像访问本地内存一样，使用普通的加载（Load）和存储（Store）指令（以及面向多播映射的 `multimem` 指令）对其进行读写。这一模型既是*地址导向*（address-centric）的，也是*内存导向*（memory-centric）的：共享的基本单位是虚拟地址到物理内存的映射关系，核函数在对端触及的每一个字节，都必须能通过发起进程所预留并映射的虚拟地址来寻址。

在大规模 NVLink 织物上，这种模型存在两项根本局限，两者都会直接影响应用程序的编写方式：

1. **虚拟地址缺乏错误传播通道**：当核函数向对端虚拟地址发出加载或存储指令时，硬件要么返回数据，要么触发内存错误（Memory Fault）——不存在任何可供发起线程检查的中间结果，使得代码无法以编程方式检测并处理故障。在超大规模织物系统中，丢包（Packet Loss）或链路复位（Link Reset）等瞬态错误是有可能发生的；当系统规模达到一定程度时，这些故障就成为弹性容错应用设计必须面对的现实问题。在远端访问期间遭遇织物错误通常会直接导致访问故障（Fault）甚至终止整个进程，而 GPU 核函数对此无计可施——既无法重试（Retry），也无法重路由（Reroute）。
2. **虚拟地址只能命名内存**：映射本质上是基于物理内存定义的，因此织物上任何非内存类型的资源都完全无法通过虚拟地址映射来访问。

计算织物传输为通过 NVLink 织物互连的 GPU 提供了一种互补的、*资源导向*（resource-centric）的模型。应用程序不再需要将对端显存导入本地虚拟地址空间，而是创建一个**逻辑端点（Logical Endpoint）**：一个具名的传输对象，用于表示可通过织物访问的资源。每个逻辑端点由一个 32 位整数——**逻辑端点 ID（Logical Endpoint Id）**——来标识；其内部的目标位置则由该 ID 与一个 64 位偏移量（Offset）共同命名，而非虚拟地址。由于该 ID 命名的是资源本身，这一模型在架构上并不局限于内存（尽管目前内存是逻辑端点所暴露的唯一资源类型）。

此外，当所有者更改端点背后的支撑内存（Backing Memory）时，对端已导入的端点依然保持有效。对端导入的是端点本身，并将其关联到自身预留的某个逻辑端点 ID 上，而非导入所有者的具体物理内存分配。因此，所有者可以在本地重新绑定（Rebind）以扩容、缩容或替换端点背后的缓冲区，而对端无需重新导入端点，只需继续使用其本地端点 ID 即可。不过，所有者与对端在重新绑定前后仍必须进行同步，以确保对端不会在所有者重新绑定新内存的窗口期内访问该端点；此外，发起落在当前已绑定范围之外的操作属于未定义行为（Undefined Behavior）。相比之下，VMM IPC 导入映射的是某一具体的内存分配对象，因此一旦所有者端调整该分配的大小，对端就必须重新导入并映射新的分配。

一旦逻辑端点完成创建、共享给需要的对端并绑定了底层资源，设备端代码即可针对对端的逻辑端点 ID 与偏移量发起异步织物操作——包括写入（Put）、读取（Get）、原子操作（Atomics）以及规约（Reductions）。与面向已映射对端地址的加载/存储不同，织物操作会显式报告完成状态（Completion Status），供发起代码检查。一旦发生故障，应用程序可以执行重试、重路由或其他恢复动作，而不必导致整个进程异常终止。[^1]

## 4.19.1. 先决条件与适用范围

使用逻辑端点需满足以下前提条件：

- **CUDA Driver API**：逻辑端点相关 API 属于底层的 CUDA Driver API。
- **NVLink 织物连通性与设备支持**：参与通信的各 GPU 必须能够通过 NVLink 织物彼此可达。设备是否支持逻辑端点取决于 GPU 架构、驱动程序版本以及系统配置，因此应用程序应当通过查询 4.19.2.2 节所述的设备属性来判断支持情况，而不应仅凭所安装的硬件型号自行推断。
- **IMEX 守护进程与通道**：跨进程共享逻辑端点使用织物 IPC 句柄（Fabric IPC Handles），这要求 **NVIDIA IMEX 守护进程（Internode Memory Exchange Daemon）**处于运行状态，并且已正确配置 IMEX 通道（IMEX Channels）。

逻辑端点既可以在同一物理节点内的进程间共享，也可以在**同一 NVLink 织物（多节点 NVLink，MNNVL）内的不同物理节点进程间**共享。其织物 IPC 句柄机制与虚拟内存管理（VMM）API 所使用的机制类似。关于织物句柄与 IMEX 通道的更多底层机制，可参阅指南中的「虚拟内存管理（Virtual Memory Management）」章节。

<div class="callout" markdown="1">
**关联背景说明：MNNVL、IMEX 域隔离与 VMM / 多播对象基础**
本节 API 构建在 CUDA 多节点 NVLink（Multi-Node NVLink，MNNVL）基础设施之上，并与 VMM 织物共享及多播共享机制共享同一套控制平面基础设施：
1. **IMEX 守护进程与安全隔离**：在 MNNVL 集群中，每个计算节点运行 `nvidia-imex` 守护进程，并由集群管理器分配共享密钥与隔离的 **IMEX 域（IMEX Domain）**及通道设备（`/dev/nvidia-caps-imex-channels/`）。只有同属一个 IMEX 域且拥有对应 IMEX 通道权限的进程才能导入彼此导出的织物句柄，从而在多租户作业间实现硬件与控制面双重隔离。
2. **VMM 织物句柄（`CU_MEM_HANDLE_TYPE_FABRIC`）**：传统地址导向的跨节点共享通过 `cuMemCreate` 请求 `CU_MEM_HANDLE_TYPE_FABRIC` 分配物理显存，再经 `cuMemExportToShareableHandle` / `cuMemImportFromShareableHandle` 交换句柄并映射为本地虚拟地址；而本节中绑定到可共享逻辑端点的支撑物理内存同样需要具备 `CU_MEM_HANDLE_TYPE_FABRIC` 外部可共享属性。
3. **VMM 多播对象与 NVLS（NVLink SHARP）**：传统多播内存共享通过 `cuMulticastCreate` 创建多播对象并将各设备物理显存绑定至 NVSwitch 网内规约引擎（NVLS SHARP），再通过 `multimem` 指令执行硬件广播与网内规约；本节的**多播逻辑端点**（`CU_LOGICAL_ENDPOINT_TYPE_MULTICAST`）正是其在计算织物传输模型中的对应抽象。
</div>

## 4.19.2. 预备知识

以下定义确立了本节后续内容所使用的核心对象与操作原语。

### 4.19.2.1. 核心定义

**逻辑端点 ID（Logical Endpoint Id）：**逻辑端点 ID（`CUlogicalEndpointId`）是一个 32 位无符号整数，用于在单个进程内部命名某个逻辑端点。端点 ID 是**进程局部（Process-Local）**的：每个进程通过 `cuLogicalEndpointIdReserve` 预留一段属于自己的 ID 范围，并自行决定将哪一个已预留的 ID 关联到给定的端点。织物操作通过该 ID 加上偏移量来寻址目标端点。单个端点 ID 仅命名一个端点，但多个 ID 可以同时命名同一个端点（别名）。端点 ID 通过 `cuLogicalEndpointCreate` 或 `cuLogicalEndpointImport` 与端点建立关联；在调用 `cuLogicalEndpointIdRelease` 释放端点 ID 之前，必须先通过 `cuLogicalEndpointDestroy` 解除该关联。在端点 ID 仍关联着某个端点时将其释放属于未定义行为。已释放的 ID 可在后续预留中被重新分配。4.19.6 节详细阐述了逻辑端点 ID 的完整生命周期。

**逻辑端点（Logical Endpoint）：**逻辑端点是一个传输对象，表示可通过 NVLink 织物访问的资源，对外暴露为一段有界的偏移量空间（Bounded Offset Space）。创建端点会分配用于路由发往该端点的织物操作所需的底层资源。随后，应用程序必须显式地将目标资源绑定到该端点偏移量空间的一个或多个区间上。织物操作使用与之关联的端点 ID 以及该空间内的偏移量来命名目标。当进程调用 `cuLogicalEndpointCreate` 创建端点或调用 `cuLogicalEndpointImport` 导入对端端点时，该端点便与一个已预留的 ID 建立了关联。在显式解绑资源之前直接销毁端点关联会自动解绑这些资源，但**不会**销毁资源本身；然而，在资源尚未从端点解绑之前就销毁底层资源属于未定义行为。4.19.3 节概述了端点的生命周期。

**单播逻辑端点（Unicast Logical Endpoint）：**单播逻辑端点表示一个点对点（Point-to-Point）传输目标。它在创建时指定唯一的所有者设备（Owner Device），端点所绑定的内存驻留在该所有者设备上。对端设备通过针对该端点 ID 发起 Put 或 Get 操作，将数据写入所有者已绑定的内存或从中读取数据。

**多播逻辑端点（Multicast Logical Endpoint）：**多播逻辑端点表示一个在每个偏移量处暴露多个资源的传输目标。在绑定自身资源之前，每个参与进程都必须先将其设备添加到该多播端点中，随后再将本地资源绑定到该端点。这些绑定共同为团队中的每个成员创建了一个副本（Replica）。针对该多播端点发起的织物操作将访问每个副本中对应的同一偏移量位置。多播逻辑端点是「多播内存共享（Multicast Memory Sharing）」章节中所述 VMM 多播对象在计算织物传输模型中的对应物。

**计算织物传输句柄（Compute Fabric Transport Handle）：**计算织物传输句柄是传统虚拟内存指针的资源导向替代品。它由一对「逻辑端点 ID + 偏移量」构成：逻辑端点 ID 在 NVLink 织物上选定目标（单播端点的所有者设备，或多播团队），而偏移量选定该目标已绑定内存中的具体位置。织物操作使用该句柄替代对端虚拟地址。

**逻辑端点团（Logical Endpoint Clique）：**逻辑端点团（Clique）是一组动态的 GPU 集合，集合内的设备在满足特定能力级别的前提下，能够通过计算织物传输操作彼此互达。*团类型（Clique Type）*描述所需的能力级别，共有两种逻辑端点团类型：`CU_CLIQUE_TYPE_UNICAST_LOGICAL_ENDPOINT` 与 `CU_CLIQUE_TYPE_MULTICAST_LOGICAL_ENDPOINT`。*团 ID（Clique Id）*是一个 32 位整数，用于命名这一动态 GPU 集合。如果尝试将逻辑端点导入到与导出设备不属于同一个团的设备上，导入将失败；如果尝试向多播逻辑端点添加不属于同一个团的设备，创建/添加也将失败。单个设备可以同时属于多个团。程序可使用 `cuDeviceGetCliqueCount` 和 `cuDeviceGetCliqueInfo` 查询设备所属的团信息。

**端点绑定（Endpoint Binding）：**端点绑定是指在逻辑端点的偏移量空间区间与应用程序提供的物理内存分配之间建立映射关联。应用程序既可以通过已映射的虚拟地址调用 `cuLogicalEndpointBindAddr` 进行绑定，也可以通过物理分配句柄调用 `cuLogicalEndpointBindMem` 进行绑定。织物操作仅对已绑定的端点区间有效，且所有绑定必须满足端点的对齐与尺寸限制（详见 4.19.8 节与 4.19.6.1 节）。

所有织物操作均为**异步（Asynchronous）**操作：发起操作仅启动传输本身，其完成状态与错误信息会通过各操作所配置的完成机制显式上报（详见 4.19.10 节）。

**写入与读取操作（Put and Get Operations）：**Put 和 Get 是计算织物传输提供的基础数据搬运原语。Put 操作将数据从发起 GPU 搬运到目标逻辑端点；其多播变体 `cuda::ptx::fabric_try_put_multimem` 对多播逻辑端点执行广播，将源数据写入每个副本对应的偏移量处。Get 操作则将数据从目标逻辑端点搬运到发起 GPU。在两个方向上，远端目标均由逻辑端点 ID 与偏移量标识而非对端虚拟地址，远端内存分配无需映射到发起进程的虚拟地址空间中。

**规约与拉取规约操作（Reduction and Pull-Reduction Operations）：**规约操作（*red*）使用指定规约算子，将来自发起 GPU 的数据与目标逻辑端点处的数据合并。拉取规约操作（*pull_red*）从目标多播逻辑端点读取数据，使用规约算子跨多播团队的所有副本合并数值，并将合并结果返回给发起 GPU——它是 `multimem.ld_reduce` 指令在计算织物传输模型中的对应原语。

**原子操作（Atomic Operations）：**原子操作（*atom*）在目标逻辑端点上执行原子的读-改-写（Read-Modify-Write）操作。它读取目标原始值，用新值覆写该位置，并将**原始值**返回给发起端（相比之下，规约操作不返回原始值）。用于计算新值的算子包括 `add`、`min`、`max`，以及按位 `and`、`or`、`xor`。交换（Exchange）操作直接存入用户提供的值；比较并交换（Compare-and-Swap，CAS）仅当目标位置保存着预期的比较值时才存入新值。

**计数操作（Counted Operation）：**计数操作是一种特殊的织物操作：当数据抵达目标端时，硬件会自动将目标端的一个字节计数器按实际写入目标的字节数递增。接收方只需等待该计数器达到*预期字节数（Expected Byte Count）*后再消费数据即可。在计数器达到预期字节数之前，接收方并不知道具体哪些字节已经写入完毕；一旦计数器达到预期字节数，接收方即可安全地消费整块数据。该计数器在端点内存中必须满足 **256 字节边界对齐**。使用计数操作时，端点创建必须显式启用计数操作支持标志（`CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS`），且应用程序在使用该能力前必须先查询设备支持属性（`CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_COUNTED_OPS_SUPPORTED`）。

**完成状态与错误报告（Completion Status and Error Reporting）：**每项织物操作均由一个*完成对象（Completion Object）*进行追踪，该对象在操作完成时发出信号并记录操作状态。等待该对象可以得知被追踪的操作是全部成功完成，还是发生了织物错误。一旦上报失败，应用程序可以查询详细的逐操作错误状态，从而执行重试、重路由或其他恢复流程，而不会导致进程直接崩溃。[^1]

由于织物操作的写入更新在网络上是**乱序抵达（Delivered Out of Order）**的，即使接收方观测到目标区域的某个位置已被写入（例如目标缓冲区的最后一个字节），也绝不意味着其余部分的传输已经落地。不仅如此，**即使观测到目标区域的所有字节都已写入，也不代表该操作已经成功完成、目标资源可以被复用**——例如，如果确认响应包在网络上丢失，发送端（生产者）会收到错误状态并触发操作重试。因此，应用程序必须显式等待完成对象并检查其上报状态，方可将操作视为真正完成（详见 4.19.10 节）。

### 4.19.2.2. 查询设备支持能力

由于逻辑端点 API 的可用性取决于 GPU 架构、驱动程序和系统配置，应用程序在使用前必须显式查询各项支持属性。下列设备属性分别描述各项独立能力，应用程序应按需精确查询其拟使用的特性。

**单播逻辑端点支持（Unicast Logical Endpoint Support）**

查询设备是否支持单播逻辑端点：

```cpp
int unicastSupported = 0;
cuDeviceGetAttribute(&unicastSupported,
                     CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_SUPPORTED,
                     device);
if (unicastSupported != 0) {
    // `device` supports unicast logical endpoints
}
```

**多播逻辑端点支持（Multicast Logical Endpoint Support）**

查询设备是否支持多播逻辑端点：

```cpp
int multicastSupported = 0;
cuDeviceGetAttribute(&multicastSupported,
                     CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_MULTICAST_SUPPORTED,
                     device);
if (multicastSupported != 0) {
    // `device` supports multicast logical endpoints
}
```

**逻辑端点 IPC 句柄支持（Logical Endpoint IPC Handle Support）**

在导出或导入端点之前，查询设备支持的逻辑端点 IPC 句柄类型。该属性返回 `CUlogicalEndpointIpcHandleType` 值的位掩码。以下代码检查是否支持用于逻辑端点的织物 IPC 句柄类型：

```cpp
int supportedHandleTypes = 0;
cuDeviceGetAttribute(
    &supportedHandleTypes,
    CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_SUPPORTED_HANDLE_TYPES,
    device);
if ((supportedHandleTypes &
     CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC) != 0) {
    // `device` supports fabric IPC handles for logical endpoints
}
```

**计数操作支持（Counted Operations Support）**

计数操作是一项可选能力。在为端点请求 `CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS` 之前，应查询设备是否支持该特性：

```cpp
int countedOpsSupported = 0;
cuDeviceGetAttribute(&countedOpsSupported,
                     CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_COUNTED_OPS_SUPPORTED,
                     device);
if (countedOpsSupported != 0) {
    // `device` supports counted operations via logical endpoints
}
```

**所有者设备上的单播访问支持（Unicast Access from Owner Device）**

单播端点的所有者设备是在传递给 `cuLogicalEndpointCreate` 的端点属性中指定的。设备属性 `CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_ACCESS_ON_OWNER_DEVICE_SUPPORTED` 指示该所有者设备本身是否能够通过逻辑端点访问自己拥有的单播逻辑端点。若设备不支持此类自访问，所有者设备仍可直接通过虚拟指针访问已绑定的本地内存（事实上，对所有者设备而言，直接指针访问在当前通常具备最佳性能）。除所有者之外的其他设备均可通过与该端点关联的逻辑端点 ID 访问单播端点。

```cpp
int ownerAccessSupported = 0;
cuDeviceGetAttribute(&ownerAccessSupported,
                     CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_ACCESS_ON_OWNER_DEVICE_SUPPORTED,
                     device);
if (ownerAccessSupported != 0) {
    // `device` supports unicast logical endpoint access on the owner device
}
```

## 4.19.3. API 工作流概览

逻辑端点 API 属于底层 CUDA Driver API，其使用遵循结构清晰的生命周期流程。下列步骤概括了完整工作流，后续各小节将逐一深入展开。整个工作流划分为三个阶段：

- **构建阶段（Setup Phase，步骤 1–11）**：验证参与设备属于同一逻辑端点团，预留端点 ID，描述并创建端点，与对端共享端点，确认端点就绪，并在数据搬运开始前分配并绑定支撑内存。
- **使用阶段（Use Phase，步骤 12）**：在设备端核函数中针对目标逻辑端点发起织物操作。
- **清理阶段（Cleanup Phase，步骤 13）**：在所有使用完成后，解绑并销毁端点、释放 ID 范围并释放底层支撑内存。

完整 13 个步骤如下：

1. **验证团成员资格（Verify clique membership）**：按照 4.19.4 节所述，使用 `cuDeviceGetCliqueCount` 和 `cuDeviceGetCliqueInfo` 确认所有参与设备均属于同一逻辑端点团。
2. **预留端点 ID（Reserve ids）**：调用 `cuLogicalEndpointIdReserve` 预留一段逻辑端点 ID 范围。预留操作按进程独立进行，ID 生命周期及复用与释放规则详见 4.19.6 节。
3. **描述端点属性（Describe the endpoint）**：填充 `CUlogicalEndpointProp` 结构体，指定端点类型（单播或多播）、单播的所有者设备或多播的成员数量（group size）、端点尺寸、请求的 IPC 句柄类型（`ipcHandleTypes`）以及所需标志位——例如使用 `CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS` 启用计数操作支持（参见「计数操作」定义）。
4. **查询对齐与尺寸上限（Check alignment and size limits）**：针对拟定的属性调用 `cuLogicalEndpointGetLimits`，获取所需的 `bindAlignment` 与 `maxSize`。`maxSize` 表示当前配置所允许的最大端点尺寸；端点尺寸及全部绑定都必须满足这些约束。
5. **创建端点（Create the endpoint）**：调用 `cuLogicalEndpointCreate`，将上述填充好的 `CUlogicalEndpointProp` 所描述的新端点关联至某个已预留的端点 ID。
6. **共享端点（Share the endpoint）**：使用 `cuLogicalEndpointExport` 将端点导出为织物 IPC 句柄，借助任意跨进程通信（IPC）机制将该句柄发送给需要的对端进程，再由各对端进程调用 `cuLogicalEndpointImport` 导入。**导出和导入端点并不要求端点已经绑定了内存**。
7. **添加设备（仅多播端点，Add devices）**：对于多播端点，每一个参与设备都必须调用 `cuLogicalEndpointAddDevice` 加入多播组。各进程需在本地持有该端点之后添加自己的设备，因此多播端点必须先完成共享，再由各进程分别添加设备。
8. **确认就绪状态（Confirm readiness）**：`cuLogicalEndpointCreate` 和 `cuLogicalEndpointImport` 均为非阻塞调用。使用前必须通过 `cuLogicalEndpointQuery` 确认端点已完全就绪：本地创建的端点需在绑定内存前确认就绪，导入的端点需在核函数对其发起织物操作前确认就绪。
9. **分配支撑内存（Allocate backing memory）**：使用虚拟内存管理 API（`cuMemCreate`）或 `cudaMallocAsync` 分配物理支撑内存。如果端点将被跨进程共享，则其绑定的内存必须支持外部共享（通过已导入的多播端点绑定内存时同样适用此要求）。在创建分配时，应请求织物句柄类型（`CU_MEM_HANDLE_TYPE_FABRIC`）以启用外部共享能力，并使分配尺寸同时满足 `bindAlignment` 与物理分配粒度的倍数要求。本步骤与端点创建相互独立，但两者都必须在绑定之前完成。
10. **绑定内存（Bind memory）**：使用 `cuLogicalEndpointBindMem`（按分配句柄绑定）或 `cuLogicalEndpointBindAddr`（按已映射虚拟地址绑定）将物理内存关联到端点。不能向已导入的*单播*端点绑定内存，但可以向已导入的*多播*端点绑定内存。织物操作仅对已绑定的区间有效。
11. **绑定后同步（Synchronize after binding）**：在任何进程发起织物操作之前，参与进程必须在绑定完成后进行跨进程同步（详见 4.19.8 节）。
12. **使用端点（Use the endpoint）**：启动设备端核函数，针对对端逻辑端点 ID 发起织物操作。
13. **清理资源（Clean up）**：依次解绑内存、销毁端点、释放 ID 范围并释放支撑内存。

## 4.19.4. 验证团成员资格

在发起任何计算织物传输操作之前，必须确保所有参与设备均属于一个支持所需织物操作集合的团（Clique），并且针对特定团类型，所有参与设备都隶属于**同一个团**。否则，这些设备之间将无法通过该类操作在网络上互通。

首先，查询当前设备所属团的数量：

```cpp
  size_t cliqueCount = 0; // not modified if there are errors
  cuDeviceGetCliqueCount(&cliqueCount, cuDevice);
```

随后，查询当前设备所属全部团的详细信息，并找到我们将要使用的团类型所对应的团 ID。本示例使用的是 `CU_CLIQUE_TYPE_UNICAST_LOGICAL_ENDPOINT` 类型的团：

```cpp
  std::vector<CUcliqueInfo> cliqueInfos(cliqueCount);
  cuDeviceGetCliqueInfo(cliqueInfos.data(), &cliqueCount, cuDevice);
  unsigned int localCliqueId = 0;
  bool found = false;
  for (size_t idx = 0; idx < cliqueCount; ++idx) {
    if (cliqueInfos[idx].type == CU_CLIQUE_TYPE_UNICAST_LOGICAL_ENDPOINT) {
      localCliqueId = cliqueInfos[idx].id;
      found = true;
      break;
    }
  }
```

最后，验证所有参与设备在该团类型下拥有完全一致的团 ID：

```cpp
  std::vector<unsigned int> allCliqueIds(numRanks);
  MPI_Allgather(&localCliqueId, sizeof(unsigned int), MPI_BYTE,
                          allCliqueIds.data(), sizeof(unsigned int), MPI_BYTE, MPI_COMM_WORLD);
  for (int i = 0; i < numRanks; i++) {
    if (allCliqueIds[i] != localCliqueId) {
      fprintf(stderr, "Rank %d: Clique id %u does not match expected %u\n", myRank, allCliqueIds[i], localCliqueId);
      return EXIT_FAILURE;
    }
  }
```

## 4.19.5. 创建逻辑端点

创建与导入端点的第一步是确定当前进程总共需要多少个逻辑端点 ID，然后调用 `cuLogicalEndpointIdReserve` 预留一段连续 ID 范围；该调用返回这段范围的起始基址 ID。预留的数量应当足够覆盖该进程即将创建或导入的所有端点。同一预留范围内的各个 ID 所关联的端点可以具有不同属性——例如，应用可以为集群中每个 GPU 预留一个 ID，并额外预留一个 ID 给多播端点。下方示例为每个 Rank 预留了一个 ID：

```cpp
  CUlogicalEndpointId leId = 0;
  cuLogicalEndpointIdReserve(&leId, (uint32_t)numRanks);
```

预留 ID 范围后，即可在创建或导入端点时逐一建立关联：本地创建的端点调用 `cuLogicalEndpointCreate`，远端端点句柄到达后调用 `cuLogicalEndpointImport`。对于每个本地创建的端点，需在 `CUlogicalEndpointProp` 中描述其属性。单播端点需要指定持有其绑定内存的唯一所有者设备，并设置端点类型、请求的 IPC 句柄类型（`ipcHandleTypes`）以及各项标志位（仅在需要时开启计数操作标志）：

```cpp
  CUlogicalEndpointProp endpointProp {};
  endpointProp.type = CU_LOGICAL_ENDPOINT_TYPE_UNICAST;
  endpointProp.unicast = {.device = cuDevice};
  endpointProp.ipcHandleTypes = CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC;
  endpointProp.flags = useCounted ? CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS : CU_LOGICAL_ENDPOINT_FLAG_NONE;
```

端点尺寸在查询到对齐要求与最大尺寸限制后再单独设置（查询与选定尺寸的方法见 4.19.6.1 节）。

通过调用 `cuLogicalEndpointCreate`，即可将已预留的 ID 与上述属性描述的端点关联起来。同时创建本地端点并导入对端端点的进程，通常会按参与者数量每人预留一个 ID，以便用「基址 ID + Rank 号」的方式寻址任意对端。下方代码中，每个 Rank 在 `leId + myRank` 位置创建自身端点：

```cpp
  cuLogicalEndpointCreate(leId + myRank, &endpointProp);
```

`cuLogicalEndpointCreate` 是**非阻塞**的，因此在它返回的那一刻，端点尚未就绪可用。在向其绑定内存之前，必须按照 4.19.7.1 节所述，通过 `cuLogicalEndpointQuery` 确认端点已构造完成。

**多播端点（Multicast Endpoint）：**多播端点遵循相同的基本步骤，区别在于属性描述方式以及必须向组内添加全部参与设备。描述多播端点时，将 `type` 设为 `CU_LOGICAL_ENDPOINT_TYPE_MULTICAST`，并将 `multicast.numDevices` 设为多播组中的设备总数。端点创建并共享后，每个参与设备都必须调用 `cuLogicalEndpointAddDevice` 加入该组。每个进程仅在本地持有该端点后才添加自己的设备——创建者在 `cuLogicalEndpointCreate` 之后添加，各对端在 `cuLogicalEndpointImport` 之后添加。在多播组所有成员全部加入之前，该端点不会进入就绪状态。**多播组成员资格在端点的整个生命周期内是永久不变的。**

## 4.19.6. 逻辑端点 ID 管理

逻辑端点 ID 是一个进程局部名称，其生命周期独立于其所标识的逻辑端点对象本身。任意端点 ID 始终处于以下三种状态之一：

- **未预留（Not reserved）**：该 ID 当前不属于本进程，不能与任何端点关联。调用 `cuLogicalEndpointIdReserve` 可将其转为已预留状态。
- **已预留（Reserved）**：该 ID 归本进程所有，但尚未指向任何端点。使用已预留 ID 调用 `cuLogicalEndpointCreate` 或 `cuLogicalEndpointImport` 会将其与端点关联，转为已关联状态；调用 `cuLogicalEndpointIdRelease` 则将其归还为未预留状态。
- **已关联（Associated）**：该 ID 命名了某个逻辑端点，使用该 ID 发起的织物操作将路由至该端点。调用 `cuLogicalEndpointDestroy` 会移除这一关联，并将该 ID 退回至已预留状态。

`cuLogicalEndpointIdReserve` 预留一段包含 `count` 个端点 ID 的连续区间并返回其起始值 `baseLeId`，即所预留的区间为 `[baseLeId, baseLeId + count)`。`baseLeId` 是输出参数，调用方无法自行指定具体获取哪些编号；若当前没有长度为 `count` 的可用连续区间（例如进程内其他通信库已占用了大量预留 ID），则预留调用将失败。

同一个逻辑端点可以同时关联到多个端点 ID 上——例如既通过 `cuLogicalEndpointCreate` 关联到所有者进程的 ID，又通过 `cuLogicalEndpointImport` 关联到其他 ID。这些 ID 互为同一端点的*别名（Aliases）*，针对其中任何一个 ID 发起的操作都会抵达同一目标。

`cuLogicalEndpointDestroy` 仅移除单个 ID 上的关联；该 ID 随后无需重新预留，即可在后续的创建或导入调用中被重新关联到另一端点。销毁调用同时会解绑本进程通过该 ID 绑定的任何内存。逻辑端点对象本身仅在其**最后一个别名被销毁时**才会被真正释放。

`cuLogicalEndpointIdRelease(baseLeId, count)` 释放区间 `[baseLeId, baseLeId + count)` 中至多 `count` 个 ID。该区间内的每个 ID 都必须处于已预留状态，且此前关联到这些 ID 的所有端点都必须先被销毁。

由于 ID 预留是按进程独立进行的，同一个端点在各个导入进程中不必绑定到相同的 ID 数值。一种简洁实用的工程约定是：每个进程都预留相同数量的 ID（每个参与者占一个），并在本地统一用 `baseLeId + peer` 寻址编号为 `peer` 的对端端点。各进程各自拿到的 `baseLeId` 无需跨进程一致。如果同一对端端点在不同进程中被导入到不同 ID，CUDA 不会检测或报错——维护正确的本地「对端到端点 ID 映射表」完全是应用程序的职责。

### 4.19.6.1. 尺寸上限与对齐约束

端点的对齐要求与最大尺寸限制取决于其具体属性配置，因此必须针对待创建的特定配置显式查询，切勿硬编码假设。调用 `cuLogicalEndpointGetLimits` 可获取给定 `CUlogicalEndpointProp` 对应的这两项约束值：

```cpp
cuuint64_t bindAlignment = 0;
cuuint64_t maxSize = 0;
cuLogicalEndpointGetLimits(&bindAlignment, &maxSize, &prop);
```

端点总尺寸以及每一次绑定的偏移量都必须是所返回 `bindAlignment` 的整数倍。`maxSize` 是单个逻辑端点允许的最大尺寸；如果 `maxSize` 小于 `CUlogicalEndpointProp::size`，应用程序必须将请求缩小至不超过 `maxSize`。为了暴露完整的目标空间，应用程序可以将大缓冲区切分到多个逻辑端点中，每个端点的尺寸不超过 `maxSize`。

用单个物理内存分配覆盖整个逻辑端点是最简单的组织方式，但这并非强制要求。一个端点的偏移量空间同样可以通过多次绑定，映射到多块互不相同甚至物理不连续的内存分配上，只要每一段绑定区间的偏移量与长度均为 `bindAlignment` 的整数倍即可。

## 4.19.7. 共享逻辑端点

与对端共享逻辑端点遵循「导出—传输—导入（Export-Transfer-Import）」三步协议：所有者将端点导出为织物 IPC 句柄，将该句柄传递给需要的对端，各对端再将句柄导入并关联到自身某个已预留且尚未关联的逻辑端点 ID 上。由于共享依赖织物 IPC 句柄，端点绑定的内存必须是外部可共享内存，且运行环境需满足 4.19.1 节所述的织物 IPC 前提条件。

调用 `cuLogicalEndpointExport` 导出端点时，需指定与创建端点属性中 `ipcHandleTypes` 一致的 IPC 句柄类型，从而生成表示该逻辑端点的织物 IPC 句柄 `CUlogicalEndpointFabricHandle`。应用程序可以通过任意自定义的跨进程通信机制（如 MPI、Socket、共享内存等）将该句柄发送给对端，随后各对端调用 `cuLogicalEndpointImport` 导入。导入方可以完全在本地自由选择用于绑定该导入端点的逻辑端点 ID：该 ID 必须已经成功预留且未关联其他端点，但不必与所有者创建端点时使用的 ID 相同。每个设备都可以将同一端点导入到不同的本地 ID，甚至多次导入到多个不同 ID（即允许对同一端点重复导入）。

下方单播点对点示例展示了在环形（Ring）拓扑上共享端点的过程。每个 Rank 导出自己的端点，通过一次 `MPI_Sendrecv` 将自身句柄发往接收邻居（`recvRank`），同时收取发送邻居（`sendRank`）的句柄；随后将该句柄导入到 `leId + sendRank`，供后续向该导入端点的已绑定内存发起织物操作：

```cpp
  // Export our own endpoint to a fabric IPC handle, hand it to the peers that
  // need it, and import each peer's handle to a locally reserved id.
  CUlogicalEndpointFabricHandle localHandle;
  CUlogicalEndpointFabricHandle sendRankHandle;
  cuLogicalEndpointExport(&localHandle, leId + myRank, CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC);
  MPI_Sendrecv(
      &localHandle, sizeof(CUlogicalEndpointFabricHandle), MPI_BYTE, recvRank, 0,
      &sendRankHandle, sizeof(CUlogicalEndpointFabricHandle), MPI_BYTE, sendRank, 0,
      MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  cuLogicalEndpointImport(leId + sendRank, &sendRankHandle, CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC);
```

### 4.19.7.1. 确认端点就绪状态

`cuLogicalEndpointCreate` 与 `cuLogicalEndpointImport` 在请求被驱动受理后会立即返回。在 `cuLogicalEndpointQuery` 报告就绪之前，将逻辑端点 ID 传递给任何要求端点已完全构造的 API，均属于未定义行为。`cuLogicalEndpointQuery` 本身也是非阻塞的：若所查询范围内有*任意* ID 尚未就绪，它返回 0；只有当给定范围内的*所有* ID 都已就绪时，它才返回非零值。因此，实际代码中通常在轮询循环中调用它。

在查询就绪状态之前，必须先预留逻辑端点 ID，并通过 `cuLogicalEndpointCreate` 或 `cuLogicalEndpointImport` 将其与端点关联。对于多播端点，直到所有参与设备都调用 `cuLogicalEndpointAddDevice` 加入多播组之前，端点都不会变为就绪状态——这意味着多进程程序必须先完成多播端点的导出（`cuLogicalEndpointExport`）与跨进程共享、并由各进程添加设备后，才能阻塞等待其就绪。

在逻辑端点上执行下列任意操作之前，必须先调用 `cuLogicalEndpointQuery` 并等待其报告逻辑端点已构造完成：

- 使用 `cuLogicalEndpointBindAddr` 或 `cuLogicalEndpointBindMem` 绑定内存；
- 使用 `cuLogicalEndpointUnbind` 解绑内存；
- 发起任何 `cuda::ptx::fabric_try_*` 设备端织物操作。

以下 API **不要求** `cuLogicalEndpointQuery` 预先报告就绪：

- `cuLogicalEndpointExport`
- `cuLogicalEndpointDestroy`
- `cuLogicalEndpointIdRelease`

虽然这三类 API 不要求端点就绪，但它们各自的其他生命周期前置条件依然必须严格遵守。

## 4.19.8. 绑定内存

逻辑端点本身并不拥有内存。绑定（Binding）操作将端点偏移量空间中的一段区间与物理内存分配建立映射关联，且织物操作仅对已绑定区间有效。绑定是**按设备（Per-Device）**建立的：单播端点的绑定作用于其所有者设备，而多播端点的绑定作用于多播团队中的单个成员设备。

根据应用程序持有内存分配的形式，可以通过以下两种方式之一完成绑定：

- `cuLogicalEndpointBindMem`：按物理分配句柄绑定，使用 `cuMemCreate` 返回的 `CUmemGenericAllocationHandle`。
- `cuLogicalEndpointBindAddr`：按已映射的虚拟地址绑定，例如 `cudaMallocAsync` 返回的指针或通过 `cuMemMap` 映射的地址区间。当前支持绑定的具体内存分配类型请参阅 CUDA 内存管理 API 文档。

<div class="callout" markdown="1">
**注意**：并非所有 CUDA 可访问的内存分配类型都支持绑定到逻辑端点。请查阅 CUDA Driver API 官方文档以确认当前绑定 API 所支持的内存分配类型。
</div>

这两个接口均接收端点 ID、绑定生效的目标设备、端点偏移量空间内的起始偏移、待绑定的内存对象以及绑定尺寸。`cuLogicalEndpointBindMem` 还额外接收指向物理分配内部的 `memOffset` 参数，允许仅绑定该分配句柄的一个子区间。端点偏移量、绑定尺寸以及（针对 `cuLogicalEndpointBindMem` 的）`memOffset` 都必须是 `bindAlignment` 的整数倍，且整个绑定区间必须位于端点总尺寸之内（参见 4.19.6.1 节）。

```cpp
  // Bind the whole backing allocation at endpoint offset 0, by allocation handle.
  cuLogicalEndpointBindMem(leId + myRank, cuDevice, 0, exportHandle, 0, exportSize, 0);
  // No rank may issue an operation until every destination has been bound.
  MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
```

建立初始绑定之后，参与进程必须在任何进程发起织物操作之前进行同步。对于单播端点，每个导入进程都必须在所有者完成支撑内存绑定之后与导出进程同步；对于多播端点，所有参与进程必须等待直至全体成员均完成各自支撑内存的绑定。应用程序可采用任意能建立该先行（Happens-Before）序关系的跨进程同步原语。

由于对端导入的是逻辑端点本身而非所有者的物理内存分配，所有者可以在无需任何对端重新导入端点的情况下，动态替换端点背后的内存：只需调用 `cuLogicalEndpointUnbind` 解绑当前区间，再通过同一个端点 ID 将新的物理分配绑定到该偏移量空间的同一区间即可。所有者与各对端必须在重新绑定前后完成同步，确保没有任何对端在端点处于未绑定状态期间发起操作。发起落在当前已绑定范围之外的操作属于未定义行为。

## 4.19.9. 织物操作

设备端线程通过执行接收**计算织物传输句柄**（即「逻辑端点 ID + 偏移量」二元组）的*织物操作（Fabric Operations）*来访问端点资源。织物操作均为异步操作，因此程序必须显式等待其完成才能观测到操作效果。织物操作均带有 `try_` 前缀，以表明它们**可能会失败**——也就是说，在等待完成后，线程必须检查该操作的完成机制（详见 4.19.10 节）以判断操作是否成功。这一点将织物操作与普通指针访问截然区分开来：普通指针访问的硬件错误会通过直接销毁 CUDA 上下文或整个应用程序进程来上报，想从指针故障中恢复的应用只能在上下文级或进程级处理；而织物操作允许应用程序在**程序线程级（Thread-Level）**捕获并处理错误。

设备端代码通过以下 `cuda::ptx` 指令封装发起织物操作：

| 指令（Instruction） | 操作语义（Operation） |
| --- | --- |
| `cuda::ptx::fabric_try_put` | 向计算织物传输句柄写入数据（Write） |
| `cuda::ptx::fabric_try_get` | 从计算织物传输句柄读取数据（Read） |
| `cuda::ptx::fabric_try_red` | 向计算织物传输句柄执行规约写入（Reduction into） |
| `cuda::ptx::fabric_try_pullred` | 从计算织物传输句柄执行拉取规约（Pull-reduction from） |
| `cuda::ptx::fabric_try_atom` | 在计算织物传输句柄上执行原子读-改-写（Atomic read-modify-write） |

除 `try_atom` 之外，上述所有操作均以 **16 字节为单位**搬运数据，因此传输两端都必须满足 **16 字节对齐**：源端指针与目标端点内的偏移量都必须是 16 字节的整数倍。

下方示例发起一次织物写入（Put）。Put 从共享内存（Shared Memory）缓冲区读取数据，并将其写入目标句柄。多个线程先将输入数据写入共享内存，再调用 `__syncthreads` 与负责发起 Put 的线程同步。由于 Put 通过**异步代理（async-proxy）**读取共享内存，发起线程必须先调用 `cuda::ptx::fence_proxy_async(cuda::ptx::space_shared)`，将通用代理（generic-proxy）对共享内存的写入同步给异步代理。Put 调用接收目标句柄、源缓冲区基址、字节数以及用于追踪完成的 `mbarrier`：

```cpp
    // Make the staged shared-memory source visible to the async proxy before the put reads it.
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    cuda::ptx::fabric_try_put(cuda::ptx::space_shared, cuda::ptx::sem_relaxed,
                              cuda::ptx::scope_sys, putLeId, offset, smemBuf,
                              FABRIC_CHUNK_SIZE, &putBar);
```

该调用指定了若干指令修饰符（Qualifiers），各指令完整支持的访问粒度、内存序模式和作用域均由 PTX ISA 规范定义（参见 PTX ISA 中的 Fabric Instructions 章节）。其中有两个关键机制将该操作与程序其余部分紧密相连：**完成追踪（事务计数）**与**内存序（Memory Ordering）**。

**事务计数（Transaction Count）：**使用 `mbarrier` 追踪完成的织物操作，遵循与 TMA 指针拷贝 `cuda::ptx::cp_async_bulk` 相同的 `mbarrier` 事务记账模型。随着 Put 操作逐步完成，每交付 **16 字节**数据，硬件就会将其 `mbarrier` 的事务计数减 1。当所有预期到达（Arrivals）均已完成且事务计数归零时，该屏障阶段（Barrier Phase）即告完成。需要注意，Put 指令本身不会设置预期事务计数；发起线程必须在提交操作后单独调用 `cuda::ptx::mbarrier_arrive_expect_tx`，在记录一次到达的同时，将预期事务计数增加「字节数除以 16」（即 Put 最终将递减的数量）。而**拉取类操作（Fetching Operations）则采用按字节记账**：`cuda::ptx::fabric_try_get` 和 `cuda::ptx::fabric_try_pullred` 每交付 **1 字节**数据便将事务计数减 1，因此对应的 `cuda::ptx::mbarrier_arrive_expect_tx` 必须传入完整的字节数。4.19.10 节详细说明了 `mbarrier` 的布局要求及织物状态的回读方法。

**计数写入（Counted Put）：**计数 Put 在数据抵达时还会同步递增目标端的字节计数器，使接收方可以直接轮询该计数器后再访问本地数据，无需额外交换一条完成通知消息。以下代码使用 `cuda::ptx::fabric_try_put_counted`（即普通 Put 的 `.counted::bytes` 变体），并传入第二个目标偏移量——计数器在端点内的偏移位置：

```cpp
    // Make the staged shared-memory source visible to the async proxy before the put reads it.
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    cuda::ptx::fabric_try_put_counted(cuda::ptx::space_shared, cuda::ptx::sem_relaxed,
                                      cuda::ptx::scope_sys, putLeId, offset, counterOffset,
                                      smemBuf, FABRIC_CHUNK_SIZE, &putBar);
```

使用计数操作要求端点在创建时开启计数操作支持（`CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS`，参见 4.19.2.2 节），且目标计数器在端点内存中必须按 **256 字节边界对齐**。应用程序可在规划端点支撑内存布局时，将计数器安放在满足对齐要求的区域内。

尽管上述代码仅以 Put 为例，但 Get、规约（Red）以及拉取规约（Pull-Red）均遵循 4.19.10 节描述的相同提交、状态上报与等待序列，仅各自的事务计数单位按上述规则有所区分。

**内存序（Memory Ordering）：**上述示例以 `sys` 作用域下的 `relaxed` 内存序发起织物 Put。一次织物 Put 跨越了三个硬件代理（Proxy）：它通过**织物代理（*fabric-proxy*）**访问远端数据（对计数 Put 而言还包括远端计数器），通过**异步代理（*async-proxy*）**读取 `.shared::cta` 源数据，并通过**通用代理（*generic-proxy*）**更新完成 `mbarrier`。由于 `mbarrier` 是经由通用代理更新的，仅凭 CTA 作用域的屏障等待操作即可观测到传输完成。但是，**与 `cuda::ptx::cp_async_bulk` 不同，观测到织物操作完成并不会自动将织物代理的访问排定在通用代理之前**。在通过通用代理使用指针访问目标内存数据之前，必须显式使用 `cuda::ptx::fence_proxy_generic_fabric_alias` 将织物代理与通用代理进行同步。

仅凭端点 ID 无法获得远端目标的指针访问权，因为导入端点并不会将其绑定的资源映射到导入进程的虚拟地址空间中。因此，下方示例使用一个由发起线程所在设备自行拥有的单播端点：`leId` 为端点 ID，绑定在 `dataOffset` 处的物理内存同时也映射在该设备的虚拟地址空间中，`dataPtr` 指向同一物理位置。

发起 Put 后，线程等待操作完成。在经由通用代理通过 `dataPtr` 读取目标位置之前，该线程必须先以 `cuda::ptx::sem_release`、再以 `cuda::ptx::sem_acquire` 调用 `cuda::ptx::fence_proxy_generic_fabric_alias`——单靠完成等待本身并不足以保证织物代理的写入先于通用代理的指针加载。其中 `waitForSuccessfulCompletion` 代表 4.19.10 节所述的 `mbarrier` 等待与状态检查。初始时目标值为 0，`smemSrcData` 为一个 16 字节的共享内存源缓冲区，其首个 `uint32_t` 元素值为 42。

*示例一：同一线程发起织物写入并通过指针读取（Thread 0）*

```cpp
namespace ptx = cuda::ptx;

ptx::fabric_try_put(
    ptx::space_shared,
    ptx::sem_relaxed,
    ptx::scope_sys,
    leId, dataOffset,
    smemSrcData, 16, &mBar);
ptx::fabric_submit();
ptx::mbarrier_arrive_expect_tx(
    ptx::sem_acquire,
    ptx::scope_cta,
    ptx::space_shared,
    &mBar, 1);
waitForSuccessfulCompletion(&mBar);

// Order the subsequent generic-proxy load after the fabric put.
ptx::fence_proxy_generic_fabric_alias(ptx::sem_release);
ptx::fence_proxy_generic_fabric_alias(ptx::sem_acquire);

assert(*dataPtr == 42);
```

在 `mbarrier` 等待返回之后，Put 传输虽已完成，但织物代理的写入与通用代理的加载之间仍处于无序状态。随后的 Release 与 Acquire 代理栅栏建立了明确的先后序关系，从而保证指针加载必定观测到数值 42。

当一个线程通过织物操作发布数据、而端点所有者设备上的另一个线程通过指针消费已绑定的目标内存时，同样需要这套 Release/Acquire 代理栅栏。在下方示意性的消息传递（Message-Passing）示例中，发送方经由*织物代理*用织物操作先后写入数据和信号标志；接收方经由*通用代理*通过指针轮询标志并读取数据。`dataPtr` 与 `flagPtr` 指向绑定在接收方所拥有端点上的目标内存，初始值均为 0。`smemSrcData` 与 `smemSrcFlag` 均为由四个 `uint32_t` 组成的 16 字节共享内存源，其首个元素分别持有 42 与 1。

*示例二：跨线程消息传递——发送方（Thread 0）*

```cpp
namespace ptx = cuda::ptx;

ptx::fabric_try_put(
    ptx::space_shared,
    ptx::sem_relaxed,
    ptx::scope_sys,
    leId, dataOffset,
    smemSrcData, 16, &mBar);
ptx::fabric_submit();
ptx::mbarrier_arrive_expect_tx(
    ptx::sem_acquire,
    ptx::scope_cta,
    ptx::space_shared,
    &mBar, 1);
waitForSuccessfulCompletion(&mBar);

ptx::fence_proxy_generic_fabric_alias(
    ptx::sem_release);

ptx::fabric_try_put(
    ptx::space_shared,
    ptx::sem_relaxed,
    ptx::scope_sys,
    leId, flagOffset,
    smemSrcFlag, 16, &mBar);
ptx::fabric_submit();
ptx::mbarrier_arrive_expect_tx(
    ptx::sem_acquire,
    ptx::scope_cta,
    ptx::space_shared,
    &mBar, 1);
waitForSuccessfulCompletion(&mBar);
```

*示例二：跨线程消息传递——接收方（Thread 1）*

```cpp
namespace ptx = cuda::ptx;

cuda::atomic_ref<uint32_t,
cuda::thread_scope_system> flag(*flagPtr);

while (flag.load(cuda::memory_order_relaxed) != 1);

// Order the data load after the observed flag update.
ptx::fence_proxy_generic_fabric_alias(
    ptx::sem_acquire);

assert(*dataPtr == 42);
```

在数据 Put 完成后，发送方在发起标志 Put 之前执行 `cuda::ptx::fence_proxy_generic_fabric_alias(cuda::ptx::sem_release)`。当接收方的标志加载观测到该 Put 写入的数值 1 时，接收方便得知发送方已经发布了数据。在消费数据之前，接收方必须执行 `cuda::ptx::fence_proxy_generic_fabric_alias(cuda::ptx::sem_acquire)`，防止后续的数据指针加载被重排到所观测的标志更新之前。发送方的 Release 栅栏与接收方的 Acquire 栅栏配对，共同将发送方的数据 Put 排定在接收方的数据加载之前；在不存在其他写入竞争的情况下，接收方加载必定观测到数值 42。

### 4.19.9.1. 逐线程操作与 Warp 协同操作

每条织物指令都明确定义了其执行粒度（Execution Granularity）。`fabric.try_get`、`fabric.try_get.tensor`、`fabric.try_put`、`fabric.try_put.tensor` 以及 `fabric.try_red` 均为**逐线程（Per-Thread）**操作：每次执行都为发起线程启动一项独立操作。而 `fabric.try_pullred` 属于**Warp 协同（Warp-Collective）**操作：一个 Warp 内的全部 32 条通道（Lanes）必须共同执行该指令。每条指令所需的线程参与规则详见 PTX ISA 规范。

执行粒度仅描述线程如何发起织物操作，完成追踪与执行粒度彼此正交（详见 4.19.10.1 节）。

## 4.19.10. 完成状态与错误报告

织物操作通过其完成对象上报状态。本节讨论的操作均采用位于共享内存中的 `mbarrier` 作为完成对象，从而用同一个 `mbarrier` 同时承载完成通知与状态记录。初始化此类 `mbarrier` 时，必须传入 `cuda::ptx::layout_v1` 调用 `cuda::ptx::mbarrier_init`。`layout_v1` 布局在屏障对象中扩展了用于存放织物操作状态的字段；而默认的 `cuda::ptx::layout_v0` 仅追踪到达计数与事务计数，无法承载织物状态，因此不能用于织物错误报告机制：

```cpp
    cuda::ptx::mbarrier_init(cuda::ptx::layout_v1, &putBar, 1);
```

`cuda::ptx::fabric_try_put` 接收用于追踪该操作的 `mbarrier`。随着操作数据陆续交付，织物引擎（Fabric Engine）会在该屏障上完成相应事务计数并记录操作状态。因此，传输落地的完成信号是由 Put 操作本身的硬件完成路径产生的，而非由发起线程手动发出。

Put 会交付字节，但不会主动告知 `mbarrier` 应当期待多少字节。对于此处展示的逐线程 Put，发起线程需要通过单独一步提供预期计数：先调用 `fabric_submit` 提交操作，使织物引擎开始消费该请求；随后调用 `cuda::ptx::mbarrier_arrive_expect_tx` 记录一次到达，并累加预期事务计数（即操作将交付的数据量，按 16 字节单位计）。每项织物操作都必须在追踪其完成的屏障阶段推进之前完成提交。提交操作后，发起线程要么亲自执行推进该阶段所需的屏障操作（例如 `cuda::ptx::mbarrier_arrive_expect_tx` 或 `cuda::ptx::mbarrier_expect_tx`），要么与执行该屏障操作的其他线程进行同步。发起线程本身不必亲自在屏障上等待，可由其他线程代为等待。一旦所有预期到达均已发生且事务计数降为零，屏障阶段即向前推进，等待调用随之返回。**程序必须在核函数网格（Grid）退出前等待每一项织物操作完成；在网格退出时仍遗留未完成操作属于未定义行为。**

以下代码序列展示了提交该 Put 操作并轮询等待其完成的完整流程：

```cpp
    cuda::ptx::fabric_submit();
    cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_relaxed, cuda::ptx::scope_cta,
                                         cuda::ptx::space_shared, &putBar,
                                         (FABRIC_CHUNK_SIZE / FABRIC_TX_GRANULARITY_BYTES));
    // Spin while the barrier's phase hasn't flipped yet. The report outputs are
    // only valid once the barrier completes, so inspect them after.
    bool isReportSeen = false;
    uint8_t reportValue = 0;
    bool complete = waitWithDebugTimeout(
        [&]() {
          return !cuda::ptx::mbarrier_try_wait_parity(cuda::ptx::mbarrier_phase_primary, cuda::ptx::sem_relaxed,
                                                      cuda::ptx::scope_cta, isReportSeen, reportValue, &putBar,
                                                      /*phaseParity=*/0);
        },
        "cftTryPutKernel: mbarrier try_wait parity");
    if (!complete) { __trap(); }
    if (isReportSeen) {
      reportFabricError(&reportValue, offset);
    }
```

采用 `phase_type::primary` 形式的 `cuda::ptx::mbarrier_try_wait_parity` 除了*完成谓词（Completion Predicate）*之外，还额外提供*报告谓词（Report Predicate）*和*报告值（Report Value）*两个输出操作数。当*完成谓词*为 `false` 时，*报告谓词*与*报告值*的内容是未指定的。一旦 `try_wait` 观测到阶段完成（即*完成谓词*返回 `true`），*报告谓词*与*报告值*便共同携带了该屏障阶段所追踪各项操作的附加状态信息：如果该屏障阶段追踪的全部操作均为织物操作，那么*报告谓词*为 `false` 表示所有织物操作均成功完成；反之，若*报告谓词*为 `true`，则*报告值*中可能包含更详细的失败信息，程序可调用 `cudaFabricOpErrorStatusCount` 与 `cudaFabricOpErrorStatusGet` 对其进行解析：

```cpp
inline __device__ void reportFabricError(uint8_t *reportValue, uint64_t offset) {
  const unsigned long long off = offset;
  unsigned int errCount = 0;
  if (cudaFabricOpErrorStatusCount(reportValue, cudaFabricOpStatusSourceMbarrierV1, &errCount) != cudaSuccess) {
    printf("cudaFabricOpErrorStatusCount failed at offset %llu\n", off);
    return;
  }
  for (unsigned int i = 0; i < errCount; ++i) {
    cudaFabricOpStatusInfo info = cudaFabricOpStatusInfoSuccess;
    if (cudaFabricOpErrorStatusGet(reportValue, cudaFabricOpStatusSourceMbarrierV1, i, &info) == cudaSuccess) {
      printf("fabric put error[%u/%u] at offset %llu: status=%d\n", i, errCount, off, (int)info);
    } else {
      printf("cudaFabricOpErrorStatusGet failed for error[%u/%u] at offset %llu\n", i, errCount, off);
    }
  }
}
```

解码后的状态码指明了操作失败的具体原因，使应用程序能够执行恢复而无需导致整个进程崩溃。[^1] 面对丢包或链路复位等瞬态织物错误，通信库可以执行重试、重路由或应用自定义的回退路径。上方示例仅打印了解码后的错误码，而在生产级通信库中，通常会据此触发容错恢复逻辑以维持前向推进（Forward Progress）。

<div class="callout" markdown="1">
**注意：计数操作的非幂等性（Non-Idempotency）**
**计数操作（Counted Operation）属于非幂等操作。**应用程序在处理失败的计数操作时必须格外谨慎：不能像普通 `cuda::ptx::fabric_try_put` 那样简单地重放（Replay）一次失败的计数操作，因为该操作在失败前可能已经部分执行，从而导致目标端字节计数器处于不确定的中间状态。
</div>

### 4.19.10.1. 配置屏障到达计数与事务计数

前文完成序列中由发起 Put 的线程亲自记录了到达与预期事务贡献。究竟应由哪条线程记录这两项信息，取决于操作的执行粒度：对于逐线程操作，必须由发起线程为其自身发起的操作记录到达与预期事务数；对于 Warp 协同的 `fabric.try_pullred`，既可以由参与 Warp 中的某一条代表通道（Single Lane）代整个 Warp 记录一次到达与总事务数，也可以由 Warp 内全部 32 条通道各自记录一次到达。`cuda::ptx::mbarrier_arrive_expect_tx` 是一条融合操作：它在同一步中既计入一次到达又累加预期事务计数，因此这两项动作由同一线程完成。它必须在调用 `fabric.submit` 提交操作之后、且在等待线程观测到完成之前执行；负责记录到达与预期事务数的线程不必与在屏障上等待的线程是同一条线程。

多个相互独立的操作可以共享同一个 `mbarrier`。当 Warp 协同的 `fabric.try_pullred` 采用单到达模式时，由任意一条通道累加等于整个 Warp 所交付字节数的预期事务计数；而若采用全 Warp 逐通道到达模式，其余 31 条通道贡献 0 事务，此时屏障初始化的预期到达数必须包含完整的 Warp 宽度（32）。

当大量操作共享同一个屏障时，按每线程记录一次到达的做法会迅速推高屏障的到达计数。**`layout::v1` 类型的 `mbarrier` 使用一个 9 位（9-bit）字段存储到达计数，因此其上限为 511；超过该上限将导致屏障溢出！**一个包含 512 条线程的线程块，如果每条线程都在同一个共享屏障上执行一次到达，就会直接突破这一上限。因此，在执行粒度允许的情况下，应优先采用**每组单次到达（One Arrival per Group）**模式：先在 Warp 内同步并选举单一通道代表到达，或在线程块内同步后在块级共享屏障上记录单次到达。

## 4.19.11. 资源清理

资源清理阶段要求在「可能向端点发起操作的进程」与「向端点绑定了资源的进程」之间严格同步。对于单播端点，这意味着只要仍有导入方可能向其发起操作，所有者就绝不能解绑、销毁端点或释放底层支撑资源。对于多播端点，每个参与进程都拥有其本地绑定的副本，因此只要仍有其他进程可能向该多播端点发起操作，任何参与方都不得解绑或释放自己的副本。关键在于保证先后顺序而非具体的同步实现机制——任何能确保在移除绑定前全部在途与潜在操作都已停止的跨进程同步原语均可胜任。

```cpp
  // ---- Clean up endpoints and free the backing allocation. ----
  // Once every rank's stream has synchronized, all fabric puts
  // have completed and no rank will issue another operation. Making that global
  // with a barrier ensures no peer still targets an endpoint we clean up below.
  MPI_Barrier(MPI_COMM_WORLD);

  // Destroy the imported endpoint (the peer target our puts addressed). An import
  // is only a local reference to the peer's endpoint id and maps no peer memory,
  // so once our puts have drained this just drops that reference.
  cuLogicalEndpointDestroy(leId + sendRank);

  // Unbind and destroy our owned endpoint, then release the reserved id range.
  cuLogicalEndpointUnbind(leId + myRank, cuDevice, 0, exportSize);
  cuLogicalEndpointDestroy(leId + myRank);
  cuLogicalEndpointIdRelease(leId, numRanks);

  // Free the backing allocation in VMM cleanup order: unmap the range, release
  // the physical handle, then free the reserved virtual address range.
  cuMemUnmap(exportPtr, exportSize);
  cuMemRelease(exportHandle);
  cuMemAddressFree(exportPtr, exportSize);
```

清理流程由以下五个关键步骤构成：

1. **等待全部织物操作完成并确保所有发起方停止发送**：任何追踪织物操作的完成对象在其释放前都必须被等待完成。对于某个网格（Grid）发起的织物操作，网格退出前必须由网格内的线程等待其完成；未等待完成即退出网格属于未定义行为。在示例中，每个核函数在返回前都会等待完成，而流同步（Stream Synchronization）进一步确保所有核函数及其等待逻辑均已执行完毕。此外，其他进程针对同一逻辑端点所绑定资源发起的织物操作可能仍在网络在途（In Flight）。因此，移除单播绑定前，所有者必须等待所有导入方停止发起操作；移除多播绑定前，每个持有绑定副本的参与方都必须确认全体进程已停止发起操作。示例通过在各 Rank 同步其 CUDA 流后执行全局 `MPI_Barrier` 来保证这一点；若能维持所需顺序，应用也可采用范围更窄的同步方案。
2. **销毁导入的端点 ID**：每个导入进程调用 `cuLogicalEndpointDestroy` 销毁与其导入端点关联的本地逻辑端点 ID。该操作仅释放本进程内的本地别名引用，不会解绑所有者端上的任何内存，因此销毁动作本身无需跨进程协调。
3. **销毁所有者的端点 ID**：销毁所有者的逻辑端点 ID 会自动解绑本进程通过该 ID 绑定的所有内存，因此事先显式调用 `cuLogicalEndpointUnbind` 是可选的，但仍建议显式调用以保持代码语义清晰。端点自身的底层路由资源将在所有别名（所有者 ID 与全部导入别名）均被销毁后彻底释放。单播与多播端点遵循相同的销毁路径；由于多播组成员资格是永久性的，若要变更成员列表，必须先销毁现有多播端点再创建新端点——设备无法在多播端点存续期间动态退组。
4. **复用或释放端点 ID**：通过 `cuLogicalEndpointDestroy` 解除关联后，对应 ID 仍处于已预留（未关联）状态，可立即重新绑定新端点加以复用。若需将 ID 归还给系统，需对先前调用 `cuLogicalEndpointIdReserve` 获得的整段范围调用 `cuLogicalEndpointIdRelease`。
5. **释放支撑内存分配**：逻辑端点并不拥有其支撑内存，因此底层内存必须按其对应的分配方式单独释放。对于 VMM 内存分配，标准清理顺序为：先调用 `cuMemUnmap` 解除虚拟地址映射，再调用 `cuMemRelease` 释放物理内存句柄，最后调用 `cuMemAddressFree` 归还预留的虚拟地址区间。严禁在内存仍绑定于逻辑端点期间将其释放。

---

**脚注**

[^1]: 完整的错误处理与错误状态报告需要特定硬件支持，并非所有支持计算织物传输句柄（Compute Fabric Transport Handles）的 GPU 均具备此硬件能力。在缺乏该硬件支持的 GPU 上，发生错误时的行为将退化为与传统虚拟地址访问一致（即直接触发内存故障或终止上下文/进程）。
