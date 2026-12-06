在实时物理仿真渲染（如流体/刚体解算后直接栅格化）、自动驾驶感知融合管线（Camera/ISP/Vulkan/CUDA/TensorRT 协同）、神经渲染与 AI 超分/降噪（在光栅化或光追 G-Buffer 上运行 CUDA 推理核函数）以及科学可视化系统中，GPU 往往同时承担**图形渲染管线（OpenGL / Direct3D / Vulkan）**与**通用计算管线（CUDA）**两类异构工作负载。如果图形管线与计算管线之间通过主机内存（Host RAM）经由 PCIe 总线做往返中转，哪怕仅传输单帧高分辨率浮点帧缓冲，也会瞬间吞噬绝大部分帧时间预算。**CUDA 图形与外部资源互操作（Graphics & External Resource Interoperability）**的本质，是在 GPU 页表（MMU Page Table）与硬件调度队列层面上实现**同一块物理显存（VRAM）的零拷贝跨 API 虚拟地址别名（VA Aliasing）**以及**纯 GPU 端的跨队列硬件同步**，彻底消除 PCIe 数据往返与不必要的 CPU 管线停顿。

## 1. 系统瓶颈定量分析：为什么必须实现跨 API 显存零拷贝？

假设一个实时仿真/AI 后处理系统在 $60\,\text{FPS}$（单帧时间预算 $T_{\text{frame}} = 16.67\,\text{ms}$）下处理 $4\text{K}$（$3840 \times 2160$）的 `RGBA32F`（每像素 $16\,\text{B}$）渲染目标：

$$
S_{\text{frame}} = 3840 \times 2160 \times 16\,\text{B} = 132{,}710{,}400\,\text{B} \approx 126.56\,\text{MiB}
$$

若采用朴素的**主机内存中转（Host Staging）**路径——渲染 API 将显存 Readback 到主机内存（D2H），CUDA 再从主机内存拷贝回显存（H2D），处理完毕后再反向写回图形 API（再一次 D2H + H2D）——即使在 PCIe Gen4 $\times 16$（双向有效带宽约 $B_{\text{PCIe}} \approx 25\,\text{GB/s}$）的理想固定页内存（Pinned Memory）下，仅单向往返拷贝一次的纯传输耗时就高达：

$$
T_{\text{round-trip}} = \frac{2 \cdot S_{\text{frame}}}{B_{\text{PCIe}}} \approx \frac{2 \times 0.1327\,\text{GB}}{25\,\text{GB/s}} \approx 10.62\,\text{ms}
$$

单次往返即消耗了 $63.7\%$ 的帧预算；若需将 CUDA 处理结果再回传给图形管线做最终显示，总拷贝时间将飙升至 $21.2\,\text{ms}$，直接击穿 $60\,\text{FPS}$ 实时红线，同时还引入至少 $2\times S_{\text{frame}}$ 的额外显存与主机内存占用。

相比之下，通过 CUDA 图形/外部资源互操作，图形 API 与 CUDA 共享**同一组物理显存页帧（Physical VRAM Pages）**：

- **数据传输量**：$0\,\text{B}$（零 PCIe 拷贝、零 VRAM 内部拷贝，除非显式处理非兼容布局转换）；
- **显存开销**：$1\times S_{\text{frame}}$（两套驱动仅在各自页表中建立指向相同物理页帧的虚拟地址映射）；
- **跨 API 切换延迟**：退化为纯 GPU 端的信号量同步与 L2/ROP 缓存一致性刷新开销（通常仅 $2\text{--}15\,\mu\text{s}$），将通信代价降低超过 **3 个数量级**。

## 2. 两代互操作范式演进：隐式映射 vs. 显式外部资源与信号量

CUDA 4.22 章节将跨 API 互操作清晰地划分为两代截然不同的架构范式：

1. **第一代：直接图形互操作（Direct Graphics Interop，面向 OpenGL / Direct3D 9–11）**
   - 核心流：`Register`（注册）$\to$ `Map`（映射）$\to$ `GetMappedPointer/Array` $\to$ `Kernel` $\to$ `Unmap`（取消映射）$\to$ `Unregister`。
   - **隐藏代价**：OpenGL 和 DX11 均为带有隐式状态机与全局上下文锁的高层驱动模型。调用 `cudaGraphicsMapResources()` 与 `cudaGraphicsUnmapResources()` 时，CUDA 运行时必须在驱动底层与图形驱动协商隐式同步屏障——在很多驱动实现中，这会触发整个图形命令队列的隐式刷新（Implicit Flush）或跨上下文/跨队列排空，极难实现多帧深度流水化（Multi-Frame Pipelining）；且一旦资源处于 `Mapped` 状态，任何来自 OpenGL、Direct3D 或其他 CUDA 上下文的并发访问都会立刻触发未定义行为。
2. **第二代：外部资源互操作（External Resource Interop，面向 Vulkan / Direct3D 11–12 / NvSci）**
   - 核心流：导出方通过操作系统内核句柄（Linux FD / Windows NT Handle / D3DKMT / `NvSciBufObj`）导出**底层显存对象**与**底层同步对象** $\to$ CUDA 一次性 `cudaImportExternalMemory` + `cudaImportExternalSemaphore` 并永久建立虚拟地址映射（`GetMappedBuffer` / `GetMappedMipmappedArray`） $\to$ 渲染主循环中**不再反复 Map/Unmap**，而是完全在 GPU 硬件命令队列上通过 `cudaWaitExternalSemaphoresAsync()` 与 `cudaSignalExternalSemaphoresAsync()` 精确接力！

下表从系统架构的 8 个关键维度对五大互操作路径进行横向对比：

| 对比维度 | OpenGL（直接互操作） | Direct3D 11（直接互操作） | Direct3D 12（外部资源） | Vulkan（外部资源） | NvSci（外部资源 / DRIVE） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **物理设备匹配机制** | 依赖当前线程绑定的 GL 上下文；多卡用 `cudaGLGetDevices()` | 硬件设备 `D3D_DRIVER_TYPE_HARDWARE`；`cudaD3D11GetDevices()` | 比对 `ID3D12Device::GetAdapterLuid()` 与 `cudaDeviceProp.luid` | 比对 `VkPhysicalDeviceIDProperties.deviceUUID` 与 `cudaDeviceProp.uuid` | 通过 `cuDeviceGetUuid()` 写入 `NvSciBufGeneralAttrKey_GpuId` 协商 |
| **多卡 / SLI 约束** | 仅支持显式 SLI；每张卡独立上下文并分别注册资源 | 仅支持显式 SLI；按当前帧设备句柄映射 | 禁止 Linked Node Adapter（`GetNodeCount() == 1`） | 禁止多卡 Device Group（物理设备组数量必须为 `1`） | 跨卡/跨引擎由 `NvSciBuf`/`NvSciSync` 属性协调器统一管理 |
| **共享内存导入方式** | `cudaGraphicsGLRegisterBuffer` / `Image` | `cudaGraphicsD3D11RegisterResource` | `cudaImportExternalMemory`（`D3D12Heap` 或 `D3D12Resource` + NT Handle/Name） | `cudaImportExternalMemory`（`OpaqueFd` / `OpaqueWin32` / `OpaqueWin32Kmt`） | `cudaImportExternalMemory`（`NvSciBufObj`，支持降权副本 `DupWithReducePerm`） |
| **操作系统句柄所有权** | 无 OS 句柄（进程内驱动对象） | 无 OS 句柄（进程内驱动对象） | **App 持有 NT 句柄**，须显式 `CloseHandle()`，否则内核引用计数泄漏显存 | **Linux FD 移交 CUDA 接管**（禁止再 close/复用）；**Win32 NT 由 App 关闭**；KMT 无引用计数 | **App 持续持有** `NvSciBufObj` 与 `NvSciSyncObj`，销毁前 CUDA 不可再访问 |
| **主循环内存映射行为** | 每帧调用 `Map` / `Unmap`（高同步代价） | 每帧调用 `Map` / `Unmap`（高同步代价） | 初始化期映射一次（指针/Mipmap 数组长期有效），退出时 `cudaFree*` | 初始化期映射一次（指针/Mipmap 数组长期有效），退出时 `cudaFree*` | 初始化期映射一次，退出时先 `cudaFree*` 再 `cudaDestroyExternalMemory` |
| **跨 API 同步原语** | 隐式驱动屏障（隐藏在 `Map`/`Unmap` 内部） | 隐式驱动屏障（隐藏在 `Map`/`Unmap` 内部） | 显式 64-bit `ID3D12Fence`（`D3D12_FENCE_FLAG_SHARED`） | 显式二值信号量（1-bit）或 64-bit 时间线信号量（`VK_KHR_timeline_semaphore`） | 显式 `NvSciSyncObj` + 每次触发动态填充的 `NvSciSyncFence` |
| **缓存一致性控制** | 驱动自动保守刷新（不可精细控制） | 驱动自动保守刷新（不可精细控制） | D3D12 Resource Barrier + Fence 边界 L2 刷新 | Vulkan Layout/Memory Barrier + Semaphore 边界刷新 | 查询 `GpuSwNeedCacheCoherency`，为 `FALSE` 时可传 `SkipNvSciBufMemSync` 跳过全局刷 L2 |
| **管线并发与尾延迟** | 易引发隐式命令流刷新与跨上下文停顿 | 易引发隐式命令流刷新与跨上下文停顿 | 极佳：纯异步 GPU 接力，支持多帧重叠流水线 | 极佳：纯异步 GPU 接力，支持多帧重叠流水线 | 极佳：车规级确定性低延迟，支持权限隔离与按 GPU 开关压缩/L2 缓存 |

<div class="callout" markdown="1">

**工程架构选型建议：避免隐式刷新，优先现代显式外部资源路径**
1. 对于新开发的渲染-计算混合引擎，**优先选择 Vulkan 或 Direct3D 12 配合 External Memory + 64-bit Timeline Semaphore / D3D12 Fence**。它将内存映射从热路径（Render Loop）彻底剥离到初始化阶段，消除驱动隐式全局锁。
2. 即便上层受限于历史代码库必须继续使用 OpenGL，也应评估 **4.22.2.1.10 节的“Vulkan 桥接路径”**：由 Vulkan 分配并导出共享显存与信号量，分别通过 `GL_EXT_memory_object_*` / `GL_EXT_semaphore_*` 导入 OpenGL、通过 `cudaImportExternal*` 导入 CUDA，从而在 OpenGL 中也能获得显式信号量同步能力，规避 `cudaGraphicsMapResources` 的隐式管线停顿。

</div>

## 3. 跨 API 异步流水线与同步原语深度剖析（Vulkan / DX12 $\leftrightarrow$ CUDA）

理解现代外部互操作的核心，在于看清 **CPU 提交线程**、**GPU 图形队列（Graphics/Compute Queue）**、**GPU CUDA 计算流（CUDA Stream）** 与 **64 位单调递增时间线信号量（Timeline Semaphore / D3D12 Fence）** 之间的异步硬件接力关系。

### 3.1 Vulkan / DX12 $\leftrightarrow$ CUDA 时间线信号量异步接力时序图

以 `simpleVulkan` 的时间线信号量（Timeline Semaphore，初始值为 `0`）或 D3D12 Fence 交互为例，在主循环的每一帧，CPU 可以完全异步地连续把 Vulkan 绘制命令与 CUDA 物理更新核函数压入各自的硬件命令缓冲区，**CPU 无需调用任何 `vkQueueWaitIdle()` 或 `cudaStreamSynchronize()`**，真正的执行排序完全由 GPU 硬件前端调度器（Host / Work Distributor）根据 64 位信号量计数器完成：

```text
CPU Submission Thread (Non-blocking / Async)
  |--[vkQueueSubmit: Frame N Draw]---->[cudaWait(>=1)]-->[Launch Sim N]-->[cudaSignal(2)]-->[vkQueueSubmit: Frame N+1 Draw]-->
  |   wait: 0 (init), signal: 1                                                              wait: 2, signal: 3
  v
================================================================================================================================
GPU Hardware Timeline (Shared Physical VRAM + 64-bit Timeline Semaphore / D3D12 Fence Counter)
================================================================================================================================

[Vulkan / DX12 Graphics Queue]
  |== Render Frame N (Read VBO) ==|->[L2/Cache Sync + Signal(1)]....................[Wait(>=2) Pass]->[Barrier]->|== Render Frame N+1 ==|->[Signal(3)]
                                            |                                              ^
                                            | GPU HW Semaphore Counter: 0 ---> 1           | Counter: 1 ---> 2
                                            v                                              |
[CUDA Stream (m_stream)]                    |                                              |
  ................................[Wait(>=1) Pass]->|=== CUDA Kernel: Step N (Write VBO) ===|->[L2 Flush + Signal(2)]...........[Wait(>=3) Pass]->

[Shared VRAM Buffer State]
  |<--- Owned by Graphics (RO) --->|<-- Handoff -->|<------- Owned by CUDA (RW) ----------->|<--- Handoff --->|<-- Owned by Graphics (RO) -->|
```

从微架构层面拆解上述每次跨 API 接力（Handoff）的精确动作：

1. **所有权从图形队列移交至 CUDA 流（Counter `0 -> 1`）**：
   - Vulkan/DX12 在渲染完第 $N$ 帧（读完共享 VBO 或写完共享渲染目标）后，通过 `VkSubmitInfo`（附带 `VkTimelineSemaphoreSubmitInfo`）或 `ID3D12CommandQueue::Signal(fence, 1)` 在图形队列尾部写入信号量值 `1`。
   - GPU 硬件只有在图形队列中所有先前的内存访问均已全局可见（包括图形 ROP 写缓冲排空与 L2 刷新）后，才会原子递增硬件信号量计数器至 `1`。
   - CUDA 流上的 `cudaWaitExternalSemaphoresAsync(..., waitValue = 1, m_stream)` 在 GPU 命令处理器处以硬件方式挂起（不占用 SM 算力，不阻塞 CPU），一旦监测到 `counter >= 1`，立即使 CUDA L1 缓存失效并放行后续 CUDA 核函数。
2. **所有权从 CUDA 流交还给图形队列（Counter `1 -> 2`）**：
   - CUDA 核函数完成对共享缓冲区的原地写入后，`cudaSignalExternalSemaphoresAsync(..., signalValue = 2, m_stream)` 触发设备级 L2 写回刷新（确保所有 SM 写入到达一致的 L2/VRAM 视点），随后将硬件信号量计数器更新为 `2`。
   - 图形队列在硬件前端捕获到 `counter >= 2` 后，执行图形侧纹理缓存/顶点缓存失效（搭配 Vulkan `VkMemoryBarrier` / `VkImageMemoryBarrier` 或 D3D12 `ResourceBarrier`），开始安全渲染第 $N+1$ 帧。

### 3.2 二值信号量 vs. 时间线信号量 vs. D3D12 栅栏的严格排序约束

在实际工程中，跨 API 同步最容易触发隐蔽的死锁（Hang）或驱动验证层报错，根本原因在于忽略了 CUDA 规范中对同步原语的**提交顺序（Submission Order）**与**跨 API 角色配对**约束：

1. **跨 API 配对铁律**：
   - 在 CUDA 中调用 `cudaSignalExternalSemaphoresAsync` 发出的信号，其对应的等待操作**必须在图形 API（Vulkan / Direct3D12）侧发出**；
   - 在 CUDA 中调用 `cudaWaitExternalSemaphoresAsync` 等待的信号，其对应的触发操作**必须在图形 API（Vulkan / Direct3D12）侧发出**。
   - 不要试图用外部信号量在两个 CUDA 流之间互相同步（CUDA 内部请直接使用轻量级 `cudaEventRecord` / `cudaStreamWaitEvent`）。
2. **CPU 提交序约束（Signal-Before-Wait Rule）**：
   - 对于 **Vulkan 二值信号量（Binary Semaphore）**、**Direct3D12 Fence** 以及 **NvSciSync**，CUDA 规范强制要求：**在主机提交顺序上，对应的 `Signal` 必须先于 `Wait` 被提交给驱动**（"It is illegal to issue a wait before the corresponding signal has been issued"）。若主机线程先把 `cudaWaitExternalSemaphoresAsync` 压入 CUDA 流，之后再提交 Vulkan/DX12 的 `Signal`，轻则驱动因等待队列依赖闭环而死锁，重则触发未定义行为。
   - **二值信号量的双对象需求**：由于二值信号量仅有 1-bit 状态且每次 `Wait` 成功后会自动复位为 `unsignaled`，要实现 `Graphics <-> CUDA` 双向握手，至少需要**两个**独立的二值信号量（`m_cudaWaitSemaphore` 专供 Vulkan $\to$ CUDA，`m_cudaSignalSemaphore` 专供 CUDA $\to$ Vulkan）；而 64-bit **时间线信号量（Timeline Semaphore）** 或 **D3D12 Fence** 仅需**单个对象**配合单调递增序列（例如奇数表示 Graphics $\to$ CUDA，偶数表示 CUDA $\to$ Graphics，每帧 `waitValue += 2; signalValue += 2;`）即可完整表达任意深度的多帧流水线！

### 3.3 消除单缓冲串行气泡：双缓冲/环形缓冲并发模型

仔细观察 3.1 节的单缓冲区时序图可以发现一个性能瑕疵：**尽管 CPU 是异步的，但在单缓冲区下，GPU 的图形管线和 CUDA 核函数仍然是完全串行交替执行的**（渲染完帧 $N$ 才能算帧 $N$ 的物理更新，算完才能渲染帧 $N+1$），SM 与图形光栅化引擎之间存在显著的并发气泡。

若采用**双缓冲（Double Buffering，缓冲槽位 `buf[0]` 与 `buf[1]`）**：
- 当 Graphics 队列正在读取 `buf[0]` 渲染第 $N$ 帧时，CUDA 计算流可以**同时**向 `buf[1]` 写入第 $N+1$ 帧的物理状态；
- 两者共享同一组时间线信号量（或每个槽位配对独立计数器），仅在槽位轮换边界做一次轻量级同步；
- 理想情况下，若渲染耗时 $T_{\text{gfx}}$ 与 CUDA 计算耗时 $T_{\text{cuda}}$ 相当，单帧有效耗时将从 $T_{\text{gfx}} + T_{\text{cuda}}$ 压缩至 $\max(T_{\text{gfx}}, T_{\text{cuda}})$，吞吐直接逼近 **$2\times$ 提升**！

## 4. 物理内存布局、块线性（Block-Linear）表面约束与零拷贝陷阱

许多开发者在第一次将 2D 纹理或渲染目标（Render Target）从 Direct3D / Vulkan / OpenGL 映射到 CUDA 时都会遇到同一个困惑：**为什么缓冲区（Buffer / VBO）可以直接映射成一个普通的线性设备指针 `float*`，而 2D/3D 纹理却必须映射成不透明的 `cudaArray` / `cudaMipmappedArray_t`？为什么 `simpleD3D11Texture` 示例甚至额外分配了一块 `cudaMallocPitch` 线性内存？**

### 4.1 硬件物理布局差异：线性（Linear） vs. 行对齐（Pitch-Linear） vs. 块线性（Block-Linear / Swizzled）

GPU 图形硬件的纹理拾取单元（TEX Unit）与光栅操作单元（ROP）对内存访问模式有着与一维数组完全不同的局部性需求：

```text
[1] Linear / Pitch-Linear Layout (CUDA 1D/2D Pointer: surface + y * pitch + x * elemSize)
    Row 0: [ (0,0) (1,0) (2,0) (3,0) ... (W-1,0) | padding ]
    Row 1: [ (0,1) (1,1) (2,1) (3,1) ... (W-1,1) | padding ]
    -> 优点：普通指针算术直接寻址；
    -> 缺点：2D 邻域采样 (x, y) 与 (x, y+1) 跨越整个 pitch（数 KB），容易跨 DRAM Bank/Row 引发严重的 2D Cache 抖动。

[2] Hardware Block-Linear / Swizzled Layout (Vulkan OPTIMAL / D3D12 Texture / GL Texture / cudaArray)
    Tile(0,0) [GOB]:  (0,0)(1,0)(0,1)(1,1) (2,0)(3,0)(2,1)(3,1) ...  <-- 2D 空间填充曲线（Z-order / Morton 变体）
    Tile(1,0) [GOB]:  (16,0)(17,0) ...                               <-- 搭配 ROP 无损颜色压缩元数据（DCC Tags）
    -> 优点：任意 2x2 Quad 像素或 2D 双线性插值邻域落在同一 Cache Line / DRAM 扇区内；支持硬件无损压缩节省 HBM 带宽；
    -> 约束：物理地址是非线性扰乱（Swizzled）的，且可能携带硬件压缩标签，普通 `float*` 线性指针无法正确解码！
```

这就彻底解释了规范中三条看似晦涩、实则与 GPU MMU 页表项（PTE）硬件位强绑定的强制规则：

1. **为什么纹理必须映射为 `cudaArray` / `cudaMipmappedArray_t`？**
   - CUDA 数组在驱动内部携带了与图形 API 完全一致的块线性瓦片几何参数（Tile Size / GOB Height / Pitch）。核函数通过 **Texture Object（`tex2D`）** 或 **Surface Object（`surf2Dread` / `surf2Dwrite`，需设置 `cudaArraySurfaceLoadStore` / `cudaGraphicsRegisterFlagsSurfaceLoadStore`）** 访问时，由 GPU 硬件纹理/表面指令自动执行坐标到块线性物理地址的解扰（Unswizzle）计算。
   - 在古老的 `simpleD3D11Texture` 示例中，作者没有启用 `SurfaceLoadStore` 直接原地写 `cudaArray`，而是额外开辟了一块 `cudaMallocPitch` 线性显存供核函数按 `surface + y * pitch` 写入，再通过 `cudaMemcpy2DToArray` 拷贝回映射出的 `cudaArray`——在现代 CUDA/Vulkan/DX12 代码中，只要格式支持，直接给外部内存映射的 Mipmap 数组开启 `cudaArraySurfaceLoadStore` 并使用 `cudaSurfaceObject_t` 即可实现真正的原地零拷贝读写。
2. **为什么必须设置 `cudaArrayColorAttachment` 与 `cudaExternalMemoryDedicated`？**
   - **压缩与页表属性（PTE Kind Bits）匹配**：在 NVIDIA GPU 上，可作为颜色渲染目标的图像（Vulkan 带有 `VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT`，D3D12 带有 `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET`）往往会由 ROP 启用**帧缓冲无损颜色压缩（Framebuffer Compression / DCC）**，其物理页的页表属性（PTE Kind）与普通只读纹理不同。如果导入 CUDA 时漏设 `cudaArrayColorAttachment`，CUDA 驱动会按未压缩布局构造表面描述符，导致核函数读出损坏的压缩比特流或写坏压缩标签（表现为画面马赛克/撕裂/随机噪点）。
   - **专用分配（Dedicated Allocation）元数据绑定**：当 Vulkan 使用 `VkMemoryDedicatedAllocateInfo` 分配单资源专用显存，或 D3D12 使用 `CreateCommittedResource` 创建独立提交资源时，资源的瓦片排布与压缩元信息直接绑定在该内存对象句柄上，因此导入 CUDA 时**必须设置 `cudaExternalMemoryDedicated`**（对应地，D3D12 `CreateHeap` 创建的通用共享堆 `cudaExternalMemoryHandleTypeD3D12Heap` 则不设置该标志）。
3. **维度与通道描述符的严格映射规则（容易写错的边界）**：
   - 仔细核对官方 `getCudaExtentForVulkanExtent` 与 `getCudaExtentForD3D12Extent` 代码：
     - **1D 纹理**：`width = W, height = 0, depth = 0`（注意是 `0` 而非 `1`！）；
     - **2D 纹理**：`width = W, height = H, depth = 0`（`depth` 必须为 `0`！）；
     - **1D 分层数组（1D Array）**：`width = W, height = 0, depth = arrayLayers` + `cudaArrayLayered`；
     - **2D 分层数组 / Cubemap / Cubemap Array**：`width = W, height = H, depth = arrayLayers` + 对应 `cudaArrayLayered` / `cudaArrayCubemap` 标志。
     - 特别注意：在 CUDA 中，`cudaExtent.depth = 1` 且 `height > 0` 会被解释为 3D 纹理而非 2D 纹理，一旦传错将直接触发 `cudaErrorInvalidValue` 或布局错位！

### 4.2 官方代码示例与 API 细节中的四大隐藏陷阱

<div class="callout" markdown="1">

**生产环境高频排错清单（Pitfalls in Real-World Interop）**

1. **OS 句柄所有权分裂（最常见显存泄漏与 Double-Close 崩溃源）**：
   - **Linux `OPAQUE_FD`**：调用 `cudaImportExternalMemory` / `cudaImportExternalSemaphore` **成功后，CUDA 驱动即接管 FD 所有权**。应用程序**绝对不能**再对该 FD 调用 `close()`，否则会误关后续被内核复用的其他文件描述符，引发极其诡异的跨模块崩溃；但若导入调用**失败**，所有权未转移，应用仍需自行 `close()`。
   - **Windows `OPAQUE_WIN32` / `D3D12` NT Handle**：CUDA **不接管** NT 句柄所有权，仅在内部递增内核对象引用计数。应用程序**必须在导入完成后显式调用 `CloseHandle(handle)`**（如官方 D3D12 示例所示）；一旦忘记关闭，哪怕两端都销毁了 Vulkan/D3D12 对象和 CUDA 外部内存，该游离 NT 句柄仍会死死拽住内核引用计数，导致**数 GB 显存永久泄漏直至进程退出**。
   - **销毁次序铁律**：`cudaDestroyExternalMemory()` **不会**自动释放已映射的设备指针或 Mipmap 数组！正确析构顺序必须是：① 等待所有使用该资源的 GPU 队列与 CUDA 流执行完毕 $\to$ ② `cudaFree(mappedPtr)` / `cudaFreeMipmappedArray(mappedMipmap)` $\to$ ③ `cudaDestroyExternalMemory(extMem)` / `cudaDestroyExternalSemaphore(extSem)` $\to$ ④ 销毁导出方图形资源。
2. **OpenGL Bindless Texture 冻结时机**：
   - 调用 `glGetTextureHandleARB` / `glGetImageHandleARB` 会把纹理的 GPU 虚拟地址与驻留描述符（Descriptor）永久冻结为不可变状态，因此必须在请求无绑定句柄**之前**调用 `cudaGraphicsGLRegisterImage()`。
3. **Vulkan 扩展层级与官方示例中的枚举笔误**：
   - `VK_KHR_external_memory_capabilities` 与 `VK_KHR_external_semaphore_capabilities` 属于**实例级（Instance）扩展**；`VK_KHR_external_memory`、`VK_KHR_external_semaphore`、`VK_KHR_timeline_semaphore` 以及平台 `_win32` / `_fd` 扩展属于**设备级（Device）扩展**（官方 4.22.2.1.1 正文文字把信号量的实例级和设备级说反了，但紧随其后的 `getRequiredExtensions()` / `getRequiredDeviceExtensions()` 代码是完全正确的）。
   - 此外，`simpleVulkan` 的 `importCudaExternalMemory` 函数中用 `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_*` 去按位测试 `VkExternalMemoryHandleTypeFlagBits`（虽然在 Vulkan 头文件中两者对应位掩码恰好同为 `0x1`/`0x2`/`0x4`，但在严格静态类型检查或生产代码审查中应修正为 `VK_EXTERNAL_MEMORY_HANDLE_TYPE_*`）。
4. **显式 SLI 与单节点限制**：
   - 隐式 SLI 已被彻底废弃。在旧式 OpenGL/DX11 显式 SLI 下，每个 GPU 必须建立独立 CUDA 上下文并**各自独立注册资源**，且单卡分配会镜像消耗组内其他 SLI GPU 的显存容量；在现代 Vulkan / Direct3D 12 外部资源互操作中，要求物理设备组数量（`vkEnumeratePhysicalDeviceGroups`）或链接适配器节点数（`ID3D12Device::GetNodeCount()`）**严格等于 `1`**。

</div>

## 5. NvSci 异构零拷贝与缓存一致性精细优化（DRIVE / 嵌入式与安全关键系统）

在 NVIDIA DRIVE Orin / Thor 等自动驾驶与机器人 SoC 平台上，同一块物理内存不仅要在 CUDA 与 Vulkan 之间流转，还要跨越 **ISP（图像信号处理器）、PVA（可编程视觉加速器）、DLA（深度学习加速器）、NVENC/NVDEC（视频编解码引擎）** 以及多个隔离进程。**NvSci（NVIDIA Software Communication Interface）** 通过声明式**属性协商（Attribute Reconciliation）**机制统一解决了异构硬件约束：

1. **属性协调（Reconciliation）**：所有参与共享的引擎（例如摄像头采集端 + CUDA 感知端 + DLA 推理端）分别声明各自的硬件约束列表（对齐要求 `Align`、是否需要 CPU 访问 `NeedCpuAccess`、访问权限 `RequiredPerm`、按 GPU UUID 指定的 L2 缓存策略 `EnableGpuCache` 与硬件压缩 `EnableGpuCompression`），交由 `NvSciBufAttrListReconcile()` 自动求解交集并分配最优物理布局；同步对象同理通过 `cudaDeviceGetNvSciSyncAttributes(..., CUDA_NVSCISYNC_ATTR_SIGNAL / WAIT)` 生成并经 `NvSciSyncAttrListReconcile()` 统一分配。
2. **最小权限隔离（Least-Privilege Duplication）**：安全关键系统严禁消费者意外篡改上游传感器原始帧。借助 `NvSciBufObjDupWithReducePerm(bufferObjRaw, NvSciBufAccessPerm_Readonly, &bufferObjRo)`，可为下游 CUDA 上下文构造硬件页表级只读副本，从 MMU 层面彻底杜绝越权写污染。
3. **消除全进程 L2 冗余刷新的核心优化（`SkipNvSciBufMemSync`）**：
   - 默认情况下，在 CUDA 中对基于 NvSciSync 的外部信号量执行 `cudaSignalExternalSemaphoresAsync` 或 `cudaWaitExternalSemaphoresAsync` 时，驱动会自动对**当前进程内所有已导入的 NvSciBuf 对象**执行软件缓存一致性同步（L2 刷回/失效），当进程共享数十路传感器缓冲时，这会引入显著的尾延迟抖动。
   - 因此，导入 `NvSciBufObj` 后应立即查询协调输出属性 `NvSciBufGeneralAttrKey_GpuSwNeedCacheCoherency`（硬件是否已自动维护一致性，或该缓冲区在对应 GPU 上已关闭 L2 缓存）。一旦该属性为 **`FALSE`**，务必在信号量触发/等待参数中显式设置：
     - `cudaExternalSemaphoreSignalSkipNvSciBufMemSync`
     - `cudaExternalSemaphoreWaitSkipNvSciBufMemSync`
     从而跳过多余的全进程内存同步屏障，将跨引擎同步开销压至硬件极限。

<div class="callout" markdown="1">

**核心工程心法：缓存一致性与跨 API 屏障的成本意识**
跨引擎共享内存永远伴随“可见性（Visibility）”代价：GPU 图形队列的 ROP/Texture Cache 与 CUDA SM 的 L1/L2 Cache 并非在任意时刻自动同步。在 Vulkan/DX12 中，必须通过布局转换屏障配合信号量建立清晰的 *happens-before* 边界；在 NvSci 中，则通过查询 `GpuSwNeedCacheCoherency` 精确决定是否触发软件内存同步。切忌盲目依赖全局设备同步（`cudaDeviceSynchronize` / `vkDeviceWaitIdle`），那会摧毁所有异步重叠收益。

</div>

## 6. 深度工程推导与排错思考题

{% details 思考题 1：4K 实时物理渲染管线的帧预算定量建模与双缓冲流水线加速比分析 %}

**题目场景**：
某实时流体渲染引擎在单块工作站 GPU 上以 $60\,\text{FPS}$（单帧预算 $16.67\,\text{ms}$）运行。每一帧包含两个阶段：
- **CUDA 物理模拟核函数**：读写一块大小为 $S = 256\,\text{MiB}$ 的粒子与网格体素缓冲，纯计算耗时 $T_{\text{cuda}} = 7.2\,\text{ms}$；
- **Vulkan 图形渲染管线**：读取该缓冲并执行体渲染与光栅化，纯渲染耗时 $T_{\text{vk}} = 8.4\,\text{ms}$。

已知系统 PCIe Gen4 $\times 16$ 单向有效带宽为 $B_{\text{PCIe}} = 24\,\text{GB/s}$（按 $1\,\text{GB} = 1024\,\text{MiB}$ 近似换算：$256\,\text{MiB} = 0.25\,\text{GiB}$），单次 Vulkan–CUDA 外部时间线信号量跨队列同步与 L2 刷新开销为 $T_{\text{sync}} = 0.02\,\text{ms}$。

**请完成以下定量分析**：
1. 若不使用互操作，每帧将 $256\,\text{MiB}$ 缓冲通过主机固定内存从 CUDA 拷贝至 CPU（D2H），再由 Vulkan 从主机中转缓冲上传至 GPU 显存（H2D），计算单帧总耗时 $T_{\text{staging}}$ 与实际帧率，判断是否满足 $60\,\text{FPS}$ 要求。
2. 若改用 Vulkan–CUDA External Memory + 单个 Timeline Semaphore（**单缓冲区模式**），计算单帧耗时 $T_{\text{single}}$ 与实际帧率。
3. 若进一步升级为**双缓冲（Double Buffering）+ Timeline Semaphore 流水线**（帧 $N$ 的 Vulkan 渲染读取缓冲槽 `N % 2` 的同时，CUDA 并发计算帧 $N+1$ 并写入缓冲槽 `(N+1) % 2`；假设并发时因共享显存带宽导致 $T_{\text{cuda}}$ 与 $T_{\text{vk}}$ 各自膨胀 $15\%$），计算稳态单帧耗时 $T_{\text{double}}$、稳态帧率，以及相比单缓冲模式的加速比。

---

**参考解答**：

1. **主机内存中转（Host Staging）模式**：
   - 单向数据拷贝时间（D2H 或 H2D）：
     $$T_{\text{copy}} = \frac{0.25\,\text{GiB}}{24\,\text{GB/s}} \approx 10.42\,\text{ms}$$
   - 单帧需执行一次 D2H + 一次 H2D（即使与部分计算不重叠的串行主链）：
     $$T_{\text{staging}} = T_{\text{cuda}} + 2 T_{\text{copy}} + T_{\text{vk}} = 7.2 + 2 \times 10.42 + 8.4 = 36.44\,\text{ms}$$
   - 实际帧率：
     $$\text{FPS}_{\text{staging}} = \frac{1000}{36.44} \approx 27.4\,\text{FPS} \ll 60\,\text{FPS}$$
   - **结论**：严重违背实时约束，超过 $57\%$ 的时间浪费在 PCIe 总线往返上。

2. **单缓冲区零拷贝互操作（Single-Buffer External Memory）**：
   - 零拷贝完全消除了 $20.84\,\text{ms}$ 的 PCIe 拷贝，但由于图形队列与 CUDA 流读写同一块物理缓冲，两阶段必须通过时间线信号量严格串行（每帧两次跨队列接力：Vulkan $\to$ CUDA 与 CUDA $\to$ Vulkan）：
     $$T_{\text{single}} = T_{\text{cuda}} + T_{\text{vk}} + 2 T_{\text{sync}} = 7.2 + 8.4 + 0.04 = 15.64\,\text{ms}$$
   - 实际帧率：
     $$\text{FPS}_{\text{single}} = \frac{1000}{15.64} \approx 63.9\,\text{FPS} > 60\,\text{FPS}$$
   - **结论**：刚好跨过 $60\,\text{FPS}$ 门槛，但帧时间余量仅 $1.03\,\text{ms}$，面对场景复杂度波动极易掉帧。

3. **双缓冲并发流水线（Double-Buffered External Memory）**：
   - 并发执行时考虑 $15\%$ 的显存带宽/L2 争用膨胀：
     $$T'_{\text{cuda}} = 7.2 \times 1.15 = 8.28\,\text{ms}, \qquad T'_{\text{vk}} = 8.4 \times 1.15 = 9.66\,\text{ms}$$
   - 稳态下每一帧的周期由两个并发阶段中的瓶颈决定，加上槽位切换边界的同步开销：
     $$T_{\text{double}} = \max(T'_{\text{cuda}}, T'_{\text{vk}}) + 2 T_{\text{sync}} = 9.66 + 0.04 = 9.70\,\text{ms}$$
   - 稳态帧率与加速比：
     $$\text{FPS}_{\text{double}} = \frac{1000}{9.70} \approx 103.1\,\text{FPS}, \qquad \text{Speedup} = \frac{15.64}{9.70} \approx 1.61\times$$
   - **工程洞见**：双缓冲以额外 $1\times$ 显存占用（多 $256\,\text{MiB}$）和 1 帧流水线延迟为代价，把单帧时间压低了 $38\%$，在满足 $60\,\text{FPS}$ 的同时留出近 $7\,\text{ms}$ 的充裕安全边界。

{% enddetails %}

{% details 思考题 2：跨平台外部内存导入、布局映射与析构代码综合排错（找出 4 处致命 Bug） %}

**题目场景**：
一名工程师编写了如下用于将 Vulkan/D3D12 导出的 2D 渲染目标纹理（$1920 \times 1080$，`VK_FORMAT_R32G32B32A32_SFLOAT` / `DXGI_FORMAT_R32G32B32A32_FLOAT`，单 Mip 层级，启用了 `VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT` / `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET`，且底层采用专用分配 / D3D12 Committed Resource）导入 CUDA 并供 Surface 原地写入的代码片段。

请仔细审查以下 4 段代码，**逐一指出其中隐藏的 4 个致命系统级 Bug、它们在运行时分别会导致什么硬件/操作系统级故障，并给出精确修复方案**：

```cpp
// 片段 A：跨平台导入外部内存
cudaExternalMemory_t importTextureMem(bool isWindows, void *osHandle, size_t size) {
    cudaExternalMemoryHandleDesc desc = {};
    desc.size = size;
    if (isWindows) {
        desc.type = cudaExternalMemoryHandleTypeD3D12Resource;
        desc.handle.win32.handle = osHandle;
    } else {
        desc.type = cudaExternalMemoryHandleTypeOpaqueFd;
        desc.handle.fd = (int)(uintptr_t)osHandle;
    }
    // [检查点 1 & 2]
    cudaExternalMemory_t extMem = nullptr;
    cudaImportExternalMemory(&extMem, &desc);
    if (!isWindows) {
        close((int)(uintptr_t)osHandle);
    }
    return extMem;
}

// 片段 B：映射 2D 渲染目标纹理为 MipmappedArray
cudaMipmappedArray_t mapRenderTarget(cudaExternalMemory_t extMem) {
    cudaExternalMemoryMipmappedArrayDesc desc = {};
    desc.offset = 0;
    desc.formatDesc = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat);
    desc.extent = make_cudaExtent(1920, 1080, 1);          // [检查点 3]
    desc.flags = cudaArraySurfaceLoadStore;                // [检查点 3]
    desc.numLevels = 1;
    cudaMipmappedArray_t mipmap = nullptr;
    cudaExternalMemoryGetMappedMipmappedArray(&mipmap, extMem, &desc);
    return mipmap;
}

// 片段 C：程序退出清理
void cleanup(cudaExternalMemory_t extMem, cudaMipmappedArray_t mipmap) {
    cudaDestroyExternalMemory(extMem);                     // [检查点 4]
    // 认为销毁 extMem 后 mipmap 会自动释放，未调用 cudaFreeMipmappedArray
}
```

---

**参考解答**：

1. **Bug 1（硬件元数据错配）：缺失 `cudaExternalMemoryDedicated` 标志**
   - **位置**：片段 A。
   - **故障机理**：无论是 D3D12 的 `CreateCommittedResource` 还是 Vulkan 的专用内存分配（Dedicated Allocation），其物理显存块直接绑定了资源的瓦片排布与压缩元信息。导入时必须设置 `desc.flags |= cudaExternalMemoryDedicated;`；缺失该标志会导致 CUDA 驱动按非专用堆解析内存，直接返回 `cudaErrorInvalidValue` 或在访问时触发非法页表访问/数据损坏。

2. **Bug 2（操作系统句柄所有权完全写反）：Linux Double-Close + Windows NT 句柄泄漏**
   - **位置**：片段 A 末尾的 `if (!isWindows) close(...)`。
   - **故障机理**：
     - **Linux 侧**：`cudaImportExternalMemory` 成功后，**CUDA 驱动已接管 FD 所有权**。再显式调用 `close(fd)` 会触发未定义行为（Double-Close，可能错误关闭同一进程中刚被其他线程打开的 socket/文件描述符，或在 CUDA 驱动后续释放时出错）。
     - **Windows 侧**：CUDA **不接管** NT 句柄所有权，代码却没有在 Windows 分支调用 `CloseHandle((HANDLE)osHandle)`！由于该 NT 句柄持有底层内核对象的引用计数，即使后续销毁了 D3D12 资源与 CUDA 对象，**底层显存也永远不会被回收**，造成严重的显存泄漏。
   - **精确修复**：改为仅在 Windows 分支关闭句柄（`if (isWindows) { CloseHandle((HANDLE)osHandle); }`），Linux 分支仅在 `cudaImportExternalMemory` 返回错误时才由调用方关闭 FD。

3. **Bug 3（2D 纹理维度与渲染目标压缩标志双重错误）**：
   - **位置**：片段 B 中的 `desc.extent` 与 `desc.flags`。
   - **故障机理**：
     - **维度错误**：对于 2D 非分层纹理，`cudaExtent.depth` **必须设为 `0`**（`make_cudaExtent(1920, 1080, 0)`）。传入 `depth = 1` 会让 CUDA 将其误判为 3D 纹理，与导出方的 2D Block-Linear 瓦片布局不匹配，导致映射失败或寻址错乱。
     - **压缩属性缺失**：该纹理在图形侧作为颜色渲染目标使用（带 `COLOR_ATTACHMENT` / `ALLOW_RENDER_TARGET` 标志），底层可能启用了 ROP 无损颜色压缩（DCC）。`desc.flags` 漏设了 **`cudaArrayColorAttachment`**（应设为 `cudaArraySurfaceLoadStore | cudaArrayColorAttachment`），导致 CUDA Surface 指令按非压缩格式解码压缩像素块，产生严重花屏或压缩元数据损坏。

4. **Bug 4（资源析构次序违规与内存映射泄漏）**：
   - **位置**：片段 C。
   - **故障机理**：CUDA 规范明确规定 `cudaDestroyExternalMemory()` **不会释放**该内存对象上建立的任何设备指针或 Mipmap 数组映射，且在外部内存被销毁后映射对象处于非法悬空状态。
   - **精确修复**：先确保所有相关 GPU 队列与 CUDA 流已排空，再**先释放映射，后销毁外部内存**：
     ```cpp
     cudaFreeMipmappedArray(mipmap);
     cudaDestroyExternalMemory(extMem);
     ```

{% enddetails %}

{% details 思考题 3：Vulkan 外部信号量死锁诊断与 64 位时间线信号量状态机设计 %}

**题目场景**：
工程师在开发 Vulkan + CUDA 实时粒子渲染器时，最初使用了**单个二值信号量（Binary Semaphore）**并按以下主机代码顺序执行第 0 帧：

```cpp
// 错误的初始化与第 0 帧提交代码（二值信号量）
// 初始状态：sem_vk_to_cuda = unsignaled, sem_cuda_to_vk = unsignaled
void renderFrameBuggy() {
    // 步骤 1：先在 CUDA 流上等待 Vulkan 完成
    cudaWaitExternalSemaphoresAsync(&sem_vk_to_cuda, &waitParams, 1, cudaStream);
    stepParticlesKernel<<<grid, block, 0, cudaStream>>>(d_particles);
    cudaSignalExternalSemaphoresAsync(&sem_cuda_to_vk, &signalParams, 1, cudaStream);

    // 步骤 2：随后再向 Vulkan 队列提交渲染命令（等待 CUDA，并在结束后触发 sem_vk_to_cuda）
    VkSubmitInfo submit = {};
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &vk_sem_cuda_to_vk;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &vk_sem_vk_to_cuda;
    vkQueueSubmit(graphicsQueue, 1, &submit, VK_NULL_HANDLE);
}
```

**请回答以下问题**：
1. 上述代码在第 0 帧运行后会发生什么？从**提交序规则（Submission Order）**和**循环等待死锁（Circular Wait）**两个层面给出严格诊断。
2. 请改用**单个 64 位 Vulkan 时间线信号量（Timeline Semaphore，`initialValue = 0`）**重写一个无死锁、支持纯异步连续渲染的帧循环状态机（假设第 0 帧先由 CUDA 生成初始粒子位置，再交由 Vulkan 渲染；第 1 帧再由 CUDA 更新粒子位置，再交由 Vulkan 渲染，以此类推），写出第 0 帧、第 1 帧、第 $k$ 帧的精确 `waitValue` 与 `signalValue` 递推公式及 CPU 提交顺序。

---

**参考解答**：

1. **双重致命故障诊断**：
   - **循环等待死锁（Circular Wait）**：第 0 帧开始时，两个二值信号量均为 `unsignaled`。CUDA 流在等待 `sem_vk_to_cuda`（必须等 Vulkan 渲染完才触发），而 Vulkan 队列在等待 `vk_sem_cuda_to_vk`（必须等 CUDA 核函数跑完才触发）。双方互为前提，GPU 两个硬件队列永久挂起（GPU Hang / Watchdog TDR Reset）。
   - **违反二值信号量提交序规范**：即便把 Vulkan 放到前面打破第 0 帧死锁，在 CUDA 外部信号量规范中，二值信号量严格要求**对应的 `Signal` 必须在主机提交顺序上先于 `Wait` 发出**。步骤 1 在 Vulkan 尚未提交 `signal(sem_vk_to_cuda)` 之前就先调用了 `cudaWaitExternalSemaphoresAsync(&sem_vk_to_cuda)`，本身即属于非法 API 调用（未定义行为）。

2. **单个 64 位时间线信号量无死锁状态机设计**：
   - 设时间线信号量初始值 $V_0 = 0$。采用**“第 $k$ 帧（$k = 0, 1, 2, \dots$）：先提交 CUDA 更新，后提交 Vulkan 渲染”**的固定主机提交顺序：
     - **CUDA 阶段（第 $k$ 帧）**：
       - 等待值：$W_{\text{cuda}}(k) = 2k$（第 0 帧等待 $0$，因初始值已为 $0$，立刻无阻塞放行；第 $k \ge 1$ 帧等待上一帧 Vulkan 完成信号 $2k$）；
       - 触发值：$S_{\text{cuda}}(k) = 2k + 1$。
     - **Vulkan 阶段（第 $k$ 帧）**：
       - 等待值：$W_{\text{vk}}(k) = 2k + 1$（等待本帧 CUDA 完成，此时主机已先提交了 CUDA 的 `Signal(2k+1)`，严格满足 Signal-Before-Wait 顺序！）；
       - 触发值：$S_{\text{vk}}(k) = 2k + 2$（渲染完第 $k$ 帧后释放缓冲区，供第 $k+1$ 帧的 CUDA 等待 $2(k+1) = 2k+2$）。

   - **各帧信号量值演进表**：

     | 帧序号 $k$ | 主机第 1 步提交：CUDA 流（Wait $\to$ Kernel $\to$ Signal） | 主机第 2 步提交：Vulkan 队列（Wait $\to$ Draw $\to$ Signal） | 帧结束时计数 |
     | :--- | :--- | :--- | :--- |
     | **$k = 0$** | `Wait(>= 0)`（立即放行） $\to$ 生成粒子 $\to$ `Signal(1)` | `Wait(>= 1)` $\to$ 渲染帧 0 $\to$ `Signal(2)` | `2` |
     | **$k = 1$** | `Wait(>= 2)` $\to$ 更新粒子 $\to$ `Signal(3)` | `Wait(>= 3)` $\to$ 渲染帧 1 $\to$ `Signal(4)` | `4` |
     | **一般帧 $k$** | `Wait(>= 2k)` $\to$ 更新粒子 $\to$ `Signal(2k + 1)` | `Wait(>= 2k + 1)` $\to$ 渲染帧 $k$ $\to$ `Signal(2k + 2)` | `2k + 2` |

   - **正确性验证**：
     1. **无死锁**：第 0 帧起跑点 $W_{\text{cuda}}(0) = 0 \le V_0 = 0$，形成严格单调链 $0 \to 1 \to 2 \to 3 \to 4 \to \dots$，无环路；
     2. **严格满足提交序**：对任意 $k \ge 0$，`Signal(2k+1)` 必在 `Wait(2k+1)` 之前由主机提交；对任意 $k \ge 1$，`Signal(2k)`（来自帧 $k-1$ 的 Vulkan）必在 `Wait(2k)`（来自帧 $k$ 的 CUDA）之前由主机提交；
     3. **零 CPU 停顿**：主机线程只需用 `frameIdx++` 推进计数并限制在途帧数上限（例如通过 Swapchain 信号量或每隔几帧轮询主机侧 `vkWaitSemaphores` 防止队列堆积），全程无需 `cudaDeviceSynchronize()`。

{% enddetails %}
