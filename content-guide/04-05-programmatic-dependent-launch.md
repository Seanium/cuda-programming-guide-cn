在大语言模型（LLM）小批量推理、MoE 路由与专家矩阵乘（GEMM）以及高频迭代物理仿真中，大量相邻 CUDA 核函数（Kernel）的执行时间仅为 $5\text{--}30\ \mu\text{s}$，且存在严格的**生产-消费数据依赖**。自 Hopper（SM 9.0）与 Blackwell（SM 10.0）架构引入的**编程式依赖启动**（Programmatic Dependent Launch，PDL），打破了“上游全网格排空 + 全局内存刷写完成后，下游网格才能启动”的传统流串行化（Stream Serialization）铁律，使 GigaThread 硬件调度器能够将次级核函数的**网格启动开销**与**前导阶段（Prologue / Preamble）**精确折叠进主核函数的**尾波（Tail Wave）与尾声阶段（Epilogue）**中执行。

---

## 1. 系统定位与瓶颈拆解：为什么传统 CUDA 流存在“隐性气泡”？

在经典的 CUDA 执行模型中，同一 CUDA 流（Stream）内的两个相邻核函数 `primary_kernel` 与 `secondary_kernel` 即使使用了 CUDA Graph 消除主机端（Host）API 下发开销，在 GPU 硬件命令处理器（Front-End / GigaThread Engine）边界处仍然存在四类不可忽视的串行化气泡（Bubble）：

1. **尾波效应（Tail Wave Effect）**：当 `primary_kernel` 的线程块总数 $N_{\text{CTA}}$ 不是芯片总 SM 并发槽位（例如 H100 132 个 SM $\times$ 每 SM 驻留 CTA 数）的整数倍时，最后一波（Tail Wave）仅占用部分 SM，其余 SM 处于彻底闲置状态。
2. **全网格排空与内存一致点刷写（Full-Grid Drain & L2 Flush）**：传统流屏障要求 `primary_kernel` 的**最后一个 CTA 完全退出**且所有写回操作到达 L2 / HBM 全局一致点后，前端控制器才放行 `secondary_kernel` 的网格描述符。
3. **次级核函数启动延迟（Grid Launch Overhead）**：GigaThread 解析新网格参数、配置常驻常量内存（Parameter Bank / Grid Constant）、向各 SM 派发首批 CTA 通常耗时 $1.5\text{--}3.5\ \mu\text{s}$。
4. **冷启动前导阶段（Preamble / Prologue）**：次级核函数在真正消费主核函数输出数据之前，往往需要先计算块索引、清零共享内存（SMEM）累加器、初始化异步屏障（`mbarrier`），甚至通过 TMA 预取**完全不依赖主核函数输出的只读权重矩阵** $W$。

以下三张官方架构图直观刻画了从传统串行执行到 PDL 并发重叠的演进过程：

![图 42：传统 CUDA 流串行时间线。primary kernel、secondary kernel 与 other kernel 依次执行，核函数边界存在明显的启动与排空空白间隙](/assets/images/gpu-activity.png)

*图 42（官方原图）：传统流串行执行模式，核函数之间必须等待全网格排空与内存刷新。*

![图 43：secondary_kernel 的前导（preamble）阶段分解。绿色竖纹区域标示不依赖主核函数输出、可前置并发执行的准备计算与访存阶段](/assets/images/secondary-kernel-preamble.png)

*图 43（官方原图）：拆解出 `secondary_kernel` 中不依赖上游结果的 Preamble 阶段。*

![图 44：PDL 并发重叠执行时间线。secondary kernel 的启动与 preamble 阶段直接重叠在 primary kernel 的尾部执行，整体前移了后续 other kernel 的开始时间](/assets/images/preamble-overlap.png)

*图 44（官方原图）：启用 PDL 后，次级核函数的启动延迟与 Preamble 阶段被折叠进主核函数尾部。*

<div class="callout" markdown="1">
**核心定位结论**：PDL 并不试图替代算子融合（Kernel Fusion），而是**算子融合的架构级补充**。当两个算子因寄存器压力、共享内存容量、不同的 Grid 形状（如 `RMSNorm` 的 $B$ 个 CTA 对接 `GEMV` 的 $N/B_N$ 个 CTA）或调用预编译闭源库（cuBLASLt / CUTLASS）而**无法融合成单个核函数**时，PDL 能在保持算子模块化的前提下，把原本属于跨核边界的启动延迟与 Prologue 耗时压缩至接近零。
</div>

---

## 2. Hopper / Blackwell 硬件机制：GigaThread 预启动与多 SM 重叠时序

在 SM 9.0（Hopper）及 SM 10.0（Blackwell）架构中，**GigaThread 引擎（工作分发器 / Work Distributor）**为每个活跃网格维护了额外的硬件状态跟踪信号，将传统的单一“网格完成（Grid Completion）”信号拆分为两个独立阶段：

1. **启动与触发完成（Launch / Programmatic Trigger Completion）**：
   - 当主核函数的**所有 CTA 都已派发到 SM**，且每个 CTA 都已执行编程式触发点（或在 `LaunchCompletion` 模式下仅需所有 CTA 启动派发完毕）时，GigaThread 立即解除对次级核函数网格描述符的**派发封锁**。
   - 此时，只要芯片上存在空闲 SM（例如主核函数进入尾波阶段），或同一 SM 上剩余的寄存器文件（RF）、共享内存（SMEM）与 Warp 槽位足以容纳次级核函数的 CTA，GigaThread 就会**机会主义地（Opportunistically）**提前将次级核函数的 CTA 派发上线执行。
2. **网格依赖内存同步（Grid Dependency Memory Synchronization）**：
   - 提前上线的次级 CTA 立即并行执行其 **Prologue / Preamble**（计算地址偏移、清零独立输出缓冲、发起权重矩阵的 TMA 异步加载）。
   - 当次级 CTA 推进到必须读取主核函数输出数据的临界点时，通过硬件同步指令阻塞等待，直至主核函数的**全部 CTA 退出且所有全局内存写操作刷新至可见状态**。

下面的 ASCII 硬件时序图以一个拥有多个 SM 的 Hopper/Blackwell GPU 为例，对比传统流串行化与 PDL 在多 SM 层面上的真实微观调度差异（假设主核函数包含第 1 波满载 + 第 2 波尾波，次级核函数包含 Prologue 与 Dependent Compute 两个阶段）：

```text
================================================================================
(A) 传统 CUDA 流串行执行（Traditional Stream Serialization）
================================================================================
时间轴 t ──>  0      4      8     12     16     20     24     28     32 (us)
SM 0..27   : [=== Primary Wave 1 ===][=Primary Tail=][Flush][Launch][Prol][== Sec Compute ==]
SM 28..131 : [=== Primary Wave 1 ===][.... IDLE ....][Flush][Launch][Prol][== Sec Compute ==]
                                     |<-- Tail空置 ->|<-排空+启动气泡->|
                                                      (完全浪费的 SM 算力与延迟)

================================================================================
(B) 编程式依赖启动（PDL: Epilogue / Prologue 跨 SM 重叠）
================================================================================
时间轴 t ──>  0      4      8     12     16     20     24     28 (us)
SM 0..27   : [=== Primary Wave 1 ===][=Pri Tail(触发后Epilogue)=][Flush][== Sec Compute ==]
                                      ^                          ^
                                      | 所有Primary CTA均已派发    | Primary全网格退出+L2刷写完成
                                      | 并触发 launch_dependents  | 硬件释放 griddepcontrol.wait
                                      v                          v
SM 28..131 : [=== Primary Wave 1 ===][Launch][== Sec Prologue ==][wait][== Sec Compute ==]
                                      |<---- 隐藏启动 + 权重TMA预取 ---->|
                                                                        总耗时显著前移 ΔT
```

观察图 (B) 可以发现两个极其关键的微架构细节：

- **尾波空闲 SM 的精准填补**：当 `Primary Wave 1` 在 $t = 8\ \mu\text{s}$ 结束时，`Primary Tail`（仅 28 个 CTA）立即在 SM 0..27 上启动。如果主核函数采用 `triggerAtBlockStart = 1`（或尾波 CTA 很快执行 `cudaTriggerProgrammaticLaunchCompletion()`），GigaThread 在 $t = 8\ \mu\text{s}$ 便感知到**主核函数的全部 CTA 均已派发**，从而**在 `Primary Tail` 执行的同时**，将 `Secondary` 的 CTA 直接塞入空闲的 SM 28..131！
- **同 SM 内的 Epilogue / Prologue 并发**：即使 `Primary` 的最后一波占满全部 132 个 SM，只要每个 SM 的占用率未打满（例如每个 CTA 仅占 SM 寄存器文件的 40% 且 `launch_dependents` 在 Epilogue 之前触发），`Secondary` 的 CTA 仍可在同一 SM 上与 `Primary` 的 Epilogue 共存，提前发起不依赖上游结果的指令与 TMA 预取。

---

## 3. CUDA C++ API、PTX 指令级映射与 CUDA Graph 图边语义

### 3.1 核心 API 完整代码（保留官方标准范式）

在 CUDA C++ 层面，PDL 由主核函数触发点、次级核函数同步点以及主机端可扩展启动属性（`cudaLaunchKernelEx`）三部分构成：

```cpp
__global__ void primary_kernel() {
   // Initial work that should finish before starting secondary kernel

   // Trigger the secondary kernel
   cudaTriggerProgrammaticLaunchCompletion();

   // Work that can coincide with the secondary kernel
}

__global__ void secondary_kernel()
{
   // Independent work

   // Will block until all primary kernels the secondary kernel is dependent on have completed and flushed results to global memory
   cudaGridDependencySynchronize();

   // Dependent work
}

cudaLaunchAttribute attribute[1];
attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attribute[0].val.programmaticStreamSerializationAllowed = 1;
configSecondary.attrs = attribute;
configSecondary.numAttrs = 1;

primary_kernel<<<grid_dim, block_dim, 0, stream>>>();
cudaLaunchKernelEx(&configSecondary, secondary_kernel);
```

### 3.2 精确的 PTX 8.0+（SM 9.0+）指令映射与作用域陷阱

`nvcc` 在针对 `sm_90` 及以上架构编译上述内建函数（Intrinsics）时，会将其直接降级为单条 PTX `griddepcontrol` 硬件指令：

| CUDA C++ 内建函数 | 对应 PTX 指令（PTX ISA 8.0+） | 硬件执行语义与作用域（Scope）细节 |
| --- | --- | --- |
| `cudaTriggerProgrammaticLaunchCompletion()` | `griddepcontrol.launch_dependents;` | **CTA 级信号触发**：通知 GigaThread 当前线程块已完成次级网格启动前的前置工作。一旦主网格的**全部 CTA 均已派发**且**每个 CTA 至少有一个线程执行该指令**（同 CTA 内其余线程重复执行会被硬件幂等忽略），GigaThread 即可派发依赖的次级网格。 |
| `cudaGridDependencySynchronize()` | `griddepcontrol.wait;` | **线程级阻塞同步 + 内存可见点**：挂起**当前执行线程**（注意：并非隐式同步整个线程块！），直到所有前置依赖主核函数完全退出且其全局内存写操作对当前线程可见后才继续执行。 |

<div class="callout" markdown="1">
**高频工程陷阱：CTA 级同步与线程级同步的错配！**

1. **主核函数中过早触发**：如果主核函数在 `cudaTriggerProgrammaticLaunchCompletion()` 之前有必须完成的前置计算，且仅由 `threadIdx.x == 0` 调用该触发函数，则**必须先执行 `__syncthreads()`**，否则线程 0 可能在其他 Warp 尚未完成前置阶段时就提前向 GigaThread 发送触发信号。
2. **次级核函数中漏掉 `__syncthreads()`**：由于 `griddepcontrol.wait` 是**线程级（Thread-level）**指令，若开发者为图省事写成：
   ```cpp
   if (threadIdx.x == 0) {
       cudaGridDependencySynchronize(); // 仅阻塞 thread 0！
   }
   // 致命 Bug：若此处缺失 __syncthreads()，thread 1..127 将直接越过屏障读取未就绪的全局内存！
   float val = primary_out[tid];
   ```
   **正确写法**：要么让所有需要读取上游数据的线程统一执行 `cudaGridDependencySynchronize()`，要么在单个代表线程调用后紧跟 `__syncthreads()`（或使用 TMA 异步拷贝由单个 Warp/线程在 `griddepcontrol.wait` 后发起，其余线程等待 `mbarrier`）。
</div>

### 3.3 CUDA Graph 集成与三种启动属性对照

在 CUDA Graph 中，PDL 既可以通过**流捕获（Stream Capture）**自动转换为编程式图边，也可以通过 `cudaGraphEdgeData` 显式建边：将边的依赖类型设为 `cudaGraphDependencyTypeProgrammatic`，并配合 `cudaGraphKernelNodePortProgrammatic` 或 `cudaGraphKernelNodePortLaunchCompletion` 出端口。

官方流属性与 CUDA Graph 边数据的精确一一对应关系如下：

**模式 A：同流隐式串行化升级（`cudaLaunchAttributeProgrammaticStreamSerialization`）**

```cpp
cudaLaunchAttribute attribute;
attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
attribute.val.programmaticStreamSerializationAllowed = 1;
```

```cpp
cudaGraphEdgeData edgeData;
edgeData.type = cudaGraphDependencyTypeProgrammatic;
edgeData.from_port = cudaGraphKernelNodePortProgrammatic;
```

**模式 B：跨流/显式编程式事件，等待显式触发点（`triggerAtBlockStart = 0`）**

```cpp
cudaLaunchAttribute attribute;
attribute.id = cudaLaunchAttributeProgrammaticEvent;
attribute.val.programmaticEvent.triggerAtBlockStart = 0;
```

```cpp
cudaGraphEdgeData edgeData;
edgeData.type = cudaGraphDependencyTypeProgrammatic;
edgeData.from_port = cudaGraphKernelNodePortProgrammatic;
```

**模式 C：跨流/显式编程式事件，全块派发即触发（`triggerAtBlockStart = 1`）**

```cpp
cudaLaunchAttribute attribute;
attribute.id = cudaLaunchAttributeProgrammaticEvent;
attribute.val.programmaticEvent.triggerAtBlockStart = 1;
```

```cpp
cudaGraphEdgeData edgeData;
edgeData.type = cudaGraphDependencyTypeProgrammatic;
edgeData.from_port = cudaGraphKernelNodePortLaunchCompletion;
```

| 属性 / 图端口模式 | 硬件触发条件 | 典型适用场景 |
| --- | --- | --- |
| `cudaGraphKernelNodePortProgrammatic`<br>（模式 A / 模式 B） | 主核函数所有 CTA 已启动 **且** 全部 CTA 执行了 `cudaTriggerProgrammaticLaunchCompletion()`（若未调用则退化为全网格退出） | 主核函数自身可划分为“核心计算 + 尾部后处理（Epilogue）”两段，开发者希望精确控制次级核函数何时抢占 SM 资源 |
| `cudaGraphKernelNodePortLaunchCompletion`<br>（模式 C，`triggerAtBlockStart = 1`） | 主核函数所有 CTA **刚完成派发（Launch Completion）** 即刻触发，无需修改主核函数源码 | **主核函数是闭源库或不可修改代码**（如第三方内核、标准库算子），但主核函数存在尾波空置或较低 SM 占用率，希望次级核函数尽早启动执行 Prologue |

---

## 4. 内存可见性规则、WAR 原地缓冲区冒险与死锁边界

PDL 打破了传统流边界“先完成一切、再开始一切”的强顺序假设，因此必须从硬件内存模型（CUDA Memory Consistency Model）角度严格审计三类并发风险：**RAW 可见性**、**WAR / WAW 原地缓冲区冒险**，以及**机会主义调度下的死锁**。

### 4.1 RAW（读后写）内存可见性保证与细粒度哨兵轮询

- **默认可见性边界**：在 `secondary_kernel` 执行 `cudaGridDependencySynchronize()` 之前，硬件对 `primary_kernel` 的全局内存写入**不提供任何完成或可见性保证**——相关数据可能仍滞留在主核函数所在 SM 的私有 L1 缓存中，甚至尚未发出写指令。
- **同步后的强保证**：一旦 `cudaGridDependencySynchronize()` 返回，硬件保证所有上游依赖网格的全部 CTA 已执行完毕，且其对全局内存的所有写入均已刷新至内存一致点并对调用线程可见（等价于传统流边界的内存语义）。
- **进阶模式：细粒度哨兵轮询（Fine-Grained Sentinel / Tile-Level Producer-Consumer）**：
  - 若 `primary_kernel` 以分块（Tile）粒度逐步产出数据，可在每个 Tile 写回完成后，使用设备级释放语义（`cuda::atomic_ref<int, cuda::thread_scope_device>` + `cuda::memory_order_release`）写入一个哨兵标记（Sentinel Flag）。
  - `secondary_kernel` 在调用 `cudaGridDependencySynchronize()` **之前**，可通过 `cuda::memory_order_acquire` 轮询该哨兵标记，一旦某个 Tile 就绪即刻开始消费，从而实现跨核函数的 Tile 级流水线重叠！
  - **强制规范**：即便已通过哨兵轮询消费了全部所需数据，次级核函数在退出前**仍必须调用一次 `cudaGridDependencySynchronize()`**（以满足 CUDA 编程模型与驱动程序对网格依赖生命周期的完整性约束）。

### 4.2 WAR（先读后写）与 WAW（先写后写）原地缓冲区冒险

这是将 PDL 引入 PyTorch Inductor、TensorRT-LLM 或自研内存池（Memory Planner）时**最隐蔽、最容易引发偶发静默数据损坏（Silent Data Corruption）的工程灾难**。

考虑静态内存复用器（Static Memory Planner）在传统串行流下生成的常见内存布局：

```text
Buffer A（静态复用池槽位 #0）  |  Buffer B（静态复用池槽位 #1）
-------------------------------------------------------------
1. primary_kernel  : 读取 A，计算并写入 B
2. 内存复用器判定   : primary 结束后 A 生命周期终止，可将 A 复用为 secondary 的输出缓冲！
3. secondary_kernel:
   - Prologue（在 cudaGridDependencySynchronize() 之前）: 将输出缓冲 A 清零！
   - Sync: cudaGridDependencySynchronize()
   - Dependent Compute: 读取 B，计算并累加写入 A
```

在传统流中，上述代码完全正确；但开启 PDL 后，**灾难立即发生**：

1. **WAR 冒险（Write-After-Read Hazard）**：`secondary_kernel` 的 Prologue 在 `primary_kernel` 尚未结束时抢先将 Buffer A 清零，而此时 `primary_kernel` 的尾波 CTA **仍在读取 Buffer A**！结果导致 `primary_kernel` 读到被提前抹零的脏数据，继而污染 Buffer B。
2. **WAW 冒险（Write-After-Write Hazard）**：同理，若 `secondary_kernel` 试图在 Prologue 中对与 `primary_kernel` 共享的 Scratchpad / Workspace 执行清零或原地初始化，就会覆盖 `primary_kernel` 尚未写完的数据。

<div class="callout" markdown="1">
**PDL 内存安全铁律（Memory Aliasing Invariant）**：
在 `secondary_kernel` 调用 `cudaGridDependencySynchronize()` **之前**的 Prologue 阶段，任何写操作（包括清零、原子初始化、Scratchpad 写入）所访问的地址区间 $W_{\text{sec, prologue}}$，必须与 `primary_kernel` 的全部读集合 $R_{\text{pri}}$ 和写集合 $W_{\text{pri}}$ 满足严格不相交条件：
$$W_{\text{sec, prologue}} \cap \left(R_{\text{pri}} \cup W_{\text{pri}}\right) = \varnothing$$
在基于静态内存池的推理引擎中，启用 PDL 必须延长 `primary_kernel` 输入/临时缓冲区的生命周期至 `secondary_kernel` 的同步点之后（或在编译器层面禁止将上游活跃张量复用给下游的 Prologue 写缓冲）。
</div>

### 4.3 机会主义调度与双向同步死锁

CUDA 规范明确指出：**PDL 的并发执行是机会主义的（Opportunistic），绝非硬件保证**。在以下任意场景中，次级核函数都会退化为在主核函数完全退出后才启动：

- 运行在计算能力低于 9.0（如 Ampere A100 / Ada）的 GPU 上；
- 主核函数的并发 CTA 占满了全部 SM 的寄存器/共享内存/块槽位，无任何空闲资源可供提前派发；
- 使用 Nsight Compute 进行单核剖析（Kernel Profiling）或驱动层强制串行化调试时。

因此，**绝对禁止在主核函数中等待次级核函数的任何信号（例如主核函数轮询次级核函数写入的标志位）**。一旦硬件选择串行调度，主核函数将无限期自旋等待一个尚未被派发的次级核函数，必然触发永久死锁（Deadlock）。反过来，单向的“次级核函数轮询主核函数哨兵”在逻辑上不会因资源饥饿而死锁，因为依据触发条件，只有当主核函数的**所有 CTA 都已成功驻留到 SM 上开始执行**之后，次级核函数才会被派发，主核函数的推进不依赖于次级核函数释放 SM。

---

## 5. 定量性能模型：小批量 LLM Decode 延迟收益推导

为了准确评估 PDL 在实际 AI 基础设施中的投入产出比，我们在 **NVIDIA H100 SXM5（132 个 SM，3.35 TB/s HBM3）** 上建立小批量 LLM Decode 阶段的端到端延迟拆解模型。

### 5.1 单边界重叠收益公式

考虑相邻的两个依赖算子（例如 `RMSNorm` 作为 Primary，`QKV Projection Small-M GEMM` 作为 Secondary）。设：

- $T_{\text{pri}}$：主核函数总执行时间，其中 $T_{\text{pri, post}}$ 为从所有 CTA 触发 `launch_dependents` 到主核函数全网格退出并完成 L2 刷新的剩余时间（包含尾波与 Epilogue）；
- $T_{\text{launch}}$：传统流或 CUDA Graph 中相邻核函数切换的启动与派发开销（典型值 $1.5\text{--}3.0\ \mu\text{s}$）；
- $T_{\text{prol}}$：次级核函数在 `cudaGridDependencySynchronize()` 之前可独立执行的前导工作时间（例如索引计算、SMEM 初始化、通过 TMA 预取权重矩阵 $W_{QKV}$ 的首个 $K$-Tile，典型值 $1.5\text{--}3.5\ \mu\text{s}$）；
- $T_{\text{dep}}$：次级核函数在同步点之后的依赖计算时间。

在**传统串行模式**下，两算子总耗时为：
$$T_{\text{serial}} = T_{\text{pri}} + T_{\text{launch}} + T_{\text{prol}} + T_{\text{dep}}$$

在**理想 SM 资源充足的 PDL 模式**下，`Secondary` 的启动延迟与前导阶段与 `Primary` 的后段并行重叠，因此同步点最早在 $\max(T_{\text{pri, post}},\; T_{\text{launch}} + T_{\text{prol}})$ 时刻放行。由此得到单边界最大可节省的延迟为：
$$\Delta T_{\text{saved}} = \min\!\left(T_{\text{pri, post}},\; T_{\text{launch}} + T_{\text{prol}}\right)$$

对应的 PDL 总耗时为：
$$T_{\text{PDL}} = T_{\text{serial}} - \Delta T_{\text{saved}}$$

### 5.2 80 层 Llama-3 70B 小批量 Decode 端到端收益测算

以 Tensor Parallel = 4 或 8 部署下的 80 层 Decoder-Only 模型、Batch Size $B \in [1, 8]$ 的 Decode 步骤为例：

- 单个 Transformer Layer 包含约 $6\text{--}8$ 个强数据依赖的核函数边界：
  1. `RMSNorm` $\to$ `QKV GEMV`（QKV 核函数在 Prologue 中预取首个权重 Tile $W_{QKV}$）
  2. `QKV GEMV` $\to$ `RoPE + KV Cache Write`
  3. `RoPE` $\to$ `FlashDecoding / PagedAttention`
  4. `Attention` $\to$ `O-Proj GEMV`（O-Proj 核函数在 Prologue 中预取权重 $W_O$）
  5. `AllReduce / Residual + RMSNorm` $\to$ `Gate/Up GEMV`（预取权重 $W_{\text{gate/up}}$）
  6. `SwiGLU Activation` $\to$ `Down-Proj GEMV`（预取权重 $W_{\text{down}}$）
- 全模型 80 层共包含约 $N_{\text{bound}} \approx 80 \times 6.25 = 500$ 个可启用 PDL 的串行边界。
- 在小批量 Decode 场景下，各核函数单次执行仅 $8\text{--}25\ \mu\text{s}$；由于 `RMSNorm` / `RoPE` / `SwiGLU` 的 CTA 数极少（常为 $B \sim 32$ 个 CTA，远小于 H100 的 132 个 SM），芯片上存在**超过 75% 的空闲 SM** 可供次级 GEMV 核函数瞬间抢占！
- 代入典型实测参数：$T_{\text{launch}} \approx 1.8\ \mu\text{s}$，$T_{\text{prol}} \approx 1.7\ \mu\text{s}$（权重首块 TMA 加载 + 描述符与累加器初始化），$T_{\text{pri, post}} \approx 2.5\ \mu\text{s}$，则单边界平均节省：
  $$\Delta T_{\text{saved}} = \min(2.5,\; 1.8 + 1.7) = 2.5\ \mu\text{s}$$
- 汇总至整个 Decode Step（生成一个 Token 的 Inter-Token Latency，ITL）：
  $$\Delta \text{ITL} = 500 \times 2.5\ \mu\text{s} = 1.25\ \text{ms/token}$$
- 若基准 CUDA Graph 下的单步解码延迟为 $12.5\ \text{ms/token}$，仅通过引入 PDL 即可将 ITL 压低至 $11.25\ \text{ms/token}$，获得 **约 $10\%$ 的端到端解码加速**——而且**零额外算力消耗、零数值精度改变、无需重写底层融合算子**。

### 5.3 边界分析：何时 PDL 收益趋近于零？

| 工作负载特征 | 典型代表 | PDL 收益 | 根本硬件原因 |
| --- | --- | --- | --- |
| **短核函数 + 低 CTA 数 / 明显尾波 + 高权重预取需求** | LLM 小批量 Decode、MoE Router $\to$ Grouped GEMM | **高（$6\%\text{--}15\%$ 端到端加速）** | 大量空闲 SM 可立即接纳次级核函数，启动气泡与 Prologue 占总时间比重高 |
| **长核函数 + 全 SM 满载多波次（Compute-Bound）** | 大批量 Prefill GEMM（$M=4096$，单核 $> 300\ \mu\text{s}$） | **极低（$< 1\%$）** | 前 $k-1$ 波 SM 资源 100% 饱和，次级核函数无法提前上线；且 $2.5\ \mu\text{s}$ 收益在 $300\ \mu\text{s}$ 中可忽略 |
| **次级核函数无独立工作** | 仅读取上游标量并直接写回的极简 Elementwise 算子 | **仅隐藏 $T_{\text{launch}}$（约 $1.5\text{--}2.5\ \mu\text{s}$）** | $T_{\text{prol}} \approx 0$，次级核函数刚上线便立刻卡死在 `griddepcontrol.wait` |

---

## 6. 工程实战模板：RMSNorm $\to$ GEMV 权重预取与显式 CUDA Graph 建边

下面的工程级代码片段演示了如何在实际推理引擎中将 `RMSNorm` 与后续线性投影核函数通过 PDL 连接：主核函数完成归一化并触发启动后继续写出调试/量化统计信息，而次级核函数在等待上游激活值 `norm_out` 就绪之前，先将不依赖上游结果的权重分块 `weight_tile` 预取到共享内存中。

```cpp
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// 主核函数：RMSNorm（产生激活输出 norm_out，并在触发后执行尾声 Epilogue）
__global__ void rmsnorm_primary_kernel(
    const half* __restrict__ x,
    const half* __restrict__ gamma,
    half* __restrict__ norm_out,
    float* __restrict__ rms_stats, // 仅用于统计/动态量化缩放因子，非紧邻 GEMV 首步必需
    int hidden_dim,
    float eps)
{
    int row = blockIdx.x;
    // 1. 核心计算：归约求平方和并写出 norm_out[row, :]
    // （此处省略具体 Warp/Block Reduction 细节，假设完成后执行块内同步）
    __syncthreads();

    // 2. 编程式触发：所有 CTA 均已完成各自前置阶段，通知 GigaThread 预启动次级网格
    //    注意：必须在 __syncthreads() 之后触发，确保全块进度一致
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }

    // 3. 可与次级核函数 Prologue 重叠的 Epilogue 工作（例如写出独立统计量）
    if (threadIdx.x == 0 && rms_stats != nullptr) {
        rms_stats[row] = 1.0f; // 示例尾声写回
    }
}

// 次级核函数：Small-M 线性投影（在等待 norm_out 期间提前预取只读权重 W）
__global__ void linear_secondary_kernel(
    const half* __restrict__ norm_out, // 依赖主核函数输出
    const half* __restrict__ weight,   // 独立只读权重矩阵，可在 Prologue 中提前加载
    half* __restrict__ y_out,          // 独立输出缓冲（严格不与 x 复用！）
    int hidden_dim,
    int out_features)
{
    extern __shared__ half smem_w[];
    int out_col = blockIdx.x * blockDim.x + threadIdx.x;

    // 1. Prologue（不依赖 norm_out）：计算索引、初始化累加器、预取首个权重分块
    float acc = 0.0f;
    if (out_col < out_features) {
        // 提前发起只读权重加载，利用空闲内存带宽隐藏延迟
        smem_w[threadIdx.x] = weight[out_col];
    }
    // 严禁在此处向主核函数的输入缓冲 x 执行任何写操作（防止 WAR 冒险）！

    // 2. 网格级内存同步：阻塞直到 rmsnorm_primary_kernel 全部退出且 norm_out 全局可见
    //    此处让所有线程均执行，避免漏掉 __syncthreads() 导致其他线程越界读取
    cudaGridDependencySynchronize();
    __syncthreads();

    // 3. Dependent Compute：安全读取 norm_out 并完成点积累加
    if (out_col < out_features) {
        acc += __half2float(norm_out[0]) * __half2float(smem_w[threadIdx.x]);
        y_out[out_col] = __float2half(acc);
    }
}

// 显式在 CUDA Graph 中通过边数据配置 PDL 依赖
void add_pdl_edge_in_graph(
    cudaGraph_t graph,
    cudaGraphNode_t primary_node,
    cudaGraphNode_t secondary_node,
    bool trigger_at_block_start)
{
    cudaGraphEdgeData edgeData = {};
    edgeData.type = cudaGraphDependencyTypeProgrammatic;
    edgeData.from_port = trigger_at_block_start
        ? cudaGraphKernelNodePortLaunchCompletion
        : cudaGraphKernelNodePortProgrammatic;
    edgeData.to_port = cudaGraphKernelNodePortDefault;

    // 将编程式依赖边接入 CUDA Graph
    cudaGraphAddDependencies(graph, &primary_node, &secondary_node, &edgeData, 1);
}
```

<div class="callout" markdown="1">
**性能调优与 Profiling 检查清单（Nsight Systems / Nsight Compute）**：
1. **Nsight Systems 可视化验证**：在 Nsight Systems 时间轴中放大相邻两个 Kernel，若 PDL 生效，可直接看到 `secondary_kernel` 的执行条与 `primary_kernel` 尾部在纵向上下**交叠显示**；若仍完全串行，需依次检查：（a）GPU 是否 $\ge \text{SM 9.0}$；（b）`primary_kernel` 是否占满全部 SM 导致无空槽位；（c）是否遗漏 `cudaLaunchAttributeProgrammaticStreamSerialization` 或图边 `cudaGraphDependencyTypeProgrammatic`。
2. **控制次级核函数寄存器/共享内存占用**：若 `primary_kernel` 尾波后所有 SM 均已满载，只有当单 SM 能同时容纳 1 个主 CTA 与 1 个次 CTA（即两者的寄存器总需求 $\le 65536$ 且 SMEM 总需求 $\le \text{SMEM}_{\max}$）时，才能触发同 SM 级 Epilogue/Prologue 重叠。
</div>

---

## 7. 深度思考与实战自测题

{% details 自测题 1：排查静态内存池引入 PDL 后的静默数据损坏（WAR 冒险诊断） %}

**题目背景**：某推理引擎针对 H100 开启了 PDL 加速。其内部静态内存规划器（Static Memory Planner）为同一流中的两个连续算子分配了如下缓冲区（两者复用同一块显存 `buf_0`）：

- `primary_kernel(in = buf_0, out = buf_1)`：共启动 160 个 CTA，读取 `buf_0` 中的激活值，完成 LayerNorm 后写出至 `buf_1`，并在尾部执行统计量更新。
- `secondary_kernel(in = buf_1, out = buf_0)`：配置了 `cudaLaunchAttributeProgrammaticStreamSerialization = 1`。开发者为了加速 GEMM 的 Split-K 累加，在 `secondary_kernel` 开头（`cudaGridDependencySynchronize()` **之前**）插入了一段代码，将输出缓冲区 `buf_0` 全部清零，随后调用 `cudaGridDependencySynchronize()`，再读取 `buf_1` 进行矩阵乘并原子累加到 `buf_0`。

上线后发现在小批量请求下模型输出偶尔出现乱码，但在 A100 上测试却 100% 正确。

**问题**：
1. 为什么该 Bug 在 A100 上 100% 不复现，而在 H100 上却偶发乱码？
2. 画出引发数据损坏的具体微架构竞态时序。
3. 给出两种工程上完全正确的修复方案，并比较两者的性能取舍。

---

**参考解答与推导**：

1. **跨代架构表现差异的原因**：
   - A100 的计算能力为 SM 8.0，**不支持 PDL 重叠执行**；即便主机端传入了 `cudaLaunchAttributeProgrammaticStreamSerialization = 1`，驱动在 A100 上仍会退化为传统流串行化执行（等 `primary_kernel` 全部退出且刷新 L2 后才启动 `secondary_kernel`），因此 `buf_0` 的读写在时间上完全隔离，不会暴露 Bug。
   - H100（SM 9.0）启用硬件 PDL 预启动后，`primary_kernel` 的 160 个 CTA 在 132 个 SM 上分为第 1 波（132 个 CTA）和尾波（28 个 CTA）。当尾波在 SM 0..27 上运行时，SM 28..131 处于空闲状态，GigaThread 会立即将 `secondary_kernel` 的 CTA 派发上去并发执行 Prologue。

2. **WAR（Write-After-Read）冒险竞态时序**：
   ```text
   SM 0..27   (Primary Tail CTA) : [正在读取 buf_0[k] ...] ──> 读到已被抹零的 0.0! ──> 写出错误 buf_1
   SM 28..131 (Secondary Prologue): [提前启动] ──> 执行 buf_0[k] = 0.0 (WAR 覆盖!) ──> griddepcontrol.wait
   ```
   `secondary_kernel` 的 Prologue 在 `cudaGridDependencySynchronize()` 之前覆写了 `primary_kernel` 仍在读取的输入缓冲 `buf_0`，构成典型的跨网格 **WAR 冒险**。由于调度重叠窗口取决于每个 CTA 的访存抖动，该 Bug 表现为难以复现的偶发静默数据损坏。

3. **两种正确修复方案及性能权衡**：
   - **方案 A（延迟清零至同步点之后）**：将 `buf_0` 的清零操作移动到 `cudaGridDependencySynchronize()` 之后执行（仅在 Prologue 中保留无副作用的只读权重预取与寄存器/SMEM 初始化）。
     - *优点*：不增加任何显存峰值占用，无需改动内存规划器。
     - *缺点*：损失了原本打算通过 PDL 隐藏的“输出缓冲清零”延迟（但权重预取和网格启动延迟依然被隐藏）。
   - **方案 B（在内存规划器中延长上游读缓冲生命周期，解除别名）**：修改静态内存规划器的活跃区间分析（Liveness Analysis），规定若边 $(u \to v)$ 启用了 PDL，则 $u$ 的所有输入缓冲（Read Set）与 $v$ 的 Prologue 写缓冲（Prologue Write Set）不可共享同一显存槽位（为 `secondary_kernel` 分配独立槽位 `buf_2`）。
     - *优点*：完整保留 `secondary_kernel` 在 Prologue 中并行清零输出缓冲的性能收益。
     - *缺点*：略微增加该层激活缓冲区的显存峰值占用。

{% enddetails %}

{% details 自测题 2：H100 多波次 SM 资源约束下的 PDL 收益定量推导 %}

**题目背景**：在一台拥有 $S = 132$ 个 SM 的 H100 GPU 上运行一对相连的核函数 `Primary` 与 `Secondary`，两者受限于寄存器用量，**每个 SM 在任意时刻最多只能驻留 1 个 CTA**（即 Primary 与 Secondary 不能在同一 SM 上共存，只能跨 SM 重叠）。已知：

- `Primary` 每个 CTA 耗时 $10\ \mu\text{s}$：其中前 $2\ \mu\text{s}$ 后立刻执行 `cudaTriggerProgrammaticLaunchCompletion()`，后 $8\ \mu\text{s}$ 为可重叠计算与写回；全局刷新额外耗时忽略不计（计入最后 $8\ \mu\text{s}$ 内）。
- `Secondary` 共 100 个 CTA；网格启动派发开销 $T_{\text{launch}} = 2\ \mu\text{s}$；每个 CTA 的 Prologue 耗时 $T_{\text{prol}} = 4\ \mu\text{s}$，同步点后的 Dependent Compute 耗时 $T_{\text{dep}} = 12\ \mu\text{s}$。

**问题**：
1. 当 `Primary` 的网格规模为 **160 个 CTA** 时，分别计算传统串行模式与 PDL 模式的总执行时间，以及 PDL 节省的绝对时间与加速比。
2. 若业务输入变大，使 `Primary` 的网格规模恰好变为 **264 个 CTA**（$2 \times 132$），此时 PDL 还能节省多少时间？请从硬件资源槽位角度给出精确推导。

---

**参考解答与推导**：

**第 1 问：`Primary` 为 160 个 CTA**

- **主核函数波次分解**（每 SM 限驻留 1 个 CTA）：
  - 第 1 波：132 个 CTA 占满 SM 0..131，执行时间 $[0,\; 10]\ \mu\text{s}$。
  - 第 2 波（尾波）：剩余 $160 - 132 = 28$ 个 CTA 在 $t = 10\ \mu\text{s}$ 派发至 SM 0..27，执行时间 $[10,\; 20]\ \mu\text{s}$。
  - 因此，主核函数总耗时 $T_{\text{pri}} = 20\ \mu\text{s}$。

- **传统串行模式总耗时**：
  - $t = 20\ \mu\text{s}$：`Primary` 全网格退出。
  - $t \in [20,\; 22]\ \mu\text{s}$：`Secondary` 启动延迟 $T_{\text{launch}} = 2\ \mu\text{s}$。
  - $t \in [22,\; 38]\ \mu\text{s}$：`Secondary` 的 100 个 CTA 一次性全部装入 132 个 SM（仅 1 波），执行 Prologue ($4\ \mu\text{s}$) + Dependent ($12\ \mu\text{s}$) $= 16\ \mu\text{s}$。
  - **传统总耗时**：
    $$T_{\text{serial}} = 20 + 2 + 4 + 12 = 38\ \mu\text{s}$$

- **PDL 模式精确硬件时序**：
  - 所有 160 个 Primary CTA 何时全部触发 `launch_dependents`？
    - 第 1 波（132 个 CTA）在 $t = 2\ \mu\text{s}$ 触发；
    - 尾波（最后 28 个 CTA）于 $t = 10\ \mu\text{s}$ 才上线，因此于 $t = 10 + 2 = 12\ \mu\text{s}$ 执行 `launch_dependents`。
  - $t = 12\ \mu\text{s}$：GigaThread 收到全网格触发完成信号，立即启动 `Secondary`（启动耗时 $2\ \mu\text{s}$，于 $t = 14\ \mu\text{s}$ 派发上线）。
  - 此时空闲 SM 数量为 $132 - 28 = 104$ 个，**恰好足以一次性容纳 `Secondary` 的全部 100 个 CTA**（SM 28..127）！
  - $t \in [14,\; 18]\ \mu\text{s}$：`Secondary` 全部 100 个 CTA 并行执行 Prologue（耗时 $4\ \mu\text{s}$），并于 $t = 18\ \mu\text{s}$ 到达 `cudaGridDependencySynchronize()` 阻塞等待。
  - $t = 20\ \mu\text{s}$：`Primary` 尾波全部退出，硬件立刻释放 `griddepcontrol.wait`！
  - $t \in [20,\; 32]\ \mu\text{s}$：`Secondary` 全部 100 个 CTA 执行 Dependent Compute（$12\ \mu\text{s}$），于 $t = 32\ \mu\text{s}$ 全部完成。
  - **PDL 总耗时与收益**：
    $$T_{\text{PDL}} = 32\ \mu\text{s}, \qquad \Delta T_{\text{saved}} = 38 - 32 = 6\ \mu\text{s} \quad (\text{加速比 } \frac{38}{32} = 1.1875\times,\; \text{延迟降低 } 15.8\%)$$
    注意：$T_{\text{launch}} + T_{\text{prol}} = 2 + 4 = 6\ \mu\text{s}$ 被完全折叠隐藏在 `Primary` 尾波剩余的 $8\ \mu\text{s}$ 中！

---

**第 2 问：`Primary` 增至 264 个 CTA（恰好满 2 波）**

- 第 1 波（132 个 CTA）：$[0,\; 10]\ \mu\text{s}$；第 2 波（132 个 CTA）：$[10,\; 20]\ \mu\text{s}$。
- 尽管全网格在 $t = 12\ \mu\text{s}$ 就触发了 `launch_dependents`，且 GigaThread 在 $t = 14\ \mu\text{s}$ 就完成了 `Secondary` 网格的前端启动准备（**注意：网格前端 Launch 准备与描述符配置仍可在 $t \in [12, 14]\ \mu\text{s}$ 提前完成，隐藏了 $T_{\text{launch}} = 2\ \mu\text{s}$！**），但由于第 2 波占满了全部 132 个 SM 且每 SM 只能驻留 1 个 CTA，在 $t \in [14,\; 20]\ \mu\text{s}$ 期间**没有任何空闲 SM 槽位**可供 `Secondary` 的 CTA 上线执行 Prologue！
- 直到 $t = 20\ \mu\text{s}$ `Primary` 退出释放 SM 后，`Secondary` 的 100 个 CTA 才能立刻上线执行 Prologue ($4\ \mu\text{s}$) + Dependent ($12\ \mu\text{s}$)，于 $t = 36\ \mu\text{s}$ 结束。
- **结论**：
  - 此时 $T_{\text{PDL}} = 36\ \mu\text{s}$（相比 $T_{\text{serial}} = 38\ \mu\text{s}$ 仅节省了前置启动开销 $T_{\text{launch}} = 2\ \mu\text{s}$，而 Prologue 的 $4\ \mu\text{s}$ **无法重叠**）。
  - **工程启示**：当上游核函数刚好打满整波次且单 SM 占用率高到无法共存第二个 CTA 时，PDL 仍能隐藏前端启动延迟，但若想同时隐藏 Prologue，必须降低单 CTA 资源占用以允许同 SM 并发，或在存在尾波不均衡（或 CTA 完成时间自然抖动）的场景中释放空闲 SM。

{% enddetails %}
