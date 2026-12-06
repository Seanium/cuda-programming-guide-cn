在现代 Ampere（`sm_80`）、Hopper（`sm_90`）与 Blackwell（`sm_100`）GPU 上，Tensor Core 的算力增长速度远超 HBM 显存带宽与片上寄存器带宽。决定 GEMM、FlashAttention、3D Stencil 以及稀疏 MoE 算子真实吞吐上限的，往往不是乘加指令本身，而是**数据如何以最低的寄存器开销、最少的指令发射数和零 Bank 冲突的方式，在 Global Memory（HBM）、Shared Memory（SMEM）与 Distributed Shared Memory（DSMEM）之间形成永不断流的异步流水线**。本精学版将以**三代数据搬运微架构演进、`CUtensorMap` 布局与对齐约束、Generic/Async Proxy 内存定序、硬件 Bank Swizzle 数学证明**为主线，彻底打通 `cp.async`（LDGSTS）、TMA 与 STAS 的底层工程脉络。

## 一、全局视角：三代 Global ↔ Shared 搬运微架构演进

要理解为何 NVIDIA 在 Hopper 中专门为多维数据搬运新增独立硅片模块（TMA），必须先把数据穿越 GPU 内存层次的路径看透。下方交互式图谱展示了 CUDA 内存层级与硬件作用域边界（特别是 Hopper 新增的 Cluster 级 Distributed SMEM）：

<div data-widget="cuda-memory-hierarchy"></div>

从 Volta 到 Hopper/Blackwell，CUDA 线程块将全局内存瓦片（Tile）搬运至共享内存的硬件机制经历了三次代际跃迁：

```text
【第 1 代：同步两步拷贝 LDG + STS（Volta / Turing 及更早架构）】
  Global (HBM) ──▶ L2 ──▶ L1 ──▶ [ Register File (RF) ] ──▶ Shared Memory (SMEM)
                                   ▲ 痛点：占据寄存器容量与 RF 读写端口；
                                     所有线程都要算地址、做边界判断、发射两条指令

【第 2 代：逐元素异步拷贝 LDGSTS / cp.async（Ampere sm_80+）】
  Global (HBM) ──▶ L2 ──┬──(4B/8B: L1 ACCESS)──▶ L1 ──┐
                        └──(16B:   L1 BYPASS)─────────┴──▶ Shared Memory (SMEM)
                        [ 彻底绕过 Register File! ]
                        ▲ 剩余痛点：仍需每个线程各自计算地址、处理越界分支并发射指令

【第 3 代：硬件张量引擎 TMA（Hopper sm_90+ / Blackwell sm_100+）】
  单个选举线程 (elect_sync) ──(发射 1 条指令 + 坐标)──▶ [ 独立 TMA 硬件引擎 (Async Proxy) ]
                                                            │
      Global (HBM) ──▶ L2 ──▶ [ 1D–5D 地址计算 | OOB 自动填零 | 硬件 Swizzle | Multicast ]
                                                            │
                                                            ▼
                                     本地 SMEM / Cluster 内多块 DSMEM + 自动扣减 mbarrier Tx-Count
                        ▲ 质变：单线程发射、零地址计算指令、硬件零填充、硬件消除 Bank 冲突、支持双向与规约写回
```

下表从硬件微架构维度完整对比三代 Global ↔ Shared 拷贝机制，并纳入 Hopper 新增的细粒度跨块写入指令 **STAS**：

| 对比维度 | 第 1 代：`LDG` + `STS`<br>（全架构通用） | 第 2 代：`LDGSTS` / `cp.async`<br>（Ampere `sm_80+`） | 第 3 代：**TMA**（`cp.async.bulk*`）<br>（Hopper `sm_90+` / Blackwell `sm_100+`） | 簇内微粒传输：**STAS**（`st.async`）<br>（Hopper `sm_90+`） |
| --- | --- | --- | --- | --- |
| **物理数据路径** | HBM → L2 → L1 → **RF** → SMEM | HBM → L2 → (L1) → SMEM（**绕过 RF**） | HBM ↔ L2 ↔ **TMA 硬件引擎** ↔ SMEM / DSMEM | **RF** → SM-to-SM 互联 → 远端 DSMEM |
| **寄存器占用与 RF 带宽** | 高（暂存数据并双倍消耗 RF 端口） | **零暂存寄存器**（不经 RF） | **极低**（仅单个线程持有坐标与指令发射） | 仅源数据位于寄存器 |
| **发起线程模型** | 块内所有搬运线程各自发射 | 块内所有搬运线程各自发射 | **单线程发射**（推荐 `elect_sync` / `invoke_one`） | 各发送线程各自发射 |
| **支持拷贝方向** | 双向（任意） | **仅 Global → `shared::cta`** | Global ↔ `shared::cta`；Global → `shared::cluster`（多播）；`shared::cta` → `shared::cluster` | **仅 Register → `shared::cluster`**（远端 DSMEM） |
| **单次传输粒度** | 1 / 2 / 4 / 8 / 16 B | 4 / 8 B（L1 Access）、16 B（L1 Bypass） | 1D：16 B 的任意倍数；多维：1D–5D Tensor Box（最大数万字节） | 4 / 8 / 16 B |
| **越界与多维地址计算** | 软件手写地址计算与分支掩码 | 软件手写地址计算与分支掩码 | **硬件坐标引擎** + 自动 OOB 填零（读）/ 丢弃（写） | 软件计算远端地址 |
| **片上 Bank Swizzle** | 软件手工异或或 Padding（浪费 SMEM） | 软件手工异或或 Padding | **硬件传输期自动 Swizzle / Unswizzle** | 无 |
| **集群多播 / 硬件规约** | 不支持 | 不支持 | **支持 TMA Multicast 与 TMA Reduction** | 不支持 |
| **内存模型代理** | Generic Proxy（同步） | Async Thread（异步线程） | **Async Proxy**（需代理栅栏显式定序） | Async Thread（异步线程） |
| **完成同步机制** | 隐式同步 + `__syncthreads()` | `cp.async.wait_group` / `mbarrier` | 读入：`mbarrier`（Tx-Count 字节计数）；写回：`bulk async-group` | 远端 `mbarrier`（Tx-Count 字节计数） |

<div class="callout" markdown="1">
**核心架构认知：为什么 TMA 是 Warp Specialization（如 FlashAttention-3 / Hopper GEMM）的基石？**

在 `LDGSTS` 时代，即便数据绕过了寄存器文件，整个线程块（甚至多个 Warp）仍必须执行大量的整数地址算术（`IMAD`）、越界预测（`ISETP`）与发射 `LDGSTS` 指令，导致指令发射槽位与寄存器仍被搬运逻辑瓜分。而在 Hopper/Blackwell 上，**单个生产者 Warp 中的单个选举线程**只需发射极少数几条 `cp.async.bulk.tensor` 指令，就能驱动整个 CTA 几十 KB 的多维 Tile 加载；其余 31 个通道乃至整个 Producer Warp 几乎零寄存器开销，从而可以通过 `setmaxnreg.dec` 主动归还寄存器给 Consumer Warp（执行 `WGMMA` / `tcgen05.mma` 的计算 Warp），实现极致的寄存器重分配与计算-访存完全重叠。
</div>

## 二、LDGSTS（`cp.async`）深度解析与多级流水线建模

### 2.1 L1 ACCESS vs. L1 BYPASS：为什么 16 字节对齐是分水岭？

在 Ampere 及后续架构中，`cp.async` 指令存在两种硬件缓存路径：
- **4 字节 / 8 字节拷贝 → 强制 L1 ACCESS 模式（`cp.async.ca`）**：数据从 L2 返回后会先写入 SM 的 L1 数据缓存，再写入 Shared Memory。当搬运的是流式一次性张量块（如 GEMM 的 $A/B$ 分块）时，这会严重挤占宝贵的 L1 缓存行，驱逐核函数中其他不规则标量或查找表的热数据。
- **16 字节拷贝 → 支持 L1 BYPASS 模式（`cp.async.cg`）**：数据直接从 L2 绕过 L1 写入 Shared Memory，既避免了 L1 缓存污染，又减少了 L1 Tag 查找的功耗与争用。

工程实践规则：使用 `cuda::memcpy_async` 时，务必传入 `cuda::aligned_size_t<16>(bytes)`（或保证源/目的地址均 16 字节对齐且单线程搬运 16B `float4`/`int4`），并在可能的情况下使全局与共享内存基址满足 **128 字节对齐**以最大化单个 L2 缓存行（128B）的传输效率。

### 2.2 API 性能陷阱：`cooperative_groups` 自动提交 vs. 静态流水线空提交

官方第 4.13.1.1 与 4.13.1.2 节揭示了两个极易被忽略的编译器与 PTX 代码生成细节：

1. **条件代码批量发射陷阱**：`cooperative_groups::memcpy_async` 在每次调用后都会**自动发射一条 `cp.async.commit_group`**。在 Stencil 核函数需要连续加载左 Halo、中心区、右 Halo 三个区域时，这会产生 3 个独立的提交组，增加了硬件记分板跟踪开销；而 `cuda::memcpy_async(..., barrier)` 或底层 `__pipeline_memcpy_async()` + 单次 `__pipeline_commit()` 可将多条分散在条件分支中的加载聚合成单个批次统一提交。
2. **恒定深度空提交（Dummy Commit）技巧**：在多级预取循环（`num_stages` 级流水线）的尾部，当 `fetch_batch >= batch_size` 已经没有新数据可拉取时，为什么仍必须执行 `pipeline.producer_commit()` 或 `__pipeline_commit()`？
   - 底层 PTX 指令 `cp.async.wait_group N` 中的参数 `N` **必须是编译期立即数**（表示“允许最多保留 `N` 个未完成提交组”）。
   - 如果循环尾端跳过 commit，剩余在途组数会在运行时逐轮递减（`num_stages-1 → num_stages-2 → ... → 0`），编译器只能退化为分支跳转表或每次等待全部完成（`wait_group 0`），破坏尾波流水线重叠。
   - 保持每轮迭代**无条件提交一次空组**，就可以让 `cuda::pipeline_consumer_wait_prior<num_stages - 1>(pipeline)` 在全循环生命周期内始终编译为单条零分支的 `cp.async.wait_group (num_stages - 1)` 指令！

### 2.3 底层原语 `__pipeline_arrive_on` 的“净零到达计数”语义

在第 4.13.1.3 节的 Warp 特化生产者-消费者代码中，底层原语写法出现了连续两行看似重复的调用：

```cpp
__pipeline_memcpy_async(buffer + i * buffer_len + threadIdx.x, in + i * buffer_len + threadIdx.x, cuda::aligned_size_t<4>(sizeof(float)));
__pipeline_arrive_on(filled[i % 2]);
__mbarrier_arrive(filled[i % 2]);  /* buffer_(i%2) is filled */
```

为什么调用了 `__pipeline_arrive_on` 之后，**还必须再调用一次 `__mbarrier_arrive`**？
- 硬件层面，`__pipeline_arrive_on(bar)`（对应 PTX `cp.async.mbarrier.arrive`）在发射瞬间会将 `bar` 当前阶段的**待到达计数（Pending Arrival Count）先 $+1$**，待排在它之前发射的所有 `cp.async` 数据全部落入 SMEM 后，异步硬件单元再自动将其 **$-1$**。
- 由此可见，`__pipeline_arrive_on` 对总到达计数的净变化量为 $(+1) + (-1) = 0$，它只起到“阻止屏障在异步拷贝落盘前提前翻转”的闩锁作用，并**不消耗**生产者线程自身在 `__mbarrier_init(bar, block.size())` 中登记的那个到达名额。如果遗漏后面的 `__mbarrier_arrive`，整个线程块将永久死锁！

### 2.4 多级流水线深度 $S$ 的定量推导（Little's Law）

要完全隐藏全局内存访问延迟 $L_{\text{HBM}}$（典型值 $400\text{–}600\text{ cycles}$），设单个瓦片的计算耗时为 $T_{\text{comp}}$，在途数据带宽需求与流水线级数 $S$ 满足：

$$S_{\min} = \left\lceil \frac{L_{\text{HBM}}}{T_{\text{comp}}} \right\rceil + 1$$

其中额外的 $+1$ 是当前正在被消费者计算占用的那个 SMEM 槽位。例如，若单个 Tile 的计算耗时为 $200\text{ cycles}$、HBM 往返延迟为 $500\text{ cycles}$，则至少需要 $S_{\min} = \lceil 500/200 \rceil + 1 = 4$ 级流水线（即 4 份 SMEM 缓冲区轮转），这也是 Hopper GEMM / FlashAttention 普遍采用 3–5 级 SMEM Ring Buffer 而非简单双缓冲（$S=2$）的数学根源。注意，增大 $S$ 会线性推高每 Block 的 SMEM 占用，你可以直接用前文的 Occupancy 约束关系权衡 $S$ 与驻留 Block 数。

## 三、TMA 核心引擎深度解剖：`CUtensorMap`、对齐、Im2col、Multicast 与 Reduction

### 3.1 `CUtensorMap` 1D–5D 编码规则与硬件约束全景

多维 TMA 拷贝（`cp.async.bulk.tensor`）依赖一个 **128 字节（64B/128B 对齐）**的硬件描述符 `CUtensorMap`。理解 `cuTensorMapEncodeTiled` 必须死守一条铁律：**维度索引从最内层（内存连续、变化最快）排向最外层（变化最慢）**。

对于一个行主序（Row-Major）二维矩阵 $A \in \mathbb{R}^{H \times W}$（C/C++ 声明为 `A[H][W]`）：
- **维度 0（最内层）**：宽度 $W$（列方向，连续排布），即 `globalDim[0] = W`、`boxDim[0] = TILE_W`。
- **维度 1（外层）**：高度 $H$（行方向），即 `globalDim[1] = H`、`boxDim[1] = TILE_H`。
- **跨距数组 `globalStrides`** 长度仅为 `rank - 1`：因为最内层维度 0 的相邻元素字节跨距隐式等于 `sizeof(DataType)`，故 `globalStrides[0]` 表示**跨越第 1 维（即行间跨距）的字节数** $W_{\text{padded}} \times \text{sizeof}(T)$！同理，对于 5D 张量 `[D4][D3][D2][D1][D0]`：
  - `globalDim[0..4] = {D0, D1, D2, D3, D4}`
  - `globalStrides[0..3] = {stride_D1_bytes, stride_D2_bytes, stride_D3_bytes, stride_D4_bytes}`

| 约束参数 | 1D TMA (`cp.async.bulk`) | 多维 TMA (`cp.async.bulk.tensor`, 无 Swizzle) | 多维 TMA（启用 Swizzle） | 常见踩坑与后果 |
| --- | --- | --- | --- | --- |
| **Global 基址 (`globalAddress`)** | **16 B 对齐** | **16 B 对齐** | **128 B 对齐** | 不满足对齐在 `cuTensorMapEncodeTiled` 直接返回 `CUDA_ERROR_INVALID_VALUE` 或运行时 UB |
| **Global 维度 (`globalDim[i]`)** | — | $\ge 1$（范围 $[1, 2^{32}]$，无需 16B 倍数） | $\ge 1$（无需 16B 倍数） | 允许非对齐张量宽/高，越界部分由硬件自动填零 |
| **Global 跨距 (`globalStrides[i]`)** | — | **16 B 的整数倍**（$< 2^{40}$） | **16 B 的整数倍** | 例：$4 \times 3$ `int` 矩阵每行仅 12B，必须 Pad 至 16B 跨距才合法 |
| **Box 尺寸 (`boxDim[i]`)** | 传输字节数为 **16 B 倍数** | 每维 $\in [1, 256]$；总传输字节数为 **16 B 倍数** | 最内层字节数 $\le$ Swizzle 宽度（32B/64B/128B） | `boxDim[0] * sizeof(T)` 超过 Swizzle 宽度会导致指令非法 |
| **元素步长 (`elementStrides[i]`)** | — | 每维 $\in [1, 8]$ | 每维 $\in [1, 8]$ | 可实现按步长抽取（如步长 2 仅提取复数实部） |
| **Shared 基址 (`smem_ptr`)** | **16 B 对齐** | **128 B 对齐** | 最低 **128 B 对齐**；推荐按重复周期对齐（**256B/512B/1024B**） | 仅 128B 对齐时须在索引公式中叠加初始行偏移 `offset` |
| **屏障地址 (`mbarrier`)** | **8 B 对齐** | **8 B 对齐** | **8 B 对齐** | `cuda::barrier` 自动保证 8B 对齐；裸 `uint64_t` 亦天然 8B 对齐 |
| **负坐标支持** | 不适用 | **G2S 允许负坐标**（自动填零）；**S2G 禁止负坐标** | 同左 | Stencil Halo 读取可直接传负坐标 `{-pad, -pad}`，但写回起点必须 $\ge 0$ |

### 3.2 超越普通 Tiled：`cuTensorMapEncodeIm2col`、TMA Multicast 与 TMA Reduction

官方指南本节重点剖析了 Tiled 模式，但在生产级 Hopper/Blackwell 算子库（CUTLASS / cuDNN / FlashAttention-3）中，TMA 还有三项核心硬件扩展能力同样基于 `CUtensorMap` 与 `cp.async.bulk.tensor` 体系：

1. **隐式卷积映射 `cuTensorMapEncodeIm2col`（3D / 4D / 5D 卷积零显存展开）**
   - 传统 2D/3D 卷积通常需要先在显存中展开庞大的 Im2col 矩阵，或在核函数内耗费大量整数除法/取模计算滑动窗口坐标。
   - `cuTensorMapEncodeIm2col` 直接把卷积核的滑窗参数（`pixelBoxLowerCorner`、`pixelBoxUpperCorner`、`channelsPerPixel`、`pixelsPerColumn`）编码进 128 字节的 `CUtensorMap` 中。
   - 设备端只需发射 `cp.async.bulk.tensor.*.im2col`，TMA 硬件在将数据从 NHWC/NDHWC 全局内存搬入 SMEM 的同时，**实时完成滑动窗口展开、Padding 自动填零与 Swizzle 重排**，彻底省去中间 Im2col 显存带宽与地址计算指令。
   - 注意：如第 4.13.2.2.2 节官方注记所述，**设备端 `tensormap.replace` 仅支持 Tiled 类型，不支持 Im2col 类型的动态修改**。

2. **TMA Multicast（簇内多播：`global → shared::cluster`）**
   - 在 Thread Block Cluster（如 $2 \times 2$ 或 $4 \times 2$ 的 CTA 簇）执行 GEMM 时，同一行 CTA 共享矩阵 $A$ 的同一个 Tile，同一列 CTA 共享矩阵 $B$ 的同一个 Tile。
   - 通过给 `cp.async.bulk.tensor` 加上 `.multicast::cluster` 修饰并传入一个 16 位位掩码 `uint16_t cta_mask`（比特 $k$ 为 1 表示簇内第 $k$ 号 CTA 接收该数据），TMA 引擎只需从 **HBM / L2 读取一次数据**，通过片上 SM-to-SM 专用高速互联同时写入目标所有 CTA 的 SMEM，并同步扣减各个目标 CTA 上对应的 `mbarrier` Tx-Count！
   - 带宽收益：对于 $M_c \times N_c$ 的 CTA Cluster，矩阵 $A$ 的全局内存/L2 读流量降低为原来的 $1/N_c$，矩阵 $B$ 降低为原来的 $1/M_c$。
   - 硬件边界：官方特别警示，TMA Multicast 仅针对**本地 GPU 全局内存**及数据中心架构（如 H100/H200/B200）做了硬件优化，跨 NVLink 访问远端 GPU 显存时切勿启用 Multicast。

3. **TMA Reduction（写回硬件规约：`cp.reduce.async.bulk.tensor`）**
   - 在 Split-K GEMM、梯度累积（Backward Pass）或散射规约场景中，多个 CTA 需要将 SMEM 中的局部计算结果原子累加到全局内存同一位置。
   - TMA 写回指令族提供 `cp.reduce.async.bulk.tensor`（支持 `add`、`min`、`max`、`inc`、`dec`、`and`、`or`、`xor` 等操作，涵盖 `u32`、`s32`、`f32`、`f16`、`bf16` 等数据类型）。
   - 单个线程发起后，TMA 引擎在将 SMEM 数据反 Swizzle 并写向 L2/HBM 时，直接利用 L2 缓存的硬件原子规约单元（RedOp）完成原位规约，避免了海量线程同时发射 `atomicAdd` 引发的 SM 停顿与 L2 串行拥塞。其完成同步同样使用 `cp.async.bulk.commit_group` / `wait_group`。

### 3.3 单线程发射为何必须用 `elect_sync` 而非简单的 `if (threadIdx.x == 0)`？

这是 Hopper/Blackwell 编程中最容易影响性能的编译器细节之一：
- 当写下 `if (threadIdx.x == 0) { cp_async_bulk_tensor(...); }` 时，若编译器无法在数据流分析中静态确认整个 Warp 内仅有一条 Lane 活跃，且目标指令在微架构上是**均匀发射指令（Uniform / Single-thread TMA Issue）**，NVCC 往往会被迫生成一个 **Warp Peeling Loop（剥离循环）**——在运行时逐个检测活跃掩码并串行迭代，白白引入额外的分支指令、寄存器和发射延迟。
- 官方给出的标准惯用法 `is_elected()`：
  ```cpp
  unsigned int warp_id = threadIdx.x / 32;
  unsigned int uniform_warp_id = __shfl_sync(0xFFFFFFFF, warp_id, 0);
  return (uniform_warp_id == 0 && cuda::ptx::elect_sync(0xFFFFFFFF));
  ```
  `__shfl_sync(..., 0)` 向编译器证明 `uniform_warp_id` 是 Warp 一致标量（Uniform Register `UR`），而 PTX 指令 `elect.sync` 在 ISA 语义上严格保证整个 Warp 中**至多选出 1 个活跃线程**。编译器由此直接生成零循环、纯均匀寄存器驱动的单条 `UTMA*` 指令（或使用高层等价封装 `cooperative_groups::invoke_one`）。

## 四、核心硬件通路与内存定序：TMA + `mbarrier` + Proxy Fence 全链路图解

理解 TMA 正确性最难、也最致命的环节是 **CUDA 内存模型中的“多代理（Multi-Proxy）架构”**。在 Hopper/Blackwell 上，SM 内部存在三个相对独立的内存访问代理域，它们彼此之间**不自动保证内存顺序**：
1. **Generic Proxy（通用代理）**：SM 线程发出的普通访存指令（`LDG`/`STG`/`LDS`/`STS`/原子操作）。
2. **Async Proxy（异步代理）**：TMA 引擎执行的大块异步拷贝（`cp.async.bulk*`、`cp.reduce.async.bulk*`）。
3. **TensorMap Proxy（张量映射代理）**：TMA 硬件读取 `CUtensorMap` 描述符缓存的专用路径。

下面的硬件数据通路与定序总图完整串联了**全局张量映射动态更新 → TMA G2S 读入 → 线程块计算 → Proxy Fence 发布 → TMA S2G 写回**的每一条硬件因果边（Happens-Before Edge）：

```text
===============================================================================================
             Hopper / Blackwell TMA + mbarrier + 三大代理定序全链路硬件图解
===============================================================================================

[1. 设备端修改 TensorMap（若不使用 const __grid_constant__ 传参）]
  修改 CTA (sm_90a):
    smem_tmap ──(tensormap.replace.tile)──▶ __syncwarp()
      ──(tensormap.cp_fenceproxy.global.shared::cta.release.gpu.sync.aligned, 128B)──▶ Global Mem
                                                                                          │
  消费 CTA (每个消费 CTA 必须独立 Acquire，Cluster/Grid/Stream 同步均无效!):                  ▼
    fence.proxy.tensormap::generic.acquire.{gpu|sys} (128B) ──▶ __syncthreads() ──▶ TMA 描述符可见

───────────────────────────────────────────────────────────────────────────────────────────────

[2. TMA 读取阶段：Global Memory ──▶ Shared Memory (Async Proxy ──▶ Generic Proxy)]

  单线程 (is_elected()):
    ├── 发射 cp.async.bulk.tensor (G2S, &smem, &tmap, coords, &mbar)
    │         │
    │         ▼  [Async Proxy 硬件异步搬运 + 硬件 OOB 填零 + 硬件 Swizzle]
    │       HBM ──▶ L2 ──▶ TMA Engine ──▶ SMEM (物理写入)
    │                                         │ (每写完一块，硬件自动扣减 mbar 的 Tx-Count)
    └── 执行 mbarrier.arrive.expect_tx(&mbar, 1, sizeof(smem)) ◄───┘
                                              │
  所有消费者线程：                             ▼ (当 Arrive-Count == 0 且 Tx-Count == 0 → 相位翻转!)
    while (!mbarrier.try_wait.parity.acquire.cta(&mbar, parity)) {}
                                              │
          ★ 关键定序边：mbarrier 完成同步自动建立 Async Proxy ──▶ Generic Proxy 可见性！
            因此 G2S 读取完成后，无需额外调用 fence.proxy.async，线程可直接 LDS / WGMMA 读取 SMEM。

───────────────────────────────────────────────────────────────────────────────────────────────

[3. 片上计算阶段：SM 线程通过 Generic Proxy 读写 Shared Memory]
    All Threads: LDS / ALU / WGMMA / STS ──▶ 写入更新后的 SMEM 缓冲区

───────────────────────────────────────────────────────────────────────────────────────────────

[4. TMA 写回阶段：Shared Memory ──▶ Global Memory (Generic Proxy ──▶ Async Proxy)]

  所有修改过 SMEM 的线程：
    fence.proxy.async.shared::cta       ◄── ★ 关键定序边 1：将本线程 Generic Proxy 的 STS 写入
                                              发布至 Async Proxy 可见视图！
    __syncthreads()                     ◄── ★ 关键定序边 2：确保块内所有线程的 STS + Proxy Fence
                                              全部先于单线程 TMA 发射发生！

  单线程 (is_elected()):
    ├── 发射 cp.async.bulk.tensor (S2G, &tmap, coords, &smem)  [硬件自动 Unswizzle]
    ├── 发射 cp.async.bulk.commit_group
    └── 执行 cp.async.bulk.wait_group.read 0
              │
              ▼  等待 TMA 引擎完全读完 SMEM（注意：是 .read 语义，非落盘 HBM 语义）
                 此后 SMEM 缓冲区即可安全覆写进入下一轮流水线！
                 （若需保证写入结果对本线程 Global 读可见，需用不带 .read 的 wait_group 0）
===============================================================================================
```

<div class="callout" markdown="1">
**高危工程红线：三类极易导致静默数据损坏（Silent Data Corruption）的定序遗漏**

1. **S2G 写回前漏写 `fence.proxy.async.shared::cta`**：仅有 `__syncthreads()` 只能保证线程间 Generic Proxy 的可见性，**不能**保证异步 TMA 引擎看到刚刚通过 `STS` 写入 SMEM 的新值！缺少代理栅栏时，TMA 极有可能把旧脏数据写回 HBM。
2. **混淆 `cp.async.wait_group` 与 `cp.async.bulk.wait_group`**：LDGSTS 与 TMA 在硬件上维护**完全独立**的提交组队列。用 `__pipeline_wait_prior(0)` 绝对等不到 `cp.async.bulk` 完成，反之亦然！
3. **跨 CTA 消费全局内存 `CUtensorMap` 时误以为 `cluster.sync()` 或 Kernel 边界足够**：官方第 4.13.2.2.3 节明确指出，TensorMap Proxy 的缓存一致性作用域严格绑定在 **单个 CTA 内部**。哪怕前后两个独立 Kernel 之间存在隐式流顺序同步，消费 Kernel 中的**每一个 CTA** 依然必须先执行 `fence_proxy_tensormap_generic(sem_acquire, scope_gpu/scope_sys, tmap, 128)`，否则可能读到陈旧的描述符缓存！
</div>

## 五、共享内存 Bank Swizzling 数学原理与 `128B` Swizzle Atom 推导

在矩阵转置、GEMM（`ldmatrix` / `wgmma`）和 FlashAttention 中，共享内存常常面临“行写入、列读取”或宽向量并发访存引发的严重 Bank 冲突。传统方案是在每行末尾追加 Padding（例如 `float tile[32][33]`），但这不仅浪费宝贵的片上 SMEM 容量，更破坏了 16 字节 / 128 字节向量对齐，导致无法使用 TMA 和 `wgmma` 矩阵描述符。

Hopper TMA 引入了**零容量浪费、零额外算术指令的硬件 Bank Swizzling**。

### 5.1 为什么 128B 成为 Swizzle 黄金原子（Swizzle Atom）？

GPU 共享内存包含 **32 个独立 Bank**，每个 Bank 宽 4 字节（32-bit），一个完整的 Bank 周期恰好覆盖：

$$32\text{ Banks} \times 4\text{ Bytes/Bank} = 128\text{ Bytes}$$

TMA 的 Swizzle 固定以 **16 字节（即 4 个连续 Bank，称为一个 4-Bank Sub-group，对应一个 `int4` 或 8 个 `fp16`）**为最小原子块（Chunk）进行重排。因此，一个 128 字节的行正好包含 $128 / 16 = 8$ 个 16 字节块，分别对应 8 个互不重叠的 4-Bank 子组（记为子组 $0, 1, \dots, 7$）。

下面对照官方图 51 与图 52，观察 $8 \times 8$ `int4` 矩阵（每行恰好 $8 \times 16\text{ B} = 128\text{ B}$）在转置操作中的 Bank 映射剧变：

![图 51：无 Swizzle 时的共享内存数据布局（官方图示）。每一列的所有 8 个 `int4` 元素全部落入同一个 4-Bank 子组（同色），当 8 个线程将一行数据并行写入转置矩阵的一列时，所有写入汇聚到同一组 4 个 Bank，触发严峻的 8 路 Bank 冲突。](/assets/images/swizzle-example1.png)

![图 52：启用 `CU_TENSOR_MAP_SWIZZLE_128B` 后的共享内存数据布局（官方图示）。借助按行号异或置换，无论是任意一行还是任意一列，8 个 `int4` 元素均恰好均匀分布于 8 个互不相同的 4-Bank 子组（8 种颜色各占其一），读写双双实现零 Bank 冲突。](/assets/images/swizzle-example2.png)

### 5.2 异或（XOR）置换无冲突的严格数学证明

设逻辑坐标为行 $y \in \{0, 1, \dots, 7\}$、列（16 字节块索引）$x \in \{0, 1, \dots, 7\}$，记物理存储的列索引为 $x'$，其所在 4-Bank 子组编号直接等于 $g(y, x) = x' \in \mathbb{Z}_2^3$：

- **无 Swizzle 时**：$x' = x$。
  - 按行访问（固定 $y$，遍历 $x \in \{0..7\}$）：$g$ 遍历 $\{0..7\}$ → **0 冲突**。
  - 按列访问（固定 $x$，遍历 $y \in \{0..7\}$）：$g \equiv x$ 恒定不变 → **8 路冲突**（吞吐跌至 $1/8$）。
- **启用 `CU_TENSOR_MAP_SWIZZLE_128B` 时**：TMA 硬件执行的物理映射定义为：
  $$x' = (y \bmod 8) \oplus x$$
  其中 $\oplus$ 表示 3-bit 按位异或。由于 $(\mathbb{Z}_2^3, \oplus)$ 构成阿贝尔群，对群内任意固定元素做异或均构成**双射（Bijection）**：
  1. **按行访问**（固定 $y$，令 $x$ 取遍 $\{0..7\}$）：映射 $x \mapsto (y \bmod 8) \oplus x$ 是 $\{0..7\}$ 上的双射 → 8 个元素落在 8 个不同 4-Bank 子组 → **0 冲突**！
  2. **按列访问**（固定 $x$，令 $y$ 取遍 $\{0..7\}$）：映射 $y \mapsto y \oplus x$ 同样是 $\{0..7\}$ 上的双射 → 8 个元素落在 8 个不同 4-Bank 子组 → **0 冲突**！
  3. **自逆性（Involution）**：因为 $x = (y \bmod 8) \oplus x'$，TMA 在 S2G 写回时使用完全相同的异或电路即可一键完成 **Unswizzle** 恢复标准行主序。

### 5.3 四种 Swizzle 模式对比与非周期对齐指针偏移推导

官方图 53 汇总了 `SWIZZLE_NONE`、`SWIZZLE_32B`、`SWIZZLE_64B`、`SWIZZLE_128B` 四种模式在 128 字节 Bank 宽度上的具体块映射：

![图 53：TMA 四种 Swizzle 模式总览（官方图示）。展示了 `SWIZZLE_NONE`、`SWIZZLE_32B`（2 行/256B 周期）、`SWIZZLE_64B`（4 行/512B 周期）和 `SWIZZLE_128B`（8 行/1024B 周期）下，各 16 字节块在 8 个 4-Bank 子组中的置换规律。](/assets/images/swizzle-pattern.png)

为什么当共享内存基址 `smem_ptr` 仅满足 128 字节对齐、而未满足重复周期对齐（如 `1024B`）时，会出现初始行偏移 `offset`？

原因在于 **TMA 硬件的 Swizzle 电路是直接作用于物理共享内存绝对地址的特定比特位**！以 `SWIZZLE_128B` 为例，硬件实际是对地址的 $\text{bit}[9:7]$（即每 128B 递增 1、每 1024B 回绕一次的 3-bit 组号）与 $\text{bit}[6:4]$（128B 行内的 16B 块编号）做按位异或：

$$\text{addr}_{\text{phys}}[6:4] = \text{addr}_{\text{logical}}[6:4] \oplus \text{addr}_{\text{logical}}[9:7]$$

当缓冲区的起始绝对地址 `smem_ptr` 不是 $1024 = 2^{10}$ 的整数倍（例如 `smem_ptr = 0x180 = 384`，仅 128B 对齐）时，缓冲区第 $y=0$ 行对应的硬件 $\text{bit}[9:7]$ 并非 $0$，而是：

$$\text{offset} = \left\lfloor \frac{\text{uintptr\_t}(\text{smem\_ptr})}{128} \right\rfloor \bmod P, \quad P = \begin{cases} 8 & (\text{SWIZZLE\_128B}) \\ 4 & (\text{SWIZZLE\_64B}) \\ 2 & (\text{SWIZZLE\_32B}) \end{cases}$$

因此，逻辑行 $y$ 实际落在硬件 Swizzle 周期中的第 $(y + \text{offset}) \bmod P$ 行，软件访问时的物理 16B 块列索引必须修正为：

$$x_{\text{phys}} = ((y + \text{offset}) \bmod P) \oplus x$$

| Swizzle 模式 | 参与异或的物理地址位 | Box 最内层最大字节数 | 重复周期（推荐 `alignas`） | 最低 SMEM 对齐 | Global 基址对齐 |
| --- | --- | --- | --- | --- | --- |
| `SWIZZLE_128B` | $\text{bit}[9:7] \oplus \text{bit}[6:4]$ | $\le 128\text{ B}$ | **1024 B**（8 行） | 128 B | 128 B |
| `SWIZZLE_64B` | $\text{bit}[8:7] \oplus \text{bit}[5:4]$ | $\le 64\text{ B}$ | **512 B**（4 行） | 128 B | 128 B |
| `SWIZZLE_32B` | $\text{bit}[7] \oplus \text{bit}[4]$ | $\le 32\text{ B}$ | **256 B**（2 行） | 128 B | 128 B |
| `SWIZZLE_NONE` | 无异或 | 仅受 `boxDim[i] <= 256` 约束 | — | 128 B | 16 B |

<div class="callout" markdown="1">
**工程最佳实践：直接按重复周期对齐消除运行时 `offset`**

在静态 `__shared__` 声明中使用 `alignas(1024)`（对应 `128B` Swizzle），或在动态 `extern __shared__` 切分偏移时保证每个 Swizzle 缓冲区的起始偏移为 1024 字节的整数倍，即可强制保证 $\text{offset} \equiv 0$，既免去每次寻址的额外加法运算，也能与 Hopper `WGMMA` 的共享内存矩阵描述符（Matrix Descriptor）无缝对接。
</div>

## 六、STAS（`st.async`）：簇内细粒度分布式共享内存流水线

当多个线程块组成一个 **Thread Block Cluster**（例如 `__cluster_dims__(8, 1, 1)`）并在簇内传递数据时，Hopper 提供了两条走 SM-to-SM 高速互联的路径：
- **大块 SMEM → 远端 DSMEM**：使用 TMA（`cp.async.bulk` / `cp.async.bulk.tensor`，`shared::cta → shared::cluster`），适合单线程一次性推送数 KB 的整块数据。
- **细粒度 Register → 远端 DSMEM**：使用 **STAS**（`cuda::ptx::st_async`），直接把线程寄存器中的 4B / 8B / 16B 计算结果异步推送到邻居 CTA 的共享内存中，**免去先写入本地 SMEM 再中转的多余步骤**。

在第 4.13.3 节的 8-CTA 环形生产者-消费者流水线中，有三个必须掌握的协议要点：
1. **启动前必须执行 `cluster.sync()`**：因为每个 CTA 都要通过 `cluster.map_shared_rank()` 写入邻居的 `buffer` 并到达邻居的 `filled` / `ready` 屏障；在 `cluster.sync()` 之前，远端 CTA 的 `mbarrier_init` 可能尚未完成。
2. **双屏障流控协议（Backpressure）**：
   - `filled` 屏障（初始到达计数 `1`，由本地线程 0 负责到达并调用 `mbarrier_arrive_expect_tx(..., sizeof(buffer))`）：左侧邻居的所有线程通过 `st_async(&buffer_next[tid], rk, bar_next)` 直接扣减本 CTA 的 `filled` Tx-Count；当全部字节到达且线程 0 已到达时，`filled` 翻转，本 CTA 消费者方可安全读取 `buffer`。
   - `ready` 屏障（初始到达计数 `BLOCK_SIZE`）：本 CTA 消费完毕后，所有线程调用 `mbarrier_arrive(..., space_cluster, bar_prev)` 通知左侧邻居；同时本 CTA 生产者等待自己的本地 `ready` 屏障翻转（表明右侧邻居已经消费完上一轮数据），防止下一轮 `st_async` 覆盖右侧邻居尚未消费的数据。
3. **地址空间修饰符绝不能混用**：凡是经由 `cluster.map_shared_rank` 映射的**远端屏障指针**（`bar_next`、`bar_prev`），在 PTX 封装中必须标明 `ptx::space_cluster`；而操作本 CTA 自己的本地屏障（`filled`、`ready`）时必须使用 `ptx::space_shared`。

## 七、深度推导与工程排障自测题

{% details 自测题 1：非对齐 FP16 矩阵的 TMA 编码、Padding 计算与未对齐 Swizzle 指针偏移推导 %}
**题目**：假设在 Hopper H100 上有一个行主序存储的 FP16（`__half`，2 字节/元素）二维矩阵 $A$，逻辑尺寸为 $M = 100$ 行、$N = 70$ 列。你希望使用 `cuTensorMapEncodeTiled` 配合 `CU_TENSOR_MAP_SWIZZLE_128B` 每次加载一个 $32 \times 64$（高 32 行、宽 64 列 FP16）的共享内存 Tile。请回答：
1. 全局内存的 `globalDim`、`boxDim` 应如何设置？每行最少需要 Padding 到多少个 FP16 元素才能满足 TMA 跨距约束？此时 `globalStrides[0]` 是多少字节？
2. 当加载最右侧 Tile（起始坐标 `x = 64, y = 0`）时，第 $6 \sim 63$ 列的越界数据在 SMEM 中是什么值？如果改为从 SMEM 写回全局内存，起始坐标能否设为 `x = -8, y = 0`？
3. 若动态分配的 `extern __shared__` 中该 Tile 缓冲区首地址为 `smem_ptr = 0x2000 + 384`（满足 128B 对齐，但未满足 1024B 对齐），求逻辑位置 `(y = 5, chunk_x = 3)`（其中 `chunk_x` 为 16B 块索引）在共享内存中的物理 16B 块列索引 `x_phys`。

**解答**：
1. **张量映射参数与跨距 Padding**：
   - 最内层维度排在索引 0：`globalDim = {70, 100}`，`boxDim = {64, 32}`。
   - 检查 Box 最内层字节数：$64 \times 2\text{ B} = 128\text{ B}$，恰好等于 `CU_TENSOR_MAP_SWIZZLE_128B` 的最大允许宽度（$\le 128\text{ B}$），合法！
   - 原始行字节数为 $70 \times 2 = 140\text{ B}$，不是 16 字节的整数倍（$140 \bmod 16 = 12 \neq 0$）。向上对齐到 16 字节倍数得 $\lceil 140 / 16 \rceil \times 16 = 144\text{ B}$，对应每行最少需 Pad 到 $144 / 2 = 72$ 个 FP16 元素（行尾填充 2 个元素）。此时 `globalStrides[0] = 144`（字节），同时要求矩阵全局基址满足 **128 字节对齐**（因启用了 Swizzle）。
2. **越界与负坐标语义**：
   - G2S 加载 `x = 64` 时，逻辑列 $64 \sim 69$（共 6 列）有效，列 $70 \sim 127$ 超出 `globalDim[0] = 70`，对应 Tile 中第 $6 \sim 63$ 列的共享内存区域会由 TMA 硬件**自动填零**（采用 `CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE` 零填充模式）。
   - S2G 写回时，**禁止负坐标**（`x = -8` 非法），但允许正起始坐标且右侧/下侧部分越界（越界元素会被硬件静默丢弃）。
3. **未按周期对齐时的物理 Swizzle 索引**：
   - `0x2000 = 8192` 是 1024 的整数倍，故 `smem_ptr = 8192 + 384 = 8576`。
   - 初始行偏移：$\text{offset} = (8576 / 128) \bmod 8 = 67 \bmod 8 = 3$。
   - 逻辑行 $y = 5$、16B 块列 $x = 3$ 对应的物理 16B 块列索引：
     $$x_{\text{phys}} = ((y + \text{offset}) \bmod 8) \oplus x = ((5 + 3) \bmod 8) \oplus 3 = 0 \oplus 3 = 3$$
   - 可见，如果忘记加上 `offset = 3`，软件会错误地按 `(5 % 8) ^ 3 = 6` 去读数据，导致严重的静默数据错位！工程上应优先确保 `smem_ptr` 1024B 对齐使 `offset = 0`。
{% enddetails %}

{% details 自测题 2：TMA + mbarrier + Proxy Fence 排障实战（找出 4 处致命 Bug） %}
**题目**：某工程师在 Hopper 上编写了如下多维 TMA 读写核函数（消费由前一个核函数动态修改并存入全局内存的 `CUtensorMap* tmap`），运行时偶尔出现死锁或写回结果仍是修改前的旧值。请找出代码中隐藏的 **4 处致命硬件/内存模型缺陷**并给出修复方案：

```cpp
__global__ void buggy_tma_rmw(CUtensorMap* global_tmap, int x, int y) {
    __shared__ alignas(128) float smem[16][32]; // 16 * 32 * 4 = 2048 bytes
    __shared__ uint64_t bar;

    if (threadIdx.x == 0) {
        ptx::mbarrier_init(&bar, 1);
    }
    __syncthreads();

    // [片段 A] 发起 TMA 读入
    if (threadIdx.x == 0) {
        int32_t coords[2] = {x, y};
        ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global,
                                  &smem, global_tmap, coords, &bar);
        ptx::mbarrier_arrive(ptx::sem_release, ptx::scope_cta, ptx::space_shared, &bar);
    }
    while (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ptx::scope_cta, &bar, 0)) {}

    // [片段 B] 片上修改
    for (int i = threadIdx.x; i < 16 * 32; i += blockDim.x) {
        (&smem[0][0])[i] *= 2.0f;
    }
    __syncthreads();

    // [片段 C] 发起 TMA 写回并等待
    if (threadIdx.x == 0) {
        int32_t coords[2] = {x, y};
        ptx::cp_async_bulk_tensor(ptx::space_global, ptx::space_shared,
                                  global_tmap, coords, &smem);
        ptx::cp_async_bulk_commit_group();
        __pipeline_wait_prior(0);
    }
}
```

**解答**：
1. **缺陷 1（缺失 TensorMap Proxy Acquire 栅栏）**：`global_tmap` 由前一个核函数动态修改并写入全局内存，即便处于同一 CUDA Stream 中，消费核函数的每个 CTA 仍必须在读取前执行：
   ```cpp
   ptx::fence_proxy_tensormap_generic(ptx::sem_acquire, ptx::scope_gpu, global_tmap, ptx::n32_t<128>{});
   __syncthreads(); // 若仅单线程执行 fence，须同步确保发起 TMA 线程可见
   ```
   （若 `global_tmap` 由 Host `cudaMemcpy` 修改，则需用 `ptx::scope_sys`）。
2. **缺陷 2（漏设 `expect_tx`，导致 G2S 数据竞争/读到未写入脏数据）**：片段 A 调用了普通的 `mbarrier_arrive` 而非 `mbarrier_arrive_expect_tx(..., sizeof(smem))`！此时屏障的期望事务字节数 `tx_count == 0`，线程 0 到达后屏障**立即翻转**，所有线程在 TMA 数据尚未落入 SMEM 时就冲进去乘以 2，触发竞态损坏！修复：改为 `ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, &bar, sizeof(smem));`。
3. **缺陷 3（缺失 Generic → Async Proxy Fence，导致写回旧数据）**：片段 B 结束后只调用了 `__syncthreads()`，未调用 `ptx::fence_proxy_async(ptx::space_shared)`。SMEM 写入仅在 Generic Proxy 可见，TMA（Async Proxy）读回的可能是未乘以 2 的旧值！修复：在 `__syncthreads()` **之前**让所有线程执行 `ptx::fence_proxy_async(ptx::space_shared);`。
4. **缺陷 4（混用 LDGSTS 与 TMA 的等待指令）**：片段 C 提交的是 `cp_async_bulk_commit_group()`，却调用了属于 LDGSTS 的 `__pipeline_wait_prior(0)`！这根本不会等待 TMA 写回读完 SMEM。修复：改为 `ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>());`。此外，工程优化上还应将 `if (threadIdx.x == 0)` 替换为 `is_elected()`（`elect_sync`）以防编译器生成 Warp Peeling Loop。
{% enddetails %}

{% details 自测题 3：Hopper GEMM 多级 TMA 流水线深度与 Cluster Multicast 带宽定量建模 %}
**题目**：在 Hopper H100（每 SM 最大可用 SMEM 为 $228\text{ KB}$）上实现一个 FP16 GEMM 核函数，单个 CTA 计算 $B_M \times B_N = 128 \times 128$ 的输出瓦片，沿 $K$ 维每次分块 $B_K = 64$：
1. 计算单级流水线（Stage）存放 $A_{\text{tile}}$（$128 \times 64$ FP16）与 $B_{\text{tile}}$（$64 \times 128$ FP16）共需多少 KB 的 SMEM？不计屏障与输出缓冲，H100 单 SM 最多能容纳多少级流水线（`num_stages`）？
2. 假设 H100 单 SM 上 `WGMMA` 有效吞吐为 $64\text{ K FLOPs/cycle}$（FP16），全局内存到 SMEM 的 TMA 有效延迟为 $L_{\text{TMA}} = 450\text{ cycles}$。计算处理一个 $K$-Tile 所需的计算周期 $T_{\text{comp}}$，并用 Little's Law 验证所需的最少流水线级数 $S_{\min}$ 是否能装入单 SM 的 SMEM？
3. 若将 CTA 组织为 $2 \times 2$ 的 Thread Block Cluster（4 个 CTA 协同计算 $256 \times 256$ 输出块）并启用 **TMA Multicast**，沿 $K$ 维每推进一次迭代，整个 Cluster 从 L2/HBM 读取的总字节数相比无 Multicast 降低了多少百分比？

**解答**：
1. **单级 SMEM 容量与最大深度**：
   - $A_{\text{tile}}$ 大小：$128 \times 64 \times 2\text{ B} = 16,384\text{ B} = 16\text{ KB}$。
   - $B_{\text{tile}}$ 大小：$64 \times 128 \times 2\text{ B} = 16,384\text{ B} = 16\text{ KB}$。
   - 单级总计：$32\text{ KB/stage}$。
   - H100 单 SM 最大 SMEM 为 $228\text{ KB}$，因此最大可容纳 $\lfloor 228 / 32 \rfloor = 7$ 级流水线（实际工程中通常预留部分空间给 Epilogue 或 Swizzle 对齐，常取 $S = 4 \sim 6$）。
2. **计算周期与 Little's Law 最小深度**：
   - 单个 $K$-Tile 的乘加总计算量：
     $$\text{FLOPs} = 2 \times B_M \times B_N \times B_K = 2 \times 128 \times 128 \times 64 = 2,097,152\text{ FLOPs} = 2048\text{ K FLOPs}$$
   - 单 SM 计算耗时：
     $$T_{\text{comp}} = \frac{2048\text{ K FLOPs}}{64\text{ K FLOPs/cycle}} = 32\text{ cycles}$$
   - 若严格按 HBM 端到端冷延迟 $L_{\text{TMA}} = 450\text{ cycles}$ 估算，完全隐藏延迟理论上需要：
     $$S_{\min} = \left\lceil \frac{450}{32} \right\rceil + 1 = 15 + 1 = 16\text{ stages}$$
   - **深刻工程洞见**：$16 \times 32\text{ KB} = 512\text{ KB} > 228\text{ KB}$，说明**对于 $128 \times 128 \times 64$ 的小计算粒度，仅靠增加流水线级数无法塞进单个 SM 的 SMEM 来完全掩盖 HBM 延迟**！解决办法有两条正交路径：① 增大单 Tile 尺寸（如 Hopper 经典 $128 \times 256 \times 64$，使 $T_{\text{comp}}$ 翻倍至 $64\text{ cycles}$，同时利用 L2 命中率将有效 $L_{\text{TMA}}$ 降至 $\sim 200\text{ cycles}$，此时 $S_{\min} = \lceil 200/64 \rceil + 1 = 5$ 级恰好装入 $228\text{ KB}$）；② 开启 TMA Multicast 提升片上与 L2 有效复用率。
3. **$2 \times 2$ Cluster TMA Multicast 流量节省**：
   - 无 Multicast 时，4 个 CTA 各自加载 $16\text{ KB}$ 的 $A_{\text{tile}}$ 与 $16\text{ KB}$ 的 $B_{\text{tile}}$，总读取量 $= 4 \times (16 + 16) = 128\text{ KB}$。
   - 启用 $2 \times 2$ TMA Multicast 后：2 行 CTA 只需加载 2 份 $A_{\text{tile}}$（每份多播给同行 2 个 CTA），2 列 CTA 只需加载 2 份 $B_{\text{tile}}$（每份多播给同列 2 个 CTA），总读取量 $= 2 \times 16 + 2 \times 16 = 64\text{ KB}$。
   - L2/HBM 读流量净减少 **50%**（带宽效率提升 $2\times$）；若扩展到 $4 \times 2$ Cluster，读流量更可减少 **62.5%**！
{% enddetails %}
