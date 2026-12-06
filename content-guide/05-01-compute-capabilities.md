**计算能力（Compute Capability，`X.Y`）**绝非市场营销用的产品代号，而是 CUDA 软硬件栈之间最核心的 **ISA 与微架构契约（Hardware-Software Contract）**。从编译器 `nvcc` / `ptxas` 的指令选择与寄存器分配，到驱动层的 PTX JIT 翻译，再到内核启动时的硬件资源检查与 SM 调度器（GigaThread Engine）的块分配，一切底层决策都直接锚定在计算能力所定义的硅片上限与特性矩阵上。掌握从 Turing（`sm_75`）、Ampere（`sm_80`/`86`）、Ada（`sm_89`）、Hopper（`sm_90`）到 Blackwell（`sm_100`/`103`/`107` 与 `sm_120`/`121`）的硬件演化脉络，是从“能跑通 CUDA 代码”跃迁到“贴近 Roofline 理论峰值的系统工程师”的分水岭。

## 1. 系统栈定位：计算能力编码规则与三层编译目标体系

### 1.1 主版本号（Major）与次版本号（Minor）的微架构语义

计算能力 `X.Y` 由主版本号 `X` 与次版本号 `Y` 组成，二者在硬件设计中承担截然不同的角色：

- **主版本号 `X`（微架构世代）**：标识 SM 执行流水线、调度器结构、张量核世代与内存子系统的根本性迭代。例如 `7.x`（Volta/Turing）、`8.x`（Ampere/Ada）、`9.0`（Hopper）、`10.x`（数据中心 Blackwell，如 B200/B300 系列）、`12.x`（消费级/工作站 Blackwell，如 GeForce RTX 50 系列）。
- **次版本号 `Y`（产品线 SKU 特化）**：同一主架构下针对数据中心 HPC/AI 训练、边缘嵌入式（Jetson）或图形工作站/消费级显卡的面积与能效剪裁。观察官方表 33–36 的数据可以清晰看到这一分化规律：
  - **数据中心计算旗舰（`8.0`、`9.0`、`10.0`）**：完整保留 `2:1` 的高配 FP64 标量吞吐与 FP64 Tensor Core、最高 **64 Warps/SM（2048 线程/SM）**、**32 Blocks/SM** 以及最大容量统一片上 SRAM（192 KB → 256 KB）。
  - **消费级/图形工作站衍生版（`8.6`、`8.9`、`12.x`）**：将 FP32:FP64 裁剪至 `64:1`、移除 FP64 Tensor Core、将单 SM 统一数据缓存收敛至 **128 KB**（最大 SMEM 100 KB，单 Block 上限 99 KB），每 SM 常驻线程缩减至 **1536（48 Warps）**，以将晶体管预算倾斜给 FP32/AI 推理吞吐与光线追踪单元。
  - **专用高容量/高能效变体（`10.3`、`10.7`、`11.0`）**：例如 `10.3` 保持 `256 KB` 统一缓存与 `64 Warps/SM`，但将标量 FP64 裁剪为 `64:1` 以极致优化 AI 算力密度；而 **`10.7`** 则呈现出独特的架构取舍——将统一数据缓存大幅扩容至 **336 KB**（最大 SMEM 达 **328 KB/SM**、**327 KB/Block**），同时将单 SM 常驻线程压至 **1024（32 Warps）** 与 **16 Blocks/SM**，并新增了面向数据完整性的 **TMA 数据有效性报告（TMA Data Validity Reporting）**。

### 1.2 三层编译目标体系：`Baseline` $\subset$ `Family (f)` $\subset$ `Architecture (a)`

在 Hopper（`sm_90`）之前，CUDA 坚持“单向递增兼容”假设：任何 `sm_X` 引入的新指令都会被所有后续 `sm_Y (Y > X)` 永久继承。但随着第四代（Hopper `wgmma`）与第五代（Blackwell `tcgen05`）Tensor Core 在操作数排布、异步同步机制与片上暂存器（如 TMEM）上的剧烈革新，强制每一代硅片永久背负历史专用张量指令的解码与数据通路成本在物理上已不可持续。

为此，NVIDIA 自 `9.0` 起引入 **`a`（Architecture-Specific）**，自 `10.0` 起引入 **`f`（Family-Specific）**，构建了严谨的**三层特性集包含关系**：

```text
+=================================================================================+
|   Architecture-Specific Target (后缀 a, e.g. compute_100a / sm_100a)            |
|   - 包含该精确 CC 的全部专用指令（如特定代际张量核指令/独占硬件扩展）           |
|   - 兼容性：仅限精确匹配的单一 CC（10.0 专用，不可在 10.3 或 12.0 运行）        |
|                                                                                 |
|   +-------------------------------------------------------------------------+   |
|   |  Family-Specific Target (后缀 f, e.g. compute_100f / sm_100f)           |   |
|   |  - 包含同家族跨次版本共享的专用加速指令子集                             |   |
|   |  - 兼容性：同家族内向上兼容（compute_100f -> 10.0 / 10.3 / 10.7）       |   |
|   |                                                                         |   |
|   |  +-------------------------------------------------------------------+  |   |
|   |  |  Baseline Target (无后缀, e.g. compute_100 / sm_100)              |  |   |
|   |  |  - 仅使用表 32 承诺永久延续的通用指令集                           |  |   |
|   |  |  - 兼容性：向所有 >= 10.0 的未来架构完全向前兼容（含 11.0/12.x）  |  |   |
|   |  +-------------------------------------------------------------------+  |   |
|   +-------------------------------------------------------------------------+   |
+=================================================================================+
```

从官方表 31 可以提炼出两条极易踩坑的家族边界规则：
1. **单向子集性**：`compute_100f` 兼容 `10.0 / 10.3 / 10.7`，而 `compute_103f` 仅兼容 `10.3 / 10.7`（不能倒退运行在 `10.0` 上），`compute_107f` 目前仅含 `10.7`（例如启用 `10.7` 专属的 TMA 数据有效性报告时必须指定 `compute_107f` 或 `compute_107a`）。
2. **主版本号跨代隔离**：数据中心 Blackwell（`10.x` 家族）与消费级/工作站 Blackwell（`12.x` 家族，如 `compute_120f` 覆盖 `12.0 / 12.1`）分属**完全独立的家族**。面向 `compute_100f` 编译的内核无法运行在 `sm_120`（RTX 5090）上，反之亦然——二者共享同一套基线 PTX，但底层 Tensor Core 与片上存储拓扑存在本质差异。

---

## 2. 跨世代硬件演进全景：从 Turing 到 Blackwell

下表将官方表 32–36 的关键硬件硬指标整合为跨世代横向视图，并补全各代对应的 Tensor Core 指令演进与数据搬运引擎，便于在设计内核 Tile 与评估移植性时一眼锁定架构瓶颈：

| 维度 / 硬件指标 | Turing (`7.5`) | Ampere DC (`8.0`) | Ampere/Ada (`8.6`/`8.9`) | Hopper (`9.0`) | Blackwell DC (`10.0` / `10.3`) | Blackwell Ext (`10.7`) | Blackwell Client (`12.x`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **每 SM 最大常驻线程 / Warp** | 1024 / 32 | **2048 / 64** | 1536 / 48 | **2048 / 64** | **2048 / 64** | 1024 / 32 | 1536 / 48 |
| **每 SM 最大常驻 CTA (Block)** | 16 | **32** | 16 (`8.6`) / 24 (`8.9`) | **32** | **32** | 16 | 24 |
| **每 SM 32-bit 寄存器文件** | **64 K** (256 KB) | **64 K** (256 KB) | **64 K** (256 KB) | **64 K** (256 KB) | **64 K** (256 KB) | **64 K** (256 KB) | **64 K** (256 KB) |
| **单线程寄存器上限** | 255 | 255 | 255 | 255 | 255 | 255 | 255 |
| **统一数据缓存 (L1+SMEM)** | 96 KB | 192 KB | 128 KB | 256 KB | 256 KB | **336 KB** | 128 KB |
| **SMEM 上限 (SM / 单 Block)** | 64 / 64 KB | 164 / 163 KB | 100 / 99 KB | 228 / 227 KB | 228 / 227 KB | **328 / 327 KB** | 100 / 99 KB |
| **最小剩余 L1/Texture 缓存** | 32 KB | 28 KB | 28 KB | 28 KB | 28 KB | 8 KB | 28 KB |
| **标量 FP32 : FP64 吞吐比** | 32:1 | **2:1** | 64:1 | **2:1** | **2:1** (`10.0`) / 64:1 (`10.3`) | 4:1 | 64:1 |
| **Tensor Core 核心数据格式** | FP16, INT8, INT4 | +**FP64, TF32, BF16** | 无 FP64；`8.9` 新增 **FP8** | +**FP8** (移除 INT4) | +**FP6, FP4** (`10.3` 无 FP64) | FP64~FP4 (无 INT8/4) | TF32~FP4, INT8 (无 FP64) |
| **Tensor Core 指令范式** | WMMA / 2nd MMA | 3rd `mma.sync` | 3rd/4th `mma.sync` | 4th **WGMMA** (异步 Warpgroup) | 5th **`tcgen05` + TMEM** (2-CTA) | 5th **`tcgen05` + TMEM** | 5th MMA (寄存器累加) |
| **异步数据搬运引擎** | 无 (经寄存器 LDG/STS) | `cp.async` (逐线程) | `cp.async` | **TMA** (单线程多维块+多播) | **TMA** | **TMA + 有效性报告** | **TMA** |
| **Cluster / DSMEM 支持** | 否 | 否 | 否 | **是** | **是** | **是** | **是** |
| **Green Context 最小粒度/对齐** | 2 / 2 SMs | 4 / 2 SMs | 4 / 2 SMs | **8 / 8 SMs** | **8 / 8 SMs** | **8 / 8 SMs** | **8 / 8 SMs** |

### 2.1 SM 微架构数据通路五代演进图解

下面这张硬件框图完整勾勒了 SM 内部数据通路从 `sm_75/80` 到 `sm_90` 再到 `sm_100` 的三次范式级跃迁——核心矛盾始终围绕**“算力暴涨 15× 以上，但 Register File 停留在 256 KB/SM”**这一物理约束展开：

```text
========================================================================================
  [世代 A: Ampere sm_80]  同步 Warp 级 MMA + 逐线程 cp.async
========================================================================================
  HBM/L2 ==(cp.async, 绕过 RF 逐线程写)==> [ Unified L1 / SMEM: 192 KB (SMEM<=164KB) ]
                                                         |
                                              (ldmatrix 经交叉开关)
                                                         v
   +----------------------------------------------------------------------------------+
   | 4 x Sub-Partition (每区: 1 Warp Scheduler + 16K x 32b RF = 64 KB; 总计 64K Regs) |
   |   Operand A(RF) + Operand B(RF) + Acc C/D(RF) ==> [ 3rd-Gen Tensor Core (mma) ]  |
   +----------------------------------------------------------------------------------+
   瓶颈: 1) 操作数 A/B 必须全部从 SMEM 搬入 RF，消耗大量 RF 带宽与容量；
         2) 每个 Warp 独立发射地址计算与 cp.async，指令发射槽位开销高。

========================================================================================
  [世代 B: Hopper sm_90]  TMA 异步引擎 + WGMMA 直接消费 SMEM + Cluster DSMEM
========================================================================================
  HBM/L2 ==(TMA 引擎: 单线程发起 1D~5D 块搬运 + 硬件 Swizzle + Cluster 多播)==+
                                                                              v
  [ 邻近 SM (同 Cluster) ] <===(SM-to-SM DSMEM)===> [ Unified L1/SMEM: 256 KB (<=228KB) ]
                                                         | (直接送入 Tensor Core!)
                                                         v
   +----------------------------------------------------------------------------------+
   | 4 x Sub-Partition (仍为 64K x 32b RF = 256 KB; 支持 setmaxnreg 动态在 Warp 间借调) |
   |   Operand A(SMEM/RF) + Operand B(SMEM) + Acc C/D(RF) ==> [ 4th-Gen WGMMA ]       |
   +----------------------------------------------------------------------------------+
   突破: B/A 直接从 SMEM 馈送至 4-Warp Warpgroup Tensor Core，释放 RF 带宽；
   残留瓶颈: 巨型 MMA Tile 的 FP32 累加器 C/D 依然全部压在 64K 寄存器文件里！

========================================================================================
  [世代 C: Blackwell DC sm_100/103/107]  tcgen05 异步张量核 + 专用片上 TMEM (256 KB/SM)
========================================================================================
  HBM/L2 ==(TMA + 2-CTA Peer Load)==> [ Unified L1/SMEM: 256 KB (10.7 达 336 KB!) ]
                                                |
                                                v  (单线程异步发射 tcgen05.mma)
                                      +--------------------+
                                      | 5th-Gen Tensor Core|  (支持 FP6/FP4 块缩放,
                                      |  (支持 2-CTA 协同) |   2x 吞吐 + 更宽 Tile)
                                      +---------+----------+
                                                | (累加器 D 零接触通用 RF!)
                                                v
   +-----------------------------------+   +------------------------------------------+
   | 64K x 32b 通用 Register File      |   | 专用 Tensor Memory (TMEM: 256 KB / SM)   |
   | (完全解放！仅用于 Epilogue/标量)  |<=>| (128 lanes x 512 cols x 32b, 显式管理)   |
   +-----------------------------------+   +------------------------------------------+
```

<div class="callout" markdown="1">
**系统架构深水区：为什么 64K 寄存器文件跨越 5 代架构纹丝不动？**

查看表 34 最令人震撼的数字之一是：**从 `sm_75` 到 `sm_12.x`，每 SM 的 32 位寄存器总量始终精确锁定在 64 K（即 256 KB/SM），单线程上限始终为 255 个**。原因根植于超大规模集成电路（VLSI）的物理极限：
1. **多端口 SRAM 的面积与功耗平方爆炸**：SM 内部有 4 个 Sub-partition，每个周期需要为 FMA/INT32/SFU/LDST/Tensor Core 同时提供多路源操作数读端口与写回端口（配合 Operand Collector 仲裁）。将通用寄存器文件翻倍不仅带来巨大的 SRAM 静态漏电，更会让交叉开关布线拥塞和单次访问能耗（pJ/op）急剧飙升。
2. **微架构演进的真正答案是“把重负载逐出通用 RF”**：Ampere 用 `cp.async` 将全局内存到 SMEM 的搬运移出 RF；Hopper 用 `WGMMA` 将矩阵输入 $A/B$ 移出 RF，并用 `warpgroup.regalloc`（`setmaxnreg`）允许生产者 Warp 把闲置寄存器借给消费者 Warp；Blackwell 数据中心架构（`sm_100`）则彻底引入独立编址、极低端口复杂度的专用 **Tensor Memory（TMEM）**，将体积最庞大的 FP32 累加器从通用 RF 中完全剥离。
</div>

---

## 3. 四重 SM 硬件约束、占用率悬崖与交互式模拟器

SM 能否在每个时钟周期隐藏访存与指令流水线延迟，取决于同时驻留在单个 SM 上的活跃 Warp 数量，即**理论占用率（Theoretical Occupancy）**：

$$\text{Occupancy} = \frac{W_{\text{active}}}{W_{\max}} = \frac{B_{\text{active}} \cdot W_{\text{blk}}}{W_{\max}}, \qquad W_{\text{blk}} = \left\lceil \frac{\text{blockDim}}{32} \right\rceil$$

其中，单 SM 可同时驻留的活跃线程块数 $B_{\text{active}}$ 由四道**严格的硬件天花板**取最小值决定：

$$B_{\text{active}} = \min\Big(B_{\text{warp}},\; B_{\text{slot}},\; B_{\text{reg}},\; B_{\text{smem}}\Big)$$

下面逐项展开每一项约束的精确硬件公式——**忽略任何一条对齐粒度规则，手工算出的 Occupancy 都会与 Nsight Compute 实测值大相径庭**：

### 3.1 约束一与约束二：Warp 槽位上限与 CTA 硬件槽位上限

$$B_{\text{warp}} = \left\lfloor \frac{W_{\max}}{W_{\text{blk}}} \right\rfloor, \qquad B_{\text{slot}} = B_{\max}$$

- 在 `sm_80 / 90 / 100 / 103` 上：$W_{\max} = 64,\; B_{\max} = 32$。若 `blockDim = 64`（2 Warps/Block），理论上 $B_{\text{warp}} = 64/2 = 32 = B_{\max}$，刚好填满 100% Occupancy；但若 `blockDim = 32`（1 Warp/Block），则 $B_{\text{slot}} = 32$ 将成为硬瓶颈，Occupancy 封顶在 $32/64 = 50\%$！
- 在 `sm_86 / 87 / 107` 上：$B_{\max} = 16$；在 `sm_89 / 110 / 12.x` 上：$B_{\max} = 24,\; W_{\max} = 48$。若在 `sm_86` 上启动 `blockDim = 64`（2 Warps/Block），最多只能驻留 16 个 Block，即 $16 \times 2 = 32$ Warps，Occupancy 直接卡死在 $32/48 = 66.7\%$。

### 3.2 约束三：寄存器文件约束与“占用率悬崖（Occupancy Cliff）”

虽然表 34 给出每 SM 共 65,536 个 32 位寄存器，但硬件并非按单线程 1 个寄存器分配，而是遵循两级物理粒度（以 `sm_75`–`sm_12.x` 为例）：

1. **Warp 级分配粒度（256 regs/warp = 8 regs/thread）**：
   $$R_{\text{warp}} = \left\lceil \frac{32 \cdot R_{\text{thr}}}{256} \right\rceil \times 256 = \left\lceil \frac{R_{\text{thr}}}{8} \right\rceil \times 256$$
2. **4 个 Sub-partition 独立分库（每区 $65536 / 4 = 16384$ regs）**：
   每个 Sub-partition 的寄存器文件物理独立，因此单个 Sub-partition 最多能容纳的 Warp 数为：
   $$W_{\text{reg\_sub}} = \left\lfloor \frac{16384}{R_{\text{warp}}} \right\rfloor \implies W_{\text{reg\_SM}} = 4 \cdot W_{\text{reg\_sub}}$$
   最终由寄存器决定的每 SM 最大 Block 数为：
   $$B_{\text{reg}} = \left\lfloor \frac{W_{\text{reg\_SM}}}{W_{\text{blk}}} \right\rfloor = \left\lfloor \frac{4 \cdot \lfloor 16384 / R_{\text{warp}} \rfloor}{W_{\text{blk}}} \right\rfloor$$

这条向下取整的阶梯函数直接造就了著名的 **Register Occupancy Cliff（寄存器占用率悬崖）**（以 $W_{\max} = 64$ 的 `sm_80/90/100` 为例）：

| 每线程寄存器 $R_{\text{thr}}$ | 对齐后 $R_{\text{warp}}$ | 每 Sub-partition 最大 Warp | 全 SM 最大 Warp ($W_{\text{reg\_SM}}$) | 理论最大 Occupancy | 悬崖效应说明 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| $1 \sim 32$ | $\le 1024$ | 16 (满载) | 64 | **100.0%** | 满载黄金区间 |
| **$33 \sim 40$** | 1280 | **12** | **48** | **75.0%** | **悬崖 #1**：多用 1 个寄存器（32→33），吞吐并发骤降 **25%** |
| $41 \sim 48$ | 1536 | 10 | 40 | 62.5% | 注意 40 不是 16 的倍数，16-Warp Block 只能放 2 个（32 Warps） |
| $49 \sim 56$ | 1792 | 9 | 36 | 56.25% | — |
| $57 \sim 64$ | 2048 | 8 | 32 | **50.0%** | 常见高算术强度内核甜蜜点 |
| **$65 \sim 72$** | 2304 | **7** | **28** | **43.75%** | 若 `blockDim = 256` (8 Warps)，$\lfloor 28/8 \rfloor = 3$ Blks = **24 Warps (37.5%)** |
| $121 \sim 128$ | 4096 | 4 | 16 | **25.0%** | 大 Tile GEMM / FlashAttention 典型区间 |
| $129 \sim 255$ | $\le 8192$ | 2 | 8 | **12.5%** | 极端寄存器分块或 `warpgroup` 借调上限 |

### 3.3 约束四：统一 L1/SMEM 离散切分与 1 KB 硬件保留陷阱

仔细核对表 34 与表 35，会发现两个极其关键的工程细节：

1. **1 KB 硬件系统保留（`sm_80+`）**：在 `sm_80` 上每 SM 最大 SMEM 为 **164 KB**，但单个 Block 最大只能申请 **163 KB**；在 `sm_90 / 100 / 103 / 110` 上为 **228 KB vs 227 KB**；在 `sm_86 / 89 / 12.x` 上为 **100 KB vs 99 KB**；在 `sm_107` 上为 **328 KB vs 327 KB**。这 **1 KB 差额由硬件/驱动永久保留用于系统元数据**（例如部分异步屏障、内核参数或运行时辅助状态）。如果你的单 Block 静态+动态 SMEM 精确写成 `228 * 1024` 字节，在 H100/B200 上会直接触发 `cudaErrorInvalidValue` 启动失败！
2. **离散切分档位与 1 KB 块分配粒度**：
   单 SM 实际可用的共享内存天花板 $S_{\max}$ 只能取表 35 中预定义的离散档位（例如 `sm_90/100` 为 `{0, 8, 16, 32, 64, 100, 132, 164, 196, 228}` KB），且单 Block 的 SMEM 分配在硬件上按 **1 KB**（或部分架构下 128B/256B 对齐后以 1 KB 级切分评估）向上取整：
   $$S_{\text{blk\_alloc}} = \left\lceil \frac{S_{\text{static}} + S_{\text{dynamic}}}{1024} \right\rceil \text{ KB}, \qquad B_{\text{smem}} = \left\lfloor \frac{S_{\max}}{S_{\text{blk\_alloc}}} \right\rfloor$$
   同时务必注意两道**显式 Opt-in 门禁**：
   - 任意架构上，单 Block 请求 $> 48\text{ KB}$ SMEM 时，**必须**改用 `extern __shared__` 动态共享内存，并在启动前调用：
     `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)`。
   - 在 **`sm_107`** 上启用 **328 KB** 超大共享内存档位（此时 L1/Texture 缓存被压缩至仅剩 $336 - 328 = 8\text{ KB}$）时，还必须额外设置 `cudaFuncAttributeSharedMemoryMode` 或 `cudaLaunchAttributeSharedMemoryMode` 为 `cudaSharedMemoryModeAllowOversizedSharedMemory`。

### 3.4 交互实验：SM 占用率四重硬件约束模拟器

在下方交互模拟器中切换 `sm_80` / `sm_90` / `sm_100`，亲自验证三类典型边界现象：
- **实验 A（寄存器悬崖）**：固定 `sm_90`、`blockDim = 256`、`SMEM = 32 KB`，将 `Regs/Thread` 从 `64` 滑到 `72`，观察活跃 Block 从 `4` 骤降至 `3`（Occupancy 从 `50%` 跌至 `37.5%`）。
- **实验 B（SMEM 跨代跃升）**：固定 `blockDim = 256`、`Regs/Thread = 48`、`SMEM = 56 KB`，将架构从 `sm_80`（164 KB）切换到 `sm_90`（228 KB），观察 `SMEM 约束上限` 从 `2 Blocks` 跃升至 `4 Blocks`（Occupancy 从 `25%` 直接翻倍到 `50%`）。
- **实验 C（小 Block 槽位封顶）**：设置 `blockDim = 32`、`Regs/Thread = 32`、`SMEM = 0 KB`，观察为什么即使寄存器和共享内存全空，Occupancy 也永远被硬件 `32 Blocks/SM` 锁死在 `50.0%`。

<div data-widget="cuda-occupancy-calc"></div>

<div class="callout" markdown="1">
**工程反直觉警告：千万不要盲目追求 100% Occupancy！**

根据 Little's Law，隐藏全球访存延迟（约 400–600 周期）或算术流水线延迟（约 4–24 周期）只需要足够的**指令级并行（ILP）与线程级并行（TLP）之积**。在现代 AI / HPC 核心算子（如 CUTLASS GEMM、FlashAttention-2/3）中：
- **Memory-Bound 算子**（如 Elementwise、LayerNorm、RMSNorm、Softmax）：通常需要较高 Occupancy（$\ge 50\%$–$75\%$）来保持足够的 in-flight 访存请求以打满 HBM 带宽。
- **Compute-Bound / Tensor Core 算子**：增大单 CTA 的 Tile 尺寸（例如 $128 \times 256$）会成比例提高算术强度（Arithmetic Intensity，$\text{FLOPs/Byte} \propto \frac{MN}{M+N}$），同时拉高寄存器和 SMEM 消耗。在 H100 (`sm_90`) 上，即便单 SM 仅驻留 **1 个 CTA（256–384 线程，Occupancy 仅 12.5%–18.75%）**，只要配合 **TMA 多级流水线 + WGMMA 异步发射**，单 CTA 就足以将全部 4 个 Tensor Core 喂到 90%+ 峰值利用率。此时若强行用 `--maxrregcount` 压低寄存器去换取 50% Occupancy，反而会导致严重的 **Local Memory Register Spilling**，性能暴跌 2×–5×！
</div>

---

## 4. 核心硬件特性的跨代机制深度拆解

### 4.1 Tensor Core 五代演进与数据类型变迁（表 36 深度解读）

对比表 36 中各计算能力支持的输入数据类型，可以清晰看到 NVIDIA AI 计算芯片的架构演进逻辑：

1. **Turing (`7.5`) — 推理量化试水**：仅支持 `FP16`、`INT8`、`INT4`，尚不支持 `BF16` 与 `TF32`，且通过 `wmma` / 早期 Warp 级 `mma` 同步执行。
2. **Ampere (`8.0 / 8.6 / 8.7`) — 训练与科学计算全面统一**：
   - 引入 **`TF32`**（19 位内部格式：1 符号 + 8 指数同 FP32 + 10 尾数同 FP16）与 **`BF16`**，彻底消除 FP16 训练时的梯度溢出与 Loss Scaling 负担；
   - `8.0`（A100）首次加入 **`FP64` Tensor Core**（`dmma`），将传统 HPC 双精度矩阵算力推上新台阶（而 `8.6`/`8.7` 将其移除）。
3. **Ada (`8.9`) 与 Hopper (`9.0`) — FP8 时代与 Warpgroup 异步化**：
   - `8.9` 与 `9.0` 正式引入 **`FP8`（E4M3 / E5M2）** Tensor Core；
   - 注意一个极易忽略的表格变化：**自 `9.0` 起，所有架构均已彻底移除硬件 `INT4` Tensor Core 支持**！因为整数低比特量化在 LLM 激活/权重分布存在离群值时精度塌陷严重，行业重心转向浮点微缩放格式。
   - 在执行模型上，`9.0`（需 `sm_90a`）引入了跨 4 个连续 Warp（128 线程）的异步 **`wgmma.mma_async`**，操作数直接从 SMEM 流向 Tensor Core。
4. **Blackwell (`10.0 / 10.3 / 10.7 / 11.0 / 12.x`) — 亚字节浮点 FP6/FP4 与 TMEM 革命**：
   - 全系新增 **`FP6`** 与 **`FP4`（支持 OCP MXFP4 / NVFP4 块级微缩放量化）**，将大语言模型推理的带宽与显存占用再砍一半；
   - 仔细观察 **`10.7`** 在表 36 中的独特配置：它支持 `FP64` 到 `FP4` 的全浮点谱系，但**移除了 `INT8`**（与 `10.0`/`10.3`/`12.x` 不同）；而 **`10.3`、`11.0`、`12.x`** 则移除了 `FP64` Tensor Core，专攻 AI 低精度计算密度。
   - 在数据中心 `10.0/10.3/10.7`（`sm_100a`/`sm_100f`）上，第五代 Tensor Core（`tcgen05.mma`）不仅支持**单线程异步发射**和 **2-CTA 协作矩阵乘**（两个 SM 共同拼装超宽权重矩阵，将 SMEM 带宽需求减半），更将结果写入专用的 **TMEM**，彻底终结了累加器与通用寄存器抢空间的十年顽疾。

### 4.2 异步数据通路与原语演进（表 32 深度解读）

表 32 列出的十余项硬件特性并非零散拼凑，而是构成了现代 GPU **“异步计算-搬运完全解耦（Warp Specialization）”** 软件栈的四大基石：

- **Ampere (`8.x`) 奠基异步流水线**：
  - 硬件加速 `memcpy_async`（`cp.async`）+ 硬件加速分离式 Arrive/Wait 屏障（`mbarrier`）+ L2 缓存驻留管理（`cudaAccessPolicyWindow`）+ `redux.sync`（单指令 Warp 归约）+ 原生 `bfloat16` 标量/向量运算。
  - 这使得在 `sm_80` 上首次能够实现“不经寄存器、计算与全局内存搬运重叠”的多级软件流水线（Software Pipelining）。
- **Hopper (`9.0`) 跃迁至集群与张量引擎**：
  - **TMA（Tensor Memory Accelerator）**：专用硬件 DMA 引擎，只需单个线程提交一个 `CUtensorMap` 描述符，硬件自动完成高达 5D 张量的地址步长计算、越界自动补零、SMEM Swizzle 防 Bank Conflict 排布以及跨 SM 的 **Multicast（多播）**。
  - **Thread Block Cluster & Distributed Shared Memory（DSMEM）**：在 Grid 与 Block 之间插入 **Cluster** 层级，调度器保证同一 Cluster 内的 CTA 被联合调度到同一 GPC（Graphics Processing Cluster）内，通过 SM-to-SM 专用高速网络直接读写同伴 CTA 的 Shared Memory，将跨块通信延迟从 ~200 周期（经 L2）压低至 ~50–100 周期。
  - **128-bit 原子操作与向量浮点原子加**：`sm_90+` 支持全局/共享内存 128-bit 整数原子（方便无锁指针+版本戳 CAS）以及全局内存 `float2`/`float4` 向量 `atomicAdd()`（大幅提升梯度归约/Scatter-Add 吞吐）。
  - **DPX 指令**：加速动态规划（如 Smith-Waterman 基因比对、Floyd-Warshall 最短路）的三元最小/最大+加法复合指令。注意表 32 中的关键差异：**仅 `9.0` 与 `10.x` 提供原生硬件 DPX 加速**，在 `7.x / 8.x / 11.0 / 12.x` 上编译器会将其自动回退为多条基础指令模拟！
- **Blackwell (`10.x+`) 拓展高精度与可靠性**：
  - 全系（`10.x / 11.0 / 12.x`）新增 **128-bit 精度浮点运算**（quad-precision FP128）支持；
  - `10.7` 新增架构/家族专属的 **TMA 数据有效性报告（TMA Data Validity Reporting）**，允许批量异步拷贝在硬件层回报数据完整性状态（须用 `compute_107f` 或 `compute_107a` 编译）。

### 4.3 Green Contexts 与物理 SM 拓扑对齐（表 33 末尾两行解析）

表 33 最后两行经常被初学者忽略，却对在线推理服务（例如 Prefill 与 Decode 共卡隔离，或计算与 NCCL 通信隔离）至关重要：

| 计算能力 | Green Context 最小 SM 分区大小 (`useFlags=0`) | SM 协同调度对齐粒度 (`useFlags=0`) | 背后对应的物理拓扑约束 |
| :--- | :---: | :---: | :--- |
| `7.5` | 2 SMs | 2 SMs | 按单个 TPC（2 SMs/TPC）切分 |
| `8.0 / 8.6 / 8.7 / 8.9` | 4 SMs | 2 SMs | 最小分区 2 TPCs，按 TPC 对齐 |
| `9.0 / 10.x / 11.0 / 12.x` | **8 SMs** | **8 SMs** | 为保证 **Thread Block Cluster** 能在同一 GPC 内联合调度并维持 TMA Multicast/DSMEM 亲和性，强制按 8 SM 粒度对齐 |

这意味着在 H100/B200 上通过 `cuDevSmResourceSplitByCount()` 切分 Green Context 时，即使你只为通信内核申请 `4` 个 SM，驱动也会按 **8 SM** 对齐向下/向上取整并消耗完整 8 个 SM 配额。

### 4.4 `libcu++` `<cuda/devices>` 现代自省编程范式

传统 CUDA 代码大量依赖 `cudaGetDeviceProperties()`——但该函数需要一次昂贵的驱动查询并返回体积庞大的结构体（包含大量与当前决策无关的字段），且无法在设备端 `constexpr` 分支中使用。现代 CUDA（CCCL / `libcu++`）推荐使用 `<cuda/devices>` 实现**编译期 + 运行期双轨零开销自省**：

```cpp
#include <cuda/devices>

// 1. 设备端编译期零开销裁剪：根据当前编译目标自动选择指令通路与 SMEM 策略
template <typename T>
__global__ void adaptive_kernel(T* data, int n) {
    // current_arch_traits() 是 constexpr，编译期完全常量折叠，零运行时开销
    constexpr auto traits = cuda::device::current_arch_traits();

    if constexpr (traits.tma_supported) {
        // sm_90+: 走 TMA 异步块加载 + mbarrier 通路
    } else if constexpr (traits.cp_async_supported) {
        // sm_80~89: 走 cp.async 逐线程异步流水线通路
    } else {
        // sm_75: 走同步寄存器中转通路
    }

    if constexpr (traits.redux_intrinsic) {
        // sm_80+: 使用单周期硬件 Warp 归约 redux.sync
    } else {
        // sm_75: 回退至 __shfl_down_sync 树形归约
    }
}

// 2. 主机端运行期动态查询：精确匹配目标物理设备的 opt-in SMEM 上限
void configure_launch(int device_id, const void* kernel_ptr, size_t req_smem) {
    auto cc     = cuda::device_attributes::compute_capability(device_id);
    auto traits = cuda::arch_traits_for(cc); // 查表映射，无需全量 GetDeviceProperties

    if (req_smem > traits.max_shared_memory_per_block_optin) {
        // 安全降级 Tile 尺寸，避免 cudaErrorInvalidValue
    } else if (req_smem > traits.max_shared_memory_per_block) { // > 48 KB
        cudaFuncSetAttribute(kernel_ptr,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(req_smem));
    }
}
```

<div class="callout" markdown="1">
**生产级 Fatbin 编译策略与 `a`/`f`/基线目标避坑指南**

在多代 GPU 混布的集群（例如同时包含 A100、L40S、H100、B200、B300 与 RTX 5090）中构建单一二进制库时，最常见的线上事故是 `cudaErrorNoKernelImageForDevice` 或性能静默退化。请牢记以下三条铁律：
1. **永远为未来未知架构保留一份无后缀 Baseline PTX**：例如 `-gencode arch=compute_100,code=compute_100`（或以最低通用架构为基准保留 PTX），否则当新架构上线时驱动无法执行 PTX JIT。
2. **`sm_90a` / `compute_90a` 绝对不可向前 JIT**：在 H100 上使用 WGMMA 必须加 `-gencode arch=compute_90a,code=sm_90a`，但请务必清楚该 cubin **只在 9.0 上运行**——切勿只打包 `compute_90a` 而不为 `sm_100f` / `sm_120f` 提供对应代码路径。
3. **优先用 `f`（家族目标）替代 `a`（架构目标）以减少二进制膨胀**：如果内核仅使用 Blackwell 数据中心家族共享的 `tcgen05` 特性，编译 `-gencode arch=compute_100f,code=sm_100f` 即可一次覆盖 `10.0`、`10.3` 与 `10.7`（同时内嵌 `compute_100f` PTX 供同家族未来成员 JIT）；仅当用到严格单一代际独占指令（如 `10.0` 专有特性或 `10.7` TMA 有效性报告配合 `compute_107a`）时，才启用 `a` 后缀。
</div>

---

## 5. 深度推导与自测实战

{% details 实战推导 1：跨架构 Occupancy 悬崖与四重约束精确计算（sm_80 vs sm_89 vs sm_90 vs sm_107） %}
**题目背景**：
你编写了一个高性能融合算子内核 `fused_norm_gemv`，经 `nvcc --ptxas-options=-v` 编译后报告资源消耗为：
- 线程块配置：`blockDim = 256`（即 $W_{\text{blk}} = 8$ Warps/Block）
- 寄存器消耗：`68 registers / thread`
- 动态共享内存：`56 KB / block`（静态共享内存 `0 KB`）

**问题**：
1. 分别计算该内核在 **`sm_80`**、**`sm_89`**、**`sm_90`** 与 **`sm_107`** 四个架构上的：实际每 Block 寄存器占用、四重约束上限（$B_{\text{warp}}, B_{\text{slot}}, B_{\text{reg}}, B_{\text{smem}}$）、最终活跃 Block/Warp 数、理论 Occupancy，以及各架构的**第一瓶颈**。
2. 如果你通过 `__launch_bounds__(256, 4)` 或代码重构将每线程寄存器从 `68` 压低至 `64`（不引发明显 register spill），哪个架构的 Occupancy 会立刻提升？提升多少？哪个架构依然纹丝不动？为什么？

---

**完整分步解答**：

**第一步：计算公共的 Warp 级与 Block 级寄存器占用**
- 每线程 `68` 个寄存器，按硬件 8 regs/thread（256 regs/warp）向上对齐：
  $$R_{\text{warp}} = \left\lceil \frac{32 \times 68}{256} \right\rceil \times 256 = \left\lceil 8.5 \right\rceil \times 256 = 9 \times 256 = 2304 \text{ regs/warp}$$
- 单个 Sub-partition（16,384 regs）可容纳的最大 Warp 数：
  $$W_{\text{reg\_sub}} = \left\lfloor \frac{16384}{2304} \right\rfloor = \lfloor 7.111 \rfloor = 7 \text{ warps/sub-partition}$$
- 全 SM（4 个 Sub-partition）的寄存器总并发 Warp 上限：
  $$W_{\text{reg\_SM}} = 4 \times 7 = 28 \text{ warps/SM}$$
- 因为每个 Block 需要 $W_{\text{blk}} = 8$ Warps，所以由寄存器决定的最大 Block 数为（四代架构均为 64K 寄存器文件）：
  $$B_{\text{reg}} = \left\lfloor \frac{28}{8} \right\rfloor = \mathbf{3 \text{ Blocks/SM}}$$

**第二步：逐架构核算四重约束（注意必须已对 >48 KB SMEM 执行 `cudaFuncAttributeMaxDynamicSharedMemorySize` opt-in）**

1. **Ampere `sm_80`**（$W_{\max}=64, B_{\max}=32, S_{\max}=164\text{ KB}$）：
   - $B_{\text{warp}} = 64 / 8 = 8$
   - $B_{\text{slot}} = 32$
   - $B_{\text{reg}} = 3$
   - $B_{\text{smem}} = \lfloor 164 / 56 \rfloor = \lfloor 2.928 \rfloor = \mathbf{2}$
   - 结果：$B_{\text{active}} = \min(8, 32, 3, 2) = \mathbf{2\text{ Blocks}}$，$W_{\text{active}} = 16$，**Occupancy = $16/64 = 25.0\%$**，第一瓶颈：**SMEM**（且实际选用的离散档位为 132 KB 或 164 KB，2 块占用 112 KB）。

2. **Ada `sm_89`**（$W_{\max}=48, B_{\max}=24, S_{\max}=100\text{ KB}$）：
   - $B_{\text{warp}} = 48 / 8 = 6$
   - $B_{\text{slot}} = 24$
   - $B_{\text{reg}} = 3$
   - $B_{\text{smem}} = \lfloor 100 / 56 \rfloor = \mathbf{1}$
   - 结果：$B_{\text{active}} = \min(6, 24, 3, 1) = \mathbf{1\text{ Block}}$，$W_{\text{active}} = 8$，**Occupancy = $8/48 = 16.7\%$**，第一瓶颈：**SMEM**。

3. **Hopper `sm_90`**（$W_{\max}=64, B_{\max}=32, S_{\max}=228\text{ KB}$）：
   - $B_{\text{warp}} = 8$，$B_{\text{slot}} = 32$，$B_{\text{reg}} = 3$
   - $B_{\text{smem}} = \lfloor 228 / 56 \rfloor = \lfloor 4.071 \rfloor = \mathbf{4}$
   - 结果：$B_{\text{active}} = \min(8, 32, 3, 4) = \mathbf{3\text{ Blocks}}$，$W_{\text{active}} = 24$，**Occupancy = $24/64 = 37.5\%$**，第一瓶颈：**寄存器**！

4. **Blackwell `sm_107`**（$W_{\max}=32, B_{\max}=16, S_{\max}=328\text{ KB}$（若启用超大模式）或 $228\text{ KB}$）：
   - $B_{\text{warp}} = 32 / 8 = 4$，$B_{\text{slot}} = 16$，$B_{\text{reg}} = 3$
   - $B_{\text{smem}} = \lfloor 228 / 56 \rfloor = 4$（无需启用 328 KB 超大模式即已达 4）
   - 结果：$B_{\text{active}} = \min(4, 16, 3, 4) = \mathbf{3\text{ Blocks}}$，$W_{\text{active}} = 24$，**Occupancy = $24/32 = 75.0\%$**，第一瓶颈：**寄存器**！

**第三步：将寄存器从 `68` 降至 `64` 的架构分化效应**
- $R_{\text{thr}} = 64 \implies R_{\text{warp}} = 8 \times 256 = 2048$
- $W_{\text{reg\_sub}} = \lfloor 16384 / 2048 \rfloor = 8 \implies W_{\text{reg\_SM}} = 32 \implies B_{\text{reg}} = 32 / 8 = \mathbf{4\text{ Blocks/SM}}$
- **结果对比**：
  - **`sm_90`**：从 3 Blocks 跃升至 **4 Blocks**（32 Warps，**Occupancy 37.5% → 50.0%，+33% 并发**）！
  - **`sm_107`**：从 3 Blocks 跃升至 **4 Blocks**（32 Warps，**Occupancy 75.0% → 100.0%，打满 SM**）！
  - **`sm_80` 与 `sm_89` 纹丝不动**：因为它们的第一瓶颈是 SMEM（分别卡在 2 Blocks 与 1 Block）。在 `sm_80` 上，若想突破 2 Blocks，必须同时将单块 SMEM 从 `56 KB` 压到 `<= 54 KB`（$54 \times 3 = 162 \le 164\text{ KB}$）才能解锁第 3 个 Block！
{% enddetails %}

{% details 实战推导 2：Hopper sm_90 与 Blackwell sm_100 上 GEMM 多级流水线的 SMEM 与寄存器预算封顶分析 %}
**题目背景**：
你在设计一个 BF16 输入、FP32 累加的 Tensor Core GEMM 内核，单 CTA 的矩阵分块尺寸为 $B_M = 128,\; B_N = 256,\; B_K = 64$，采用 TMA 异步多级环形缓冲流水线（Stage 数量为 $S$）。每个 Stage 需要在 SMEM 中存放：
- 矩阵 $A$ Tile：$B_M \times B_K \times 2\text{ B} = 128 \times 64 \times 2 = 16\text{ KB}$
- 矩阵 $B$ Tile：$B_N \times B_K \times 2\text{ B} = 256 \times 64 \times 2 = 32\text{ KB}$
- 每 Stage 合计：$16 + 32 = 48\text{ KB}$
- 另有 Epilogue 输出暂存与 `mbarrier` 元数据共占用 $35\text{ KB}$ 固定 SMEM。

**问题**：
1. 在 Hopper `sm_90`（及 Blackwell `sm_100`）上，单 CTA 最多能开启多少级流水线 $S$？若把固定开销压缩到 `36 KB` 且设 $S=4$，为什么 `4 * 48 + 36 = 228 KB` 会导致运行时直接报错？
2. 在 Hopper `sm_90` 上，假设使用 2 个消费者 Warpgroup（共 256 个计算线程）共同持有 $128 \times 256$ 的 FP32 累加器，仅累加器本身需要消耗多少个 32 位寄存器/线程？加上 1 个生产者 Warpgroup（128 线程，用于发起 TMA）时，如何避免触及每 SM 64K 寄存器上限？
3. 迁移到 Blackwell `sm_100`（`tcgen05.mma` + TMEM）后，这批 $128 \times 256$ FP32 累加器的存储压力如何发生质变？

---

**完整分步解答**：

**1. 流水线级数 $S$ 与 1 KB 硬件保留硬上限**
- 查表 34：**`sm_90` 与 `sm_100` 的单 SM 最大 SMEM 为 228 KB，但单 Block（CTA）最大 SMEM 仅为 227 KB**（1 KB 由硬件保留）。
- 因此必须满足不等式：
  $$48 \cdot S + 35 \le 227 \implies 48 \cdot S \le 192 \implies S \le \mathbf{4}$$
  当 $S=4$ 时，总计 $4 \times 48 + 35 = 227\text{ KB}$，恰好踩在物理红线上（须显式 opt-in `cudaFuncAttributeMaxDynamicSharedMemorySize = 227 * 1024`）。
- 若固定开销为 `36 KB` 且 $S=4$，总申请量为 `228 KB > 227 KB`（超出了 `max_shared_memory_per_block_optin`），`cudaFuncSetAttribute` 或 Kernel 启动将直接返回 **`cudaErrorInvalidValue`**！

**2. Hopper `sm_90` 上的通用 Register File 预算核算**
- $128 \times 256 = 32,768$ 个 FP32 累加器元素 = **32,768 个 32 位寄存器**，正好占去整个 SM 64K 寄存器文件的一半！
- 分摊到 256 个消费者线程上，仅累加器就需要：
  $$\frac{32768}{256} = \mathbf{128 \text{ regs/thread}}$$
- 加上地址索引、循环变量、Epilogue 类型转换等临时寄存器（通常需 40–60 个），消费者线程实际需求约 **168–192 regs/thread**（按 8 对齐至 192 regs/thread），256 个消费者线程总计占用：
  $$256 \times 192 = 49,152 \text{ regs}$$
- 如果剩余的 128 个生产者线程也按相同寄存器上限分配，则需要 $128 \times 192 = 24,576$ regs，总计 $73,728 > 65,536$，**直接超出单 SM 64K 寄存器上限导致编译/启动失败或严重 Register Spill**！
- **Hopper 标准解法**：使用 `sm_90` 的动态寄存器重分配指令 `setmaxnreg`（`warpgroup.regalloc`）：生产者 Warpgroup（仅负责 TMA 发射，无需累加器）主动调用 `setmaxnreg.dec` 将自身上限降至 **40 regs/thread**（仅占 $128 \times 40 = 5,120$ regs），将腾出的配额交给消费者 Warpgroup 调用 `setmaxnreg.inc` 升至 **232 regs/thread**（$256 \times 232 = 59,392$ regs），总计 $5120 + 59392 = 64,512 \le 65,536$，完美装入单个 SM！

**3. Blackwell `sm_100` 上 TMEM 带来的范式级解放**
- 32,768 个 FP32 累加器（$32768 \times 4\text{ B} = \mathbf{128\text{ KB}}$）被 `tcgen05.mma` 直接存放在每 SM 独立配置的 **256 KB 专用 TMEM** 中（仅占 TMEM 一半容量，甚至允许对两个 $128 \times 256$ 输出 Tile 做双缓冲重叠 Epilogue！）。
- 通用 64K Register File 中**零个寄存器被长生命周期累加器占领**，因此：
  - 不再需要耗费 256 个计算线程仅为了“凑够寄存器来装累加器”；
  - Epilogue Warp 按小切片分批用 `tcgen05.ld` 从 TMEM 读出结果并写回 HBM，极大降低寄存器压力，同时允许更大的 $B_M \times B_N$ Tile 与更高的流水线重叠度。
{% enddetails %}

{% details 实战推导 3：多代异构 GPU 集群 Fatbin 编译目标与运行时故障排查 %}
**题目背景**：
你的推理框架需要发布一个预编译共享库 `libfastgemm.so`，目标运行集群包含以下 6 种 GPU：
- A100 (`8.0`)、L40S (`8.9`)、H100 (`9.0`)、B200 (`10.0`)、B300 (`10.3`)、RTX 5090 (`12.0`)，以及一款带 TMA 数据有效性报告的定制 SKU (`10.7`)。

内核中包含四套条件编译后端：
- 后端 1：`cp.async` + `mma.sync`（基线通用后端，支持 `sm_80+`）
- 后端 2：Hopper `wgmma.mma_async` + TMA（仅 `sm_90a`）
- 后端 3：Blackwell 数据中心 `tcgen05.mma` 通用家族内核（面向 `10.x` 家族）
- 后端 4：`10.7` 专用高可靠内核（使用 328 KB SMEM + TMA 数据有效性报告）

**问题**：
1. 给出最小化二进制体积且零兼容性漏洞的 `nvcc -gencode` 编译参数组合，并说明每一条 `-gencode` 分别覆盖哪几款 GPU。
2. 运维团队报告了以下三个真实线上故障，请分别指出根因与精确修复方案：
   - **故障 A**：在 RTX 5090 (`12.0`) 上运行只编译了 `-gencode arch=compute_100f,code=sm_100f` 与 `-gencode arch=compute_100f,code=compute_100f` 的测试程序，报错 `cudaErrorNoKernelImageForDevice`。
   - **故障 B**：在 L40S (`8.9`) 上运行后端 1（单块申请 `64 KB` 动态 SMEM），在 A100 上明明正常，在 L40S 上却报 `cudaErrorInvalidValue`；排查发现代码里硬编码了 `cudaFuncSetAttribute(..., 128 * 1024)`。
   - **故障 C**：在 `10.7` 设备上已经调用了 `cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 320 * 1024)`，启动仍然失败。

---

**完整分步解答**：

**1. 推荐的 `nvcc -gencode` 生产构建矩阵**
```bash
nvcc \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90a,code=sm_90a \
  -gencode arch=compute_100f,code=sm_100f \
  -gencode arch=compute_107f,code=sm_107f \
  -gencode arch=compute_120f,code=sm_120f \
  -gencode arch=compute_100,code=compute_100 \
  fastgemm.cu -o libfastgemm.so
```
各条目覆盖逻辑解析：
- `sm_80` / `sm_89`：分别原生覆盖 A100 (`8.0`) 与 L40S (`8.9`，启用 FP8 `mma`)。
- `sm_90a`：原生覆盖 H100 (`9.0`)，解锁 `wgmma` 架构专属指令（注意不能用无后缀 `sm_90` 替代）。
- `sm_100f`（家族目标）：一次编译原生覆盖 **`10.0`（B200）、`10.3`（B300）与 `10.7`** 共享的后端 3 家族特性，无需为 `10.0` 和 `10.3` 分别生成两份独立 `a` 后缀 cubin。
- `sm_107f`（或 `sm_107a`）：专门解锁 `10.7` 的 TMA 数据有效性报告（参见表 32 脚注 `[2]`），同时保持对 `10.7` 所属家族未来扩展成员的兼容。
- `sm_120f`：原生覆盖 RTX 5090 (`12.0`) 及其同家族 `12.1` 设备（启用 `12.x` 的 FP4/FP6 Tensor Core）。
- `arch=compute_100,code=compute_100`（无后缀基线 PTX）：作为面向未知未来架构（如 `11.0` 或更晚主版本）的兜底 JIT 映像，确保绝不会出现 `cudaErrorNoKernelImageForDevice`。

**2. 三个线上故障的精准根因与修复**
- **故障 A 根因**：`compute_100f` 是 **`10.x` 家族专属目标**，查表 31 可知其仅兼容 `10.0 / 10.3 / 10.7`，**完全不兼容 `12.0`**（即使保留了 `compute_100f` PTX，驱动也禁止将 `100f` PTX JIT 到非同家族的 `12.0` 设备上）。
  - **修复**：为 `12.0` 添加 `-gencode arch=compute_120f,code=sm_120f`（或至少保留无后缀基线 PTX `-gencode arch=compute_100,code=compute_100`）。
- **故障 B 根因**：查表 34，`sm_80`（A100）单 Block 最大 SMEM 为 **163 KB**，所以设置 `128 KB` 合法；但 `sm_89`（L40S）统一数据缓存仅 128 KB，单 Block 最大 SMEM 上限为 **99 KB**！请求 `128 KB > 99 KB` 直接触发 `cudaErrorInvalidValue`。
  - **修复**：绝不硬编码 opt-in 数值，改用 `cuda::arch_traits_for(cc).max_shared_memory_per_block_optin`（或直接传入内核实际需要的精确 `64 * 1024`，而非盲目申请 128 KB）。
- **故障 C 根因**：查表 35 脚注 `[5]`，在 `sm_107` 上启用 **328 KB 超大共享内存模式**（单 Block 请求超过 227 KB、介于 228–327 KB 之间）时，仅设置 `cudaFuncAttributeMaxDynamicSharedMemorySize` 是不够的，硬件默认禁止将 L1 压缩至仅剩 8 KB。
  - **修复**：在设置最大动态 SMEM 的同时，显式通过函数属性 `cudaFuncAttributeSharedMemoryMode` 或启动属性 `cudaLaunchAttributeSharedMemoryMode` 启用 **`cudaSharedMemoryModeAllowOversizedSharedMemory`**。
{% enddetails %}
