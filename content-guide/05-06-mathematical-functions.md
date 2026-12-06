在现代 GPU 架构中，浮点计算不仅是数值分析问题，更是**芯片微架构流水线分配、指令吞吐配比与编译器优化语义**三者交汇的核心战场。从科学计算中因 FMA 收缩引发的对称性破缺，到 FlashAttention 中因一个 `expf(x)` 调用拖垮整颗 H100 Tensor Core 利用率，本章（CUDA Programming Guide 5.6）所涵盖的 IEEE-754 规范、特殊函数单元（SFU）、ULP 误差界与 `--use_fast_math` 语义，直接决定了高性能 CUDA 内核的**数值正确性下限**与**端到端吞吐上限**。

## 1. 全栈定位与学习路径图

浮点与数学函数层位于“编程语言语义—PTX/SASS 指令发射—SM 执行管线”三者之间。理解本节内容后，你可以把看似神秘的精度偏差与性能悬崖全部还原为可定量的硬件行为：

```text
CUDA 浮点计算与数学函数知识图谱（Section 5.6）
├── 数据表示层（IEEE-754 与扩展精度）
│     ├── FP16 / BF16 / FP32 / FP64 / FP128 位宽、动态范围与机器精度
│     ├── Subnormal（次规格化数）渐进下溢 vs FTZ（Flush-to-Zero）吞吐代价
│     └── Special Values（±0, ±Inf, qNaN/sNaN）与 GPU 屏蔽异常模型
├── 指令与微架构层（SM 执行管线配比）
│     ├── FP32 CUDA Core（FFMA 管线：128 ops/clk/SM）
│     ├── Special Function Unit（MUFU 管线：16 ops/clk/SM，1:8 算力比）
│     └── 硬件指令映射：rintf（1条指令）vs roundf（多条）；__expf（2条）vs expf（~20条）
└── 数值分析与编译器语义层
      ├── FMA 单次舍入优势 vs --fmad=true 引发的表达式非对称收缩
      ├── ULP 误差传播推导（__expf 误差为何按 2 + floor(|1.173x|) 线性扩张）
      └── --use_fast_math 翻译单元级“爆炸半径” vs 局部显式内建替换策略
```

## 2. 浮点位级编码与多精度选型第一性原理

IEEE-754 将二进制浮点数统一编码为符号位（Sign）、偏置指数位（Exponent）和隐含前导位的有效数位（Significand / Mantissa）三个字段：

![图 1：IEEE-754 浮点编码的三大基本字段——符号位、指数位与有效数位](/assets/images/floating-point-encoding.drawio.png)

对于规格化数与次规格化数，其真实数学值分别由以下两式给出：

$$
x_{\text{normal}} = (-1)^s \times \left(1 + \sum_{i=1}^{p-1} m_i 2^{-i}\right) \times 2^{E - \text{bias}}, \qquad
x_{\text{subnormal}} = (-1)^s \times \left(\sum_{i=1}^{p-1} m_i 2^{-i}\right) \times 2^{1 - \text{bias}}
$$

其中 $p$ 为总有效位宽（含隐含位），$\text{bias} = 2^{w_e - 1} - 1$（$w_e$ 为指数位宽）。以单精度（$w_e=8, p=24, \text{bias}=127$）和双精度（$w_e=11, p=53, \text{bias}=1023$）为例，各标准格式的位宽分配及 $-192 = (-1)^1 \times 1.5 \times 2^7$ 的具体位编码如下两图所示：

![图 2：IEEE-754 半精度、单精度、双精度与四精度浮点编码的位宽分布](/assets/images/floating-point-ieee.drawio.png)

![图 3：数值 -192 在单精度（float）与双精度（double）下的二进制浮点表示](/assets/images/floating-point-192.drawio.png)

### 2.1 AI 与 HPC 混合精度的硬件权衡：FP16 vs BF16 vs FP32 vs FP64

将 CUDA 支持的所有通用与扩展浮点类型的指数位与尾数位放在同一坐标系下观察，可以立即看清深度神经网络训练为何从 FP16 全面转向 BF16，而科学仿真仍离不开 FP64/FP128：

![图 4：CUDA 支持的各类浮点数据类型的指数位与尾数位长度对比](/assets/images/floating-point.drawio.png)

- **FP16（`__half`，1-5-10）**：动态范围极窄，最大有限值仅为 $65504$，最小正规格化数为 $2^{-14} \approx 6.1 \times 10^{-5}$。在反向传播中，梯度极易下溢归零或激活值溢出为 `Inf`，因此 FP16 训练必须配合复杂的**动态损失缩放（Dynamic Loss Scaling）**。
- **BF16（`__nv_bfloat16`，1-8-7）**：直接截取 FP32 的高 16 位——保留了与 FP32 完全相同的 8 位指数（动态范围高达 $\sim 3.39 \times 10^{38}$），代价是将尾数压缩至 7 位（机器精度 $\epsilon = 2^{-7} \approx 0.78\%$）。在 LLM 训练中，前向/反向 GEMM 的核心痛点是动态范围而非单元素高精度，因此 BF16 无需 Loss Scaling 即可稳定收敛，同时与 FP32 的互转仅需移位/舍入操作，硬件开销极低。
- **扩展类型的隐式 `float` 仿真陷阱**：注意第 5.6.7 节各 ULP 表中标为 `N/A` 的条目（如 `__half` 与 `__nv_bfloat16` 的 `pow`、`erf`、`expm1`、`tan` 等）。CUDA 对这些函数并没有原生 16 位硬件实现，编译器会自动插入 `F2F.F32.F16` $\to$ FP32 函数 $\to$ `F2F.F16.F32` 的转换流水线。在融合算子中若对 FP16 张量连续调用多个无原生实现的超越函数，会在寄存器中产生大量冗余的窄宽格式往返转换指令；**最佳实践是在寄存器层面显式转为 `float` 完成整段标量运算链路，最后统一写回 FP16/BF16**。

### 2.2 次规格化数、特殊值与 GPU 硬件异常屏蔽模型

最小正规格化数 `FLT_MIN`（$2^{-126}$）到 $0$ 之间的距离是 `FLT_MIN` 与相邻规格化数间距（$2^{-149}$）的 $2^{23}$ 倍。次规格化数通过将指数固定为 `0` 并取消隐含前导 `1`，用步长恒为 $2^{-149}$ 的均匀网格填补该空洞；无穷大与 NaN 则占据指数全 `1` 的编码空间：

![图 5：单精度浮点格式中最小规格化数与次规格化数的编码模式示意](/assets/images/floating-point-subnormal.drawio.png)

![图 6：无穷大（Infinity）与非数字（NaN）在浮点格式中的位编码示意](/assets/images/floating-point-special-values.drawio.png)

GPU 在次规格化数与特殊值处理上与 CPU 存在三项极具工程杀伤力的差异：

1. **无浮点异常与无 `errno`**：GPU 遵循高度并发的 SIMT 执行模型，维护每线程的 IEEE-754 异常状态标志（如 `FE_INVALID`、`FE_OVERFLOW`）或触发硬件陷阱会破坏 Warp 锁步调度。因此 GPU 永久屏蔽所有浮点异常，仅返回 IEEE 默认值（`Inf`、`NaN`），且不维护 `errno`；`sNaN` 也不会触发中断，等同于 `qNaN`。
2. **FTZ/DAZ 性能与精度权衡**：次规格化数需要额外的规格化移位与指数修正逻辑。在 FP32 的部分超越函数软件实现或老架构硬件路径中，次规格化输入/输出可能触发多条额外的缩放指令（例如把输入先乘以 $2^{24}$ 规避次规格化、算完后再缩放回来）。开启 `-ftz=true`（将单精度次规格化输入视作零 DAZ、次规格化输出刷新为零 FTZ）可消除此类分支与缩放开销，但会破坏渐进下溢属性——导致在 $x \neq y$ 时出现 `x - y == 0.0f`！
3. **全局内存与共享内存 `atomicAdd` 的隐蔽不对称性**：
   - 全局内存 FP32 `atomicAdd`（由 L2 缓存 ROP/Atomic 单元执行）**永远强制 FTZ**（等价于 `add.rn.ftz.f32`），**无视 `-ftz=false`**。
   - 共享内存 FP32 `atomicAdd`（由 SM 内共享内存原子单元执行）**永远支持次规格化数**（等价于 `add.rn.f32`），**无视 `-ftz=true`**。

<div class="callout" markdown="1">
**工程警示：共享内存归约 vs 全局内存原子加的数值漂移**

当算法涉及极小数值（量级 $< 10^{-38}$，如极端概率密度或未做对数域变换的似然乘积）时，即使显式指定了 `-ftz=false`，把归约策略从 Shared Memory `atomicAdd` 改成 Global Memory `atomicAdd` 也会突然触发次规格化数归零。同样，对整数舍入应优先调用 `rintf()`（映射为单条 `F2I`/`FRND` 指令）而非 `roundf()`（映射为多条条件指令，因其“平局远离零”语义与 IEEE 默认硬件舍入不符）。
</div>

## 3. SM 微架构剖析：FP32 FMA 管线 vs 特殊函数单元（SFU / MUFU）

理解标准数学函数（如 `expf`）与内建函数（如 `__expf`）之间 $5\times\text{–}10\times$ 性能鸿沟的唯一途径，是打开 NVIDIA SM 的内部执行单元布局。

以现代数据中心 GPU（Hopper H100 / Ada / Blackwell 等架构）的单个 SM 为例，每个 SM 被物理划分为 **4 个独立子分区（Sub-Partition / Processing Block）**。每个子分区包含 1 个 Warp 调度器、若干 FP32/INT32 ALU 管线、1 个 Tensor Core，以及 **4 条特殊函数单元（SFU，对应 SASS 指令前缀 `MUFU`）管线**：

```text
                    单个 SM 内部执行管线吞吐对比（以 Hopper H100 SM 为例）
+========================================================================================+
|                           Streaming Multiprocessor (SM)                                |
|                                                                                        |
|  +-----------------------+  +-----------------------+  +-----------------------+  ...  |
|  |   Sub-Partition #0    |  |   Sub-Partition #1    |  |   Sub-Partition #2    |  (#3) |
|  |  [ Warp Scheduler 0 ] |  |  [ Warp Scheduler 1 ] |  |  [ Warp Scheduler 2 ] |       |
|  |  [ Register File 64KB]|  |  [ Register File 64KB]|  |  [ Register File 64KB]|       |
|  |                       |  |                       |  |                       |       |
|  |  FP32 CUDA Cores (32) |  |  FP32 CUDA Cores (32) |  |  FP32 CUDA Cores (32) |       |
|  |  -> 32 FFMA / cycle   |  |  -> 32 FFMA / cycle   |  |  -> 32 FFMA / cycle   |       |
|  |  (1 Warp = 1 cycle)   |  |  (1 Warp = 1 cycle)   |  |  (1 Warp = 1 cycle)   |       |
|  |                       |  |                       |  |                       |       |
|  |  SFU / MUFU Units (4) |  |  SFU / MUFU Units (4) |  |  SFU / MUFU Units (4) |       |
|  |  -> 4 MUFU / cycle    |  |  -> 4 MUFU / cycle    |  |  -> 4 MUFU / cycle    |       |
|  |  (1 Warp = 8 cycles!) |  |  (1 Warp = 8 cycles!) |  |  (1 Warp = 8 cycles!) |       |
|  |                       |  |                       |  |                       |       |
|  |  Tensor Core (1)      |  |  Tensor Core (1)      |  |  Tensor Core (1)      |       |
|  |  -> 1024 FP16 FLOP/c  |  |  -> 1024 FP16 FLOP/c  |  |  -> 1024 FP16 FLOP/c  |       |
|  +-----------------------+  +-----------------------+  +-----------------------+       |
+========================================================================================+
  全 SM 峰值吞吐汇总：
  - FP32 FMA    : 4 x 32   =  128 ops/cycle/SM  (256 FP32 FLOPs/cycle/SM)
  - SFU (MUFU)  : 4 x 4    =   16 ops/cycle/SM  <-- 仅为 FP32 FMA 的 1/8！(Volta/A100 为 1/4)
  - Tensor Core : 4 x 1024 = 4096 FP16 FLOPs/cycle/SM  <-- 为 SFU 发射率的 256 倍！
```

### 3.1 硬件 SFU（`MUFU`）到底算什么？

SFU 并非通用的超越函数协处理器，它只通过硬件查找表（LUT）+ 分段二次多项式插值原生支持极少数基元单精度指令（SASS `MUFU.*`）：

| SASS 指令 | 硬件计算功能 | 硬件近似精度 | 对应 CUDA 内建函数 / PTX |
| :--- | :--- | :--- | :--- |
| `MUFU.EX2` | $2^x$ | $\le 2$ ULP（约 22–23 位有效位） | `ex2.approx.f32` / `__expf` 底层 |
| `MUFU.LG2` | $\log_2(x)$ | $\sim 2^{-22}$ 绝对误差 / $2$ ULP | `__log2f(x)` / `lg2.approx.f32` |
| `MUFU.RCP` | $1/x$ | $\le 1$ ULP（配合修正） | `__fdividef` 底层 / `rcp.approx.f32` |
| `MUFU.RSQ` | $1/\sqrt{x}$ | 近似反平方根 | `rsqrt.approx.f32`（`__frsqrt_rn` 为 IEEE 精化版） |
| `MUFU.SIN` / `MUFU.COS` | $\sin(x)$ / $\cos(x)$ | $x \in [-\pi, \pi]$ 时 $2^{-21.41}$ 绝对误差 | `__sinf(x)` / `__cosf(x)`（需先做范围归约 `MUFU.RRO` 或软件归约） |
| `MUFU.TANH`（SM 7.5+） | $\tanh(x)$ | 相对误差 $\le 2^{-11}$ | `__tanhf(x)` / `tanh.approx.f32` |

关键微架构洞察有两点：

1. **Warp 排空周期差距**：在一个 Sub-Partition 内，32 线程的 Warp 执行一条 `FFMA` 只需 $32/32 = 1$ 个周期即可排空（在 Volta/A100 架构上为 $32/16 = 2$ 周期）；而执行一条 `MUFU.EX2` 指令需要 $32/4 = 8$ 个发射周期！如果连续密集发射 `MUFU` 指令，Warp 调度器会迅速被 `stall_math_pipe_throttle` 阻塞。
2. **标准数学库为何慢得多**：标准 CUDA Math API（如 `expf(x)`、`sinf(x)`、`logf(x)`）必须保证全定义域内 $\le 1\text{–}2$ ULP 的高精度，且正确处理次规格化数、溢出边界与极大参数范围归约（例如 `sinf(1e9f)` 需要高精度 Cody-Waite 或 Payne-Hanek 模 $2\pi$ 归约）。因此它们通常**无法直接由单条 `MUFU` 完成**，而是编译为 $15\text{–}40$ 条 `FFMA`/`FMUL`/`IADD3`/位操作多项式逼近指令，同时占用大量寄存器（推高 Register Pressure，可能压低 SM Occupancy）。

### 3.2 工业级实战：为何 FlashAttention / Softmax 必须用 `exp2` 替代 `expf`？

在 Transformer 自注意力机制中，Safe Softmax 对每个注意力分数 $S_{ij}$ 执行：

$$P_{ij} = \exp\big(\alpha \cdot S_{ij} - m_i\big), \qquad \alpha = \frac{1}{\sqrt{d_k}}$$

如果直接在内核中调用标准 `expf(alpha * s - m)`：
- **瓶颈 1**：`expf` 编译为约 20 条高精度指令序列，耗尽 FP32 与寄存器资源。
- **瓶颈 2**：即便改为 `__expf(alpha * s - m)`，编译器底层会拆成两条指令：先执行 `FMUL t, x, log2(e)`，再执行 `MUFU.EX2 r, t`。

FlashAttention-2/3 的核心数值变换是利用恒等式 $e^x = 2^{x \cdot \log_2 e}$，将常量因子 $\log_2 e \approx 1.4426950408889634\text{f}$ **提前吸收到缩放系数 $\alpha$ 与行最大值 $m_i$ 中**：

$$
\alpha_{\log_2} = \frac{\log_2 e}{\sqrt{d_k}}, \qquad
m_{i,\log_2} = \max_j (\alpha_{\log_2} S_{ij}), \qquad
P_{ij} = 2^{\,\alpha_{\log_2} S_{ij} - m_{i,\log_2}}
$$

这样在 $O(N^2)$ 的最内层 Softmax 循环中：
1. `FFMA` 一条指令同时完成缩放与减最大值：`t = fmaf(s, alpha_log2, -m_log2)`；
2. 直接送入单条硬件 SFU 指令 `exp2f`（在 `-use_fast_math` 下或通过内联 PTX `ex2.approx.ftz.f32` 直接发射为 `MUFU.EX2`），彻底消除了标准 `expf` 的软件多项式，也省去了每元素一次乘以 $\log_2 e$ 的 `FMUL`！

```cpp
// FlashAttention 风格：将 log2(e) 折叠进 scale，内层直达单条 MUFU.EX2
__device__ __forceinline__ float fast_exp2_ftz(float x) {
    float res;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(x));
    return res;
}

// 内层循环（m_scaled 已按 scale * M_LOG2E 缩放）：
// 仅需 1 条 FFMA + 1 条 MUFU.EX2，且完全不依赖全局 --use_fast_math！
float p = fast_exp2_ftz(fmaf(score, scale_log2e, -m_scaled));
```

<div class="callout" markdown="1">
**性能与精度双赢法则：显式 PTX / 内建函数 + 保留全局默认精度**

在高性能 AI 内核（FlashAttention、Fused Softmax、LayerNorm/RMSNorm）中，通过上例所示的局部显式 `ex2.approx.ftz.f32` 或 `__expf` / `rsqrtf`（配合 1 步牛顿迭代或直接用于归一化）即可拿满 SFU 硬件峰值吞吐，同时整个工程**绝不需要**开启全局 `--use_fast_math`，从而确保 Loss 计算、AdamW 权重更新、梯度裁剪与几何坐标运算依然保持严格的 IEEE-754 精度。
</div>

## 4. FMA 收缩、结合律破坏与 ULP 误差传播数学分析

### 4.1 FMA 为何消除相消误差，又为何破坏代码对称性？

标准单精度乘法 `rn(a * b)` 会把 $24\text{ bit} \times 24\text{ bit} = 48\text{ bit}$ 的精确乘积截断舍入回 $24\text{ bit}$；而单条 `FFMA` 指令（`fmaf(a, b, c)`）在硬件内部保留完整的 $48\text{ bit}$ 乘积与 $c$ 对齐相加，**全过程仅执行最后一次 IEEE-754 舍入**。

回到官方指南第 5.6.1.5 节的二进制示例，将其展开到具体比特位：

- $A = 1 + 2^{-23}$，则精确平方为：
  $$A^2 = (1 + 2^{-23})^2 = 1 + 2^{-22} + 2^{-46}$$
- $B = -(1 + 2^{-22})$。
- **独立乘加（两次舍入）**：$A^2$ 的最低项 $2^{-46}$ 落在第 23 位尾数之外，首先被 `rn(A * A)` 舍弃为 $1 + 2^{-22}$；随后加上 $B$，高位完全抵消，结果为 $0$（相对误差 $100\%$）。
- **融合乘加（一次舍入）**：内部 $48\text{ bit}$ 乘积完整保留了 $2^{-46}$，与 $B = -(1 + 2^{-22})$ 相消后，恰好剩下精确无误差的 $2^{-46}$！

然而，正是由于 `nvcc` **默认开启 `-fmad=true`**，编译器会自由地将 `a * d - b * c` 收缩为两条不对称指令：先算 `t = FMUL(b, c)`（舍入一次），再算 `FFMA(a, d, -t)`（`a * d` 未舍入，而 `t` 已舍入）。当 $a=b=c=d$ 时，原本数学上恒为 $0$ 的表达式可能算出非零残差（详见练习 3 完整推导）！若算法依赖严格对称性或需要复现无 FMA 的 CPU 结果，必须使用：
- 局部屏障：`__fmul_rn(a, d)` 与 `__fsub_rn(...)`（官方明确保证编译器**绝不**将 `__fmul_*` 与 `__fadd_*`/`__fsub_*` 合并为 `FFMA`）；
- 或编译期关闭：`-fmad=false`。

### 4.2 什么是 ULP？为何 `__expf(x)` 的误差随 $|x|$ 线性扩张？

依据 Jean-Michel Muller 的标准定义，对于任意非零有限实数 $x \in [2^e, 2^{e+1})$，在 $p$ 位有效精度的浮点系统中（FP32 为 $p=24$，FP64 为 $p=53$），末位单元（Unit in the Last Place）定义为：

$$\mathrm{ulp}(x) = 2^{\max(e,\, e_{\min}) - (p - 1)}$$

因此，任意规格化数 $x$ 的 $1\text{ ULP}$ 对应的相对误差满足严格区间：

$$\frac{1}{2} \cdot 2^{-(p-1)} < \frac{\mathrm{ulp}(x)}{\lvert x \rvert} \le 2^{-(p-1)}$$

对于 FP32（$2^{-23} \approx 1.19 \times 10^{-7}$），当 $x$ 刚过 2 的幂次（如 $1.0$）时，$1\text{ ULP}$ 对应相对误差 $2^{-23}$；当 $x$ 紧贴下一个 2 的幂次下方（如 $2.0 - 2^{-23}$）时，$1\text{ ULP}$ 仅对应约 $2^{-24}$ 的相对误差。

由此立刻可以理解表 5.6.9.2 中一条令人困惑的公式——为何标准 `expf(x)` 全域仅 $2\text{ ULP}$，而 `__expf(x)` 的误差上界却是 $2 + \lfloor \lvert 1.173 \cdot x \rvert \rfloor$ ULP？

因为 `__expf(x)` 计算 $e^x = 2^{x \log_2 e}$ 时，把实数常数 $\log_2 e$ 截断为 32 位浮点数并与 $x$ 相乘（`y = x * log2e`），在指数位上引入了与 $\lvert x \rvert$ 成正比的输入误差 $\Delta y \propto \lvert x \rvert \cdot 2^{-23}$。而指数函数 $2^y$ 的条件数（Condition Number）为：

$$\kappa_{\exp_2}(y) = \left\lvert \frac{y \cdot (2^y)'}{2^y} \right\rvert = (\ln 2) \lvert y \rvert = \lvert x \rvert$$

输入端的微小相对误差会被条件数 $\lvert x \rvert$ 直接放大！标准 `expf(x)` 通过 Cody-Waite 双精度拆分（将 $\ln 2$ 拆分为高位精确部分与低位残差部分 `LN2_HI + LN2_LO`）消除了指数缩放引入的线性误差；而 `__expf(x)` 为追求 2 条指令的极限速度省略了该步骤，导致输出 ULP 误差随 $\lvert x \rvert$ 线性增长。

### 4.3 `--use_fast_math` 的翻译单元“爆炸半径”与工程选型决策表

向 `nvcc` 传入 `--use_fast_math` 并非单纯“加速数学运算”，而是一个**作用于整个编译单元（Translation Unit）的复合元标志**，它同时隐式触发：

1. `-ftz=true`：单精度次规格化数全部刷新为零；
2. `-prec-div=false`：所有单精度 `/` 替换为 `__fdividef`（$2\text{ ULP}$，且当 $\lvert y \rvert > 2^{126}$ 时可能提前返回 `0` 而非正确商）；
3. `-prec-sqrt=false`：单精度 `sqrtf` 精度从 $0\text{ ULP}$ 放宽至 $1\text{ ULP}$；
4. `-fmad=true`：强制启用 FMA 收缩；
5. **静默函数替换**：将该 `.cu` 文件中所有直接调用或通过模板实例化（包括 `<cuda/std/cmath>`、Thrust、CUB 与第三方头文件！）的 12 个单精度函数（`sinf`、`cosf`、`tanf`、`sincosf`、`logf`、`log2f`、`log10f`、`expf`、`exp10f`、`powf`、`tanhf`、`fdividef`）全部替换为 `__*` 内建版本。

更隐蔽的陷阱在于：**对于极大输入参数的三角函数（如 `sinf(10000.0f)`），`__sinf` 不做高精度范围归约，误差会恶化到数量级完全失真**；对于 `powf(x, y)` 替换成的 `__powf(x, y)`，由于直接展开为 `exp2f(y * __log2f(x))`，当底数 $x < 0$ 且指数 $y$ 为整数时（如 `powf(-2.0f, 3.0f)`），`__log2f(-2.0f)` 会直接产出 `NaN` 而非 `-8.0f`！

下表给出生产级 CUDA 开发中三类数学实现路径的完整权衡决策矩阵：

| 维度 | 标准 Math API / `cuda::std`（默认编译） | 局部显式 Intrinsics（`__expf` / `ex2.approx` 等） | 全局开启 `--use_fast_math` |
| :--- | :--- | :--- | :--- |
| **指令数与寄存器压力** | 高（15–40 条指令，多项式+边界分支） | 极低（1–3 条指令，直达 `MUFU` SFU） | 极低（全局强制降级） |
| **FP32 精度保证** | 基本运算 0 ULP；超越函数 1–4 ULP | 随函数而异（如 `__expf` 为 $2 + \lfloor \lvert 1.173x \rvert \rfloor$ ULP） | 同左，但静默波及所有内联模板库 |
| **边界与特殊值安全性** | 完整支持次规格化数、负数整数次幂、大角度三角归约 | 开发者仅在已证明安全的局部区间调用（如 $x \le 0$ 的 Softmax） | 极高风险：`powf(-2.f, 3.f) -> NaN`、大角度 `__sinf` 失真、FTZ 截断 |
| **受 `-prec-div`/`-fmad` 影响** | 是 | **否**（仅受 `-ftz=true` 影响） | 全部强制开启最激进选项 |
| **工程推荐场景** | 科学计算、金融定价、优化器状态、几何谓词、默认基线 | **生产首选**：FlashAttention、Softmax、GELU/SiLU、激活与归一化热路径 | 仅限对精度完全不敏感的图形渲染或快速原型压测，**严禁用于通用基础库** |

<div class="callout" markdown="1">
**可复现性（Determinism）检查清单**

当遇到 CPU 与 GPU 结果不一致、或同一内核两次运行结果在最后几位波动时，按以下 4 步逐级定位（对应第 5.6.1.8 节）：
1. **检查原子加**：全局 `atomicAdd` 调度顺序非确定性，导致浮点加法结合顺序逐次变化；如需按位确定性，改用确定性两阶段分段规约（Tree Reduction）。
2. **对齐 FMA 语义**：CPU 若未开启 `-mfma`/`-mavx2` 而 GPU 默认 `-fmad=true`，两者必然存在 1 ULP 级偏差；排查时临时对 `nvcc` 加 `-fmad=false` 比对。
3. **核查编译选项与库版本**：确认是否混用了 `--use_fast_math`、`-ftz=true` 或不同版本的 `libm`（主机与设备超越函数独立实现，1–2 ULP 差异属正常预期）。
4. **验证越界整型转换**：检查是否存在将 `NaN`/`Inf` 或超范围浮点数直接强转为 `int` 的未定义行为（先用 `fminf`/`fmaxf` 钳位再转换）。
</div>

## 5. 深度推导与自测思考题

{% details 思考题 1：FlashAttention Softmax 中 `expf` 与 `MUFU.EX2` 的 SM 流水线吞吐配比推导 %}
**题目**：以 NVIDIA H100 SXM（Hopper 架构）单个 SM 为例，其核心硬件每周期吞吐参数如下：
- 4 个第四代 Tensor Core：FP16 稠密矩阵乘合计峰值 $4096\text{ FLOPs/cycle/SM}$；
- 128 个 FP32 CUDA Core：合计 $128\text{ FFMA/cycle/SM}$；
- 16 个 SFU（`MUFU`）通道（4 个子分区 $\times$ 4 通道）：合计 $16\text{ MUFU/cycle/SM}$。

考虑 FlashAttention 中处理一个 $B_r \times B_c = 128 \times 128$ 的注意力分块，头维度为 $d$：
1. 当 $d = 128$ 时，计算该分块内两次 GEMM（$S = QK^T$ 与 $O \mathrel{+}= PV$）在 Tensor Core 上消耗的理论最小周期数 $C_{\text{TC}}$。
2. 计算该分块 Softmax 阶段（$128 \times 128 = 16384$ 个元素）分别采用以下两种方案时的理论周期下界：
   - **方案 A**：将 $\log_2 e$ 吸收进缩放因子，内层每个元素仅执行 1 条 `MUFU.EX2`（`ex2.approx.ftz.f32`）；
   - **方案 B**：直接调用标准库 `expf(x)`（设其编译为约 20 条 FP32 算术/控制指令，不含额外分支发散）。
3. 若头维度缩小至 $d = 64$，比较方案 A 下 $C_{\text{TC}}$ 与 $C_{\text{SFU}}$ 的比值，并说明为何 FlashAttention-3 在 H100 上必须采用 Warp Specialization 将 Tensor Core（WGMMA）与 SFU（Softmax）异步重叠执行。

**解答**：

1. **Tensor Core 理论周期数（$d = 128$）**：
   - 单次 $128 \times 128 \times 128$ 矩阵乘的计算量为 $2 \times 128 \times 128 \times 128 = 4{,}194{,}304\text{ FLOPs}$。
   - 两次 GEMM 合计 $8{,}388{,}608\text{ FLOPs}$，在 $4096\text{ FLOPs/cycle/SM}$ 峰值下所需周期数为：
     $$C_{\text{TC}}(d=128) = \frac{8{,}388{,}608}{4096} = 2048\text{ cycles}$$

2. **Softmax 指数运算理论周期下界（$16{,}384$ 个元素）**：
   - **方案 A（单条 `MUFU.EX2`）**：
     $$C_{\text{SFU}} = \frac{16{,}384\text{ ops}}{16\text{ MUFU/cycle}} = 1024\text{ cycles}$$
     即便已优化至单条硬件指令，仅 `MUFU.EX2` 一项就消耗了 Tensor Core 全部 GEMM 时间的 **$50\%$**（$1024 / 2048$）！
   - **方案 B（标准库 `expf(x)`，约 20 条 FP32 指令）**：
     $$C_{\text{expf}} \approx \frac{16{,}384 \times 20\text{ ops}}{128\text{ FP32/cycle}} = 2560\text{ cycles}$$
     这甚至还忽略了指令依赖延迟、寄存器溢出（Register Spill）以及归约与 `FFMA` 缩放开销。可见，仅凭一个标准 `expf(x)` 调用，Softmax 耗时就已**彻底超过两次 Tensor Core GEMM 的总耗时（$2560 > 2048$）**，把整颗 H100 的 Tensor Core 利用率硬生生压到 $45\%$ 以下！

3. **$d = 64$ 时的瓶颈反转与异步重叠必要性**：
   - 当 $d = 64$ 时，GEMM 算量减半，$C_{\text{TC}}(d=64) = 1024\text{ cycles}$；而 Softmax 元素数仍为 $B_r \times B_c = 16{,}384$，$C_{\text{SFU}} = 1024\text{ cycles}$ 保持不变！
   - 此时 $C_{\text{SFU}} : C_{\text{TC}} = 1 : 1$。如果同一个 Warp Group 顺序执行“GEMM $\to$ Softmax $\to$ GEMM”，总周期将达到 $1024 + 1024 = 2048$ 周期，Tensor Core 利用率上限直接腰斩至 **$50\%$**。
   - 因此，FlashAttention-3 引入 **Warp Group Ping-Pong 调度**：当 Warp Group 0 占用 Tensor Core 管线执行 WGMMA 时，Warp Group 1 同时占用 SFU 管线执行 `MUFU.EX2` Softmax，随后通过异步屏障互换角色，将总耗时从 $C_{\text{TC}} + C_{\text{SFU}}$ 压缩至 $\max(C_{\text{TC}}, C_{\text{SFU}})$，从而在硬件物理极限上实现接近 $100\%$ 的双管线重叠。
{% enddetails %}

{% details 思考题 2：推导 `__expf(x)` 的线性 ULP 误差公式，并评估其在 Safe Softmax 中的安全性 %}
**题目**：官方表 5.6.9.2 指出，单精度内建函数 `__expf(x)` 的最大 ULP 误差为 $2 + \lfloor \lvert 1.173 \cdot x \rvert \rfloor$。
1. 请从 `__expf(x)` 的硬件执行序列 `y = x * log2e_f32`（`FMUL.RN`）与 `z = MUFU.EX2(y)`（误差 $\le 2\text{ ULP}$）出发，定量推导为何输出 ULP 误差包含一项正比于 $\lvert x \rvert$ 的线性项（系数约 $1.17\text{–}1.22$）。
2. 分别计算 $x = -0.5$、$x = -20$ 与 $x = +80$ 时 `__expf(x)` 的最大 ULP 误差及对应最大相对误差。
3. 结合以上数值，严格论证为何在 Safe Softmax（$x_i = s_i - \max_j s_j \le 0$）中使用 `__expf` 对最终归一化概率几乎无精度损伤，而在未平移指数或科学计算大参数 $e^{80}$ 场景下开启 `--use_fast_math` 则极其危险。

**解答**：

1. **误差传播定量推导**：
   - 单精度常数 `log2e_f32`（十六进制 `0x3fb8aa3b`）精确值为 $\hat{c} = \frac{12102203}{2^{23}} \approx 1.44269502163$，与真值 $\log_2 e \approx 1.44269504089$ 之间的截断误差为：
     $$\lvert \hat{c} - \log_2 e \rvert \approx 1.926 \times 10^{-8} \approx 0.1616 \cdot 2^{-23}$$
   - 计算 $y = \mathrm{rn}(x \cdot \hat{c})$ 引入两部分误差：常数误差与单次乘法向最近值舍入误差（$\le \frac{1}{2}\mathrm{ulp}(y)$）。由于对任意规格化数均有 $\mathrm{ulp}(y) \le \lvert y \rvert \cdot 2^{-23} = \lvert x \rvert (\log_2 e) \cdot 2^{-23}$，因此总输入偏差上界为：
     $$\lvert \Delta y \rvert \le \frac{1}{2} \lvert x \rvert (\log_2 e) \cdot 2^{-23} + \lvert x \rvert \cdot 0.1616 \cdot 2^{-23}$$
   - 输入误差 $\Delta y$ 经过 $z = 2^y$ 后的相对输出误差为 $\frac{\lvert 2^{y + \Delta y} - 2^y \rvert}{2^y} \approx (\ln 2) \lvert \Delta y \rvert$。
   - 将该相对误差换算为输出 $z$ 的 ULP 数量。最坏情形发生在 $z$ 紧贴 2 的整数次幂下方（此时 $\frac{z}{\mathrm{ulp}(z)} \to 2^{24} = 2 \cdot 2^{23}$）：
     $$\Delta_{\text{ULP}}^{\text{prop}}(z) = \frac{(\ln 2) \lvert \Delta y \rvert \cdot z}{\mathrm{ulp}(z)} \le 2 (\ln 2) \left(\frac{1}{2} \log_2 e + 0.1616\right) \lvert x \rvert$$
   - 注意 $(\ln 2)(\log_2 e) = 1$，代入 $2 \ln 2 \approx 1.3863$：
     $$\Delta_{\text{ULP}}^{\text{prop}}(z) \le \big(1.0 + 1.3863 \times 0.1616\big) \lvert x \rvert \approx 1.224 \lvert x \rvert$$
     （由于 $y$ 紧贴上边界与 $z$ 紧贴下边界无法同时取到极端最坏值，经全面测试紧缩后的实际经验斜率系数为 $1.173$。）
   - 再叠加硬件 `MUFU.EX2` 本身最高 $2\text{ ULP}$ 的查表插值误差，即得到官方手册给出的误差上界 $2 + \lfloor \lvert 1.173 \cdot x \rvert \rfloor$ ULP。

2. **三组典型输入点的误差代入**（取 $1\text{ ULP} \le 2^{-23} \approx 1.192 \times 10^{-7}$ 相对误差）：
   - $x = -0.5$：$2 + \lfloor 0.5865 \rfloor = 2\text{ ULP}$，相对误差 $\le 2.38 \times 10^{-7}$（与标准 `expf` 完全同级）。
   - $x = -20$：$2 + \lfloor 23.46 \rfloor = 25\text{ ULP}$，相对误差 $\le 2.98 \times 10^{-6}$。
   - $x = +80$：$2 + \lfloor 93.84 \rfloor = 95\text{ ULP}$，相对误差 $\le 1.13 \times 10^{-5}$（损失近 7 位尾数有效精度！）。

3. **Safe Softmax 安全性 vs 大参数危险性**：
   - 在 Safe Softmax 中，最大值对应的项满足 $x_{\max} = 0$（$e^0 = 1$，误差 $\le 2\text{ ULP}$），所有决定概率分布主体的较大项集中在 $x_i \in [-5, 0]$，误差仅 $2\text{–}7\text{ ULP}$（约 $10^{-6}$ 量级，远小于 FP16/BF16 自身的 $10^{-3}\text{–}10^{-2}$ 量化噪声）。
   - 对于尾部极小项（如 $x_i = -20$），虽然其自身相对误差放大到 $25\text{ ULP} \approx 3 \times 10^{-6}$，但其绝对值仅为 $e^{-20} \approx 2.06 \times 10^{-9}$，绝对误差仅 $\sim 6 \times 10^{-15}$，在累加至分母 $\sum e^{x_j} \ge 1$ 时早已彻底低于 FP32 尾数第 23 位（$2^{-23} \approx 1.2 \times 10^{-7}$），对归一化结果影响严格为零。
   - 反之，若在物理/金融 PDE 求解或未平移的对数似然计算中出现 $x = +80$，大数值项主导总和，全局开启 `--use_fast_math` 会直接把有效精度从 7 位十进制数拉低至 5 位，引发迭代求解器发散或梯度异常。
{% enddetails %}

{% details 思考题 3：FMA 收缩引发的行列式对称性破缺与 Kahan 精确 FMA 算法验证 %}
**题目**：考虑计算 $2 \times 2$ 矩阵的行列式 $\det = a \cdot d - b \cdot c$，在单精度 `float` 下取退化对称输入：
$$a = b = c = d = 1 + 2^{-12}$$
1. 证明 $a$ 可在 FP32 中精确表示，并写出精确数学乘积 $a \cdot d$ 的二进制展开式。
2. 分别计算以下两种编译配置下 `float det = a * d - b * c;` 的精确单精度返回值：
   - **配置 1（`-fmad=false`）**：`rn(rn(a * d) - rn(b * c))`；
   - **配置 2（`nvcc` 默认 `-fmad=true`）**：编译器先算 `t = rn(b * c)`，再收缩为 `fmaf(a, d, -t)`。
3. 给出两种消除该非对称残差的工程方案：（a）利用 CUDA 基本内建函数阻止 FMA 合并；（b）利用 Kahan 补偿算法（仅需 2 次 `fmaf`）在保留硬件高速 `FFMA` 的同时获得 $\le 1.5\text{ ULP}$ 且严格对称的行列式计算。

**解答**：

1. **精确二进制展开**：
   - 单精度 `float` 有 23 位显式尾数（最低位权值为 $2^{-23}$），因为 $-12 \ge -23$，故 $a = 1 + 2^{-12} = 1.\underbrace{00000000000}_{11}1\underbrace{00000000000}_{11}_2$ 可在 FP32 中无误差表示。
   - 其精确平方为：
     $$a \cdot d = (1 + 2^{-12})^2 = 1 + 2^{-11} + 2^{-24}$$

2. **两种编译配置下的数值分歧**：
   - 先求单次乘法舍入值 $\mathrm{rn}(a \cdot d)$：在区间 $[1, 2)$ 内，$\mathrm{ulp} = 2^{-23}$。$1 + 2^{-11}$ 是精确可表示的 FP32 数，且其第 23 位尾数（LSB）为 `0`（偶数）；下一个可表示数是 $1 + 2^{-11} + 2^{-23}$（LSB 为 `1`，奇数）。
   - 精确乘积 $1 + 2^{-11} + 2^{-24}$ 恰好位于两者正中点。依据 IEEE-754 **向最近值舍入、平局向偶数舍入（rn）**规则，必须向偶数 LSB 舍入：
     $$\mathrm{rn}(a \cdot d) = \mathrm{rn}(b \cdot c) = 1 + 2^{-11}$$
   - **配置 1（`-fmad=false`）**：
     $$\det_{\text{no-fma}} = \mathrm{rn}\big((1 + 2^{-11}) - (1 + 2^{-11})\big) = 0.0\text{f}$$
   - **配置 2（默认 `-fmad=true`）**：
     先算 $t = \mathrm{rn}(b \cdot c) = 1 + 2^{-11}$，再以单次舍入执行 `fmaf(a, d, -t)`：
     $$\det_{\text{fmad}} = \mathrm{rn}\Big((1 + 2^{-11} + 2^{-24}) - (1 + 2^{-11})\Big) = \mathrm{rn}(+2^{-24}) = +2^{-24} \approx +5.96 \times 10^{-8} \neq 0$$
     **致命后果**：一个数学上恒为零的退化行列式，在默认 `nvcc` 编译下不仅算出非零正数，而且一旦把代码顺序写成 `-(b * c - a * d)` 还会翻转为负数 $-2^{-24}$，彻底破坏几何方向谓词与叉积反对称性！

3. **两种工程修复方案**：
   - **方案（a）：显式内建函数阻断 FMA 收缩**（当仅需与无 FMA CPU 按位对齐或保证退化对称归零时）：
     ```cpp
     float det = __fsub_rn(__fmul_rn(a, d), __fmul_rn(b, c)); // 编译器绝不合并为 FFMA
     ```
   - **方案（b）：Kahan 精确 FMA 行列式算法**（同时保留高精度、抗相消误差与退化零值）：
     ```cpp
     __device__ __forceinline__ float kahan_det2x2(float a, float b, float c, float d) {
         float w = b * c;            // w = rn(b * c)
         float e = fmaf(-b, c, w);   // e = w - b*c，精确捕获 b*c 的舍入误差！
         float f = fmaf(a, d, -w);   // f = rn(a*d - w)
         return f + e;               // (a*d - w) + (w - b*c) = a*d - b*c
     }
     ```
     代入本题验证：$w = 1 + 2^{-11}$，$e = (1 + 2^{-11}) - (1 + 2^{-11} + 2^{-24}) = -2^{-24}$，$f = (1 + 2^{-11} + 2^{-24}) - (1 + 2^{-11}) = +2^{-24}$，最终返回 $f + e = (+2^{-24}) + (-2^{-24}) = 0.0\text{f}$。在非退化输入下，该算法还可将全局相对误差严格压缩至 $1.5\text{ ULP}$ 以内。
{% enddetails %}
