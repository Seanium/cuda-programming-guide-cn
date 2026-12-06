本节系统阐述 CUDA 中的浮点计算规范与数学函数体系，涵盖 IEEE-754 二进制浮点表示、规格化与次规格化数、特殊值、浮点非结合性、融合乘加（FMA）、舍入模式、CUDA 浮点数据类型、IEEE-754 与 C/C++ 合规性差异、各类数学库函数及设备端内建函数（Intrinsics）的 ULP 误差上界，以及 `--use_fast_math` 等编译器选项的具体影响。

## 5.6.1. 浮点计算简介

自 1985 年 IEEE-754 二进制浮点算术标准被广泛采纳以来，几乎所有主流计算系统（包括 NVIDIA 的 CUDA 架构）都实现了该标准。IEEE-754 标准明确规定了浮点算术结果的近似方式。

为了在满足所需精度的前提下获得准确结果并实现最高性能，必须综合考量浮点行为的诸多细节。在由不同类型硬件协同执行运算的异构计算环境中，这一点尤为关键。

以下各小节回顾浮点计算的基本属性，并重点讨论融合乘加（Fused Multiply-Add，FMA）运算与点积（Dot Product）示例，借此阐明不同实现选择如何影响计算精度。

### 5.6.1.1. 浮点格式

浮点数的表示格式与功能行为均由 IEEE-754 标准定义。

该标准规定，二进制浮点数据必须由以下三个字段编码构成：

- **符号位（Sign）**：占用 1 位，用于指示数值的正负。
- **指数位（Exponent）**：编码以 2 为底、叠加了数值偏置（Bias）的指数。
- **有效数位（Significand）**（亦称*尾数（Mantissa）*或*小数部分（Fraction）*）：编码数值的小数部分。

![图 1：IEEE-754 浮点编码的三大基本字段——符号位、指数位与有效数位](/assets/images/floating-point-encoding.drawio.png)

最新版的 IEEE-754 标准定义了以下几种二进制格式的编码与属性：

- **16 位**：又称半精度（Half-Precision），对应 CUDA 中的 `__half` 数据类型。
- **32 位**：又称单精度（Single-Precision），对应 C、C++ 和 CUDA 中的 `float` 数据类型。
- **64 位**：又称双精度（Double-Precision），对应 C、C++ 和 CUDA 中的 `double` 数据类型。
- **128 位**：又称四精度（Quad-Precision），对应 CUDA 中的 `__float128` 或 `_Float128` 数据类型。

上述各类型的位宽分配如下图所示：

![图 2：IEEE-754 半精度、单精度、双精度与四精度浮点编码的位宽分布](/assets/images/floating-point-ieee.drawio.png)

对于**规格化数（Normal Values）**，浮点编码对应的数学值按如下公式计算：

$$(-1)^{\mathrm{sign}} \times 1.\mathrm{mantissa} \times 2^{\mathrm{exponent} - \mathrm{bias}}$$

对于**次规格化数（Subnormal Values）**，计算公式调整为：

$$(-1)^{\mathrm{sign}} \times 0.\mathrm{mantissa} \times 2^{1 - \mathrm{bias}}$$

单精度和双精度的指数偏置（Bias）分别为 $127$ 和 $1023$。规格化数的小数部分隐含了前导整数位 $1.$。例如，数值 $-192 = (-1)^1 \times 2^7 \times 1.5$ 被编码为负号、指数 $7$ 以及小数部分 $0.5$。因此，指数 $7$ 在 `float` 中由位串 `7 + 127 = 134 = 10000110` 表示，在 `double` 中由位串 `7 + 1023 = 1030 = 10000000110` 表示；尾数 $0.5 = 2^{-1}$ 则由最高有效位为 `1`、其余位为 `0` 的二进制串表示。$-192$ 在单精度和双精度下的二进制编码如下图所示：

![图 3：数值 -192 在单精度（float）与双精度（double）下的二进制浮点表示](/assets/images/floating-point-192.drawio.png)

由于小数域位数有限，并非所有实数都能被精确表示。例如，分数 $2 / 3$ 的二进制数学表示为 `0.10101010...`，二进制小数点后有无穷多位。因此，$2 / 3$ 必须先经过舍入（Rounding），才能在有限精度的浮点格式中表示。IEEE-754 标准规定了舍入规则与舍入模式，其中最常用的是*向最近值舍入、平局向偶数舍入（Round-to-Nearest-Ties-to-Even）*，常简称为向最近值舍入（Round-to-Nearest）。

### 5.6.1.2. 规格化数与次规格化数

任何指数域既非全 `0` 也非全 `1` 的浮点值都称为*规格化数（Normal）*。

浮点数分布的一个重要特性在于：最小可表示正规格化数 `FLT_MIN` 与零之间存在一个显著的间隙，该间隙远大于 `FLT_MIN` 与次小规格化数之间的步长。

为了解决这一问题，IEEE-754 引入了浮点*次规格化数（Subnormal Numbers）*，亦称*非规格化数（Denormals）*。次规格化数的编码特征是指数域全为 `0` 且有效数域至少有一位为 `1`。次规格化数是 IEEE-754 浮点标准的强制组成部分。

次规格化数允许数值在趋近于零时实现渐进式精度损失（渐进下溢，Gradual Underflow），而不是突然截断归零。然而，处理次规格化数的计算开销更高。因此，对严格精度要求不高的应用可以选择禁用次规格化数以换取性能提升。`nvcc` 编译器允许通过设置 `-ftz=true` 选项（Flush-to-Zero，刷新为零）来禁用次规格化数；该选项同样包含在 `--use_fast_math` 中。

下图给出了单精度下最小规格化数与次规格化数位编码的简化示意图（其中 `X` 表示该位可为 `0` 或 `1`）：

![图 4：单精度浮点格式中最小规格化数与次规格化数的编码模式示意](/assets/images/floating-point-subnormal.drawio.png)

### 5.6.1.3. 特殊值

IEEE-754 标准为浮点数定义了三类特殊值：

**零（Zero）：**

- 表示数学意义上的零。
- 请注意，浮点零有两种编码表示：`+0` 和 `-0`。这与整数零的唯一表示不同。
- 比较表达式 `+0 == -0` 的求值结果为 `true`。
- 零的编码为指数域与有效数域全为 `0`。

**无穷大（Infinity）：**

- 浮点数遵循饱和算术语义：当运算结果溢出可表示范围时，产生 `+Infinity` 或 `-Infinity`。
- 无穷大的编码为指数域全为 `1` 且有效数域全为 `0`。无穷大恰好只有两种编码（正无穷与负无穷）。
- 无穷大与有限非零值之间的算术运算通常仍得无穷大；而不定式（如 `Inf * 0.0`、`Inf - Inf`、`Inf / Inf` 以及 `0.0 / 0.0`）的结果为 NaN。

**非数字（Not-a-Number，NaN）：**

- NaN 是一种特殊符号，用于表示未定义或不可表示的数值，常见触发场景包括 `0.0 / 0.0`、`sqrt(-1.0)` 或 `+Inf - Inf`。
- NaN 的编码为指数域全为 `1` 且有效数域为除全 `0` 以外的任意位模式。共有 $2^{\mathrm{mantissa} + 1} - 2$ 种可能的编码。
- 任何包含 NaN 操作数的算术运算结果均为 NaN。
- 任何涉及 NaN 的有序比较（`<`、`<=`、`>`、`>=`、`==`）结果均为 `false`，包括 `NaN == NaN`（不满足自反性）；而无序比较 `NaN != NaN` 返回 `true`。
- NaN 分为两种形式：
  - **静默 NaN（Quiet NaN，`qNaN`）**：用于传播因非法运算或非法值产生的错误。非法算术运算通常生成静默 NaN，其编码中有效数域的最高有效位（MSB）为 `1`。
  - **信号 NaN（Signaling NaN，`sNaN`）**：设计用于触发无效操作异常，通常需要显式构造，其编码中有效数域的最高有效位（MSB）为 `0`。
  - 静默 NaN 与信号 NaN 的具体位模式由实现定义。CUDA 提供了 `cuda::std::numeric_limits<T>::quiet_NaN` 和 `cuda::std::numeric_limits<T>::signaling_NaN` 来获取对应的特殊值。

下图展示了无穷大与 NaN 编码的简化示意图（其中 `X` 表示该位可为 `0` 或 `1`）：

![图 5：无穷大（Infinity）与非数字（NaN）在浮点格式中的位编码示意](/assets/images/floating-point-special-values.drawio.png)

### 5.6.1.4. 结合律

必须注意，由于精度有限，实数算术的运算律与性质并不能直接套用于浮点算术。下面的示例展示了三个单精度浮点数 `A`、`B`、`C` 及其在不同结合顺序下的精确数学和：

$$
\begin{aligned}
A &= 2^{1} \times 1.00000000000000000000001 \\
B &= 2^{0} \times 1.00000000000000000000001 \\
C &= 2^{3} \times 1.00000000000000000000001 \\
(A + B) + C &= 2^{3} \times 1.01100000000000000000001011 \\
A + (B + C) &= 2^{3} \times 1.01100000000000000000001011
\end{aligned}
$$

在数学上，$(A + B) + C$ 与 $A + (B + C)$ 完全相等。

令 $\mathrm{rn}(x)$ 表示对 $x$ 执行一次舍入操作。按照 IEEE-754 单精度浮点算术的向最近值舍入模式执行上述运算，可得：

$$
\begin{aligned}
A + B &= 2^{1} \times 1.1000000000000000000000110000\ldots \\
\mathrm{rn}(A+B) &= 2^{1} \times 1.10000000000000000000010 \\
B + C &= 2^{3} \times 1.0010000000000000000000100100\ldots \\
\mathrm{rn}(B+C) &= 2^{3} \times 1.00100000000000000000001 \\
A + B + C &= 2^{3} \times 1.0110000000000000000000101100\ldots \\
\mathrm{rn}\big(\mathrm{rn}(A+B) + C\big) &= 2^{3} \times 1.01100000000000000000010 \\
\mathrm{rn}\big(A + \mathrm{rn}(B+C)\big) &= 2^{3} \times 1.01100000000000000000001
\end{aligned}
$$

上式同时列出了精确数学值作为参照。可见，遵循 IEEE-754 算出的浮点结果不仅与精确数学值存在差异，而且 $\mathrm{rn}(\mathrm{rn}(A + B) + C)$ 与 $\mathrm{rn}(A + \mathrm{rn}(B + C))$ 彼此也互不相同。在此例中，$\mathrm{rn}(A + \mathrm{rn}(B + C))$ 比 $\mathrm{rn}(\mathrm{rn}(A + B) + C)$ 更接近精确数学值。

该示例表明：即便所有基本运算均严格遵循 IEEE-754 标准，数学上等价的计算形式仍可能得出不同的浮点结果。

### 5.6.1.5. 融合乘加（FMA）

融合乘加（Fused Multiply-Add，FMA）运算仅通过**一次舍入步骤**即可完成 $x \cdot y + z$ 的计算。若不使用 FMA，则需要两次舍入：一次用于乘法，一次用于加法。由于只进行一次舍入，FMA 能产生更精确的结果。

FMA 运算对 NaN 的传播方式也可能与两次独立运算有所不同，且不同目标平台对 FMA 中 NaN 的处理并不完全一致。当存在多个 NaN 操作数时，不同实现可能优先选择静默 NaN 或传播某个特定操作数的负载（Payload）；此外，IEEE-754 也未严格强制规定多 NaN 操作数场景下的确定性负载选择顺序。中间计算过程同样可能生成 NaN（例如 $\infty \times 0 + 1$ 或 $1 \times \infty - \infty$），其生成的 NaN 负载由具体实现定义。

为清晰说明 FMA 的工作原理，先看一个十进制算术示例：使用总共 5 位有效数字（小数点后 4 位）计算 $x^2 - 1$。

- 取 $x = 1.0008$，精确数学结果为 $x^2 - 1 = 1.60064 \times 10^{-4}$。在小数点后仅保留 4 位有效数字时，最接近的数是 $1.6006 \times 10^{-4}$。
- 融合乘加仅执行一次舍入，直接得到正确舍入值：$\mathrm{rn}(x \times x - 1) = 1.6006 \times 10^{-4}$。
- 若将乘法与加法分开计算，则 $x^2 = 1.00160064$ 先被舍入为 $\mathrm{rn}(x \times x) = 1.0016$，最终结果为 $\mathrm{rn}(\mathrm{rn}(x \times x) - 1) = 1.6000 \times 10^{-4}$。

分开舍入乘法和加法带来的误差高达 $0.00064$（注：即 $6.4 \times 10^{-8}$，相对尾部第 4 位偏差 $0.00064 \times 10^{-4}$），而 FMA 计算误差仅为 $0.00004$（对应 $10^{-4}$ 量级），最贴近真实数学值。上述过程汇总如下：

$$
\begin{aligned}
x &= 1.0008 \\
x^{2} &= 1.00160064 \\
x^{2} - 1 &= 1.60064 \times 10^{-4} && \text{（精确数学值）} \\
\mathrm{rn}\big(x^{2} - 1\big) &= 1.6006 \times 10^{-4} && \text{（融合乘加）} \\
\mathrm{rn}\big(x^{2}\big) &= 1.0016 \\
\mathrm{rn}\big(\mathrm{rn}(x^{2}) - 1\big) &= 1.6000 \times 10^{-4} && \text{（先乘后加）}
\end{aligned}
$$

再看一个二进制单精度浮点示例：

$$
\begin{aligned}
A &= 2^{0} \times 1.00000000000000000000001 \\
B &= -2^{0} \times 1.00000000000000000000010 \\
\mathrm{rn}\big(A \times A + B\big) &= 2^{-46} \times 1.00000000000000000000000 && \text{（融合乘加）} \\
\mathrm{rn}\big(\mathrm{rn}(A \times A) + B\big) &= 0 && \text{（先乘后加）}
\end{aligned}
$$

- 分开执行乘法和加法会导致所有有效位彻底丢失，得到 $0$。
- 而使用 FMA 则能给出与精确数学值完全相等的结果。

FMA 有助于防止**相消误差（Subtractive Cancellation）**造成的精度损失。当两个量级相近但符号相反的数相加时，大量高位有效数字相互抵消，剩余的有效位急剧减少。FMA 在乘法阶段保留双倍宽度的精确乘积，因此即便在随后的加法中发生高位抵消，乘积低位仍保留足够的有效位以生成精确结果。

**CUDA 中的融合乘加支持：**

CUDA 通过多种方式为 `float` 和 `double` 类型提供 FMA 运算：

- 在使用 `-fmad=true` 或 `--use_fast_math` 标志编译时，表达式 `x * y + z` 会自动收缩为 FMA。
- C 标准库函数 `fma(x, y, z)` 与 `fmaf(x, y, z)`。
- CUDA 数学内建函数 `__fmaf_[rd, rn, ru, rz]`、`__fmaf_ieee_[rd, rn, ru, rz]` 与 `__fma_[rd, rn, ru, rz]`。
- CUDA C++ 标准库函数 `cuda::std::fma(x, y, z)` 与 `cuda::std::fmaf(x, y, z)`。

**主机平台上的融合乘加支持：**

主机端是否启用融合乘加取决于目标平台的硬件能力以及编译选项。在比对 CPU 与 GPU 的计算结果时，充分理解主机平台的 FMA 支持情况至关重要：

- 编译器标志与 FMA 硬件支持：
  - GCC 与 Clang 使用 `-mfma`，NVC++ 使用 `-Mfma`，Microsoft Visual Studio 使用 `/fp:contract`。
  - 支持 AVX2 指令集的 x86 平台，例如使用 GCC/Clang 的 `-mavx2` 标志或 Microsoft Visual Studio 的 `/arch:AVX2` 编译的代码。
  - 支持 Advanced SIMD（Neon）指令集的 Arm64（AArch64）平台。
- C 标准库函数 `fma(x, y, z)` 与 `fmaf(x, y, z)`。
- C++ 标准库函数 `std::fma(x, y, z)` 与 `std::fmaf(x, y, z)`。
- CUDA C++ 标准库函数 `cuda::std::fma(x, y, z)` 与 `cuda::std::fmaf(x, y, z)`。

### 5.6.1.6. 点积示例

考虑计算两个 4 元素短向量 $\overrightarrow{a}$ 与 $\overrightarrow{b}$ 的点积问题：

$$\overrightarrow{a} = \begin{bmatrix} a_{1} \\ a_{2} \\ a_{3} \\ a_{4} \end{bmatrix} \qquad \overrightarrow{b} = \begin{bmatrix} b_{1} \\ b_{2} \\ b_{3} \\ b_{4} \end{bmatrix} \qquad \overrightarrow{a} \cdot \overrightarrow{b} = a_{1}b_{1} + a_{2}b_{2} + a_{3}b_{3} + a_{4}b_{4}$$

尽管该运算的数学形式极其简洁，但在软件实现中有多种等价方案，它们可能得出略微不同的数值结果。以下三种策略所使用的每一步运算均完全符合 IEEE-754 标准：

- **示例算法 1（顺序乘加分离）**：最直接的实现方式是按顺序累加各个乘积，且保持乘法与加法相互独立。最终结果可表示为：
  $$((((a_1 \times b_1) + (a_2 \times b_2)) + (a_3 \times b_3)) + (a_4 \times b_4))$$
- **示例算法 2（顺序融合乘加）**：使用融合乘加按顺序计算点积。最终结果可表示为：
  $$(a_4 \times b_4) + ((a_3 \times b_3) + ((a_2 \times b_2) + (a_1 \times b_1 + 0)))$$
- **示例算法 3（分治 / 并行算法）**：采用分治策略计算点积：先分别求向量前半段与后半段的点积，再用加法合并两部分结果。由于两个子问题相互独立、可以并发求解，该算法常被称为“并行算法”；不过它并不强制要求多线程执行，单线程同样可以采用该结构实现。最终结果可表示为：
  $$((a_1 \times b_1) + (a_2 \times b_2)) + ((a_3 \times b_3) + (a_4 \times b_4))$$

### 5.6.1.7. 舍入

IEEE-754 标准要求支持一系列基本运算，包括加、减、乘、除、平方根、融合乘加、求余、类型转换、缩放（Scaling）、符号操作和比较运算。对于给定的浮点格式与舍入模式，标准保证这些运算的结果在所有合规实现之间完全一致。

**舍入模式（Rounding Modes）**

IEEE-754 标准定义了四种舍入模式：*向最近值舍入（Round-to-Nearest）*、*向正无穷舍入（Round Towards Positive）*、*向负无穷舍入（Round Towards Negative）*以及*向零舍入（Round Towards Zero）*。CUDA 支持全部四种模式。默认情况下所有运算采用*向最近值舍入*；通过数学内建函数可以为单条运算显式选择其他舍入模式。

| 舍入模式后缀 | 语义说明 |
| :--- | :--- |
| `rn` | 向最近值舍入，平局向偶数舍入（Round to nearest, ties to even） |
| `rz` | 向零舍入（Round towards zero） |
| `ru` | 向 $+\infty$ 舍入（Round towards $+\infty$） |
| `rd` | 向 $-\infty$ 舍入（Round towards $-\infty$） |

### 5.6.1.8. 主机与设备计算精度注意事项

浮点计算结果的精度受多重因素影响。本小节总结确保浮点计算结果可靠性的关键考量（其中部分要点已在前文详述）。

在对比 CPU（主机）与 GPU（设备）的计算结果时，这些因素同样至关重要。主机与设备执行结果之间存在差异必须审慎解读：**出现差异并不意味着 GPU 结果错误，也不代表 GPU 硬件存在故障**。

- **结合律（Associativity）**：由于有限精度下中间结果往往无法精确表示而必须舍入，浮点加法和乘法不满足结合律。运算的求值顺序会改变舍入误差的累积路径，进而显著影响最终结果。
- **融合乘加（Fused Multiply-Add）**：FMA 在单条操作中完成 $a \times b + c$，既能提高精度又能加快执行速度，从而影响最终结果的数值。FMA 依赖硬件支持，既可通过调用对应函数显式启用，也可通过编译器优化选项隐式触发。
- **精度选择（Precision）**：提高浮点位宽有助于降低有效数字丢失并扩展数值表示范围，从而潜在提升结果精度。但更高精度的数据类型具有更低的硬件吞吐量并消耗更多寄存器；若将其用于显式存储输入输出，还会增加显存占用与数据搬运开销。
- **编译器标志与优化（Compiler Flags and Optimizations）**：所有主流编译器都提供了控制浮点行为的优化标志：
  - GCC（`-O3`）、Clang（`-O3`）、`nvcc`（`-O3`）与 Microsoft Visual Studio（`/O2`）的最高优化级别本身不破坏浮点语义；然而，函数内联、循环展开、向量化以及公共子表达式消除等优化仍可能改变数值结果。NVC++ 编译器则需额外指定 `-Kieee -Mnofma` 才能确保符合 IEEE-754 语义。
  - 有关影响浮点行为的选项详情，请参阅 GCC、Clang、Microsoft Visual Studio、`nvc++` 及 Arm C/C++ 编译器的官方文档。
  - 有关专门影响 CUDA 设备代码浮点行为的编译选项（`-ftz`、`-prec-div`、`-prec-sqrt`、`-fmad`、`--use_fast_math`），请参阅《`nvcc` 用户手册》。除上述浮点选项外，还应在具体程序上下文中验证其他编译优化的影响。建议用户通过充分测试校验计算正确性，并对比开启优化与完全关闭设备代码优化（参见 `-G` 编译标志）所得的结果。
- **数学库实现（Library Implementations）**：定义在 IEEE-754 标准之外的数学函数不保证“正确舍入（Correctly Rounded）”，其行为依赖于具体库的实现细节。因此，不同平台之间——包括主机与设备之间，乃至不同代 GPU 设备架构之间——返回的结果都可能存在细微差异。
- **确定性结果（Deterministic Results）**：确定性结果是指在完全相同的指定条件下使用相同输入运行时，每次都能算出按位一致（Bit-Wise Identical）的数值输出。这些条件包括：
  - 硬件依赖：例如在同一型号 CPU 处理器或同一 GPU 设备上执行。
  - 编译器条件：包括编译器版本以及前述编译器标志与优化设置。
  - 影响计算的运行时状态：例如舍入模式或环境变量。
  - 完全一致的输入数据。
  - 线程配置：包括参与计算的线程总数及其组织方式（如 Block 与 Grid 尺寸）。
  - 算术原子操作（Atomic Operations）的执行顺序取决于硬件调度，可能在不同运行之间发生变化。
- **善用 CUDA 数学库（Taking Advantage of the CUDA Libraries）**：CUDA 数学库、C 标准数学库与 C++ 标准数学库旨在提升常见浮点数学与数值密集型例程的开发效率。它们提供统一的高层接口，经过深度优化并在跨平台和边界用例上经历过广泛验证。建议用户充分利用这些库，避免繁琐且易错的手工重复实现。

## 5.6.2. 浮点数据类型

CUDA 支持 Bfloat16、半精度（Half）、单精度（Single）、双精度（Double）和四精度（Quad）浮点数据类型。下表汇总了 CUDA 支持的浮点类型及其使用要求：

| 精度 / 名称 | 数据类型 | IEEE-754 合规 | 头文件 / 内置 | 使用要求 |
| :--- | :--- | :---: | :--- | :--- |
| Bfloat16 | `__nv_bfloat16` | ❌ | `<cuda_bf16.h>` | 计算能力（Compute Capability）8.0 及以上 |
| 半精度（Half Precision） | `__half` | ✅ | `<cuda_fp16.h>` | — |
| 单精度（Single Precision） | `float` | ✅ | 语言内置 | — |
| 双精度（Double Precision） | `double` | ✅ | 语言内置 | — |
| 四精度（Quad Precision） | `__float128` / `_Float128` | ✅ | 语言内置；数学函数需 `<crt/device_fp128_functions.h>` | 需主机编译器支持且计算能力 10.0 及以上；C 拼写 `_Float128` 与 C++ 拼写 `__float128` 亦取决于主机编译器支持 |

CUDA 还支持 TensorFloat-32（`TF32`）、微缩放（Microscaling，MX）浮点类型及其他低精度数值格式（包括 4 位、6 位和 8 位浮点类型）。这些格式并非面向通用计算，而是专为 Tensor Core 矩阵运算设计。更多细节请参阅《CUDA Math API》文档。

下图展示了各受支持浮点数据类型的指数位与尾数位宽度对比：

![图 6：CUDA 支持的各类浮点数据类型的指数位与尾数位长度对比](/assets/images/floating-point.drawio.png)

下表列出了各类浮点数据类型的动态范围与机器精度（Epsilon）：

| 精度 / 名称 | 最大值（二进制） | 最大值（十进制） | 最小正规格化数（二进制） | 最小正规格化数（十进制） | 最小正次规格化数 | 机器精度（Epsilon） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Bfloat16 | $\approx 2^{128}$ | $\approx 3.39 \cdot 10^{38}$ | $2^{-126}$ | $\approx 1.18 \cdot 10^{-38}$ | $2^{-133}$ | $2^{-7}$ |
| 半精度（Half Precision） | $\approx 2^{16}$ | $65504$ | $2^{-14}$ | $\approx 6.1 \cdot 10^{-5}$ | $2^{-24}$ | $2^{-10}$ |
| 单精度（Single Precision） | $\approx 2^{128}$ | $\approx 3.40 \cdot 10^{38}$ | $2^{-126}$ | $\approx 1.18 \cdot 10^{-38}$ | $2^{-149}$ | $2^{-23}$ |
| 双精度（Double Precision） | $\approx 2^{1024}$ | $\approx 1.8 \cdot 10^{308}$ | $2^{-1022}$ | $\approx 2.22 \cdot 10^{-308}$ | $2^{-1074}$ | $2^{-52}$ |
| 四精度（Quad Precision） | $\approx 2^{16384}$ | $\approx 1.19 \cdot 10^{4932}$ | $2^{-16382}$ | $\approx 3.36 \cdot 10^{-4932}$ | $2^{-16494}$ | $2^{-112}$ |

> **提示**：CUDA C++ 标准库在 `<cuda/std/limits>` 头文件中提供了 `cuda::std::numeric_limits`，可用于查询包括微缩放格式（MX）在内的各类受支持浮点类型的属性与数值范围。完整的可查询属性列表请参阅 C++ 标准参考文档。

**复数类型支持：**

- CUDA C++ 标准库在 `<cuda/std/complex>` 头文件中通过 `cuda::std::complex` 类型提供复数支持（详情请参阅 `libcu++` 文档）。
- CUDA 同时在 `cuComplex.h` 头文件中提供基础复数类型 `cuComplex` 与 `cuDoubleComplex`。

## 5.6.3. CUDA 与 IEEE-754 合规性

所有 CUDA GPU 设备均遵循 **IEEE 754-2019** 二进制浮点算术标准，但存在以下三项限制：

- **无动态可配置舍入模式**：硬件不支持在运行时动态切换全局舍入模式寄存器；不过，绝大多数运算均支持多种常量 IEEE 舍入模式，可通过特定命名的设备端内建函数（Device Intrinsics）逐指令选择。
- **无浮点异常检测机制**：所有运算均表现为 IEEE-754 异常始终处于屏蔽（Masked）状态。发生异常事件时，硬件直接返回 IEEE-754 定义的默认屏蔽响应。因此，尽管支持信号 NaN（`sNaN`）编码，它并不会触发异常信号，而是作为静默异常处理。
- **NaN 负载与符号位行为**：浮点运算可能改变输入 NaN 的负载位模式。诸如绝对值（`fabs`）和取负（`-x`）等运算也可能不严格遵循 IEEE-754 要求，导致 NaN 的符号位以实现定义的方式更新。

为了最大化结果的可移植性，建议用户保持 `nvcc` 编译器浮点选项的默认设置：`-ftz=false`、`-prec-div=true` 和 `-prec-sqrt=true`，并且不要使用 `--use_fast_math` 选项。请注意，浮点表达式的重结合（Re-association）与收缩（Contraction，等同于 `--fmad=true`）在默认情况下是开启的。各编译标志的详细说明请参阅《`nvcc` 用户手册》。

对于浮点转整数时四舍五入后的整数值超出目标整数类型表示范围的情形，IEEE-754 和 C/C++ 语言标准均未作明确规定。GPU 设备硬件对范围的钳位（Clamping）行为在《PTX ISA》的转换指令章节中有具体描述；但若代码中未直接调用 PTX 指令执行此类越界转换，编译器优化可能会利用“未指明行为”条款，从而导致未定义行为（Undefined Behavior）并使 CUDA 程序失效。CUDA 数学文档会按具体函数/内建函数逐一给出警示（例如 `__double2int_rz()`），其行为可能与主机编译器及标准库实现不同。

**原子函数的次规格化数行为：**

无论编译器标志 `-ftz` 如何设置，单精度浮点原子加法均具有以下固定的次规格化数行为：

- **全局内存（Global Memory）**上的单精度浮点原子加始终运行在刷新为零（FTZ）模式下，其语义等价于 PTX 的 `add.rn.ftz.f32`。
- **共享内存（Shared Memory）**上的单精度浮点原子加始终支持次规格化数，其语义等价于 PTX 的 `add.rn.f32`。

## 5.6.4. CUDA 与 C/C++ 合规性

**浮点异常（Floating-Point Exceptions）：**

与主机端实现不同，设备代码中支持的数学运算符与数学函数既不设置全局变量 `errno`，也不上报浮点异常来指示错误。因此，若应用需要错误诊断机制，用户应自行对函数输入与输出增加合法性筛查。

**浮点运算中的未定义行为（Undefined Behavior）：**

数学运算中常见的未定义行为触发条件包括：

- 向数学运算符或函数传入非法实参：
  - 使用未初始化的浮点变量。
  - 在变量生命周期之外访问浮点变量。
  - 有符号整数溢出。
  - 解引用无效指针。
- 浮点特有的未定义行为：
  - 将浮点值转换为无法表示该结果的整数类型属于未定义行为，其中包括对 NaN 和无穷大（Infinity）进行整型转换。

用户须自行确保 CUDA 程序的合法性；传入非法参数将触发未定义行为，并可能受编译器激进优化影响。

与整数除以零不同，**浮点除以零并非未定义行为**，也不会被编译器当作未定义行为来优化，而是属于实现定义行为。遵循 IEC-60559（IEEE-754）的 C++ 实现（包括 CUDA）在浮点除以零时会产生无穷大（Infinity）。同样需注意，诸如零除以零、无穷大除以无穷大等无效浮点运算会产生 NaN，不应将其误判为未定义行为。

**浮点字面量的可移植性（Floating-Point Literals Portability）：**

C 和 C++ 均允许以十进制或十六进制形式书写浮点字面量。C99 和 C++17 支持的十六进制浮点字面量采用二进制科学计数法，能够精确表达以 2 为底的实数值；但这并不保证该字面量必然与目标变量中实际存储的数值一一对应（见下段）。相反，十进制浮点字面量可能表示无法以 2 为底精确展开的数值。

根据 C++ 标准规则，十六进制与十进制浮点字面量都会向最接近的可表示值（偏大或偏小）舍入，而具体选取方式由实现定义。这种舍入行为在主机与设备之间可能存在差异：

```cpp
float f1 = 0.5f;    // 0.5, '0.5f' is a decimal floating-point literal
float f2 = 0x1p-1f; // 0.5, '0x1p-1f' is a hexadecimal floating-point literal
float f3 = 0.1f;
// f1, f2 are represented as 0 01111110 00000000000000000000000
// f3     is represented as  0 01111011 10011001100110011001101
```

同一个浮点表达式在运行时求值与编译期求值之间同样存在以下可移植性问题：

- 浮点表达式的运行时求值受所选舍入模式、浮点收缩（FMA）与重结合编译设置以及浮点异常状态的影响。注意 CUDA 不支持浮点异常，且默认舍入模式为*向最近值舍入、平局向偶数舍入*，其他舍入模式可通过内建函数指定。
- 编译器对常量表达式可能会采用更高精度的内部表示。
- 编译器可能执行常量折叠（Constant Folding）、常量传播（Constant Propagation）及公共子表达式消除（Common Subexpression Elimination）等优化，从而导致不同的最终数值或比较结果。

**C 标准数学库说明：**

常用数学函数在主机端的实现会以平台相关的方式映射至 C 标准数学库函数，由主机编译器及对应的主机 `libm`（如可用）提供：

- 主机编译器未提供的函数在 `crt/math_functions.h` 头文件中实现（例如 `erfinv()`）。
- 较不常用的函数（例如 `rhypot()` 和 `cyl_bessel_i0()`）仅在设备代码中可用。

如前所述，数学函数的主机实现与设备实现彼此独立。关于主机端函数行为的详细信息，请参阅对应主机实现的官方文档。

## 5.6.5. 浮点功能接口暴露方式

CUDA 支持的数学函数通过以下五类方式向开发者暴露：

**1. 内置 C/C++ 语言算术运算符：**

- 包括 `x + y`、`x - y`、`x * y`、`x / y`、`x++`、`x--`、`x += y`、`x -= y`、`x *= y`、`x /= y`。
- 支持单精度 `float`、双精度 `double` 以及四精度 `__float128`/`_Float128`：
  - 包含 `<cuda_fp16.h>` 和 `<cuda_bf16.h>` 后，同样支持 `__half` 和 `__nv_bfloat16`。
  - `__float128`/`_Float128` 的支持取决于主机编译器与设备计算能力（参见第 5.6.2 节浮点数据类型表）。
- 主机与设备代码均可用。
- 其行为受 `nvcc` 浮点优化选项影响。

**2. CUDA C++ 标准库数学函数：**

- 通过 `<cuda/std/cmath>` 头文件与 `cuda::std::` 命名空间完整暴露 C++ `<cmath>` 中的数学函数集。
- 支持 IEEE-754 标准浮点类型（`__half`、`float`、`double`、`__float128`）以及 Bfloat16（`__nv_bfloat16`）；其中 `__float128` 取决于主机编译器与计算能力。
- 主机与设备代码均可用。
- 在设备端通常底层调用 CUDA Math API，因此主机与设备代码之间可能具有不同精度等级。
- 其行为受 `nvcc` 浮点优化选项影响。
- 依据 C++23 与 C++26 标准规范，其中一部分功能还支持在常量表达式（如 `constexpr` 函数）中求值。

**3. CUDA C 标准库数学函数（CUDA Math API）：**

- 暴露 C `<math.h>` 头文件的一个子集。
- 支持单精度 `float` 和双精度 `double`：
  - 主机与设备代码均可用。
  - 无需额外包含头文件。
  - 其行为受 `nvcc` 浮点优化选项影响。
- 同时为 `__half`、`__nv_bfloat16` 与 `__float128`/`_Float128` 提供 `<math.h>` 的子集功能，命名风格与 C 标准库类似：
  - `__half` 与 `__nv_bfloat16` 分别需要 `<cuda_fp16.h>` 与 `<cuda_bf16.h>`，其主机/设备可用性按具体函数定义。
  - `__float128`/`_Float128` 依赖主机编译器与设备计算能力，相关函数需要包含 `crt/device_fp128_functions.h` 且仅在设备代码中可用。
- 主机与设备代码之间可能存在精度差异。

**4. 非标准 CUDA 数学函数（CUDA Math API）：**

- 暴露不属于 C/C++ 标准库的扩展数学函数。
- 主要支持单精度 `float` 与双精度 `double`：
  - 主机与设备可用性按具体函数定义。
  - 无需额外包含头文件。
  - 主机与设备代码之间可能存在精度差异。
- 对 `__nv_bfloat16`、`__half`、`__float128`/`_Float128` 提供有限函数集支持：
  - `__half` 与 `__nv_bfloat16` 分别需要 `<cuda_fp16.h>` 与 `<cuda_bf16.h>`。
  - `__float128`/`_Float128` 需要 `crt/device_fp128_functions.h`。
  - 这些扩展精度的非标准函数仅在设备代码中可用。
- 其行为受 `nvcc` 浮点优化选项影响。

**5. 内建数学函数（Intrinsic Mathematical Functions，CUDA Math API）：**

- 支持单精度 `float` 与双精度 `double`。
- 仅在设备代码中可用。
- 比对应的标准 CUDA Math API 函数更快，但精度更低。
- **不受** `nvcc` 浮点优化选项 `-prec-div=false`、`-prec-sqrt=false` 与 `-fmad=true` 的影响；唯一例外是 `-ftz=true`（该选项同样包含在 `--use_fast_math` 中）。

下表总结了上述五类接口的覆盖范围：

| 接口类别 | 支持的数据类型 | 主机端 | 设备端 | 受浮点优化选项影响（仅限 `float` 与 `double`） |
| :--- | :--- | :---: | :---: | :--- |
| 内置 C/C++ 算术运算符 | `float`、`double`、`__half`、`__nv_bfloat16`、`__float128`/`_Float128`、`cuda::std::complex` | ✅ | ✅ | ✅ |
| CUDA C++ 标准库数学函数 | `float`、`double`、`__half`、`__nv_bfloat16`、`__float128`、`cuda::std::complex` | ✅ | ✅ | ✅ |
| CUDA C++ 标准库数学函数（查询类） | `__nv_fp8_e4m3`、`__nv_fp8_e5m2`、`__nv_fp8_e8m0`、`__nv_fp6_e2m3`、`__nv_fp6_e3m2`、`__nv_fp4_e2m1` \* | ✅ | ✅ | —（仅针对 `float`/`double`） |
| CUDA C 标准库数学函数 | `float`、`double` | ✅ | ✅ | ✅ |
| CUDA C 标准库数学函数（半精度/BF16） | `__nv_bfloat16`、`__half`（有限支持，类似命名） | 视函数而定 | ✅ | — |
| CUDA C 标准库数学函数（四精度） | `__float128`/`_Float128`（有限支持，类似命名） | ❌ | ✅ | — |
| 非标准 CUDA 数学函数 | `float`、`double` | 视函数而定 | ✅ | ✅ |
| 非标准 CUDA 数学函数（扩展精度） | `__nv_bfloat16`、`__half`、`__float128`/`_Float128`（有限支持） | ❌ | ✅ | — |
| 内建数学函数（Intrinsics） | `float`、`double` | ❌ | ✅ | 仅受 `-ftz=true` 影响（亦包含在 `--use_fast_math` 中） |

\* 注：针对小型浮点类型，CUDA C++ 标准库支持 `numeric_limits<T>`、`fpclassify()`、`isfinite()`、`isnormal()`、`isinf()` 和 `isnan()` 等属性与分类查询函数。

后续各节将在适用范围内列出各函数的精度信息，并以 **ULP（Unit in the Last Place，末位单元）** 进行量化。关于 $\mathrm{ulp}(x)$ 的严格数学定义，请参阅 Jean-Michel Muller 的论文《On the definition of ulp(x)》。

## 5.6.6. 内置算术运算符

对于单精度、双精度和四精度类型，C/C++ 内置语言运算符（包括 `x + y`、`x - y`、`x * y`、`x / y`、`x++`、`x--` 以及倒数 `1 / x`）均严格符合 IEEE-754 标准。在*向最近值舍入、平局向偶数舍入*模式下，它们保证**最大 ULP 误差为 0**，且在主机与设备代码中均可用。

`nvcc` 编译标志 `-fmad=true`（亦包含在 `--use_fast_math` 中）会启用浮点乘法与加/减法向融合乘加的收缩，对单精度 `float` 的最大 ULP 误差影响如下：

- `x * y + z` $\to$ `__fmaf_rn(x, y, z)`：**0 ULP**

`nvcc` 编译标志 `-prec-div=false`（亦包含在 `--use_fast_math` 中）对单精度 `float` 除法运算符 `/` 的最大 ULP 误差影响如下：

- `x / y` $\to$ `__fdividef(x, y)`：**2 ULP**
- `1 / x`：**1 ULP**

## 5.6.7. CUDA C++ 数学标准库函数

CUDA 通过 `<cuda/std/cmath>` 头文件与 `cuda::std::` 命名空间为 C++ 标准库数学函数提供全面支持，且在主机与设备代码中均可用。

以下各小节列出了每个函数在设备端执行时对应的 CUDA Math API 映射及其最大误差上界：

- **最大 ULP 误差定义**：指函数返回值与在*向最近值舍入、平局向偶数舍入*模式下对应精度的正确舍入结果之间，所观测到的绝对 ULP 差值上限。
- **统计说明**：下列误差上界源自大量广泛（但非穷举）的测试，因此并非绝对数学保证。

### 5.6.7.1. 基本运算

除 `__float128` 仅限设备端外，基本运算的 CUDA Math API 在主机和设备代码中均可用。

下表所列函数的最大 ULP 误差均为 **0**：

| `cuda::std` 函数 | 数学含义 | `__nv_bfloat16` | `__half` | `float` | `double` | `__float128` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `fabs(x)` | $\lvert x \rvert$ | `__habs(x)` | `__habs(x)` | `fabsf(x)` | `fabs(x)` | `__nv_fp128_fabs(x)` |
| `fmod(x, y)` | $\dfrac{x}{y}$ 的余数，按 $x - \mathrm{trunc}\left(\dfrac{x}{y}\right) \cdot y$ 计算 | N/A | N/A | `fmodf(x, y)` | `fmod(x, y)` | `__nv_fp128_fmod(x, y)` |
| `remainder(x, y)` | $\dfrac{x}{y}$ 的 IEEE 余数，按 $x - \mathrm{rint}\left(\dfrac{x}{y}\right) \cdot y$ 计算 | N/A | N/A | `remainderf(x, y)` | `remainder(x, y)` | `__nv_fp128_remainder(x, y)` |
| `remquo(x, y, iptr)` | $\dfrac{x}{y}$ 的余数与商 | N/A | N/A | `remquof(x, y, iptr)` | `remquo(x, y, iptr)` | N/A |
| `fma(x, y, z)` | $x \cdot y + z$ | `__hfma(x, y, z)`（仅设备端） | `__hfma(x, y, z)`（仅设备端） | `fmaf(x, y, z)` | `fma(x, y, z)` | `__nv_fp128_fma(x, y, z)` |
| `fmax(x, y)` | $\max(x, y)$ | `__hmax(x, y)` | `__hmax(x, y)` | `fmaxf(x, y)` | `fmax(x, y)` | `__nv_fp128_fmax(x, y)` |
| `fmin(x, y)` | $\min(x, y)$ | `__hmin(x, y)` | `__hmin(x, y)` | `fminf(x, y)` | `fmin(x, y)` | `__nv_fp128_fmin(x, y)` |
| `fdim(x, y)` | $\max(x - y, 0)$ | N/A | N/A | `fdimf(x, y)` | `fdim(x, y)` | `__nv_fp128_fdim(x, y)` |
| `nan(str)` | 由字符串表示生成 NaN | N/A | N/A | `nanf(str)` | `nan(str)` | N/A |

\* 注：标为“N/A”的数学函数对 `__half` 和 `__nv_bfloat16` 等 CUDA 扩展浮点类型无原生实现；在此情况下，系统通过先转换为 `float` 计算、再将结果转回目标类型来模拟实现。

### 5.6.7.2. 指数与对数函数

指数与对数函数的 CUDA Math API 仅对 `float` 和 `double` 同时在主机与设备代码中可用。

| `cuda::std` 函数 | 数学含义 | `__nv_bfloat16` | `__half` | `float` | `double` | `__float128` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `exp(x)` | $e^x$ | `hexp(x)`（0 ULP） | `hexp(x)`（0 ULP） | `expf(x)`（2 ULP） | `exp(x)`（1 ULP） | `__nv_fp128_exp(x)`（1 ULP） |
| `exp2(x)` | $2^x$ | `hexp2(x)`（0 ULP） | `hexp2(x)`（0 ULP） | `exp2f(x)`（2 ULP） | `exp2(x)`（1 ULP） | `__nv_fp128_exp2(x)`（1 ULP） |
| `expm1(x)` | $e^x - 1$ | N/A | N/A | `expm1f(x)`（1 ULP） | `expm1(x)`（1 ULP） | `__nv_fp128_expm1(x)`（1 ULP） |
| `log(x)` | $\ln(x)$ | `hlog(x)`（0 ULP） | `hlog(x)`（0 ULP） | `logf(x)`（1 ULP） | `log(x)`（1 ULP） | `__nv_fp128_log(x)`（1 ULP） |
| `log10(x)` | $\log_{10}(x)$ | `hlog10(x)`（0 ULP） | `hlog10(x)`（0 ULP） | `log10f(x)`（2 ULP） | `log10(x)`（1 ULP） | `__nv_fp128_log10(x)`（1 ULP） |
| `log2(x)` | $\log_2(x)$ | `hlog2(x)`（0 ULP） | `hlog2(x)`（0 ULP） | `log2f(x)`（1 ULP） | `log2(x)`（1 ULP） | `__nv_fp128_log2(x)`（1 ULP） |
| `log1p(x)` | $\ln(1 + x)$ | N/A | N/A | `log1pf(x)`（1 ULP） | `log1p(x)`（1 ULP） | `__nv_fp128_log1p(x)`（1 ULP） |

\* 注：标为“N/A”的数学函数对 `__half` 和 `__nv_bfloat16` 无原生实现，通过转换为 `float` 计算后再转回目标类型来模拟。

### 5.6.7.3. 幂函数

幂函数的 CUDA Math API 仅对 `float` 和 `double` 同时在主机与设备代码中可用。

| `cuda::std` 函数 | 数学含义 | `__nv_bfloat16` | `__half` | `float` | `double` | `__float128` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `pow(x, y)` | $x^y$ | N/A | N/A | `powf(x, y)`（4 ULP） | `pow(x, y)`（2 ULP） | `__nv_fp128_pow(x, y)`（1 ULP） |
| `sqrt(x)` | $\sqrt{x}$ | `hsqrt(x)`（0 ULP） | `hsqrt(x)`（0 ULP） | `sqrtf(x)`（默认 0 ULP；开启 `--use_fast_math` 时 1 ULP） | `sqrt(x)`（0 ULP） | `__nv_fp128_sqrt(x)`（0 ULP） |
| `cbrt(x)` | $\sqrt[3]{x}$ | N/A | N/A | `cbrtf(x)`（1 ULP） | `cbrt(x)`（1 ULP） | N/A |
| `hypot(x, y)` | $\sqrt{x^2 + y^2}$ | N/A | N/A | `hypotf(x, y)`（3 ULP） | `hypot(x, y)`（2 ULP） | `__nv_fp128_hypot(x, y)`（1 ULP） |

\* 注：标为“N/A”的数学函数对 `__half` 和 `__nv_bfloat16` 无原生实现，通过转换为 `float` 计算后再转回目标类型来模拟。

### 5.6.7.4. 三角函数

三角函数的 CUDA Math API 仅对 `float` 和 `double` 同时在主机与设备代码中可用。

| `cuda::std` 函数 | 数学含义 | `__nv_bfloat16` | `__half` | `float` | `double` | `__float128` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `sin(x)` | $\sin(x)$ | `hsin(x)`（0 ULP） | `hsin(x)`（0 ULP） | `sinf(x)`（2 ULP） | `sin(x)`（2 ULP） | `__nv_fp128_sin(x)`（1 ULP） |
| `cos(x)` | $\cos(x)$ | `hcos(x)`（0 ULP） | `hcos(x)`（0 ULP） | `cosf(x)`（2 ULP） | `cos(x)`（2 ULP） | `__nv_fp128_cos(x)`（1 ULP） |
| `tan(x)` | $\tan(x)$ | N/A | N/A | `tanf(x)`（4 ULP） | `tan(x)`（2 ULP） | `__nv_fp128_tan(x)`（1 ULP） |
| `asin(x)` | $\sin^{-1}(x)$ | N/A | N/A | `asinf(x)`（2 ULP） | `asin(x)`（2 ULP） | `__nv_fp128_asin(x)`（1 ULP） |
| `acos(x)` | $\cos^{-1}(x)$ | N/A | N/A | `acosf(x)`（2 ULP） | `acos(x)`（2 ULP） | `__nv_fp128_acos(x)`（1 ULP） |
| `atan(x)` | $\tan^{-1}(x)$ | N/A | N/A | `atanf(x)`（2 ULP） | `atan(x)`（2 ULP） | `__nv_fp128_atan(x)`（1 ULP） |
| `atan2(y, x)` | $\tan^{-1}\left(\dfrac{y}{x}\right)$ | N/A | N/A | `atan2f(y, x)`（3 ULP） | `atan2(y, x)`（2 ULP） | N/A |

\* 注：标为“N/A”的数学函数对 `__half` 和 `__nv_bfloat16` 无原生实现，通过转换为 `float` 计算后再转回目标类型来模拟。

### 5.6.7.5. 双曲函数

双曲函数的 CUDA Math API 仅对 `float` 和 `double` 同时在主机与设备代码中可用。

| `cuda::std` 函数 | 数学含义 | `__nv_bfloat16` | `__half` | `float` | `double` | `__float128` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `sinh(x)` | $\sinh(x)$ | N/A | N/A | `sinhf(x)`（3 ULP） | `sinh(x)`（2 ULP） | `__nv_fp128_sinh(x)`（1 ULP） |
| `cosh(x)` | $\cosh(x)$ | N/A | N/A | `coshf(x)`（2 ULP） | `cosh(x)`（1 ULP） | `__nv_fp128_cosh(x)`（1 ULP） |
| `tanh(x)` | $\tanh(x)$ | `htanh(x)`（0 ULP） | `htanh(x)`（0 ULP） | `tanhf(x)`（2 ULP） | `tanh(x)`（1 ULP） | `__nv_fp128_tanh(x)`（1 ULP） |
| `asinh(x)` | $\sinh^{-1}(x)$ | N/A | N/A | `asinhf(x)`（3 ULP） | `asinh(x)`（3 ULP） | `__nv_fp128_asinh(x)`（1 ULP） |
| `acosh(x)` | $\cosh^{-1}(x)$ | N/A | N/A | `acoshf(x)`（4 ULP） | `acosh(x)`（3 ULP） | `__nv_fp128_acosh(x)`（1 ULP） |
| `atanh(x)` | $\tanh^{-1}(x)$ | N/A | N/A | `atanhf(x)`（3 ULP） | `atanh(x)`（2 ULP） | `__nv_fp128_atanh(x)`（1 ULP） |

\* 注：标为“N/A”的数学函数对 `__half` 和 `__nv_bfloat16` 无原生实现，通过转换为 `float` 计算后再转回目标类型来模拟。

### 5.6.7.6. 误差函数与伽马函数

误差函数与伽马函数的 CUDA Math API 对 `float` 和 `double` 在主机与设备代码中均可用。

误差函数与伽马函数对 `__half`、`__nv_bfloat16` 等 CUDA 扩展浮点类型无原生实现，系统通过先转换为 `float` 计算、再将结果转回目标类型来模拟实现。

| `cuda::std` 函数 | 数学含义 | `float` | `double` |
| :--- | :--- | :--- | :--- |
| `erf(x)` | $\dfrac{2}{\sqrt{\pi}} \int_0^x e^{-t^2}\,dt$ | `erff(x)`（2 ULP） | `erf(x)`（2 ULP） |
| `erfc(x)` | $1 - \mathrm{erf}(x)$ | `erfcf(x)`（4 ULP） | `erfc(x)`（5 ULP） |
| `tgamma(x)` | $\Gamma(x)$ | `tgammaf(x)`（5 ULP） | `tgamma(x)`（10 ULP） |
| `lgamma(x)` | $\ln \lvert \Gamma(x) \rvert$ | `lgammaf(x)`：当 $x \notin [-10.001, -2.264]$ 时 6 ULP；否则更大 | `lgamma(x)`：当 $x \notin [-23.0001, -2.2637]$ 时 4 ULP；否则更大 |

### 5.6.7.7. 最近整数浮点运算

最近整数浮点运算的 CUDA Math API 仅对 `float` 和 `double` 同时在主机与设备代码中可用。

下表所列函数的最大 ULP 误差均为 **0**：

| `cuda::std` 函数 | 数学含义 | `__nv_bfloat16` | `__half` | `float` | `double` | `__float128` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ceil(x)` | $\lceil x \rceil$ | `hceil(x)` | `hceil(x)` | `ceilf(x)` | `ceil(x)` | `__nv_fp128_ceil(x)` |
| `floor(x)` | $\lfloor x \rfloor$ | `hfloor(x)` | `hfloor(x)` | `floorf(x)` | `floor(x)` | `__nv_fp128_floor(x)` |
| `trunc(x)` | 向零截断为整数 | `htrunc(x)` | `htrunc(x)` | `truncf(x)` | `trunc(x)` | `__nv_fp128_trunc(x)` |
| `round(x)` | 向最近整数舍入，平局远离零 | N/A | N/A | `roundf(x)` | `round(x)` | `__nv_fp128_round(x)` |
| `nearbyint(x)` | 向最近整数舍入，平局向偶数 | N/A | N/A | `nearbyintf(x)` | `nearbyint(x)` | N/A |
| `rint(x)` | 向最近整数舍入，平局向偶数 | `hrint(x)` | `hrint(x)` | `rintf(x)` | `rint(x)` | `__nv_fp128_rint(x)` |
| `lrint(x)` | 向最近整数舍入，平局向偶数（返回 `long int`） | N/A | N/A | `lrintf(x)` | `lrint(x)` | N/A |
| `llrint(x)` | 向最近整数舍入，平局向偶数（返回 `long long int`） | N/A | N/A | `llrintf(x)` | `llrint(x)` | N/A |
| `lround(x)` | 向最近整数舍入，平局远离零（返回 `long int`） | N/A | N/A | `lroundf(x)` | `lround(x)` | N/A |
| `llround(x)` | 向最近整数舍入，平局远离零（返回 `long long int`） | N/A | N/A | `llroundf(x)` | `llround(x)` | N/A |

\* 注：标为“N/A”的数学函数对 `__half` 和 `__nv_bfloat16` 无原生实现，通过转换为 `float` 计算后再转回目标类型来模拟。

**性能考量**

将单精度或双精度浮点操作数舍入为整数时，**推荐使用 `rintf()` 和 `rint()`，而非 `roundf()` 和 `round()`**。原因在于 `roundf()` 和 `round()` 在设备代码中会映射为多条指令，而 `rintf()` 和 `rint()` 仅映射为单条硬件指令。同理，`truncf()`、`trunc()`、`ceilf()`、`ceil()`、`floorf()` 与 `floor()` 也各自仅映射为单条指令。

### 5.6.7.8. 浮点操作函数

除 `__float128` 仅限设备端外，浮点操作函数的 CUDA Math API 在主机和设备代码中均可用。

此类函数对 `__half` 和 `__nv_bfloat16` 无原生实现，通过先转换为 `float` 计算后再转回目标类型来模拟实现。

下表所列函数的最大 ULP 误差均为 **0**：

| `cuda::std` 函数 | 数学含义 | `float` | `double` | `__float128` |
| :--- | :--- | :--- | :--- | :--- |
| `frexp(x, exp)` | 提取尾数与指数 | `frexpf(x, exp)` | `frexp(x, exp)` | `__nv_fp128_frexp(x, nptr)` |
| `ldexp(x, n)` | $x \cdot 2^{n}$ | `ldexpf(x, n)` | `ldexp(x, n)` | `__nv_fp128_ldexp(x, n)` |
| `modf(x, iptr)` | 提取整数部分与小数部分 | `modff(x, iptr)` | `modf(x, iptr)` | `__nv_fp128_modf(x, iptr)` |
| `scalbn(x, n)` | $x \cdot 2^n$ | `scalbnf(x, n)` | `scalbn(x, n)` | N/A |
| `scalbln(x, n)` | $x \cdot 2^n$ | `scalblnf(x, n)` | `scalbln(x, n)` | N/A |
| `ilogb(x)` | $\lfloor \log_2(\lvert x \rvert) \rfloor$ | `ilogbf(x)` | `ilogb(x)` | `__nv_fp128_ilogb(x)` |
| `logb(x)` | $\lfloor \log_2(\lvert x \rvert) \rfloor$ | `logbf(x)` | `logb(x)` | N/A |
| `nextafter(x, y)` | 朝向 $y$ 的下一个可表示浮点值 | `nextafterf(x, y)` | `nextafter(x, y)` | N/A |
| `copysign(x, y)` | 将 $y$ 的符号位复制给 $x$ | `copysignf(x, y)` | `copysign(x, y)` | `__nv_fp128_copysign(x, y)` |

### 5.6.7.9. 分类与比较函数

除 `__float128` 仅限设备端外，分类与比较函数的 CUDA Math API 在主机和设备代码中均可用。

下表所列函数的最大 ULP 误差均为 **0**：

| `cuda::std` 函数 | 数学含义 | `__nv_bfloat16` | `__half` | `float` | `double` | `__float128` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `fpclassify(x)` | 对 $x$ 进行浮点分类 | N/A | N/A | N/A | N/A | N/A |
| `isfinite(x)` | 判断 $x$ 是否为有限数 | N/A | N/A | `isfinite(x)` | `isfinite(x)` | N/A |
| `isinf(x)` | 判断 $x$ 是否为无穷大 | `__hisinf(x)` | `__hisinf(x)` | `isinf(x)` | `isinf(x)` | N/A |
| `isnan(x)` | 判断 $x$ 是否为 NaN | `__hisnan(x)` | `__hisnan(x)` | `isnan(x)` | `isnan(x)` | `__nv_fp128_isnan(x)` |
| `isnormal(x)` | 判断 $x$ 是否为规格化数 | N/A | N/A | N/A | N/A | N/A |
| `signbit(x)` | 判断符号位是否置位 | N/A | N/A | `signbit(x)` | `signbit(x)` | N/A |
| `isgreater(x, y)` | 判断 $x > y$ | `__hgt(x, y)` | `__hgt(x, y)` | N/A | N/A | N/A |
| `isgreaterequal(x, y)` | 判断 $x \geq y$ | `__hge(x, y)` | `__hge(x, y)` | N/A | N/A | N/A |
| `isless(x, y)` | 判断 $x < y$ | `__hlt(x, y)` | `__hlt(x, y)` | N/A | N/A | N/A |
| `islessequal(x, y)` | 判断 $x \leq y$ | `__hle(x, y)` | `__hle(x, y)` | N/A | N/A | N/A |
| `islessgreater(x, y)` | 判断 $x < y$ 或 $x > y$ | `__hne(x, y)` | `__hne(x, y)` | N/A | N/A | N/A |
| `isunordered(x, y)` | 判断 $x$、$y$ 或两者是否为 NaN | N/A | N/A | N/A | N/A | `__nv_fp128_isunordered(x, y)` |

\* 注：标为“N/A”的数学函数对 `__half` 和 `__nv_bfloat16` 等 CUDA 扩展浮点类型无原生实现。

## 5.6.8. 非标准 CUDA 数学函数

CUDA 提供了一系列不属于 C/C++ 标准库的扩展数学函数。对于单精度与双精度函数，主机端与设备端的可用性按具体函数逐一定界。

本节给出各函数在设备端执行时的误差上界说明：

- **最大 ULP 误差定义**：指函数返回值与在*向最近值舍入、平局向偶数舍入*模式下对应精度的正确舍入结果之间，所观测到的绝对 ULP 差值上限。
- **统计说明**：下列误差上界源自大量广泛（但非穷举）的测试，因此并非绝对数学保证。

| 数学含义 | `float` | `double` |
| :--- | :--- | :--- |
| $\dfrac{x}{y}$ | `fdividef(x, y)`（仅设备端）：0 ULP，与 `x / y` 相同 | N/A |
| $10^x$ | `exp10f(x)`（2 ULP） | `exp10(x)`（1 ULP） |
| $\sqrt{x^2 + y^2 + z^2}$ | `norm3df(x, y, z)`（仅设备端，3 ULP） | `norm3d(x, y, z)`（仅设备端，2 ULP） |
| $\sqrt{x^2 + y^2 + z^2 + t^2}$ | `norm4df(x, y, z, t)`（仅设备端，3 ULP） | `norm4d(x, y, z, t)`（仅设备端，2 ULP） |
| $\sqrt{\sum_{i=0}^{\mathrm{dim}-1} p_i^{2}}$ | `normf(dim, p)`（仅设备端）：因采用存在舍入精度损失的快速算法，无法给出误差上界 | `norm(dim, p)`（仅设备端）：因采用存在舍入精度损失的快速算法，无法给出误差上界 |
| $\dfrac{1}{\sqrt{x}}$ | `rsqrtf(x)`（2 ULP） | `rsqrt(x)`（1 ULP） |
| $\dfrac{1}{\sqrt[3]{x}}$ | `rcbrtf(x)`（1 ULP） | `rcbrt(x)`（1 ULP） |
| $\dfrac{1}{\sqrt{x^2 + y^2}}$ | `rhypotf(x, y)`（仅设备端，2 ULP） | `rhypot(x, y)`（仅设备端，1 ULP） |
| $\dfrac{1}{\sqrt{x^2 + y^2 + z^2}}$ | `rnorm3df(x, y, z)`（仅设备端，2 ULP） | `rnorm3d(x, y, z)`（仅设备端，1 ULP） |
| $\dfrac{1}{\sqrt{x^2 + y^2 + z^2 + t^2}}$ | `rnorm4df(x, y, z, t)`（仅设备端，2 ULP） | `rnorm4d(x, y, z, t)`（仅设备端，1 ULP） |
| $\dfrac{1}{\sqrt{\sum_{i=0}^{\mathrm{dim}-1} p_i^{2}}}$ | `rnormf(dim, p)`（仅设备端）：因采用存在舍入精度损失的快速算法，无法给出误差上界 | `rnorm(dim, p)`（仅设备端）：因采用存在舍入精度损失的快速算法，无法给出误差上界 |
| $\cos(\pi x)$ | `cospif(x)`（1 ULP） | `cospi(x)`（2 ULP） |
| $\sin(\pi x)$ | `sinpif(x)`（1 ULP） | `sinpi(x)`（2 ULP） |
| $\sin(\pi x),\;\cos(\pi x)$ | `sincospif(x, sptr, cptr)`（1 ULP） | `sincospi(x, sptr, cptr)`（2 ULP） |
| $\Phi(x)$ | `normcdff(x)`（5 ULP） | `normcdf(x)`（5 ULP） |
| $\Phi^{-1}(x)$ | `normcdfinvf(x)`（5 ULP） | `normcdfinv(x)`（8 ULP） |
| $\mathrm{erfc}^{-1}(x)$ | `erfcinvf(x)`（4 ULP） | `erfcinv(x)`（6 ULP） |
| $e^{x^2}\mathrm{erfc}(x)$ | `erfcxf(x)`（4 ULP） | `erfcx(x)`（4 ULP） |
| $\mathrm{erf}^{-1}(x)$ | `erfinvf(x)`（2 ULP） | `erfinv(x)`（5 ULP） |
| $I_0(x)$ | `cyl_bessel_i0f(x)`（仅设备端，6 ULP） | `cyl_bessel_i0(x)`（仅设备端，6 ULP） |
| $I_1(x)$ | `cyl_bessel_i1f(x)`（仅设备端，6 ULP） | `cyl_bessel_i1(x)`（仅设备端，6 ULP） |
| $J_0(x)$ | `j0f(x)`：$\lvert x \rvert < 8$ 时 9 ULP；否则最大绝对误差 $= 2.2 \cdot 10^{-6}$ | `j0(x)`：$\lvert x \rvert < 8$ 时 7 ULP；否则最大绝对误差 $= 5 \cdot 10^{-12}$ |
| $J_1(x)$ | `j1f(x)`：$\lvert x \rvert < 8$ 时 9 ULP；否则最大绝对误差 $= 2.2 \cdot 10^{-6}$ | `j1(x)`：$\lvert x \rvert < 8$ 时 7 ULP；否则最大绝对误差 $= 5 \cdot 10^{-12}$ |
| $J_n(x)$ | `jnf(n, x)`：当 $n = 128$ 时，最大绝对误差 $= 2.2 \cdot 10^{-6}$ | `jn(n, x)`：当 $n = 128$ 时，最大绝对误差 $= 5 \cdot 10^{-12}$ |
| $Y_0(x)$ | `y0f(x)`：$\lvert x \rvert < 8$ 时 9 ULP；否则最大绝对误差 $= 2.2 \cdot 10^{-6}$ | `y0(x)`：$\lvert x \rvert < 8$ 时 7 ULP；否则最大绝对误差 $= 5 \cdot 10^{-12}$ |
| $Y_1(x)$ | `y1f(x)`：$\lvert x \rvert < 8$ 时 9 ULP；否则最大绝对误差 $= 2.2 \cdot 10^{-6}$ | `y1(x)`：$\lvert x \rvert < 8$ 时 7 ULP；否则最大绝对误差 $= 5 \cdot 10^{-12}$ |
| $Y_n(x)$ | `ynf(n, x)`：$\lvert x \rvert < n$ 时 $\lceil 2 + 2.5n \rceil$ ULP；否则最大绝对误差 $= 2.2 \cdot 10^{-6}$ | `yn(n, x)`：当 $\lvert x \rvert > 1.5n$ 时，最大绝对误差 $= 5 \cdot 10^{-12}$ |

针对 `__half`、`__nv_bfloat16` 与 `__float128`/`_Float128` 的非标准 CUDA 数学函数仅在设备代码中可用：

| 数学含义 | `__nv_bfloat16` | `__half` | `__float128` / `_Float128` |
| :--- | :--- | :--- | :--- |
| $\dfrac{1}{x}$ | `hrcp(x)`（0 ULP） | `hrcp(x)`（0 ULP） | N/A |
| $10^x$ | `hexp10(x)`（0 ULP） | `hexp10(x)`（0 ULP） | `__nv_fp128_exp10(x)`（1 ULP） |
| $\dfrac{1}{\sqrt{x}}$ | `hrsqrt(x)`（0 ULP） | `hrsqrt(x)`（0 ULP） | N/A |
| $\tanh(x)$（近似） | `htanh_approx(x)`（1 ULP） | `htanh_approx(x)`（1 ULP） | N/A |

## 5.6.9. 内建数学函数（Intrinsic Functions）

内建数学函数（Intrinsic Mathematical Functions）是对应 CUDA C 标准库数学函数的更快速、但精度更低的版本：

- 函数名称与标准库函数相同，仅添加 `__` 前缀（例如 `__sinf(x)`）。
- 仅在设备代码中可用。
- 因其映射为更少的原生硬件指令，所以执行速度更快。
- 编译选项 `--use_fast_math` 会自动将对应的 CUDA Math API 函数替换为内建数学函数。受影响函数的完整清单请参阅第 5.6.9.3 节。

### 5.6.9.1. 基本内建函数

一部分数学内建函数允许逐条显式指定舍入模式：

- 后缀 `_rn`：向最近偶数舍入（Round to nearest even）。
- 后缀 `_rz`：向零舍入（Round towards zero）。
- 后缀 `_ru`：向上（朝 $+\infty$）舍入（Round up）。
- 后缀 `_rd`：向下（朝 $-\infty$）舍入（Round down）。

`__fadd_[rn,rz,ru,rd]()`、`__dadd_[rn,rz,ru,rd]()`、`__fmul_[rn,rz,ru,rd]()` 与 `__dmul_[rn,rz,ru,rd]()` 映射为独立的加法与乘法指令，**编译器绝不会将它们合并为 `FFMA` 或 `DFMA` 指令**。与此相对，由 `*` 和 `+` 运算符生成的乘法与加法则常常被编译器合并为 `FFMA` 或 `DFMA`。

下表列出了单精度与双精度的基本浮点内建函数。所有这些函数的最大 ULP 误差均为 **0**，且完全符合 IEEE-754 标准：

| 数学含义 | `float` | `double` |
| :--- | :--- | :--- |
| $x + y$ | `__fadd_[rn,rz,ru,rd](x, y)` | `__dadd_[rn,rz,ru,rd](x, y)` |
| $x - y$ | `__fsub_[rn,rz,ru,rd](x, y)` | `__dsub_[rn,rz,ru,rd](x, y)` |
| $x \cdot y$ | `__fmul_[rn,rz,ru,rd](x, y)` | `__dmul_[rn,rz,ru,rd](x, y)` |
| $x \cdot y + z$ | `__fmaf_[rn,rz,ru,rd](x, y, z)` | `__fma_[rn,rz,ru,rd](x, y, z)` |
| $\dfrac{x}{y}$ | `__fdiv_[rn,rz,ru,rd](x, y)` | `__ddiv_[rn,rz,ru,rd](x, y)` |
| $\dfrac{1}{x}$ | `__frcp_[rn,rz,ru,rd](x)` | `__drcp_[rn,rz,ru,rd](x)` |
| $\sqrt{x}$ | `__fsqrt_[rn,rz,ru,rd](x)` | `__dsqrt_[rn,rz,ru,rd](x)` |

### 5.6.9.2. 仅限单精度的内建函数

下表列出了仅提供单精度版本的快速数学内建函数及其最大 ULP（或绝对/相对）误差：

- 最大 ULP 误差指函数返回值与在*向最近值舍入、平局向偶数舍入*模式下对应精度的正确舍入结果之间，所观测到的绝对 ULP 差值上限。
- 下列误差上界源自大量广泛（但非穷举）的测试，因此并非绝对数学保证。

| 函数名 | 数学含义 | 最大误差上界 |
| :--- | :--- | :--- |
| `__fdividef(x, y)` | $\dfrac{x}{y}$ | 当 $\lvert y \rvert \in [2^{-126}, 2^{126}]$ 时为 $2$ ULP |
| `__frsqrt_rn(x)` | $\dfrac{1}{\sqrt{x}}$ | 0 ULP |
| `__expf(x)` | $e^x$ | $2 + \lfloor \lvert 1.173 \cdot x \rvert \rfloor$ ULP |
| `__exp10f(x)` | $10^x$ | $2 + \lfloor \lvert 2.97 \cdot x \rvert \rfloor$ ULP |
| `__powf(x, y)` | $x^y$ | 由 `exp2f(y * __log2f(x))` 推导决定 |
| `__logf(x)` | $\ln(x)$ | 当 $x \in [0.5, 2]$ 时最大绝对误差 $2^{-21.41}$；否则 3 ULP |
| `__log2f(x)` | $\log_2(x)$ | 当 $x \in [0.5, 2]$ 时最大绝对误差 $2^{-22}$；否则 2 ULP |
| `__log10f(x)` | $\log_{10}(x)$ | 当 $x \in [0.5, 2]$ 时最大绝对误差 $2^{-24}$；否则 3 ULP |
| `__sinf(x)` | $\sin(x)$ | 当 $x \in [-\pi, \pi]$ 时最大绝对误差 $2^{-21.41}$；区间外误差更大 |
| `__sin2pif(x)` | $\sin(2\pi x)$ | 当 $x \in [-1, 1]$ 时最大绝对误差 $2^{-20}$；区间外误差更大 |
| `__cosf(x)` | $\cos(x)$ | 当 $x \in [-\pi, \pi]$ 时最大绝对误差 $2^{-21.41}$；区间外误差更大 |
| `__cos2pif(x)` | $\cos(2\pi x)$ | 当 $x \in [-1, 1]$ 时最大绝对误差 $2^{-19.9}$；区间外误差更大 |
| `__sincosf(x, sptr, cptr)` | $\sin(x),\;\cos(x)$ | 各分量分别与 `__sinf(x)`、`__cosf(x)` 相同 |
| `__sincos2pif(x, sptr, cptr)` | $\sin(2\pi x),\;\cos(2\pi x)$ | 各分量分别与 `__sin2pif(x)`、`__cos2pif(x)` 相同 |
| `__tanf(x)` | $\tan(x)$ | 由 `__sinf(x) * (1 / __cosf(x))` 推导决定 |
| `__tanhf(x)` | $\tanh(x)$ | 最大相对误差 $2^{-11}$；即便开启 `-ftz=true` 编译选项，次规格化结果也不会被刷新为零 |

### 5.6.9.3. `--use_fast_math` 的影响

`nvcc` 编译选项 `--use_fast_math` 会自动将设备代码中调用的一部分 CUDA Math API 函数替换为对应的快速内建函数。请注意，CUDA C++ 标准库数学函数（`cuda::std::`）同样受此标志影响。关于用内建函数替换标准库函数带来的后果，请参阅第 5.6.9 节。

> **工程建议**：更稳健的做法是仅在性能收益确有价值、且能够接受精度下降与特殊边界行为变化的局部位置，显式、有选择地将标准数学函数替换为内建版本，而非在全局盲目开启 `--use_fast_math`。

下表列出了受 `--use_fast_math` 自动替换影响的完整设备函数映射清单：

| 设备端标准函数 | 替换后的内建函数 |
| :--- | :--- |
| `x / y`、`fdividef(x, y)` | `__fdividef(x, y)` |
| `sinf(x)` | `__sinf(x)` |
| `cosf(x)` | `__cosf(x)` |
| `tanf(x)` | `__tanf(x)` |
| `sincosf(x, sptr, cptr)` | `__sincosf(x, sptr, cptr)` |
| `logf(x)` | `__logf(x)` |
| `log2f(x)` | `__log2f(x)` |
| `log10f(x)` | `__log10f(x)` |
| `expf(x)` | `__expf(x)` |
| `exp10f(x)` | `__exp10f(x)` |
| `powf(x, y)` | `__powf(x, y)` |
| `tanhf(x)` | `__tanhf(x)` |

## 5.6.10. 参考文献

- IEEE 754-2019 Standard for Floating-Point Arithmetic.
- Jean-Michel Muller. *On the definition of ulp(x)*. INRIA/LIP research report, 2005.
- Nathan Whitehead, Alex Fit-Florea. *Precision & Performance: Floating Point and IEEE 754 Compliance for NVIDIA GPUs*. NVIDIA Report, 2011.
- David Goldberg. *What every computer scientist should know about floating-point arithmetic*. ACM Computing Surveys, March 1991.
- David Monniaux. *The pitfalls of verifying floating-point computations*. ACM Transactions on Programming Languages and Systems, May 2008.
- Peter Dinda, Conor Hetland. *Do Developers Understand IEEE Floating Point?*. IEEE International Parallel and Distributed Processing Symposium (IPDPS), 2018.
