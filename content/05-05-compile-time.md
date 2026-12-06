本节介绍用于测量和诊断编译时间瓶颈的技术、用于优化编译速度的编译选项（Compilation Flags），以及用于缩短 CUDA 代码编译时间的源代码重构策略。

## 5.5.1 引言

解决编译时间问题的推荐工作流程如下图所示：

![测量与缩减编译时间的推荐工作流：先通过编译时间测量（编译器视角 `-time`、源码视角火焰图 `-fdevice-time-trace` 或 Compile Time Advisor）定位瓶颈，再依次尝试编译选项调优与源码级重构，并持续迭代验证直至满足目标](/assets/images/workflow.png)

测量编译时间主要有两种视角：**以编译器为中心（Compiler-Centric）**和**以源码为中心（Source-Centric）**。在以编译器为中心的视角下，`nvcc` / `NVRTC` 提供的 `-time` 选项会报告各个编译阶段（例如语法解析器、优化器）的耗时分布。在以源码为中心的视角下，用户可以生成**编译时间火焰图（Compile Time Flame Chart）**，按源码元素（例如头文件和模板实例化）对编译耗时进行细粒度拆解。

此外，**Compile Time Advisor（CTAdvisor）** 工具能够按源码元素汇总编译时间，并给出可用于缩短编译时间的适用编译选项建议。编译时间优化通常是一个迭代过程：不断定位并消除当前的下一个主要编译瓶颈，直至整体编译时间达到预期。

本章其余部分将详细介绍如何测量编译时间、各类可用的编译选项，以及用于缩短编译时间的源代码修改策略。

## 5.5.2 编译时间测量

### 5.5.2.1 使用 `-time` 选项

`nvcc` 和 `NVRTC` 均支持使用 `-time <filename>` 选项测量编译流程中每个阶段的耗时。测量结果会追加写入指定文件的末尾。

**示例**：

以下是使用 `-time` 选项由 `NVRTC` 生成的输出样例：

```text
File name, phase name, metric, unit
j4.cu.ptx, CUDA C++ Frontend, 30, ms
j4.cu.ptx, NVVM Optimizer, 1000, ms
j4.cu.ptx, PTX Translation, 14, ms
```

按阶段拆分的耗时报告能够直接指明优化编译时间的潜在方向。在上述示例中，**NVVM Optimizer** 阶段占据了绝大多数编译耗时，因此可以通过调整已知能够加速 NVVM 编译的选项（例如 `--split-compile`）来尝试缩短编译时间。

### 5.5.2.2 使用编译火焰图（`-fdevice-time-trace`）

对于许多程序而言，修改源代码往往比单纯添加编译选项能带来更显著的编译时间缩减。为了明确需要进行哪些源码改动，我们首先需要获知哪些源码元素消耗了最多的编译时间。**火焰图（Flame Chart）** 提供了将编译耗时关联到具体源码元素（例如模板实例化）的图形化视图。调用 `nvcc` 或 `NVRTC` 时传入 `-fdevice-time-trace <filename>` 选项即可生成设备端编译火焰图。该选项会输出一个遵循通用性能剖析规范 **“Trace Event”** 格式的 `.json` 文件，可以直接在 **Perfetto** 追踪查看器（`https://ui.perfetto.dev/`）中打开并交互分析。

借助编译火焰图，开发者可以可视化整个编译流程的端到端时间线，全面覆盖以下主要阶段：

- 预处理（Preprocessing）
- 主机代码与设备代码编译（Host and device code compilation）
- 设备端链接（Device linking）
- 二进制文件生成（Binary generation）

这种全局视角对于理解各编译阶段之间的交互关系及其对总编译时间的贡献至关重要。通过审视这一可视化时间线，你可以识别主导整体耗时的瓶颈阶段，判断延迟究竟源自特定的代码结构还是编译器管线本身，并据此确定优化的优先级。

**示例 1（多目标架构编译）**：

![面向多目标架构（compute_90、compute_100）的编译火焰图，展示了不同架构依次编译且前端阶段占用显著耗时的时间线](/assets/images/compilation_flame_chart.png)

该火焰图展示了针对多个目标架构（`compute_90`、`compute_100`）的编译过程，且前端阶段消耗了显著时间。通过允许 `nvcc` 使用多线程执行编译（`-threads N`），可以使多个目标架构的编译彼此重叠，从而缩短整体编译时间。

火焰图同样可以用于定位耗时严重的头文件与模板实例化。

**示例 2（递归模板实例化）**：

![展示深层递归模板实例化（recursiveTree）的编译火焰图，堆叠调用帧直观暴露了模板展开导致的编译耗时膨胀](/assets/images/template_instantiation_flame_chart.png)

图中 `recursiveTree` 类存在深层嵌套的模板实例化。在此类场景下，重构代码以避免过度模板实例化即可有效改善整体编译时间。

关于使用编译时间火焰图的更多细节，请参阅 NVIDIA 官方技术博客的相关文章。

### 5.5.2.3 使用 Compile Time Advisor

**Compile Time Advisor** 是 CUDA Toolkit 内置的命令行工具。它读取 `nvcc` / `NVRTC` 通过 `--fdevice-time-trace`（`-fdevice-time-trace`）选项生成的 `.json` 追踪文件，并将编译时间诊断结果与优化建议汇总输出到一个文本文件中。

目前，Compile Time Advisor 提供五类诊断建议：

| 建议类别（Advice） | 说明 |
| --- | --- |
| **Expensive Templates（高开销模板）** | 识别实例化耗时最长的模板函数/模板类，并报告其具体实例化次数。 |
| **Expensive Headers（高开销头文件）** | 识别包含（`#include`）耗时最长的头文件，并进一步拆分统计处理每个子头文件所消耗的时间。 |
| **Parallelizable Compilation（可并行化编译）** | 检查源文件是否在针对多架构编译（存在多个 `-gencode` 目标）的同时未启用 `--threads` 选项（启用 `--threads` 可重叠各架构编译并缩短总编译时间）。 |
| **Split Compilation（拆分编译）** | 识别优化阶段耗时过高的源文件，这类文件通常可以受益于 `--split-compile` 选项以并行执行优化。 |
| **Compile Time Breakdown（编译时间分解）** | 将每个翻译单元（Translation Unit）的编译时间按编译阶段拆解，列出耗时最长的源文件，帮助定位具体的瓶颈阶段。 |

以下是一份 Compile Time Advisor 输出样例（已节选，仅展示 “Expensive Templates” 与 “Expensive Headers” 两部分建议）：

```text
//-------------------------------------------------------------
Trace file loading is complete
***********************************************
Start expensive template advisor
Top template functions/classes by instantiation time:
  [0.00s]: (2 times in 2 files) std::__detail::__hyperg
    [0.00s]: (1 times in 1 files) std::__detail::__hyperg<float>(float, float, float, float)
      [0.00s]: (1x) saxpy.cu, recursively instantiates 12 templates with max depth 5
…
***********************************************
Start expensive headers advisor
Top header files by include processing time:
 [0.05s]: (1 times in 1 files) /usr/local/cuda-13.0/bin/../targets/x86_64-linux/include/cuda_runtime.h
    Processing this header itself takes 0.00s (1.65%)
    includes /usr/local/cuda-13.0/bin/../targets/x86_64-linux/include/crt/common_functions.h (1x) taking 0.03s (58.73%)
…
//-------------------------------------------------------------
```

关于该工具的详细用法，请参阅 Compile Time Advisor 官方文档。

## 5.5.3 用于缩短编译时间的编译选项

借助上一节介绍的测量方法，我们可以定位影响编译时间的具体编译阶段和程序特征，随后即可针对性地试验本节介绍的各类编译选项以缩短编译耗时。

下表汇总了全部可用选项：

| 选项（Flag） | 说明 | 支持的工具 | 典型使用场景 | 对运行期性能的影响 |
| --- | --- | --- | --- | --- |
| `--threads <N>` | 指定并发编译线程数。 | `nvcc` | 使用 `--gencode` 进行多架构编译。 | 无（None） |
| `--split-compile <N>` | 指定用于并发优化的线程数。 | `nvcc`, `nvrtc`, `nvlink`, `nvJitLink`, `ptxas` | 包含多个核函数或未内联设备函数的翻译单元。 | 极小（Minimal） |
| `--split-compile-extended <N>` | 指定用于并发优化的线程数；更激进的拆分编译形式，仅限 LTO 模式。 | `nvcc`, `nvrtc`, `nvlink`, `nvJitLink` | LTO（链接时优化）处理阶段，且可接受一定程度的运行期性能下降。 | 视程序而定（Program-dependent） |
| `--Ofast-compile <min/mid/max>` | 指定设备端快速编译优化等级。 | `nvcc`, `nvrtc`, `nvlink`, `nvJitLink`, `ptxas` | 以轻微到显著的运行期耗时增加换取大幅度的编译时间节省。 | 视程序而定（Program-dependent） |
| `--gen-opt-lto` | 在保存 LTO-IR 之前先运行 NVVM 优化器。 | `nvcc`, `nvrtc` | 各 LTO-IR 片段基本自包含；将优化开销从运行期前移至构建期。 | 视程序而定（Program-dependent） |
| `--pch` / `--use-pch` | 预编译头文件（Precompiled Header）支持，包括自动模式（`-pch`）与显式模式（`-use-pch`）。 | `nvrtc` | 编译多个共享公共头文件前缀的程序，且前端（解析）耗时构成瓶颈。注意：该选项会强制前端串行化，因此可能影响并发调用 NVRTC 时的扩展性。 | 无（None） |
| `--minimal` | 禁用部分极少使用的语言特性。 | `nvrtc` | 前端耗时成为瓶颈；在现代机器上可节省数十毫秒量级的固定开销。 | 无（None） |
| `--opt-level <N>` | 设置 `ptxas` 的优化等级。 | `ptxas` | 以显著的运行期耗时增加换取更快的编译速度。 | 视程序而定（Program-dependent） |
| `--allow-expensive-optimizations=false` | 禁用高开销的激进优化。 | `ptxas` | 以潜在显著的运行期耗时增加换取更快的编译速度。 | 视程序而定（Program-dependent） |
| `--register-usage-level <N>` | 控制影响寄存器使用量的优化激进程度。 | `ptxas` | 以潜在显著的运行期耗时增加换取更快的编译速度。 | 视程序而定（Program-dependent） |
| `--jobserver` | 启用 GNU Jobserver 协议支持。 | `nvcc`, `ptxas` | 避免过度订阅（Oversubscribe）系统 CPU 核心数。 | 无（None） |

下面按类别对各个选项进行详细说明。

### 5.5.3.1 并发编译选项

#### 5.5.3.1.1 Threads（多线程架构编译）

`--threads <N>`（简写 `-t`）

**说明**

指定针对多架构进行编译时允许并行创建的最大线程数。如果 `<N>` 为 `1`，或仅针对单一架构编译，该选项将被忽略。如果 `<N>` 为 `0`，线程数将自动设为当前机器的 CPU 核心数。

**支持工具**

`nvcc`

**适用场景**

- CUDA 源文件通过 `-gencode` 选项针对多个目标架构进行编译。此时不同目标架构的编译任务可以在不同线程上重叠执行，从而缩短整体编译时间。

在使用 GNU Make 或 Ninja 构建系统时，建议配合 `--jobserver` 选项使用，以避免过度订阅系统的 CPU 核心数。

**对运行期性能的影响**

**无** —— 该选项不会改变所生成机器码的质量。

#### 5.5.3.1.2 Split Compile（拆分并发编译）

`--split-compile <N>`（简写 `-split-compile`）

**说明**

指定在执行编译器优化时允许使用的最大并发线程数。如果 `<N>` 为 `1`，该选项将被忽略。如果 `<N>` 为 `0`，线程数将自动设为当前机器的 CPU 核心数。

**支持工具**

`nvcc`、`nvrtc`、`nvlink`、`nvJitLink`、`ptxas`

**适用场景**

- NVVM 或 PTXAS 编译阶段构成了编译时间瓶颈。
- 代码中包含多个核函数（Kernel）或未被内联的设备函数（Non-inlined Device Functions）。

编译器优化器将使用指定数量的线程按函数粒度并发执行优化。在使用 GNU Make 或 Ninja 构建系统时，建议配合 `--jobserver` 选项使用，以避免过度订阅系统的 CPU 核心数。

**对运行期性能的影响**

**极小** —— 在绝大多数情况下，该选项不会影响所生成设备机器码的质量。

#### 5.5.3.1.3 Extended Split Compile（扩展拆分并发编译）

`--extended-split-compile <N>` / `--split-compile-extended <N>`（注：官方文档正文中写作 `--extended-split-compile <N> (-split-compile)`，汇总表及实际命令行界面为 `--split-compile-extended <N>`）

**说明**

指定在 LTO（链接时优化）模式下执行编译器优化时允许使用的最大并发线程数。如果 `<N>` 为 `1`，该选项将被忽略。如果 `<N>` 为 `0`，线程数将自动设为当前机器的 CPU 核心数。

该选项是更激进形式的拆分编译，可能会影响编译后二进制文件的运行期性能，且**仅在 LTO 模式下可用**。

**支持工具**

`nvcc`、`nvrtc`、`nvlink`、`nvJitLink`

**适用场景**

- 已开启 LTO 优化。
- NVVM 处理阶段成为编译瓶颈。
- 可以容忍程序运行期耗时的潜在增加。

在使用 GNU Make 或 Ninja 构建系统时，建议配合 `--jobserver` 选项使用，以避免过度订阅系统的 CPU 核心数。

**对运行期性能的影响**

**视程序而定** —— 对于大部分代码均已内联的核函数，其运行期性能影响可能微乎其微。

#### 5.5.3.1.4 Jobserver（GNU 任务调度服务器支持）

`--jobserver`（简写 `-jobserver`）

**说明**

启用 GNU Make Jobserver 协议支持。GNU Jobserver 协议同时受到 GNU Make 和 Ninja 构建系统的支持。当同时使用并发编译选项（`--threads` / `--split-compile` / `--extended-split-compile`）与构建系统的并发构建命令（例如 GNU Make 的 `-j` 选项）时，该选项能够防止 CPU 核心被过度订阅。

**支持工具**

`nvcc`、`ptxas`

**适用场景**

- 构建过程使用 GNU Make 或 Ninja，并启用了并发构建（例如 GNU Make 的 `-j` 选项）。
- 同时启用了并发编译选项（`--threads` / `--split-compile` / `--extended-split-compile`）。

**对运行期性能的影响**

**无** —— 该选项不会改变所生成机器码的质量。

### 5.5.3.2 NVRTC 专用选项

#### 5.5.3.2.1 预编译头文件（Precompiled Headers）

`--pch`（简写 `-pch`）

`--use-pch <filename>`（简写 `-use-pch`）

**说明**

启用自动预编译头文件（PCH）模式（`-pch`）或显式 PCH 模式（`--use-pch`）。具体细节与示例代码请参阅 NVRTC 官方文档。

**支持工具**

`nvrtc`

**适用场景**

- 需要编译多个 NVRTC 程序，且这些程序共享相同的头文件包含前缀，例如：

```cpp
#include "foo.h"
#include "bar.h"
```

- 前端编译耗时占比较大。

**注意**：使用预编译头文件会导致前端处理过程**串行化**。如果有多个主机线程正在并发调用 NVRTC，这将对并行扩展性产生负面影响；随着并发 NVRTC 调用数量的增加，该负面效应会更加显著。在这种高并发场景下，应当测试关闭 PCH 以消除扩展性瓶颈。

**对运行期性能的影响**

**无** —— 该选项不会改变所生成机器码的质量。

#### 5.5.3.2.2 精简模式（Minimal）

`--minimal`（简写 `-minimal`）

**说明**

省略部分语言特性，以缩短小型程序的编译时间。具体而言，以下特性将被省略：

- 纹理（Texture）与表面（Surface）函数及其关联类型，例如 `cudaTextureObject_t`。
- 由 `cudadevrt` 设备代码库提供的 CUDA Runtime 函数，通常以 `cuda` 为前缀，例如 `cudaMalloc`。
- 从设备代码中启动核函数（设备端动态并行）。
- 由 `cuda/tools/cudart/driver_types.h` 提供的与 CUDA Runtime 及 Driver API 相关的类型与宏，通常以 `cuda` 为前缀，例如 `cudaError_t`。

**支持工具**

`nvrtc`

**适用场景**

- 源码规模较小的程序，且前端处理耗时占比显著。
- 可削减编译器中的部分固定开销（注：官方文档此处写为“通常可节省数十微秒量级”，前文汇总表标注为“现代机器上数十毫秒量级”）。

**对运行期性能的影响**

**无** —— 该选项不会改变所生成机器码的质量。

### 5.5.3.3 PTXAS 专用选项

`--opt-level <N>`（简写 `-O`）

`--allow-expensive-optimizations=false`（简写 `-allow-expensive-optimizations`）

`--register-usage-level <0...10>`（简写 `-regUsageLevel`）

**说明**

这些选项用于控制 `ptxas` 优化器的行为：

- `--opt-level` 设置总体优化等级（默认值为 `3`）。
- `--allow-expensive-optimizations=false` 关闭编译耗时极高的优化 Pass（默认在优化等级 $\ge 2$ 时自动开启）。
- `--register-usage-level` 控制针对寄存器使用率的优化激进程度。取值越高，编译器会越激进地优化源码，以消耗更多寄存器为代价换取所生成代码性能的潜在提升（默认值为 `5`）。

**支持工具**

`ptxas`

**适用场景**

- PTX 编译（汇编与寄存器分配）构成了编译时间瓶颈。
- 实测的运行期性能损耗处于可接受范围内。

**对运行期性能的影响**

**视程序而定** —— 应当对不同选项组合进行实验，权衡实测的编译加速比与运行期耗时增幅，以找到可接受的平衡点。

### 5.5.3.4 其他通用选项

#### 5.5.3.4.1 快速编译（Fast Compile）

`--Ofast-compile <level>`（简写 `-Ofc`）

**说明**

指定设备代码的快速编译等级，通过在不同层级上禁用部分优化 Pass，来权衡编译速度与运行期性能。

可选等级包括：

- `max`：专注于最快的编译速度，禁用大量优化。
- `mid`：在编译时间与运行期性能之间取得平衡，禁用高开销的优化。
- `min`：对编译时间和运行期性能的影响均较为温和，仅削减部分高开销优化。
- `0`：禁用快速编译模式。

该选项默认处于关闭状态。

**支持工具**

`nvcc`、`nvrtc`、`nvlink`、`nvJitLink`、`ptxas`

**适用场景**

- 编译时间比峰值运行期性能更重要（例如：在面向用户的交互场景中，先执行一次快速初始编译以降低首帧延迟，同时在后台异步执行完整优化的慢速编译）。

**对运行期性能的影响**

**视程序而定** —— 应当测试不同等级，权衡编译加速比与运行期耗时变化以找到合适的折中方案。

#### 5.5.3.4.2 预优化 LTO-IR（Optimized LTO-IR）

`--gen-opt-lto`（简写 `-gen-opt-lto`）

**说明**

默认情况下，`nvcc` 和 `NVRTC` 会生成**未经过优化的 LTO-IR** 代码，直到所有 LTO-IR 片段被链接到一起之后，才会运行 NVVM 优化器。然而，对于使用 `nvJitLink` 库在**运行期在线（Online）**链接 LTO-IR 片段并生成机器码的工作流而言，在线运行完整 NVVM 优化器所带来的构建时间开销可能会非常显著。

作为替代方案，可以使用该选项指示 `nvcc` 和 `NVRTC` 在输出 LTO-IR 之前就先对其运行 NVVM 优化器 Pass。这使得一部分优化开销得以从在线链接阶段前移到离线的 LTO-IR 生成阶段，从而缩短整体的在线处理时间。

**注意**：该选项会导致优化器执行两次（一次在 LTO-IR 生成阶段，另一次在各 LTO-IR 片段完成链接之后），因此最终生成的机器码可能与默认 LTO-IR 处理模式（将所有优化推迟至链接后统一执行）有所差异。

**支持工具**

`nvcc`、`nvrtc`

**适用场景**

- 工作流使用 `nvJitLink` 库进行在线 LTO-IR 链接。
- 参与链接的各 LTO-IR 片段基本自包含，彼此之间仅存在粗粒度交互（例如 FFT 流水线的不同阶段）。在这种情况下，离线优化器可以对每个片段进行充分优化，从而大幅减少在线链接完成后 NVVM 优化器所需承担的工作量。
- 反之，如果各 LTO 片段之间存在细粒度交互，离线优化器在孤立处理单个 LTO-IR 片段时难以实施有效优化，导致大部分优化工作仍不得不留待在线优化器阶段完成。
- 如前所述，执行两次优化可能会改变最终生成的机器码，因此务必验证生成代码的运行期性能未出现意外退化。

**对运行期性能的影响**

**视程序而定** —— 需通过实测确认运行期性能影响是否在可接受范围内。

## 5.5.4 用户代码与工作流改造

本节讨论如何通过调整用户源代码和编译器调用方式来加快编译速度。

### 5.5.4.1 移除未使用的头文件

在大型软件项目中，每个翻译单元通常都会包含一组公共的头文件“前缀”。例如，部分机器学习框架在动态生成 NVRTC 代码时，会无条件包含定义 `__half` 和 `__bfloat16` 类型的 CUDA C++ 头文件，即便生成的 NVRTC 程序中根本没有用到这些类型：

```cpp
#include <cuda_fp16.h>
#include <cuda_bf16.h>
/* other includes */
```

不幸的是，这类头文件内部包含海量内联 `__device__` 函数，会显著增加前端语法解析耗时。

**优化操作**：

查看 `-time` 选项报告的分阶段编译耗时；或者使用 `-fdevice-time-trace` 生成编译时间追踪文件并运行 Compile Time Advisor，检查报告中的 **“Expensive Headers Advisor”** 以定位高开销头文件，同时检查 **“Compile Time Breakdown Advisor”** 以确认前端处理耗时是否占据主导。

随后移除未使用的头文件及冗余样板代码（例如未使用的类型定义、静态/内联辅助函数）。

### 5.5.4.2 避免过度使用 `__forceinline__` 函数

总体而言，CUDA 编译器本就会非常激进地执行函数内联，因为内联能够解锁诸如“将局部变量提升至寄存器”等关键优化。而使用 `__forceinline__` 标注函数，则会强制编译器无视自身的内联启发式策略，竭尽全力内联目标函数。

然而，不加甄别地强行内联会引发严重的代码膨胀（Code Explosion），导致 NVVM 优化与 PTX 翻译阶段的耗时急剧上升。

**优化操作**：

- 尽可能避免使用 `__forceinline__` 标注，交由编译器自身的启发式算法决定是否内联。
- 对预期不会被频繁调用的冷路径函数显式添加 `__noinline__` 标注。

**示例**：

```cpp
__device__ int  large_func(int in) { ... } // a large function
__device__ void parent() {
  #pragma unroll
  for (int i = 0; i < 100; ++i) {
    if (unlikely_condition) {
          result += large_func(i); // <- Code explosion due
                                    // to inlining "large_func"
        }
      }
    }
```

- 在上述示例中，`large_func()` 的调用实际很少发生，但由于外层循环标注了 `#pragma unroll`，循环展开叠加 `large_func` 的内联会导致严重的代码体积膨胀。
- 将 `large_func` 标注为 `__noinline__` 即可解决此处的编译时间问题。

### 5.5.4.3 避免过度循环展开

通常情况下，完全展开循环边界已知的循环能够生成更优化的机器码。然而，过于激进的循环展开会大幅增加送入 NVVM 和 PTXAS 优化器的代码量，从而导致编译速度显著变慢。

**优化操作**：

- 在最外层循环上使用 `#pragma unroll 1` 禁用循环展开，并实测其对运行期性能的影响。在许多场景下，由此获得的编译时间大幅缩短完全值得付出微小的运行期开销。
- 在排查此类循环时，应重点关注**数组索引表达式依赖于输入数据或线程 ID** 的最外层循环；这类循环尤其适合禁用展开（因为即使完全展开循环，这些数组也无法被提升至寄存器）。

**示例**：

```cpp
int arr[32]{};

#pragma unroll    // problematic unroll for compile time
for(int i = 0; i < 32; ++i) {
  arr[i%threadIdx.x] = large_func(i); // runtime dependent
                                      // index
}
...
#pragma unroll
for (int i = 0; i < 32; ++i) {
  result[i] = arr[i];
}
```

- 在此示例中，展开第一个循环会导致 `large_func()` 在展开后的循环体中被多次内联，引发代码爆炸。但由于数组 `arr` 的索引表达式依赖运行时线程 ID（`i%threadIdx.x`），即便展开循环体，也无法将 `arr` 的元素提升至寄存器，数组依然只能驻留在局部内存（Local Memory）中。
- 因此，使用 `#pragma unroll 1` 禁用该循环的展开可以显著加快编译速度，同时几乎不会引起可察觉的运行期性能下降。

### 5.5.4.4 并发调用 NVRTC 与 nvJitLink

在部分应用场景下，用户代码可能需要通过 NVRTC 和 nvJitLink 编译大量 CUDA C++ 程序，例如在处理深度学习模型的计算图时，图中的每个算子节点都对应一个独立的 CUDA C++ 核函数。

**优化操作**：

使用多个主机线程为不同的程序**并发调用** NVRTC（或 nvJitLink），以降低整体编译耗时。

### 5.5.4.5 谨慎使用 `llvm::SplitModule()` 进行模块切分

- 为了获得较高的编译吞吐量，部分基于 LLVM 的客户端（例如 `openxla/xla`）会选择将 LLVM IR 代码切分为多个独立的 LLVM 模块，随后使用多个线程并发处理每个模块，以并行生成 PTX 与 GPU 机器码。
- 如果你在并发编译中发现加速比不佳，应检查切分后的模块是否负载均匀——不应出现少数模块体积远大于其他模块的情况，否则负责这些大模块的编译线程将拖慢整体完成时间。例如，当使用 `llvm::SplitModule()` 进行切分时，如果多个核函数同时调用了同一个公共设备函数，那么这些核函数连同该公共设备函数都会被划分到**同一个分区（Partition）**中，导致无法并行。

**优化操作**：

一种可行的解决方案是在调用 `llvm::SplitModule()` **之前先执行激进内联（Aggressive Inlining）**——这样可以使各个核函数不再调用其他共享函数，从而让 `llvm::SplitModule()` 能够顺利将这些核函数拆入彼此独立的模块，实现高效的并发编译。

**示例**：

```cpp
__device__  static int get() { /* some code */ }
 __global__ void kernel1(int *ptr) { *ptr = get(); }
 __global__ void kernel2(int *ptr) { *ptr = get()+1; }
```

在上述代码中，`llvm::SplitModule()` 很可能会将所有函数放入同一个模块中，导致无法进行并发编译。如果在调用 `llvm::SplitModule()` 之前先执行内联，`get()` 会被分别内联进 `kernel1()` 和 `kernel2()` 中，此后 `kernel1()` 与 `kernel2()` 即可被分配到不同的分区，实现真正的并发编译。
