`nvcc` 依据以下标准规范处理 CUDA 与设备端（device）代码：

- **C++03**（ISO/IEC 14882:2003），编译选项 `--std=c++03`。
- **C++11**（ISO/IEC 14882:2011），编译选项 `--std=c++11`。
- **C++14**（ISO/IEC 14882:2014），编译选项 `--std=c++14`。
- **C++17**（ISO/IEC 14882:2017），编译选项 `--std=c++17`。
- **C++20**（ISO/IEC 14882:2020），编译选项 `--std=c++20`。
- **C++23**（ISO/IEC 14882:2024），编译选项 `--std=c++23`。

向 `nvcc` 传递 `-std=c++<version>` 标志会启用对应版本的全部 C++ 语言特性，并同步以对应的 C++ 方言选项调用主机端（host）预处理器、编译器和链接器。

编译器支持上述受支持标准中的所有语言特性，但须遵守下文各节中列出的限制条件。

## 5.3.1. C++11 语言特性

| 语言特性（Language Feature） | C++11 提案（Proposal） | NVCC/CUDA Toolkit 7.x |
| --- | --- | --- |
| 右值引用（Rvalue references） | N2118 | ✅ |
| 面向 `*this` 的右值引用（Rvalue references for `*this`） | N2439 | ✅ |
| 使用右值初始化类对象（Initialization of class objects by rvalues） | N1610 | ✅ |
| 非静态数据成员初始化器（Non-static data member initializers） | N2756 | ✅ |
| 可变参数模板（Variadic templates） | N2242 | ✅ |
| 扩展可变参数模板的模板模板参数（Extending variadic template template parameters） | N2555 | ✅ |
| 初始化列表（Initializer lists） | N2672 | ✅ |
| 静态断言（Static assertions） | N1720 | ✅ |
| `auto` 类型变量（`auto`-typed variables） | N1984 | ✅ |
| 多声明符 `auto`（Multi-declarator `auto`） | N1737 | ✅ |
| 移除作为存储类说明符的 `auto`（Removal of auto as a storage-class specifier） | N2546 | ✅ |
| 新函数声明符语法（New function declarator syntax） | N2541 | ✅ |
| Lambda 表达式（Lambda expressions） | N2927 | ✅ |
| 表达式的声明类型（Declared type of an expression） | N2343 | ✅ |
| 不完整返回类型（Incomplete return types） | N3276 | ✅ |
| 右尖括号（Right angle brackets） | N1757 | ✅ |
| 函数模板的默认模板实参（Default template arguments for function templates） | DR226 | ✅ |
| 解决表达式的 SFINAE 问题（Solving the SFINAE problem for expressions） | DR339 | ✅ |
| 别名模板（Alias templates） | N2258 | ✅ |
| 外部模板（Extern templates） | N1987 | ✅ |
| 空指针常量（Null pointer constant） | N2431 | ✅ |
| 强类型枚举（Strongly-typed enums） | N2347 | ✅ |
| 枚举的前向声明（Forward declarations for enums） | N2764 DR1206 | ✅ |
| 标准化属性语法（Standardized attribute syntax） | N2761 | ✅ |
| 广义常量表达式（Generalized constant expressions） | N2235 | ✅ |
| 对齐支持（Alignment support） | N2341 | ✅ |
| 条件支持行为（Conditionally-supported behavior） | N1627 | ✅ |
| 将未定义行为转为可诊断错误（Changing undefined behavior into diagnosable errors） | N1727 | ✅ |
| 委托构造函数（Delegating constructors） | N1986 | ✅ |
| 继承构造函数（Inheriting constructors） | N2540 | ✅ |
| 显式转换运算符（Explicit conversion operators） | N2437 | ✅ |
| 新字符类型（New character types） | N2249 | ✅ |
| Unicode 字符串字面量（Unicode string literals） | N2442 | ✅ |
| 原始字符串字面量（Raw string literals） | N2442 | ✅ |
| 字面量中的通用字符名（Universal character names in literals） | N2170 | ✅ |
| 用户定义字面量（User-defined literals） | N2765 | ✅ |
| 标准布局类型（Standard Layout Types） | N2342 | ✅ |
| 默认函数（Defaulted functions） | N2346 | ✅ |
| 删除函数（Deleted functions） | N2346 | ✅ |
| 扩展友元声明（Extended friend declarations） | N1791 | ✅ |
| 扩展 `sizeof`（Extending `sizeof`） | N2253 DR850 | ✅ |
| 内联命名空间（Inline namespaces） | N2535 | ✅ |
| 无限制联合体（Unrestricted unions） | N2544 | ✅ |
| 局部与未命名类型作为模板实参（Local and unnamed types as template arguments） | N2657 | ✅ |
| 基于范围的 `for` 循环（Range-based for） | N2930 | ✅ |
| 显式 `virtual` 覆写（Explicit `virtual` overrides） | N2928 N3206 N3272 | ✅ |
| 垃圾回收与基于可达性的泄漏检测最小支持（Minimal support for garbage collection and reachability-based leak detection） | N2670 | ❌ |
| 允许移动构造函数抛出异常 `[noexcept]`（Allowing move constructors to throw `[noexcept]`） | N3050 | ✅ |
| 定义移动特殊成员函数（Defining move special member functions） | N3053 | ✅ |
| **并发特性（Concurrency）** | | |
| 序列点（Sequence points） | N2239 | ❌ |
| 原子操作（Atomic operations） | N2427 | ❌ |
| 强比较并交换（Strong Compare and Exchange） | N2748 | ❌ |
| 双向栅栏（Bidirectional Fences） | N2752 | ❌ |
| 内存模型（Memory model） | N2429 | ❌ |
| 数据依赖序：原子操作与内存模型（Data-dependency ordering: atomics and memory model） | N2664 | ❌ |
| 异常传播（Propagating exceptions） | N2179 | ❌ |
| 允许在信号处理函数中使用原子操作（Allow atomics use in signal handlers） | N2547 | ❌ |
| 线程局部存储（Thread-local storage） | N2659 | ❌ |
| 并发环境下的动态初始化与析构（Dynamic initialization and destruction with concurrency） | N2660 | ❌ |
| **C++11 中的 C99 特性（C99 Features in C++11）** | | |
| `__func__` 预定义标识符（`__func__` predefined identifier） | N2340 | ✅ |
| C99 预处理器（C99 preprocessor） | N1653 | ✅ |
| `long long` | N1811 | ✅ |
| 扩展整型（Extended integral types） | N1988 | ❌ |

## 5.3.2. C++14 语言特性

| 语言特性（Language Feature） | C++14 提案（Proposal） | NVCC/CUDA Toolkit 9.x |
| --- | --- | --- |
| 调整特定 C++ 上下文转换（Tweak to certain C++ contextual conversions） | N3323 | ✅ |
| 二进制字面量（Binary literals） | N3472 | ✅ |
| 带推导返回类型的函数（Functions with deduced return type） | N3638 | ✅ |
| 广义 Lambda 捕获（初始化捕获，Generalized lambda capture / init-capture） | N3648 | ✅ |
| 泛型（多态）Lambda 表达式（Generic / polymorphic lambda expressions） | N3649 | ✅ |
| 变量模板（Variable templates） | N3651 | ✅ |
| 放宽 `constexpr` 函数的限制（Relaxing requirements on constexpr functions） | N3652 | ✅ |
| 成员初始化器与聚合体（Member initializers and aggregates） | N3653 | ✅ |
| 明确内存分配语义（Clarifying memory allocation） | N3664 | ❌ |
| 带大小的内存释放（Sized deallocation） | N3778 | ❌ |
| `[[deprecated]]` 属性（`[[deprecated]]` attribute） | N3760 | ✅ |
| 单引号作为数字分隔符（Single-quotation-mark as a digit separator） | N3781 | ✅ |

## 5.3.3. C++17 语言特性

| 语言特性（Language Feature） | C++17 提案（Proposal） | NVCC/CUDA Toolkit 11.x |
| --- | --- | --- |
| 移除三字母词（Removing trigraphs） | N4086 | ✅ |
| `u8` 字符字面量（`u8` character literals） | N4267 | ✅ |
| 折叠表达式（Folding expressions） | N4295 | ✅ |
| 命名空间与枚举器的属性（Attributes for namespaces and enumerators） | N4266 | ✅ |
| 嵌套命名空间定义（Nested namespace definitions） | N4230 | ✅ |
| 允许对所有非类型模板实参进行常量求值（Allow constant evaluation for all non-type template arguments） | N4268 | ✅ |
| 扩展 `static_assert`（Extending `static_assert`） | N3928 | ✅ |
| 花括号初始化列表的 `auto` 推导新规则（New Rules for `auto` deduction from braced-init-list） | N3922 | ✅ |
| 允许在模板模板参数中使用 `typename`（Allow typename in a template template parameter） | N4051 | ✅ |
| `[[fallthrough]]` 属性（`[[fallthrough]]` attribute） | P0188R1 | ✅ |
| `[[nodiscard]]` 属性（`[[nodiscard]]` attribute） | P0189R1 | ✅ |
| `[[maybe_unused]]` 属性（`[[maybe_unused]]` attribute） | P0212R1 | ✅ |
| 聚合初始化扩展（Extension to aggregate initialization） | P0017R1 | ✅ |
| `constexpr` Lambda 规范（Wording for `constexpr` lambda） | P0170R1 | ✅ |
| 一元折叠与空参数包（Unary Folds and Empty Parameter Packs） | P0036R0 | ✅ |
| 泛化基于范围的 `for` 循环（Generalizing the Range-Based For Loop） | P0184R0 | ✅ |
| 按值捕获 `*this` 的 Lambda（Lambda capture of `*this` by Value） | P0018R3 | ✅ |
| `enum class` 变量的构造规则（Construction Rules for `enum class` variables） | P0138R2 | ✅ |
| C++ 十六进制浮点字面量（Hexadecimal floating literals for C++） | P0245R1 | ✅ |
| 过对齐数据的动态内存分配（Dynamic memory allocation for over-aligned data） | P0035R4 | ✅ |
| 保证拷贝消除（Guaranteed copy elision） | P0135R1 | ✅ |
| 细化惯用 C++ 的表达式求值顺序（Refining Expression Evaluation Order for Idiomatic C++） | P0145R3 | ✅ |
| `constexpr if` | P0292R2 | ✅ |
| 带初始化器的选择语句（Selection statements with initializer） | P0305R1 | ✅ |
| 类模板实参推导（Template argument deduction for class templates） | P0091R3 P0512R0 | ✅ |
| 使用 `auto` 声明非类型模板参数（Declaring non-type template parameters with `auto`） | P0127R2 | ✅ |
| 无重复前缀的属性命名空间（Using attribute namespaces without repetition） | P0028R4 | ✅ |
| 忽略不受支持的非标准属性（Ignoring unsupported non-standard attributes） | P0283R2 | ✅ |
| 结构化绑定（Structured bindings） | P0217R3 | ✅ |
| 移除已弃用的 `register` 关键字（Remove Deprecated Use of the `register` Keyword） | P0001R1 | ✅ |
| 移除已弃用的 `operator++(bool)`（Remove Deprecated `operator++(bool)`） | P0002R1 | ✅ |
| 将异常说明纳入类型系统（Make exception specifications be part of the type system） | P0012R1 | ✅ |
| C++17 的 `__has_include`（`__has_include` for C++17） | P0061R1 | ✅ |
| 重写继承构造函数规范（Rewording inheriting constructors, core issue 1941 et al） | P0136R1 | ✅ |
| 内联变量（Inline variables） | P0386R2 | ✅ |
| DR 150：模板模板实参的匹配（Matching of template template arguments） | P0522R0 | ✅ |
| 移除动态异常说明（Removing dynamic exception specifications） | P0003R5 | ✅ |
| `using` 声明中的参数包展开（Pack expansions in using-declarations） | P0195R2 | ✅ |
| `byte` 类型定义（A `byte` type definition） | P0298R0 | ✅ |
| DR 727：类内显式特化（In-class explicit instantiations） | CWG727 | ✅ |

## 5.3.4. C++20 语言特性

要求主机编译器版本：GCC ≥ 10.0、Clang ≥ 10.0、Microsoft Visual Studio ≥ 2022、nvc++ ≥ 20.7。

> **注意**：前缀为 “DR:” 的条目为缺陷报告（Defect Report）决议。它们用于修正标准文本，同样适用于更早期的 C++ 标准模式（例如 C++17）；此处为保持完整而列出，并不专属于 C++20。

| 语言特性（Language Feature） | C++20 提案（Proposal） | NVCC/CUDA Toolkit 12.x |
| --- | --- | --- |
| 位域的默认成员初始化器（Default member initializers for bit-fields） | P0683R1 | ✅ |
| 修正 `const` 限定的成员指针（Fixing `const`-qualified pointers to members） | P0704R1 | ✅ |
| 允许 Lambda 捕获 `[=, this]`（Allow lambda capture `[=, this]`） | P0409R2 | ✅ |
| 用于预处理器逗号省略的 `__VA_OPT__`（`__VA_OPT__` for preprocessor comma elision） | P0306R4 P1042R1 | ✅ |
| 指派初始化器（Designated initializers） | P0329R4 | ✅ |
| 泛型 Lambda 的常规模板语法（Familiar template syntax for generic lambdas） | P0428R2 | ✅ |
| `vector` 的列表推导（List deduction of vector） | P0702R1 | ✅ |
| 概念（Concepts） | P0734R0 P0857R0 P1084R2 P1141R2 P0848R3 P1616R1 P1452R2 P1972R0 P1980R0 P2092R0 P2103R0 P2113R0 | ✅ |
| 带初始化器的基于范围的 `for` 语句（Range-based for statements with initializer） | P0614R1 | ✅ |
| 简化隐式 Lambda 捕获（Simplifying implicit lambda capture） | P0588R1 | ✅ |
| 不可见函数模板的 ADL 查找（ADL and function templates that are not visible） | P0846R0 | ✅ |
| 默认拷贝构造函数的 `const` 不匹配问题（`const` mismatch with defaulted copy constructor） | P0641R2 | ✅ |
| 降低 `constexpr` 函数的即时实例化程度（Less eager instantiation of `constexpr` functions） | P0859R0 | ✅ |
| 一致性比较（`operator<=>`）（Consistent comparison (`operator<=>`)） | P0515R3 P0905R1 P1120R0 P1185R2 P1186R3 P1630R1 P1946R0 P1959R0 P2002R1 P2085R0 | ✅ |
| 特化中的访问权限检查（Access checking on specializations） | P0692R1 | ✅ |
| 无状态 Lambda 可默认构造与可赋值（Default constructible and assignable stateless lambdas） | P0624R2 | ✅ |
| 非求值上下文中的 Lambda（Lambdas in unevaluated contexts） | P0315R4 | ✅ |
| 空对象的语言支持（Language support for empty objects） | P0840R2 | ✅ |
| 放宽基于范围的 `for` 循环定制点查找规则（Relaxing the range-for loop customization point finding rules） | P0962R1 | ✅ |
| 允许对可访问成员使用结构化绑定（Allow structured bindings to accessible members） | P0969R0 | ✅ |
| 放宽结构化绑定定制点查找规则（Relaxing the structured bindings customization point finding rules） | P0961R1 | ✅ |
| 减少 `typename` 冗余书写（Down with typename!） | P0634R3 | ✅ |
| 允许在 Lambda 初始化捕获中进行参数包展开（Allow pack expansion in lambda init-capture） | P0780R2 P2095R0 | ✅ |
| `likely` 与 `unlikely` 属性规范（Proposed wording for `likely` and `unlikely` attributes） | P0479R5 | ✅ |
| 弃用通过 `[=]` 隐式捕获 `this`（Deprecate implicit capture of this via `[=]`） | P0806R2 | ✅ |
| 非类型模板参数中的类类型（Class Types in Non-Type Template Parameters） | P0732R2 | ✅ |
| 非类型模板参数的不一致性修正（Inconsistencies with non-type template parameters） | P1907R1 | ✅ |
| 带填充位的原子比较并交换（Atomic Compare-and-Exchange with Padding Bits） | P0528R3 | ✅ |
| 可变大小类的高效带大小 `delete`（Efficient sized delete for variable sized classes） | P0722R3 | ✅ |
| 允许在常量表达式中调用虚函数（Allowing Virtual Function Calls in Constant Expressions） | P1064R0 | ✅ |
| 禁止含用户声明构造函数的聚合体（Prohibit aggregates with user-declared constructors） | P1008R1 | ✅ |
| `explicit(bool)` | P0892R2 | ✅ |
| 有符号整数采用二进制补码表示（Signed integers are two’s complement） | P1236R1 | ✅ |
| `char8_t` | P0482R6 | ✅ |
| 即时函数（`consteval`）（Immediate functions (`consteval`)） | P1073R3 P1937R2 | ✅ |
| `std::is_constant_evaluated` | P0595R2 | ✅ |
| 嵌套 `inline` 命名空间（Nested `inline` namespaces） | P1094R2 | ✅ |
| 放宽 `constexpr` 限制（Relaxations of `constexpr` restrictions） | P1002R1 P1327R1 P1330R0 P1331R2 P1668R1 P0784R7 | ✅ |
| 特性测试宏（Feature test macros） | P0941R2 | ✅ |
| 模块（Modules） | P1103R3 P1766R1 P1811R0 P1703R1 P1874R1 P1979R0 P1779R3 P1857R3 P2115R0 P1815R2 | ❌ |
| 协程（Coroutines） | P0912R5 | ❌ |
| 聚合体的圆括号初始化（Parenthesized initialization of aggregates） | P0960R3 P1975R0 | ✅ |
| DR：`new` 表达式中的数组大小推导（array size deduction in new-expression） | P1009R2 | ✅ |
| DR：从 `T*` 到 `bool` 的转换应视为窄化转换（Converting from `T*` to bool should be considered narrowing） | P1957R2 | ✅ |
| 更严格的 Unicode 要求（Stronger Unicode requirements） | P1041R4 P1139R2 | ✅ |
| 结构化绑定扩展（Structured binding extensions） | P1091R3 P1381R1 | ✅ |
| 弃用 `a[b,c]`（Deprecate `a[b,c]`） | P1161R3 | ✅ |
| 弃用 `volatile` 的部分用法（Deprecating some uses of `volatile`） | P1152R4 | ✅ |
| `[[nodiscard("with reason")]]` | P1301R4 | ✅ |
| `using enum` | P1099R5 | ✅ |
| 聚合体的类模板实参推导（Class template argument deduction for aggregates） | P1816R0 P2082R1 | ✅ |
| 别名模板的类模板实参推导（Class template argument deduction for alias templates） | P1814R0 | ✅ |
| 允许转换为未知边界数组（Permit conversions to arrays of unknown bound） | P0388R4 | ✅ |
| `constinit` | P1143R2 | ✅ |
| 布局兼容性与指针可互转性特征（Layout-compatibility and Pointer-interconvertibility Traits） | P0466R5 | ✅ |
| DR：抽象类类型检查（Checking for abstract class types） | P0929R2 | ✅ |
| DR：更多隐式移动场景（More implicit moves） | P1825R0 | ✅ |
| DR：伪析构函数结束对象生命周期（Pseudo-destructors end object lifetimes） | P0593R6 | ✅ |

## 5.3.5. C++23 语言特性

要求主机编译器版本：GCC ≥ 14.0、Clang ≥ 18.0、Microsoft Visual Studio（不支持）、nvc++ ≥ 24.3。

> **注意**：前缀为 “DR:” 的条目为缺陷报告（Defect Report）决议。它们用于修正标准文本，同样适用于更早期的 C++ 标准模式（例如 C++17、C++20）；此处为保持完整而列出，并不专属于 C++23。

> **注意**：NVCC 列中的 **N/A** 表示该特性不适用于设备代码（例如移除未使用的标准条文如垃圾回收支持，或由主机端定义的行为）。

| 语言特性（Language Feature） | C++23 提案（Proposal） | NVCC/CUDA Toolkit ≥ 13.3 |
| --- | --- | --- |
| 核心问题 411、1656、2333 的决议；字符与字符串字面量中的数字与通用字符转义（Proposed resolution for core issues 411, 1656, and 2333; numeric and universal character escapes in character and string literals） | P2029R4 | ✅ |
| （有符号）`size_t` 的字面量后缀（Literal Suffix for (signed) `size_t`） | P0330R8 | ✅ |
| 让 Lambda 中的 `()` 在更多场景可选（Make `()` more optional for lambdas / Down with `()`!） | P1102R2 | ✅ |
| `if consteval` | P1938R3 | ✅ |
| 移除垃圾回收支持（Removing Garbage Collection Support） | P2186R2 | N/A |
| DR：基于 Unicode 标准附录 31 的 C++ 标识符语法（C++ Identifier Syntax using Unicode Standard Annex 31） | P1949R7 | ✅ |
| DR：允许重复属性（Allow Duplicate Attributes） | P2156R1 | ✅ |
| 向 `bool` 的窄化上下文转换（Narrowing contextual conversions to bool） | P1401R5 | ❌ |
| 在行拼接前裁剪空白字符（Trimming whitespaces before line splicing） | P2223R2 | ✅ |
| 强制按声明顺序布局（Make declaration order layout mandated） | P1847R4 | ✅ |
| 混合字符串字面量拼接（Mixed string literal concatenation） | P2201R1 | N/A |
| `constexpr` 函数中的非字面量变量（以及标签与 `goto`）（Non-literal variables (and labels and gotos) in constexpr functions） | P2242R3 | ✅ |
| 显式对象形参 / 推导 `this`（Deducing `this`） | P0847R7 | ✅ |
| 一致的字符字面量编码（Consistent character literal encoding） | P2316R2 | ✅ |
| 增加预处理指令 `elifdef` 与 `elifndef` 支持（Add support for preprocessing directives `elifdef` and `elifndef`） | P2334R1 | ✅ |
| 诊断文本的字符编码（Character encoding of diagnostic text） | P2246R1 | ✅ |
| 扩展初始化语句以允许别名声明（Extend init-statement to allow alias-declaration） | P2360R0 | ✅ |
| 变更 Lambda 尾置返回类型的作用域（Change scope of lambda trailing-return-type） | P2036R3 | ✅ |
| 多维下标运算符（Multidimensional subscript operator） | P2128R6 | ✅ |
| 字符集与编码（Character sets and encodings） | P2314R4 | ✅ |
| `auto(x)` 与 `auto {x}` | P0849R8 | ✅ |
| 补充 C++20 核心论文缺失的特性测试宏（Missing feature test macros for C++20 core papers） | P2493R0 | ✅ |
| Lambda 表达式上的属性（Attributes on lambda expression） | P2173R1 | ✅ |
| 支持 `#warning`（Support for `#warning`） | P2437R1 | ✅ |
| 移除不可编码的宽字符字面量与多字符宽字符字面量（Remove non-encodable wide character literals and multicharacter wide character literals） | P2362R3 | ✅ |
| 复合语句末尾的标签（C 兼容性）（Labels at the end of compound statements (C compatibility)） | P2324R2 | ✅ |
| 定界转义序列（Delimited escape sequences） | P2290R3 | ✅ |
| 放宽部分 `constexpr` 限制（Relaxing some `constexpr` restrictions） | P2448R2 | ❌ |
| 更简洁的隐式移动（Simpler implicit move） | P2266R3 | ✅ |
| 命名通用字符转义（Named universal character escapes） | P2071R2 | ✅ |
| `static operator()` | P1169R4 | ✅ |
| `static operator[]` | P2589R1 | ✅ |
| 扩展浮点类型与标准名称（Extended floating-point types and standard names） | P1467R9 | ❌ |
| 可移植假设 `[[assume]]`（Portable assumptions `[[assume]]`） | P1774R8 | ✅ |
| 支持 UTF-8 作为可移植源文件编码（Support for UTF-8 as a portable source file encoding） | P2295R6 | ✅ |
| DR：`char8_t` 兼容性与可移植性修复（`char8_t` Compatibility and Portability Fix） | P2513R4 | ✅ |
| DR：取消对 `volatile` 位运算复合赋值操作的弃用（De-deprecating volatile bitwise compound assignment operations） | P2327R1 | ❌ |
| DR：放宽对 `wchar_t` 的要求以匹配现有实践（Relax requirements on `wchar_t` to match existing practices） | P2460R2 | N/A |
| DR：在常量表达式中使用未知指针与引用（Using unknown pointers and references in constant expressions） | P2280R4 | ❌ |
| DR：相等运算符决议（The Equality Operator You Are Looking For） | P2468R2 | ❌ |
| 允许在 `constexpr` 函数中使用 `static constexpr` 变量（Permitting `static constexpr` variables in `constexpr` functions） | P2647R1 | ✅ |
| 延长基于范围的 `for` 循环初始化器中临时对象的生命周期（Extending the lifetime of temporaries in range-based for loop initializer） | P2644R1 P2718R0 | ✅ |
| DR：`consteval` 向上传播（`consteval` needs to propagate up） | P2564R3 | ✅ |

## 5.3.6. CUDA C++ 标准库

CUDA 提供了一套 C++ 标准库（STL）实现，称为 `libcu++`。该库具备以下优势：

- 所有功能同时支持主机端（host）与设备端（device）。
- 兼容 CUDA Toolkit 支持的全部 Linux 与 Windows 平台。
- 兼容最近两个主版本 CUDA Toolkit 所支持的全部 GPU 架构。
- 兼容当前及前一个主版本的全部 CUDA Toolkit。
- 提供较新标准版本（包括 C++20、C++23 和 C++26）中 C++ 标准库特性的 C++17 向后移植（backports）。
- 支持扩展数据类型，例如 128 位整数（`__int128`）、半精度浮点数（`__half`）、Bfloat16（`__nv_bfloat16`）以及四倍精度浮点数（`__float128`）。
- 针对设备端代码高度优化。

此外，`libcu++` 还提供了 C++ 标准库中未包含的扩展功能，以提升开发效率与应用程序性能。这些功能包括数学函数、内存操作、同步原语、容器扩展、CUDA 内建函数（intrinsics）的高级抽象、C++ PTX 封装等。

`libcu++` 随 CUDA Toolkit 一同提供，同时也作为开源 CCCL 仓库的一部分发布。

## 5.3.7. C 标准库函数

### 5.3.7.1. `clock()` 与 `clock64()`

```cpp
__host__ __device__ clock_t   clock();
__device__          long long clock64();
```

在设备端代码中执行时，函数返回每个流式多处理器（SM）上每个时钟周期递增一次的计数器值。在核函数（kernel）的起始与结束处采样该计数器，计算两次采样值之差并为每个线程记录结果，即可估算设备执行该线程所花费的时钟周期数。但该数值并不代表设备实际执行该线程指令所消耗的真实时钟周期数——由于线程是分时复用调度的（time-sliced），前者通常大于后者。

> **提示**：
> - `<cuda/std/ctime>` 头文件提供了对应的 CUDA C++ 函数 `cuda::std::clock()`。
> - `<cuda/std/chrono>` 头文件也提供了可移植的 C++ `<chrono>` 实现以用于类似计时目的。

### 5.3.7.2. `printf()`

```cpp
__host__ __device__ __tile__ int printf(const char* format[, arg, ...]);
```

该函数用于从核函数向主机端输出流打印格式化输出。

核函数内的 `printf()` 行为与标准 C 库函数 `printf()` 类似。关于 `printf()` 行为的完整说明，用户应查阅其主机系统的手册页（manual pages）。本质上，作为 `format` 传入的字符串会被输出到主机端的输出流中。

`printf()` 命令与其他设备端函数一样：按线程执行，并在调用线程的上下文中运行。在多线程核函数中，直接调用 `printf()` 将由每个线程使用各自指定的数据执行一次。因此，主机输出流中会出现多条输出字符串，每一条对应一个执行到 `printf()` 的线程。

与标准 C 的 `printf()` 返回所打印字符数不同，CUDA 的 `printf()` 返回**解析的参数个数**。如果格式字符串后没有任何参数，则返回 `0`；如果格式字符串为 `NULL`，则返回 `-1`；如果发生内部错误，则返回 `-2`。

在内部实现上，`printf()` 使用了共享数据结构，因此调用 `printf()` 可能会改变线程的执行顺序。具体而言，调用 `printf()` 的线程可能会走比未调用 `printf()` 的线程更长的执行路径，且该路径长度取决于 `printf()` 的参数。但请注意，除显式 `__syncthreads()` 栅栏外，CUDA 对线程执行顺序不做任何保证；因此，无法区分执行顺序的变化是由 `printf()` 还是由硬件其他调度行为引起的。

`printf()` 函数在 Tile 代码中的行为与在 SIMT 设备代码中的行为有所不同。在 Tile 代码中：

- 除标量外，参数还可以是 Tile。传递 Tile 参数时，Tile 中的每个元素都会按照对应的格式说明符打印。
- 即使格式字符串为 `NULL` 或发生内部错误，返回值也始终是所提供的参数个数。
- 格式字符串必须是字符串字面量。
- 如果参数数量与格式说明符数量不匹配，会报**编译错误**（而在 SIMT 设备代码中，此情况仅产生警告）。

**格式说明符（Format Specifiers）**

与标准 `printf()` 一样，格式说明符的形式为：`%[flags][width][.precision][size]type`

支持以下字段（完整行为描述请参阅通用标准文档）：

- 标志（Flags）：`#`、`' '`、`0`、`+`、`-`
- 宽度（Width）：`*`、`0-9`
- 精度（Precision）：`0-9`
- 长度修饰符（Size）：`h`、`l`、`ll`
- 类型（Type）：`%cdiouxXpeEfgGaAs`

**限制（Limitations）**

`printf()` 输出的最终格式化是在主机系统上完成的。这意味着格式字符串必须能被主机系统的编译器与 C 库理解。尽管 CUDA 已尽最大努力确保其 `printf()` 支持的格式说明符是主流主机编译器所支持子集的通用交集，但确切行为仍取决于主机操作系统。

`printf()` 会接受所有合法组合的标志与类型，因为它无法在设备端预先判定最终进行格式化的主机系统上哪些组合有效或无效。因此，如果程序发出包含无效组合的格式字符串，输出可能是未定义的。

除格式字符串外，`printf()` 最多可接受 32 个参数。任何超出数量的参数都将被忽略，对应的格式说明符将按原样输出。

由于 Windows 平台（32 位）与 Linux 平台（64 位）上 `long` 类型的尺寸不同，在 Linux 机器上编译并在 Windows 机器上运行的核函数若包含 `%ld` 格式字符串，将产生损坏的输出。为确保安全，建议编译平台与执行平台保持一致。

**主机端缓冲区（Host-Side Buffer）**

`printf()` 的输出缓冲区在核函数启动前被设为固定大小。该缓冲区为循环缓冲区（circular buffer），因此如果核函数执行期间产生的输出超出缓冲区容量，较旧的输出将被覆盖。仅当执行以下任一操作时，缓冲区才会被刷新（flushed）：

- 通过 `<<< >>>` 或 `cuLaunchKernel()` 启动核函数：在启动开始时刷新；如果环境变量 `CUDA_LAUNCH_BLOCKING` 设为 `1`，则在启动结束时也会刷新；
- 通过 `cudaDeviceSynchronize()`、`cuCtxSynchronize()`、`cudaStreamSynchronize()`、`cuStreamSynchronize()`、`cudaEventSynchronize()` 或 `cuEventSynchronize()` 进行同步；
- 通过任意阻塞版本的 `cudaMemcpy*()` 或 `cuMemcpy*()` 进行内存拷贝；
- 通过 `cuModuleLoad()` 或 `cuModuleUnload()` 加载或卸载模块；
- 通过 `cudaDeviceReset()` 或 `cuCtxDestroy()` 销毁上下文；
- 在执行由 `cudaLaunchHostFunc()` 或 `cuLaunchHostFunc()` 添加的流回调之前。

请注意，程序退出时缓冲区**不会**自动刷新。

以下 API 函数用于设置与查询向主机传输 `printf()` 参数及内部元数据所使用的缓冲区大小，默认大小为 1 MB（one megabyte）：

- `cudaDeviceGetLimit(size_t* size,cudaLimitPrintfFifoSize)`
- `cudaDeviceSetLimit(cudaLimitPrintfFifoSize, size_t size)`

**示例（Examples）**

以下代码示例：

```cpp
#include <stdio.h>

__global__ void helloCUDA(float value) {
    printf("Hello thread %d, value=%f\n", threadIdx.x, value);
}

int main() {
    helloCUDA<<<1, 5>>>(1.2345f);
    cudaDeviceSynchronize();
    return 0;
}
```

将输出：

```text
Hello thread 2, value=1.2345
Hello thread 1, value=1.2345
Hello thread 4, value=1.2345
Hello thread 0, value=1.2345
Hello thread 3, value=1.2345
```

注意，每个线程都会执行 `printf()` 命令，因此输出行数等于网格（grid）中的线程总数。

以下代码示例：

```cpp
#include <stdio.h>

__global__ void helloCUDA(float value) {
    if (threadIdx.x == 0)
        printf("Hello thread %d, value=%f\n", threadIdx.x, value);
}

int main() {
    helloCUDA<<<1, 5>>>(1.2345f);
    cudaDeviceSynchronize();
    return 0;
}
```

将输出：

```text
Hello thread 0, value=1.2345
```

显然，`if()` 语句限制了调用 `printf()` 的线程，因此仅看到一行输出。

以下代码示例（Tile 代码）：

```cpp
#include "cuda_tile.h"
#include <cstdio>

namespace ct = cuda::tiles;

__tile_global__ void kernel() {
  auto ints = ct::iota<ct::tile<int, ct::shape<4, 4>>>();
  printf("%i\n", ints);
}

int main() {
  kernel<<<1,1>>>();
  cudaDeviceSynchronize();
  return 0;
}
```

将输出：

```text
[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
```

### 5.3.7.3. `memcpy()` 与 `memset()`

```cpp
__host__ __device__ __tile__ void* memcpy(void* dest, const void* src, size_t size);
```

该函数从 `src` 指向的内存位置拷贝 `size` 字节到 `dest` 指向的内存位置。

```cpp
__host__ __device__ __tile__ void* memset(void* ptr, int value, size_t size);
```

该函数将 `ptr` 指向的内存块的前 `size` 字节设为 `value`（解释为 `unsigned char`）。

> **提示**：建议使用 `<cuda/std/cstring>` 头文件中提供的 `cuda::std::memcpy()` 与 `cuda::std::memset()` 函数，作为更安全的 `memcpy` 与 `memset` 版本。

### 5.3.7.4. `malloc()` 与 `free()`

```cpp
__host__ __device__ void* malloc(size_t size);
// or cuda::std::malloc(), cuda::std::calloc() in the <cuda/std/cstdlib> header
```

（设备端）`malloc()`、`cuda::std::malloc()` 和 `cuda::std::calloc()` 从设备堆（device heap）中至少分配 `size` 字节，并返回指向所分配内存的指针。若没有足够内存满足请求，则返回 `NULL`。返回的指针保证按 16 字节边界对齐。

```cpp
__device__ void* __nv_aligned_device_malloc(size_t size, size_t align);
// or cuda::std::aligned_alloc() in the <cuda/std/cstdlib> header
```

`__nv_aligned_device_malloc()` 以及 C++ 函数 `cuda::std::aligned_alloc()` 从设备堆中至少分配 `size` 字节并返回指向所分配内存的指针。若没有足够内存满足请求的大小或对齐要求，则返回 `NULL`。所分配内存的地址是 `align` 的整数倍，`align` 必须为非零的 2 的幂。

```cpp
__host__ __device__ void free(void* ptr);
// or cuda::std::free() in the <cuda/std/cstdlib> header
```

设备端函数 `free()` 与 `cuda::std::free()` 释放 `ptr` 指向的内存，该指针必须是由先前对 `malloc()`、`cuda::std::malloc()`、`cuda::std::calloc()`、`__nv_aligned_device_malloc()` 或 `cuda::std::aligned_alloc()` 的调用所返回的。如果 `ptr` 为 `NULL`，对 `free()` 或 `cuda::std::free()` 的调用将被忽略。对同一个 `ptr` 重复调用 `free()` 或 `cuda::std::free()` 会导致未定义行为。

由某个 CUDA 线程通过 `malloc()`、`cuda::std::malloc()`、`cuda::std::calloc()`、`__nv_aligned_device_malloc()` 或 `cuda::std::aligned_alloc()` 分配的内存，在整个 CUDA 上下文生命周期内或显式调用 `free()` / `cuda::std::free()` 释放之前都会一直保持已分配状态。这块内存可以被其他 CUDA 线程使用，甚至可以被后续核函数启动中的线程使用。任意 CUDA 线程都可以释放由其他线程分配的内存；但必须注意确保同一个指针不会被多次释放。

**堆内存 API（Heap Memory API）**

在任何在设备代码中分配或释放内存（包括使用 `new` 和 `delete` 关键字）的程序运行之前，必须指定设备内存堆的大小。如果程序使用了设备内存堆但未显式指定堆大小，系统将分配一个默认大小为 8 MB（eight megabytes）的堆。

以下 API 函数用于查询和设置堆大小：

- `cudaDeviceGetLimit(size_t* size, cudaLimitMallocHeapSize)`
- `cudaDeviceSetLimit(cudaLimitMallocHeapSize, size_t size)`

实际授予的堆大小将至少为 `size` 字节。`cuCtxGetLimit()` 和 `cudaDeviceGetLimit()` 返回当前请求的堆大小。

设备堆的实际内存分配发生在模块被加载到上下文中时——无论是通过 CUDA 驱动 API 显式加载（参见 Module），还是通过 CUDA 运行时 API 隐式加载。如果内存分配失败，模块加载会产生 `CUDA_ERROR_SHARED_OBJECT_INIT_FAILED` 错误。

模块加载完成后无法更改堆大小，且堆大小不会按需动态扩容。

为设备堆保留的内存独立于通过主机端 CUDA API（如 `cudaMalloc()`）分配的内存之外。

**与主机内存 API 的互操作性（Interoperability with the Host Memory API）**

通过设备端函数 `malloc()`、`cuda::std::malloc()`、`cuda::std::calloc()`、`__nv_aligned_device_malloc()`、`cuda::std::aligned_alloc()` 或 `new` 关键字分配的内存，不能配合运行时或驱动 API（如 `cudaMalloc`、`cudaMemcpy` 或 `cudaMemset`）使用或释放。同理，通过主机运行时 API 分配的内存也不能使用设备端函数 `free()`、`cuda::std::free()` 或 `delete` 关键字释放。

每线程分配（Per-Thread Allocation）示例：

```cpp
#include <stdlib.h>
#include <stdio.h>

__global__ void single_thread_allocation_kernel() {
    size_t size = 123;
    char*  ptr  = (char*) malloc(size);
    memset(ptr, 0, size);
    printf("Thread %d got pointer: %p\n", threadIdx.x, ptr);
    free(ptr);
}

int main() {
    // Set a heap size of 128 megabytes.
    // Note that this must be done before any kernel is launched.
    cudaDeviceSetLimit(cudaLimitMallocHeapSize, 128 * 1024 * 1024);
    single_thread_allocation_kernel<<<1, 5>>>();
    cudaDeviceSynchronize();
    return 0;
}
```

将输出：

```cpp
Thread 0 got pointer: 0x20d5ffe20
Thread 1 got pointer: 0x20d5ffec0
Thread 2 got pointer: 0x20d5fff60
Thread 3 got pointer: 0x20d5f97c0
Thread 4 got pointer: 0x20d5f9720
```

注意，每个线程都会执行 `malloc()` 和 `memset()`，从而各自获得并初始化属于自己的那块内存。

每线程块分配（Per-Thread-Block Allocation）示例：

```cpp
#include <stdlib.h>

__global__ void block_level_allocation_kernel() {
    __shared__ int* data;
    // The first thread in the block performs the allocation and shares the pointer
    // with all other threads through shared memory, so that access can be coalesced.
    if (threadIdx.x == 0) {
        size_t size = blockDim.x * 64; // 64 bytes per thread are allocated.
        data = (int*) malloc(size);
    }
    __syncthreads();
    // Check for failure
    if (data == nullptr)
        return;

    // Threads index into the memory, ensuring coalescence
    for (int i = 0; i < 64; ++i)
        data[i * blockDim.x + threadIdx.x] = threadIdx.x;
    // Ensure all threads complete before freeing
    __syncthreads();

    // Only one thread may free the memory!
    if (threadIdx.x == 0)
        free(data);
}

int main() {
    cudaDeviceSetLimit(cudaLimitMallocHeapSize, 128 * 1024 * 1024);
    block_level_allocation_kernel<<<10, 128>>>();
    cudaDeviceSynchronize();
    return 0;
}
```

跨核函数启动持久化分配（Allocation Persisting Between Kernel Launches）示例：

```cpp
#include <stdlib.h>
#include <stdio.h>

const int NUM_BLOCKS = 20;

__device__ int* data_ptrs[NUM_BLOCKS]; // Per-block pointer

__global__ void allocate_memory_kernel() {
    // Only the first thread in the block performs the allocation
    // since we need only one allocation per block.
    if (threadIdx.x == 0)
        data_ptrs[blockIdx.x] = (int*) malloc(blockDim.x * 4);
    __syncthreads();
    // Check for failure
    if (data_ptrs[blockIdx.x] == nullptr)
        return;
    // Zero the data with all threads in parallel
    data_ptrs[blockIdx.x][threadIdx.x] = 0;
}

// Simple example: store the thread ID into each element
__global__ void use_memory_kernel() {
    int* ptr = data_ptrs[blockIdx.x];
    if (ptr != nullptr)
        ptr[threadIdx.x] += threadIdx.x;
}

// Print the content of the buffer before freeing it
__global__ void free_memory_kernel() {
    int* ptr = data_ptrs[blockIdx.x];
    if (ptr != nullptr)
        printf("Block %d, Thread %d: final value = %d\n",
            blockIdx.x, threadIdx.x, ptr[threadIdx.x]);
    // Only free from one thread!
    if (threadIdx.x == 0)
        free(ptr);
}

int main() {
    cudaDeviceSetLimit(cudaLimitMallocHeapSize, 128*1024*1024);
    // Allocate memory
    allocate_memory_kernel<<<NUM_BLOCKS, 10>>>();

    // Use memory
    use_memory_kernel<<<NUM_BLOCKS, 10>>>();
    use_memory_kernel<<<NUM_BLOCKS, 10>>>();
    use_memory_kernel<<<NUM_BLOCKS, 10>>>();

    // Free memory
    free_memory_kernel<<<NUM_BLOCKS, 10>>>();
    cudaDeviceSynchronize();
    return 0;
}
```

### 5.3.7.5. `alloca()`

```cpp
__host__ __device__ void* alloca(size_t size);
```

`alloca()` 函数在调用者的栈帧（stack frame）内分配 `size` 字节的内存，并返回指向所分配内存的指针。当从设备端代码调用该函数时，所分配内存的起始地址按 16 字节对齐。当调用者函数返回时，该内存会自动释放。

> **注意**：在 Windows 平台上，使用 `alloca()` 函数前必须包含 `<malloc.h>` 头文件。调用 `alloca()` 可能导致栈溢出（stack overflow），用户需要相应调整栈大小。

示例：

```cpp
__device__ void device_function(int num_items) {
    int4* ptr = (int4*) alloca(num_items * sizeof(int4));
    // use of ptr
    ...
}
```

## 5.3.8. Lambda 表达式

编译器通过将 Lambda 表达式或闭包类型（closure type，C++11）关联到最内层外围函数作用域的执行空间来确定其执行空间。如果不存在外围函数作用域，则其执行空间被指定为 `__host__`。也可以通过扩展 Lambda（extended lambda）语法显式指定执行空间。

示例：

```cpp
auto global_lambda = [](){ return 0; }; // __host__

void host_function() {
  auto lambda1 = [](){ return 1; };   // __host__
  [](){ return 3; };                  // __host__, closure type (body of a lambda expression)
}

__device__ void device_function() {
  auto lambda2 = [](){ return 2; };   // __device__
}

__global__ void kernel_function(void) {
  auto lambda3 = [](){ return 3; };   // __device__
}

__host__ __device__ void host_device_function() {
  auto lambda4 = [](){ return 4; };   // __host__ __device__
}

__tile__ void tile_function() {
  auto lambda5 = [](){ return 5; };   // __tile__
}

__tile__ __device__ void tile_device_function() {
  auto lambda6 = [](){ return 6; };   // __tile__ __device__
}

using function_ptr_t = int (*)();

__device__ void device_function(float          value,
                                function_ptr_t ptr = [](){ return 4; } /* __host__ */) {}
```

### 5.3.8.1. Lambda 表达式与 `__global__` 函数参数

仅当 Lambda 表达式或闭包类型的执行空间为 `__device__` 或 `__host__ __device__` 时，才能将其用作 `__global__` 函数的参数。全局作用域或命名空间作用域中的 Lambda 表达式不能用作 `__global__` 函数的参数。

示例：

```cpp
template <typename T>
 __global__ void kernel(T input) {}

 __device__ void device_function() {
     // device kernel call requires separate compilation (-rdc=true flag)
     kernel<<<1, 1>>>([](){});
     kernel<<<1, 1>>>([] __device__() {});          // extended lambda
     kernel<<<1, 1>>>([] __host__ __device__() {}); // extended lambda
 }

 auto global_lambda = [] __host__ __device__() {};

 void host_function() {
     kernel<<<1, 1>>>([] __device__() {});          // CORRECT, extended lambda
     kernel<<<1, 1>>>([] __host__ __device__() {}); // CORRECT, extended lambda
 //  kernel<<<1, 1>>>([](){});                      // ERROR, closure type with host execution space
 //  kernel<<<1, 1>>>(global_lambda);               // ERROR, extended lambda, but at global scope
 }
```

### 5.3.8.2. 扩展 Lambda（Extended Lambdas）

`nvcc` 编译选项 `--extended-lambda` 允许在 Lambda 表达式中显式标注执行空间。这些标注应位于 Lambda 引入符（introducer）之后、可选的 Lambda 声明符（declarator）之前。当指定 `--extended-lambda` 标志时，`nvcc` 会定义宏 `__CUDACC_EXTENDED_LAMBDA__`。

- **扩展 Lambda（extended lambda）**是指定义在 `__host__` 或 `__host__ __device__` 函数的直接块作用域或嵌套块作用域内的 Lambda。
- **扩展设备 Lambda（extended device lambda）**是指使用 `__device__` 关键字标注的 Lambda 表达式。
- **扩展主机-设备 Lambda（extended host-device lambda）**是指使用 `__host__ __device__` 关键字标注的 Lambda 表达式。

与标准 Lambda 表达式不同，扩展 Lambda 可以用作 `__global__` 函数的类型实参。

示例：

```cpp
void host_function() {
    auto lambda1 = [] {};                      // NOT an extended lambda: no explicit execution space annotations
    auto lambda2 = [] __device__ {};           // extended lambda
    auto lambda3 = [] __host__ __device__ {};  // extended lambda
    auto lambda4 = [] __host__ {};             // NOT an extended lambda
}

__host__ __device__ void host_device_function() {
    auto lambda1 = [] {};                      // NOT an extended lambda: no explicit execution space annotations
    auto lambda2 = [] __device__ {};           // extended lambda
    auto lambda3 = [] __host__ __device__ {};  // extended lambda
    auto lambda4 = [] __host__ {};             // NOT an extended lambda
}

__device__ void device_function() {
    // none of the lambdas within this function are extended lambdas,
    // because the enclosing function is not a __host__ or __host__ __device__  function.
    auto lambda1 = [] {};
    auto lambda2 = [] __device__ {};
    auto lambda3 = [] __host__ __device__ {};
    auto lambda4 = [] __host__ {};
}

auto global_lambda = [] __host__ __device__ { }; // NOT an extended lambda because it is not defined
                                                 // within a __host__ or __host__ __device__ function
```

### 5.3.8.3. 扩展 Lambda 类型特征（Extended Lambda Type Traits）

编译器提供了用于在编译期检测扩展 Lambda 闭包类型的类型特征（type traits）。

```cpp
bool __nv_is_extended_device_lambda_closure_type(type);
```

如果 `type` 是为扩展 `__device__` Lambda 创建的闭包类，则该函数返回 `true`，否则返回 `false`。

```cpp
bool __nv_is_extended_device_lambda_with_preserved_return_type(type);
```

如果 `type` 是为扩展 `__device__` Lambda 创建的闭包类，且该 Lambda 定义时带有尾置返回类型（trailing return type），则返回 `true`，否则返回 `false`。如果尾置返回类型的定义中引用了任何 Lambda 形参名，则该返回类型不会被保留。

```cpp
bool __nv_is_extended_host_device_lambda_closure_type(type);
```

如果 `type` 是为扩展 `__host__ __device__` Lambda 创建的闭包类，则该函数返回 `true`，否则返回 `false`。

无论是否启用了 Lambda 或扩展 Lambda，这些 Lambda 类型特征都可以在所有编译模式下使用。如果扩展 Lambda 模式未激活，这些特征将始终返回 `false`。

示例：

```cpp
auto lambda0 = [] __host__ __device__ { };

void host_function() {
    auto lambda1 = [] { };
    auto lambda2 = [] __device__ { };
    auto lambda3 = [] __host__ __device__ { };
    auto lambda4 = [] __device__ () -> double { return 3.14; }
    auto lambda5 = [] __device__ (int x) -> decltype(&x) { return 0; }

    using lambda0_t = decltype(lambda0);
    using lambda1_t = decltype(lambda1);
    using lambda2_t = decltype(lambda2);
    using lambda3_t = decltype(lambda3);
    using lambda4_t = decltype(lambda4);
    using lambda5_t = decltype(lambda5);

    // 'lambda0' is not an extended lambda because it is defined outside function scope
    static_assert(!__nv_is_extended_device_lambda_closure_type(lambda0_t));
    static_assert(!__nv_is_extended_device_lambda_with_preserved_return_type(lambda0_t));
    static_assert(!__nv_is_extended_host_device_lambda_closure_type(lambda0_t));

    // 'lambda1' is not an extended lambda because it has no execution space annotations
    static_assert(!__nv_is_extended_device_lambda_closure_type(lambda1_t));
    static_assert(!__nv_is_extended_device_lambda_with_preserved_return_type(lambda1_t));
    static_assert(!__nv_is_extended_host_device_lambda_closure_type(lambda1_t));

    // 'lambda2' is an extended device-only lambda
    static_assert(__nv_is_extended_device_lambda_closure_type(lambda2_t));
    static_assert(!__nv_is_extended_device_lambda_with_preserved_return_type(lambda2_t));
    static_assert(!__nv_is_extended_host_device_lambda_closure_type(lambda2_t));

    // 'lambda3' is an extended host-device lambda
    static_assert(!__nv_is_extended_device_lambda_closure_type(lambda3_t));
    static_assert(!__nv_is_extended_device_lambda_with_preserved_return_type(lambda3_t));
    static_assert(__nv_is_extended_host_device_lambda_closure_type(lambda3_t));

    // 'lambda4' is an extended device-only lambda with preserved return type
    static_assert(__nv_is_extended_device_lambda_closure_type(lambda4_t));
    static_assert(__nv_is_extended_device_lambda_with_preserved_return_type(lambda4_t));
    static_assert(!__nv_is_extended_host_device_lambda_closure_type(lambda4_t));

    // 'lambda5' is not an extended device-only lambda with preserved return type
    // because it references the operator()'s parameter types in the trailing return type.
    static_assert(__nv_is_extended_device_lambda_closure_type(lambda5_t));
    static_assert(!__nv_is_extended_device_lambda_with_preserved_return_type(lambda5_t));
    static_assert(!__nv_is_extended_host_device_lambda_closure_type(lambda5_t));
}
```

### 5.3.8.4. 扩展 Lambda 限制

在调用主机编译器之前，CUDA 编译器会将扩展 Lambda 表达式替换为在命名空间作用域中定义的占位类型（placeholder type）的实例。该占位类型的模板实参需要获取包含原始扩展 Lambda 表达式的**外围函数（enclosing function）**的地址。这是为了确保模板实参涉及扩展 Lambda 闭包类型的任意 `__global__` 函数模板能够正确执行。外围函数的计算规则如下：

根据定义，扩展 Lambda 位于 `__host__` 或 `__host__ __device__` 函数的直接块作用域或嵌套块作用域中。

- 如果该函数不是某个 Lambda 表达式的 `operator()`，则它被视为该扩展 Lambda 的外围函数。
- 否则，该扩展 Lambda 定义在一个或多个外围 Lambda 表达式的 `operator()` 的直接或嵌套块作用域中：
  - 如果最外层的 Lambda 表达式定义在某个函数 `F` 的直接或嵌套块作用域中，则 `F` 即为计算得到的外围函数。
  - 否则，外围函数不存在。

示例：

```cpp
void host_function() {
    auto lambda1 = [] __device__ { }; // enclosing function for lambda1 is "host_function()"
    auto lambda2 = [] {
        auto lambda3 = [] {
            auto lambda4 = [] __host__ __device__ { }; // enclosing function for lambda4 is "host_function"
        };
    };
}

auto global_lambda = [] {
    auto lambda5 = [] __host__ __device__ { }; // enclosing function for lambda5 does not exist
};
```

**扩展 Lambda 限制列表**：

1. 扩展 Lambda 不能定义在另一个扩展 Lambda 表达式内部。示例：

```cpp
void host_function() {
    auto lambda1 = [] __host__ __device__  {
         // ERROR, extended lambda defined within another extended lambda
        auto lambda2 = [] __host__ __device__ { };
    };
}
```

2. 扩展 Lambda 不能定义在泛型 Lambda（generic lambda）表达式内部。示例：

```cpp
void host_function() {
    auto lambda1 = [] (auto) {
         // ERROR, extended lambda defined within a generic lambda
        auto lambda2 = [] __host__ __device__ { };
    };
}
```

3. 如果扩展 Lambda 定义在一个或多个嵌套 Lambda 表达式的直接或嵌套块作用域内，则最外层的 Lambda 表达式必须定义在某个函数的直接或嵌套块作用域内。示例：

```cpp
auto lambda1 = []  {
    // ERROR, outer enclosing lambda is not defined within a non-lambda-operator() function
    auto lambda2 = [] __host__ __device__ { };
};
```

4. 扩展 Lambda 的外围函数必须有名称，且其地址必须可访问。如果外围函数是类成员函数，则必须满足以下条件：
   - 包含该成员函数的所有外围类都必须有名称。
   - 该成员函数在其父类中不能具有 `private` 或 `protected` 访问权限。
   - 所有外围类在其各自的父类中也不能具有 `private` 或 `protected` 访问权限。

示例：

```cpp
void host_function() {
    auto lambda1 = [] __device__ { return 0; }; // OK
    {
        auto lambda2 = [] __device__          { return 0; }; // OK
        auto lambda3 = [] __device__ __host__ { return 0; }; // OK
    }
}

struct MyStruct1 {
    MyStruct1() {
        auto lambda4 = [] __device__ { return 0; }; // ERROR, address of the enclosing function is not accessible
    }
};

class MyStruct2 {
    void foo() {
        auto temp1 = [] __device__ { return 10; }; // ERROR, enclosing function has private access in parent class
    }

    struct MyStruct3 {
        void foo() {
            auto temp1 = [] __device__ { return 10; };  // ERROR, enclosing class MyStruct3 has private access in its parent class
        }
    };
};
```

5. 在定义扩展 Lambda 的位置，必须能够无歧义地获取外围例程的地址。然而这并非总是可行，例如当别名声明遮蔽（shadow）了同名模板类型参数时。示例：

```cpp
template <typename T>
struct A {
    using Bar = void;
    void test();
};

template<>
struct A<void> { };

template <typename Bar>
void A<Bar>::test() {
    // In code sent to host compiler, nvcc will inject an address expression here, of the form:
    //   (void (A< Bar> ::*)(void))(&A::test))
    //  However, the class typedef 'Bar' (to void) shadows the template argument 'Bar',
    //  causing the address expression in A<int>::test to actually refer to:
    //    (void (A< void> ::*)(void))(&A::test))
    //  which doesn't take the address of the enclosing routine 'A<int>::test' correctly.
    auto lambda1 = [] __host__ __device__ { return 4; };
}

int main() {
    A<int> var;
    var.test();
}
```

6. 扩展 Lambda 不能定义在函数局部类（local class）内部。示例：

```cpp
void host_function() {
    struct MyStruct {
        void bar() {
            // ERROR, bar() is member of a class that is local to a function
            auto lambda2 = [] __host__ __device__ { return 0; };
        }
    };
}
```

7. 扩展 Lambda 的外围函数不能具有推导返回类型（deduced return type）。示例：

```cpp
auto host_function() {
    // ERROR, the return type of host_function() is deduced
    auto lambda3 = [] __host__ __device__ { return 0; };
}
```

8. 主机-设备扩展 Lambda 不能是泛型 Lambda（即形参类型为 `auto` 的 Lambda）。示例：

```cpp
void host_function() {
    // ERROR, __host__ __device__ extended lambdas cannot be a generic lambda
    auto lambda1 = [] __host__ __device__ (auto i) { return i; };

    // ERROR, a host-device extended lambda cannot be a generic lambda
    auto lambda2 = [] __host__ __device__ (auto... i) {
        return sizeof...(i);
    };
}
```

9. 如果外围函数是函数模板或成员函数模板的实例化，或者该函数是类模板的成员，则相应模板必须满足以下约束：
   - 模板最多只能有一个可变参数包（variadic parameter），且必须位于模板参数列表的最后。
   - 所有模板参数都必须具名。
   - 模板实例化实参类型不能涉及函数局部类型（扩展 Lambda 的闭包类型除外），也不能涉及 `private` 或 `protected` 类成员。

示例 1：

```cpp
template <template <typename...> class T,
          typename... P1,
          typename... P2>
void bar1(const T<P1...>, const T<P2...>) {
    // ERROR, enclosing function has multiple parameter packs
    auto lambda = [] __device__ { return 10; };
}

template <template <typename...> class T,
          typename... P1,
          typename    T2>
void bar2(const T<P1...>, T2) {
    // ERROR, for enclosing function, the parameter pack is not last in the template parameter list
    auto lambda = [] __device__ { return 10; };
}

template <typename T, T>
void bar3() {
    // ERROR, for enclosing function, the second template parameter is not named
    auto lambda = [] __device__ { return 10; };
}
```

示例 2：

```cpp
template <typename T>
void bar4() {
    auto lambda1 = [] __device__ { return 10; };
}

class MyStruct {
    struct MyNestedStruct {};

    friend int main();
};

int main() {
    struct MyLocalStruct {};
    // ERROR, enclosing function for device lambda in bar4() is instantiated with a type local to main
    bar4<MyLocalStruct>();

    // ERROR, enclosing function for device lambda in bar4 is instantiated with a type
    //        that is a private member of a class
    bar4<MyStruct::MyNestedStruct>();
}
```

10. 使用 Microsoft Visual Studio 主机编译器时，外围函数必须具有外部链接（external linkage）。这一限制源于该主机编译器不支持将非外部链接函数的地址用作模板实参，而 CUDA 编译器为支持扩展 Lambda 所做的代码变换依赖这些地址。

11. 使用 Microsoft Visual Studio 主机编译器时，不得在 `if constexpr` 代码块体内定义扩展 Lambda。

12. 扩展 Lambda 对被捕获变量具有以下限制：
    - 在发送给主机编译器的代码中，被捕获变量可能会先按值传递给一系列辅助函数，再用于直接初始化表示扩展 Lambda 闭包类型的类字段。而 C++ 标准规定被捕获变量应直接用于初始化闭包类型的字段。
    - 变量只能按值捕获（capture by value）。
    - 如果数组类型变量的维度大于 7，则不能被捕获。
    - 对于数组类型变量，在发送给主机编译器的代码中，闭包类型的数组字段会先进行默认初始化，再从被捕获数组变量的对应元素逐个拷贝赋值。因此，数组元素类型在主机代码中必须同时满足可默认构造（default-constructible）和可拷贝赋值（copy-assignable）。
    - 不能捕获作为可变实参包元素的函数形参。
    - 被捕获变量的类型不能是函数局部类型（扩展 Lambda 闭包类型除外），也不能是 `private` 或 `protected` 类成员。
    - 主机-设备扩展 Lambda 不支持初始化捕获（init-capture）。但设备扩展 Lambda 支持初始化捕获，除非初始化器是数组或 `std::initializer_list` 类型。
    - 扩展 Lambda 的函数调用运算符不是 `constexpr`；扩展 Lambda 的闭包类型不是字面量类型（literal type）。声明扩展 Lambda 时不能使用 `constexpr` 和 `consteval` 说明符。
    - 除非变量已在 `if constexpr` 代码块之外被隐式捕获，或显式出现在扩展 Lambda 的捕获列表中，否则不能在词法嵌套于扩展 Lambda 内部的 `if constexpr` 代码块中首次隐式捕获该变量。

示例：

```cpp
void host_function() {
    // CORRECT, an init-capture is allowed for an extended device-only lambda
    auto lambda1 = [x = 1] __device__ () { return x; };

    // ERROR, an init-capture is not allowed for an extended host-device lambda
    auto lambda2 = [x = 1] __host__ __device__ () { return x; };

    int a = 1;
    // ERROR, an extended __device__ lambda cannot capture variables by reference
    auto lambda3 = [&a] __device__ () { return a; };

    // ERROR, by-reference capture is not allowed for an extended device-only lambda
    auto lambda4 = [&x = a] __device__ () { return x; };

    struct MyStruct {};
    MyStruct s1;
    // ERROR, a type local to a function cannot be used in the type of a captured variable
    auto lambda6 = [s1] __device__ () { };

    // ERROR, an init-capture cannot be of type std::initializer_list
    auto lambda7 = [x = {11}] __device__ () { };

    std::initializer_list<int> b = {11,22,33};
    // ERROR, an init-capture cannot be of type std::initializer_list
    auto lambda8 = [x = b] __device__ () { };

    int  var     = 4;
    auto lambda9 = [=] __device__ {
        int result = 0;
        if constexpr(false) {
            //ERROR, An extended device-only lambda cannot first-capture 'var' in if-constexpr context
            result += var;
        }
        return result;
    };

    auto lambda10 = [var] __device__ {
        int result = 0;
        if constexpr(false) {
            // CORRECT, 'var' already listed in explicit capture list for the extended lambda
            result += var;
        }
        return result;
    };

    auto lambda11 = [=] __device__ {
        int result = var;
        if constexpr(false) {
            // CORRECT, 'var' already implicit captured outside the 'if-constexpr' block
            result += var;
        }
        return result;
    };
}
```

13. 解析函数时，CUDA 编译器会为函数中的每个扩展 Lambda 分配一个计数值，该计数值会编码进传递给主机编译器的替换命名类型中。因此，函数中扩展 Lambda 的存在与否及相对顺序不得依赖于 `__CUDA_ARCH__` 的特定取值，也不得依赖于 `__CUDA_ARCH__` 是否已定义。示例：

```cpp
template <typename T>
__global__ void kernel(T in) { in(); }

__host__ __device__ void host_device_function() {
    // ERROR, the number and relative declaration order of
    //        extended lambdas depend on __CUDA_ARCH__
#if defined(__CUDA_ARCH__)
    auto lambda1 = [] __device__ { return 0; };
    auto lambda2 = [] __host__ __device__ { return 10; };
#endif
    auto lambda3 = [] __device__ { return 4; };
    kernel<<<1, 1>>>(lambda3);
}
```

14. 如前所述，CUDA 编译器会将主机函数中定义的设备扩展 Lambda 替换为命名空间作用域中定义的占位类型。除非特征 `__nv_is_extended_device_lambda_with_preserved_return_type()` 对该扩展 Lambda 的闭包类型返回 `true`，否则该占位类型不会定义与原始 Lambda 声明等价的 `operator()` 函数。因此，在主机代码中尝试推断此类 Lambda 的 `operator()` 返回类型或参数类型可能会出错——因为主机编译器处理的代码在语义上与 CUDA 编译器处理的输入代码不同。不过，在设备代码中对 `operator()` 的返回类型或参数类型进行自省（introspection）是允许的。注意，该限制不适用于主机-设备扩展 Lambda，也不适用于 `__nv_is_extended_device_lambda_with_preserved_return_type()` 返回 `true` 的设备扩展 Lambda。示例：

```cpp
#include <cuda/std/type_traits>

const char& getRef(const char* p) { return *p; }

void foo() {
    auto lambda1 = [] __device__ { return "10"; };
    // ERROR, attempt to extract the return type of a device lambda in host code
    cuda::std::result_of<decltype(lambda1)()>::type xx1 = "abc";

    auto lambda2 = [] __host__ __device__ { return "10"; };

    // CORRECT, lambda2 represents a host-device extended lambda
    cuda::std::result_of<decltype(lambda2)()>::type xx2 = "abc";

    auto lambda3 = [] __device__ () -> const char* { return "10"; };

    // CORRECT, lambda3 represents a device extended lambda with preserved return type
    cuda::std::result_of<decltype(lambda3)()>::type xx2 = "abc";
    static_assert(cuda::std::is_same_v<cuda::std::result_of<decltype(lambda3)()>::type, const char*>);

    auto lambda4 = [] __device__ (char x) -> decltype(getRef(&x)) { return 0; };
    // lambda4's return type is not preserved because it references the operator()'s
    // parameter types in the trailing return type.
    static_assert(!__nv_is_extended_device_lambda_with_preserved_return_type(decltype(lambda4)));
}
```

15. 对于仅设备端扩展 Lambda（extended device-only lambda）：
    - 对 `operator()` 参数类型的自省仅在设备端代码中受支持。
    - 对 `operator()` 返回类型的自省仅在设备端代码中受支持，除非特征函数 `__nv_is_extended_device_lambda_with_preserved_return_type()` 返回 `true`。

16. 如果扩展 Lambda 从主机代码传递到设备代码（例如作为 `__global__` 函数的实参），则 Lambda 函数体中任何捕获变量的表达式都必须保持不变，不得随 `__CUDA_ARCH__` 宏是否定义或其取值而改变。这一限制是因为 Lambda 闭包类的内存布局取决于编译器处理 Lambda 表达式时遇到被捕获变量的顺序；如果设备编译与主机编译生成的闭包类布局不一致，程序执行将出错。示例：

```cpp
__device__ int result;

template <typename T>
__global__ void kernel(T in) { result = in(); }

void foo(void) {
    int x1 = 1;
    // ERROR, "x1" is only captured when __CUDA_ARCH__ is defined.
    auto lambda1 = [=] __host__ __device__ {
#ifdef __CUDA_ARCH__
        return x1 + 1;
#else
        return 10;
#endif
    };
    kernel<<<1, 1>>>(lambda1);
}
```

17. 如前所述，CUDA 编译器会在发送给主机编译器的代码中将仅设备端扩展 Lambda 表达式替换为占位类型实例。该占位类型在主机代码中不定义向函数指针转换的转换运算符，但设备代码中提供该转换运算符。注意，此限制不适用于主机-设备扩展 Lambda。示例：

```cpp
template <typename T>
__global__ void kernel(T in) {
    int (*fp)(double) = in;
    fp(0); // CORRECT, conversion in device code is supported
    auto lambda1 = [](double) { return 1; };
}

void foo() {
    auto lambda_device      = [] __device__ (double) { return 1; };
    auto lambda_host_device = [] __host__ __device__ (double) { return 1; };
    kernel<<<1, 1>>>(lambda_device);
    kernel<<<1, 1>>>(lambda_host_device);

    // CORRECT, conversion for a __host__ __device__ lambda is supported in host code
    int (*fp1)(double) = lambda_host_device;

    // ERROR, conversion for a device lambda is not supported in host code
    int (*fp2)(double) = lambda_device;
}
```

18. 如前所述，CUDA 编译器会在发送给主机编译器的代码中将仅设备端或主机-设备扩展 Lambda 表达式替换为占位类型实例。该占位类型可能定义 C++ 特殊成员函数（例如构造函数和析构函数）。因此，对于扩展 Lambda 的闭包类型，某些标准 C++ 类型特征在 CUDA 前端编译器与主机编译器中可能给出不同的结果。受影响的类型特征包括：`std::is_trivially_copyable`、`std::is_trivially_constructible`、`std::is_trivially_copy_constructible`、`std::is_trivially_move_constructible`、`std::is_trivially_destructible`。务必注意不要在 `__global__`、`__device__`、`__constant__` 或 `__managed__` 函数模板或变量模板的实例化中使用这些特征的结果。示例：

```cpp
#include <cstdio>
#include <type_traits>

template <bool b>
void __global__ kernel() { printf("hi"); }

template <typename T>
void kernel_launch() {
    // ERROR, this kernel launch may fail, because CUDA frontend compiler and host compiler
    //        may disagree on the result of std::is_trivially_copyable_v trait on the
    //        closure type of the extended lambda
    kernel<std::is_trivially_copyable_v<T>><<<1,1>>>();
    cudaDeviceSynchronize();
}

int main() {
    int  x       = 0;
    auto lambda1 = [=] __host__ __device__ () { return x; };
    kernel_launch<decltype(lambda1)>();
}
```

CUDA 编译器会针对上述第 `1-12` 条所描述的部分情形生成编译诊断信息；但对于后续条目（原文编号 `13-17` 及上述占位类型特征情形）不会生成诊断信息，而主机编译器在编译生成代码时可能会失败。

### 5.3.8.5. 主机-设备 Lambda 优化说明

与仅设备端 Lambda 不同，主机-设备 Lambda 可以从主机代码中调用。如前所述，CUDA 编译器会将主机代码中定义的扩展 Lambda 替换为具名占位类型的实例。扩展主机-设备 Lambda 的占位类型通过**间接函数调用**来调用原始 Lambda 的 `operator()`。（如果扩展 Lambda 模式未启用，上述特征将始终返回 `false`。）

间接函数调用的存在可能导致主机编译器对扩展主机-设备 Lambda 的优化力度不如隐式或显式仅 `__host__` 的 Lambda。在后者情况下，主机编译器可以轻松将 Lambda 函数体内联（inline）到调用上下文中；但在遇到扩展主机-设备 Lambda 时，主机编译器可能难以直接内联原始 Lambda 函数体。

### 5.3.8.6. 按值捕获 `*this`

根据 C++11/C++14 规则，当 Lambda 定义在非 `static` 类成员函数内且 Lambda 函数体引用了类成员变量时，必须按值捕获类的 `this` 指针而非直接捕获所引用的成员变量。如果该 Lambda 是定义在主机函数中的扩展设备 Lambda 或扩展主机-设备 Lambda 并在 GPU 上执行，而 `this` 指针指向的是主机内存，则在 GPU 上访问该成员变量将导致运行时错误。

示例：

```cpp
#include <cstdio>

template <typename T>
__global__ void foo(T in) { printf("value = %d\n", in()); }

struct MyStruct {
    int var;

    __host__ __device__ MyStruct() : var(10) {};

    void run() {
        auto lambda1 = [=] __device__ {
            // reference to "var" causes the 'this' pointer (MyStruct*) to be captured by value
            return var + 1;
        };
        // Kernel launch fails at run time because 'this->var' is not accessible from the GPU
        foo<<<1, 1>>>(lambda1);
        cudaDeviceSynchronize();
    }
};

int main() {
    MyStruct s1;
    s1.run();
}
```

C++17 引入了新的 `*this` 捕获模式来解决此问题。在此模式下，编译器会拷贝 `*this` 所指代的对象，而不是按值捕获 `this` 指针。关于 `*this` 捕获模式的详细说明参见提案 P0018R3。

当使用 `--extended-lambda` 标志时，CUDA 编译器支持对定义在 `__device__` 和 `__global__` 函数中的 Lambda 以及定义在主机代码中的仅设备端扩展 Lambda 使用 `*this` 捕获模式。

以下为使用 `*this` 捕获模式修改后的上述示例：

```cpp
#include <cstdio>

template <typename T>
__global__ void foo(T in) { printf("\n value = %d", in()); }

struct MyStruct {
    int var;
    __host__ __device__ MyStruct() : var(10) { };

    void run() {
        // note the "*this" capture specification
        auto lambda1 = [=, *this] __device__ {
            // reference to "var" causes the object denoted by '*this' to be captured by
            // value, and the GPU code will access 'copy_of_star_this->var'
            return var + 1;
        };
        // Kernel launch succeeds
        foo<<<1, 1>>>(lambda1);
        cudaDeviceSynchronize();
    }
};

int main() {
    MyStruct s1;
    s1.run();
}
```

对于主机代码中未标注执行空间的 Lambda 或扩展主机-设备 Lambda，除非所选语言方言已启用 `*this` 捕获，否则不允许使用 `*this` 捕获模式。以下示例展示了受支持和不受支持的用法：

```cpp
struct MyStruct {
    int var;
    __host__ __device__ MyStruct() : var(10) { };

    void host_function() {
        // CORRECT, use in an extended device-only lambda
        auto lambda1 = [=, *this] __device__ { return var; };

        // Use in an extended host-device lambda
        // Error if *this capture not enabled by language dialect
        auto lambda2 = [=, *this] __host__ __device__ { return var; };

        // Use in an non-annotated lambda in host function
        // Error if *this capture not enabled by language dialect
        auto lambda3 = [=, *this]  { return var; };
    }

    __device__ void device_function() {
        // CORRECT, use in a lambda defined in a device-only function
        auto lambda1 = [=, *this] __device__ { return var; };

        // CORRECT, use in a lambda defined in a device-only function
        auto lambda2 = [=, *this] __host__ __device__ { return var; };

        // CORRECT, use in a lambda defined in a device-only function
        auto lambda3 = [=, *this]  { return var; };
    }

    __host__ __device__ void host_device_function() {
        // CORRECT, use in an extended device-only lambda
        auto lambda1 = [=, *this] __device__ { return var; };

        // Use in an extended host-device lambda
        // Error if *this capture not enabled by language dialect
        auto lambda2 = [=, *this] __host__ __device__ { return var; };

        // Use in an unannotated lambda in a host-device function
        // Error if *this capture not enabled by language dialect
        auto lambda3 = [=, *this]  { return var; };
    }
};
```

### 5.3.8.7. 实参依赖查找（ADL）

如前所述，CUDA 编译器在调用主机编译器之前会将扩展 Lambda 表达式替换为占位类型。占位类型的一个模板实参使用了包含原始 Lambda 表达式的外围函数的地址。对于任何实参类型涉及该扩展 Lambda 闭包类型的主机函数调用，这都可能导致额外的命名空间参与实参依赖查找（Argument-Dependent Lookup, ADL），从而使主机编译器选中错误的函数。

示例：

```cpp
namespace N1 {

struct MyStruct {};

template <typename T>
void my_function(T);

}; // namespace N1

namespace N2 {

template <typename T>
int my_function(T);

template <typename T>
void run(T in) { my_function(in); }

} // namespace N2

void bar(N1::MyStruct in) {
    // For extended device-only lambda, the code sent to the host compiler is replaced with
    // the placeholder type instantiation expression
    //    ' __nv_dl_wrapper_t< __nv_dl_tag<void (*)(N1::MyStruct in),(&bar),1> > { }'
    //
    // As a result, the namespace 'N1' participates in ADL lookup of the
    // call to "my_function()" in the body of N2::run, causing ambiguity.
    auto lambda1 = [=] __device__ { };
    N2::run(lambda1);
}
```

在上述示例中，CUDA 编译器将扩展 Lambda 替换为了涉及 `N1` 命名空间的占位类型。因此，`N1` 命名空间会参与 `N2::run()` 函数体中对 `my_function(in)` 的 ADL 查找，导致发现多个重载候选（`N1::my_function` 与 `N2::my_function`）并引发主机端编译失败。

## 5.3.9. 多态函数封装器（Polymorphic Function Wrappers）

`nvfunctional` 头文件提供了一个多态函数封装器类模板 `nvstd::function`。该类模板的实例可以存储、拷贝并调用任意可调用目标（例如 Lambda 表达式）。`nvstd::function` 可同时用于主机端与设备端代码。

示例：

```cpp
#include <nvfunctional>

__host__            int host_function()        { return 1; }
__device__          int device_function()      { return 2; }
__host__ __device__ int host_device_function() { return 3; }

__global__ void kernel(int* result) {
    nvstd::function<int()> fn1 = device_function;
    nvstd::function<int()> fn2 = host_device_function;
    nvstd::function<int()> fn3 = [](){ return 10; };
    *result                    = fn1() + fn2() + fn3();
}

__host__ __device__ void host_device_test(int* result) {
    nvstd::function<int()> fn1 = host_device_function;
    nvstd::function<int()> fn2 = [](){ return 10; };
    *result                    = fn1() + fn2();
}

__host__ void host_test(int* result) {
    nvstd::function<int()> fn1 = host_function;
    nvstd::function<int()> fn2 = host_device_function;
    nvstd::function<int()> fn3 = [](){ return 10; };
    *result                    = fn1() + fn2() + fn3();
}
```

非法情形：

- 主机代码中的 `nvstd::function` 实例不能使用 `__device__` 函数的地址或 `operator()` 为 `__device__` 函数的仿函数进行初始化。
- 同理，设备代码中的 `nvstd::function` 实例不能使用 `__host__` 函数的地址或 `operator()` 为 `__host__` 函数的仿函数进行初始化。
- `nvstd::function` 实例不能在运行时从主机代码传递到设备代码（反之亦然）。
- 如果 `__global__` 函数是从主机代码启动的，则不能将 `nvstd::function` 用作该 `__global__` 函数的形参类型。

非法情形示例：

```cpp
#include <nvfunctional>

__device__ int device_function() { return 1; }
__host__   int host_function() { return 3; }
auto       lambda_host  = [] { return 0; };

__global__ void k() {
    nvstd::function<int()> fn1 = host_function; // ERROR, initialized with address of __host__ function
    nvstd::function<int()> fn2 = lambda_host;   // ERROR, initialized with address of functor with
                                                //        __host__ operator() function
}

__global__ void kernel(nvstd::function<int()> f1) {}

void foo(void) {
    auto lambda_device = [=] __device__ { return 1; };

    nvstd::function<int()> fn1 = device_function; // ERROR, initialized with address of __device__ function
    nvstd::function<int()> fn2 = lambda_device;   // ERROR, initialized with address of functor with
                                                  //        __device__ operator() function
    kernel<<<1, 1>>>(fn2);                        // ERROR, passing nvstd::function from host to device
}
```

`nvstd::function` 在 `nvfunctional` 头文件中的定义如下：

```cpp
namespace nvstd {

template <typename RetType, typename ...ArgTypes>
class function<RetType(ArgTypes...)> {
public:
    // constructors
    __device__ __host__ function() noexcept;
    __device__ __host__ function(nullptr_t) noexcept;
    __device__ __host__ function(const function&);
    __device__ __host__ function(function&&);

    template<typename F>
    __device__ __host__ function(F);

    // destructor
    __device__ __host__ ~function();

    // assignment operators
    __device__ __host__ function& operator=(const function&);
    __device__ __host__ function& operator=(function&&);
    __device__ __host__ function& operator=(nullptr_t);
    template<typename F>
    __device__ __host__ function& operator=(F&&);

    // swap
    __device__ __host__ void swap(function&) noexcept;

    // function capacity
    __device__ __host__ explicit operator bool() const noexcept;

    // function invocation
    __device__ RetType operator()(ArgTypes...) const;
};

// null pointer comparisons
template <typename R, typename... ArgTypes>
__device__ __host__
bool operator==(const function<R(ArgTypes...)>&, nullptr_t) noexcept;

template <typename R, typename... ArgTypes>
__device__ __host__
bool operator==(nullptr_t, const function<R(ArgTypes...)>&) noexcept;

template <typename R, typename... ArgTypes>
__device__ __host__
bool operator!=(const function<R(ArgTypes...)>&, nullptr_t) noexcept;

template <typename R, typename... ArgTypes>
__device__ __host__
bool operator!=(nullptr_t, const function<R(ArgTypes...)>&) noexcept;

// specialized algorithms
template <typename R, typename... ArgTypes>
__device__ __host__
void swap(function<R(ArgTypes...)>&, function<R(ArgTypes...)>&);

} // namespace nvstd
```

## 5.3.10. C/C++ 语言限制

### 5.3.10.1. 不受支持的特性

- 设备端代码不支持运行时类型信息（RTTI）与异常机制：
  - `typeid` 关键字
  - `dynamic_cast` 关键字
  - `try`/`catch`/`throw` 关键字
- 在设备端代码中，`long double` 被当作 `double` 处理。
- 任何平台均不支持三字母词（trigraphs）；Windows 平台不支持双字母词（digraphs）。
- 用户自定义的 `operator new`、`operator new[]`、`operator delete` 或 `operator delete[]` 不能用于替换编译器提供的对应内建版本，在主机端和设备端均属于未定义行为。

### 5.3.10.2. 命名空间保留

除非另有说明，在顶层命名空间 `cuda::`、`nv::` 或 `cooperative_groups::` 以及其任意嵌套命名空间中添加定义均属于未定义行为。允许将 `cuda::` 作为子命名空间使用，如下所示：

示例：

```cpp
namespace cuda {   // same for "nv" and "cooperative_groups" namespaces

struct foo;        // ERROR, class declaration in the "cuda" namespace

void bar();        // ERROR, function declaration in the "cuda" namespace

namespace utils {} // ERROR, namespace declaration in the "cuda" namespace

} // namespace cuda
```

```cpp
namespace utils {
namespace cuda {

// CORRECT, namespace "cuda" may be used nested within a non-reserved namespace
void bar();

} // namespace cuda
} // namespace utils

// ERROR, Equivalent to adding symbols to namespace "cuda" at global scope
using namespace utils;
```

### 5.3.10.3. 指针与内存地址

指针解引用（`*pointer`、`pointer->member`、`pointer[0]`）仅允许在关联内存所处的同一执行空间中进行。以下情形会导致未定义行为，最常见表现为段错误（segmentation fault）及应用程序终止：

- 在主机端解引用指向全局内存（global memory）、共享内存（shared memory）或常量内存（constant memory）的指针。
- 在设备端代码中解引用指向主机内存的指针。

对函数指针存在以下限制：

- 不允许在主机代码中获取 `__device__` 函数的地址。
- 在主机代码中获取的 `__global__` 函数地址不能用于设备代码中；同理，在设备代码中获取的 `__global__` 函数地址也不能用于主机代码中。

如“内存空间说明符（Memory Space Specifiers）”一节所述，通过 `cudaGetSymbolAddress()` 获取的 `__device__` 或 `__constant__` 变量的地址只能在主机代码中使用。

### 5.3.10.4. 变量

#### 5.3.10.4.1. 局部变量

在主机上执行的函数内部，非 `extern` 变量声明不允许使用 `__device__`、`__tile__`、`__shared__`、`__managed__` 和 `__constant__` 内存空间说明符。

示例：

```cpp
__host__ void host_function() {
    int x;                   // CORRECT, __host__ variable
    __device__   int y;      // ERROR,   __device__ variable declaration within a host function
    __tile__     int z;      // ERROR,   __tile__ variable declaration within a host function
    __shared__   int w;      // ERROR,   __shared__ variable declaration within a host function
    __managed__  int h;      // ERROR,   __managed__ variable  declaration within a host function
    __constant__ int i;      // ERROR,   __constant__ variable declaration within a host function
    extern __device__ int j; // CORRECT, extern __device__ variable
}
```

在设备上执行的函数内部，既非 `extern` 也非 `static` 的变量声明不允许使用 `__device__`、`__tile__`、`__constant__` 和 `__managed__` 内存空间说明符。

```cpp
__device__ void device_function() {
    int x;                   // CORRECT, __device__ variable
    __constant__      int y; // ERROR,   __constant__ variable declaration within a device function
    __managed__       int z; // ERROR,   __managed__ variable  declaration within a device function
    extern __device__ int k; // CORRECT, extern __device__ variable
}
```

另请参阅 [5.3.10.4.4. `static` 变量](#531044-static-变量)一节。

#### 5.3.10.4.2. `const` 限定变量

在全局、命名空间或类作用域中声明且不带内存空间标注（`__device__`、`__tile__` 或 `__constant__`）的 `const` 限定变量被视为主机变量。设备代码不能包含对该变量的引用或获取其地址。

若满足以下全部条件，该变量可在设备代码中直接使用：

- 在使用点之前已通过常量表达式完成初始化；
- 类型未被 `volatile` 限定；
- 其类型为以下之一：
  - 内建整型（built-in integral type）；或
  - 内建浮点型（built-in floating point type），但主机编译器为 Microsoft Visual Studio 时除外。

从 C++14 开始，建议使用 `constexpr` 或 `inline constexpr`（C++17）变量替代 `const` 限定变量。`constexpr` 变量不受上述类型限制，可直接在设备代码中使用。

`__managed__` 变量不支持 `const` 限定类型。

示例：

```cpp
const            int   ConstVar          = 10;
const            float ConstFloatVar     = 5.0f;
inline constexpr float ConstexprFloatVar = 5.0f; // C++17

struct MyStruct {
    static const            int   ConstVar          = 20;
//  static const             float ConstFloatVar     = 5.0f; // ERROR, static const variables cannot be float
    static inline constexpr float ConstexprFloatVar = 5.0f; // CORRECT
};

extern const int ExternVar;

__device__ void foo() {
    int array1[ConstVar];                     // CORRECT
    int array2[MyStruct::ConstVar];           // CORRECT

    const     float var1 = ConstFloatVar;     // CORRECT, except when the host compiler is Microsoft Visual Studio.
    constexpr float var2 = ConstexprFloatVar; // CORRECT
//  int             var3 = ExternVar;          // ERROR, "ExternVar" is not initialized with a constant expression
//  int&            var4 = ConstVar;           // ERROR, reference to host variable
//  int*            var5 = &ConstVar;          // ERROR, address of host variable
}
```

#### 5.3.10.4.3. `volatile` 限定变量

> **注意**：支持 `volatile` 关键字是为了保持与 ISO C++ 的兼容性。然而，该关键字尚未被弃用的用途中几乎没有任何一项适用于 GPU。

对 `volatile` 限定对象的读写操作**并非原子操作**，它们会被编译为一条或多条 volatile 指令，并且**不保证**：

- 内存操作的顺序（ordering）；或
- 硬件实际执行的内存操作次数与 PTX 指令条数一致。

在 Tile 代码中，`volatile` 关键字对内存访问行为没有任何影响。

CUDA C++ 中的 `volatile` **不适用于**以下场景：

- **线程间同步（Inter-Thread Synchronization）**：请改用 `cuda::atomic_ref`、`cuda::atomic` 或原子函数（Atomic Functions）。原子内存操作提供线程间同步保证，且性能优于 `volatile` 操作；而 CUDA C++ 的 `volatile` 操作不提供任何线程间同步保证，因此不适用于此目的。以下示例展示了如何使用原子操作在两个线程之间传递消息：

  **使用 `cuda::atomic_ref`**：

```cpp
#include <cuda/atomic>

__global__ void kernel(int* flag, int* data) {
    cuda::atomic_ref<int, cuda::thread_scope_device> atomic_ref{*flag};
    if (threadIdx.x == 0) {
        // Consumer: blocks until flag is set by producer, then reads data
        while(atomic_ref.load(cuda::memory_order_acquire) == 0)
            ;
        if (*data != 42)
            __trap(); // Errors if wrong data read
    }
    else if (threadIdx.x == 1) {
        // Producer: writes data then sets flag
        *data = 42;
        atomic_ref.store(1, cuda::memory_order_release);
    }
}
```

  **使用 `cuda::atomic`**：

```cpp
#include <cuda/atomic>

__global__ void kernel(cuda::atomic<int, cuda::thread_scope_device>* flag, int* data) {
    if (threadIdx.x == 0) {
        // Consumer: blocks until flag is set by producer, then reads data
        while(flag->load(cuda::memory_order_acquire) == 0)
            ;
        if (*data != 42)
            __trap(); // Errors if wrong data read
    }
    else if (threadIdx.x == 1) {
        // Producer: writes data then sets flag
        *data = 42;
        flag->store(1, cuda::memory_order_release);
    }
}
```

  **使用原子函数（`atomicAdd` 与 `atomicExch`）**：

```cpp
__global__ void kernel(int* flag, int* data) {
    if (threadIdx.x == 0) {
        // Consumer: blocks until flag is set by producer, then reads data
        while(atomicAdd(flag, 0) == 0)
            ;                // Load with Relaxed Read-Modify-Write
        __threadfence();     // SequentiallyConsistent fence
        if (*data != 42)
            __trap();        // Errors if wrong data read
    } else if (threadIdx.x == 1) {
        // Producer: writes data then sets flag
        *data = 42;
        __threadfence();     // SequentiallyConsistent fence
        atomicExch(flag, 1); // Store with Relaxed Read-Modify-Write
    }
}
```

- **内存映射 I/O（Memory Mapped IO, MMIO）**：请改用内联 PTX 中的 PTX MMIO 操作。PTX MMIO 操作严格保持所执行的内存访问次数；而 CUDA C++ 的 `volatile` 操作不保证保留访问次数，可能以不确定的方式执行多于或少于请求次数的访问，因此不适用于 MMIO。以下示例展示了如何使用 PTX MMIO 操作读写寄存器：

```cpp
__global__ void kernel(int* mmio_reg0, int* mmio_reg1) {
    // Write to MMIO register:
    int value = 13;
    asm volatile("st.relaxed.mmio.sys.u32 [%0], %1;"
        :
        : "l"(mmio_reg0), "r"(value) : "memory");

    // Read MMIO register:
    asm volatile("ld.relaxed.mmio.sys.u32 %0, [%1];"
        : "=r"(value)
        : "l"(mmio_reg1) : "memory");

    if (value != 42)
        __trap(); // Errors if wrong data read
}
```

#### 5.3.10.4.4. `static` 变量

设备函数中允许使用 `static` 局部变量。

外围函数的每个执行空间都会使用各自独立的 `static` 变量副本。例如：

- `__host__ __device__` 函数在主机执行路径和设备执行路径中各有一份独立的 `static` 变量副本。
- `__tile__ __device__` 函数在 Tile 执行路径和 SIMT 执行路径中各有一份独立的 `static` 变量副本。

如果函数带有 `__host__` 执行空间说明符，则带有显式内存空间说明符的 `static` 变量（如 `static __device__`/`__tile__`/`__constant__`/`__shared__`/`__managed__`）仅在定义了 `__CUDA_ARCH__` 时才被允许。

函数作用域 `static` 变量的合法与非法用法示例如下：

```cpp
struct TrivialStruct {
    int x;
};

struct NonTrivialStruct {
    __device__ NonTrivialStruct(int x) {}
};

__device__ void device_function(int x) {
    static int v1;              // CORRECT, implicit __device__ memory space specifier
    static int v2 = 11;         // CORRECT, implicit __device__ memory space specifier
//  static int v3 = x;           // ERROR, dynamic initialization is not allowed

    static __managed__  int v4; // CORRECT, explicit
    static __device__   int v5; // CORRECT, explicit
    static __constant__ int v6; // CORRECT, explicit
    static __shared__   int v7; // CORRECT, explicit

    static TrivialStruct    s1;     // CORRECT, implicit __device__ memory space specifier
    static TrivialStruct    s2{22}; // CORRECT, implicit __device__ memory space specifier
//  static TrivialStruct    s3{x};   // ERROR, dynamic initialization is not allowed
//  static NonTrivialStruct s4{3};   // ERROR, dynamic initialization is not allowed
}
```

```cpp
__host__ __device__ void host_device_function() {
    static            int v1; // CORRECT, implicit __device__ memory space specifier
//  static __device__ int v2;  // ERROR, __device__-only variable inside a host-device function
#ifdef __CUDA_ARCH__
    static __device__ int v3; // CORRECT, declaration is only visible during device compilation
#else
    static int v4;            // CORRECT, declaration is only visible during host compilation
#endif
}
```

```cpp
#include <cassert>

__host__ __device__ int host_device_function() {
    static int v = 0;
    v++;
    return v;
}

__global__ void kernel() {
    int ret = host_device_function(); // v = 1
    assert(ret == 4);                 // FAIL
}

int main() {
    host_device_function();           // v = 1
    host_device_function();           // v = 2
    int ret = host_device_function(); // v = 3
    assert(ret == 3);                 // OK
    kernel<<<1, 1>>>();
    cudaDeviceSynchronize();
}
```

#### 5.3.10.4.5. `extern` 变量

在全程序编译模式（whole program compilation mode）下，不能使用 `extern` 关键字定义具有外部链接的 `__device__`、`__tile__`、`__shared__`、`__managed__` 和 `__constant__` 变量。对于 `__tile__` 变量，该限制在分离编译模式（separate compilation mode）下同样适用。

唯一的例外是动态分配的 `__shared__` 变量（详见“共享内存动态分配（Dynamic Allocation of Shared Memory）”一节）。

```cpp
__device__        int x; // OK
extern __device__ int y; // ERROR in whole program compilation mode
extern __shared__ int z; // OK
```

### 5.3.10.5. 函数

#### 5.3.10.5.1. 递归

`__global__`、`__tile_global__` 和 `__tile__` 函数不支持递归，而 `__device__` 和 `__host__ __device__` 函数没有此限制。

#### 5.3.10.5.2. 外部链接（External Linkage）

跨多个翻译单元具有外部链接的设备变量或设备函数需要启用分离编译模式（separate compilation mode）。

在分离编译模式下，如果某个翻译单元要求存在某个 `__device__` 或 `__global__` 函数的定义（即发生单一定义规则使用，One Definition Rule-use / ODR-use），则该函数的所有参数类型与返回类型在该翻译单元中都必须是完整类型（complete type）。

示例：

```cpp
//first.cu:
struct S;                   // forward declaration
__device__ void foo(S);     // ERROR, type 'S' is an incomplete type
__device__ auto* ptr = foo; // ODR-use, address taken

int main() {}
```

```cpp
//second.cu:
struct S {};               // struct definition
__device__ void foo(S) {}  // function definition
```

```bash
# compiler invocation
$ nvcc -std=c++14 -rdc=true first.cu second.cu -o prog
nvlink error   : Prototype doesn't match for '_Z3foo1S' in '/tmp/tmpxft_00005c8c_00000000-18_second.o',
                 first defined in '/tmp/tmpxft_00005c8c_00000000-18_second.o'
nvlink fatal   : merge_elf failed
```

#### 5.3.10.5.3. 形式参数（Formal Parameters）

形式参数上不允许使用 `__device__`、`__tile__`、`__shared__`、`__managed__` 和 `__constant__` 内存空间说明符。

```cpp
void device_function1(__device__ int x) { } // ERROR, __device__ parameter
void device_function2(__shared__ int x) { } // ERROR, __shared__ parameter
```

#### 5.3.10.5.4. `__global__` 函数参数

`__global__` 或 `__tile_global__` 函数受以下限制：

- 不能具有可变数量的参数，即不支持 C 语言的省略号语法 `...` 与 `va_list` 类型。允许使用 C++11 可变参数模板，但须遵守 [5.3.11.5. `__global__` 可变参数模板](#53115-__global__-可变参数模板)一节中的限制。
- 函数参数通过常量内存传递给设备，其总大小上限为 **32,764 字节**。
- 函数参数不能是 `std::initializer_list` 类型。
- 使用多态类（包含 `virtual`）作为参数属于未定义行为。
- 允许使用 Lambda 表达式与闭包类型，但须遵守 [5.3.8.1. Lambda 表达式与 `__global__` 函数参数](#5381-lambda-表达式与-__global__-函数参数)一节中的限制。
- 对于 `__tile_global__` 函数，其函数参数不能是按值传递的类（`class`）、结构体（`struct`）或联合体（`union`）。

#### 5.3.10.5.5. `__global__` 函数参数传递

从设备代码启动 `__global__` 函数时，每个实参都必须是可平凡拷贝（trivially copyable）且可平凡析构（trivially destructible）的。

从主机代码启动 `__global__` 函数时，实参类型可以是不可平凡拷贝或不可平凡析构的；但是对这些类型的处理**不遵循标准 C++ 模型**，具体差异如下。用户代码必须确保这一流程不影响程序正确性。与标准 C++ 的差异体现在两个方面：

- **原始内存拷贝替代拷贝构造函数调用**：CUDA 运行时通过直接拷贝原始内存内容（最终可能使用 `memcpy`）将核函数实参传递给 `__global__` 函数。如果某个实参不是可平凡拷贝的且定义了用户自定义的拷贝构造函数，则在主机到设备的拷贝过程中，拷贝构造函数的操作与副作用会被跳过。示例：

```cpp
#include <cassert>

struct MyStruct {
    int  value = 1;
    int* ptr;

    MyStruct() = default;

    __host__ __device__ MyStruct(const MyStruct&) { ptr = &value; }
};

__global__ void device_function(MyStruct my_struct) {
    // this assert fails because "my_struct" is obtained by copying
    // the raw memory content and the copy constructor is skipped.
    assert(my_struct.ptr == &my_struct.value); // FAIL
}

void host_function(MyStruct my_struct) {
    assert(my_struct.ptr == &my_struct.value); // CORRECT
}

int main() {
    MyStruct my_struct;
    host_function(my_struct);
    device_function<<<1, 1>>>(my_struct); // copy constructor invoked in the host-side only
    cudaDeviceSynchronize();
}
```

- **析构函数可能在 `__global__` 函数执行完毕前就被调用**：核函数启动与主机执行是异步的。因此，如果 `__global__` 函数的实参具有非平凡析构函数，该析构函数可能在 `__global__` 函数尚未执行结束时就在主机代码中执行，从而破坏依赖析构函数副作用的程序。示例：

```cpp
#include <cassert>

__managed__ int var = 0;

struct MyStruct {
    __host__ __device__ ~MyStruct() { var = 3; }
};

__global__ void device_function(MyStruct my_struct) {
    assert(var == 0); // FAIL, MyStruct::~MyStruct() sets the value to 3
}

int main() {
    MyStruct my_struct;
    // GPU kernel execution is asynchronous with host execution.
    // As a result, MyStruct::~MyStruct() could be executed before
    // the kernel finishes executing.
    device_function<<<1, 1>>>(my_struct);
    cudaDeviceSynchronize();
}
```

### 5.3.10.6. 类（Classes）

#### 5.3.10.6.1. 类类型变量

带有 `__device__`、`__tile__`、`__constant__`、`__managed__` 或 `__shared__` 内存空间的变量定义，其类类型不能具有非空构造函数或非空析构函数。在翻译单元中的某一点，如果某类类型的构造函数是平凡的（trivial），或者同时满足以下全部条件，则该构造函数被视为**空构造函数（empty）**：

- 该构造函数已被定义；
- 该构造函数无形参、初始化列表为空，且函数体为空复合语句；
- 所属类没有 `virtual` 函数、`virtual` 基类或非 `static` 数据成员初始化器；
- 其所有基类的默认构造函数均可视为空构造函数；
- 该类中所有类类型（或其数组）的非 `static` 数据成员的默认构造函数均可视为空构造函数。

在翻译单元中的某一点，如果某类的析构函数是平凡的，或者同时满足以下全部条件，则该析构函数被视为**空析构函数（empty）**：

- 该析构函数已被定义；
- 该析构函数体为空复合语句；
- 所属类没有 `virtual` 函数或 `virtual` 基类；
- 其所有基类的析构函数均可视为空析构函数；
- 该类中所有类类型（或其数组）的非 `static` 数据成员的析构函数均可视为空析构函数。

#### 5.3.10.6.2. 数据成员

`class`、`struct` 和 `union` 的数据成员不允许使用 `__device__`、`__tile__`、`__shared__`、`__managed__` 和 `__constant__` 内存空间说明符。

仅支持在编译期求值的 `static` 数据成员，例如 `const` 限定变量和 `constexpr` 变量。

```cpp
struct MyStruct {
   static inline constexpr int value1 = 10; // C++17
   static constexpr        int value2 = 10; // C++11
   static const            int value3 = 10;
// static                  int value4; // ERROR
};
```

#### 5.3.10.6.3. 函数成员

`__global__` 和 `__tile_global__` 函数不能作为 `struct`、`class` 或 `union` 的成员函数。

允许在 `friend` 声明中声明 `__global__` 或 `__tile_global__` 函数，但不能在 `friend` 声明中直接定义它。

示例：

```cpp
struct MyStruct {
    friend __global__ void f();   // CORRECT, friend declaration only

//  friend __global__ void g() {} // ERROR, friend definition
};
```

#### 5.3.10.6.4. 隐式声明与非虚显式默认函数

隐式声明（implicitly-declared）的特殊成员函数是指用户未声明时由编译器为类自动声明的函数；显式默认（explicitly-defaulted）的函数是指用户声明并标记为 `= default` 的函数。这类特殊成员函数包括：默认构造函数、拷贝构造函数、移动构造函数、拷贝赋值运算符、移动赋值运算符和析构函数。

设 `F` 为一个非 `virtual` 函数，它是隐式声明的或在首次声明时显式默认的。`F` 的执行空间说明符是**所有调用它的函数的执行空间说明符的并集**。注意在此分析中，`__global__` 调用者会被视为 `__device__` 调用者。例如：

```cpp
class Base {
    int x;
public:
    __host__ __device__ Base() : x(10) {}
};

class Derived : public Base {
    int y;
};

class Other: public Base {
    int z;
};

__device__ void foo() {
    Derived D1;
    Other D2;
}

__host__ void bar() {
    Other D3;
}
```

在此例中，隐式声明的构造函数 `Derived::Derived()` 将被视为 `__device__` 函数，因为它仅在 `__device__` 函数 `foo()` 中被调用；而隐式声明的构造函数 `Other::Other()` 将被视为 `__host__ __device__` 函数，因为它同时在 `__device__` 函数 `foo()` 和 `__host__` 函数 `bar()` 中被调用。

此外，如果 `F` 是隐式声明的 `virtual` 函数（例如 `virtual` 析构函数），对于被 `F` 覆写的每一个非隐式声明的虚函数 `D`，`D` 的执行空间也会被加入到 `F` 的执行空间集合中。例如：

```cpp
struct Base1 {
    virtual __host__ __device__ ~Base1() {}
};

struct Derived1 : Base1 {}; // implicitly-declared virtual destructor
                            // ~Derived1() has __host__ __device__  execution space specifiers

struct Base2 {
    virtual __device__ ~Base2() = default;
};

struct Derived2 : Base2 {}; // implicitly-declared virtual destructor
                            // ~Derived2() has __device__ execution space specifiers
```

#### 5.3.10.6.5. 多态类（Polymorphic Classes）

多态类——即包含 `virtual` 函数、派生自其他多态类或包含多态数据成员的类——须遵守以下限制：

- 在设备与主机之间（双向）拷贝多态对象（包括作为 `__global__` 函数实参）属于未定义行为。
- 覆写的 `virtual` 函数的执行空间必须与基类中对应函数的执行空间完全匹配。

示例：

```cpp
struct MyClass {
    virtual __host__ __device__ void f() {}
};

__global__ void kernel(MyClass my_class) {
    my_class.f(); // undefined behavior
}

int main() {
    MyClass my_class;
    kernel<<<1, 1>>>(my_class);
    cudaDeviceSynchronize();
}
```

```cpp
struct BaseClass {
    virtual __host__ __device__ void f() {}
};

struct DerivedClass : BaseClass {
    __device__ void f() override {} // ERROR
};
```

#### 5.3.10.6.6. Windows 特定类布局

CUDA 编译器遵循 IA64（Itanium）ABI 的类布局规则，而 Microsoft Visual Studio 不遵循该 ABI。这导致下文所述的特殊对象无法在主机与设备代码之间进行按位拷贝（bitwise copy）。

设 `T` 表示成员指针类型，或满足以下任一条件的类类型：

- `T` 是多态类；
- `T` 使用多重继承，且具有多个直接或间接的空基类（empty base class）；
- 所有直接和间接基类 `B` 均为空类，且 `T` 的第一个字段 `F` 的类型在其定义中使用了 `B`，使得 `B` 在 `F` 的定义中位于偏移量 0 处。

当使用 Microsoft Visual Studio 编译时，类型为 `T`、基类为 `T` 或包含 `T` 类型数据成员的类，在主机端与设备端可能具有不同的类内存布局与大小。

在设备与主机之间拷贝此类对象（包括作为 `__global__` 函数实参）属于未定义行为。

### 5.3.10.7. 模板（Templates）

如果一个类型满足以下任一条件，则不能将其用作 `__global__` 函数模板或 `__device__`/`__constant__` 变量模板（C++14）的模板实参：

- 该类型定义在 `__host__` 或 `__host__ __device__` 函数作用域内；
- 该类型是未命名类型（例如匿名结构体或 Lambda 表达式），除非该类型局部定义于 `__device__` 或 `__global__` 函数中；
- 该类型是 `private` 或 `protected` 类成员，除非所属类局部定义于 `__device__` 或 `__global__` 函数中；
- 该类型是由上述任一类型复合构造而成的类型。

示例：

```cpp
template <typename T>
__global__ void kernel() {}

template <typename T>
__device__ int device_var; // C++14

struct {
    int v;
} unnamed_struct;

void host_function() {
    struct LocalStruct {};
//  kernel<LocalStruct><<<1, 1>>>(); // ERROR, LocalStruct is defined within a host function
    int data = 4;
//  cudaMemcpyToSymbol(device_var<LocalStruct>, &data, sizeof(data)); // ERROR, same as above

    auto lambda = [](){};
//  kernel<decltype(lambda)><<<1, 1>>>();         // ERROR, unnamed type
//  kernel<decltype(unnamed_struct)><<<1, 1>>>(); // ERROR, unnamed type
}

class MyClass {
private:
    struct PrivateStruct {};
public:
    static void launch() {
//      kernel<PrivateStruct><<<1, 1>>>(); // ERROR, private type
    }
};
```

### 5.3.10.8. Tile 代码中的限制

使用 `__tile__` 或 `__tile_global__` 标注的函数还需遵守以下附加限制：

- 以下语言构造在 Tile 代码中不受支持：
  - `switch` 语句内部未嵌套在 `switch` 下层循环中的 `continue` 语句；
  - 位于 `switch` 语句体中嵌套 `if` 或循环块内的 `case`/`default` 标签；
  - 虚函数调用；
  - `goto` 语句；
  - 生成函数指针、函数引用、成员变量指针或成员函数指针的表达式；
  - 通过函数指针或成员函数指针进行的调用；
  - 通过成员变量指针进行的访问；
  - 128 位整数或浮点类型；
  - 包含位域（bitfields）的类型；
  - 大小超过 16 MB 的类型；
  - 包含虚基类或虚函数的类型；
  - 使用非定位（non-placement）`operator new` 或 `operator delete` 进行动态内存分配或释放。
- `__tile__` 或 `__tile_global__` 函数必须在其声明所在的同一翻译单元中提供函数体定义。
- 不支持使用 `__tile__` 标注虚函数。
- `__tile_global__` 或 `__tile__` 函数不能使用 C 省略号语法 `...` 定义可变参数。
- `__tile_global__` 或 `__tile__` 函数不能直接或间接递归。
- 对于 `__tile_global__` 函数，其函数参数不能是按值传递的类、结构体或联合体。
- Tile 代码不能发起设备端核函数启动（动态并行），且 Tile 核函数不能从设备端核函数调用中启动。
- Tile 代码中不支持直接访问 `__half`、`__nv_bfloat16` 及相关扩展浮点类型的 `__x` 成员变量。

## 5.3.11. C++11 限制

### 5.3.11.1. `inline` 命名空间

当外围命名空间中已定义了同名且类型签名相同的另一实体时，不允许在 `inline` 命名空间内定义以下任一实体：

- `__global__` 或 `__tile_global__` 函数；
- `__device__`、`__tile__`、`__constant__`、`__managed__`、`__shared__` 变量；
- 表面（surface）或纹理（texture）类型的变量，例如 `cudaSurfaceObject_t` 或 `cudaTextureObject_t`。

示例：

```cpp
__device__ int my_var; // global scope

inline namespace NS {

__device__ int my_var; // namespace scope

} // namespace NS
```

### 5.3.11.2. `inline` 未命名命名空间

以下实体不能在 `inline` 未命名命名空间（inline unnamed namespace）的命名空间作用域内声明：

- `__global__` 或 `__tile_global__` 函数；
- `__device__`、`__tile__`、`__constant__`、`__managed__`、`__shared__` 变量；
- 表面或纹理类型的变量，例如 `cudaSurfaceObject_t` 或 `cudaTextureObject_t`。

### 5.3.11.3. `constexpr` 函数

`__global__` 函数不能声明为 `constexpr`。默认情况下，与普通函数一样，不能从执行空间不兼容的函数中调用 `constexpr` 函数。本节示例代码中的 `UB` 表示“未定义行为（undefined behavior）”。

- 在主机编译阶段（未定义 `__CUDA_ARCH__` 宏时），从主机函数调用未带显式或隐式 `__host__` 标注的 `constexpr` 函数属于未定义行为。示例：

```cpp
constexpr __device__             int  device_func() { return 0; }
constexpr __tile__               int  tile_func()   { return 0; }

constexpr __device__ __host___   int host_device_func() { return 0; }

int main() {
    constexpr int x1 = device_func(); // UB: calling a __device__-only constexpr function from host code
    constexpr int x2 = tile_func();   // UB: calling a __tile__-only constexpr function from host code
    constexpr int x3 = host_device_func(); // OK

}
```

- 在设备编译阶段（定义了 `__CUDA_ARCH__` 宏时），从 `__device__` 或 `__global__` 函数调用未带显式或隐式 `__device__` 标注的 `constexpr` 函数属于未定义行为。示例：

```cpp
constexpr  int host_func() { return 0; }

__device__ void dmain()
{
    int x = host_func();  // UB: calling a host-only constexpr function from device code
}
```

- 在设备编译阶段（定义了 `__CUDA_ARCH__` 宏时），从 `__tile__` 或 `__tile_global__` 函数调用未带显式或隐式 `__tile__` 标注的 `constexpr` 函数属于未定义行为。示例：

```cpp
constexpr  int host_func() { return 0; }

__tile__ void dmain()
{
    int x = host_func();  // UB: calling a host-only constexpr function from tile code
}
```

注意，即使对应的函数模板带有 `constexpr` 关键字，其某个函数模板特化也可能不是 `constexpr` 函数。

**放宽的 `constexpr` 函数支持（Relaxed constexpr-Function Support）**

可使用实验性 `nvcc` 编译选项 `--expt-relaxed-constexpr` 来放宽上述限制，具体规则如下。同时 `nvcc` 会定义宏 `__CUDACC_RELAXED_CONSTEXPR__`。本节示例代码中的 `UB` 表示“未定义行为（undefined behavior）”。

当指定 `--expt-relaxed-constexpr` 标志时，编译器按以下规则支持跨执行空间调用：

- 如果跨执行空间调用 `constexpr` 函数发生在要求常量求值的上下文中（例如作为 `constexpr` 变量的初始化器），则该调用受支持。示例：

```cpp
constexpr __host__ int host_func(int x) { return x + 1; };

__global__ void doit() {
     constexpr int val = host_func(1); // OK: call is in a context that
                                       // requires constant evaluation.
}

__tile_global__ void tile_doit() {
     constexpr int val = host_func(1); // OK: call is in a context that
                                       // requires constant evaluation.
}

constexpr __device__ int device_func(int x) { return x + 1; }

constexpr __tile__ int tile_func(int x) { return x + 2; }

int main() {
constexpr int val = device_func(1) + tile_func(1); // OK: call is in a context that
                                                   // requires constant evaluation.
}
```

- 否则：
  - 在语言规则不强制常量折叠的上下文之外，不支持从 Tile 代码跨执行空间调用未带显式或隐式 `__tile__` 标注的 `constexpr` 函数。示例：

```cpp
constexpr __host__ int host_func(int x) { return x + 1; }

__tile__ int doit(int in) {
    in = host_func(in); // UB: call occurs outside of a context that requires
                        // constant evaluation.
    constexpr int other = host_func(10); // OK with -expt-relaxed-constexpr:
                                         // call is  required to be evaluated at compile time
}
```

  - 在 SIMT 设备代码生成期间，除非仅主机端 `constexpr` 函数 `host_func` 未被使用或仅在常量求值上下文中被调用，否则编译器会为 `host_func` 的函数体生成设备端代码。示例：

```cpp
// NOTE: "host_func" is emitted in generated device code because it is
// called from device code in a non-constexpr context
constexpr __host__ int host_func(int x) { return x + 1; }

__device__ int doit(int in) {
    in = host_func(in);  // OK, even though argument is not a constant expression
    return in;
}
```

  - 适用于 `__device__` 函数的所有代码限制同样适用于从 SIMT 设备代码调用的仅主机端 `constexpr` 函数 `H`。但编译器可能不会在构建时为 `H` 发出针对这些限制的诊断信息。原因是诊断通常在语法解析期间生成，而 `H` 可能在翻译单元后文遇到来自设备代码的调用之前就已经解析完毕。例如，以下模式在 `H` 的函数体中不受支持（与任何 `__device__` 函数相同），但编译器可能不会生成诊断信息：
    - 对主机变量或仅主机端非 `constexpr` 函数的 ODR-use。示例：

```cpp
int host_var1, host_var2;

constexpr __host__ int* host_func(bool b) { return b ? &host_var1 : &host_var2; };

__device__ int doit(bool flag) {
    int *ptr;
    ptr = host_func(flag); // UB: host_func() attempts to refer to host variables 'host_var1' and 'host_var2'.
                 // code will compile, but will NOT execute correctly.
    return *ptr;
}
```

    - 使用异常（`throw`/`catch`）与 RTTI（`typeid`、`dynamic_cast`）。示例：

```cpp
struct Base { };
struct Derived : public Base { };

// NOTE: "host_func" is emitted in generated device code
constexpr int host_func(bool b, Base *ptr) {
  if (b) {
    return 1;
  } else if (typeid(ptr) == typeid(Derived)) { // UB: use of typeid in code executing on the GPU
    return 2;
  } else {
    throw int{4}; // UB: use of throw in code executing on the GPU
  }
}

__device__ void doit(bool flag) {
    int val;
    Derived d;
    val = host_func(flag, &d); //UB: host_func() attempts use typeid and throw(), which are not allowed in code that executes on the GPU
}
```

  - 在主机代码生成期间，非主机 `constexpr` 函数 `F` 的函数体会被保留在发送给主机编译器的代码中。如果 `F` 的函数体试图 ODR-use 命名空间作用域的设备变量或 `__tile__` 变量，或调用非主机非 `constexpr` 函数，则不支持从主机代码调用 `F`（代码可能在无编译诊断的情况下构建成功，但运行时行为异常）。示例：

```cpp
__device__ int device_var1, device_var2;

constexpr __device__ int* device_func(bool b) { return b ? &device_var1 : &device_var2; };

__tile__ int tile_var1, tile_var2;

constexpr __tile__ int* tile_func(bool b) { return b ? &tile_var1 : &tile_var2; };

int doit1(bool flag) {
    int *ptr;
    ptr = device_func(flag); // UB: device_func() attempts to refer to device variables 'device_var1' and 'device_var2'
                             // code will compile, but will NOT execute correctly.
    return *ptr;
}

int doit2(bool flag) {
    int *ptr;
    ptr = tile_func(flag); // UB: tile_func() attempts to refer to __tile__ variables 'tile_var1' and 'tile_var2'
                           // code will compile, but will NOT execute correctly.
    return *ptr;
}
```

> **警告**：由于上述限制以及错误用法缺乏编译期诊断，建议避免从设备代码调用标准 C++ 头文件（`std::`）中的函数。此类函数的实现因主机平台而异。强烈建议改用 CUDA C++ 标准库 `libcu++` 中 `cuda::std::` 命名空间下的等价功能。

### 5.3.11.4. `constexpr` 变量

默认情况下，与普通变量一样，不能在执行空间不兼容的函数中使用 `constexpr` 变量。

在以下情况下，`constexpr` 变量可以直接在设备代码中使用：

- C++ 标量类型（不包括指针类型和成员指针类型）：
  - `nullptr_t`；
  - `bool`；
  - 整型：`char`、`signed char`、`unsigned`、`long long` 等；
  - 浮点型：`float`、`double`；
  - 枚举类型：`enum` 与 `enum class`。
- 具有 `constexpr` 构造函数的类类型：`class`、`struct` 和 `union`。
- 上述类型的原始数组（例如 `int[]`），仅当在 `constexpr __device__` 或 `constexpr __host__ __device__` 函数内部使用时有效。

不允许使用 `constexpr __managed__` 和 `constexpr __shared__` 变量。

示例：

```cpp
constexpr int ConstexprVar = 4; // scalar type

struct MyStruct {
    static constexpr int ConstexprVar = 100;
};

constexpr MyStruct my_struct = MyStruct{}; // class type

constexpr int array[] = {1, 2, 3};

__device__ constexpr int get_value(int idx) {
    return array[idx];                      // CORRECT
}

__device__ void foo(int idx) {
    int        v1 = ConstexprVar;           // CORRECT
    int        v2 = MyStruct::ConstexprVar; // CORRECT
//  const int &v3 = ConstexprVar1;          // ERROR, reference to host constexpr variable
//  const int *v4 = &ConstexprVar1;         // ERROR, address of host constexpr variable
    int        v5 = get_value(2);           // CORRECT, 'get_value(2)' is a constant expression.
//  int        v6 = get_value(idx);         // ERROR, 'get_value(idx)' is not a constant expression
//  int        v7 = array[2];               // ERROR, 'array' is not scalar type.
    MyStruct   v8 = my_struct;              // CORRECT
}
```

### 5.3.11.5. `__global__` 可变参数模板

可变参数 `__global__` 或 `__tile_global__` 函数模板须遵守以下限制：

- 仅允许存在单个参数包（pack parameter）。
- 该参数包必须位于模板参数列表的最后。

示例：

```cpp
template <typename... Pack>
__global__ void kernel1(); // CORRECT

// template <typename... Pack, template T>
// __global__ void kernel2(); // ERROR, parameter pack is not the last parameter

template <typename... TArgs>
struct MyStruct {};

// template <typename... Pack1, typename... Pack2>
// __global__ void kernel3(MyStruct<Pack1...>, MyStruct<Pack2...>); // ERROR, more than one parameter pack
```

### 5.3.11.6. 显式默认函数 `= default`

CUDA 编译器按照 [5.3.10.6.4. 隐式声明与非虚显式默认函数](#531064-隐式声明与非虚显式默认函数)一节中的规则推导显式默认成员函数的执行空间。

除非函数是在类外定义的（out-of-line）或者是 `virtual` 函数，否则显式默认函数上的执行空间说明符会被编译器忽略。

示例：

```cpp
struct MyStruct1 {
    MyStruct1() = default;
};

void host_function() {
    MyStruct1 my_struct; // __host__ __device__ constructor
}

__device__ void device_function() {
    MyStruct1 my_struct; // __host__ __device__ constructor
}

struct MyStruct2 {
    __device__ MyStruct2() = default; // WARNING: __device__ annotation is ignored
};

struct MyStruct3 {
    __host__ MyStruct3();
};
MyStruct3::MyStruct3() = default; // out-of-line definition, not ignored

__device__ void device_function2() {
//  MyStruct3 my_struct; // ERROR, __host__ constructor
}

struct MyStruct4 {
    //  MyStruct4::~MyStruct4 has host execution space, not ignored because virtual
    virtual __host__ ~MyStruct4() = default;
};

__device__ void device_function3() {
    MyStruct4 my_struct4;
    // implicit destructor call for 'my_struct4':
    //    ERROR: call from a __device__ function 'device_function3' to a
    //    __host__ function 'MyStruct4::~MyStruct4'
}
```

### 5.3.11.7. `[cuda::]std::initializer_list`

默认情况下，CUDA 编译器隐式认为 `[cuda::]std::initializer_list` 的成员函数具有 `__host__ __device__ __tile__` 执行空间说明符，因此可以直接从设备代码中调用。`nvcc` 标志 `--no-host-device-initializer-list` 会禁用此行为；禁用后，`[cuda::]std::initializer_list` 的成员函数将被视为 `__host__` 函数，无法在设备代码中直接调用。

`__global__` 或 `__tile_global__` 函数不能拥有 `[cuda::]std::initializer_list` 类型的形参。

示例：

```cpp
#include <initializer_list>

__device__ void foo(std::initializer_list<int> in) {}

__device__ void bar() {
    foo({4,5,6}); // (a) initializer list containing only constant expressions.
    int i = 4;
    foo({i,5,6}); // (b) initializer list with at least one  non-constant element.
                  // This form may have better performance than (a).
}
```

### 5.3.11.8. `[cuda::]std::move`、`[cuda::]std::forward`

默认情况下，CUDA 编译器隐式认为 `std::move` 和 `std::forward` 函数模板具有 `__host__ __device__ __tile__` 执行空间说明符，因此可以直接从设备代码中调用。`nvcc` 标志 `--no-host-device-move-forward` 会禁用此行为；禁用后，`std::move` 和 `std::forward` 将被视为 `__host__` 函数，无法在设备代码中直接调用。

> **提示**：相反，`cuda::std::move` 和 `cuda::std::forward` 始终具有 `__host__ __device__` 执行空间。

## 5.3.12. C++14 限制

### 5.3.12.1. 带推导返回类型的函数

`__global__` 或 `__tile_global__` 函数不能具有推导返回类型 `auto`。

不允许在主机代码中对带有推导返回类型的 `__device__` 函数的返回类型进行自省（introspection）。

> **注意**：在调用主机编译器之前，CUDA 前端编译器会将此类函数的声明修改为返回 `void` 类型。这会破坏主机代码中对该 `__device__` 函数推导返回类型的自省操作。因此，CUDA 编译器会对设备函数体之外引用此类推导返回类型的行为报编译期错误。

示例：

```cpp
 __device__ auto device_function(int x) { // deduced return type
     return x;                            // decltype(auto) has the same behavior
 }

 __global__ void kernel() {
     int x = sizeof(device_function(2));         // CORRECT, device code scope
 }

 // const int size = sizeof(device_function(2)); // ERROR, return type deduction on host

 void host_function() {
 //  using T = decltype(device_function(2));     // ERROR, return type deduction on host
 }

void host_fn1() {
  // ERROR, referenced outside device function bodies
  int (*p1)(int) = fn1;

  struct S_local_t {
    // ERROR, referenced outside device function bodies
    decltype(fn2(10)) m1;

    S_local_t() : m1(10) { }
  };
}

// ERROR, referenced outside device function bodies
template <typename T = decltype(fn2)>
void host_fn2() { }

template<typename T> struct MyStruct { };

// ERROR, referenced outside device function bodies
struct S1_derived_t : MyStruct<decltype(fn1)> { };
```

### 5.3.12.2. 变量模板

使用 Microsoft 编译器时，`__device__`、`__tile__` 或 `__constant__` 变量模板不能带有 `const` 限定。

示例：

```cpp
// ERROR on Windows (non-portable), const-qualified
template <typename T>
__device__ const T var = 0;

 // CORRECT, ptr1 is not const-qualified
template <typename T>
__device__ const T* ptr1 = nullptr;

// ERROR on Windows (non-portable), ptr2 is const-qualified
template <typename T>
__device__ const T* const ptr2 = nullptr;
```

## 5.3.13. C++17 限制

### 5.3.13.1. `inline` 变量

在单个翻译单元中，使用 `inline` 变量相比普通变量并不提供任何额外功能，也不具备实际优势。`nvcc` 仅在分离编译模式（Separate Compilation mode）下，或针对具有内部链接（internal linkage）的变量，才允许带有 `__device__`、`__tile__`、`__constant__` 或 `__managed__` 内存空间的 `inline` 变量。

> **注意**：使用 `gcc/g++` 主机编译器时，带有 `__managed__` 内存空间说明符的 `inline` 变量可能对调试器不可见。

示例：

```cpp
inline        __device__ int device_var1;  // CORRECT, when compiled in Separate Compilation mode (-rdc=true or -dc)
                                           // ERROR, when compiled in Whole Program Compilation mode

static inline __device__ int device_var2;  // CORRECT, internal linkage

namespace {

inline __device__ int device_var3;         // CORRECT, internal linkage

inline __shared__ int shared_var;          // CORRECT, internal linkage

static inline __device__ int device_var4;  // CORRECT, internal linkage

inline __device__ int device_var5;         // CORRECT, internal linkage

} // namespace
```

### 5.3.13.2. 结构化绑定（Structured Binding）

结构化绑定不能使用内存空间说明符进行声明，例如 `__device__`、`__tile__`、`__shared__`、`__constant__` 或 `__managed__`。

示例：

```cpp
struct S {
    int x, y;
};
// __device__ auto [a, b] = S{4, 5}; // ERROR
```

## 5.3.14. C++20 限制

### 5.3.14.1. 三路比较运算符（Three-way Comparison Operator）

`__device__` 和 `__global__` 函数中支持三路比较运算符（`<=>`），但部分用法会隐式依赖由主机端实现提供的 C++ 标准库功能。使用这些运算符时可能需要指定 `--expt-relaxed-constexpr` 标志以消除警告，且该功能要求主机标准库实现满足设备端代码的约束条件。

示例：

```cpp
#include <compare> // std::strong_ordering implementation

struct S {
    int x, y;

    auto operator<=>(const S&) const = default; // (a)

    __host__ __device__ bool operator<=>(int rhs) const { return false; } // (b)
};

__host__ __device__ bool host_device_function(S a, S b) {
    if (a <=> 1)  // CORRECT, calls a user-defined host-device overload (b)
        return true;
    return a < b; // CORRECT, call to an implicitly-declared function (a)
                  // Note: it requires a device-compatible std::strong_ordering
                  //       implementation provided in the header <compare>
                  //       and the flag --expt-relaxed-constexpr
}
```

### 5.3.14.2. `consteval` 函数

无论其执行空间说明符为何，`consteval` 函数均可同时从主机代码与设备代码中调用。

示例：

```cpp
consteval int host_consteval() {
    return 10;
}

__device__ consteval int device_consteval() {
    return 10;
}

__device__ int device_function() {
    return host_consteval();   // CORRECT, even if called from device code
}

__host__ __device__ int host_device_function() {
    return device_function();  // CORRECT, even if called from host-device code
}
```

## 5.3.15. C++23 限制

除上文“5.3.5. C++23 语言特性”表格中标记为不支持或不适用的特性外，目前没有已知的 C++23 专项行为限制。该表中标为 ❌ 或 N/A 的条目（包括缺陷报告决议）反映的是缺失或不适用特性，而非额外的行为约束。

设备代码限制：

- 设备代码不支持固定宽度浮点类型 `float16_t`、`float32_t`、`float64_t`、`float128_t` 和 `bfloat16_t`。

### 5.3.15.1. 相等运算符（P2468R2）

尽管 NVCC 尚未完整实现 **DR: The Equality Operator You Are Looking For**（P2468R2），但它近似实现了相应行为，且这种近似实现尚未在用户代码中引发已知故障。
