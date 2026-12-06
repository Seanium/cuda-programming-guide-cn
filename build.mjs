import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const GUIDE_DIR = path.join(ROOT, 'content-guide');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md', slug: '', part: 'Overview', short: '指南总览与 CUDA 体系全景', title: 'NVIDIA CUDA Programming Guide（新版中文双版本）', subtitle: '基于 NVIDIA 全新重构版官方指南：逐页展开全部 47 篇独立章节（Part 1–5），双版本共 96 页与 69 张官方架构图', group: '指南总览' },

  // Part 1: Introduction to CUDA (3)
  { file: '01-01-introduction.md', slug: '01-01-introduction', part: '1.1', short: '1.1 CUDA 简介', title: '1.1 CUDA 简介（Introduction）', subtitle: 'GPU 通用并行计算动机、吞吐量导向设计与异构加速演进', group: 'Part 1 · CUDA 导论（1.1–1.3）' },
  { file: '01-02-programming-model.md', slug: '01-02-programming-model', part: '1.2', short: '1.2 编程模型 (SIMT & Tile)', title: '1.2 CUDA 编程模型（Programming Model）', subtitle: '异构主机/设备模型、SIMT 线程层次、Tile 编程模型与多级内存空间', group: 'Part 1 · CUDA 导论（1.1–1.3）' },
  { file: '01-03-cuda-platform.md', slug: '01-03-cuda-platform', part: '1.3', short: '1.3 CUDA 平台生态', title: '1.3 CUDA 平台全景（The CUDA Platform）', subtitle: '驱动/运行时栈、数学加速库、编译器工具链与多语言绑定生态', group: 'Part 1 · CUDA 导论（1.1–1.3）' },

  // Part 2: Programming GPUs in CUDA (7)
  { file: '02-01-intro-to-cuda-cpp.md', slug: '02-01-intro-to-cuda-cpp', part: '2.1', short: '2.1 CUDA C++ 入门', title: '2.1 CUDA C++ 编程入门（Intro to CUDA C++）', subtitle: '核函数定义与 <<<grid, block>>> 启动、内存分配、错误检查与事件计时', group: 'Part 2 · CUDA 编程基础（2.1–2.7）' },
  { file: '02-02-intro-to-cuda-python.md', slug: '02-02-intro-to-cuda-python', part: '2.2', short: '2.2 CUDA Python 入门', title: '2.2 CUDA Python 编程入门（Intro to CUDA Python）', subtitle: 'cuda-python / Numba / CuPy / DLPack 零拷贝互操作与 Python GPU 开发栈', group: 'Part 2 · CUDA 编程基础（2.1–2.7）' },
  { file: '02-03-writing-cuda-kernels.md', slug: '02-03-writing-cuda-kernels', part: '2.3', short: '2.3 编写 SIMT 内核', title: '2.3 编写高性能 SIMT 内核（Writing SIMT Kernels）', subtitle: '线程索引映射、Grid-Stride 循环、合并访存、Shared Memory 分块与 Warp 原语', group: 'Part 2 · CUDA 编程基础（2.1–2.7）' },
  { file: '02-04-writing-tile-kernels.md', slug: '02-04-writing-tile-kernels', part: '2.4', short: '2.4 编写 Tile 内核', title: '2.4 编写 Tile 内核（Writing Tile Kernels）', subtitle: 'NVIDIA 新一代 CUDA Tile 块级抽象：Tensor 分块、自动硬件布局与张量核映射', group: 'Part 2 · CUDA 编程基础（2.1–2.7）' },
  { file: '02-05-asynchronous-execution.md', slug: '02-05-asynchronous-execution', part: '2.5', short: '2.5 异步执行与 Streams', title: '2.5 异步执行模型（Asynchronous Execution）', subtitle: 'CUDA Streams、Events、默认流语义、计算/拷贝重叠与异步回调', group: 'Part 2 · CUDA 编程基础（2.1–2.7）' },
  { file: '02-06-understanding-memory.md', slug: '02-06-understanding-memory', part: '2.6', short: '2.6 统一与系统内存', title: '2.6 理解统一内存与系统内存（Unified & System Memory）', subtitle: 'Unified Memory、Pinned Host Memory、HMM/ATS 与 Grace Hopper 一致性内存', group: 'Part 2 · CUDA 编程基础（2.1–2.7）' },
  { file: '02-07-nvcc.md', slug: '02-07-nvcc', part: '2.7', short: '2.7 NVCC 编译器架构', title: '2.7 NVCC：NVIDIA CUDA 编译器（NVCC）', subtitle: '主机/设备分离编译、PTX 虚拟 ISA、SASS/Fatbin、JIT 兼容性与架构标志', group: 'Part 2 · CUDA 编程基础（2.1–2.7）' },

  // Part 3: Advanced CUDA (5)
  { file: '03-01-advanced-host-programming.md', slug: '03-01-advanced-host-programming', part: '3.1', short: '3.1 高级主机 API 与特性', title: '3.1 高级主机端 CUDA 编程（Advanced Host Programming）', subtitle: '设备属性查询、上下文生命周期、多流并发控制与高级内存优化接口', group: 'Part 3 · 高级 CUDA（3.1–3.5）' },
  { file: '03-02-advanced-kernel-programming.md', slug: '03-02-advanced-kernel-programming', part: '3.2', short: '3.2 高级内核编程技术', title: '3.2 高级内核编程（Advanced Kernel Programming）', subtitle: 'Thread Block Clusters、Distributed Shared Memory、Warp 级原语与异步屏障', group: 'Part 3 · 高级 CUDA（3.1–3.5）' },
  { file: '03-03-driver-api.md', slug: '03-03-driver-api', part: '3.3', short: '3.3 CUDA Driver API', title: '3.3 CUDA Driver API 底层接口（The CUDA Driver API）', subtitle: 'CUcontext/CUmodule/CUfunction 手动管理、PTX 动态加载及与 Runtime API 互操作', group: 'Part 3 · 高级 CUDA（3.1–3.5）' },
  { file: '03-04-multi-gpu-systems.md', slug: '03-04-multi-gpu-systems', part: '3.4', short: '3.4 多 GPU 系统编程', title: '3.4 多 GPU 系统编程（Multi-GPU Systems）', subtitle: '设备枚举、Peer-to-Peer 直接访问、NVLink 拓扑、跨卡异步拷贝与 NCCL 协同', group: 'Part 3 · 高级 CUDA（3.1–3.5）' },
  { file: '03-05-feature-survey.md', slug: '03-05-feature-survey', part: '3.5', short: '3.5 CUDA 特性全景导览', title: '3.5 CUDA 特性全景导览（A Tour of CUDA Features）', subtitle: '系统梳理 Part 4 全部 23 项前沿硬件与系统级特性的适用场景与选型地图', group: 'Part 3 · 高级 CUDA（3.1–3.5）' },

  // Part 4: CUDA Features (23)
  { file: '04-01-unified-memory.md', slug: '04-01-unified-memory', part: '4.1', short: '4.1 统一内存深度解析', title: '4.1 Unified Memory 深度解析', subtitle: '按需页迁移、内存建议（cudaMemAdvise）、异步预取与系统级一致性架构', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-02-cuda-graphs.md', slug: '04-02-cuda-graphs', part: '4.2', short: '4.2 CUDA Graphs', title: '4.2 CUDA Graphs：任务图捕获、实例化与设备端启动', subtitle: '消除 CPU 发射开销、Stream Capture、参数更新、条件节点与 Device-Side Launch', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-03-stream-ordered-memory-allocation.md', slug: '04-03-stream-ordered-memory-allocation', part: '4.3', short: '4.3 流有序内存分配器', title: '4.3 流有序内存分配器（Stream-Ordered Memory Allocator）', subtitle: 'cudaMallocAsync/cudaFreeAsync、内存池（MemPool）复用与跨流 IPC 共享', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-04-cooperative-groups.md', slug: '04-04-cooperative-groups', part: '4.4', short: '4.4 Cooperative Groups', title: '4.4 协作线程组（Cooperative Groups）', subtitle: '可组合的线程分组抽象、Warp/Block/Cluster/Grid 同步与集合原语', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-05-programmatic-dependent-launch.md', slug: '04-05-programmatic-dependent-launch', part: '4.5', short: '4.5 程序化依赖启动 (PDL)', title: '4.5 程序化依赖启动与同步（Programmatic Dependent Launch）', subtitle: 'Hopper/Blackwell 核间 Epilogue/Prologue 重叠执行与硬件栅栏同步', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-06-fine-grained-synchronization.md', slug: '04-06-fine-grained-synchronization', part: '4.6', short: '4.6 细粒度同步原语', title: '4.6 细粒度同步（Fine-Grained Synchronization）', subtitle: 'CC 10.7 Sentinel 与 TMA 数据有效性报告、layout::v1 mbarrier、Scoped Atomics 与无锁并发', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-07-green-contexts.md', slug: '04-07-green-contexts', part: '4.7', short: '4.7 Green Contexts SM 切分', title: '4.7 Green Contexts：轻量级 SM 资源分区与延迟隔离', subtitle: 'SM 资源描述符切分、多租户推理与通信计算隔离及动态负载均衡', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-08-locality-domains.md', slug: '04-08-locality-domains', part: '4.8', short: '4.8 局部性域 (Locality Domains)', title: '4.8 局部性域（Locality Domains）', subtitle: '多芯片/分区 GPU 拓扑感知调度、显存亲和性与带宽最大化', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-09-lazy-loading.md', slug: '04-09-lazy-loading', part: '4.9', short: '4.9 内核延迟加载 (Lazy Loading)', title: '4.9 内核延迟加载（Lazy Loading）', subtitle: '按需加载内核模块、大幅缩减进程初始化耗时与常驻显存开销', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-10-error-log-management.md', slug: '04-10-error-log-management', part: '4.10', short: '4.10 错误日志管理', title: '4.10 错误日志管理（Error Log Management）', subtitle: 'CUDA 异步错误回调、结构化日志捕获与生产级故障诊断', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-11-async-barriers.md', slug: '04-11-async-barriers', part: '4.11', short: '4.11 异步屏障 (Async Barriers)', title: '4.11 异步屏障（Asynchronous Barriers / mbarrier）', subtitle: 'Arrive-Wait 分离同步、Phase 翻转机制、到达计数与硬件加速屏障', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-12-pipelines.md', slug: '04-12-pipelines', part: '4.12', short: '4.12 异步流水线 (Pipelines)', title: '4.12 异步流水线（cuda::pipeline）', subtitle: '多阶段生产者-消费者软件流水线抽象、Thread/Block 作用域与重叠调度', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-13-async-copies.md', slug: '04-13-async-copies', part: '4.13', short: '4.13 异步拷贝与 TMA', title: '4.13 异步数据拷贝（cp.async 与 TMA Tensor Copy）', subtitle: 'cuda::memcpy_async、Tensor Map 描述符、1D–5D 多维 TMA 拷贝与 Multicast', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-14-cluster-launch-control.md', slug: '04-14-cluster-launch-control', part: '4.14', short: '4.14 Cluster Launch Control', title: '4.14 基于 Cluster Launch Control 的硬件工作窃取（CLC）', subtitle: 'Blackwell 异步取消未发射 CTA 块、动态负载均衡与可抢占持久化调度', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-15-l2-cache-control.md', slug: '04-15-l2-cache-control', part: '4.15', short: '4.15 L2 缓存持久化控制', title: '4.15 L2 缓存持久化控制（L2 Cache Control）', subtitle: 'cudaAccessPolicyWindow、Persisting vs Streaming 策略与流式吞吐优化', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-16-memory-sync-domains.md', slug: '04-16-memory-sync-domains', part: '4.16', short: '4.16 内存同步域', title: '4.16 内存同步域（Memory Synchronization Domains）', subtitle: 'Hopper/Blackwell 隔离核间 Fence 干扰、降低集群同步尾延迟', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-17-inter-process-communication.md', slug: '04-17-inter-process-communication', part: '4.17', short: '4.17 进程间通信 (CUDA IPC)', title: '4.17 进程间通信（Interprocess Communication）', subtitle: '跨进程共享显存句柄、IPC Event 同步与多进程推理引擎零拷贝通信', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-18-virtual-memory-management.md', slug: '04-18-virtual-memory-management', part: '4.18', short: '4.18 虚拟内存管理 (VMM)', title: '4.18 低级虚拟内存管理（Virtual Memory Management）', subtitle: 'cuMemAddressReserve / cuMemCreate / cuMemMap：无拷贝动态扩容与环形缓冲', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-19-compute-fabric-transport.md', slug: '04-19-compute-fabric-transport', part: '4.19', short: '4.19 计算织物传输 (Fabric)', title: '4.19 计算织物传输（Compute Fabric Transport / NVLink Fabric）', subtitle: '多节点 NVLink Fabric 句柄共享、IMEX 域与机架级统一显存池访问', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-20-extended-gpu-memory.md', slug: '04-20-extended-gpu-memory', part: '4.20', short: '4.20 扩展 GPU 内存 (EGM)', title: '4.20 扩展 GPU 内存（Extended GPU Memory, EGM）', subtitle: 'Grace Hopper / Blackwell 跨节点高速访问全部主机内存池的架构与编程', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-21-dynamic-parallelism.md', slug: '04-21-dynamic-parallelism', part: '4.21', short: '4.21 动态并行 (CDP2)', title: '4.21 CUDA 动态并行（CUDA Dynamic Parallelism）', subtitle: '设备端嵌套启动子网格、Fire-and-Forget 与 Tail Launch 执行模型', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-22-graphics-interop.md', slug: '04-22-graphics-interop', part: '4.22', short: '4.22 图形 API 互操作', title: '4.22 CUDA 与图形 API 互操作（OpenGL / Direct3D / Vulkan）', subtitle: '外部显存对象、信号量同步与零拷贝实时渲染-计算流水线', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },
  { file: '04-23-driver-entry-point-access.md', slug: '04-23-driver-entry-point-access', part: '4.23', short: '4.23 驱动入口点动态访问', title: '4.23 驱动入口点访问（Driver Entry Point Access）', subtitle: 'cudaGetDriverEntryPoint、跨驱动版本 ABI 兼容与 Per-Thread Default Stream 解析', group: 'Part 4 · CUDA 核心特性（4.1–4.23）' },

  // Part 5: Technical Appendices (9)
  { file: '05-01-compute-capabilities.md', slug: '05-01-compute-capabilities', part: '5.1', short: '5.1 计算能力规格表', title: '5.1 计算能力全规格表（Compute Capabilities）', subtitle: '从 Volta/Ampere/Hopper 到 Blackwell (sm_100/120) 的硬件上限、指令与资源对照', group: 'Part 5 · 技术附录（5.1–5.9）' },
  { file: '05-02-environment-variables.md', slug: '05-02-environment-variables', part: '5.2', short: '5.2 CUDA 环境变量', title: '5.2 CUDA 环境变量全手册（CUDA Environment Variables）', subtitle: 'CUDA_VISIBLE_DEVICES、JIT 缓存、Lazy Loading、设备连接数与调试开关', group: 'Part 5 · 技术附录（5.1–5.9）' },
  { file: '05-03-cpp-language-support.md', slug: '05-03-cpp-language-support', part: '5.3', short: '5.3 C++ 语言标准支持', title: '5.3 C++ 语言标准支持（C++11/14/17/20/23 Language Support）', subtitle: '主机/设备 Lambda、constexpr、协程/模块限制与标准库支持边界', group: 'Part 5 · 技术附录（5.1–5.9）' },
  { file: '05-04-cpp-language-extensions.md', slug: '05-04-cpp-language-extensions', part: '5.4', short: '5.4 C/C++ 语言扩展规范', title: '5.4 CUDA C/C++ 语言扩展（Language Extensions）', subtitle: '执行空间修饰符、内存空间限定符、内置向量类型、__launch_bounds__ 与内联 PTX', group: 'Part 5 · 技术附录（5.1–5.9）' },
  { file: '05-05-compile-time.md', slug: '05-05-compile-time', part: '5.5', short: '5.5 编译时间优化', title: '5.5 优化 CUDA 编译时间（Improving CUDA Compilation Time）', subtitle: '并行线程编译（--threads）、RDC/LTO 代价分析、模板实例化削减与缓存策略', group: 'Part 5 · 技术附录（5.1–5.9）' },
  { file: '05-06-mathematical-functions.md', slug: '05-06-mathematical-functions', part: '5.6', short: '5.6 浮点计算与数学精度', title: '5.6 浮点计算与数学函数（Floating-Point Computation）', subtitle: 'IEEE 754 合规性、FMA 融合舍入、ULP 误差界、快速内置函数与低精度类型', group: 'Part 5 · 技术附录（5.1–5.9）' },
  { file: '05-07-device-callable-apis.md', slug: '05-07-device-callable-apis', part: '5.7', short: '5.7 设备端 API 与内建函数', title: '5.7 设备端可调用 API 与内建原语（Device-Callable APIs & Intrinsics）', subtitle: 'Warp Vote/Match/Shuffle、位操作、Fence、时钟计数器与设备端 printf/malloc', group: 'Part 5 · 技术附录（5.1–5.9）' },
  { file: '05-08-cuda-cpp-memory-model.md', slug: '05-08-cuda-cpp-memory-model', part: '5.8', short: '5.8 CUDA C++ 内存模型', title: '5.8 CUDA C++ 内存一致性模型（Memory Model）', subtitle: '弱序内存模型、Scoped Synchronization、Happens-Before 偏序与 Data-Race-Free 契约', group: 'Part 5 · 技术附录（5.1–5.9）' },
  { file: '05-09-cuda-cpp-execution-model.md', slug: '05-09-cuda-cpp-execution-model', part: '5.9', short: '5.9 CUDA C++ 执行模型', title: '5.9 CUDA C++ 执行与前向进展模型（Execution Model）', subtitle: 'Independent Thread Scheduling、前向进展保证（Forward Progress）与并发调度边界', group: 'Part 5 · 技术附录（5.1–5.9）' }
];

const UPSTREAM_URL = 'https://docs.nvidia.com/cuda/cuda-programming-guide/index.html';
const REPO_URL = 'https://github.com/Seanium/cuda-programming-guide-cn';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').trim().toLowerCase()
    .replace(/[^\p{L}\p{N}\s-]/gu, '').replace(/\s+/g, '-').replace(/-+/g, '-').replace(/^-|-$/g, '') || 'section';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  return id;
}

function processChapterContent(rawBody, assetPrefix, mdEngine) {
  const footnotes = [];
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };
  let text = rawBody;

  text = text.replace(/!\[((?:[^\[\]]|\[[^\]]*\])*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  function replaceBalanced(input) {
    const openRe = /<(p|h[1-6]|div)\b([^>]*?)\s+markdown=(?:"1"|'1'|1)([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase(), attrs = m[2] + m[3], startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalanced(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalanced(text);

  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes };
}

function buildSidebar(currentSlug, editionPrefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered, edition) {
  const isRoot = ch.slug === '';
  const isGuide = edition === 'guide';
  const editionPrefix = isRoot ? './' : '../';
  const assetPrefix = isGuide ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const prevHref = prev ? (prev.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${prev.slug}/`) : null;
  const nextHref = next ? `${editionPrefix}${next.slug}/` : null;
  const fullHref = isGuide ? (isRoot ? '../index.html' : `../../${ch.slug}/`) : (isRoot ? './index.html' : './');
  const guideHref = isGuide ? (isRoot ? './index.html' : './') : (isRoot ? './guide/' : `../guide/${ch.slug}/`);
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · ${isGuide ? '交互精学版' : '完整译文版'} · CUDA Programming Guide</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${assetPrefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${editionPrefix}index.html">CUDA Guide<span>${isGuide ? '交互精学版' : '完整译文版'}</span></a>
    </div>
    <div class="header-right">
      <nav class="version-switch" aria-label="切换阅读版本">
        <a href="${guideHref}" class="${isGuide ? 'active' : ''}">交互精学版</a>
        <a href="${fullHref}" class="${!isGuide ? 'active' : ''}">完整译文版</a>
      </nav>
      <a class="icon-btn" href="${UPSTREAM_URL}" target="_blank" rel="noopener">官方文档 ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, editionPrefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${escapeHtml(ch.part)} · ${isGuide ? '交互精学版' : '完整译文版'}</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原文档：<a href="${UPSTREAM_URL}" target="_blank" rel="noopener">NVIDIA CUDA Programming Guide ↗</a></span>
          <span>·</span>
          <a href="${isGuide ? fullHref : guideHref}">${isGuide ? '切换至完整译文版 →' : '切换至交互精学版 →'}</a>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一节 (${escapeHtml(prev.part)})</span><span class="pager-title">${escapeHtml(prev.short)}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一节 (${escapeHtml(next.part)}) →</span><span class="pager-title">${escapeHtml(next.short)}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${assetPrefix}assets/app.js"></script>
  ${isGuide ? `<script src="${assetPrefix}assets/widgets.js"></script>` : ''}
</body>
</html>`;
}

function build() {
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  fs.copyFileSync(path.join(SRC_DIR, 'styles.css'), path.join(OUT_DIR, 'assets', 'styles.css'));
  fs.copyFileSync(path.join(SRC_DIR, 'app.js'), path.join(OUT_DIR, 'assets', 'app.js'));
  fs.copyFileSync(path.join(SRC_DIR, 'widgets.js'), path.join(OUT_DIR, 'assets', 'widgets.js'));
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');

  const mdEngine = makeMd();
  let fullCount = 0, guideCount = 0;

  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const fullPath = path.join(CONTENT_DIR, ch.file);
    if (fs.existsSync(fullPath)) {
      const raw = stripFrontmatter(fs.readFileSync(fullPath, 'utf8'));
      const assetPrefix = ch.slug === '' ? './' : '../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? OUT_DIR : path.join(OUT_DIR, ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'full'));
      fullCount++;
    }
    const guidePath = path.join(GUIDE_DIR, ch.file);
    if (fs.existsSync(guidePath)) {
      const raw = stripFrontmatter(fs.readFileSync(guidePath, 'utf8'));
      const assetPrefix = ch.slug === '' ? '../' : '../../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? path.join(OUT_DIR, 'guide') : path.join(OUT_DIR, 'guide', ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'guide'));
      guideCount++;
    }
  }
  console.log(`Built Full: ${fullCount}/${CHAPTERS.length} | Guide: ${guideCount}/${CHAPTERS.length}`);
}

build();
