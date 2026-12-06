# NVIDIA CUDA Programming Guide（新版中文双版本学习站）

基于 NVIDIA 全新重构版 [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html) 构建的中文双版本学习站。严格逐页展开官方全部 **47 篇独立文档（Part 1–5）** 与总览（双版本共 **96 页**），完整保留 69 张官方架构与时序图示、全部 C++/Python 源码示例与硬件规格表，并在交互精学版补全微架构机制剖析、性能定量推导与交互硬件实验室。

## 在线阅读

- 交互精学版：https://seanium.github.io/cuda-programming-guide-cn/guide/
- 完整译文版：https://seanium.github.io/cuda-programming-guide-cn/

## 章节结构（48 节 / 双版本共 96 页）

- **Part 1 · CUDA 导论（1.1–1.3）**：GPU 异构计算简介、SIMT/Tile 编程模型与 CUDA 平台全景
- **Part 2 · CUDA 编程基础（2.1–2.7）**：CUDA C++、CUDA Python、编写 SIMT 内核、编写 Tile 内核、异步执行、统一与系统内存、NVCC 编译器
- **Part 3 · 高级 CUDA（3.1–3.5）**：高级主机 API、高级内核编程、CUDA Driver API、多 GPU 系统编程与特性全景导览
- **Part 4 · 核心特性专题（4.1–4.23）**：Unified Memory、CUDA Graphs、流有序内存分配器、Cooperative Groups、PDL、细粒度同步、Green Contexts、Locality Domains、Lazy Loading、错误日志、异步屏障、Pipelines、异步拷贝、CLC 动态调度、L2 缓存控制、内存同步域、IPC、虚拟内存管理、Compute Fabric Transport、EGM、动态并行、图形互操作与驱动入口访问
- **Part 5 · 技术附录（5.1–5.9）**：计算能力规格表、环境变量、C++ 语言支持与扩展、编译时间优化、浮点数学精度、设备端可调用 API、CUDA C++ 内存模型与执行模型

## 本地构建

```bash
npm install
npm run build
```
