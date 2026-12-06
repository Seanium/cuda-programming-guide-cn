在现代 GPU 架构中，L2 缓存是连接全部 SM（Streaming Multiprocessor）与高带宽显存（HBM）的最后一道片上屏障，其容量从 Volta（V100，6 MB）跃升至 Ampere（A100，40 MB）、Hopper（H100，50 MB），直至 Blackwell（B200，126 MB），片上带宽可达 HBM 带宽的 **3×–4×** 以上，访存延迟则仅为 HBM 的约 **1/2–1/3**。然而，传统硬件缓存替换策略（如基于 SRRIP/LRU 变体的策略）对软件的数据复用语义一无所知——**一个数百 MB 的一次性流式张量（如长上下文 KV Cache 或前向激活写出），在单次遍历中就会把整个 L2 冲刷殆尽，将体量极小但被高频复用的核心权重、路由表或查找表无情逐出**。自计算能力 `sm_80`（Ampere）起，CUDA 引入了 **L2 缓存持久化控制（L2 Cache Control）**，允许开发者显式划定 L2 预留区（Set-Aside）并向硬件注入 `Persisting` / `Streaming` / `Normal` 驱逐优先级提示，从软件侧根治缓存污染与颠簸问题。

## 1. 系统栈定位与核心瓶颈：为什么需要软件干预 L2？

在 GPU 存储层次结构中，Shared Memory / Register 文件虽快，但生命周期受限于单个 Thread Block（或 Hopper/Blackwell 上的 Thread Block Cluster），无法在**跨 Wave 的 CTA** 或 **相邻的多个 Kernel 启动**之间保留数据。只有片上全局共享的 **L2 Cache** 能够跨越 CTA、跨越 Wave、甚至跨越同一 Stream 内连续发射的多个内核承载热数据。

| 架构世代 | 代表型号 | HBM 峰值带宽 | L2 缓存总容量 (`l2CacheSize`) | L2 典型聚合带宽 | `persistingL2CacheMaxSize` 典型上限\* |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ampere (`sm_80`)** | A100 SXM4 (80 GB) | 2.04 TB/s | 40 MB | ~5–6 TB/s | ~30 MB（约 75%） |
| **Hopper (`sm_90`)** | H100 SXM5 (80 GB) | 3.35 TB/s | 50 MB | ~12 TB/s | ~37.5 MB（约 75%） |
| **Blackwell (`sm_100`)** | B200 SXM (192 GB) | 8.00 TB/s | 126 MB | >24 TB/s | 运行时查询 `cudaDeviceProp`（遵循上限配额） |

*\*注：不同 SKU、驱动版本与功耗档位下的 `l2CacheSize`、`persistingL2CacheMaxSize` 与 `accessPolicyMaxWindowSize` 可能存在差异，生产代码必须通过 `cudaGetDeviceProperties()` 在运行时动态查询，严禁硬编码。*

CUDA 提供了两种互补的 L2 策略注入接口：

1. **CUDA Runtime API（CUDA 11.0+）**：通过 `cudaDeviceSetLimit` 划分设备级 L2 预留配额，再通过 `cudaStreamSetAttribute` 或 `cudaGraphKernelNodeSetAttribute` 将连续地址窗口 `cudaAccessPolicyWindow` 绑定到 Stream 或 CUDA Graph 节点。**最大优势是零内核侵入**——无需修改 cuBLAS、FlashAttention 或第三方闭源 Kernel 的源码即可为其输入/输出张量施加 L2 驻留策略。
2. **libcu++ `cuda::annotated_ptr`（CUDA 11.5+）**：在设备端内核代码中对单个指针注解 `cuda::access_property::persisting`、`streaming` 或 `normal`，由编译器生成对应的 PTX 缓存驱逐策略指令（如 `createpolicy` + `ld.global.L2::evict_last` / `evict_first`）。**最大优势是指针级细粒度控制**——可突破单个 Stream/Node 只能绑定一个连续地址窗口的限制，在同一个 Kernel 内同时保护多个不连续的热张量，并将多个冷张量分别标记为流式。

## 2. 硬件架构解析：L2 Set-Aside 分区与地址窗口分类器

理解 L2 Cache Control 的第一步，是建立准确的微架构心智模型：**L2 预留区（Set-Aside）并非从物理 SRAM 上切出一块连续地址，而是跨所有 L2 Slice/Partition 的逻辑替换优先级配额（Replacement-Priority Quota）**。

```text
+======================================================================================+
|                        GPU Global Memory Access (from all SMs)                       |
+===========================================+==========================================+
                                            |
                                            v
                  +---------------------------------------------------+
                  |   Hardware Access Policy Window Matcher (per CTA) |
                  |   Check: base_ptr <= addr < base_ptr + num_bytes  |
                  +------------------+---------------------+----------+
                                     |                     |
                        [Inside Window]              [Outside Window]
                                     |                     |
                                     v                     v
                  +----------------------------------+   Default: Normal
                  | Pseudo-Random / Hash Classifier  |   (or annotated_ptr
                  |   prob = hitRatio   -> hitProp   |    PTX evict hint)
                  |   prob = 1-hitRatio -> missProp  |
                  +---------+---------------+--------+
                            |               |
           (e.g. Persisting)|               |(e.g. Streaming)
                            v               v
+======================================================================================+
|                     Unified On-Chip L2 Cache (l2CacheSize, e.g. 50 MB)               |
+------------------------------------------------+-------------------------------------+
|     Persisting Set-Aside Partition             |    Normal / Shared Remainder        |
|  Size = cudaLimitPersistingL2CacheSize         |  Size = l2CacheSize - SetAside      |
|  (<= prop.persistingL2CacheMaxSize, e.g. 37.5M)|  (e.g. 12.5 MB on H100)             |
|                                                |                                     |
|  * Persisting lines: HIGHEST retention         |  * Normal lines: standard SRRIP/LRU |
|    (evict_last; pinned across waves/kernels)   |  * Streaming lines: LOWEST priority |
|  * Normal/Streaming: CAN borrow idle space,    |    (evict_first; immediately victim |
|    but IMMEDIATELY evicted by Persisting       |     so cold scans never flush hot)  |
+------------------------------------------------+-------------------------------------+
                                            |
                                            v  (L2 Miss / Writeback)
                          HBM3 / HBM3e DRAM (3.35 TB/s ~ 8.0 TB/s)
```

该硬件架构图揭示了三条极其关键的工程事实：

1. **弹性借用机制（Opportunistic Borrowing）**：当 `Persisting` 数据没有填满预留区时，未使用的预留容量并不会被白白浪费，普通访存与流式访存依然可以借用；一旦新的 `Persisting` 访存到达，硬件会优先驱逐借用该区域的非持久化缓存行，确保持久化数据获得配额保障。
2. **窗口匹配发生在地址译码阶段**：当内核运行在配置了 `accessPolicyWindow` 的 Stream 或 Graph Node 上时，硬件对每一次落在 `[base_ptr, base_ptr + num_bytes)` 内的全局内存访问，以近似 `hitRatio` 的概率赋予 `hitProp`，其余 `1 - hitRatio` 的概率赋予 `missProp`。该映射由硬件基于地址哈希/伪随机分布完成——**对于同一个地址，在同一硬件配置和窗口参数下其归类是一致的**，从而保证被选中的那部分子集能够在多轮迭代中持续命中 L2。
3. **跨分区对称生效**：在 Hopper/Blackwell 的双分区（Dual-Partition）或多 Slice L2 架构中，地址交错（Address Interleaving）将连续张量均匀散列到所有 L2 Partition 上；每个 L2 Partition 按相同比例执行预留配额与驱逐策略，因此窗口字节数与预留上限在宏观容量上可直接按全局字节数建模。

## 3. 核心数学推导：`hitRatio` 最优定容公式与抗颠簸机理

官方指南中最容易被工程团队误用的参数正是 `hitRatio`。许多开发者直觉地认为：“既然我的热缓冲区非常重要，那 `hitRatio` 应该无脑设为 `1.0`。”——**当热缓冲区大小超过 L2 预留容量时，`hitRatio = 1.0` 反而会引发灾难性的缓存颠簸（Thrashing），导致持久化收益归零甚至负优化！**

### 3.1 单流超容场景的精确推导

设：
- $C_{\text{persist}}$ 为通过 `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)` 设定的 L2 预留容量（字节）；
- $W = \min(\text{num\_bytes},\; \text{accessPolicyMaxWindowSize})$ 为热缓冲区的窗口大小（字节）；
- $r = \text{hitRatio} \in [0, 1]$，且配置 `hitProp = cudaAccessPropertyPersisting`、`missProp = cudaAccessPropertyStreaming`；
- 内核对该缓冲区执行 $T$ 轮重复遍历（$T \gg 1$，例如跨多个迭代、多个微批次或同一 Stream 内连续发射的 $T$ 个 Kernel）。

进入持久化预留区的期望工作集容量为：

$$
V_{\text{persist}}(r) = r \cdot W
$$

分两种情形分析稳态性能：

#### 情形 A：热缓冲区完全装得下（$W \le C_{\text{persist}}$）

令 $r^* = 1.0$，则 $V_{\text{persist}} = W \le C_{\text{persist}}$。第 $1$ 轮产生 $W$ 字节的冷启动缺失（Compulsory Misses），后续 $T - 1$ 轮全部命中 L2 预留区。总 HBM 访存量为：

$$
\text{Traffic}_{\text{HBM}}(T) = W \quad (\text{而非 } T \cdot W)
$$

稳态 L2 命中率趋近 $100\%$。

#### 情形 B：热缓冲区超出 L2 预留容量（$W > C_{\text{persist}}$）

对比两种 `hitRatio` 取值策略：

1. **错误策略：$r = 1.0$（全量尝试持久化）**
   硬件试图将全部 $W$ 字节塞入容量仅为 $C_{\text{persist}} < W$ 的预留区。当执行顺序或循环扫描时，每加载一个新的缓存行，LRU/伪 LRU 策略就会将最早加载的那个持久化缓存行逐出——而该行恰恰是下一轮最先被访问的数据（经典的 **Cyclic Thrashing / Belady 退化现象**）。结果：
   - 稳态 L2 命中率跌至 $\approx 0\%$；
   - $T$ 轮遍历的总 HBM 流量仍高达 $\text{Traffic}_{\text{HBM}}^{\text{thrash}}(T) \approx T \cdot W$；
   - 更糟糕的是，大量无意义的持久化行驱逐/替换还增加了 L2 标签目录压力，并可能挤压其他正常访问。

2. **最优策略：将持久化工作集严格钉死在预留容量内**
   要求 $V_{\text{persist}}(r) = r \cdot W \le C_{\text{persist}}$，由此推导出理论最优的 `hitRatio` 上界：

$$
r^* = \min\!\left(1.0,\; \frac{C_{\text{persist}}}{W}\right) = \min\!\left(1.0,\; \frac{\text{L2\_persist\_size}}{\text{num\_bytes}}\right)
$$

在此配置下：
- 硬件将窗口内约 $r^* \cdot W = C_{\text{persist}}$ 字节的子集标记为 `Persisting`，这些数据在第 $1$ 轮加载后**在全部 $T$ 轮中稳定常驻 L2 预留区，不再发生自驱逐**；
- 剩余 $(1 - r^*) W = W - C_{\text{persist}}$ 字节被标记为 `missProp = Streaming`，走优先驱逐通道流式通过 L2，绝不干扰已被锁定的 $C_{\text{persist}}$ 字节热子集。

因此，$T$ 轮遍历的总 HBM 流量降至：

$$
\text{Traffic}_{\text{HBM}}^{\text{opt}}(T) = \underbrace{C_{\text{persist}}}_{\text{仅第 1 轮冷加载}} + \underbrace{T \cdot (W - C_{\text{persist}})}_{\text{其余部分每轮流式读取}} = T \cdot W - (T - 1) C_{\text{persist}}
$$

随着轮数 $T$ 增大，HBM 流量相对基准的节省比例收敛至：

$$
\lim_{T \to \infty} \frac{\text{Traffic}_{\text{HBM}}^{\text{thrash}}(T) - \text{Traffic}_{\text{HBM}}^{\text{opt}}(T)}{\text{Traffic}_{\text{HBM}}^{\text{thrash}}(T)} = \frac{C_{\text{persist}}}{W} = r^*
$$

若忽略启动延迟，内存受限（Memory-Bound）内核的有效聚合带宽 $B_{\text{eff}}$ 可按两级串行时间加权调和平均推导（设 L2 有效带宽为 $B_{\text{L2}}$，HBM 有效带宽为 $B_{\text{HBM}}$）：

$$
B_{\text{eff}}(r^*) = \frac{1}{\dfrac{r^*}{B_{\text{L2}}} + \dfrac{1 - r^*}{B_{\text{HBM}}}}
$$

例如在 H100 上（$B_{\text{HBM}} = 3.35\text{ TB/s}$，$B_{\text{L2}} \approx 12\text{ TB/s}$），即使热表达到 $W = 60\text{ MB}$（超过 $C_{\text{persist}} = 37.5\text{ MB}$），通过设定 $r^* = 37.5 / 60 = 0.625$，有效带宽也能从 $3.35\text{ TB/s}$ 跃升至：

$$
B_{\text{eff}} = \frac{1}{\frac{0.625}{12} + \frac{0.375}{3.35}} \approx \frac{1}{0.0521 + 0.1119} \approx 6.10\text{ TB/s} \quad (\text{+82\% 吞吐提升})
$$

<div class="callout" markdown="1">
<strong>工程安全系数（Safety Margin）经验法则：</strong>
由于 L2 是组相联缓存（Set-Associative），且硬件哈希分类存在统计方差，在生产中若严格按 $r = C_{\text{persist}} / W$ 满打满算，局部 L2 Set 仍可能出现轻微的冲突缺失（Conflict Misses）。工程上通常乘以一个安全折减系数 $\alpha \in [0.85, 0.95]$：
$$
r_{\text{prod}} = \min\!\left(1.0,\; \alpha \cdot \frac{C_{\text{persist}}}{W}\right)
$$
并在 Nsight Compute（`ncu`）中直接观测 `lts__t_sector_hit_rate.pct`（L2 命中率）与 `dram__bytes_read.sum`（HBM 实际读流量）对 $\alpha$ 做微调扫参。
</div>

### 3.2 多流并发场景的配额约束推导

当 $K$ 个 CUDA Stream 并发执行，各自配置了窗口大小 $W_k$ 与命中比例 $r_k$ 时，由于所有并发内核**共享同一份设备级 L2 预留容量 $C_{\text{persist}}$**，避免跨流互相驱逐的充要容量约束为：

$$
\sum_{k=1}^{K} r_k \cdot W_k \le \alpha \cdot C_{\text{persist}}
$$

若根据各流的复用频率（Reuse Count $T_k$）分配配额权重 $\beta_k \ge 0$（满足 $\sum_{k=1}^{K} \beta_k \le \alpha$），则每个流的最优 `hitRatio` 为：

$$
r_k^* = \min\!\left(1.0,\; \frac{\beta_k \cdot C_{\text{persist}}}{W_k}\right)
$$

特别地，官方第 4.15.2 节给出的例子（$C_{\text{persist}} = 16\text{ KB}$，两个并发流各有 $W_1 = W_2 = 16\text{ KB}$），正是 $\beta_1 = \beta_2 = 0.5 \implies r_1 = r_2 = 0.5$ 的特例。

## 4. 攻守兼备：为何必须将巨型流式张量标记为 `Streaming`？

L2 缓存优化存在“一正一反”两个独立杠杆，仅靠单边往往无法发挥全部潜力：

1. **正向锁定（Positive Protection）**：将高频复用的小权重、路由矩阵、查找表设为 `cudaAccessPropertyPersisting`，赋予其在预留区内的最高留存优先级（`evict_last`）。
2. **反向驱逐提示（Negative Eviction Hint）**：将只读一次或只写一次的巨型张量（如长序列 KV Cache 扫描、大型输入/输出激活矩阵、全量梯度规约流）显式设为 `cudaAccessPropertyStreaming`，赋予其最高驱逐优先级（`evict_first`）。

### 为什么仅仅设置 `Normal` 不够，必须用 `Streaming`？

在现代 GPU 的 L2 替换状态机（如基于 Re-Reference Prediction Value, RRPV 的硬件策略）中：
- **`Normal` 访存**：新分配的缓存行会被赋予中等留存权重。当一个 512 MB 的 KV Cache 以 `Normal` 属性流过 50 MB L2 时，它会迅速占满**全部非预留区域**（甚至驱逐尚未标记为 `Persisting` 但仍有短周期复用价值的其他数据，如相邻层激活、Tile 边界重叠数据、PagedAttention Block Table、Quantization Scales 等），造成严重的**缓存污染（Cache Pollution）**。
- **`Streaming` 访存**：硬件为新加载的缓存行直接打上最低留存标记（即刻可驱逐 / `evict_first`）。当巨型流式数组连续读取下一个缓存行时，**它会优先驱逐自己刚刚读过的旧流式缓存行**，从而把整个流式工作集压缩在极小的瞬态 L2 窗口内，把绝大部分 L2 空间留给 `Normal` 和 `Persisting` 数据。

### 单窗口局限与 `cuda::annotated_ptr` 协同模式

`cudaAccessPolicyWindow` 有一个重要硬件约束：**每个 CUDA Stream 或 CUDA Graph Kernel Node 在同一时刻只能激活一个连续地址范围的访问策略窗口**。在真实的深度学习内核中，往往同时存在多个指针（例如：1 个热权重指针 `W_hot` + 1 个小缩放因子指针 `scales` + 2 个巨型流式输入/输出指针 `KV_cache`、`Out`）。此时应采用两种工程模式协同：

- **模式 1（Memory Pool 聚合 + 单窗口）**：在显存分配阶段将多个小热张量（如 Router 权重 + Shared Expert 权重 + RoPE 表）打包到同一段连续显存块中，用单个 `cudaAccessPolicyWindow` 统一覆盖（`hitProp = Persisting`，`missProp = Streaming`）。
- **模式 2（Stream Window + `libcu++` `cuda::annotated_ptr` 组合）**：对无法修改的库内核继续用 Stream 级 `accessPolicyWindow`；对自研融合内核（如 FlashDecoding / MoE Dispatch / Fused GEMV），使用 `cuda::annotated_ptr` 为不同指针精确标注 `persisting` 与 `streaming`：

```cpp
#include <cuda/annotated_ptr>

__global__ void fused_decode_step(
    const half* __restrict__ hot_weights_raw,   // 小体量高频复用权重 -> Persisting
    const half* __restrict__ kv_cache_raw,      // 百 MB 级单次扫描 KV Cache -> Streaming
    half*       __restrict__ out_raw,           // 单次写出缓冲 -> Streaming
    int num_kv_elems, int hidden_dim)
{
    cuda::annotated_ptr<const half, cuda::access_property::persisting> hot_w{hot_weights_raw};
    cuda::annotated_ptr<const half, cuda::access_property::streaming>  kv_ptr{kv_cache_raw};
    cuda::annotated_ptr<half,       cuda::access_property::streaming>  out_ptr{out_raw};

    // 编译器将为 hot_w 生成 evict_last 策略，为 kv_ptr / out_ptr 生成 evict_first 策略
    // 即使 kv_cache 扫描数百 MB，也不会将 hot_w 或其他 Normal 复用表逐出 L2
}
```

## 5. 完整 API 语义、生命周期规范与重置陷阱

### 5.1 三种访问属性与三种重置方式全景对照

| 枚举 / API | 硬件驱逐优先级语义 | 典型适用场景 | 潜在风险与工程注意 |
| :--- | :--- | :--- | :--- |
| `cudaAccessPropertyPersisting` | 优先保留在 L2 预留区（`evict_last`） | 高频复用的小权重、Router、热 Embedding、查找表、迭代求解矩阵 | 用完不重置会导致 **Persistence-After-Use** 泄漏 |
| `cudaAccessPropertyStreaming` | 优先驱逐（`evict_first`） | 单次扫描的长上下文 KV Cache、激活写出、超过预留容量的窗口 `missProp` | 若误标在存在跨 CTA 复用的张量上，会导致 L2 命中率骤降 |
| `cudaAccessPropertyNormal` | 清除先前 `Persisting` 标记，恢复默认替换优先级 | **精准重置**某段历史持久化区域，避免波及其他并发 Stream | 需要随后续访问该区域的内核或显式窗口更新生效 |
| `cudaCtxResetPersistingL2Cache()` | 将**整个 CUDA Context** 内所有 L2 持久化缓存行重置为正常状态 | 阶段切换（如推理阶段切回训练或切入全量密集 GEMM）时彻底清空残留标签 | **Context 全局生效**！若其他并发 Stream 正依赖 L2 持久化，会误清其标签 |
| 自动衰减（Automatic Reset） | 长期未触及的持久化行最终由硬件回收 | **禁止依赖** | 回收耗时不确定，极易引起尾延迟抖动与基准测试不可复现 |

### 5.2 标准四阶段工程生命周期（含官方核心代码范式）

所有生产级 L2 持久化控制都必须严格遵循 **“查询并预留 → 绑定窗口 → 多轮复用 → 关闭窗口并重置”** 四步闭环：

```cpp
// 1. 查询设备属性并按上限设置 L2 预留配额
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, device_id);
size_t persist_size = std::min<size_t>(
    static_cast<size_t>(prop.l2CacheSize * 0.75),
    static_cast<size_t>(prop.persistingL2CacheMaxSize));
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_size);

// 2. 计算合法窗口大小与防颠簸 hitRatio
size_t window_size = std::min<size_t>(prop.accessPolicyMaxWindowSize, num_bytes);
float  hit_ratio   = std::min<float>(1.0f, 0.90f * static_cast<float>(persist_size) / static_cast<float>(window_size));

cudaStreamAttrValue attr{};
attr.accessPolicyWindow.base_ptr  = reinterpret_cast<void*>(hot_ptr);
attr.accessPolicyWindow.num_bytes = window_size;
attr.accessPolicyWindow.hitRatio  = hit_ratio;
attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);

// 3. 在同一 Stream 中多次复用 hot_ptr（跨 Kernel 同样生效）
for (int step = 0; step < num_steps; ++step) {
    kernel_A<<<grid, block, 0, stream>>>(hot_ptr, stream_in);
}
kernel_B<<<grid, block, 0, stream>>>(hot_ptr, stream_out);

// 4. 必须关闭窗口并重置持久化状态，把完整 L2 还给后续密集计算
attr.accessPolicyWindow.num_bytes = 0;
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
cudaCtxResetPersistingL2Cache();

// 后续大型 GEMM / Attention 内核恢复完整 L2 容量
dense_gemm_kernel<<<grid, block, 0, stream>>>(large_A, large_B, large_C);
```

<div class="callout" markdown="1">
<strong>三大高频生产陷阱（Deployment & Correctness Pitfalls）：</strong>
<ol>
<li><strong>MIG 与 MPS 部署差异</strong>：在 <strong>MIG（Multi-Instance GPU）</strong> 模式下，L2 Set-Aside 功能被硬件/驱动<strong>完全禁用</strong>；在 <strong>MPS（Multi-Process Service）</strong> 模式下，运行时调用 <code>cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)</code> 无法生效，必须在启动 MPS Control Daemon 之前通过环境变量 <code>CUDA_DEVICE_DEFAULT_PERSISTING_L2_CACHE_PERCENTAGE_LIMIT</code>（例如设为 <code>50</code> 或 <code>75</code>）静态指定全局百分比。</li>
<li><strong><code>accessPolicyMaxWindowSize</code> 越界报错</strong>：若直接将超过 <code>prop.accessPolicyMaxWindowSize</code>（许多架构上为 128 MB）的 <code>num_bytes</code> 传入 <code>cudaStreamSetAttribute</code>，API 会直接返回 <code>cudaErrorInvalidValue</code>。务必先执行 <code>std::min(prop.accessPolicyMaxWindowSize, num_bytes)</code> 截断！</li>
<li><strong><code>cudaCtxResetPersistingL2Cache()</code> 的同步与作用域陷阱</strong>：该函数是<strong>主机端立即执行的上下文级操作</strong>，并非按流排队（Stream-Ordered）。如果在异步启动的持久化内核尚未执行完毕时就立刻在主机端调用 <code>cudaCtxResetPersistingL2Cache()</code>，可能提前清掉正在执行的内核的持久化状态；此外在多流并发场景下会波及其他正在使用 L2 预留区的流。若需流有序的局部重置，应在目标 Stream 上将原窗口属性改设为 <code>hitProp = cudaAccessPropertyNormal</code>、<code>missProp = cudaAccessPropertyNormal</code> 并执行收尾访问，或在确认同步点（如 <code>cudaStreamSynchronize</code> / Graph 依赖边）后再调用 <code>cudaCtxResetPersistingL2Cache()</code>。</li>
</ol>
</div>

## 6. 前沿 AI Infra 实战：H100（50 MB L2）与 B200（126 MB L2）的 L2 驻留案例

在 LLM 推理与大规模推荐系统中，L2 Cache Control 已成为压榨微秒级尾延迟（TTFT / TPOT）的关键底层手段。以下结合 **H100（50 MB L2，典型最大预留 ~37.5 MB）** 与 **B200（126 MB L2，支持更大规模片上热驻留）** 剖析两类最具代表性的工业级用例。

### 6.1 场景一：LLM Decode 阶段（投机解码草稿模型、LoRA 适配器与长上下文 KV 保护）

LLM 自回归 Decode 阶段是典型的**访存受限（Memory-Bound）**负载（低 Batch 下算术强度远低于 GPU Roofline 拐点），核心瓶颈不在 Tensor Core 算力而在 HBM 读带宽：

1. **投机解码（Speculative Decoding / EAGLE / Medusa）草稿权重 L2 Pinning**：
   - 每一轮验证周期内，小体量 Draft Model（或 EAGLE 轻量级预测头，FP8/INT4 量化后权重体量通常仅 **20–35 MB**）需要连续自回归执行 $K = 4\text{–}8$ 步前向推理。
   - **H100 实践**：将 30 MB 的 Draft 权重连续排布并绑定到 `cudaLimitPersistingL2CacheSize = 37.5 MB` 的 L2 预留区（`hitRatio = 1.0`），结合 CUDA Graph（`cudaGraphKernelNodeSetAttribute`）发射全部 $K$ 步 Draft 内核。第 1 步冷加载后，第 $2 \sim K$ 步权重直接命中 12 TB/s 的片上 L2，Draft 阶段延迟可降低 **2×–2.8×**。
   - **B200 进阶**：凭借 126 MB 超大 L2，可将更大参数量的 FP4/FP8 Draft 模型（例如 60–90 MB 级别）或多组高频共享投影权重整块常驻片上，使 $K$ 步投机草稿几乎完全脱离 HBM 带宽墙。
2. **多租户 LoRA 适配器与高频辅助表驻留 + 128K KV Cache 流式隔离**：
   - 在长上下文 Decode（如 64K–128K Token，单请求 KV Cache 达数 GB）中，FlashDecoding / PagedAttention 内核每步只扫描一次 KV Cache，但会在成百上千个 CTA / Split-K 分区之间反复读取**热 LoRA 矩阵（$A, B$ 仅数 MB）、RMSNorm 权重、RoPE $\cos/\sin$ 频率表、FP4/INT4 反量化查找表（LUT）及 Block Table**。
   - 若不做 L2 控制，几百 MB 的 KV Cache 扫描会瞬间冲垮 L2，把上述几 MB 的高频小表全部踢回 HBM。
   - **优化策略**：将高频辅助表与热 LoRA 权重标记为 `Persisting`（通过 `accessPolicyWindow` 打包覆盖），同时将 KV Cache 指针通过 `cuda::annotated_ptr<..., cuda::access_property::streaming>` 标记为 `Streaming`，在不增加任何硬件开销的前提下彻底消除缓存污染。

### 6.2 场景二：MoE（混合专家）路由/共享专家与 DLRM 热 Embedding 子表

1. **MoE Router（门控矩阵）与 Shared Experts（共享专家）驻留**：
   - 在 DeepSeek-V3 / Qwen-MoE 等细粒度 MoE 架构中，存在鲜明的“热/冷分层”特征：
     - **极热小张量**：门控路由权重 $W_{\text{gate}} \in \mathbb{R}^{d \times E}$（例如 $d=7168, E=256$，BF16 仅约 $3.5\text{ MB}$）、**共享专家（Shared Experts）**权重（每个 Token 必经，例如 FP8 压缩后 20–40 MB）、以及 FP8 分块量化缩放因子（Block Scales）。
     - **巨型稀疏冷张量**：众多 Routed Experts 权重与跨卡 All-to-All Dispatch 缓冲。
   - **H100 / B200 实践**：在多微批次流水线（Micro-batch Pipelining）或连续 Decode 步中，将当前层及下一层预取的 Router + Shared Expert 权重以及高频访问的 Token 路由索引表钉入 L2 Persisting 区域（H100 上可稳定容纳 ~30–35 MB，B200 上可轻松容纳完整多层 Shared Experts 与 Scales），并将 Routed Experts 的一次性权重读取设为 `Streaming`，避免稀疏专家权重把共享专家与路由缩放因子挤出 L2。
2. **推荐系统 / DLRM 幂律（Zipfian）热 Embedding 子表驻留**：
   - 工业界推荐模型（DLRM）的 Embedding 表动辄数十 GB，但词表访问高度符合 Zipf 分布：排名前 $1\%\text{–}5\%$ 的高频 ID（例如热门商品/高频用户特征）贡献了 $60\%\text{–}85\%$ 的查表请求。
   - **工程落地**：离线或周期性按访问频次重排 Embedding 行，将最热的 $W_{\text{hot}}$ 字节（如 H100 上取 32–36 MB，B200 上取 80–90 MB）连续放置在表的起始地址 `[emb_base, emb_base + W_hot)`，将该前缀绑定到 `accessPolicyWindow`（`hitProp = Persisting`，`missProp = Streaming`）。由于无需改动稀疏查表内核逻辑即可把占大头的随机小粒度（32B/64B）HBM 访存转化为 L2 命中，端到端 Embedding Lookup 吞吐常可提升 **1.5×–3×**。

<div class="callout" markdown="1">
<strong>性能验证闭环（Nsight Compute 黄金指标）：</strong>
部署 L2 持久化策略后，切忌凭直觉拍板，应使用 <code>ncu</code> 对比开启前后的三项核心硬件计数器：
<ul>
<li><code>lts__t_sector_hit_rate.pct</code>：L2 总体扇区命中率是否显著上升；</li>
<li><code>dram__bytes_read.sum</code> / <code>dram__bytes_write.sum</code>：实际 HBM 读/写流量是否按理论预期下降；</li>
<li><code>gpu__time_duration.sum</code>：内核实际执行时间（以及后续相邻非持久化内核的时间！确认没有因忘记 Reset 导致下游 Kernel 变慢）。</li>
</ul>
</div>

## 7. 深度工程自测与实战推导

{% details 实战推导题 1：H100 上超容热权重缓冲区的 hitRatio 最优计算与 HBM 带宽收益分析 %}
**题目背景**

在一台 NVIDIA H100 SXM5（通过 `cudaGetDeviceProperties` 测得 `l2CacheSize = 50 MB`、`persistingL2CacheMaxSize = 37.5 MB`、`accessPolicyMaxWindowSize = 128 MB`，HBM3 实测有效带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$，L2 实测有效带宽 $B_{\text{L2}} = 12.0\text{ TB/s}$）上，一个 CUDA Graph 内的自定义推理内核需要反复顺序遍历一块 $W = 60\text{ MB}$ 的量化热查找表（连续 $T = 16$ 轮），每轮均为纯访存受限。

1. 如果开发者直接将 `hitRatio` 设为 `1.0`，估算 16 轮遍历的总 HBM 读取量与稳态带宽；
2. 推导使 L2 不发生循环颠簸的理论最优 `hitRatio` $r^*$，并给出考虑 $0.90$ 冲突安全系数的工程取值 $r_{\text{prod}}$；
3. 计算采用 $r^*$ 时 16 轮的总 HBM 读取量、HBM 流量降幅以及理论有效带宽 $B_{\text{eff}}$；
4. 写出该 CUDA Graph Kernel Node 配置属性的关键 C++ 代码片段。

---

**参考解答**

**1. `hitRatio = 1.0` 时的颠簸分析**

由于 $W = 60\text{ MB} > C_{\text{persist}} = 37.5\text{ MB}$，强行将 `hitRatio = 1.0` 会使 60 MB 全部竞争 37.5 MB 的预留区。在顺序循环遍历下，每轮加载新块都会将最早加载（且下一轮最先需要）的块驱逐出 L2，发生严重 Cyclic Thrashing：
- 稳态 L2 命中率 $\approx 0\%$；
- 16 轮总 HBM 读取量：
$$
\text{Traffic}_{\text{thrash}}(16) \approx 16 \times 60\text{ MB} = 960\text{ MB}
$$
- 稳态有效带宽被锁死在 HBM 带宽上限 $B_{\text{HBM}} \approx 3.35\text{ TB/s}$。

**2. 最优 `hitRatio` 推导**

首先确认窗口不越界：$W = 60\text{ MB} \le \text{accessPolicyMaxWindowSize} = 128\text{ MB}$，完整窗口可用。
要求持久化子集不超过 L2 预留上限：

$$
r^* = \min\!\left(1.0,\; \frac{C_{\text{persist}}}{W}\right) = \frac{37.5\text{ MB}}{60\text{ MB}} = 0.625
$$

引入安全系数 $\alpha = 0.90$ 以吸收 L2 组相联冲突与哈希方差，工程推荐值为：

$$
r_{\text{prod}} = 0.90 \times 0.625 = 0.5625
$$

**3. 总 HBM 流量降幅与有效带宽计算（按理论值 $r^* = 0.625$）**

- 被锁定的 $37.5\text{ MB}$ 仅在第 1 轮从 HBM 加载一次，其余 $60 - 37.5 = 22.5\text{ MB}$ 设为 `missProp = Streaming`，每轮流式读取：

$$
\text{Traffic}_{\text{opt}}(16) = 37.5 + 16 \times 22.5 = 37.5 + 360 = 397.5\text{ MB}
$$

- HBM 总读流量相比 `hitRatio = 1.0` 减少了：

$$
\frac{960 - 397.5}{960} = \frac{562.5}{960} \approx 58.6\%
$$

- 稳态有效访存带宽（忽略第 1 轮冷启动开销）：

$$
B_{\text{eff}} = \frac{1}{\dfrac{0.625}{12.0} + \dfrac{0.375}{3.35}} = \frac{1}{0.05208 + 0.11194} \approx 6.10\text{ TB/s}
$$

相比 `hitRatio = 1.0`（$3.35\text{ TB/s}$），实现了 **$1.82\times$ 的有效带宽加速**（若取安全值 $r_{\text{prod}} = 0.5625$，稳态带宽仍达 $\approx 5.63\text{ TB/s}$，加速 $1.68\times$ 且无抖动）。

**4. CUDA Graph Kernel Node 配置代码**

```cpp
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, device_id);
size_t persist_bytes = std::min<size_t>(
    static_cast<size_t>(prop.l2CacheSize * 0.75),
    static_cast<size_t>(prop.persistingL2CacheMaxSize));
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_bytes);

size_t window_bytes = std::min<size_t>(prop.accessPolicyMaxWindowSize, 60ULL * 1024 * 1024);
float  hit_ratio    = std::min<float>(1.0f, 0.90f * static_cast<float>(persist_bytes) / static_cast<float>(window_bytes));

cudaKernelNodeAttrValue node_attr{};
node_attr.accessPolicyWindow.base_ptr  = reinterpret_cast<void*>(hot_lut_ptr);
node_attr.accessPolicyWindow.num_bytes = window_bytes;
node_attr.accessPolicyWindow.hitRatio  = hit_ratio;
node_attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
node_attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;

cudaGraphKernelNodeSetAttribute(
    kernel_node, cudaKernelNodeAttributeAccessPolicyWindow, &node_attr);
```
{% enddetails %}

{% details 实战推导题 2：多流并发 MoE 推理的 L2 预留配额分配与重置陷阱排查 %}
**题目背景**

在一台配备 126 MB L2 缓存的 Blackwell GPU 上（假设运行时查询得到 `persistingL2CacheMaxSize = 94.5 MB`、`accessPolicyMaxWindowSize = 128 MB`，并已成功将 `cudaLimitPersistingL2CacheSize` 设为 $C_{\text{persist}} = 90\text{ MB}$），系统有两个并发执行的 CUDA Stream：
- **Stream A**：运行 MoE Router + Shared Expert 内核，热权重连续缓冲区 $W_A = 48\text{ MB}$（每轮微批次必读，优先级权重 $\beta_A = 0.55$）；
- **Stream B**：运行热 Embedding 查表内核，高频子表窗口 $W_B = 72\text{ MB}$（剩余配额给 Stream B）。

在 Stream A 结束后，Stream B 仍在继续执行，而新启动的 **Stream C** 将对大规模稠密矩阵执行 GEMM（需要尽量多的正常 L2 空间）。

请回答：
1. 若考虑总安全系数 $\alpha = 0.90$，计算 Stream A 与 Stream B 互不驱逐的 `hitRatio` 分配方案 $(r_A, r_B)$；
2. 某工程师在 Stream A 结束后立刻在主机端调用了 `cudaCtxResetPersistingL2Cache()`，这会引发哪两个严重问题？应当如何正确修改？
3. 当该服务被迁移到多租户 **MPS** 集群部署时，运维发现 `cudaDeviceSetLimit` 报无效或未生效，应该如何解决？

---

**参考解答**

**1. 多流并发 L2 预留配额与 `hitRatio` 分配**

总安全可用持久化容量为：

$$
C_{\text{safe}} = \alpha \cdot C_{\text{persist}} = 0.90 \times 90\text{ MB} = 81\text{ MB}
$$

- **Stream A 配额**：按重要性权重 $\beta_A$ 分配（需满足 $\beta_A + \beta_B \le \alpha = 0.90$），若给 Stream A 预留 $48\text{ MB}$（使其 48 MB Shared Expert + Router 100% 完整常驻，占用比例 $\beta_A = 48 / 90 \approx 0.533$）：
  $$
  r_A = \min\!\left(1.0,\; \frac{48\text{ MB}}{48\text{ MB}}\right) = 1.0
  $$
- **Stream B 剩余可用安全配额**：$81 - 48 = 33\text{ MB}$，因此：
  $$
  r_B = \min\!\left(1.0,\; \frac{33\text{ MB}}{72\text{ MB}}\right) \approx 0.458
  $$

验证总持久化占用量：

$$
r_A W_A + r_B W_B = 1.0 \times 48 + 0.458 \times 72 \approx 81.0\text{ MB} \le 0.90 \times 90\text{ MB}
$$

此时 Stream A 的全部共享专家权重与 Stream B 的 33 MB 核心热 Embedding 能够和平共处，不会互相逐出；Stream B 其余 $(1 - 0.458) \times 72 \approx 39\text{ MB}$ 通过 `missProp = cudaAccessPropertyStreaming` 流式通过。

**2. 主机端立即调用 `cudaCtxResetPersistingL2Cache()` 的两大陷阱与修复**

- **陷阱一（异步竞态）**：`cudaCtxResetPersistingL2Cache()` 不是 Stream-Ordered 操作。若仅在主机端把 Stream A 的内核提交完就立即调用它，此时 Stream A 的内核可能才刚开始在 GPU 上执行，导致 Stream A 自己的持久化标签被过早清空。
- **陷阱二（跨流误伤）**：`cudaCtxResetPersistingL2Cache()` 作用于**整个 CUDA Context**，会一并清空仍在运行的 **Stream B** 在 L2 中的持久化热 Embedding 缓存行，导致 Stream B 吞吐暴跌。

**正确修复方案**：
1. 先将 Stream A 的访问窗口禁用或改为定向 `cudaAccessPropertyNormal`（若需立刻释放 `W_A` 的持久化属性而不影响 Stream B，可在 Stream A 中将 `[base_A, base_A + W_A)` 的 `hitProp`/`missProp` 设为 `cudaAccessPropertyNormal` 后再通过收尾内核触及或关闭窗口 `num_bytes = 0`）；
2. **仅当 Stream A 与 Stream B 均通过同步事件确认完成后**，在切入全局全量稠密 GEMM（Stream C）之前，再调用 `cudaCtxResetPersistingL2Cache()` 彻底回收全部持久化配额。

```cpp
// Stream A 释放自身窗口而不波及并发的 Stream B
cudaStreamAttrValue reset_attr{};
reset_attr.accessPolicyWindow.base_ptr  = reinterpret_cast<void*>(moe_shared_ptr);
reset_attr.accessPolicyWindow.num_bytes = 48ULL * 1024 * 1024;
reset_attr.accessPolicyWindow.hitRatio  = 1.0f;
reset_attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
reset_attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
cudaStreamSetAttribute(streamA, cudaStreamAttributeAccessPolicyWindow, &reset_attr);
// ...（可选：若有轻量收尾读/写该区域后，立即置 num_bytes = 0 关闭窗口）
reset_attr.accessPolicyWindow.num_bytes = 0;
cudaStreamSetAttribute(streamA, cudaStreamAttributeAccessPolicyWindow, &reset_attr);
```

**3. MPS 多进程环境下的正确配置方式**

在 **MPS（Multi-Process Service）** 模式下，单个客户端进程无权通过 `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)` 修改跨进程共享的 GPU 级 L2 预留大小。必须在**启动 MPS 控制守护进程（`nvidia-cuda-mps-control -d`）之前**，在服务端环境变量中统一配置默认百分比，例如：

```bash
export CUDA_DEVICE_DEFAULT_PERSISTING_L2_CACHE_PERCENTAGE_LIMIT=75
nvidia-cuda-mps-control -d
```

此外，如果集群改用 **MIG（Multi-Instance GPU）** 切分，需在服务启动时检测环境并做好优雅降级，因为 MIG 模式下 L2 预留功能处于硬件禁用状态。
{% enddetails %}
