当 CUDA 内核反复访问全局内存中的某一段数据区域时，这类数据访问可视为**持久化访问（Persisting Access）**；反之，如果某段数据仅被访问一次，则这类数据访问可视为**流式访问（Streaming Access）**。

计算能力（Compute Capability）8.0 及以上的设备具备影响数据在 L2 缓存中驻留策略的能力，从而有望为全局内存访问提供更高的带宽和更低的延迟。

该功能主要通过两套 API 向开发者暴露：

- **CUDA Runtime API**（自 CUDA 11.0 起引入）：提供对 L2 缓存持久化行为的编程级控制。
- **libcu++ 库中的 `cuda::annotated_ptr` API**（自 CUDA 11.5 起引入）：在 CUDA 内核中通过为指针注解内存访问属性，实现类似的效果。

下文将重点介绍 CUDA Runtime API。有关 `cuda::annotated_ptr` 方式的详细信息，请参阅 libcu++ 官方文档。

## 4.15.1 为持久化访问预留 L2 缓存

可以将 L2 缓存中的一部分容量专门预留（Set-Aside）出来，用于全局内存的持久化数据访问。持久化访问对该部分预留的 L2 缓存享有优先使用权；而对全局内存的普通（Normal）访问或流式（Streaming）访问，仅在持久化访问未使用该预留区域时才能利用这部分 L2 缓存。

在硬件允许的上限范围内，可以通过如下方式调整用于持久化访问的 L2 缓存预留大小：

```cpp
cudaGetDeviceProperties(&prop, device_id);
size_t size = min(int(prop.l2CacheSize * 0.75), prop.persistingL2CacheMaxSize);
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, size); /* set-aside 3/4 of L2 cache for persisting accesses or the max allowed*/
```

当 GPU 配置为多实例 GPU（Multi-Instance GPU，MIG）模式时，L2 缓存预留功能会被禁用。

当使用多进程服务（Multi-Process Service，MPS）时，无法通过 `cudaDeviceSetLimit` 修改 L2 缓存的预留大小。此时，只能在启动 MPS 服务器时通过环境变量 `CUDA_DEVICE_DEFAULT_PERSISTING_L2_CACHE_PERCENTAGE_LIMIT` 来指定预留大小。

## 4.15.2 持久化访问的 L2 策略

**访问策略窗口（Access Policy Window）**指定了一段连续的全局内存区域，以及落在该区域内的访存在 L2 缓存中的持久化属性。

下面的代码示例展示了如何通过 CUDA Stream 设置 L2 持久化访问窗口。

**CUDA Stream 示例**

```cpp
cudaStreamAttrValue stream_attribute;                                         // Stream level attributes data structure
stream_attribute.accessPolicyWindow.base_ptr  = reinterpret_cast<void*>(ptr); // Global Memory data pointer
stream_attribute.accessPolicyWindow.num_bytes = num_bytes;                    // Number of bytes for persistence access.
                                                                              // (Must be less than cudaDeviceProp::accessPolicyMaxWindowSize)
stream_attribute.accessPolicyWindow.hitRatio  = 0.6;                          // Hint for cache hit ratio
stream_attribute.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting; // Type of access property on cache hit
stream_attribute.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;  // Type of access property on cache miss.

//Set the attributes to a CUDA stream of type cudaStream_t
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_attribute);
```

随后，当某个内核在该 CUDA `stream` 中执行时，落在全局内存范围 `[ptr..ptr+num_bytes)` 内的访存相比其他全局内存位置的访存，更有可能持久化驻留在 L2 缓存中。

L2 持久化策略同样可以针对 CUDA Graph 的内核节点（Kernel Node）进行设置，如下例所示：

**CUDA GraphKernelNode 示例**

```cpp
cudaKernelNodeAttrValue node_attribute;                                     // Kernel level attributes data structure
node_attribute.accessPolicyWindow.base_ptr  = reinterpret_cast<void*>(ptr); // Global Memory data pointer
node_attribute.accessPolicyWindow.num_bytes = num_bytes;                    // Number of bytes for persistence access.
                                                                            // (Must be less than cudaDeviceProp::accessPolicyMaxWindowSize)
node_attribute.accessPolicyWindow.hitRatio  = 0.6;                          // Hint for cache hit ratio
node_attribute.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting; // Type of access property on cache hit
node_attribute.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;  // Type of access property on cache miss.

//Set the attributes to a CUDA Graph Kernel node of type cudaGraphNode_t
cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &node_attribute);
```

参数 `hitRatio` 用于指定获得 `hitProp` 属性的访存比例。在上述两个示例中，落在全局内存区域 `[ptr..ptr+num_bytes)` 内的访存有 60% 会被赋予持久化（Persisting）属性，而其余 40% 会被赋予流式（Streaming）属性。具体哪些访存会被归类为持久化（即 `hitProp`）是随机决定的，其概率近似等于 `hitRatio`；具体的概率分布取决于硬件微架构以及内存区域范围。

例如，假设 L2 预留缓存大小为 16 KB，而 `accessPolicyWindow` 中的 `num_bytes` 为 32 KB：

- 当 `hitRatio` 设为 0.5 时，硬件会从 32 KB 的窗口中随机挑选出 16 KB 标记为持久化，并缓存在 L2 预留缓存区域中。
- 当 `hitRatio` 设为 1.0 时，硬件会尝试将整个 32 KB 窗口都缓存进 L2 预留缓存区域。由于预留区域小于窗口容量，缓存行将不断被驱逐，以便在 L2 预留区域中仅保留这 32 KB 数据中最近使用（Most Recently Used）的 16 KB。

因此，合理设置 `hitRatio` 可以避免缓存行颠簸（Thrashing），并从整体上减少数据进出 L2 缓存的搬运量。

小于 1.0 的 `hitRatio` 还可以用来手动控制不同并发 CUDA Stream 中的多个 `accessPolicyWindow` 各自在 L2 中缓存的数据量。例如，假设 L2 预留缓存大小为 16 KB，两个分别位于不同 CUDA Stream 中的并发内核各自配置了一个 16 KB 的 `accessPolicyWindow`：如果两者的 `hitRatio` 均为 1.0，它们在争抢共享的 L2 预留资源时可能会互相驱逐对方的缓存行；而如果将两个 `accessPolicyWindow` 的 `hitRatio` 均设为 0.5，则它们驱逐自身或对方持久化缓存行的可能性都会显著降低。

## 4.15.3 L2 访问属性

针对不同的全局内存数据访问，CUDA 定义了三种访问属性（Access Properties）：

- `cudaAccessPropertyStreaming`：带有流式属性的访存不太可能长期驻留在 L2 缓存中，因为这类访存对应的缓存行会被优先驱逐。
- `cudaAccessPropertyPersisting`：带有持久化属性的访存更有可能驻留在 L2 缓存中，因为这类访存对应的缓存行会被优先保留在 L2 缓存的预留区域内。
- `cudaAccessPropertyNormal`：该访问属性会强制将先前施加的持久化访问属性重置为正常状态。前序 CUDA 内核产生的带有持久化属性的访存，在其预期使用结束后可能仍会在 L2 缓存中滞留很长时间。这种“使用后仍持久驻留（Persistence-After-Use）”的现象，会压缩后续不使用持久化属性的内核所能支配的 L2 缓存容量。通过 `cudaAccessPropertyNormal` 属性重置访问策略窗口，可以清除先前访问的持久化（优先保留）状态，使其恢复到如同未设置任何访问属性时的普通状态。

## 4.15.4 L2 持久化示例

下面的完整示例演示了如何为持久化访问预留 L2 缓存、如何通过 CUDA Stream 在多个内核中利用该 L2 预留缓存，以及如何在使用完毕后重置 L2 缓存：

```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);                                                                  // Create CUDA stream

cudaDeviceProp prop;                                                                        // CUDA device properties variable
cudaGetDeviceProperties( &prop, device_id);                                                 // Query GPU properties
size_t size = min( int(prop.l2CacheSize * 0.75) , prop.persistingL2CacheMaxSize );
cudaDeviceSetLimit( cudaLimitPersistingL2CacheSize, size);                                  // set-aside 3/4 of L2 cache for persisting accesses or the max allowed

size_t window_size = min(prop.accessPolicyMaxWindowSize, num_bytes);                        // Select minimum of user defined num_bytes and max window size.

cudaStreamAttrValue stream_attribute;                                                       // Stream level attributes data structure
stream_attribute.accessPolicyWindow.base_ptr  = reinterpret_cast<void*>(data1);               // Global Memory data pointer
stream_attribute.accessPolicyWindow.num_bytes = window_size;                                // Number of bytes for persistence access
stream_attribute.accessPolicyWindow.hitRatio  = 0.6;                                        // Hint for cache hit ratio
stream_attribute.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;               // Persistence Property
stream_attribute.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;                // Type of access property on cache miss

cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_attribute);   // Set the attributes to a CUDA Stream

for(int i = 0; i < 10; i++) {
    cuda_kernelA<<<grid_size,block_size,0,stream>>>(data1);                                 // This data1 is used by a kernel multiple times
}                                                                                           // [data1 + num_bytes) benefits from L2 persistence
cuda_kernelB<<<grid_size,block_size,0,stream>>>(data1);                                     // A different kernel in the same stream can also benefit
                                                                                            // from the persistence of data1

stream_attribute.accessPolicyWindow.num_bytes = 0;                                          // Setting the window size to 0 disable it
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_attribute);   // Overwrite the access policy attribute to a CUDA Stream
cudaCtxResetPersistingL2Cache();                                                            // Remove any persistent lines in L2

cuda_kernelC<<<grid_size,block_size,0,stream>>>(data2);                                     // data2 can now benefit from full L2 in normal mode
```

## 4.15.5 将 L2 访问重置为正常状态

前序 CUDA 内核留下的持久化 L2 缓存行，在其使用结束后可能会继续长时间驻留在 L2 中。因此，及时将 L2 缓存重置回正常状态，对于让后续的流式访问或普通访存能够以正常优先级充分利用 L2 缓存至关重要。可以通过以下三种方式将持久化访问重置为正常状态：

- 使用 `cudaAccessPropertyNormal` 访问属性，对先前的持久化内存区域进行重置。
- 调用 `cudaCtxResetPersistingL2Cache()`，将 L2 中所有持久化缓存行一次性重置为正常状态。
- 未被再次触及的持久化缓存行**最终**会自动重置为正常状态。但强烈不建议依赖自动重置机制，因为自动重置发生所需的时间长度是不确定的。

## 4.15.6 管理 L2 预留缓存的利用率

在不同 CUDA Stream 中并发执行的多个 CUDA 内核，各自可能绑定了不同的访问策略窗口。然而，L2 缓存的预留区域是由所有并发执行的 CUDA 内核共享的。因此，该预留区域的净占用量等于所有并发内核各自使用量之和。一旦持久化访问的总数据量超过 L2 预留缓存的容量上限，将访存标记为持久化所带来的收益就会随之衰减。

为了有效管理 L2 预留缓存的利用率，应用程序必须统筹考虑以下因素：

- L2 预留缓存的容量大小。
- 可能并发执行的 CUDA 内核集合。
- 所有可能并发执行的 CUDA 内核各自对应的访问策略窗口。
- 何时以及采用何种方式执行 L2 重置，以便让普通访问或流式访问重新以同等优先级使用先前预留的 L2 缓存。

## 4.15.7 查询 L2 缓存属性

与 L2 缓存控制相关的硬件属性包含在 `cudaDeviceProp` 结构体中，可通过 CUDA Runtime API 函数 `cudaGetDeviceProperties` 查询。

相关的 CUDA 设备属性包括：

- `l2CacheSize`：GPU 上可用的 L2 缓存总容量。
- `persistingL2CacheMaxSize`：可为持久化内存访问预留的 L2 缓存最大容量。
- `accessPolicyMaxWindowSize`：访问策略窗口允许设置的最大字节数。

## 4.15.8 控制持久化内存访问的 L2 预留大小

用于持久化内存访问的 L2 预留缓存大小，可通过 CUDA Runtime API 函数 `cudaDeviceGetLimit` 查询，并通过 `cudaDeviceSetLimit` 以 `cudaLimit` 枚举值的形式进行设置。该限额允许设置的最大值为 `cudaDeviceProp::persistingL2CacheMaxSize`。

```cpp
enum cudaLimit {
    /* other fields not shown */
    cudaLimitPersistingL2CacheSize
};
```
