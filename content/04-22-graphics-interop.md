在 CUDA 中直接访问来自其他 API 的 GPU 数据，使开发者能够使用 CUDA 核函数对这些数据进行读写，从而在供其他 API 消费数据的同时充分利用 CUDA 的各项特性。这一机制包含两大核心概念：其一是直接方式，即面向 OpenGL 与 Direct3D [9–11] 的**图形互操作性（Graphics Interoperability）**，允许将 OpenGL 和 Direct3D 的资源直接映射到 CUDA 地址空间中；其二是更为灵活的**外部资源互操作性（External Resource Interoperability）**，通过操作系统原生句柄（OS-level handles）对内存对象与同步对象执行导入和导出操作。外部资源互操作性支持以下 API：Direct3D [11–12]、Vulkan 以及 NVIDIA 软件通信接口（NVIDIA Software Communication Interface，NVSCI）互操作性。

## 4.22.1. 图形互操作性（Graphics Interoperability）

在使用 CUDA 访问 Direct3D 或 OpenGL 资源（例如顶点缓冲对象 VBO）之前，必须先对其进行**注册（register）**和**映射（map）**。调用相应的 CUDA 注册函数（见下文示例）会返回一个类型为 `struct cudaGraphicsResource` 的 CUDA 图形资源句柄，用于关联底层的 CUDA 设备指针或 CUDA 数组。要在核函数中访问设备端数据，必须将该资源映射至 CUDA 地址空间。资源在保持注册状态期间，可以按需执行任意次数的映射与取消映射操作。对于已映射的资源，核函数可通过 `cudaGraphicsResourceGetMappedPointer()` 获取缓冲区对应的设备内存地址，或通过 `cudaGraphicsSubResourceGetMappedArray()` 获取 CUDA 数组句柄。当 CUDA 不再需要该资源时，即可将其取消注册。

完整流程包含以下核心步骤：

- 向 CUDA 注册图形缓冲区
- 映射该资源
- 获取已映射资源的设备指针或 CUDA 数组
- 在 CUDA 核函数中使用该设备指针或数组
- 取消映射（Unmap）该资源
- 取消注册（Unregister）该资源

请注意，注册资源的开销较高，因此理想情况下每个资源应仅注册一次；不过，对于每一个打算使用该资源的 CUDA 上下文，都必须分别单独注册一次。应用程序可调用 `cudaGraphicsResourceSetMapFlags()` 指定访问提示（例如只写、只读），以便 CUDA 驱动程序据此优化资源管理。此外还需特别注意：当资源处于已映射状态时，若通过 OpenGL、Direct3D 或其他 CUDA 上下文访问该资源，将产生**未定义行为（undefined results）**。

### 4.22.1.1. OpenGL 互操作性

可映射到 CUDA 地址空间的 OpenGL 资源包括 OpenGL 缓冲区对象（buffer object）、纹理对象（texture object）以及渲染缓冲对象（renderbuffer object）。缓冲区对象通过 `cudaGraphicsGLRegisterBuffer()` 注册，在 CUDA 中表现为普通的设备指针；纹理对象或渲染缓冲对象通过 `cudaGraphicsGLRegisterImage()` 注册，在 CUDA 中表现为 CUDA 数组（CUDA array）。

如果纹理对象或渲染缓冲对象在注册时指定了 `cudaGraphicsRegisterFlagsSurfaceLoadStore` 标志，则 CUDA 核函数可对其进行写操作。`cudaGraphicsGLRegisterImage()` 支持所有包含 1、2 或 4 个分量、且内部类型为浮点型（例如 `GL_RGBA_FLOAT32`）、归一化整型（例如 `GL_RGBA8`、`GL_INTENSITY16`）或非归一化整型（例如 `GL_RGBA8UI`）的纹理格式。

**示例：simpleGL 互操作性**

下面的代码示例使用 CUDA 核函数动态修改存储在顶点缓冲对象（VBO）中的二维 `width` × `height` 顶点网格，核心执行步骤如下：

- 向 CUDA 注册 VBO
- 循环：映射 VBO 以供 CUDA 写入
- 循环：运行 CUDA 核函数修改顶点位置
- 循环：取消映射 VBO
- 循环：使用 OpenGL 渲染更新后的结果
- 取消注册并删除 VBO

本节完整示例 `simpleGL` 可在 [NVIDIA/cuda-samples](https://github.com/NVIDIA/cuda-samples) 仓库中获取。

```cpp
__global__ void simple_vbo_kernel(float4 *pos, unsigned int width, unsigned int height, float time)
{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    // calculate uv coordinates
    float u = x / (float)width;
    float v = y / (float)height;
    u = u * 2.0f - 1.0f;
    v = v * 2.0f - 1.0f;

    // calculate simple sine wave pattern
    float freq = 4.0f;
    float w = sinf(u * freq + time) * cosf(v * freq + time) * 0.5f;

    // write output vertex
    pos[y * width + x] = make_float4(u, w, v, 1.0f);
}

int main(int argc, char **argv)
{
    char *ref_file = NULL;

    pArgc = &argc;
    pArgv = argv;

#if defined(__linux__)
    setenv("DISPLAY", ":0", 0);
#endif

    printf("%s starting...\n", sSDKsample);

    if (argc > 1) {
        if (checkCmdLineFlag(argc, (const char **)argv, "file")) {
            // In this mode, we are running non-OpenGL and doing a compare of the VBO was generated correctly
            getCmdLineArgumentString(argc, (const char **)argv, "file", (char **)&ref_file);
        }
    }

    printf("\n");

    // First initialize OpenGL context
    if (false == initGL(&argc, argv)) {
        return false;
    }

    // register callbacks
    glutDisplayFunc(display);
    glutKeyboardFunc(keyboard);
    glutMouseFunc(mouse);
    glutMotionFunc(motion);
    glutCloseFunc(cleanup);

    // Create an empty vertex buffer object (VBO)
    // 1. Register the VBO with CUDA
    createVBO(&vbo, &cuda_vbo_resource, cudaGraphicsMapFlagsWriteDiscard);

    // start rendering mainloop
    //  5. Render the results using OpenGL
    glutMainLoop();

    printf("%s completed, returned %s\n", sSDKsample, (g_TotalErrors == 0) ? "OK" : "ERROR!");
    exit(g_TotalErrors == 0 ? EXIT_SUCCESS : EXIT_FAILURE);
    
}

void createVBO(GLuint *vbo, struct cudaGraphicsResource **vbo_res, unsigned int vbo_res_flags)
{
    assert(vbo);

    // create buffer object
    glGenBuffers(1, vbo);
    glBindBuffer(GL_ARRAY_BUFFER, *vbo);

    // initialize buffer object
    unsigned int size = mesh_width * mesh_height * 4 * sizeof(float);
    glBufferData(GL_ARRAY_BUFFER, size, 0, GL_DYNAMIC_DRAW);

    glBindBuffer(GL_ARRAY_BUFFER, 0);

    // register this buffer object with CUDA
    checkCudaErrors(cudaGraphicsGLRegisterBuffer(vbo_res, *vbo, vbo_res_flags));

    SDK_CHECK_ERROR_GL();
}

void display()
{
    float4 *dptr;
    // 2. Map the VBO for writing from CUDA
    checkCudaErrors(cudaGraphicsMapResources(1, &cuda_vbo_resource, 0));
    size_t num_bytes;
    checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void **)&dptr, &num_bytes, cuda_vbo_resource));

    // 3. Run CUDA kernel to modify the vertex positions
    //call the CUDA kernel
    dim3 block(8, 8, 1);
    dim3 grid(mesh_width / block.x, mesh_height / block.y, 1);
    simple_vbo_kernel<<<grid, block>>>(dptr, mesh_width, mesh_height, g_fAnim);

    //  4. Unmap the VBO    
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_vbo_resource, 0));

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    // set view matrix
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glTranslatef(0.0, 0.0, translate_z);
    glRotatef(rotate_x, 1.0, 0.0, 0.0);
    glRotatef(rotate_y, 0.0, 1.0, 0.0);

    // 5. Render the updated  using OpenGL
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glVertexPointer(4, GL_FLOAT, 0, 0);

    glEnableClientState(GL_VERTEX_ARRAY);
    glColor3f(1.0, 0.0, 0.0);
    glDrawArrays(GL_POINTS, 0, mesh_width * mesh_height);
    glDisableClientState(GL_VERTEX_ARRAY);

    glutSwapBuffers();

    g_fAnim += 0.01f;

}

void deleteVBO(GLuint *vbo, struct cudaGraphicsResource *vbo_res)
{
    // 6. Unregister and delete VBO
    checkCudaErrors(cudaGraphicsUnregisterResource(vbo_res));

    glBindBuffer(1, *vbo);
    glDeleteBuffers(1, vbo);

    *vbo = 0;
}

void cleanup()
{

    if (vbo) {
        deleteVBO(&vbo, cuda_vbo_resource);
    }
}
```

**限制与注意事项**

- 在主机线程调用任何 OpenGL 互操作性 API 时，被共享资源所属的 OpenGL 上下文必须绑定为该主机线程的当前上下文（current context）。
- 一旦 OpenGL 纹理被转换为无绑定纹理（bindless texture，例如通过 `glGetTextureHandle` 或 `glGetImageHandle` API 获取了图像句柄或纹理句柄），便无法再向 CUDA 注册。应用程序必须在请求图像句柄或纹理句柄之前，先将该纹理注册用于 CUDA 互操作。

### 4.22.1.2. Direct3D 互操作性

直接图形互操作方式支持 Direct3D9、Direct3D10 和 Direct3D11，但**不支持 Direct3D12**。本节聚焦于 Direct3D11；关于 Direct3D9 与 Direct3D10 的详情，请参阅《CUDA Programming Guide 12.9》。可映射到 CUDA 地址空间的 Direct3D 资源包括 Direct3D 缓冲区、纹理和表面（surfaces），这些资源均通过 `cudaGraphicsD3D11RegisterResource()` 进行注册。

CUDA 上下文仅能与创建时 `DriverType` 设为 `D3D_DRIVER_TYPE_HARDWARE` 的 Direct3D11 设备进行互操作。

**示例：2D 纹理 Direct3D11 互操作性**

以下代码片段摘自 `NVIDIA/cuda-samples` 中的 `simpleD3D11Texture` 示例。完整示例包含大量 DirectX 11 样板代码，本节聚焦于 CUDA 侧的实现逻辑。

CUDA 核函数 `cuda_kernel_texture_2d` 在闪烁的蓝色背景上绘制移动的红/绿网格图案，其计算依赖于纹理的上一帧像素值。底层数据为按行跨度（`pitch`）排布的二维缓冲区。

```cpp
/*
 * Paint a 2D texture with a moving red/green hatch pattern on a
 * strobing blue background.  Note that this kernel reads to and
 * writes from the texture, hence why this texture was not mapped
 * as WriteDiscard.
 */
__global__ void cuda_kernel_texture_2d(unsigned char *surface, int width,
                                       int height, size_t pitch, float t) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  float *pixel;

  // in the case where, due to quantization into grids, we have
  // more threads than pixels, skip the threads which don't
  // correspond to valid pixels
  if (x >= width || y >= height) return;

  // get a pointer to the pixel at (x,y)
  pixel = (float *)(surface + y * pitch) + 4 * x;

  // populate it
  float value_x = 0.5f + 0.5f * cos(t + 10.0f * ((2.0f * x) / width - 1.0f));
  float value_y = 0.5f + 0.5f * cos(t + 10.0f * ((2.0f * y) / height - 1.0f));
  pixel[0] = 0.5 * pixel[0] + 0.5 * pow(value_x, 3.0f);  // red
  pixel[1] = 0.5 * pixel[1] + 0.5 * pow(value_y, 3.0f);  // green
  pixel[2] = 0.5f + 0.5f * cos(t);                       // blue
  pixel[3] = 1;                                          // alpha
}

extern "C" void cuda_texture_2d(void *surface, int width, int height,
                                size_t pitch, float t) {
  cudaError_t error = cudaSuccess;

  dim3 Db = dim3(16, 16);  // block dimensions are fixed to be 256 threads
  dim3 Dg = dim3((width + Db.x - 1) / Db.x, (height + Db.y - 1) / Db.y);

  cuda_kernel_texture_2d<<<Dg, Db>>>((unsigned char *)surface, width, height,
                                     pitch, t);

  error = cudaGetLastError();

  if (error != cudaSuccess) {
    printf("cuda_kernel_texture_2d() failed to launch error = %d\n", error);
  }
}
```

为将关联的指针与数据缓冲区统一管理，示例定义了如下结构体：

```cpp
// Data structure for 2D texture shared between DX11 and CUDA
struct {
  ID3D11Texture2D *pTexture;
  ID3D11ShaderResourceView *pSRView;
  cudaGraphicsResource *cudaResource;
  void *cudaLinearMemory;
  size_t pitch;
  int width;
  int height;
  int offsetInShader;
} g_texture_2d;
```

在完成 Direct3D 设备与纹理初始化后，一次性向 CUDA 注册资源。为匹配 Direct3D 像素格式，代码分配了具有相同宽度、高度以及对齐行跨度（pitch）的 CUDA 线性内存缓冲区：

```cpp
    // register the Direct3D resources that are used in the CUDA kernel
    // we'll read to and write from g_texture_2d, so don't set any special map flags for it
    cudaGraphicsD3D11RegisterResource(&g_texture_2d.cudaResource,
                                      g_texture_2d.pTexture,
                                      cudaGraphicsRegisterFlagsNone);
    getLastCudaError("cudaGraphicsD3D11RegisterResource (g_texture_2d) failed");
    // CUDA cannot write into the texture directly : the texture is seen as a
    // cudaArray and can only be mapped as a texture
    // Create a buffer so that CUDA can write into it
    // the pixel fmt is DXGI_FORMAT_R32G32B32A32_FLOAT
    cudaMallocPitch(&g_texture_2d.cudaLinearMemory, &g_texture_2d.pitch,
                    g_texture_2d.width * sizeof(float) * 4,
                    g_texture_2d.height);
    getLastCudaError("cudaMallocPitch (g_texture_2d) failed");
    cudaMemset(g_texture_2d.cudaLinearMemory, 1,
               g_texture_2d.pitch * g_texture_2d.height);
```

在渲染循环中，先映射资源，启动 CUDA 核函数更新纹理数据（随后由 `RunKernels()` 将结果写入已映射的 CUDA 数组），再取消映射资源。完成该步骤后，Direct3D 设备即可将更新后的纹理绘制到屏幕上：

```cpp
    cudaStream_t stream = 0;
    const int nbResources = 3;
    cudaGraphicsResource *ppResources[nbResources] = {
        g_texture_2d.cudaResource, g_texture_3d.cudaResource,
        g_texture_cube.cudaResource,
    };
    cudaGraphicsMapResources(nbResources, ppResources, stream);
    getLastCudaError("cudaGraphicsMapResources(3) failed");

    // run kernels which will populate the contents of those textures
    RunKernels();

    // unmap the resources
    cudaGraphicsUnmapResources(nbResources, ppResources, stream);
    getLastCudaError("cudaGraphicsUnmapResources(3) failed");
```

最后，当 CUDA 不再需要这些资源时，取消资源注册并释放设备端线性内存：

```cpp
  // unregister the Cuda resources
  cudaGraphicsUnregisterResource(g_texture_2d.cudaResource);
  getLastCudaError("cudaGraphicsUnregisterResource (g_texture_2d) failed");
  cudaFree(g_texture_2d.cudaLinearMemory);
  getLastCudaError("cudaFree (g_texture_2d) failed");
```

### 4.22.1.3. 可扩展链路接口（SLI）配置下的互操作性

在多 GPU 系统中，所有支持 CUDA 的 GPU 通常会作为相互独立的设备暴露给 CUDA 驱动与运行时。但当系统处于 **SLI（Scalable Link Interface）** 模式时，情况有所不同。SLI 是一种通过硬件配置的多 GPU 方案，可将渲染工作负载切分到多块 GPU 上以提升渲染性能。由驱动自动假设并接管的**隐式 SLI（Implicit SLI）模式已不再受支持**，但**显式 SLI（Explicit SLI）**仍受支持。显式 SLI 意味着应用程序显式感知并通过图形 API（如 Vulkan、DirectX、OpenGL）管理 SLI 组内所有设备的 SLI 状态。

系统处于 SLI 模式时，需要遵循以下特殊注意事项：

- 在单块 GPU 的某个 CUDA 设备上执行内存分配时，也会在属于同一 Direct3D 或 OpenGL SLI 配置的其他 GPU 上消耗显存。因此，内存分配可能会比预期更早出现显存不足而失败。
- 应用程序应当为 SLI 配置中的每一块 GPU 分别创建一个 CUDA 上下文。尽管这并非强制要求，但可以避免不必要的跨设备数据传输。应用程序可调用 Direct3D 的 `cudaD3D[9|10|11]GetDevices()` 或 OpenGL 的 `cudaGLGetDevices()` 系列函数，查询当前帧和下一帧正在执行渲染任务的 CUDA 设备句柄。获得该信息后，应用程序通常会将 `deviceList` 参数设为 `cudaD3D[9|10|11]DeviceListCurrentFrame` 或 `cudaGLDeviceListCurrentFrame`，选择对应的 CUDA 设备，并将 Direct3D 或 OpenGL 资源映射到该返回的 CUDA 设备上。
- 通过 `cudaGraphicsD3D[9|10|11]RegisterResource` 和 `cudaGraphicsGLRegister[Buffer|Image]` 返回的资源句柄**只能在执行注册操作的同一设备上使用**。因此，在 SLI 配置下，如果不同帧的数据是在不同 CUDA 设备上计算的，则必须在每个 CUDA 设备上分别独立注册这些资源。

## 4.22.2. 外部资源互操作性（External Resource Interoperability）

外部资源互操作性允许 CUDA 导入由其他 API 显式导出的特定资源。这些对象通常通过操作系统原生句柄（例如 Linux 上的文件描述符 file descriptor，或 Windows 上的 NT 句柄）导出，从而在其他 API 与 CUDA 之间高效共享资源，无需在两者之间进行数据拷贝或重复分配。该机制支持 Direct3D [11–12]、Vulkan 以及 NVIDIA 软件通信接口（NVSCI）互操作性。支持导入的资源分为以下两类：

- **内存对象（Memory objects）**：通过 `cudaImportExternalMemory()` 导入到 CUDA 中。已导入的内存对象随后可通过 `cudaExternalMemoryGetMappedBuffer()` 映射为设备指针，或通过 `cudaExternalMemoryGetMappedMipmappedArray()` 映射为 CUDA Mipmap 数组（mipmapped array），从而在核函数中直接访问。依据内存对象的类型，单个内存对象上可能允许建立多个映射。所建立的映射参数必须与导出方 API 的映射设置完全一致，任何不匹配的映射都将导致未定义行为。已导入的内存对象必须使用 `cudaDestroyExternalMemory()` 释放；但释放内存对象**不会自动释放**其上建立的任何映射。因此，映射到该对象的每个设备指针都必须显式调用 `cudaFree()` 释放，每个 CUDA Mipmap 数组都必须显式调用 `cudaFreeMipmappedArray()` 释放。在内存对象被销毁后继续访问其映射是非法行为。
- **同步对象（Synchronization objects）**：通过 `cudaImportExternalSemaphore()` 导入到 CUDA 中。已导入的同步对象随后可通过 `cudaSignalExternalSemaphoresAsync()` 执行触发（signal），并通过 `cudaWaitExternalSemaphoresAsync()` 执行等待（wait）。**在对应的触发操作发出之前就发出等待操作是非法行为。** 此外，根据所导入同步对象的具体类型，其在触发和等待操作上可能存在额外约束，详见下文各小节说明。已导入的信号量对象必须通过 `cudaDestroyExternalSemaphore()` 释放；在销毁信号量对象之前，所有尚未完成的触发与等待操作都必须已经执行完毕。

### 4.22.2.1. Vulkan 互操作性

在同一硬件上耦合执行 Vulkan 图形与 CUDA 计算工作负载，能够最大化 GPU 利用率并消除不必要的数据拷贝。注意，本节并非 Vulkan 编程指南，仅聚焦于其与 CUDA 的互操作；如需学习 Vulkan 本身，请参阅 [Vulkan 官方教程](https://www.vulkan.org/learn#vulkan-tutorials)。

实现 Vulkan–CUDA 互操作的主要步骤如下：

- 初始化 Vulkan，创建并导出外部缓冲区和/或同步对象；
- 通过比对设备 UUID，将当前 CUDA 设备设置为 Vulkan 运行所在的同一块 GPU；
- 获取内存和/或同步对象的操作系统句柄；
- 使用这些句柄在 CUDA 中导入内存和/或同步对象；
- 在已导入的内存对象上映射设备指针或 Mipmap 数组；
- 通过对同步对象执行触发（signal）与等待（wait）来定义执行顺序，在 CUDA 与 Vulkan 之间交替访问已导入的内存对象。

本节借助 `NVIDIA/cuda-samples` 中的 *simpleVulkan* 示例逐步解析上述流程，重点聚焦于 CUDA 互操作相关代码；部分变体用法则通过独立代码片段加以说明。

<div class="callout" markdown="1">

**注意**：本节引用的代码示例采用直接内存分配与资源创建方式。出于多方面原因（包括单个设备可创建内存分配实例数量的上限限制），直接分配并非现代生产环境的最佳实践；但为了透彻理解互操作机制，掌握底层 Vulkan 代码与特定标志位至关重要。如需参考采用 VulkanMemoryAllocator（VMA）的现代最佳实践示例，请查阅 NVProSamples 仓库中的 *sample_cuda_interop*。

</div>

整个示例使用如下类数据结构来管理共享资源与同步对象：

```cpp
class VulkanCudaSineWave : public VulkanBaseApp {
  typedef struct UniformBufferObject_st {
    mat4x4 modelViewProj;
  } UniformBufferObject;

  VkBuffer m_heightBuffer, m_xyBuffer, m_indexBuffer;
  VkDeviceMemory m_heightMemory, m_xyMemory, m_indexMemory;
  UniformBufferObject m_ubo;
  VkSemaphore m_vkWaitSemaphore, m_vkSignalSemaphore;
  SineWaveSimulation m_sim;
  cudaStream_t m_stream;
  cudaExternalSemaphore_t m_cudaWaitSemaphore, m_cudaSignalSemaphore, m_cudaTimelineSemaphore;
  cudaExternalMemory_t m_cudaVertMem;
  float *m_cudaHeightMap;
  // ...
```

#### 4.22.2.1.1. 配置 Vulkan 设备

为了导出内存对象，必须在创建 Vulkan 实例（instance）时启用 `VK_KHR_external_memory_capabilities` 扩展，并在创建逻辑设备（device）时启用 `VK_KHR_external_memory` 扩展。同时还需启用平台相关的句柄类型扩展：Windows 平台为 `VK_KHR_external_memory_win32`，类 UNIX 平台为 `VK_KHR_external_memory_fd`。

类似地，为了导出同步对象，需要启用 `VK_KHR_external_semaphore_capabilities`（实例级，见下方 `getRequiredExtensions()`）和 `VK_KHR_external_semaphore`（设备级，见下方 `getRequiredDeviceExtensions()`；注：原文文字描述中实例级与设备级位置有笔误，请以规范及下方官方代码为准），以及对应平台的句柄扩展：Windows 平台为 `VK_KHR_external_semaphore_win32`，类 UNIX 平台为 `VK_KHR_external_semaphore_fd`。

在 *simpleVulkan* 示例中，通过以下枚举名称启用这些扩展（同时启用了时间线信号量扩展 `VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME`）：

```cpp
  std::vector<const char *> getRequiredExtensions() const {
    std::vector<const char *> extensions;
    extensions.push_back(VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME);
    extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME);
    return extensions;
  }

  std::vector<const char *> getRequiredDeviceExtensions() const {
    std::vector<const char *> extensions;
    extensions.push_back(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME);
    extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME);
    extensions.push_back(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
#ifdef _WIN64
    extensions.push_back(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
#else
    extensions.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
#endif /* _WIN64 */
    return extensions;
  }
```

随后需将这些扩展列表填入 Vulkan 实例与逻辑设备的创建信息结构体中，完整细节请参阅 *simpleVulkan* 示例源码。

#### 4.22.2.1.2. 基于匹配设备 UUID 初始化 CUDA

当导入由 Vulkan 导出的内存与同步对象时，必须在创建它们的同一物理设备上执行导入和映射。要确定与创建对象的 Vulkan 物理设备相对应的 CUDA 设备，可将 CUDA 设备的 UUID 与 Vulkan 物理设备的 UUID 进行比对，如下方 *simpleVulkan* 示例代码所示；其中 `vkDeviceUUID` 源自 Vulkan API 结构体成员 `VkPhysicalDeviceIDProperties.deviceUUID`，用于唯一标识当前 Vulkan 实例所选用的物理设备。

```cpp
// from the CUDA example `simpleVulkan`
int SineWaveSimulation::initCuda(uint8_t *vkDeviceUUID, size_t UUID_SIZE) {
  int current_device = 0;
  int device_count = 0;
  int devices_prohibited = 0;

  cudaDeviceProp deviceProp;
  checkCudaErrors(cudaGetDeviceCount(&device_count));

  if (device_count == 0) {
    fprintf(stderr, "CUDA error: no devices supporting CUDA.\n");
    exit(EXIT_FAILURE);
  }

  // Find the GPU which is selected by Vulkan
  while (current_device < device_count) {
    cudaGetDeviceProperties(&deviceProp, current_device);

    if ((deviceProp.computeMode != cudaComputeModeProhibited)) {
      // Compare the cuda device UUID with vulkan UUID
      int ret = memcmp((void *)&deviceProp.uuid, vkDeviceUUID, UUID_SIZE);
      if (ret == 0) {
        checkCudaErrors(cudaSetDevice(current_device));
        checkCudaErrors(cudaGetDeviceProperties(&deviceProp, current_device));
        printf("GPU Device %d: \"%s\" with compute capability %d.%d\n\n",
               current_device, deviceProp.name, deviceProp.major,
               deviceProp.minor);

        return current_device;
      }

    } else {
      devices_prohibited++;
    }

    current_device++;
  }

  if (devices_prohibited == device_count) {
    fprintf(stderr,
            "CUDA error:"
            " No Vulkan-CUDA Interop capable GPU found.\n");
    exit(EXIT_FAILURE);
  }

  return -1;
}
```

请注意，该 Vulkan 物理设备**不得属于包含多个 Vulkan 物理设备的设备组（device group）**。也就是说，由 `vkEnumeratePhysicalDeviceGroups` 返回的、包含该 Vulkan 物理设备的设备组中，物理设备数量必须为 `1`。

#### 4.22.2.1.3. 导出 Vulkan 内存对象

要导出 Vulkan 内存对象，创建缓冲区与分配设备内存时必须附带相应的导出标志。注意，句柄类型的枚举值与操作系统平台相关。

```cpp
void VulkanBaseApp::createExternalBuffer(
    VkDeviceSize size, VkBufferUsageFlags usage,
    VkMemoryPropertyFlags properties,
    VkExternalMemoryHandleTypeFlagsKHR extMemHandleType, VkBuffer &buffer,
    VkDeviceMemory &bufferMemory) {
  VkBufferCreateInfo bufferInfo = {};
  bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.size = size;
  bufferInfo.usage = usage;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VkExternalMemoryBufferCreateInfo externalMemoryBufferInfo = {};
  externalMemoryBufferInfo.sType =
      VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
  externalMemoryBufferInfo.handleTypes = extMemHandleType;
  bufferInfo.pNext = &externalMemoryBufferInfo;

  if (vkCreateBuffer(m_device, &bufferInfo, nullptr, &buffer) != VK_SUCCESS) {
    throw std::runtime_error("failed to create buffer!");
  }

  VkMemoryRequirements memRequirements;
  vkGetBufferMemoryRequirements(m_device, buffer, &memRequirements);

#ifdef _WIN64
  WindowsSecurityAttributes winSecurityAttributes;

  VkExportMemoryWin32HandleInfoKHR vulkanExportMemoryWin32HandleInfoKHR = {};
  vulkanExportMemoryWin32HandleInfoKHR.sType =
      VK_STRUCTURE_TYPE_EXPORT_MEMORY_WIN32_HANDLE_INFO_KHR;
  vulkanExportMemoryWin32HandleInfoKHR.pNext = NULL;
  vulkanExportMemoryWin32HandleInfoKHR.pAttributes = &winSecurityAttributes;
  vulkanExportMemoryWin32HandleInfoKHR.dwAccess =
      DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE;
  vulkanExportMemoryWin32HandleInfoKHR.name = (LPCWSTR)NULL;
#endif /* _WIN64 */
  VkExportMemoryAllocateInfoKHR vulkanExportMemoryAllocateInfoKHR = {};
  vulkanExportMemoryAllocateInfoKHR.sType =
      VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO_KHR;
#ifdef _WIN64
  vulkanExportMemoryAllocateInfoKHR.pNext =
      extMemHandleType & VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT_KHR
          ? &vulkanExportMemoryWin32HandleInfoKHR
          : NULL;
  vulkanExportMemoryAllocateInfoKHR.handleTypes = extMemHandleType;
#else
  vulkanExportMemoryAllocateInfoKHR.pNext = NULL;
  vulkanExportMemoryAllocateInfoKHR.handleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif /* _WIN64 */
  VkMemoryAllocateInfo allocInfo = {};
  allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocInfo.pNext = &vulkanExportMemoryAllocateInfoKHR;
  allocInfo.allocationSize = memRequirements.size;
  allocInfo.memoryTypeIndex = findMemoryType(
      m_physicalDevice, memRequirements.memoryTypeBits, properties);

  if (vkAllocateMemory(m_device, &allocInfo, nullptr, &bufferMemory) !=
      VK_SUCCESS) {
    throw std::runtime_error("failed to allocate external buffer memory!");
  }

  vkBindBufferMemory(m_device, buffer, bufferMemory, 0);
}
```

#### 4.22.2.1.4. 导出 Vulkan 同步对象

在 GPU 上执行的 Vulkan API 调用是异步的。为界定执行顺序，Vulkan 提供了可与 CUDA 共享的信号量（semaphores）和栅栏（fences）。与内存对象类似，Vulkan 可根据信号量类型附带对应的导出标志来创建并导出信号量。信号量分为**二值信号量（binary semaphore）**和**时间线信号量（timeline semaphore）**两种：二值信号量仅具备 1 位状态计数器（已触发或未触发）；时间线信号量则具备 64 位单调递增计数器，允许使用同一个信号量对象表达多阶段执行顺序。*simpleVulkan* 示例同时包含了时间线信号量与二值信号量两条代码路径：

```cpp
void VulkanBaseApp::createExternalSemaphore(
    VkSemaphore &semaphore, VkExternalSemaphoreHandleTypeFlagBits handleType) {
  VkSemaphoreCreateInfo semaphoreInfo = {};
  semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  VkExportSemaphoreCreateInfoKHR exportSemaphoreCreateInfo = {};
  exportSemaphoreCreateInfo.sType =
      VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO_KHR;

#ifdef _VK_TIMELINE_SEMAPHORE
  VkSemaphoreTypeCreateInfo timelineCreateInfo;
  timelineCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
  timelineCreateInfo.pNext = NULL;
  timelineCreateInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  timelineCreateInfo.initialValue = 0;
  exportSemaphoreCreateInfo.pNext = &timelineCreateInfo;
#else
  exportSemaphoreCreateInfo.pNext = NULL;
#endif /* _VK_TIMELINE_SEMAPHORE */
  exportSemaphoreCreateInfo.handleTypes = handleType;
  semaphoreInfo.pNext = &exportSemaphoreCreateInfo;

  if (vkCreateSemaphore(m_device, &semaphoreInfo, nullptr, &semaphore) !=
      VK_SUCCESS) {
    throw std::runtime_error(
        "failed to create synchronization objects for a CUDA-Vulkan!");
  }
}
```

#### 4.22.2.1.5. 导入内存对象

由 Vulkan 导出的专用（dedicated）与非专用（non-dedicated）内存对象均可导入到 CUDA 中。当导入 Vulkan 专用内存对象时，**必须设置 `cudaExternalMemoryDedicated` 标志**。

在 Windows 平台上，使用 `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT` 导出的 Vulkan 内存对象可通过与其关联的 NT 句柄导入 CUDA（如下所示）。请注意，**CUDA 不会接管该 NT 句柄的所有权**，应用程序有责任在不再需要时关闭该句柄。由于 NT 句柄持有对底层资源的引用计数，因此必须显式释放该句柄，底层显存才能被真正回收。

在 Linux 平台上，使用 `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` 导出的 Vulkan 内存对象可通过与其关联的文件描述符导入 CUDA（如下所示）。请注意，**一旦成功导入，CUDA 即接管该文件描述符的所有权**；在成功导入后继续使用（或重复关闭）该文件描述符将导致未定义行为。

```cpp
  // from the CUDA example `simpleVulkan`
  void importCudaExternalMemory(void **cudaPtr, cudaExternalMemory_t &cudaMem,
                                VkDeviceMemory &vkMem, VkDeviceSize size,
                                VkExternalMemoryHandleTypeFlagBits handleType) {
    cudaExternalMemoryHandleDesc externalMemoryHandleDesc = {};

    if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT) {
      externalMemoryHandleDesc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    } else if (handleType &
               VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT) {
      externalMemoryHandleDesc.type =
          cudaExternalMemoryHandleTypeOpaqueWin32Kmt;
    } else if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) {
      externalMemoryHandleDesc.type = cudaExternalMemoryHandleTypeOpaqueFd;
    } else {
      throw std::runtime_error("Unknown handle type requested!");
    }

    externalMemoryHandleDesc.size = size;

#ifdef _WIN64
    externalMemoryHandleDesc.handle.win32.handle =
        (HANDLE)getMemHandle(vkMem, handleType);
#else
    externalMemoryHandleDesc.handle.fd =
        (int)(uintptr_t)getMemHandle(vkMem, handleType);
#endif

    checkCudaErrors(
        cudaImportExternalMemory(&cudaMem, &externalMemoryHandleDesc));
```

使用 `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT` 导出的 Vulkan 内存对象，如果存在对应的命名句柄（named handle），也可以如下方独立代码片段所示通过名称导入：

```cpp
cudaExternalMemory_t importVulkanMemoryObjectFromNamedNTHandle(LPCWSTR name, unsigned long long size, bool isDedicated) {
   cudaExternalMemory_t extMem = NULL;
   cudaExternalMemoryHandleDesc desc = {};

   memset(&desc, 0, sizeof(desc));

   desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
   desc.handle.win32.name = (void *)name;
   desc.size = size;
   if (isDedicated) {
       desc.flags |= cudaExternalMemoryDedicated;
   }

   cudaImportExternalMemory(&extMem, &desc);

   return extMem;
}
```

#### 4.22.2.1.6. 将缓冲区映射到已导入的内存对象

导入内存对象之后，必须先执行映射才能在核函数中使用。如下所示可将设备指针映射到已导入的内存对象上。映射时的偏移量（`offset`）与大小（`size`）必须与调用对应 Vulkan API 创建绑定时指定的参数完全匹配。所有映射得到的设备指针最终都必须调用 `cudaFree()` 释放。

```cpp
    // from the CUDA example `simpleVulkan`, continuation of function `importCudaExternalMemory`
    cudaExternalMemoryBufferDesc externalMemBufferDesc = {};
    externalMemBufferDesc.offset = 0;
    externalMemBufferDesc.size = size;
    externalMemBufferDesc.flags = 0;

    checkCudaErrors(cudaExternalMemoryGetMappedBuffer(cudaPtr, cudaMem,
                                                      &externalMemBufferDesc));
  }
```

#### 4.22.2.1.7. 将 Mipmap 数组映射到已导入的内存对象

如下所示可将 CUDA Mipmap 数组映射到已导入的内存对象上。映射时的偏移量、维度、像素格式以及 Mip 层级数都必须与在 Vulkan API 中创建图像并绑定内存时的设置完全一致。此外，如果该 Mipmap 数组在 Vulkan 中可绑定为颜色渲染目标（color target），则必须设置 `cudaArrayColorAttachment` 标志。所有映射得到的 Mipmap 数组最终都必须通过 `cudaFreeMipmappedArray()` 释放。下方独立代码片段演示了在将 Mipmap 数组映射到外部内存对象时，如何把 Vulkan 图像参数转换为对应的 CUDA 参数：

```cpp
cudaMipmappedArray_t mapMipmappedArrayOntoExternalMemory(cudaExternalMemory_t extMem, unsigned long long offset, cudaChannelFormatDesc *formatDesc, cudaExtent *extent, unsigned int flags, unsigned int numLevels) {
    cudaMipmappedArray_t mipmap = NULL;
    cudaExternalMemoryMipmappedArrayDesc desc = {};

    memset(&desc, 0, sizeof(desc));

    desc.offset = offset;
    desc.formatDesc = *formatDesc;
    desc.extent = *extent;
    desc.flags = flags;
    desc.numLevels = numLevels;

    // Note: 'mipmap' must eventually be freed using cudaFreeMipmappedArray()
    cudaExternalMemoryGetMappedMipmappedArray(&mipmap, extMem, &desc);

    return mipmap;
}
//end mapMipmappedArrayOntoExternalMemory

//begin getCudaChannelFormatDescForVulkanFormat
cudaChannelFormatDesc getCudaChannelFormatDescForVulkanFormat(VkFormat format)
{
    cudaChannelFormatDesc d;

    memset(&d, 0, sizeof(d));
 
    switch (format) {
       case VK_FORMAT_R8_UINT:             d.x = 8;  d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindUnsigned; break;
       case VK_FORMAT_R8_SINT:             d.x = 8;  d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindSigned;   break;
       case VK_FORMAT_R8G8_UINT:           d.x = 8;  d.y = 8;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindUnsigned; break;
       case VK_FORMAT_R8G8_SINT:           d.x = 8;  d.y = 8;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindSigned;   break;
       case VK_FORMAT_R8G8B8A8_UINT:       d.x = 8;  d.y = 8;  d.z = 8;  d.w = 8;  d.f = cudaChannelFormatKindUnsigned; break;
       case VK_FORMAT_R8G8B8A8_SINT:       d.x = 8;  d.y = 8;  d.z = 8;  d.w = 8;  d.f = cudaChannelFormatKindSigned;   break;
       case VK_FORMAT_R16_UINT:            d.x = 16; d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindUnsigned; break;
       case VK_FORMAT_R16_SINT:            d.x = 16; d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindSigned;   break;
       case VK_FORMAT_R16G16_UINT:         d.x = 16; d.y = 16; d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindUnsigned; break;
       case VK_FORMAT_R16G16_SINT:         d.x = 16; d.y = 16; d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindSigned;   break;
       case VK_FORMAT_R16G16B16A16_UINT:   d.x = 16; d.y = 16; d.z = 16; d.w = 16; d.f = cudaChannelFormatKindUnsigned; break;
       case VK_FORMAT_R16G16B16A16_SINT:   d.x = 16; d.y = 16; d.z = 16; d.w = 16; d.f = cudaChannelFormatKindSigned;   break;
       case VK_FORMAT_R32_UINT:            d.x = 32; d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindUnsigned; break;
       case VK_FORMAT_R32_SINT:            d.x = 32; d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindSigned;   break;
       case VK_FORMAT_R32_SFLOAT:          d.x = 32; d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindFloat;    break;
       case VK_FORMAT_R32G32_UINT:         d.x = 32; d.y = 32; d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindUnsigned; break;
       case VK_FORMAT_R32G32_SINT:         d.x = 32; d.y = 32; d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindSigned;   break;
       case VK_FORMAT_R32G32_SFLOAT:       d.x = 32; d.y = 32; d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindFloat;    break;
       case VK_FORMAT_R32G32B32A32_UINT:   d.x = 32; d.y = 32; d.z = 32; d.w = 32; d.f = cudaChannelFormatKindUnsigned; break;
       case VK_FORMAT_R32G32B32A32_SINT:   d.x = 32; d.y = 32; d.z = 32; d.w = 32; d.f = cudaChannelFormatKindSigned;   break;
       case VK_FORMAT_R32G32B32A32_SFLOAT: d.x = 32; d.y = 32; d.z = 32; d.w = 32; d.f = cudaChannelFormatKindFloat;    break;
       default: assert(0);
    }
    return d;
}
//end getCudaChannelFormatDescForVulkanFormat

//begin getCudaExtentForVulkanExtent
cudaExtent getCudaExtentForVulkanExtent(VkExtent3D vkExt, uint32_t arrayLayers, VkImageViewType vkImageViewType) {
    cudaExtent e = { 0, 0, 0 };

    switch (vkImageViewType) {
        case VK_IMAGE_VIEW_TYPE_1D:         e.width = vkExt.width; e.height = 0;            e.depth = 0;           break;
        case VK_IMAGE_VIEW_TYPE_2D:         e.width = vkExt.width; e.height = vkExt.height; e.depth = 0;           break;
        case VK_IMAGE_VIEW_TYPE_3D:         e.width = vkExt.width; e.height = vkExt.height; e.depth = vkExt.depth; break;
        case VK_IMAGE_VIEW_TYPE_CUBE:       e.width = vkExt.width; e.height = vkExt.height; e.depth = arrayLayers; break;
        case VK_IMAGE_VIEW_TYPE_1D_ARRAY:   e.width = vkExt.width; e.height = 0;            e.depth = arrayLayers; break;
        case VK_IMAGE_VIEW_TYPE_2D_ARRAY:   e.width = vkExt.width; e.height = vkExt.height; e.depth = arrayLayers; break;
        case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: e.width = vkExt.width; e.height = vkExt.height; e.depth = arrayLayers; break;
        default: assert(0);
    }

    return e;
}
//end getCudaExtentForVulkanExtent

//begin getCudaMipmappedArrayFlagsForVulkanImage
unsigned int getCudaMipmappedArrayFlagsForVulkanImage(VkImageViewType vkImageViewType,
                                                      VkImageUsageFlags vkImageUsageFlags,
                                                      bool allowSurfaceLoadStore) {
    unsigned int flags = 0;

    switch (vkImageViewType) {
        case VK_IMAGE_VIEW_TYPE_CUBE:       flags |= cudaArrayCubemap;                    break;
        case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: flags |= cudaArrayCubemap | cudaArrayLayered; break;
        case VK_IMAGE_VIEW_TYPE_1D_ARRAY:   flags |= cudaArrayLayered;                    break;
        case VK_IMAGE_VIEW_TYPE_2D_ARRAY:   flags |= cudaArrayLayered;                    break;
        default: break;
    }
    if (vkImageUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) {
        flags |= cudaArrayColorAttachment;
    }

    if (allowSurfaceLoadStore) {
        flags |= cudaArraySurfaceLoadStore;
    }
    
    return flags;
}
```

#### 4.22.2.1.8. 导入同步对象

使用 `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT` 导出的 Vulkan 信号量对象可通过其关联的文件描述符导入到 CUDA 中（如下所示）。请注意，**一旦导入成功，CUDA 即接管该文件描述符的所有权**；在成功导入后继续使用该文件描述符将导致未定义行为。

而使用 `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT` 导出的 Vulkan 信号量对象可通过其关联的 NT 句柄导入到 CUDA 中（如下所示）。请注意，**CUDA 不接管该 NT 句柄的所有权**，应用程序有责任在不再需要时显式关闭它。因为 NT 句柄持有对底层资源的引用，所以必须先显式释放该句柄，底层信号量才能被释放。

此外，使用 `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT` 导出的 Vulkan 信号量对象可通过其关联的全局共享 D3DKMT 句柄导入到 CUDA 中（如下所示）。由于全局共享 D3DKMT 句柄**不持有**对底层信号量的引用计数，因此当对该资源的所有其他引用均被销毁时，底层对象即会自动销毁。

```cpp
  void importCudaExternalSemaphore(
      cudaExternalSemaphore_t &cudaSem, VkSemaphore &vkSem,
      VkExternalSemaphoreHandleTypeFlagBits handleType) {
    cudaExternalSemaphoreHandleDesc externalSemaphoreHandleDesc = {};

#ifdef _VK_TIMELINE_SEMAPHORE
    if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT) {
      externalSemaphoreHandleDesc.type =
          cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
    } else if (handleType &
               VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT) {
      externalSemaphoreHandleDesc.type =
          cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
    } else if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) {
      externalSemaphoreHandleDesc.type =
          cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
    }
#else
    if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT) {
      externalSemaphoreHandleDesc.type =
          cudaExternalSemaphoreHandleTypeOpaqueWin32;
    } else if (handleType &
               VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT) {
      externalSemaphoreHandleDesc.type =
          cudaExternalSemaphoreHandleTypeOpaqueWin32Kmt;
    } else if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) {
      externalSemaphoreHandleDesc.type =
          cudaExternalSemaphoreHandleTypeOpaqueFd;
    }
#endif /* _VK_TIMELINE_SEMAPHORE */
    else {
      throw std::runtime_error("Unknown handle type requested!");
    }

#ifdef _WIN64
    externalSemaphoreHandleDesc.handle.win32.handle =
        (HANDLE)getSemaphoreHandle(vkSem, handleType);
#else
    externalSemaphoreHandleDesc.handle.fd =
        (int)(uintptr_t)getSemaphoreHandle(vkSem, handleType);
#endif

    externalSemaphoreHandleDesc.flags = 0;

    checkCudaErrors(
        cudaImportExternalSemaphore(&cudaSem, &externalSemaphoreHandleDesc));
  }
```

#### 4.22.2.1.9. 对已导入同步对象执行触发与等待

如下所示可对已导入的 Vulkan 信号量执行触发（signal）与等待（wait）操作。触发信号量会将其置为已触发（signaled）状态；对于时间线信号量，则会将其计数器设为触发调用中指定的值。等待该次触发的对应等待操作**必须在 Vulkan 侧发出**。此外，对于二值信号量，等待该次触发的等待操作必须在本次触发操作发出之后才能发出。

等待信号量会一直阻塞对应流，直至信号量进入已触发状态或达到指定的等待值。已被触发的二值信号量在完成等待后会重置回未触发（unsignaled）状态。该次等待所对应的触发操作**必须在 Vulkan 侧发出**。此外，对于二值信号量，该触发操作必须在本次等待操作发出之前就已经发出。

在下方摘自 *simpleVulkan* 示例的代码中，模拟步进（即 CUDA 核函数）仅在 Vulkan 完成渲染并触发围绕顶点缓冲区的信号量后才会执行；在模拟步进结束后，CUDA 触发另一个信号量（或者在使用时间线信号量时递增同一个信号量的计数值），从而使正在等待该信号量的 Vulkan 管线能够继续使用更新后的顶点缓冲区执行渲染。

```cpp
#ifdef _VK_TIMELINE_SEMAPHORE
    static uint64_t waitValue = 1;
    static uint64_t signalValue = 2;

    cudaExternalSemaphoreWaitParams waitParams = {};
    waitParams.flags = 0;
    waitParams.params.fence.value = waitValue;

    cudaExternalSemaphoreSignalParams signalParams = {};
    signalParams.flags = 0;
    signalParams.params.fence.value = signalValue;
    // Wait for vulkan to complete it's work
    checkCudaErrors(cudaWaitExternalSemaphoresAsync(&m_cudaTimelineSemaphore,
                                                    &waitParams, 1, m_stream));
    // Now step the simulation, call CUDA kernel
    m_sim.stepSimulation(time, m_stream);
    // Signal vulkan to continue with the updated buffers
    checkCudaErrors(cudaSignalExternalSemaphoresAsync(
        &m_cudaTimelineSemaphore, &signalParams, 1, m_stream));

    waitValue += 2;
    signalValue += 2;
#else
    cudaExternalSemaphoreWaitParams waitParams = {};
    waitParams.flags = 0;
    waitParams.params.fence.value = 0;

    cudaExternalSemaphoreSignalParams signalParams = {};
    signalParams.flags = 0;
    signalParams.params.fence.value = 0;

    // Wait for vulkan to complete it's work
    checkCudaErrors(cudaWaitExternalSemaphoresAsync(&m_cudaWaitSemaphore,
                                                    &waitParams, 1, m_stream));
    // Now step the simulation, call CUDA kernel
    m_sim.stepSimulation(time, m_stream);
    // Signal vulkan to continue with the updated buffers
    checkCudaErrors(cudaSignalExternalSemaphoresAsync(
        &m_cudaSignalSemaphore, &signalParams, 1, m_stream));
#endif /* _VK_TIMELINE_SEMAPHORE */
```

#### 4.22.2.1.10. 经由 Vulkan 的 OpenGL 互操作性

如第 4.22.1.1 节所述，传统的 OpenGL–CUDA 互操作是通过 CUDA 直接消费 OpenGL 创建的资源句柄实现的。然而，由于 OpenGL 本身同样可以消费由 Vulkan 创建的内存与同步对象，因此存在另一种实现 OpenGL–CUDA 互操作的路径：由 Vulkan 导出内存对象和同步对象，再将其同时导入到 OpenGL 和 CUDA 中，进而借助它们协调 OpenGL 与 CUDA 之间的内存访问。关于如何在 OpenGL 中导入 Vulkan 导出的内存与同步对象，请参阅以下 OpenGL 扩展规范：

- `GL_EXT_memory_object`
- `GL_EXT_memory_object_fd`
- `GL_EXT_memory_object_win32`
- `GL_EXT_semaphore`
- `GL_EXT_semaphore_fd`
- `GL_EXT_semaphore_win32`

### 4.22.2.2. Direct3D 互操作性

将 Direct3D [11|12] 外部资源导入 CUDA 的机制同时支持 Direct3D11 和 Direct3D12。本节仅介绍 Direct3D12；关于 Direct3D11 的外部资源互操作，请参阅《CUDA Programming Guide 12.9》。

#### 4.22.2.2.1. 匹配设备 LUID

当导入由 Direct3D12 导出的内存和同步对象时，必须在创建它们的同一设备上执行导入与映射。可通过将 CUDA 设备的 LUID（Locally Unique Identifier）与 Direct3D12 设备的 LUID 进行比对，找到与创建对象的 Direct3D12 设备相对应的 CUDA 设备，如下方代码示例所示。注意，该 Direct3D12 设备**不能创建在多节点链接适配器（linked node adapter）上**，即 `ID3D12Device::GetNodeCount` 返回的节点数量必须为 `1`。

```cpp
int getCudaDeviceForD3D12Device(ID3D12Device *d3d12Device) {
    LUID d3d12Luid = d3d12Device->GetAdapterLuid();

    int cudaDeviceCount;
    cudaGetDeviceCount(&cudaDeviceCount);

    for (int cudaDevice = 0; cudaDevice < cudaDeviceCount; cudaDevice++) {
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, cudaDevice);
        char *cudaLuid = deviceProp.luid;

        if (!memcmp(&d3d12Luid.LowPart, cudaLuid, sizeof(d3d12Luid.LowPart)) &&
            !memcmp(&d3d12Luid.HighPart, cudaLuid + sizeof(d3d12Luid.LowPart), sizeof(d3d12Luid.HighPart))) {
            return cudaDevice;
        }
    }
    return cudaInvalidDeviceId;
}
```

#### 4.22.2.2.2. 导入内存对象

从 NT 句柄导入 Direct3D12 内存对象有多种方式。请注意，应用程序有责任在不再需要该 NT 句柄时将其关闭；因为 NT 句柄持有对资源的引用计数，必须显式释放后底层显存才会被真正回收。在导入 Direct3D 专用资源（committed resource）时，必须如下方代码片段所示设置 `cudaExternalMemoryDedicated` 标志。

在调用 `ID3D12Device::CreateHeap` 时设置 `D3D12_HEAP_FLAG_SHARED` 标志创建的可共享 Direct3D12 堆内存对象，可通过与其关联的 NT 句柄导入 CUDA，如下所示：

```cpp
cudaExternalMemory_t importD3D12HeapFromNTHandle(HANDLE handle, unsigned long long size) {
    cudaExternalMemory_t extMem = NULL;
    cudaExternalMemoryHandleDesc desc = {};

    memset(&desc, 0, sizeof(desc));

    desc.type = cudaExternalMemoryHandleTypeD3D12Heap;
    desc.handle.win32.handle = (void *)handle;
    desc.size = size;

    cudaImportExternalMemory(&extMem, &desc);

    // Input parameter 'handle' should be closed if it's not needed anymore
    CloseHandle(handle);

    return extMem;
}
```

如果该可共享 Direct3D12 堆内存对象存在命名句柄，也可以通过名称导入：

```cpp
cudaExternalMemory_t importD3D12HeapFromNamedNTHandle(LPCWSTR name, unsigned long long size) {
    cudaExternalMemory_t extMem = NULL;
    cudaExternalMemoryHandleDesc desc = {};

    memset(&desc, 0, sizeof(desc));

    desc.type = cudaExternalMemoryHandleTypeD3D12Heap;
    desc.handle.win32.name = (void *)name;
    desc.size = size;

    cudaImportExternalMemory(&extMem, &desc);

    return extMem;
}
```

在调用 `ID3D12Device::CreateCommittedResource` 时设置 `D3D12_HEAP_FLAG_SHARED` 标志创建的可共享 Direct3D12 已提交资源（committed resource），可通过与其关联的 NT 句柄导入 CUDA，如下所示。导入 Direct3D12 已提交资源时，**必须设置 `cudaExternalMemoryDedicated` 标志**：

```cpp
cudaExternalMemory_t importD3D12CommittedResourceFromNTHandle(HANDLE handle, unsigned long long size) {
    cudaExternalMemory_t extMem = NULL;
    cudaExternalMemoryHandleDesc desc = {};

    memset(&desc, 0, sizeof(desc));

    desc.type = cudaExternalMemoryHandleTypeD3D12Resource;
    desc.handle.win32.handle = (void *)handle;
    desc.size = size;
    desc.flags |= cudaExternalMemoryDedicated;

    cudaImportExternalMemory(&extMem, &desc);

    // Input parameter 'handle' should be closed if it's not needed anymore
    CloseHandle(handle);

    return extMem;
}
```

如果该可共享 Direct3D12 已提交资源存在命名句柄，也可以通过名称导入：

```cpp
cudaExternalMemory_t importD3D12CommittedResourceFromNamedNTHandle(LPCWSTR name, unsigned long long size) {
    cudaExternalMemory_t extMem = NULL;
    cudaExternalMemoryHandleDesc desc = {};

    memset(&desc, 0, sizeof(desc));

    desc.type = cudaExternalMemoryHandleTypeD3D12Resource;
    desc.handle.win32.name = (void *)name;
    desc.size = size;
    desc.flags |= cudaExternalMemoryDedicated;

    cudaImportExternalMemory(&extMem, &desc);

    return extMem;
}
```

#### 4.22.2.2.3. 将缓冲区映射到已导入的内存对象

如下所示可将设备指针映射到已导入的内存对象上。映射的偏移量与大小必须与调用对应 Direct3D12 API 创建映射时指定的参数一致。所有映射得到的设备指针最终都必须通过 `cudaFree()` 释放。

```cpp
void * mapBufferOntoExternalMemory(cudaExternalMemory_t extMem, unsigned long long offset, unsigned long long size) {
    void *ptr = NULL;
    cudaExternalMemoryBufferDesc desc = {};

    memset(&desc, 0, sizeof(desc));

    desc.offset = offset;
    desc.size = size;

    cudaExternalMemoryGetMappedBuffer(&ptr, extMem, &desc);

    // Note: 'ptr' must eventually be freed using cudaFree()
    return ptr;
}
```

#### 4.22.2.2.4. 将 Mipmap 数组映射到已导入的内存对象

如下所示可将 CUDA Mipmap 数组映射到已导入的内存对象上。映射的偏移量、维度、格式及 Mip 层级数必须与对应 Direct3D12 API 的创建设置严格一致。此外，如果该 Mipmap 数组在 Direct3D12 中可绑定为渲染目标（render target），则必须设置 `cudaArrayColorAttachment` 标志。所有映射得到的 Mipmap 数组都必须调用 `cudaFreeMipmappedArray()` 释放。以下代码示例展示了在将 Mipmap 数组映射到外部内存对象时，如何将 Direct3D12 参数转换为对应的 CUDA 参数：

```cpp
cudaMipmappedArray_t mapMipmappedArrayOntoExternalMemory(cudaExternalMemory_t extMem, unsigned long long offset, cudaChannelFormatDesc *formatDesc, cudaExtent *extent, unsigned int flags, unsigned int numLevels) {
    cudaMipmappedArray_t mipmap = NULL;
    cudaExternalMemoryMipmappedArrayDesc desc = {};

    memset(&desc, 0, sizeof(desc));

    desc.offset = offset;
    desc.formatDesc = *formatDesc;
    desc.extent = *extent;
    desc.flags = flags;
    desc.numLevels = numLevels;

    // Note: 'mipmap' must eventually be freed using cudaFreeMipmappedArray()
    cudaExternalMemoryGetMappedMipmappedArray(&mipmap, extMem, &desc);

    return mipmap;
}

cudaChannelFormatDesc getCudaChannelFormatDescForDxgiFormat(DXGI_FORMAT dxgiFormat)
{
    cudaChannelFormatDesc d;

    memset(&d, 0, sizeof(d));

    switch (dxgiFormat) {
        case DXGI_FORMAT_R8_UINT:            d.x = 8;  d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindUnsigned; break;
        case DXGI_FORMAT_R8_SINT:            d.x = 8;  d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindSigned;   break;
        case DXGI_FORMAT_R8G8_UINT:          d.x = 8;  d.y = 8;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindUnsigned; break;
        case DXGI_FORMAT_R8G8_SINT:          d.x = 8;  d.y = 8;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindSigned;   break;
        case DXGI_FORMAT_R8G8B8A8_UINT:      d.x = 8;  d.y = 8;  d.z = 8;  d.w = 8;  d.f = cudaChannelFormatKindUnsigned; break;
        case DXGI_FORMAT_R8G8B8A8_SINT:      d.x = 8;  d.y = 8;  d.z = 8;  d.w = 8;  d.f = cudaChannelFormatKindSigned;   break;
        case DXGI_FORMAT_R16_UINT:           d.x = 16; d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindUnsigned; break;
        case DXGI_FORMAT_R16_SINT:           d.x = 16; d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindSigned;   break;
        case DXGI_FORMAT_R16G16_UINT:        d.x = 16; d.y = 16; d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindUnsigned; break;
        case DXGI_FORMAT_R16G16_SINT:        d.x = 16; d.y = 16; d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindSigned;   break;
        case DXGI_FORMAT_R16G16B16A16_UINT:  d.x = 16; d.y = 16; d.z = 16; d.w = 16; d.f = cudaChannelFormatKindUnsigned; break;
        case DXGI_FORMAT_R16G16B16A16_SINT:  d.x = 16; d.y = 16; d.z = 16; d.w = 16; d.f = cudaChannelFormatKindSigned;   break;
        case DXGI_FORMAT_R32_UINT:           d.x = 32; d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindUnsigned; break;
        case DXGI_FORMAT_R32_SINT:           d.x = 32; d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindSigned;   break;
        case DXGI_FORMAT_R32_FLOAT:          d.x = 32; d.y = 0;  d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindFloat;    break;
        case DXGI_FORMAT_R32G32_UINT:        d.x = 32; d.y = 32; d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindUnsigned; break;
        case DXGI_FORMAT_R32G32_SINT:        d.x = 32; d.y = 32; d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindSigned;   break;
        case DXGI_FORMAT_R32G32_FLOAT:       d.x = 32; d.y = 32; d.z = 0;  d.w = 0;  d.f = cudaChannelFormatKindFloat;    break;
        case DXGI_FORMAT_R32G32B32A32_UINT:  d.x = 32; d.y = 32; d.z = 32; d.w = 32; d.f = cudaChannelFormatKindUnsigned; break;
        case DXGI_FORMAT_R32G32B32A32_SINT:  d.x = 32; d.y = 32; d.z = 32; d.w = 32; d.f = cudaChannelFormatKindSigned;   break;
        case DXGI_FORMAT_R32G32B32A32_FLOAT: d.x = 32; d.y = 32; d.z = 32; d.w = 32; d.f = cudaChannelFormatKindFloat;    break;
        default: assert(0);
    }
    return d;
}

cudaExtent getCudaExtentForD3D12Extent(UINT64 width, UINT height, UINT16 depthOrArraySize, D3D12_SRV_DIMENSION d3d12SRVDimension) {
    cudaExtent e = { 0, 0, 0 };

    switch (d3d12SRVDimension) {
        case D3D12_SRV_DIMENSION_TEXTURE1D:        e.width = width; e.height = 0;      e.depth = 0;                break;
        case D3D12_SRV_DIMENSION_TEXTURE2D:        e.width = width; e.height = height; e.depth = 0;                break;
        case D3D12_SRV_DIMENSION_TEXTURE3D:        e.width = width; e.height = height; e.depth = depthOrArraySize; break;
        case D3D12_SRV_DIMENSION_TEXTURECUBE:      e.width = width; e.height = height; e.depth = depthOrArraySize; break;
        case D3D12_SRV_DIMENSION_TEXTURE1DARRAY:   e.width = width; e.height = 0;      e.depth = depthOrArraySize; break;
        case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:   e.width = width; e.height = height; e.depth = depthOrArraySize; break;
        case D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: e.width = width; e.height = height; e.depth = depthOrArraySize; break;
        default: assert(0);
    }

    return e;
}

unsigned int getCudaMipmappedArrayFlagsForD3D12Resource(D3D12_SRV_DIMENSION d3d12SRVDimension, D3D12_RESOURCE_FLAGS d3d12ResourceFlags, bool allowSurfaceLoadStore) {
    unsigned int flags = 0;

    switch (d3d12SRVDimension) {
        case D3D12_SRV_DIMENSION_TEXTURECUBE:      flags |= cudaArrayCubemap;                    break;
        case D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: flags |= cudaArrayCubemap | cudaArrayLayered; break;
        case D3D12_SRV_DIMENSION_TEXTURE1DARRAY:   flags |= cudaArrayLayered;                    break;
        case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:   flags |= cudaArrayLayered;                    break;
        default: break;
    }

    if (d3d12ResourceFlags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) {
        flags |= cudaArrayColorAttachment;
    }
    if (allowSurfaceLoadStore) {
        flags |= cudaArraySurfaceLoadStore;
    }

    return flags;
}
```

#### 4.22.2.2.5. 导入同步对象

在调用 `ID3D12Device::CreateFence` 时设置 `D3D12_FENCE_FLAG_SHARED` 标志创建的可共享 Direct3D12 栅栏（fence）对象，可通过其关联的 NT 句柄导入 CUDA，如下所示。请注意，应用程序有责任在不再需要该句柄时将其关闭；由于 NT 句柄持有对资源的引用计数，必须显式释放后底层信号量对象才能被释放。

```cpp
cudaExternalSemaphore_t importD3D12FenceFromNTHandle(HANDLE handle) {
    cudaExternalSemaphore_t extSem = NULL;
    cudaExternalSemaphoreHandleDesc desc = {};

    memset(&desc, 0, sizeof(desc));

    desc.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
    desc.handle.win32.handle = handle;

    cudaImportExternalSemaphore(&extSem, &desc);

    // Input parameter 'handle' should be closed if it's not needed anymore
    CloseHandle(handle);

    return extSem;
}
```

如果该可共享 Direct3D12 栅栏对象存在命名句柄，也可以如下通过名称导入：

```cpp
cudaExternalSemaphore_t importD3D12FenceFromNamedNTHandle(LPCWSTR name) {
    cudaExternalSemaphore_t extSem = NULL;
    cudaExternalSemaphoreHandleDesc desc = {};
 
    memset(&desc, 0, sizeof(desc));

    desc.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
    desc.handle.win32.name = (void *)name;

    cudaImportExternalSemaphore(&extSem, &desc);

    return extSem;
}
```

#### 4.22.2.2.6. 对已导入同步对象执行触发与等待

从 Direct3D12 导入基于栅栏的信号量后，即可对其进行触发（signal）与等待（wait）操作。

触发栅栏对象会将其计数值更新为指定值。等待本次触发的对应等待操作**必须在 Direct3D12 侧发出**。注意，等待本次触发的操作必须在本次触发操作发出之后才能发出。

```cpp
void signalExternalSemaphore(cudaExternalSemaphore_t extSem, unsigned long long value, cudaStream_t stream) {
    cudaExternalSemaphoreSignalParams params = {};

    memset(&params, 0, sizeof(params));

    params.params.fence.value = value;

    cudaSignalExternalSemaphoresAsync(&extSem, &params, 1, stream);
}
```

等待栅栏对象会一直等待，直至栅栏计数值大于或等于所指定的值。其所等待的对应触发操作**必须在 Direct3D12 侧发出**。注意，该触发操作必须在本次等待操作发出之前就已经发出。

```cpp
void waitExternalSemaphore(cudaExternalSemaphore_t extSem, unsigned long long value, cudaStream_t stream) {
    cudaExternalSemaphoreWaitParams params = {};

    memset(&params, 0, sizeof(params));

    params.params.fence.value = value;

    cudaWaitExternalSemaphoresAsync(&extSem, &params, 1, stream);
}
```

### 4.22.2.3. NVIDIA 软件通信接口互操作性（NVSCI）

NvSciBuf 和 NvSciSync 是专为以下目标设计的系统级接口：

- **NvSciBuf**：允许应用程序在内存中分配并跨模块/跨引擎交换缓冲区；
- **NvSciSync**：允许应用程序在各操作边界处管理同步对象。

关于这些接口的更多详情，请参阅 [NVIDIA DRIVE 文档](https://docs.nvidia.com/drive)。

#### 4.22.2.3.1. 导入内存对象

为了分配与特定 CUDA 设备兼容的 NvSciBuf 对象，必须在 NvSciBuf 属性列表中使用 `NvSciBufGeneralAttrKey_GpuId` 设置对应的 GPU ID（如下所示）。应用程序还可以按需指定以下可选属性：

- `NvSciBufGeneralAttrKey_NeedCpuAccess`：指定该缓冲区是否需要 CPU 访问权限；
- `NvSciBufRawBufferAttrKey_Align`：指定 `NvSciBufType_RawBuffer` 原始缓冲区的对齐要求；
- `NvSciBufGeneralAttrKey_RequiredPerm`：可针对同一 NvSciBuf 内存对象实例，为不同的用户态驱动（UMD）配置不同的访问权限。例如，若要仅向 GPU 授予该缓冲区的只读访问权限，可调用 `NvSciBufObjDupWithReducePerm()` 并传入 `NvSciBufAccessPerm_Readonly` 创建一个权限降级的 NvSciBuf 副本对象，然后将该降权副本对象导入 CUDA（见下方示例）；
- `NvSciBufGeneralAttrKey_EnableGpuCache`：控制 GPU L2 缓存可缓存性（cacheability）；
- `NvSciBufGeneralAttrKey_EnableGpuCompression`：指定是否启用 GPU 硬件压缩。

<div class="callout" markdown="1">

**注意**：关于这些属性及其合法取值选项的更多详情，请参阅《NvSciBuf 官方文档》。

</div>

下面的代码片段演示了这些属性的典型用法：

```cpp
NvSciBufObj createNvSciBufObject() {
   // Raw Buffer Attributes for CUDA
    NvSciBufType bufType = NvSciBufType_RawBuffer;
    uint64_t rawsize = SIZE;
    uint64_t align = 0;
    bool cpuaccess_flag = true;
    NvSciBufAttrValAccessPerm perm = NvSciBufAccessPerm_ReadWrite;

    NvSciRmGpuId gpuid[] ={};
    CUuuid uuid;
    cuDeviceGetUuid(&uuid, dev);

    memcpy(&gpuid[0].bytes, &uuid.bytes, sizeof(uuid.bytes));
    // Disable cache on dev
    NvSciBufAttrValGpuCache gpuCache[] = {{gpuid[0], false}};
    NvSciBufAttrValGpuCompression gpuCompression[] = {{gpuid[0], NvSciBufCompressionType_GenericCompressible}};
    // Fill in values
    NvSciBufAttrKeyValuePair rawbuffattrs[] = {
         { NvSciBufGeneralAttrKey_Types, &bufType, sizeof(bufType) },
         { NvSciBufRawBufferAttrKey_Size, &rawsize, sizeof(rawsize) },
         { NvSciBufRawBufferAttrKey_Align, &align, sizeof(align) },
         { NvSciBufGeneralAttrKey_NeedCpuAccess, &cpuaccess_flag, sizeof(cpuaccess_flag) },
         { NvSciBufGeneralAttrKey_RequiredPerm, &perm, sizeof(perm) },
         { NvSciBufGeneralAttrKey_GpuId, &gpuid, sizeof(gpuid) },
         { NvSciBufGeneralAttrKey_EnableGpuCache, &gpuCache, sizeof(gpuCache) },
         { NvSciBufGeneralAttrKey_EnableGpuCompression, &gpuCompression, sizeof(gpuCompression) }
    };

    // Create list by setting attributes
    err = NvSciBufAttrListSetAttrs(attrListBuffer, rawbuffattrs,
            sizeof(rawbuffattrs)/sizeof(NvSciBufAttrKeyValuePair));

    NvSciBufAttrListCreate(NvSciBufModule, &attrListBuffer);

    // Reconcile And Allocate
    NvSciBufAttrListReconcile(&attrListBuffer, 1, &attrListReconciledBuffer,
                       &attrListConflictBuffer)
    NvSciBufObjAlloc(attrListReconciledBuffer, &bufferObjRaw);
    return bufferObjRaw;
}
```

```cpp
NvSciBufObj bufferObjRo; // Readonly NvSciBuf memory obj
// Create a duplicate handle to the same memory buffer with reduced permissions
NvSciBufObjDupWithReducePerm(bufferObjRaw, NvSciBufAccessPerm_Readonly, &bufferObjRo);
return bufferObjRo;
```

分配好的 NvSciBuf 内存对象可通过 `NvSciBufObj` 句柄导入 CUDA，如下所示。应用程序应查询已分配 `NvSciBufObj` 的属性，以填充 CUDA 外部内存描述符。注意，属性列表及 NvSciBuf 对象本身的生命周期应由应用程序维护。如果导入 CUDA 的 NvSciBuf 对象同时也被其他驱动所映射，那么应用程序必须依据输出属性 `NvSciBufGeneralAttrKey_GpuSwNeedCacheCoherency` 的值，使用 NvSciSync 对象（参见“导入同步对象”小节）作为适当的屏障，以维持 CUDA 与其他驱动之间的缓存一致性。

<div class="callout" markdown="1">

**注意**：关于如何分配和维护 NvSciBuf 对象的更多详情，请参阅《NvSciBuf API 文档》。

</div>

```cpp
cudaExternalMemory_t importNvSciBufObject (NvSciBufObj bufferObjRaw) {

    /*************** Query NvSciBuf Object **************/
    NvSciBufAttrKeyValuePair bufattrs[] = {
                { NvSciBufRawBufferAttrKey_Size, NULL, 0 },
                { NvSciBufGeneralAttrKey_GpuSwNeedCacheCoherency, NULL, 0 },
                { NvSciBufGeneralAttrKey_EnableGpuCompression, NULL, 0 }
    };
    NvSciBufAttrListGetAttrs(retList, bufattrs,
        sizeof(bufattrs)/sizeof(NvSciBufAttrKeyValuePair)));
                ret_size = *(static_cast<const uint64_t*>(bufattrs[0].value));

    // Note cache and compression are per GPU attributes, so read values for specific gpu by comparing UUID
    // Read cacheability granted by NvSciBuf
    int numGpus = bufattrs[1].len / sizeof(NvSciBufAttrValGpuCache);
    NvSciBufAttrValGpuCache[] cacheVal = (NvSciBufAttrValGpuCache *)bufattrs[1].value;
    bool ret_cacheVal;
    for (int i = 0; i < numGpus; i++) {
        if (memcmp(gpuid[0].bytes, cacheVal[i].gpuId.bytes, sizeof(CUuuid)) == 0) {
            ret_cacheVal = cacheVal[i].cacheability);
        }
    }

    // Read compression granted by NvSciBuf
    numGpus = bufattrs[2].len / sizeof(NvSciBufAttrValGpuCompression);
    NvSciBufAttrValGpuCompression[] compVal = (NvSciBufAttrValGpuCompression *)bufattrs[2].value;
    NvSciBufCompressionType ret_compVal;
    for (int i = 0; i < numGpus; i++) {
        if (memcmp(gpuid[0].bytes, compVal[i].gpuId.bytes, sizeof(CUuuid)) == 0) {
            ret_compVal = compVal[i].compressionType);
        }
    }

    /*************** NvSciBuf Registration With CUDA **************/

    // Fill up CUDA_EXTERNAL_MEMORY_HANDLE_DESC
    cudaExternalMemoryHandleDesc memHandleDesc;
    memset(&memHandleDesc, 0, sizeof(memHandleDesc));
    memHandleDesc.type = cudaExternalMemoryHandleTypeNvSciBuf;
    memHandleDesc.handle.nvSciBufObject = bufferObjRaw;
    // Set the NvSciBuf object with required access permissions in this step
    memHandleDesc.handle.nvSciBufObject = bufferObjRo;
    memHandleDesc.size = ret_size;
    cudaImportExternalMemory(&extMemBuffer, &memHandleDesc);
    return extMemBuffer;
 }
```

#### 4.22.2.3.2. 将缓冲区映射到已导入的内存对象

如下所示可将设备指针映射到已导入的内存对象上。映射的偏移量与大小可根据已分配 `NvSciBufObj` 的属性进行填充。所有映射得到的设备指针最终都必须通过 `cudaFree()` 释放。

```cpp
void * mapBufferOntoExternalMemory(cudaExternalMemory_t extMem, unsigned long long offset, unsigned long long size) {
    void *ptr = NULL;
    cudaExternalMemoryBufferDesc desc = {};

    memset(&desc, 0, sizeof(desc));

    desc.offset = offset;
    desc.size = size;

    cudaExternalMemoryGetMappedBuffer(&ptr, extMem, &desc);

    // Note: 'ptr' must eventually be freed using cudaFree()
    return ptr;
}
```

#### 4.22.2.3.3. 将 Mipmap 数组映射到已导入的内存对象

如下所示可将 CUDA Mipmap 数组映射到已导入的内存对象上。映射的偏移量、维度与像素格式可根据已分配 `NvSciBufObj` 的属性进行填充。所有映射得到的 Mipmap 数组最终都必须通过 `cudaFreeMipmappedArray()` 释放。以下代码示例展示了在将 Mipmap 数组映射到外部内存对象时，如何填入对应的 CUDA 参数：

<div class="callout" markdown="1">

**注意**：对于 NvSciBuf 映射的 Mipmap 数组，Mip 层级数（`numLevels`）必须为 `1`。

</div>

```cpp
cudaMipmappedArray_t mapMipmappedArrayOntoExternalMemory(cudaExternalMemory_t extMem, unsigned long long offset, cudaChannelFormatDesc *formatDesc, cudaExtent *extent, unsigned int flags, unsigned int numLevels) {
    cudaMipmappedArray_t mipmap = NULL;
    cudaExternalMemoryMipmappedArrayDesc desc = {};

    memset(&desc, 0, sizeof(desc));

    desc.offset = offset;
    desc.formatDesc = *formatDesc;
    desc.extent = *extent;
    desc.flags = flags;
    desc.numLevels = numLevels;

    // Note: 'mipmap' must eventually be freed using cudaFreeMipmappedArray()
    cudaExternalMemoryGetMappedMipmappedArray(&mipmap, extMem, &desc);

    return mipmap;
}
```

#### 4.22.2.3.4. 导入同步对象

与指定 CUDA 设备兼容的 NvSciSync 属性列表可通过调用 `cudaDeviceGetNvSciSyncAttributes()` 生成。利用返回的属性列表协调并创建的 `NvSciSyncObj`，可确保与该 CUDA 设备的兼容性：

```cpp
NvSciSyncObj createNvSciSyncObject() {
    NvSciSyncObj nvSciSyncObj
    int cudaDev0 = 0;
    int cudaDev1 = 1;
    NvSciSyncAttrList signalerAttrList = NULL;
    NvSciSyncAttrList waiterAttrList = NULL;
    NvSciSyncAttrList reconciledList = NULL;
    NvSciSyncAttrList newConflictList = NULL;

    NvSciSyncAttrListCreate(module, &signalerAttrList);
    NvSciSyncAttrListCreate(module, &waiterAttrList);
    NvSciSyncAttrList unreconciledList[2] = {NULL, NULL};
    unreconciledList[0] = signalerAttrList;
    unreconciledList[1] = waiterAttrList;

    cudaDeviceGetNvSciSyncAttributes(signalerAttrList, cudaDev0, CUDA_NVSCISYNC_ATTR_SIGNAL);
    cudaDeviceGetNvSciSyncAttributes(waiterAttrList, cudaDev1, CUDA_NVSCISYNC_ATTR_WAIT);

    NvSciSyncAttrListReconcile(unreconciledList, 2, &reconciledList, &newConflictList);

    NvSciSyncObjAlloc(reconciledList, &nvSciSyncObj);

    return nvSciSyncObj;
}
```

以上述方式创建的 NvSciSync 对象可通过 `NvSciSyncObj` 句柄导入 CUDA，如下所示。请注意，即使导入成功之后，**`NvSciSyncObj` 句柄的所有权仍归属于应用程序**。

```cpp
cudaExternalSemaphore_t importNvSciSyncObject(void* nvSciSyncObj) {
    cudaExternalSemaphore_t extSem = NULL;
    cudaExternalSemaphoreHandleDesc desc = {};

    memset(&desc, 0, sizeof(desc));

    desc.type = cudaExternalSemaphoreHandleTypeNvSciSync;
    desc.handle.nvSciSyncObj = nvSciSyncObj;

    cudaImportExternalSemaphore(&extSem, &desc);

    // Deleting/Freeing the nvSciSyncObj beyond this point will lead to undefined behavior in CUDA

    return extSem;
}
```

#### 4.22.2.3.5. 对已导入同步对象执行触发与等待

如下所示可对已导入的 `NvSciSyncObj` 对象执行触发操作。触发基于 NvSciSync 的信号量对象会初始化作为输入传入的 *fence* 参数；与该触发操作对应的等待操作随后便会等待该 *fence* 参数。此外，等待该次触发的等待操作必须在本次触发操作发出之后才能发出。如果将 `flags` 设为 `cudaExternalSemaphoreSignalSkipNvSciBufMemSync`，则会跳过默认作为触发操作一部分执行的内存同步操作（该默认同步作用于当前进程内所有已导入的 NvSciBuf）。当 `NvSciBufGeneralAttrKey_GpuSwNeedCacheCoherency` 为 `FALSE` 时，应当设置此标志。

```cpp
void signalExternalSemaphore(cudaExternalSemaphore_t extSem, cudaStream_t stream, void *fence) {
    cudaExternalSemaphoreSignalParams signalParams = {};

    memset(&signalParams, 0, sizeof(signalParams));

    signalParams.params.nvSciSync.fence = (void*)fence;
    signalParams.flags = 0; //OR cudaExternalSemaphoreSignalSkipNvSciBufMemSync

    cudaSignalExternalSemaphoresAsync(&extSem, &signalParams, 1, stream);

}
```

如下所示可对已导入的 `NvSciSyncObj` 对象执行等待操作。等待基于 NvSciSync 的信号量对象会一直等待，直至输入的 *fence* 参数被对应的触发方触发。此外，触发操作必须在本次等待操作发出之前就已经发出。如果将 `flags` 设为 `cudaExternalSemaphoreWaitSkipNvSciBufMemSync`，则会跳过默认随同步操作执行的内存同步操作（作用于当前进程内所有已导入的 NvSciBuf）。当 `NvSciBufGeneralAttrKey_GpuSwNeedCacheCoherency` 为 `FALSE` 时，应当设置此标志。

```cpp
void waitExternalSemaphore(cudaExternalSemaphore_t extSem, cudaStream_t stream, void *fence) {
     cudaExternalSemaphoreWaitParams waitParams = {};

    memset(&waitParams, 0, sizeof(waitParams));

    waitParams.params.nvSciSync.fence = (void*)fence;
    waitParams.flags = 0; //OR cudaExternalSemaphoreWaitSkipNvSciBufMemSync

    cudaWaitExternalSemaphoresAsync(&extSem, &waitParams, 1, stream);
}
```
