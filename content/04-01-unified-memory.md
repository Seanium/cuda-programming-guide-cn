本节详细阐释各种可用统一内存（Unified Memory）范式的具体行为与使用方法。前文关于统一内存的章节（第 2.6 节）已介绍了如何检测当前系统所适用的统一内存范式，并对每种范式做了简要概述。

如前所述，统一内存编程共有四种范式：

- **仅针对显式托管内存分配的完整支持（Full support for explicit managed memory allocations）**
- **具备软件一致性的全部分配完整支持（Full support for all allocations with software coherence）**
- **具备硬件一致性的全部分配完整支持（Full support for all allocations with hardware coherence）**
- **受限统一内存支持（Limited unified memory support）**

前三种涉及完整统一内存支持的范式具有非常相似的行为与编程模型，将在第 4.1.1 节“具备完整 CUDA 统一内存支持设备上的统一内存”中统一讲解，并重点标出它们之间的差异。

最后一种受限统一内存支持范式将在第 4.1.3 节“Windows、WSL 与 Tegra 平台上的统一内存”中详细讨论。

## 4.1.1. 具备完整 CUDA 统一内存支持设备上的统一内存

这类系统包括硬件一致性内存系统（例如 NVIDIA Grace Hopper）以及启用了异构内存管理（Heterogeneous Memory Management, HMM）的现代 Linux 系统。HMM 是一种基于软件的内存管理系统，能够提供与硬件一致性内存系统相同的编程模型。

Linux HMM 要求满足以下条件：Linux 内核版本为 6.1.24+、6.2.11+ 或 6.3+，设备计算能力（Compute Capability）为 7.5 或更高，且安装了搭配开放内核模块（Open Kernel Modules）的 535+ 版本 CUDA 驱动程序。

<div class="callout" markdown="1">

**说明**：我们将 CPU 与 GPU 共享同一逻辑页表的系统称为**硬件一致性（hardware coherent）**系统；将 CPU 与 GPU 各自维护独立页表的系统称为**软件一致性（software-coherent）**系统。

</div>

诸如 NVIDIA Grace Hopper 这样的硬件一致性系统为 CPU 和 GPU 提供了逻辑上合并的页表（详见“CPU 与 GPU 页表：硬件一致性 vs. 软件一致性”）。以下小节仅适用于硬件一致性系统：

- 访问计数器迁移（Access Counter Migration）

### 4.1.1.1. 统一内存深度示例

具备完整 CUDA 统一内存支持的系统（参见“统一内存范式概览”表）允许设备访问与该设备交互的主机进程所拥有的任何内存。

本节通过一个简单核函数展示若干高级用例：该核函数仅将输入字符数组的前 8 个字符打印到标准输出流中：

```cpp
__global__ void kernel(const char* type, const char* data) {
  static const int n_char = 8;
  printf("%s - first %d characters: '", type, n_char);
  for (int i = 0; i < n_char; ++i) printf("%c", data[i]);
  printf("'\n");
}
```

以下各示例展示了使用不同方式的系统分配内存调用该核函数的方法：

**1. `malloc` 堆分配内存**

```cpp
void test_malloc() {
  const char test_string[] = "Hello World";
  char* heap_data = (char*)malloc(sizeof(test_string));
  strncpy(heap_data, test_string, sizeof(test_string));
  kernel<<<1, 1>>>("malloc", heap_data);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
  free(heap_data);
}
```

**2. `cudaMallocManaged` 托管内存**

```cpp
void test_managed() {
  const char test_string[] = "Hello World";
  char* data;
  cudaMallocManaged(&data, sizeof(test_string));
  strncpy(data, test_string, sizeof(test_string));
  kernel<<<1, 1>>>("managed", data);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
  cudaFree(data);
}
```

**3. 栈变量（Stack variable）**

```cpp
void test_stack() {
  const char test_string[] = "Hello World";
  kernel<<<1, 1>>>("stack", test_string);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
}
```

**4. 文件作用域静态变量（File-scope static variable）**

```cpp
void test_static() {
  static const char test_string[] = "Hello World";
  kernel<<<1, 1>>>("static", test_string);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
}
```

**5. 全局作用域变量（Global-scope variable）**

```cpp
const char global_string[] = "Hello World";

void test_global() {
  kernel<<<1, 1>>>("global", global_string);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
}
```

**6. 全局作用域 `extern` 变量（Global-scope extern variable）**

```cpp
// declared in separate file, see below
extern char* ext_data;

void test_extern() {
  kernel<<<1, 1>>>("extern", ext_data);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
}
```

```cpp
/** This may be a non-CUDA file */
char* ext_data;
static const char global_string[] = "Hello World";

void __attribute__ ((constructor)) setup(void) {
  ext_data = (char*)malloc(sizeof(global_string));
  strncpy(ext_data, global_string, sizeof(global_string));
}

void __attribute__ ((destructor)) tear_down(void) {
  free(ext_data);
}
```

请注意，对于 `extern` 变量而言，它完全可以由根本不与 CUDA 交互的第三方库声明，并由该第三方库拥有和管理其内存。

同时还需注意，栈变量以及文件作用域和全局作用域变量只能由 GPU 通过指针进行访问。在上述特定示例中这很方便，因为字符数组在传参时已经退化为指针 `const char*`。然而，请考虑下面这个使用全局作用域整型变量的例子：

```cpp
// this variable is declared at global scope
int global_variable;

__global__ void kernel_uncompilable() {
  // this causes a compilation error: global (__host__) variables must not
  // be accessed from __device__ / __global__ code
  printf("%d\n", global_variable);
}

// On systems with pageableMemoryAccess set to 1, we can access the address
// of a global variable. The below kernel takes that address as an argument
__global__ void kernel(int* global_variable_addr) {
  printf("%d\n", *global_variable_addr);
}
int main() {
  kernel<<<1, 1>>>(&global_variable);
  ...
  return 0;
}
```

在上面的示例中，我们必须确保向核函数传递指向全局变量的**指针**，而不是在核函数中直接引用该全局变量。这是因为未加 `__managed__` 修饰符的全局变量默认被声明为仅主机端（`__host__`）变量，因此目前大多数编译器都不允许在设备代码中直接使用这些变量。

#### 4.1.1.1.1. 文件映射型统一内存（File-backed Unified Memory）

由于具备完整 CUDA 统一内存支持的系统允许设备访问主机进程所拥有的任何内存，因此它们可以直接访问由文件作为后备存储的内存（file-backed memory）。

下面展示了对上一节初始示例的修改版本：使用文件映射内存直接从输入文件读取并在 GPU 上打印字符串。在以下示例中，该内存由物理文件支持，但同样适用于基于内存的文件（memory-backed files）。

```cpp
__global__ void kernel(const char* type, const char* data) {
  static const int n_char = 8;
  printf("%s - first %d characters: '", type, n_char);
  for (int i = 0; i < n_char; ++i) printf("%c", data[i]);
  printf("'\n");
}
```

```cpp
void test_file_backed() {
  int fd = open(INPUT_FILE_NAME, O_RDONLY);
  ASSERT(fd >= 0, "Invalid file handle");
  struct stat file_stat;
  int status = fstat(fd, &file_stat);
  ASSERT(status >= 0, "Invalid file stats");
  char* mapped = (char*)mmap(0, file_stat.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  ASSERT(mapped != MAP_FAILED, "Cannot map file into memory");
  kernel<<<1, 1>>>("file-backed", mapped);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
  ASSERT(munmap(mapped, file_stat.st_size) == 0, "Cannot unmap file");
  ASSERT(close(fd) == 0, "Cannot close file");
}
```

请注意，在不具备 `hostNativeAtomicSupported` 属性的系统（参见“主机原生原子操作”），包括启用了 Linux HMM 的系统上，不支持对文件映射内存执行原子访问。

#### 4.1.1.1.2. 统一内存与进程间通信（IPC）

<div class="callout" markdown="1">

**说明**：截至目前，将 IPC 与统一内存结合使用可能会带来显著的性能影响。

</div>

许多应用程序倾向于每个进程管理一块 GPU，但仍然需要使用统一内存（例如为了实现显存超额订阅）并从多块 GPU 访问该内存。

CUDA IPC（参见“进程间通信”一节）不支持托管内存：指向此类内存的句柄不能通过本节讨论的任何机制进行共享。在具备完整 CUDA 统一内存支持的系统上，系统分配的内存具备 IPC 能力。一旦系统分配内存的访问权限共享给了其他进程，其编程模型便与“文件映射型统一内存”中所示的一致。

在 Linux 下创建具备 IPC 能力的系统分配内存，可参考以下机制：

- 带有 `MAP_SHARED` 标志的 `mmap`
- POSIX IPC API
- Linux `memfd_create`

请注意，无法使用此技术在不同主机及其设备之间共享内存。

### 4.1.1.2. 性能调优

为了在使用统一内存时获得良好性能，必须做到以下三点：

- 理解所在系统的内存分页机制，以及如何避免不必要的缺页异常（page fault）；
- 理解用于让数据保持在访问处理器本地的各类机制；
- 考虑针对所在系统的内存传输粒度对应用程序进行调优。

作为一般性建议，性能提示（参见第 4.1.4 节“性能提示”）可能会带来性能提升，但错误使用反而可能使性能低于默认行为。此外，任何性能提示在主机端都会产生一定开销，因此有效的提示至少必须带来足以抵消该主机开销的性能收益。

#### 4.1.1.2.1. 内存分页与页大小

为了更深入理解统一内存的性能影响，必须理解虚拟寻址、内存页以及页大小。本小节定义所有必要术语，并阐释为何分页机制对性能至关重要。

当前所有支持统一内存的系统均使用虚拟地址空间：这意味着应用程序使用的内存地址代表一个**虚拟（virtual）**位置，它可能会被**映射（mapped）**到数据实际驻留的物理位置。

当前所有受支持的处理器（包括 CPU 和 GPU）还额外使用内存**分页（paging）**机制。由于所有系统都使用虚拟地址空间，因此存在两类内存页：

- **虚拟页（Virtual pages）**：由操作系统按进程跟踪的固定大小连续虚拟内存块，可被映射到物理内存中。注意虚拟页与**映射**绑定：例如，同一个虚拟地址可以使用不同的页大小映射到物理内存中。
- **物理页（Physical pages）**：处理器的主内存管理单元（MMU）所支持的固定大小连续物理内存块，虚拟页可以映射到其中。

目前，所有 x86_64 CPU 使用的默认物理页大小为 4 KiB。Arm CPU 根据具体型号支持多种物理页大小——4 KiB、16 KiB、32 KiB 和 64 KiB。NVIDIA GPU 同样支持多种物理页大小，但偏好 2 MiB 或更大的物理页。请注意，这些尺寸在未来硬件中可能会发生变化。

虚拟页的默认大小通常与物理页大小一致，但只要操作系统和硬件支持，应用程序可以使用不同的虚拟页大小。通常，受支持的虚拟页大小必须是 2 的幂且为物理页大小的整数倍。

跟踪虚拟页到物理页映射关系的逻辑实体称为**页表（page table）**，其中每一条将特定大小的虚拟页映射到物理页的记录称为**页表项（Page Table Entry, PTE）**。所有受支持的处理器都为页表提供专用缓存，以加速虚拟地址到物理地址的转换，这种缓存称为**转译后备缓冲器（Translation Lookaside Buffer, TLB）**。

在应用程序性能调优方面，有两个至关重要的维度：

- 虚拟页大小的选择；
- 系统是为 CPU 和 GPU 提供合并页表，还是为每个 CPU 和 GPU 分别维护独立页表。

##### 4.1.1.2.1.1. 选择合适的页大小

总体而言，较小的页大小会带来更少的（虚拟）内存碎片，但会导致更多的 TLB 未命中（TLB miss）；而较大的页大小会带来更多的内存碎片，但能显著减少 TLB 未命中。此外，页大小越大，内存迁移的开销通常也越高，因为系统通常以整页为单位执行迁移。这在使用大页的应用程序中可能引发更明显的延迟尖峰（更多缺页细节见下一节）。

性能调优中一个极其重要的事实是：**GPU 上的 TLB 未命中通常比 CPU 上昂贵得多**。这意味着，如果 GPU 线程频繁随机访问以较小页大小映射的统一内存区域，其执行速度可能会显著慢于访问以足够大页大小映射的同一统一内存区域。虽然 CPU 线程随机访问以小页映射的大片内存时也会出现类似效应，但性能下降幅度相对较小，因此应用程序可能愿意在 CPU 侧用轻微减速换取更低的内存碎片。

请注意，一般不应针对某个特定处理器的物理页大小进行性能调优，因为物理页大小可能随硬件演进而变化。上述建议仅适用于虚拟页大小。

##### 4.1.1.2.1.2. CPU 与 GPU 页表：硬件一致性 vs. 软件一致性

硬件一致性系统（如 NVIDIA Grace Hopper）为 CPU 和 GPU 提供逻辑上合并的页表。这一点非常关键：当 GPU 访问系统分配的内存时，GPU 会直接使用 CPU 为该内存创建的页表项。如果该页表项使用的是 CPU 默认的 4 KiB 或 64 KiB 页大小，则 GPU 访问大面积虚拟内存时会触发大量 TLB 未命中，从而导致严重的性能下降。

另一方面，在 CPU 与 GPU 各自拥有独立逻辑页表的软件一致性系统上，则需要考虑不同的性能调优因素：为了保证一致性，当一个处理器访问映射到另一处理器物理内存中的地址时，这类系统通常依赖**缺页异常（page fault）**。一次此类缺页异常意味着：

- 必须确保当前拥有该页的处理器（物理页当前驻留处）不再能访问该页——通过删除或更新其页表项来实现；
- 必须确保发起访问请求的处理器能够访问该页——通过创建新页表项或更新现有页表项使其生效/激活来实现；
- 支撑该虚拟页的物理页必须被移动/迁移至发起访问请求的处理器：这是一项开销高昂的操作，其工作量与页大小成正比。

总体而言，在 CPU 线程与 GPU 线程频繁并发访问同一内存页的场景下，硬件一致性系统相较软件一致性系统具备显著的性能优势：

- **更少的缺页异常**：这类系统不需要依赖缺页异常来模拟一致性或迁移内存；
- **更低的争用（contention）**：这类系统在**缓存行粒度（cache-line granularity）**而非页大小粒度上维持一致性——当多个处理器争用同一缓存行时，仅需交换该缓存行，其尺寸远小于最小的页大小；而当不同处理器访问同一内存页内的不同缓存行时，则完全不存在争用。

这将直接影响以下场景的性能：

- CPU 与 GPU 对同一地址并发执行原子更新；
- 从 CPU 线程向 GPU 线程发送信号，或反向发送信号。

##### 4.1.1.2.1.3. 混合硬件一致性与软件一致性

部分具备硬件一致性的系统（如 NVIDIA DGX Station）也支持加装独立、非一致性的 GPU 硬件。来自硬件一致性 GPU 的访问将继续沿用“CPU 与 GPU 页表：硬件一致性 vs. 软件一致性”中描述的硬件一致性机制，而来自独立 GPU 的访问则使用软件一致性机制。

两类 GPU 之间允许共享统一地址空间，但这会因发起访问的 GPU 不同而产生差异化的性能与迁移行为。具体而言，来自软件一致性 GPU 的访问会产生更多缺页异常和内存迁移，而来自硬件一致性 GPU 的访问则缺页更少，并尽可能采用远程映射访问。

为了获得最佳性能，应限制两类 GPU 之间的数据共享，或改用显式拷贝。另一种做法是采取诸如调用 `cudaMemAdviseSetPreferredLocation` 等措施，确保高频共享数据始终物理常驻于 CPU 或硬件一致性 GPU 内存中——因为默认情况下访问软件一致性内存需要触发缺页和数据迁移。

在混合一致性系统上，`cudaHostRegister` 及其他主机内存访问 API 对软件一致性 GPU 的行为也会发生变化：混合一致性系统上的软件一致性 GPU 不再使用锁页映射（pinned mappings），而是使用对 CPU 页表的软件镜像（software mirroring）。这意味着某些在非混合一致性系统上不会缺页的 GPU 访问在此可能会发生缺页，不过此类缺页较为罕见，通常仅在内存承压时才会出现。

#### 4.1.1.2.2. 主机对统一内存的直接访问

部分设备在硬件上支持主机对常驻 GPU 的统一内存直接执行一致性读、写和原子访问。这类设备的属性 `cudaDevAttrDirectManagedMemAccessFromHost` 值为 `1`。请注意，所有硬件一致性系统中通过 NVLink 连接的设备均具备该属性。在这些系统上，主机无需触发缺页异常和数据迁移即可直接访问常驻 GPU 的内存。需要注意，对于 CUDA 托管内存，必须使用位置类型为 `cudaMemLocationTypeHost` 的 `cudaMemAdviseSetAccessedBy` 提示，才能启用这种无缺页的直接访问（见下文示例）。

**系统分配器（System Allocator）**

```cpp
__global__ void write(int *ret, int a, int b) {
  ret[threadIdx.x] = a + b + threadIdx.x;
}

__global__ void append(int *ret, int a, int b) {
  ret[threadIdx.x] += a + b + threadIdx.x;
}

void test_malloc() {
  int *ret = (int*)malloc(1000 * sizeof(int));
  // for shared page table systems, the following hint is not necesary
  cudaMemLocation location = {.type = cudaMemLocationTypeHost};
  cudaMemAdvise(ret, 1000 * sizeof(int), cudaMemAdviseSetAccessedBy, location);

  write<<< 1, 1000 >>>(ret, 10, 100);            // pages populated in GPU memory
  cudaDeviceSynchronize();
  for(int i = 0; i < 1000; i++)
      printf("%d: A+B = %d\n", i, ret[i]);        // directManagedMemAccessFromHost=1: CPU accesses GPU memory directly without migrations
                                                  // directManagedMemAccessFromHost=0: CPU faults and triggers device-to-host migrations
  append<<< 1, 1000 >>>(ret, 10, 100);            // directManagedMemAccessFromHost=1: GPU accesses GPU memory without migrations
  cudaDeviceSynchronize();                        // directManagedMemAccessFromHost=0: GPU faults and triggers host-to-device migrations
  free(ret);
}
```

**托管内存（Managed）**

```cpp
__global__ void write(int *ret, int a, int b) {
  ret[threadIdx.x] = a + b + threadIdx.x;
}

__global__ void append(int *ret, int a, int b) {
  ret[threadIdx.x] += a + b + threadIdx.x;
}

void test_managed() {
  int *ret;
  cudaMallocManaged(&ret, 1000 * sizeof(int));
  cudaMemLocation location = {.type = cudaMemLocationTypeHost};
  cudaMemAdvise(ret, 1000 * sizeof(int), cudaMemAdviseSetAccessedBy, location);  // set direct access hint

  write<<< 1, 1000 >>>(ret, 10, 100);            // pages populated in GPU memory
  cudaDeviceSynchronize();
  for(int i = 0; i < 1000; i++)
      printf("%d: A+B = %d\n", i, ret[i]);        // directManagedMemAccessFromHost=1: CPU accesses GPU memory directly without migrations
                                                  // directManagedMemAccessFromHost=0: CPU faults and triggers device-to-host migrations
  append<<< 1, 1000 >>>(ret, 10, 100);            // directManagedMemAccessFromHost=1: GPU accesses GPU memory without migrations
  cudaDeviceSynchronize();                        // directManagedMemAccessFromHost=0: GPU faults and triggers host-to-device migrations
  cudaFree(ret);
}
```

在 `write` 核函数完成后，`ret` 将在 GPU 内存中创建并初始化。随后 CPU 访问 `ret`，接着 `append` 核函数再次使用同一 `ret` 内存。这段代码会根据系统架构及硬件一致性支持情况表现出不同的行为：

- 在 `directManagedMemAccessFromHost = 1` 的设备上：CPU 对托管缓冲区的访问不会触发任何迁移；数据继续常驻于 GPU 内存中，后续所有 GPU 核函数均可继续直接访问，不会引入缺页或迁移；
- 在 `directManagedMemAccessFromHost = 0` 的设备上：CPU 对托管缓冲区的访问会触发缺页异常并启动设备到主机的数据迁移；随后首次访问同一数据的 GPU 核函数又会触发缺页异常，将页迁回 GPU 内存。

#### 4.1.1.2.3. 主机原生原子操作（Host Native Atomics）

部分设备（包括硬件一致性系统中通过 NVLink 连接的设备）支持对常驻 CPU 内存的硬件加速原子访问。这意味着对主机内存的原子访问无需通过缺页异常来模拟。对于此类设备，属性 `cudaDevAttrHostNativeAtomicSupported` 的值为 `1`。

#### 4.1.1.2.4. 原子访问与同步原语

CUDA 统一内存支持主机线程和设备线程可用的全部原子操作，使所有线程能够通过并发访问同一共享内存位置实现协作。`libcu++` 库提供了多种专为主机与设备线程并发使用调优的异构同步原语，包括 `cuda::atomic`、`cuda::atomic_ref`、`cuda::barrier`、`cuda::semaphore` 等。

在软件一致性系统上，不支持从设备端对文件映射型主机内存执行原子访问。以下示例代码在硬件一致性系统上是合法的，但在其他系统上属于未定义行为：

```cpp
#include <cuda/atomic>

#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>

#define ERR(msg, ...) { fprintf(stderr, msg, ##__VA_ARGS__); return EXIT_FAILURE; }

__global__ void kernel(int* ptr) {
  cuda::atomic_ref{*ptr}.store(2);
}

int main() {
  // this will be closed/deleted by default on exit
  FILE* tmp_file = tmpfile64();
  // need to allocate space in the file, we do this with posix_fallocate here
  int status = posix_fallocate(fileno(tmp_file), 0, 4096);
  if (status != 0) ERR("Failed to allocate space in temp file\n");
  int* ptr = (int*)mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE, fileno(tmp_file), 0);
  if (ptr == MAP_FAILED) ERR("Failed to map temp file\n");

  // initialize the value in our file-backed memory
  *ptr = 1;
  printf("Atom value: %d\n", *ptr);

  // device and host thread access ptr concurrently, using cuda::atomic_ref
  kernel<<<1, 1>>>(ptr);
  while (cuda::atomic_ref{*ptr}.load() != 2);
  // this will always be 2
  printf("Atom value: %d\n", *ptr);

  return EXIT_SUCCESS;
}
```

在软件一致性系统上，对统一内存的原子访问可能会引发缺页异常，从而导致显著延迟。但并非这些系统上所有 GPU 对 CPU 内存的原子操作都会如此：通过 `nvidia-smi -q | grep "Atomic Caps Outbound"` 列出的操作可以避免缺页异常。

在硬件一致性系统上，主机与设备之间的原子操作不需要触发缺页异常，但仍可能因其他任何常规内存访问也会遇到的原因（如首次触达未分配页）而触发缺页。

#### 4.1.1.2.5. `Memcpy()` / `Memset()` 在统一内存上的行为

`cudaMemcpy*()` 与 `cudaMemset*()` 均接受任意统一内存指针作为参数。

对于 `cudaMemcpy*()`，`cudaMemcpyKind` 所指定的拷贝方向是一项性能提示；若任一参数为统一内存指针，该提示可能产生更大的性能影响。

因此，建议遵循以下性能准则：

- 当统一内存的物理位置已知时，传入准确的 `cudaMemcpyKind` 提示；
- 宁可使用 `cudaMemcpyDefault`，也不要传入不准确的 `cudaMemcpyKind` 提示；
- 始终使用已填充（已初始化）的缓冲区，避免使用这些 API 来完成内存的首次初始化；
- 若两个指针均指向系统分配内存，应避免使用 `cudaMemcpy*()`：改为启动核函数，或使用 CPU 内存拷贝算法（例如 `std::memcpy`）。

#### 4.1.1.2.6. 统一内存分配器概览

在具备完整 CUDA 统一内存支持的系统上，可以使用多种不同的分配器来分配统一内存。下表汇总了常用分配器及其对应特性。请注意，本节中的所有信息在未来的 CUDA 版本中均可能调整。

| API | 放置策略（Placement Policy） | 可访问端（Accessible From） | 基于访问的迁移（Migrate Based On Access）[2] | 页大小（Page Sizes）[4] [5] |
| --- | --- | --- | --- | --- |
| `malloc`, `new`, `mmap` | 首次触达 / 提示（First touch/hint）[1] | CPU, GPU | 是（Yes）[3] | 系统页大小或大页大小 [6] |
| `cudaMallocManaged` | 首次触达 / 提示（First touch/hint） | CPU, GPU | 是（Yes） | CPU 常驻：系统页大小；GPU 常驻：2 MB |
| `cudaMalloc` | GPU | GPU | 否（No） | GPU 页大小：2 MB |
| `cudaMallocHost`, `cudaHostAlloc`, `cudaHostRegister` | CPU | CPU, GPU | 否（No） | CPU 映射：系统页大小；GPU 映射：2 MB |
| 主机位置类型的内存池：`cuMemCreate`, `cudaMemPoolCreate` | CPU | CPU, GPU | 否（No） | CPU 映射：系统页大小；GPU 映射：2 MB |
| 设备位置类型的内存池：`cuMemCreate`, `cudaMemPoolCreate`, `cudaMallocAsync` | GPU | GPU | 否（No） | 2 MB |

- **[1]** 对于 `mmap`，文件映射内存默认放置在 CPU 上，除非通过 `cudaMemAdviseSetPreferredLocation`（或 `mbind`，见下文）另行指定。
- **[2]** 该特性可以通过 `cudaMemAdvise` 覆盖。即便禁用了基于访问的迁移，当后备内存空间已满时，内存仍可能发生迁移。
- **[3]** 文件映射内存不会基于访问发生迁移。
- **[4]** 在大多数系统上，默认系统页大小为 4 KiB 或 64 KiB，除非显式指定了大页大小（例如通过 `mmap` 的 `MAP_HUGETLB` / `MAP_HUGE_SHIFT`）。在此情况下，系统配置的任何大页大小均受支持。
- **[5]** GPU 常驻内存的页大小可能在未来的 CUDA 版本中演进。
- **[6]** 目前，将内存迁移至 GPU 或通过 GPU 首次触达放置时，可能无法保留大页大小。

上表“不同分配器的统一内存支持概览”展示了各类分配器在多处理器（含主机与设备）共享访问语义上的差异。有关 `cudaMemPoolCreate` 的更多细节参见“内存池（Memory Pools）”章节，有关 `cuMemCreate` 的更多细节参见“虚拟内存管理（Virtual Memory Management）”章节。

在将设备内存作为 NUMA 域暴露给操作系统的硬件一致性系统上，可以使用 `numa_alloc_on_node` 等专用分配器将内存固定在指定 NUMA 节点（主机节点或设备节点）上。这类内存可同时由主机和设备访问，且不会发生迁移。类似地，也可以使用 `mbind` 将内存固定到指定 NUMA 节点，并可在首次访问前即将文件映射内存放置到目标 NUMA 节点上。

对于共享内存分配器，适用以下规则：

- `mmap` 等系统分配器允许使用 `MAP_SHARED` 标志在进程之间共享内存。CUDA 对此提供支持，可用于在连接至同一主机的不同设备之间共享内存；但目前不支持跨多主机及多设备共享内存（详见“统一内存与进程间通信（IPC）”）。
- 如需在多台主机之间通过网络访问统一内存或其他 CUDA 内存，请查阅所用通信库的文档，例如 NCCL、NVSHMEM、OpenMPI、UCX 等。

#### 4.1.1.2.7. 局部性域（Locality Domains）与统一内存

不支持对托管内存分配执行局部化（localizing）。局部性域不是统一内存的迁移目标；`cudaMemAllocationTypeManaged` 不能与局部化分配组合使用。需要局部性域放置的应用程序应改用局部化锁页内存池（localized pinned-memory pool）或局部化 VMM 分配。

总体编程模型请参见第 4.8 节“局部性域（Locality Domains）”。

#### 4.1.1.2.8. 访问计数器迁移（Access Counter Migration）

在硬件一致性系统上，**访问计数器（access counters）**特性会跟踪 GPU 对驻留在其他处理器上内存的访问频率。这是为了确保将内存页迁移到访问频率最高的处理器的物理内存中。它既可以指导 CPU 与 GPU 之间的迁移，也可以指导对等 GPU（peer GPUs）之间的迁移，这一过程称为**访问计数器迁移（access counter migration）**。

从 CUDA 12.4 开始，访问计数器已支持系统分配内存。请注意，文件映射内存不会基于访问发生迁移。对于系统分配内存，可通过针对相应设备 ID 设置 `cudaMemAdviseSetAccessedBy` 提示来开启访问计数器迁移。如果开启了访问计数器，可以通过将 `cudaMemAdviseSetPreferredLocation` 设置为主机来阻止迁移。默认情况下，`cudaMallocManaged` 仍基于“缺页并迁移（fault-and-migrate）”机制工作。[7]

驱动程序还可利用访问计数器在颠簸缓解（thrashing mitigation）或内存超额订阅（memory oversubscription）场景中做出更高效的决策。

- **[7]** 当前系统允许在设置了设备端 `accessed-by` 提示时对托管内存启用访问计数器迁移，但这属于实现细节，不应依赖其未来兼容性。

#### 4.1.1.2.9. 避免从 CPU 频繁写入常驻 GPU 的内存

当主机访问统一内存时，缓存未命中可能会在主机与设备之间引入超出预期的流量。许多 CPU 架构要求所有内存操作（包括写操作）都必须经过缓存层次结构。如果系统内存常驻在 GPU 上，则 CPU 对该内存的频繁写入会引发缓存未命中，从而先将数据从 GPU 传输到 CPU，再将实际值写入目标内存区域。在软件一致性系统上，这还可能引入额外的缺页异常；而在硬件一致性系统上，这会导致 CPU 操作之间出现更高延迟。因此，若需将主机产生的数据共享给设备，应考虑写入常驻 CPU 的内存并由设备直接读取该数据。以下代码展示了如何使用统一内存实现这一策略。

**系统分配器（System Allocator）**

```cpp
  size_t data_size = sizeof(int);
  int* data = (int*)malloc(data_size);
  // ensure that data stays local to the host and avoid faults
  cudaMemLocation location = {.type = cudaMemLocationTypeHost};
  cudaMemAdvise(data, data_size, cudaMemAdviseSetPreferredLocation, location);
  cudaMemAdvise(data, data_size, cudaMemAdviseSetAccessedBy, location);

  // frequent exchanges of small data: if the CPU writes to CPU-resident memory,
  // and GPU directly accesses that data, we can avoid the CPU caches re-loading
  // data if it was evicted in between writes
  for (int i = 0; i < 10; ++i) {
    *data = 42 + i;
    kernel<<<1, 1>>>(data);
    cudaDeviceSynchronize();
    // CPU cache potentially evicted data here
  }
  free(data);
```

**托管内存（Managed）**

```cpp
  int* data;
  size_t data_size = sizeof(int);
  cudaMallocManaged(&data, data_size);
  // ensure that data stays local to the host and avoid faults
  cudaMemLocation location = {.type = cudaMemLocationTypeHost};
  cudaMemAdvise(data, data_size, cudaMemAdviseSetPreferredLocation, location);
  cudaMemAdvise(data, data_size, cudaMemAdviseSetAccessedBy, location);

  // frequent exchanges of small data: if the CPU writes to CPU-resident memory,
  // and GPU directly accesses that data, we can avoid the CPU caches re-loading
  // data if it was evicted in between writes
  for (int i = 0; i < 10; ++i) {
    *data = 42 + i;
    kernel<<<1, 1>>>(data);
    cudaDeviceSynchronize();
    // CPU cache potentially evicted data here
  }
  cudaFree(data);
```

#### 4.1.1.2.10. 利用对系统内存的异步访问

如果应用程序需要将设备端工作的计算结果共享给主机，有三种可选方案：

1. 设备将结果写入常驻 GPU 的内存，随后通过 `cudaMemcpy*` 传输，最后由主机读取传输后的数据；
2. 设备直接将结果写入常驻 CPU 的内存，由主机读取该数据；
3. 设备将结果写入常驻 GPU 的内存，主机直接访问该数据。

如果在主机传输或访问结果的同时，设备端还有独立工作可以调度，则优先选择方案 1 或方案 3。如果设备端在主机访问完结果前处于空闲等待（饥饿）状态，则方案 2 可能更优——因为除非使用大量主机线程并发读取，否则设备端的写入带宽通常高于主机端的读取带宽。

**1. 显式拷贝（Explicit Copy）**

```cpp
void exchange_explicit_copy(cudaStream_t stream) {
  int* data, *host_data;
  size_t n_bytes = sizeof(int) * 16;
  // allocate receiving buffer
  host_data = (int*)malloc(n_bytes);
  // allocate, since we touch on the device first, will be GPU-resident
  cudaMallocManaged(&data, n_bytes);
  kernel<<<1, 16, 0, stream>>>(data);
  // launch independent work on the device
  // other_kernel<<<1024, 256, 0, stream>>>(other_data, ...);
  // transfer to host
  cudaMemcpyAsync(host_data, data, n_bytes, cudaMemcpyDeviceToHost, stream);
  // sync stream to ensure data has been transferred
  cudaStreamSynchronize(stream);
  // read transferred data
  printf("Got values %d - %d from GPU\n", host_data[0], host_data[15]);
  cudaFree(data);
  free(host_data);
}
```

**2. 设备直接写入（Device Direct Write）**

```cpp
void exchange_device_direct_write(cudaStream_t stream) {
  int* data;
  size_t n_bytes = sizeof(int) * 16;
  // allocate receiving buffer
  cudaMallocManaged(&data, n_bytes);
  // ensure that data is mapped and resident on the host
  cudaMemLocation location = {.type = cudaMemLocationTypeHost};
  cudaMemAdvise(data, n_bytes, cudaMemAdviseSetPreferredLocation, location);
  cudaMemAdvise(data, n_bytes, cudaMemAdviseSetAccessedBy, location);
  kernel<<<1, 16, 0, stream>>>(data);
  // sync stream to ensure data has been transferred
  cudaStreamSynchronize(stream);
  // read transferred data
  printf("Got values %d - %d from GPU\n", data[0], data[15]);
  cudaFree(data);
}
```

**3. 主机直接读取（Host Direct Read）**

```cpp
void exchange_host_direct_read(cudaStream_t stream) {
  int* data;
  size_t n_bytes = sizeof(int) * 16;
  // allocate receiving buffer
  cudaMallocManaged(&data, n_bytes);
  // ensure that data is mapped and resident on the device
  cudaMemLocation device_loc = {};
  cudaGetDevice(&device_loc.id);
  device_loc.type = cudaMemLocationTypeDevice;
  cudaMemAdvise(data, n_bytes, cudaMemAdviseSetPreferredLocation, device_loc);
  cudaMemAdvise(data, n_bytes, cudaMemAdviseSetAccessedBy, device_loc);
  kernel<<<1, 16, 0, stream>>>(data);
  // launch independent work on the GPU
  // other_kernel<<<1024, 256, 0, stream>>>(other_data, ...);
  // sync stream to ensure data may be accessed (has been written by device)
  cudaStreamSynchronize(stream);
  // read data directly from host
  printf("Got values %d - %d from GPU\n", data[0], data[15]);
  cudaFree(data);
}
```

最后，在上述“显式拷贝”示例中，除了使用 `cudaMemcpy*` 搬运数据外，也可以使用主机或设备核函数显式执行传输。对于连续数据，优先使用 CUDA 拷贝引擎（copy-engines），因为拷贝引擎执行的操作可以同时与主机和设备上的计算工作重叠。`cudaMemcpy*` 和 `cudaMemPrefetchAsync` API 可能会调用拷贝引擎，但并不保证 `cudaMemcpy*` 调用一定使用拷贝引擎。出于同样原因，对于足够大的数据量，显式拷贝优于主机直接读取：只要主机和设备正在执行的工作尚未打满各自的显存/内存带宽，拷贝引擎就可以与双端计算并发完成数据传输。

拷贝引擎通常同时用于主机-设备传输以及 NVLink 互联系统中的对等设备间传输。由于拷贝引擎的总数有限，在某些系统上 `cudaMemcpy*` 的带宽可能低于直接使用设备核函数执行传输的带宽。在此类情况下，若传输位于应用程序的关键路径上，改用显式设备端核函数传输可能更具优势。

## 4.1.2. 仅支持 CUDA 托管内存的设备上的统一内存

对于计算能力为 6.x 或更高但不支持可分页内存访问（`pageableMemoryAccess == 0`，参见“统一内存范式概览”表）的设备，CUDA 托管内存受到完整且一致的支持，但 GPU 无法访问系统分配内存。其编程模型和性能调优策略与第 4.1.1 节“具备完整 CUDA 统一内存支持设备上的统一内存”基本一致，唯一的显著区别是不能使用系统分配器来分配统一内存。因此，以下小节不适用于此类设备：

- 4.1.1.1 统一内存深度示例
- 4.1.1.2.1.2 CPU 与 GPU 页表：硬件一致性 vs. 软件一致性
- 4.1.1.2.4 原子访问与同步原语
- 4.1.1.2.8 访问计数器迁移
- 4.1.1.2.9 避免从 CPU 频繁写入常驻 GPU 的内存
- 4.1.1.2.10 利用对系统内存的异步访问

## 4.1.3. Windows、WSL 与 Tegra 平台上的统一内存

<div class="callout" markdown="1">

**说明**：本节仅讨论计算能力低于 6.0 的设备或 Windows 平台——即 `concurrentManagedAccess` 属性为 `0` 的设备。

</div>

计算能力低于 6.0 的设备或 Windows 平台（`concurrentManagedAccess == 0`，参见“统一内存范式概览”）对 CUDA 托管内存提供受限支持，具体限制如下：

- **数据迁移与一致性（Data Migration and Coherency）**：不支持将托管数据按需细粒度迁移至 GPU。每当启动 GPU 核函数时，通常必须将全部托管内存迁移至 GPU 显存，以避免访存时发生缺页；仅 CPU 侧支持缺页异常。
- **GPU 内存超额订阅（GPU Memory Oversubscription）**：无法分配超过 GPU 物理显存容量的托管内存。
- **一致性与并发性（Coherency and Concurrency）**：无法并发访问托管内存——因为缺少 GPU 缺页机制，若在 GPU 核函数处于活动状态时允许 CPU 访问统一内存分配，将无法保证一致性。

### 4.1.3.1. 多 GPU（Multi-GPU）

在计算能力低于 6.0 的设备或 Windows 平台上，托管分配通过 GPU 的点对点（Peer-to-Peer, P2P）能力自动对系统中的所有 GPU 可见。托管内存分配的行为类似于使用 `cudaMalloc()` 分配的非托管内存：当前活动设备是物理分配的驻留归属地，而系统中的其他 GPU 则通过 PCIe 总线以较低带宽访问该内存。

在 Linux 上，只要程序积极使用的所有 GPU 之间均支持点对点访问，托管内存就会分配在 GPU 显存中。如果应用程序在任何时刻开始使用一块与已有托管分配所在 GPU 之间不支持 P2P 的 GPU，驱动程序就会将所有托管分配迁移至系统内存。在此情况下，所有 GPU 都将受到 PCIe 带宽限制。

在 Windows 上，如果系统中的 GPU 之间不具备 P2P 映射能力（例如存在不同架构的 GPU），无论程序实际是否同时使用多块 GPU，系统都会自动回退到使用映射内存（mapped memory）。如果程序实际只需使用单块 GPU，则必须在启动程序前设置 `CUDA_VISIBLE_DEVICES` 环境变量，以限制可见 GPU 范围，从而允许托管内存分配在 GPU 显存中。

另一种替代方式是，在 Windows 上将环境变量 `CUDA_MANAGED_FORCE_DEVICE_ALLOC` 设为非零值，强制驱动程序始终使用设备显存作为物理存储。当该环境变量设为非零值时，进程中使用的所有支持托管内存的设备彼此之间必须 P2P 兼容。如果使用了与此前进程中已用过的其他托管内存设备不 P2P 兼容的设备（即使先前设备已调用过 `::cudaDeviceReset`），都将返回错误 `::cudaErrorInvalidDevice`。这些环境变量详见附录“CUDA 环境变量”。

### 4.1.3.2. 一致性与并发性（Coherency and Concurrency）

为保证一致性，受限统一内存编程模型在 CPU 和 GPU 并发执行期间对数据访问施加了严格约束：实质上，只要有任何核函数正在执行，无论该特定核函数是否实际使用了这些数据，GPU 都对所有托管数据拥有独占访问权，CPU 不得访问任何托管内存。CPU 与 GPU 并发访问（即便访问的是完全不同的托管内存分配）都会触发段错误（segmentation fault），因为相关内存页被标记为对 CPU 不可访问。

例如，以下代码在计算能力 6.x 及以上的设备上可以成功运行（GPU 缺页能力解除了全部并发访问限制），但在 6.x 之前的架构及 Windows 平台上则会失败，因为当 CPU 访问 `y` 时 GPU 核函数仍处于活动状态：

```cpp
__device__ __managed__ int x, y=2;
__global__  void  kernel() {
    x = 10;
}
int main() {
    kernel<<< 1, 1 >>>();
    y = 20;            // Error on GPUs not supporting concurrent access

    cudaDeviceSynchronize();
    return  0;
}
```

程序必须在访问 `y` 之前显式与 GPU 同步（无论 GPU 核函数是否实际访问了 `y`，甚至无论它是否访问了任何托管数据）：

```cpp
__device__ __managed__ int x, y=2;
__global__  void  kernel() {
    x = 10;
}
int main() {
    kernel<<< 1, 1 >>>();
    cudaDeviceSynchronize();
    y = 20;            //  Success on GPUs not supporting concurrent access
    return  0;
}
```

请注意，任何在逻辑上能够保证 GPU 工作已完成的函数调用都可用于满足这一要求（参见“显式同步”一节）。

此外，如果在 GPU 处于活动状态时使用 `cudaMallocManaged()` 或 `cuMemAllocManaged()` 动态分配内存，则在启动额外工作或与 GPU 同步之前，该内存的行为是未指定的——在此期间从 CPU 访问该内存可能会也可能不会触发段错误。但使用 `cudaMemAttachHost` 或 `CU_MEM_ATTACH_HOST` 标志分配的内存不受此限制。

### 4.1.3.3. 流关联的统一内存（Stream Associated Unified Memory）

CUDA 编程模型通过流（streams）让程序表达核函数启动之间的依赖关系与独立性：发射到同一流中的核函数保证按顺序依次执行，而发射到不同流中的核函数则允许并发执行（参见“CUDA 流”一节）。

#### 4.1.3.3.1. 流回调（Stream Callbacks）

只要 GPU 上没有其他可能访问托管数据的流处于活动状态，CPU 在流回调（stream callback）内部访问托管数据是合法的。此外，若回调之后不再紧跟设备工作，还可用该回调进行同步（例如在回调内通知条件变量）；否则 CPU 的访问权限仅在回调执行期间有效。需特别注意以下要点：

- 当 GPU 处于活动状态时，始终允许 CPU 访问**非托管的映射内存（non-managed mapped memory）**；
- 只要 GPU 正在运行任何核函数（即使该核函数并未访问任何托管数据），GPU 即被视为处于活动状态；只要某核函数**可能**使用数据，CPU 访问即被禁止；
- 多 GPU 并发访问托管内存不存在额外限制，其规则与多 GPU 访问非托管内存完全一致；
- 并发执行的多个 GPU 核函数访问托管数据不存在额外限制。

请注意，最后一点意味着不同 GPU 核函数之间可能产生数据竞争，这与非托管 GPU 显存的情况一致——从 GPU 视角来看，托管内存的功能行为与非托管内存完全相同。以下代码演示了上述四个要点：

```cpp
int main() {
    cudaStream_t stream1, stream2;
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);
    int *non_managed, *managed, *also_managed;
    cudaMallocHost(&non_managed, 4);    // Non-managed, CPU-accessible memory
    cudaMallocManaged(&managed, 4);
    cudaMallocManaged(&also_managed, 4);
    // Point 1: CPU can access non-managed data.
    kernel<<< 1, 1, 0, stream1 >>>(managed);
    *non_managed = 1;
    // Point 2: CPU cannot access any managed data while GPU is busy,
    //          unless concurrentManagedAccess = 1
    // Note we have not yet synchronized, so "kernel" is still active.
    *also_managed = 2;      // Will issue segmentation fault
    // Point 3: Concurrent GPU kernels can access the same data.
    kernel<<< 1, 1, 0, stream2 >>>(managed);
    // Point 4: Multi-GPU concurrent access is also permitted.
    cudaSetDevice(1);
    kernel<<< 1, 1 >>>(managed);
    return  0;
}
```

#### 4.1.3.3.2. 将托管内存关联到流以实现更细粒度控制

统一内存基于流独立模型进一步扩展，允许 CUDA 程序将托管内存分配显式关联到特定 CUDA 流。通过这种方式，程序员可根据核函数是否发射到指定流来指明数据的使用归属，从而结合程序特定的数据访问模式释放并发潜力。控制该行为的函数为：

```cpp
cudaError_t cudaStreamAttachMemAsync(cudaStream_t stream,
                                     void *ptr,
                                     size_t length=0,
                                     unsigned int flags=0);
```

`cudaStreamAttachMemAsync()` 函数将从 `ptr` 开始、长度为 `length` 字节的内存区域关联到指定的 `stream`。只要该 `stream` 中的所有操作均已完成，无论其他流是否处于活动状态，CPU 都可以访问该内存区域。实质上，这将活动 GPU 对托管内存区域的独占所有权从“整卡粒度”细化到了“单流粒度”。最关键的是：如果某块分配未关联到任何特定流，则无论核函数位于哪个流中，它都对所有正在运行的核函数可见。这正是 `cudaMallocManaged()` 分配与 `__managed__` 变量的默认可见性，因此也就产生了前文所述的简单规则——只要有任何核函数在运行，CPU 都不可触碰数据。

<div class="callout" markdown="1">

**说明**：通过将内存分配关联到特定流，程序做出了“仅发射到该流的核函数会访问该数据”的契约保证；统一内存系统不会对此执行运行时错误检查。

**说明**：除支持更高并发度外，使用 `cudaStreamAttachMemAsync()` 还能在统一内存系统内部启用数据传输优化，从而改善延迟与其他系统开销。

</div>

以下示例演示了如何显式将 `y` 关联为主机可访问（`cudaMemAttachHost`），从而允许 CPU 在任意时刻访问 `y`（注意核函数启动后并未调用 `cudaDeviceSynchronize()`）。此后若正在运行的 GPU 核函数访问 `y`，将产生未定义结果：

```cpp
__device__ __managed__ int x, y=2;
__global__  void  kernel() {
    x = 10;
}
int main() {
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    cudaStreamAttachMemAsync(stream1, &y, 0, cudaMemAttachHost);
    cudaDeviceSynchronize();          // Wait for Host attachment to occur.
    kernel<<< 1, 1, 0, stream1 >>>(); // Note: Launches into stream1.
    y = 20;                           // Success – a kernel is running but “y”
                                      // has been associated with no stream.
    return  0;
}
```

#### 4.1.3.3.3. 多线程主机程序的完整示例

`cudaStreamAttachMemAsync()` 的主要用途是支持基于 CPU 线程的独立任务并行。在此类程序中，每个 CPU 线程通常会为其发起的所有工作创建自己的私有流（因为使用 CUDA 的 NULL 流会在线程间引入隐式依赖）。在多线程程序中，托管数据默认对所有 GPU 流全局可见的特性会让避免 CPU 线程间相互干扰变得困难。因此，使用 `cudaStreamAttachMemAsync()` 将每个线程的托管内存分配绑定到该线程自身的私有流，且该关联通常贯穿线程的整个生命周期。此类程序只需额外添加一次 `cudaStreamAttachMemAsync()` 调用，即可安全利用统一内存：

```cpp
// This function performs some task, in its own private stream and can be run in parallel
void run_task(int *in, int *out, int length) {
    // Create a stream for us to use.
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    // Allocate some managed data and associate with our stream.
    // Note the use of the host-attach flag to cudaMallocManaged();
    // we then associate the allocation with our stream so that
    // our GPU kernel launches can access it.
    int *data;
    cudaMallocManaged((void **)&data, length, cudaMemAttachHost);
    cudaStreamAttachMemAsync(stream, data);
    cudaStreamSynchronize(stream);
    // Iterate on the data in some way, using both Host & Device.
    for(int i=0; i<N; i++) {
        transform<<< 100, 256, 0, stream >>>(in, data, length);
        cudaStreamSynchronize(stream);
        host_process(data, length);    // CPU uses managed data.
        convert<<< 100, 256, 0, stream >>>(out, data, length);
    }
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    cudaFree(data);
}
```

在此示例中，内存分配与流的关联仅建立一次，随后主机与设备即可反复协同访问同一份数据。其代码远比显式在主机与设备间拷贝数据简洁，且能获得相同的执行效果。

其中，`cudaMallocManaged()` 指定了 `cudaMemAttachHost` 标志，创建的分配在初始状态下对设备端执行不可见（而默认分配会对所有流上的所有 GPU 核函数全局可见）。这确保了在“分配内存”与“将内存绑定到私有流”之间的时间窗口内，不会与其他线程的 GPU 执行发生意外交互。

如果不加此标志，只要此时恰好有另一个线程启动的核函数正在 GPU 上运行，新分配的内存就会被判定为“正被 GPU 使用”，从而导致当前线程在将其显式绑定到私有流之前无法从 CPU 安全访问该内存。因此，为了保证多线程之间的安全独立性，分配时应当显式指定 `cudaMemAttachHost` 标志。

另一种替代方案是在所有线程完成流关联之后放置一个进程级全局屏障（barrier），确保所有线程在任何核函数启动前都已建立数据/流关联，从而消除竞争冒险；同时在销毁流之前还需要第二个全局屏障，因为销毁流会导致相关分配恢复为默认的全局可见性。`cudaMemAttachHost` 标志的存在既简化了编程，也解决了许多场景中无法插入全局屏障的问题。

#### 4.1.3.3.4. 流关联统一内存的数据搬运规则

在 `concurrentManagedAccess` 未置位（值为 `0`）的设备上，`Memcpy()` / `Memset()` 作用于流关联统一内存时遵循以下特定规则：

- 若指定 `cudaMemcpyHostTo*` 且源数据为统一内存：当该内存在拷贝流中对主机一致可访问（1）时，从主机侧访问；否则从设备侧访问。当指定 `cudaMemcpy*ToHost` 且目的数据为统一内存时，适用相同规则。
- 若指定 `cudaMemcpyDeviceTo*` 且源数据为统一内存：将从设备侧访问。源数据必须在拷贝流中对设备一致可访问（2），否则返回错误。当指定 `cudaMemcpy*ToDevice` 且目的数据为统一内存时，适用相同规则。
- 若指定 `cudaMemcpyDefault`：如果统一内存在拷贝流中无法对设备一致可访问（2），或者数据的首选位置（preferred location）为 `cudaCpuDeviceId` 且在拷贝流中对主机一致可访问（1），则从主机侧访问；否则从设备侧访问。
- 对统一内存使用 `cudaMemset*()` 时，该数据必须在 `cudaMemset()` 所用流中对设备一致可访问（2），否则返回错误。
- 当 `cudaMemcpy*` 或 `cudaMemset*` 从设备侧访问数据时，该操作所在的流在 GPU 上被视为处于活动状态。在此期间，若 GPU 的 `concurrentManagedAccess` 属性为 `0`，CPU 访问任何与该流关联或具有全局可见性的数据都将导致段错误。程序必须适当同步，确保操作完成后再从 CPU 访问关联数据。

上述条款中两个关键条件的定义如下：

- **（1）在给定流中对主机一致可访问**：指该内存既不具有全局可见性，也未关联到该给定流。
- **（2）在给定流中对设备一致可访问**：指该内存要么具有全局可见性，要么已关联到该给定流。

## 4.1.4. 性能提示（Performance Hints）

性能提示允许程序员向 CUDA 运行时提供关于统一内存使用模式的更多先验信息。CUDA 利用这些提示更高效地管理内存并提升应用程序性能。**性能提示绝不影响应用程序的正确性，仅影响运行性能。**

<div class="callout" markdown="1">

**说明**：仅当性能提示确实能带来性能收益时，应用程序才应使用统一内存性能提示。

</div>

性能提示可用于任何统一内存分配（包括 CUDA 托管内存）。在具备完整 CUDA 统一内存支持的系统上，性能提示同样可应用于所有系统分配内存。

### 4.1.4.1. 数据预取（Data Prefetching）

`cudaMemPrefetchAsync` 是一个流有序（stream-ordered）异步 API，可将指定数据迁移至更靠近目标处理器的物理位置。数据在预取过程中依然可以被访问。迁移操作在流中所有先前操作完成后才会开始，并在该流中任何后续操作开始前完成。

```cpp
cudaError_t cudaMemPrefetchAsync(const void *devPtr,
                                 size_t count,
                                 struct cudaMemLocation location,
                                 unsigned int flags,
                                 cudaStream_t stream=0);
```

当给定 `stream` 中的预取任务执行时，包含 `[devPtr, devPtr + count)` 的内存区域会被迁移至目标位置：若 `location.type` 为 `cudaMemLocationTypeDevice`，则迁移至 `location.id` 对应的设备；若为 `cudaMemLocationTypeHost`，则迁移至 CPU。关于 `flags` 的详细信息，请参阅当前版本的 CUDA Runtime API 文档。

请看下面这个简洁的代码示例：

**系统分配器（System Allocator）**

```cpp
void test_prefetch_sam(const cudaStream_t& s) {
  // initialize data on CPU
  char *data = (char*)malloc(dataSizeBytes);
  init_data(data, dataSizeBytes);                                     
  cudaMemLocation location = {.type = cudaMemLocationTypeDevice, .id = myGpuId};

  // encourage data to move to GPU before use
  const unsigned int flags = 0;
  cudaMemPrefetchAsync(data, dataSizeBytes, location, flags, s);      

  // use data on GPU
  const unsigned num_blocks = (dataSizeBytes + threadsPerBlock - 1) / threadsPerBlock;
  mykernel<<<num_blocks, threadsPerBlock, 0, s>>>(data, dataSizeBytes);  

  // encourage data to move back to CPU
  location = {.type = cudaMemLocationTypeHost};
  cudaMemPrefetchAsync(data, dataSizeBytes, location, flags, s);      
  
  cudaStreamSynchronize(s);

  // use data on CPU
  use_data(data, dataSizeBytes);                                      
  free(data);
}
```

**托管内存（Managed）**

```cpp
void test_prefetch_managed(const cudaStream_t& s) {
  // initialize data on CPU
  char *data;
  cudaMallocManaged(&data, dataSizeBytes);
  init_data(data, dataSizeBytes);                                     
  cudaMemLocation location = {.type = cudaMemLocationTypeDevice, .id = myGpuId};

  // encourage data to move to GPU before use
  const unsigned int flags = 0;
  cudaMemPrefetchAsync(data, dataSizeBytes, location, flags, s);

  // use data on GPU
  const unsigned num_blocks = (dataSizeBytes + threadsPerBlock - 1) / threadsPerBlock;
  mykernel<<<num_blocks, threadsPerBlock, 0, s>>>(data, dataSizeBytes); 

  // encourage data to move back to CPU
  location = {.type = cudaMemLocationTypeHost};
  cudaMemPrefetchAsync(data, dataSizeBytes, location, flags, s); 

  cudaStreamSynchronize(s);

  // use data on CPU
  use_data(data, dataSizeBytes);
  cudaFree(data);
}
```

### 4.1.4.2. 数据使用提示（Data Usage Hints）

当多个处理器同时访问同一数据时，可使用 `cudaMemAdvise` 向系统提示 `[devPtr, devPtr + count)` 范围内的数据将如何被访问：

```cpp
cudaError_t cudaMemAdvise(const void *devPtr,
                          size_t count,
                          enum cudaMemoryAdvise advice,
                          struct cudaMemLocation location);
```

其中，`advice` 参数可取以下值：

- **`cudaMemAdviseSetReadMostly`**：表示该数据主要被读取、仅偶尔被写入。总体而言，它允许在该内存区域上以写入带宽为代价换取更高的读取带宽。
- **`cudaMemAdviseSetPreferredLocation`**：为数据设置首选驻留位置为指定设备的物理内存。该提示鼓励系统将数据保留在首选位置，但并不提供绝对保证。将 `location.type` 设为 `cudaMemLocationTypeHost` 可将首选位置设为 CPU 内存。其他提示（例如 `cudaMemPrefetchAsync`）可能会覆盖此提示，使内存从首选位置迁出。
- **`cudaMemAdviseSetAccessedBy`**：在部分系统上，在某个处理器实际访问数据之前预先建立内存映射有助于提升性能。该提示告知系统：当 `location.type` 为 `cudaMemLocationTypeDevice` 时，该数据将被 `location.id` 频繁访问，使系统能够假定预先创建映射是划算的。该提示本身并不指明数据应驻留在何处，但可与 `cudaMemAdviseSetPreferredLocation` 配合使用以同时指定驻留位置。在硬件一致性系统上，该提示还会开启访问计数器迁移（参见第 4.1.1.2.8 节“访问计数器迁移”）。

每一项提示均可通过对应的取消值予以清除：`cudaMemAdviseUnsetReadMostly`、`cudaMemAdviseUnsetPreferredLocation` 以及 `cudaMemAdviseUnsetAccessedBy`。

以下示例展示了如何使用 `cudaMemAdvise`（搭配 `cudaMemPrefetchAsync` 在多 GPU 读多写少场景中触发只读复制而非迁移）：

```cpp
static const int maxDevices = 1;
static const int maxOuterLoopIter = 3;
static const int maxInnerLoopIter = 4;
```

**系统分配器（System Allocator）**

```cpp
void test_advise_sam(cudaStream_t stream) {
  char *dataPtr;
  size_t dataSize = 64 * threadsPerBlock;  // 16 KiB
  
  // Allocate memory using malloc or cudaMallocManaged
  dataPtr = (char*)malloc(dataSize);

  // Set the advice on the memory region
  cudaMemLocation loc = {.type = cudaMemLocationTypeDevice, .id = myGpuId};
  cudaMemAdvise(dataPtr, dataSize, cudaMemAdviseSetReadMostly, loc);

  int outerLoopIter = 0;
  while (outerLoopIter < maxOuterLoopIter) {
    // The data is written by the CPU each outer loop iteration
    init_data(dataPtr, dataSize);

    // The data is made available to all GPUs by prefetching.
    // Prefetching here causes read duplication of data instead
    // of data migration
    cudaMemLocation location;
    location.type = cudaMemLocationTypeDevice;
    for (int device = 0; device < maxDevices; device++) {
      location.id = device;
      const unsigned int flags = 0;
      cudaMemPrefetchAsync(dataPtr, dataSize, location, flags, stream);
    }

    // The kernel only reads this data in the inner loop
    int innerLoopIter = 0;
    while (innerLoopIter < maxInnerLoopIter) {
      mykernel<<<32, threadsPerBlock, 0, stream>>>((const char *)dataPtr, dataSize);
      innerLoopIter++;
    }
    outerLoopIter++;
  }

  free(dataPtr);
}
```

**托管内存（Managed）**

```cpp
void test_advise_managed(cudaStream_t stream) {
  char *dataPtr;
  size_t dataSize = 64 * threadsPerBlock;  // 16 KiB

  // Allocate memory using cudaMallocManaged
  // (malloc may be used on systems with full CUDA Unified memory support)
  cudaMallocManaged(&dataPtr, dataSize);

  // Set the advice on the memory region
  cudaMemLocation loc = {.type = cudaMemLocationTypeDevice, .id = myGpuId};
  cudaMemAdvise(dataPtr, dataSize, cudaMemAdviseSetReadMostly, loc);

  int outerLoopIter = 0;
  while (outerLoopIter < maxOuterLoopIter) {
    // The data is written by the CPU each outer loop iteration
    init_data(dataPtr, dataSize);

    // The data is made available to all GPUs by prefetching.
    // Prefetching here causes read duplication of data instead
    // of data migration
    cudaMemLocation location;
    location.type = cudaMemLocationTypeDevice;
    for (int device = 0; device < maxDevices; device++) {
      location.id = device;
      const unsigned int flags = 0;
      cudaMemPrefetchAsync(dataPtr, dataSize, location, flags, stream);
    }

    // The kernel only reads this data in the inner loop
    int innerLoopIter = 0;
    while (innerLoopIter < maxInnerLoopIter) {
      mykernel<<<32, threadsPerBlock, 0, stream>>>((const char *)dataPtr, dataSize);
      innerLoopIter++;
    }
    outerLoopIter++;
  }
  
  cudaFree(dataPtr);
}
```

### 4.1.4.3. 内存丢弃（Memory Discarding）

`cudaMemDiscardBatchAsync` API 允许应用程序通知 CUDA 运行时：指定内存范围内的现有内容不再有效。统一内存驱动会因缺页迁移或为支持显存超额订阅而进行的页驱逐（memory evictions）执行自动内存传输，其中部分自动传输往往是冗余的，会严重拉低性能。将地址范围标记为“丢弃（discard）”即可告知统一内存驱动：应用程序已经消费完该区域的内容，因此在后续预取或为其他分配腾出空间而驱逐页面时，无需再迁移保留原有数据。在丢弃之后、未经后续写入或预取而直接读取该页将返回不确定值（indeterminate value）；而在丢弃操作之后的任何新写入都保证能被后续读取观测到。对正在被丢弃的地址范围执行并发访问或并发预取将导致未定义行为。

```cpp
cudaError_t cudaMemDiscardBatchAsync(void **dptrs,
                                    size_t *sizes,
                                    size_t count,
                                    unsigned long long flags,
                                    cudaStream_t stream);
```

该函数对由 `dptrs` 与 `sizes` 数组指定的若干地址范围执行批量内存丢弃。两个数组的长度均必须等于 `count`，且每个内存范围都必须指向通过 `cudaMallocManaged` 分配或通过 `__managed__` 声明的托管内存。

`cudaMemDiscardAndPrefetchBatchAsync` API 将丢弃操作与预取操作融为一体。调用 `cudaMemDiscardAndPrefetchBatchAsync` 在语义上等价于先调用 `cudaMemDiscardBatchAsync` 再调用 `cudaMemPrefetchBatchAsync`，但执行效率更高。当应用程序需要某块内存位于目标处理器上、但并不需要保留其原有内容时，该接口尤为有用。

```cpp
cudaError_t cudaMemDiscardAndPrefetchBatchAsync(void **dptrs,
                                               size_t *sizes,
                                               size_t count,
                                               struct cudaMemLocation *prefetchLocs,
                                               size_t *prefetchLocIdxs,
                                               size_t numPrefetchLocs,
                                               unsigned long long flags,
                                               cudaStream_t stream);
```

其中，`prefetchLocs` 数组指定预取的目标位置列表，`prefetchLocIdxs` 则指示每个目标位置适用于批次中的哪些操作范围。例如，若一个批次包含 10 个操作，其中前 6 个需预取至第一个目标位置、后 4 个需预取至第二个目标位置，则 `numPrefetchLocs` 为 `2`，`prefetchLocIdxs` 为 `{0, 6}`，`prefetchLocs` 中存放这两个目标位置。

**重要注意事项：**

- 在丢弃后若未经过后续写入或预取即读取该范围，将返回不确定值；
- 丢弃状态可通过向该范围写入数据，或调用 `cudaMemPrefetchAsync` 对其执行预取来撤销；
- 与丢弃操作并发发生的任何读、写或预取均会导致未定义行为；
- 所有涉及的设备都必须满足 `cudaDevAttrConcurrentManagedAccess` 为非零值。

### 4.1.4.4. 查询托管内存的数据使用属性

程序可使用以下 API 查询通过 `cudaMemAdvise` 或 `cudaMemPrefetchAsync` 赋予 CUDA 托管内存范围的属性：

```cpp
cudaMemRangeGetAttribute(void *data,
                         size_t dataSize,
                         enum cudaMemRangeAttribute attribute,
                         const void *devPtr,
                         size_t count);
```

该函数查询起始于 `devPtr`、长度为 `count` 字节的内存范围属性。该内存范围必须指向通过 `cudaMallocManaged` 分配或通过 `__managed__` 声明的托管内存。支持查询的属性包括：

- **`cudaMemRangeAttributeReadMostly`**：若整个内存范围均设置了 `cudaMemAdviseSetReadMostly` 属性，则返回 `1`，否则返回 `0`。
- **`cudaMemRangeAttributePreferredLocation`**：若整个内存范围的首选位置均为同一处理器，则返回对应的 GPU 设备 ID 或 `cudaCpuDeviceId`；否则返回 `cudaInvalidDeviceId`。应用程序可利用此查询 API，根据托管指针的首选位置属性决定经由 CPU 还是 GPU 暂存数据。请注意，查询时刻内存范围的实际物理驻留位置可能与首选位置不同。
- **`cudaMemRangeAttributeAccessedBy`**：返回对该内存范围设置了 `cudaMemAdviseSetAccessedBy` 提示的设备列表。
- **`cudaMemRangeAttributeLastPrefetchLocation`**：返回最近一次通过 `cudaMemPrefetchAsync` 显式预取该内存范围的目标位置。注意该值仅反映应用程序最后一次请求预取的目标，并不表示该预取操作已经完成甚至已经开始。
- **`cudaMemRangeAttributePreferredLocationType`**：返回首选位置的位置类型，取值为以下枚举之一：
  - `cudaMemLocationTypeDevice`：范围内所有页的首选位置均为同一块 GPU；
  - `cudaMemLocationTypeHost`：范围内所有页的首选位置均为 CPU；
  - `cudaMemLocationTypeHostNuma`：范围内所有页的首选位置均为同一主机 NUMA 节点 ID；
  - `cudaMemLocationTypeInvalid`：并非所有页具有相同的首选位置，或部分页根本未设置首选位置。
- **`cudaMemRangeAttributePreferredLocationId`**：当对同一地址范围查询 `cudaMemRangeAttributePreferredLocationType` 返回 `cudaMemLocationTypeDevice` 时，返回对应的设备序号；当首选位置类型为 Host NUMA 节点时，返回对应的主机 NUMA 节点 ID；其他情况下该 ID 应被忽略。
- **`cudaMemRangeAttributeLastPrefetchLocationType`**：返回范围内所有页最近一次通过 `cudaMemPrefetchAsync` 显式预取的目标位置类型，取值为：
  - `cudaMemLocationTypeDevice`：范围内所有页均被预取到了同一块 GPU；
  - `cudaMemLocationTypeHost`：范围内所有页均被预取到了 CPU；
  - `cudaMemLocationTypeHostNuma`：范围内所有页均被预取到了同一主机 NUMA 节点 ID；
  - `cudaMemLocationTypeInvalid`：并非所有页被预取到了同一位置，或部分页从未被预取过。
- **`cudaMemRangeAttributeLastPrefetchLocationId`**：当对同一地址范围查询 `cudaMemRangeAttributeLastPrefetchLocationType` 返回 `cudaMemLocationTypeDevice` 时，为有效设备序号；若返回 `cudaMemLocationTypeHostNuma`，则为有效主机 NUMA 节点 ID；其他情况下该 ID 应被忽略。

此外，还可使用对应的 `cudaMemRangeGetAttributes` 函数一次性查询多个属性。

### 4.1.4.5. GPU 内存超额订阅（GPU Memory Oversubscription）

统一内存允许应用程序对系统中任意单个处理器的物理内存进行**超额订阅（oversubscribe）**：换言之，应用程序可以分配并共享大于系统中任何单个处理器物理内存容量的数组，从而在不显著增加编程模型复杂度的前提下，实现超出单卡显存容量的核外数据集（out-of-core datasets）处理等高级工作负载。
