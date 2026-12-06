// Bespoke Interactive Labs for NVIDIA CUDA Programming Guide
(function () {
  const REGISTRY = {
    'cuda-occupancy-calc'(el) {
      const ARCHS = {
        sm80: { name: 'Ampere A100 (sm_80)', maxWarps: 64, maxBlocks: 32, maxRegs: 65536, maxSmem: 164 },
        sm90: { name: 'Hopper H100 (sm_90)', maxWarps: 64, maxBlocks: 32, maxRegs: 65536, maxSmem: 228 },
        sm100: { name: 'Blackwell B200 (sm_100)', maxWarps: 64, maxBlocks: 32, maxRegs: 65536, maxSmem: 228 }
      };
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互计算器 · CUDA SM 占用率（Occupancy）四重硬件约束模拟器</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>GPU 架构</span><span class="w-val" data-va>sm_90</span></span>
            <select data-a>
              <option value="sm80">Ampere A100 (sm_80 · 164 KB SMEM)</option>
              <option value="sm90" selected>Hopper H100 (sm_90 · 228 KB SMEM)</option>
              <option value="sm100">Blackwell B200 (sm_100 · 228 KB SMEM)</option>
            </select>
          </label>
          <label class="w-field"><span class="w-field-row"><span>每块线程数 (blockDim)</span><span class="w-val" data-vb>256</span></span><input type="range" min="32" max="1024" step="32" value="256" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>每线程寄存器数 (Regs/Thread)</span><span class="w-val" data-vr>64</span></span><input type="range" min="16" max="255" step="8" value="64" data-r /></label>
          <label class="w-field"><span class="w-field-row"><span>每块共享内存 (Shared Mem KB)</span><span class="w-val" data-vs>32 KB</span></span><input type="range" min="0" max="228" step="4" value="32" data-s /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div class="w-note" data-note></div>
      `;
      const aEl = el.querySelector('[data-a]'), bEl = el.querySelector('[data-b]'), rEl = el.querySelector('[data-r]'), sEl = el.querySelector('[data-s]');
      const va = el.querySelector('[data-va]'), vb = el.querySelector('[data-vb]'), vr = el.querySelector('[data-vr]'), vs = el.querySelector('[data-vs]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]'), note = el.querySelector('[data-note]');

      function draw() {
        const arch = ARCHS[aEl.value];
        const b = +bEl.value, r = +rEl.value, s = +sEl.value;
        va.textContent = aEl.value; vb.textContent = `${b} (${b / 32} warps)`; vr.textContent = `${r}`; vs.textContent = `${s} KB`;
        const warpsPerBlock = Math.ceil(b / 32);
        // Hardware allocation granularity: 256 regs per warp
        const regsPerWarp = Math.ceil((r * 32) / 256) * 256;
        const regsPerBlock = regsPerWarp * warpsPerBlock;
        const limWarp = Math.floor(arch.maxWarps / warpsPerBlock);
        const limBlock = arch.maxBlocks;
        const limReg = regsPerBlock > 0 ? Math.floor(arch.maxRegs / regsPerBlock) : arch.maxBlocks;
        const limSmem = s > 0 ? Math.floor(arch.maxSmem / s) : arch.maxBlocks;
        const activeBlocks = Math.min(limWarp, limBlock, limReg, limSmem);
        const activeWarps = activeBlocks * warpsPerBlock;
        const occ = (activeWarps / arch.maxWarps) * 100;

        const caps = [
          { n: 'Warp 上限', v: limWarp },
          { n: '寄存器限制', v: limReg },
          { n: 'Shared Mem 限制', v: limSmem },
          { n: '硬件 Block 上限', v: limBlock }
        ];
        const bottleneck = caps.filter(c => c.v === activeBlocks).map(c => c.n).join(' / ');
        badge.textContent = `Occupancy ${occ.toFixed(1)}% · ${activeBlocks} Blocks/SM`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">活跃 Warps / SM</div><div class="w-kpi-val" style="color:var(--primary)">${activeWarps} / ${arch.maxWarps}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">寄存器约束上限</div><div class="w-kpi-val">${limReg} blks</div></div>
          <div class="w-kpi"><div class="w-kpi-label">SMEM 约束上限</div><div class="w-kpi-val">${limSmem} blks</div></div>
          <div class="w-kpi"><div class="w-kpi-label">当前限制瓶颈</div><div class="w-kpi-val" style="font-size:0.82rem;color:var(--warning)">${bottleneck}</div></div>
        `;
        note.textContent = `${arch.name}：每 Warp 寄存器按 256 粒度对齐，当前每 Block 实际消耗 ${(regsPerBlock / 1024).toFixed(1)}K 寄存器与 ${s} KB Shared Memory。注意高 Occupancy 并非唯一目标，寄存器分块或大 Tile 往往在 25%–50% 占用率下即可饱和算力。`;
      }
      [aEl, bEl, rEl, sEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'cuda-memory-hierarchy'(el) {
      const SPACES = [
        { k: 'reg', name: 'Registers / Local', scope: '单线程私有', lat: '~1 cycle', bw: '最高 (~数十 TB/s 聚合)', api: '自动局部变量 / 寄存器溢出入 Local (L1/L2)', note: '每 SM 固定 65,536 个 32-bit 寄存器；动态索引数组或超限时溢出至 Local Memory（物理位于 HBM，经 L1/L2 缓存）。' },
        { k: 'smem', name: 'Shared Memory', scope: 'Thread Block (CTA) 共享', lat: '~20–30 cycles', bw: '极高 (32 Banks × 4B/cycle)', api: '__shared__ / extern __shared__', note: '与 L1 共享片上 SRAM（Hopper/Blackwell 最高 228 KB/SM）；支持线程块内通信与显式数据复用，须防 32-Bank 冲突。' },
        { k: 'dsmem', name: 'Distributed SMEM', scope: 'Thread Block Cluster (sm_90+)', lat: '~50–100 cycles', bw: 'SM-to-SM 专用高速互联', api: 'cluster.map_shared_rank() / TMA Multicast', note: 'Hopper/Blackwell 新增层级：同 Cluster 内不同 SM 上的 CTA 可直接读写彼此的 Shared Memory，绕过 L2/HBM。' },
        { k: 'l2', name: 'L2 Cache (含持久化)', scope: '全 GPU 共享', lat: '~200 cycles', bw: '数 TB/s–12 TB/s', api: 'cudaAccessPolicyWindow (持久化窗口)', note: '全芯片统一一致性缓存；CUDA 支持将高频复用数据（如小权重或热点表）钉在 L2 持久化区域（L2 Cache Control）。' },
        { k: 'hbm', name: 'Global Memory (HBM)', scope: '全 GPU / 多卡 NVLink', lat: '~400–600 cycles', bw: '2–8 TB/s (A100→B200)', api: 'cudaMalloc / cudaMallocAsync / cuMemMap', note: '大容量主显存；必须保证同 Warp 32 线程访问落在连续 32B/128B Sector 内以实现 Coalescing（合并访存）。' },
        { k: 'um', name: 'Unified / System Memory', scope: 'CPU + 全 GPU 统一虚拟地址', lat: '按需页迁移 / 硬件一致性 (GH200)', api: 'cudaMallocManaged / 系统 malloc (ATS/HMM)', note: '支持零拷贝或按页自动迁移；在 Grace Hopper (NVLink-C2C) 上支持硬件缓存一致性直访主机内存与 EGM 扩展显存。' }
      ];
      let cur = 'smem';
      function render() {
        const s = SPACES.find(x => x.k === cur) || SPACES[1];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互图谱 · CUDA 内存层级、硬件作用域与分配接口对照</div>
            <span class="w-badge">${s.scope}</span>
          </div>
          <div class="w-btn-group" style="margin:0.4rem 0 0.75rem;">${SPACES.map(x => `<button type="button" class="w-btn ${x.k===cur?'active':''}" data-k="${x.k}">${x.name}</button>`).join('')}</div>
          <div class="w-kpis">
            <div class="w-kpi"><div class="w-kpi-label">访问延迟量级</div><div class="w-kpi-val" style="color:var(--primary);font-size:0.84rem;">${s.lat}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">带宽特征</div><div class="w-kpi-val" style="font-size:0.84rem;">${s.bw}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">典型编程接口</div><div class="w-kpi-val" style="font-size:0.8rem;">${s.api}</div></div>
          </div>
          <div class="w-note">${s.note}</div>
        `;
        el.querySelectorAll('[data-k]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.k; render(); }));
      }
      render();
    },

    'cuda-stream-graph-sim'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互计算器 · CUDA Streams 逐个发射 vs CUDA Graphs 批量提交加速比</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>单步微内核数量 N</span><span class="w-val" data-vn>120 kernels</span></span><input type="range" min="10" max="400" step="10" value="120" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>单核 GPU 执行耗时 (μs)</span><span class="w-val" data-vg>4 μs</span></span><input type="range" min="1" max="40" step="1" value="4" data-g /></label>
          <label class="w-field"><span class="w-field-row"><span>CPU 单次 Launch 开销 (μs)</span><span class="w-val" data-vc>8 μs</span></span><input type="range" min="2" max="20" step="1" value="8" data-c /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div class="w-note" data-note></div>
      `;
      const nEl = el.querySelector('[data-n]'), gEl = el.querySelector('[data-g]'), cEl = el.querySelector('[data-c]');
      const vn = el.querySelector('[data-vn]'), vg = el.querySelector('[data-vg]'), vc = el.querySelector('[data-c]');
      const vcLabel = el.querySelector('[data-vc]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]'), note = el.querySelector('[data-note]');

      function draw() {
        const N = +nEl.value, tGpu = +gEl.value, tCpu = +cEl.value;
        vn.textContent = `${N} kernels`; vg.textContent = `${tGpu} μs`; vcLabel.textContent = `${tCpu} μs`;
        const eagerMs = (Math.max(N * tCpu, N * tGpu) + Math.min(tCpu, tGpu)) / 1000;
        const graphLaunchOverhead = 15; // single host submission ~15 us + ~0.6 us device dispatch/node
        const graphMs = (graphLaunchOverhead + N * Math.max(tGpu, 0.8)) / 1000;
        const speedup = eagerMs / graphMs;
        const launchBound = tCpu > tGpu;
        badge.textContent = launchBound ? `CPU 发射受限 · Graph 加速 ${speedup.toFixed(2)}×` : `GPU 计算主导 · Graph 加速 ${speedup.toFixed(2)}×`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">传统 Stream 逐次发射</div><div class="w-kpi-val">${eagerMs.toFixed(3)} ms</div></div>
          <div class="w-kpi"><div class="w-kpi-label">CUDA Graph 单次提交</div><div class="w-kpi-val" style="color:var(--success)">${graphMs.toFixed(3)} ms</div></div>
          <div class="w-kpi"><div class="w-kpi-label">端到端延迟加速比</div><div class="w-kpi-val" style="color:var(--primary)">${speedup.toFixed(2)}×</div></div>
          <div class="w-kpi"><div class="w-kpi-label">系统瓶颈诊断</div><div class="w-kpi-val" style="font-size:0.82rem;">${launchBound ? 'CPU Launch-Bound' : 'GPU Compute/Mem-Bound'}</div></div>
        `;
        note.textContent = launchBound
          ? `当单核 GPU 执行耗时（${tGpu} μs）低于 CPU 发射开销（${tCpu} μs）时（典型如小 Batch LLM Decode），GPU 大量时间处于空转饥饿状态；CUDA Graph 将 ${N} 个节点合并为一次提交并由硬件直接接力派发。`
          : `当前单核耗时已覆盖 CPU 发射开销，CUDA Graph 仍可消除流同步抖动并与 PDL 协同隐藏核间尾波。`;
      }
      [nEl, gEl, cEl].forEach(i => i.addEventListener('input', draw));
      draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
