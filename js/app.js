/* ==========================================================================
   Edge VLA Co-Design & Benchmark Lab - Application Controller
   ========================================================================== */

(function () {
  'use strict';

  const STORAGE_THEME_KEY = 'edge_vla_lab_theme';
  const STORAGE_CUSTOM_RUNS_KEY = 'edge_vla_lab_custom_runs';

  let DATA = null;

  const state = {
    activeTab: 'overview',
    hwId: 'thor_t4000',
    modelId: 'pi05_libero',
    targetFps: 4.0,
    cameras: 3,
    horizon: 10,
    denoiseSteps: 10,
    visionPrec: 'fp8',
    vlmPrec: 'nvfp4',
    expertPrec: 'fp8',
    runtime: 'trt',
    cudaGraph: true,
    useMeasuredBw: true,
    rosReserveGB: 2.5,
    computeEffOverride: false,
    computeEff: 0.28,
    bwEffOverride: false,
    bwEff: 0.70,
    hwOverride: {
      enabled: false,
      memGB: 64,
      bwGBs: 242,
      fp16Tflops: 150,
      int8Tflops: 300,
      fp4Tflops: 600,
      cpuCores: 12,
      tdpW: 70
    },
    rooflinePrec: 'best_native',
    calMode: 'fit',
    hwScale: null,
    // Table filters & sorting
    fltModel: 'all',
    fltSteps: 'all',
    fltCoreOnly: true,
    fltHw: 'all',
    fltQuant: 'all',
    fltEngine: 'all',
    fltPassOnly: false,
    fltOptChain: false,
    fltSearch: '',
    sortCol: 'totalMs',
    sortAsc: true,
    // Stage breakdown chart filters (hide cloud A800 by default)
    stageHwHidden: { a800_80g: true },
    stageKeyOnly: true,
    // Accuracy tab model
    accModel: 'pi05_bimanual',
    // A/B state
    abMode: 'runs',
    abRunA: 'libero_t4000_fp8_10f',
    abRunB: 'libero_t4000_nvfp4_gateup',
    analyticalSnapshotA: null,
    // Survey filters & sorting
    surveyForm: 'all',
    surveyVendor: 'all',
    surveyVerdict: 'all',
    surveySortCol: null,
    surveySortAsc: false
  };

  function $(id) { return document.getElementById(id); }
  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  function fmt(n, d) {
    if (n === null || n === undefined || Number.isNaN(n)) return '—';
    return Number(n).toFixed(d == null ? 2 : d);
  }

  /* ========================================================================
     Bootstrap Data (fetch ./data/benchmarks.json on HTTP, fallback to data.js)
     ======================================================================== */
  async function loadData() {
    let base = window.VLA_DEFAULT_DATA ? JSON.parse(JSON.stringify(window.VLA_DEFAULT_DATA)) : null;
    if (window.location.protocol.startsWith('http')) {
      try {
        const res = await fetch('./data/benchmarks.json?v=20261230v8', { cache: 'no-cache' });
        if (res.ok) base = await res.json();
      } catch (e) {
        // Fallback silently to embedded window.VLA_DEFAULT_DATA
      }
    }
    if (!base) throw new Error('未能加载基准数据集');

    // Merge locally saved custom runs (if user added any earlier in this browser)
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_CUSTOM_RUNS_KEY) || '[]');
      if (Array.isArray(saved) && saved.length) {
        const existingIds = new Set(base.runs.map(r => r.id));
        saved.forEach(r => { if (!existingIds.has(r.id)) base.runs.push(r); });
      }
    } catch (e) { /* ignore */ }

    DATA = base;
  }

  const PREC_LABELS_BASE = {
    bf16: 'BF16', fp16: 'FP16', fp8: 'FP8', int8: 'INT8', nvfp4: 'NVFP4', w4a16: 'W4A16'
  };

  function updatePrecisionOptions(hw) {
    const ns = (hw && hw.nativeSupport) || {};
    ['sel-prec-vision', 'sel-prec-vlm', 'sel-prec-expert'].forEach(id => {
      const sel = $(id);
      if (!sel) return;
      Array.from(sel.options).forEach(opt => {
        const base = PREC_LABELS_BASE[opt.value] || opt.value.toUpperCase();
        const ok = !!ns[opt.value];
        opt.textContent = ok ? base : `${base} (不支持)`;
      });
    });
  }

  function syncSchemeForHardware(hwId, modelId) {
    const hw = DATA.hardware.find(h => h.id === hwId) || DATA.hardware[0];
    const best = window.VLAEngine.findBestMeasuredRun(DATA.runs, modelId, hw.id);
    if (best) {
      const [pv, pl, pe] = window.VLAEngine.inferPrecisions(best);
      state.visionPrec = pv;
      state.vlmPrec = pl;
      state.expertPrec = pe;
      const cls = window.VLAEngine.implClass(best);
      state.runtime = cls === 'trt' ? ((best.engine || '').indexOf('Hybrid') >= 0 ? 'hybrid' : 'trt') : (cls === 'fused' ? 'hybrid' : 'pytorch');
      state.cudaGraph = !!best.cudaGraph;
    } else {
      const cfg = window.VLAEngine.bestNativeConfig(hw);
      state.visionPrec = cfg.visionPrec;
      state.vlmPrec = cfg.vlmPrec;
      state.expertPrec = cfg.expertPrec;
      state.runtime = (modelId === 'lingbot_vla_v2' || modelId === 'flux3_action') ? 'hybrid' : 'trt';
      state.cudaGraph = true;
    }
    updatePrecisionOptions(hw);
  }

  function findMatchingMeasuredRun(an) {
    const model = an.model;
    const isDefaultInput = state.cameras === model.defaultCameras &&
      state.horizon === model.defaultHorizon &&
      state.denoiseSteps === model.defaultDenoiseSteps &&
      !state.hwOverride.enabled;
    if (!isDefaultInput) return null;
    const targetCls = window.VLAEngine.classFromState(state);
    const candidates = DATA.runs.filter(r => {
      if (r.hwId !== state.hwId || r.modelId !== state.modelId) return false;
      if (r.tag === 'bug' || r.tag === 'antipattern' || !(r.totalMs > 0)) return false;
      const [pv, pl, pe] = window.VLAEngine.inferPrecisions(r);
      if (pv !== state.visionPrec || pl !== state.vlmPrec || pe !== state.expertPrec) return false;
      return window.VLAEngine.implClass(r) === targetCls;
    });
    if (!candidates.length) return null;
    return candidates.slice().sort((a, b) => a.totalMs - b.totalMs)[0];
  }

  function setSidebarOpen(open) {
    const shell = $('app-shell');
    const sb = $('sidebar');
    if (shell) shell.classList.toggle('sidebar-collapsed', !open);
    if (sb) sb.classList.toggle('open', open);
    const txt = $('sidebar-toggle-text');
    if (txt) txt.textContent = open ? '✕ 收起推演参数' : '⚙ 展开推演参数';
  }

  function getModelDefaultSteps(modelId) {
    const m = DATA && DATA.models && DATA.models.find(x => x.id === modelId);
    return m ? m.defaultDenoiseSteps : 10;
  }

  function getRunSteps(r) {
    if (r && typeof r.denoiseSteps === 'number') return r.denoiseSteps;
    return getModelDefaultSteps(r && r.modelId);
  }

  function modelHasMultiSteps(modelId) {
    if (!DATA || !DATA.runs) return false;
    const runs = DATA.runs.filter(r => r.modelId === modelId);
    const stepSet = new Set(runs.map(r => getRunSteps(r)));
    return stepSet.size > 1 || runs.some(r => !!r.archAblation);
  }

  function matchesStepFilter(r, stepFilter) {
    if (!stepFilter || stepFilter === 'all') return true;
    if (stepFilter === 'arch_ablation') return !!r.archAblation;
    const n = Number(stepFilter);
    if (!Number.isFinite(n)) return true;
    if (r.archAblation) return false;
    return getRunSteps(r) === n;
  }

  function stepFilterLabel(stepFilter) {
    if (!stepFilter || stepFilter === 'all') return '全部步数';
    if (stepFilter === 'arch_ablation') return '减视频帧消融';
    return `${stepFilter} 步去噪`;
  }

  function setStepFilter(val) {
    state.fltSteps = val;
    if (state.modelId === 'flux3_action') {
      if (val === '4' || val === '2' || val === '1') {
        state.denoiseSteps = Number(val);
      } else {
        state.denoiseSteps = 4;
      }
    }
    syncInputsFromState();
    renderAll();
  }

  function matchesCoreFilter(r) {
    if (!state.fltCoreOnly) return true;
    return !r.isHistory;
  }

  function renderStepFilterBar() {
    const bar = $('step-filter-bar');
    if (!bar) return;
    if (!modelHasMultiSteps(state.modelId)) {
      bar.classList.add('hidden');
      bar.innerHTML = '';
      return;
    }
    const runsAll = DATA.runs.filter(r => r.modelId === state.modelId);
    const runs = runsAll.filter(matchesCoreFilter);
    const mSpec = DATA.models.find(m => m.id === state.modelId);
    const defSteps = (mSpec && mSpec.defaultDenoiseSteps) || 10;
    const stepVals = Array.from(new Set(runs.filter(r => !r.archAblation).map(r => getRunSteps(r))))
      .filter(n => Number.isFinite(n))
      .sort((a, b) => b - a);
    const archCnt = runs.filter(r => !!r.archAblation).length;
    const histCnt = runsAll.filter(r => !!r.isHistory).length;
    const items = stepVals.map(s => ({
      key: String(s),
      label: s === defSteps ? `${s} 步 (默认)` : `${s} 步`,
      n: runs.filter(r => !r.archAblation && getRunSteps(r) === s).length
    }));
    if (archCnt > 0) items.push({ key: 'arch_ablation', label: '减视频帧消融', n: archCnt });
    items.push({ key: 'all', label: '全部', n: runs.length });
    const filteredItems = items.filter(x => x.n > 0);

    const coreToggle = histCnt > 0
      ? `<span class="stage-filter-sep"></span><button type="button" class="step-pill ${state.fltCoreOnly ? 'active' : ''}" id="btn-toggle-core-only" title="隐藏旧 v1/v2 与优化中间步骤，仅展示核心对比结论">${state.fltCoreOnly ? '仅看核心方案' : '已含历史过程 (+' + histCnt + ')'}</button>`
      : '';

    bar.classList.remove('hidden');
    bar.innerHTML = `<span class="step-filter-label">去噪步数拆分：</span>` + filteredItems.map(it =>
      `<button type="button" class="step-pill ${state.fltSteps === it.key ? 'active' : ''}" data-step-val="${it.key}">${esc(it.label)} <span class="step-cnt">(${it.n})</span></button>`
    ).join('') + coreToggle;
    bar.querySelectorAll('[data-step-val]').forEach(btn => {
      btn.addEventListener('click', () => setStepFilter(btn.dataset.stepVal));
    });
    const btnCore = $('btn-toggle-core-only');
    if (btnCore) {
      btnCore.addEventListener('click', () => {
        state.fltCoreOnly = !state.fltCoreOnly;
        renderAll();
      });
    }
  }

  function applyModelDefaults(modelId) {
    const model = DATA.models.find(m => m.id === modelId);
    if (!model) return;
    state.modelId = model.id;
    state.cameras = model.defaultCameras;
    state.horizon = model.defaultHorizon;
    state.denoiseSteps = model.defaultDenoiseSteps;
    state.fltSteps = modelHasMultiSteps(model.id) ? String(model.defaultDenoiseSteps) : 'all';
    syncSchemeForHardware(state.hwId, model.id);
    state.accModel = model.id === 'lingbot_vla_v2' ? 'lingbot_vla_v2' : (model.id === 'flux3_action' ? 'flux3_action' : 'pi05_bimanual');
    state.fltModel = model.id;
    syncInputsFromState();
  }

  function syncHwOverrideFields() {
    const hw = DATA.hardware.find(h => h.id === state.hwId) || DATA.hardware[0];
    state.hwOverride.memGB = hw.memGB;
    state.hwOverride.bwGBs = hw.bwMeasuredGBs || hw.bwTheoryGBs;
    state.hwOverride.fp16Tflops = hw.tflops.fp16 || 10;
    state.hwOverride.int8Tflops = hw.tflops.int8 || hw.tflops.fp8 || 20;
    state.hwOverride.fp4Tflops = hw.tflops.nvfp4 || 0;
    state.hwOverride.cpuCores = hw.cpuCores;
    state.hwOverride.tdpW = hw.tdpW;

    $('ov-mem').value = state.hwOverride.memGB;
    $('ov-bw').value = state.hwOverride.bwGBs;
    $('ov-fp16').value = state.hwOverride.fp16Tflops;
    $('ov-int8').value = state.hwOverride.int8Tflops;
    $('ov-fp4').value = state.hwOverride.fp4Tflops;
    $('ov-cpu').value = state.hwOverride.cpuCores;
    $('ov-tdp').value = state.hwOverride.tdpW;
  }

  function syncInputsFromState() {
    $('hw-select').value = state.hwId;
    $('inp-target-fps').value = state.targetFps;
    $('val-target-fps').textContent = `${state.targetFps.toFixed(1)} FPS (${Math.round(1000 / state.targetFps)}ms)`;
    $('inp-cameras').value = state.cameras;
    $('val-cameras').textContent = `${state.cameras} 路`;
    $('inp-steps').value = state.denoiseSteps;
    $('val-steps').textContent = `${state.denoiseSteps} 步`;
    $('inp-horizon').value = state.horizon;
    $('val-horizon').textContent = `${state.horizon} 步`;
    $('sel-prec-vision').value = state.visionPrec;
    $('sel-prec-vlm').value = state.vlmPrec;
    $('sel-prec-expert').value = state.expertPrec;
    $('sel-runtime').value = state.runtime;
    $('chk-cuda-graph').checked = state.cudaGraph;
    $('sel-cal-mode').value = state.calMode;
    if ($('flt-model')) $('flt-model').value = state.fltModel;
    if ($('flt-steps')) $('flt-steps').value = state.fltSteps;
    $('chk-measured-bw').checked = state.useMeasuredBw;
    $('inp-ros-reserve').value = state.rosReserveGB;
    $('val-ros-reserve').textContent = `${state.rosReserveGB.toFixed(1)} GB`;

    // Sync active pills
    document.querySelectorAll('#model-pills .pill-tab').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.modelId === state.modelId);
    });
    document.querySelectorAll('#handson-chips .hw-chip').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.hwId === state.hwId);
    });
    document.querySelectorAll('#acc-model-switch .pill-tab').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.accModel === state.accModel);
    });
  }

  /* ========================================================================
     Populate Static Dropdowns & Pills
     ======================================================================== */
  function populateSelectors() {
    // Hardware dropdown grouped nicely
    const groups = [
      { key: 'handson', label: '★ 手头实测 5 款芯片' },
      { key: 'reference', label: '云端 / 旗舰对照锚点' },
      { key: 'survey', label: '调研候选芯片试算' },
      { key: 'custom', label: '自定义芯片' }
    ];
    const hwSel = $('hw-select');
    const addHw = $('add-hw');
    const fltHw = $('flt-hw');
    hwSel.innerHTML = '';
    addHw.innerHTML = '';
    fltHw.innerHTML = '<option value="all">全部平台</option><option value="handson">仅手头 5 款芯片</option>';

    groups.forEach(g => {
      const items = DATA.hardware.filter(h => h.group === g.key);
      if (!items.length) return;
      const og1 = document.createElement('optgroup');
      og1.label = g.label;
      items.forEach(h => {
        const opt = document.createElement('option');
        opt.value = h.id;
        opt.textContent = h.name;
        og1.appendChild(opt);

        const opt2 = document.createElement('option');
        opt2.value = h.id;
        opt2.textContent = h.name;
        addHw.appendChild(opt2);

        if (g.key === 'handson' || g.key === 'reference') {
          const opt3 = document.createElement('option');
          opt3.value = h.id;
          opt3.textContent = h.shortName;
          fltHw.appendChild(opt3);
        }
      });
      hwSel.appendChild(og1);
    });

    // Model pills & filters
    const modelPills = $('model-pills');
    const fltModel = $('flt-model');
    const addModel = $('add-model');
    modelPills.innerHTML = '';
    fltModel.innerHTML = `<option value="all">全部模型 (${DATA.models.length})</option>`;
    addModel.innerHTML = '';

    DATA.models.forEach(m => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'pill-tab' + (m.id === state.modelId ? ' active' : '');
      btn.dataset.modelId = m.id;
      btn.textContent = m.name;
      btn.addEventListener('click', () => {
        applyModelDefaults(m.id);
        renderAll();
      });
      modelPills.appendChild(btn);

      const o1 = document.createElement('option');
      o1.value = m.id;
      o1.textContent = m.name;
      fltModel.appendChild(o1);

      const o2 = document.createElement('option');
      o2.value = m.id;
      o2.textContent = m.name;
      addModel.appendChild(o2);
    });

    // Hands-on 4 chips quick switcher
    const handsonBox = $('handson-chips');
    handsonBox.innerHTML = '<span style="font-size:0.74rem;color:var(--text-muted);font-weight:600;">手头 5 款：</span>';
    DATA.hardware.filter(h => h.group === 'handson').forEach(h => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'hw-chip' + (h.id === state.hwId ? ' active' : '');
      b.dataset.hwId = h.id;
      b.innerHTML = `<span class="dot" style="background:${h.color}"></span><span>${esc(h.shortName)}</span>`;
      b.addEventListener('click', () => {
        state.hwId = h.id;
        syncSchemeForHardware(state.hwId, state.modelId);
        if (!state.hwOverride.enabled) syncHwOverrideFields();
        syncInputsFromState();
        renderAll();
      });
      handsonBox.appendChild(b);
    });

    populateABRunSelectors();
  }

  function populateABRunSelectors() {
    const selA = $('sel-ab-a');
    const selB = $('sel-ab-b');
    const validRuns = DATA.runs.filter(r => typeof r.totalMs === 'number');
    const buildOpts = (sel, currentVal) => {
      sel.innerHTML = '';
      DATA.models.forEach(m => {
        const og = document.createElement('optgroup');
        og.label = m.name;
        validRuns.filter(r => r.modelId === m.id).forEach(r => {
          const o = document.createElement('option');
          o.value = r.id;
          o.textContent = `${r.platformLabel} | ${r.scheme} (${fmt(r.totalMs, 1)}ms / ${fmt(r.fps, 2)}FPS)`;
          og.appendChild(o);
        });
        sel.appendChild(og);
      });
      if (validRuns.some(r => r.id === currentVal)) sel.value = currentVal;
    };
    buildOpts(selA, state.abRunA);
    buildOpts(selB, state.abRunB);
    state.abRunA = selA.value;
    state.abRunB = selB.value;
  }

  /* ========================================================================
     Render All Active Views
     ======================================================================== */
  function renderAll() {
    renderStepFilterBar();
    const analysis = window.VLAEngine.computeAnalysis(DATA, state);
    const matchedRun = findMatchingMeasuredRun(analysis);
    updatePrecisionOptions(analysis.hw);
    renderTestedSchemeControls(analysis, matchedRun);

    // Update sidebar hints
    $('model-arch-hint').innerHTML =
      `<b>${esc(analysis.model.name)}</b>：活跃参数 <b>${analysis.model.activeParamsB}B</b> (总 ${analysis.model.totalParamsB}B)，当前前缀 <b>P=${analysis.prefixTokens}</b>，单帧算量 <b>${fmt(analysis.totals.flopsT, 3)} TFLOPs</b>，权重访存 <b>${fmt(analysis.totals.weightReadGB, 2)} GB</b>。`;

    $('hw-spec-summary').innerHTML =
      `<b>${esc(analysis.hw.name)}</b><br/>` +
      `架构：${esc(analysis.hw.arch)} ｜ CPU：${esc(analysis.hw.cpu)}<br/>` +
      `带宽：<b>${fmt(analysis.bwGBs, 1)} GB/s</b> (${analysis.bwIsMeasured ? '实测' : '理论'}) ｜ 内存：${analysis.hw.memGB} GB (${analysis.hw.memType})<br/>` +
      `稠密算力：FP16 ${analysis.hw.tflops.fp16 || '—'}T / FP8 ${analysis.hw.tflops.fp8 || '—'}T / INT8 ${analysis.hw.tflops.int8 || '—'}T / FP4 ${analysis.hw.tflops.nvfp4 || '—'}T`;

    $('footer-meta').textContent =
      `1 MAC = 2 FLOPs | 当前红线 ≥ ${state.targetFps.toFixed(1)} FPS (≤ ${Math.round(1000 / state.targetFps)} ms) | 已载入 ${DATA.runs.length} 条实测记录`;

    renderOverview(analysis, matchedRun);
    renderRooflineTab(analysis, matchedRun);
    renderBenchmarksTab(analysis);
    renderResourcesTab(analysis);
    renderAccuracyTab();
    renderMatrixTab(analysis);
  }

  const EXEC_SUMMARIES = {
    pi05_libero: {
      title: 'π0.5 · LIBERO (h=10) 一页结论',
      badge: 'Thor T4000 达标 3.9×',
      body: '<b>Thor T4000</b> 全面过 4 FPS 红线：<code>gateup NVFP4</code> 实测 <b>63.5 ms (15.74 FPS / 57.5W / 4.04 GB)</b> 全能最优，<code>纯 FP8</code> (<b>75.8 ms / 13.2 FPS / Cos 0.9996</b>) 最稳备选；<b>RTX 3090</b> (57.7 ms / 282W) 作台下对照；<b>Orin NX 16G</b> 实测仅 <b>0.95 FPS</b>（慢 Thor 10.5×）已淘汰；<b>香橙派 20T (昇腾 310B1)</b> 全链路实测基线 <b>8.39 s (0.12 FPS)</b>，经两轮 8 项 CANN 深度优化压至 <b>6.80 s 零翻转 (Cos 0.9983)</b> / <b>V2 剪枝 2.68 s (0.37 FPS, AI_CORE 72–81%)</b>，PMU 实锤 <code>mte2=99.9%</code> 访存堵死（有效 2.73T INT8 / 8.29 GB/s），纯矩阵硬底即达 1.79 s，实测淘汰。'
    },
    pi05_bimanual: {
      title: 'π0.5 · 双臂操作任务 A (h=50) 一页结论',
      badge: '58W Thor 快于 274W A800',
      body: '车载 58W <b>Thor T4000</b> 三套 TRT 引擎（<b>68.8–88.4 ms / 11.3–14.5 FPS</b>）端到端全部<b>快于 274W 云端 A800 原版 JAX</b>（91.1 ms）：<code>纯 FP8</code> 长尾最稳（120 帧最差余弦 0.9989），<code>SmoothQuant INT8</code> 护头后均值最贴原版且功耗仅 52.6W；<b>Orin NX 16G</b> 4 块零 PyTorch 免 OOM（8.58 GB），但顶满 25W 仅 <b>0.86 FPS</b>，实测淘汰。'
    },
    lingbot_vla_v2: {
      title: 'LingBot-VLA-V2 · 6B MoE 一页结论',
      badge: '12步 5.98 FPS · 快于 3090 & A800',
      body: '在 50W <b>Thor T4000</b> 上经 Perfetto 定位 37,008 个细碎核并完成 <b>12 步实测优化</b>，端到端从 673.3 ms 压至 <b>167.15 ms (5.98 FPS / 4.03× / 5.11 GB / 8.4 J/帧)</b>，快于云端 <b>A800 BF16 (237 ms)</b> 与桌面 <b>RTX 3090 INT8 (182 ms)</b>；其中 <b>第 9 步全 FP8 融合版</b>（201.5 ms / 4.96 FPS / Cos 0.99961）几乎无损，且端侧 <b>最忙单核 CPU 从 93.9% 降至 6.8%–7.6%</b>（全核均值 1.2%–1.8%，释放 &gt;98% CPU 给 ROS2/SLAM）。'
    },
    flux3_action: {
      title: 'FLUX3-action CoT · 12.7B 世界-动作 DiT 一页结论',
      badge: '4步 688ms 胜3090/4090 · 四框架实测领先',
      body: '与带宽受限的 π0.5 / LingBot 不同，<b>FLUX3-action</b> 单帧算量高达 <b>117.35 TFLOPs</b>（97.3% 在 4 步 DiT，算术强度 <b>2,400 ≫ 549</b>），属<b>算力受限</b>。经 <b>v4 全链路 13 静态图（GPU 活跃度 99.1%–99.4%）+ sm_110a PTX 原生 NVFP4 + SmoothQuant + 零拷贝 cuDNN 9.22 FP8 注意力</b>：Thor <b>4 步近无损全 FP8</b> 压至 <b>1,124 ms</b>；<b>4 步无跳块</b>压至 <b>884 ms（均衡档 GT 1.65°）/ 852 ms（11.16 GB，76.8W 追平亲测 338W 4090 生产版 849 ms）</b>；叠双静态图 <b>DBCache [F,F,C,F]</b> 压至 <b>731.1 ms（敏感块 FP8，GT 1.56°）/ 687.5 ms（全块 1.46 FPS，11.20 GB，胜 4090 生产版 19%，距亲测 393W 4090 极限版 655 ms 仅 +4.9% 且省电 5.1×，4090 极限版峰显存 23.0 GiB 逼近 24G OOM）</b>。在自有 <b>RTX 3090</b> 上跑满同款 <b>v4 融合 Triton INT8 引擎</b>（4 步 <b>940.7 ms / DBCache 758.5 ms / 2 步 496.7 ms / 1 步 279.8 ms</b>），77 W Thor 4 步仍快 10%（能效 <b>5×</b>）；且同机四框架横评全面胜出 <b>TensorRT 10.16</b>、<b>SGLang 1.0.1</b>（2,067 ms）与 <b>Nunchaku v1.2.1</b>。'
    }
  };

  function shortEngineTag(engine) {
    if (!engine) return 'PT';
    if (engine === 'TensorRT') return 'TRT';
    if (engine === 'Hybrid TRT+Triton') return 'TRT+Triton';
    if (engine === 'PyTorch+Triton') return 'PT+Triton';
    if (engine === 'PyTorch+Triton (SVDQuant)') return 'SVDQuant';
    if (engine === 'PyTorch+TE+Triton') return 'PT+TE';
    if (engine === 'SGLang 1.0.1') return 'SGLang';
    if (engine === 'TorchAO') return 'TorchAO';
    if (engine === 'PyTorch') return 'PT';
    return engine;
  }

  function engineBadgeClass(engine) {
    if (!engine) return 'badge-neutral';
    if (engine === 'TensorRT') return 'badge-pass';
    if (engine.indexOf('TRT') >= 0) return 'badge-info';
    if (engine.indexOf('Triton') >= 0) return 'badge-info';
    if (engine.indexOf('SGLang') >= 0 || engine.indexOf('Nunchaku') >= 0) return 'badge-warn';
    if (engine === 'TorchAO') return 'badge-warn';
    return 'badge-neutral';
  }

  function sourceTagPill(sourceTag) {
    if (sourceTag === 'thor_measured' || sourceTag === 'measured') return '<span style="display:inline-block;margin-left:4px;font-size:0.65rem;padding:0 5px;border-radius:4px;background:var(--bg-pass);color:var(--color-pass);border:1px solid var(--border-pass);">亲测</span>';
    if (sourceTag === 'colleague') return '<span style="display:inline-block;margin-left:4px;font-size:0.65rem;padding:0 5px;border-radius:4px;background:var(--bg-warn);color:var(--color-warn);border:1px solid var(--border-warn);">同事汇报</span>';
    if (sourceTag === 'readme_ref') return '<span style="display:inline-block;margin-left:4px;font-size:0.65rem;padding:0 5px;border-radius:4px;background:var(--bg-neutral);color:var(--text-secondary);border:1px solid var(--border-neutral);">README参照</span>';
    return '';
  }

  function renderTestedSchemeControls(an, matchedRun) {
    const chipsEl = $('tested-scheme-chips');
    const statusEl = $('scheme-match-status');
    if (!chipsEl || !statusEl) return;

    // Collect distinct valid real runs for (hwId, modelId)
    const seen = new Set();
    const realRuns = DATA.runs.filter(r => {
      if (r.hwId !== state.hwId || r.modelId !== state.modelId) return false;
      if (r.tag === 'bug' || r.tag === 'antipattern' || !(r.totalMs > 0)) return false;
      const [pv, pl, pe] = window.VLAEngine.inferPrecisions(r);
      const cls = window.VLAEngine.implClass(r);
      const key = `${pv}|${pl}|${pe}|${cls}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    }).sort((a, b) => a.totalMs - b.totalMs);

    if (realRuns.length) {
      chipsEl.innerHTML = realRuns.map(r => {
        const isActive = matchedRun && matchedRun.id === r.id;
        const label = `${shortEngineTag(r.engine)} ${r.quant} (${fmt(r.totalMs, 0)}ms)`;
        return `<button type="button" class="chip-btn ${isActive ? 'active' : ''}" data-load-run="${esc(r.id)}" title="载入已实测方案：${esc(r.scheme)}">${esc(label)}</button>`;
      }).join('');
      chipsEl.querySelectorAll('[data-load-run]').forEach(btn => {
        btn.addEventListener('click', () => {
          const run = DATA.runs.find(x => x.id === btn.dataset.loadRun);
          if (!run) return;
          const [pv, pl, pe] = window.VLAEngine.inferPrecisions(run);
          const cls = window.VLAEngine.implClass(run);
          state.cameras = an.model.defaultCameras;
          state.horizon = an.model.defaultHorizon;
          state.denoiseSteps = an.model.defaultDenoiseSteps;
          state.visionPrec = pv;
          state.vlmPrec = pl;
          state.expertPrec = pe;
          state.runtime = cls === 'trt' ? ((run.engine || '').indexOf('Hybrid') >= 0 ? 'hybrid' : 'trt') : (cls === 'fused' ? 'hybrid' : 'pytorch');
          state.cudaGraph = !!run.cudaGraph;
          syncInputsFromState();
          renderAll();
        });
      });
    } else {
      const cfg = window.VLAEngine.bestNativeConfig(an.hw);
      chipsEl.innerHTML = `<span style="font-size:0.74rem;color:var(--text-muted);">该芯片在此模型下暂无实测记录 · 已默认设为原生最优 <b>${esc(cfg.label)}</b></span>`;
    }

    const unsupported = !an.modules.vision.nativeSupport || !an.modules.vlm.nativeSupport || !an.modules.expert.nativeSupport;
    if (unsupported) {
      statusEl.className = 'scheme-match-box invalid';
      statusEl.innerHTML = `<b>[注意] 含硬件不支持的精度（未实测）</b>：${esc(an.hw.shortName)} 无法原生运行所选精度，右侧已按回退算力做公式推算。`;
    } else if (matchedRun) {
      statusEl.className = 'scheme-match-box matched';
      statusEl.innerHTML = `<b>[已对齐真机实测]</b> ${esc(matchedRun.scheme)}（实测 <b>${fmt(matchedRun.totalMs, 1)} ms / ${fmt(matchedRun.fps, 2)} FPS</b>）`;
    } else if (an.calibration.mode === 'prior') {
      statusEl.className = 'scheme-match-box whatif';
      statusEl.innerHTML = `<b>[先验外推] 暂无实测</b>：${esc(an.hw.shortName)} 尚无分阶段实测，当前数字为经验系数估算量级。`;
    } else {
      statusEl.className = 'scheme-match-box whatif';
      statusEl.innerHTML = `<b>[公式推演] 自定义假设组合（未实测）</b>：精度 / 步数 / 配置已偏离实测方案，当前数字为标定 Cost Model 公式推算值。`;
    }
  }

  /* ------------------------------------------------------------------------
     Tab 1: Overview & 6 Constraints
     ------------------------------------------------------------------------ */
  function renderOverview(an, matchedRun) {
    const summary = EXEC_SUMMARIES[state.modelId];
    const bannerEl = $('exec-summary-banner');
    if (bannerEl && summary) {
      bannerEl.innerHTML = `
        <div class="exec-summary-head">
          <span class="exec-summary-title">${esc(summary.title)}</span>
          <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
            <span class="src-pill src-measured">以下图表均为真机实测汇总</span>
            <span class="badge badge-pass">${esc(summary.badge)}</span>
          </div>
        </div>
        <div class="exec-summary-body">${summary.body}</div>
      `;
    }

    const best = an.bestMeasured;
    const refFps = best ? best.fps : an.totals.estFps;
    const fpsColor = refFps >= state.targetFps ? 'var(--color-pass)' : (refFps >= state.targetFps * 0.7 ? 'var(--color-warn)' : 'var(--color-fail)');
    const memColor = an.totals.memMarginGB < 0 ? 'var(--color-fail)' : (an.totals.memMarginGB < 4 ? 'var(--color-warn)' : 'var(--color-pass)');
    const simPill = an.calibration.mode === 'prior'
      ? '<span class="src-pill src-prior">先验外推</span>'
      : '<span class="src-pill src-model">公式推算</span>';

    const hasMulti = modelHasMultiSteps(state.modelId);
    const stepTag = hasMulti ? ` · ${stepFilterLabel(state.fltSteps)}` : '';

    $('overview-kpis').innerHTML = `
      <div class="kpi-card">
        <div class="kpi-top">
          <span class="kpi-label">${best ? `同芯片同模型最优实测${hasMulti ? ' (' + stepFilterLabel(state.fltSteps) + ')' : ''}` : '当前芯片预估速度 (暂无实测)'}</span>
          ${best ? '<span class="src-pill src-measured">真机实测</span>' : simPill}
        </div>
        <span class="kpi-value" style="color:${fpsColor}">${best ? fmt(best.totalMs, 1) + ' ms' : fmt(an.totals.estTotalMs, 0) + ' ms'} <span style="font-size:0.86rem;">(${fmt(refFps, 2)} FPS)</span></span>
        <span class="kpi-sub">${best ? esc(best.scheme) : 'Roofline 理论下限 ' + fmt(an.totals.idealGpuMs, 1) + ' ms (' + fmt(an.totals.idealFps, 1) + ' FPS)'}</span>
      </div>
      <div class="kpi-card">
        <div class="kpi-top">
          <span class="kpi-label">动作专家访存 &amp; 算术强度</span>
          ${simPill}
        </div>
        <span class="kpi-value" style="color:var(--chart-c3)">${fmt(an.modules.expert.weightReadGB, 2)} GB <span style="font-size:0.86rem;">(AI ${fmt(an.modules.expert.ai, 1)})</span></span>
        <span class="kpi-sub">${state.denoiseSteps} 步去噪占预估耗时 <b>${fmt(an.shares.expertPct, 1)}%</b> · ${an.modules.expert.bound === 'memory' ? '带宽受限' : '算力受限'}</span>
      </div>
      <div class="kpi-card">
        <div class="kpi-top">
          <span class="kpi-label">内存占用 / 可用容量</span>
          ${best && best.memPeakGB ? '<span class="src-pill src-measured">含实测对照</span>' : simPill}
        </div>
        <span class="kpi-value" style="color:${memColor}">${best && best.memPeakGB ? fmt(best.memPeakGB, 2) : fmt(an.totals.totalMemReqGB, 1)} / ${fmt(an.hw.usableMemGB, 0)} GB</span>
        <span class="kpi-sub">${best && best.memPeakGB ? `实测${best.rssOfflineGB ? `核心显存 ${fmt(best.memPeakGB, 2)} GB · 离线 RSS ${fmt(best.rssOfflineGB, 2)} GB` : `峰 ${fmt(best.memPeakGB, 2)} GB`} · 理论推算 ${fmt(an.totals.totalMemReqGB, 1)} GB` : `模型权重 ${fmt(an.totals.weightGB, 2)} GB + 运行时/系统预留`}</span>
      </div>
      <div class="kpi-card">
        <div class="kpi-top">
          <span class="kpi-label">能效与 CPU 占核</span>
          ${best && best.powerW ? '<span class="src-pill src-measured">真机实测</span>' : simPill}
        </div>
        <span class="kpi-value" style="color:var(--chart-c2)">${fmt(an.measuredFpsPerWatt || an.totals.fpsPerWatt, 3)} FPS/W</span>
        <span class="kpi-sub">${best && best.powerW ? `实测 ${fmt(best.powerW, 1)}W` : `预计 ~${fmt(an.totals.estPowerW, 0)}W`}${best && best.cpuCoresUsed != null ? ` · CPU ${fmt(best.cpuCoresUsed, 2)}/${an.hw.cpuCores}核` : ` · ${an.hw.cpuCores}核 CPU`}</span>
      </div>
    `;

    const failCnt = an.constraints.filter(c => c.status === 'fail').length;
    const warnCnt = an.constraints.filter(c => c.status === 'warn').length;
    const passCnt = an.constraints.filter(c => c.status === 'pass').length;
    const matchTag = matchedRun
      ? '<span class="src-pill src-measured">已对齐实测配置</span>'
      : (an.calibration.mode === 'prior' ? '<span class="src-pill src-prior">未实测 · 先验推算</span>' : '<span class="src-pill src-model">假设组合 · 公式推算</span>');
    $('constraints-subtitle').textContent = `当前体检：${an.hw.name} × ${an.model.name}（${state.cameras}路相机 / h=${state.horizon} / ${state.denoiseSteps}步去噪 / 精度 ${an.modules.vision.precLabel}-${an.modules.vlm.precLabel}-${an.modules.expert.precLabel}）`;
    $('constraints-summary-badge').innerHTML =
      `<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">${matchTag}<span class="badge ${failCnt ? 'badge-fail' : (warnCnt ? 'badge-warn' : 'badge-pass')}">${passCnt} PASS · ${warnCnt} WARN · ${failCnt} FAIL</span></div>`;

    $('constraints-grid').innerHTML = an.constraints.map(c => `
      <div class="constraint-card status-${c.status}">
        <div class="c-top">
          <div style="display:flex;align-items:center;gap:6px;">
            <span class="c-code">${c.code}</span>
            <span class="c-name">${esc(c.name)}</span>
          </div>
          <span class="badge badge-${c.status}">${esc(c.badge)}</span>
        </div>
        <div class="c-metrics">
          <span>${esc(c.value)}</span>
          <span class="c-target">目标 / 边界: ${esc(c.target)}</span>
        </div>
        <div class="c-detail">${esc(c.detail)}</div>
      </div>
    `).join('');

    // Pareto & Latency-Power for active model (filtered by active denoising step bucket & core-only toggle for multi-step models)
    const modelRuns = DATA.runs.filter(r => r.modelId === state.modelId && (!hasMulti || (matchesStepFilter(r, state.fltSteps) && matchesCoreFilter(r))));
    $('pareto-title').textContent = `【${an.model.shortName}${stepTag}】帧率 × 余弦精度 × 功耗帕累托气泡图`;
    if ($('lat-power-title')) {
      $('lat-power-title').textContent = `端到端总延迟 & 稳态功耗双栏对比${hasMulti ? '（' + stepFilterLabel(state.fltSteps) + '）' : ''}`;
    }
    if ($('lat-power-desc')) {
      $('lat-power-desc').textContent = hasMulti
        ? `当前仅对比 ${stepFilterLabel(state.fltSteps)} 同口径实测；切换顶部「去噪步数拆分」可查看 4 步 / 2 步 / 1 步 / 减视频帧消融`
        : '横向对比云端 / 3090 / Thor / Orin 在当前模型下的速度与功耗差距';
    }
    window.VLACharts.renderParetoChart($('chart-pareto'), modelRuns, state.targetFps);
    window.VLACharts.renderLatencyPowerChart($('chart-lat-power'), modelRuns, state.targetFps);

    // Engineering findings cards
    const modelFindings = (DATA.engineeringFindings || []).filter(f => !f.models || f.models.indexOf(state.modelId) >= 0);
    $('findings-grid').innerHTML = !modelFindings.length ? '<div class="chart-empty">该模型暂无工程攻关记录</div>' : modelFindings.map(f => `
      <div class="finding-card">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
          <span class="finding-title">${esc(f.title)}</span>
          <span class="badge badge-${f.tone}">${esc(f.badge)}</span>
        </div>
        <p class="finding-body">${esc(f.summary)}</p>
        ${f.links && f.links.length ? `<div class="finding-links">${f.links.map(l => `<a href="${esc(l.url)}" target="_blank" rel="noopener">↗ ${esc(l.label)}</a>`).join('')}</div>` : ''}
      </div>
    `).join('');
  }

  /* ------------------------------------------------------------------------
     Tab 2: Roofline & Cost Model
     ------------------------------------------------------------------------ */
  const CLS_LABEL = { trt: 'TRT 静态图', fused: 'PyTorch+Triton 融合', ptg: 'PyTorch + Graph', pte: 'PyTorch Eager' };
  const HANDSON_IDS = ['thor_t4000', 'agx_orin_64g', 'orin_nx_16g', 'orangepi_aipro_20t', 'rtx_3090'];
  const memo = { val: null, valKey: '', ds: null, dsKey: '' };

  function errClass(e) {
    const a = Math.abs(e);
    return a <= 15 ? 'cell-good' : (a <= 30 ? 'cell-warn' : 'cell-over');
  }
  function plabel(p) { return window.VLAEngine.getPrecisionMeta(p).label; }
  function scaleCell(v) {
    if (v === null) return '<span class="cell-over">&gt; 64×</span>';
    if (v <= 1.0001) return '<span class="cell-good">已达标</span>';
    return `<b>${v.toFixed(2)}×</b>`;
  }

  function nativeState(hw, base) {
    const cfg = window.VLAEngine.bestNativeConfig(hw);
    return Object.assign({}, base, {
      hwId: hw.id, hwOverride: { enabled: false }, hwScale: null,
      visionPrec: cfg.visionPrec, vlmPrec: cfg.vlmPrec, expertPrec: cfg.expertPrec,
      runtime: 'trt', cudaGraph: true, calCls: null, _cfgLabel: cfg.label
    });
  }

  function renderLiveParams(an, matchedRun) {
    const c = an.calibration;
    const m = an.modules;
    const sp = (a) => a ? ` <span style="color:var(--text-muted)">[${fmt(a[0], 2)}–${fmt(a[1], 2)}]</span>` : '';
    const matchBadge = matchedRun
      ? `<span class="badge badge-pass">已对齐实测 (${fmt(matchedRun.totalMs, 1)}ms)</span>`
      : '<span class="badge badge-warn">未实测组合 · 仅公式推算</span>';
    const badge = c.mode === 'fit'
      ? `<div style="display:flex;gap:6px;flex-wrap:wrap;">${matchBadge}<span class="badge badge-info">实测反推 η · ${esc(c.levelLabel)} · n=${c.n}</span></div>`
      : (c.mode === 'manual'
        ? `<div style="display:flex;gap:6px;flex-wrap:wrap;">${matchBadge}<span class="badge badge-info">手动覆写 η</span></div>`
        : `<div style="display:flex;gap:6px;flex-wrap:wrap;">${matchBadge}<span class="badge badge-warn">先验 η · 未标定（外推）</span></div>`);
    $('live-cal-badge').innerHTML = badge;
    $('live-param-subtitle').textContent =
      `${an.hw.name} × ${an.model.name} · ${plabel(state.visionPrec)} / ${plabel(state.vlmPrec)} / ${plabel(state.expertPrec)} · 实现类 ${CLS_LABEL[c.cls] || c.cls}`;

    const peakRow = (k, mod) => `${fmt(mod.peakTflops, 1)} TFLOPS (${esc(mod.precLabel)}${mod.nativeSupport ? '' : ' · 回退'})`;
    const rows = [
      ['B<sub>eff</sub>', '有效内存带宽', `${fmt(an.bwGBs, 1)} GB/s`, an.bwIsMeasured ? '实测 D2D' : '理论峰值（未实测）'],
      ['P<sub>peak</sub>(vis)', '视觉 ViT 稠密峰值', peakRow('v', m.vision), '芯片规格 / 精度'],
      ['P<sub>peak</sub>(vlm)', 'VLM 预填充稠密峰值', peakRow('l', m.vlm), '芯片规格 / 精度'],
      ['P<sub>peak</sub>(exp)', '动作专家稠密峰值', peakRow('e', m.expert), '芯片规格 / 精度'],
      ['AI*', '屋顶线拐点 (vis / vlm / exp)', `${fmt(m.vision.ridgePoint, 0)} / ${fmt(m.vlm.ridgePoint, 0)} / ${fmt(m.expert.ridgePoint, 0)} FLOPs/B`, 'P<sub>peak</sub> / B<sub>eff</sub>'],
      ['AI', '模块算术强度 (vis / vlm / exp)', `${fmt(m.vision.ai, 0)} / ${fmt(m.vlm.ai, 0)} / ${fmt(m.expert.ai, 1)} FLOPs/B`, `专家 ${m.expert.ai < m.expert.ridgePoint ? '<span class="cell-over">&lt; AI* 带宽受限</span>' : '≥ AI* 算力受限'}`],
      ['η<sub>c</sub>', '算力达成率', `<b>${fmt(c.etaC, 3)}</b>${sp(c.spreadC)}`, c.mode === 'fit' ? 'median(η<sub>c,vis</sub>, η<sub>c,vlm</sub>)' : (c.mode === 'manual' ? '侧栏手动' : '先验')],
      ['η<sub>b</sub>', '带宽达成率', `<b>${fmt(c.etaB, 3)}</b>${sp(c.spreadB)}`, c.mode === 'fit' ? 'median(η<sub>b,exp</sub>)' : (c.mode === 'manual' ? '侧栏手动' : '先验')],
      ['T<sub>cpu</sub>', 'CPU 前后处理', `${fmt(an.totals.cpuPrePostMs, 2)} ms`, c.mode === 'fit' ? 'median(T<sub>total</sub> − T<sub>model</sub>)' : '先验'],
      ['T<sub>frame</sub>', '预测单帧延迟 / 帧率', `<b>${fmt(an.totals.estTotalMs, 1)} ms</b> · ${fmt(an.totals.estFps, 2)} FPS`, `Roofline 理想下限 ${fmt(an.totals.idealGpuMs, 1)} ms (${fmt(an.totals.idealFps, 1)} FPS)`]
    ];
    $('table-live-params').innerHTML = `
      <thead><tr><th>符号</th><th>含义</th><th>代入值</th><th>来源</th></tr></thead>
      <tbody>${rows.map(r => `<tr><td class="mono"><b>${r[0]}</b></td><td>${r[1]}</td><td class="mono">${r[2]}</td><td style="color:var(--text-secondary)">${r[3]}</td></tr>`).join('')}</tbody>`;
  }

  function renderBottleneckMatrix(an) {
    const tbl = $('table-bottleneck-matrix');
    if (!tbl) return;
    const chipEl = $('bn-chip-name');
    const bwEl = $('bn-chip-bw');
    if (chipEl) chipEl.textContent = an.hw.name;
    if (bwEl) bwEl.textContent = `${an.hw.shortName} · 有效带宽 ${fmt(an.bwGBs, 1)} GB/s (${an.bwIsMeasured ? '实测' : '理论'})`;

    const allRows = [];
    const modelSummaries = [];

    DATA.models.forEach(m => {
      const mIsFlux = m.id === 'flux3_action';
      const baseSt = Object.assign({}, state, {
        modelId: m.id,
        cameras: m.defaultCameras || 3,
        horizon: m.defaultHorizon || 10,
        denoiseSteps: m.defaultDenoiseSteps || 10
      });
      const stM = nativeState(an.hw, baseSt);
      const aM = window.VLAEngine.computeAnalysis(DATA, stM);

      const stageDefs = mIsFlux ? [
        { code: '① Video VAE', mod: aM.modules.vision, share: aM.shares.visionPct },
        { code: '② Qwen3-VL CoT', mod: aM.modules.vlm, share: aM.shares.vlmPct },
        { code: '③ FLUX.3 DiT (4步)', mod: aM.modules.expert, share: aM.shares.expertPct }
      ] : [
        { code: '① 视觉 ViT', mod: aM.modules.vision, share: aM.shares.visionPct },
        { code: '② VLM 预填充', mod: aM.modules.vlm, share: aM.shares.vlmPct },
        { code: '③ 动作专家 (10步)', mod: aM.modules.expert, share: aM.shares.expertPct }
      ];

      let domStage = stageDefs[0];
      stageDefs.forEach((sd, idx) => {
        if (sd.share > domStage.share) domStage = sd;
        const mod = sd.mod;
        const ridgeAI = aM.bwGBs > 0 ? (mod.peakTflops * 1000) / aM.bwGBs : 0;
        const ratio = ridgeAI > 0 ? mod.ai / ridgeAI : 1;
        let boundLabel, boundCls, actionTip;
        if (ratio < 0.8) {
          boundLabel = '访存带宽受限';
          boundCls = 'badge-warn';
          actionTip = mod.weightReadGB > 5
            ? '权重重读主导：优先 FP8/NVFP4 压体积 + 静态 KV / 融合降访存'
            : '访存主导：优先降位宽与算子融合减少中间读写';
        } else if (ratio > 1.25) {
          boundLabel = '算力受限';
          boundCls = 'badge-info';
          actionTip = mIsFlux && idx === 2
            ? '超高算量主导：降去噪步数（4→2步）+ 原生 FP8/NVFP4 提算力 + 融合提 MFU'
            : 'TensorCore 算力主导：原生低比特算力 + TRT/融合提高 MFU';
        } else {
          boundLabel = '算力/带宽均衡';
          boundCls = 'badge-pass';
          actionTip = '紧贴屋顶拐点：需同时兼顾权重量化与算子融合';
        }
        allRows.push({
          modelId: m.id,
          modelName: m.shortName,
          isFirst: idx === 0,
          isCurModel: m.id === state.modelId,
          code: sd.code,
          label: mod.label,
          precLabel: mod.precLabel,
          native: mod.nativeSupport,
          flopsG: mod.flopsG,
          weightGB: mod.weightReadGB,
          ai: mod.ai,
          ridgeAI,
          ratio,
          share: sd.share,
          boundLabel,
          boundCls,
          actionTip
        });
      });

      const domRidge = aM.bwGBs > 0 ? (domStage.mod.peakTflops * 1000) / aM.bwGBs : 0;
      const domRatio = domRidge > 0 ? domStage.mod.ai / domRidge : 1;
      const domType = domRatio < 0.8 ? '访存带宽受限' : (domRatio > 1.25 ? '算力受限' : '算力/带宽均衡');
      modelSummaries.push(`<b>${esc(m.shortName)}</b> 主耗时在 <b>${esc(domStage.code)}</b>（占 ${fmt(domStage.share, 0)}% · <b>${domType}</b>，AI ${fmt(domStage.mod.ai, 0)} vs 拐点 ${fmt(domRidge, 0)}）`);
    });

    const sumEl = $('bottleneck-summary');
    if (sumEl) {
      sumEl.innerHTML = `<div class="finding-item tone-info"><b>${esc(an.hw.shortName)} 全模型主导瓶颈速览</b>：${modelSummaries.join('；')}。</div>`;
    }

    tbl.innerHTML = `
      <thead>
        <tr>
          <th>模型</th>
          <th>阶段 / 模块</th>
          <th>原生精度</th>
          <th class="num">算量 (GFLOPs)</th>
          <th class="num">访存 (GB)</th>
          <th class="num">算术强度 AI</th>
          <th class="num">芯片拐点 I*</th>
          <th class="num">AI / I*</th>
          <th class="num">耗时占比</th>
          <th>瓶颈判定</th>
          <th>优化抓手</th>
        </tr>
      </thead>
      <tbody>
        ${allRows.map(r => `
          <tr style="${r.isCurModel ? 'background:var(--accent-soft);' : ''}${r.isFirst ? 'border-top:2px solid var(--border-strong);' : ''}">
            ${r.isFirst ? `<td rowspan="3" style="vertical-align:middle;font-weight:700;background:${r.isCurModel ? 'var(--accent-soft)' : 'var(--bg-subtle)'};">${esc(r.modelName)}${r.isCurModel ? '<div style="font-size:0.68rem;color:var(--accent);font-weight:600;margin-top:2px;">当前查看</div>' : ''}</td>` : ''}
            <td><b>${esc(r.code)}</b><div style="font-size:0.71rem;color:var(--text-muted);">${esc(r.label)}</div></td>
            <td><span class="badge ${r.native ? 'badge-info' : 'badge-fail'}">${esc(r.precLabel)}</span></td>
            <td class="num">${fmt(r.flopsG, 1)}</td>
            <td class="num">${fmt(r.weightGB, 2)}</td>
            <td class="num"><b>${fmt(r.ai, 1)}</b></td>
            <td class="num" style="color:var(--text-muted);">${fmt(r.ridgeAI, 0)}</td>
            <td class="num mono" style="font-weight:700;color:${r.ratio < 0.8 ? 'var(--color-warn)' : (r.ratio > 1.25 ? 'var(--accent)' : 'var(--color-pass)')};">${fmt(r.ratio, 2)}×</td>
            <td class="num"><b>${fmt(r.share, 1)}%</b></td>
            <td><span class="badge ${r.boundCls}">${r.boundLabel}</span></td>
            <td class="wrap-cell" style="font-size:0.74rem;color:var(--text-secondary);">${esc(r.actionTip)}</td>
          </tr>`).join('')}
      </tbody>`;
  }

  function renderCostStack(an) {
    const items = [];
    const bm = an.bestMeasured;
    items.push({
      label: '▶ 当前选择 · ' + an.hw.shortName,
      sub: `${plabel(state.visionPrec)}/${plabel(state.vlmPrec)}/${plabel(state.expertPrec)} · ${an.calibration.mode === 'prior' ? '先验·未标定' : 'η 标定 n=' + an.calibration.n}`,
      an, measured: bm ? bm.totalMs : null
    });
    HANDSON_IDS.forEach(id => {
      const hw = DATA.hardware.find(h => h.id === id);
      if (!hw) return;
      const st2 = nativeState(hw, state);
      const a2 = window.VLAEngine.computeAnalysis(DATA, st2);
      const best = window.VLAEngine.findBestMeasuredRun(DATA.runs, state.modelId, id);
      items.push({
        label: hw.shortName,
        sub: `${st2._cfgLabel} · ${a2.calibration.mode === 'prior' ? '先验·未标定' : 'η 标定 n=' + a2.calibration.n}`,
        an: a2, measured: best ? best.totalMs : null
      });
    });
    window.VLACharts.renderCostStackChart($('chart-cost-stack'), items, state.targetFps);
  }

  function renderValidation() {
    const key = DATA.runs.length + ':' + DATA.hardware.length;
    if (memo.valKey !== key) { memo.val = window.VLAEngine.validateModel(DATA); memo.valKey = key; }
    const v = memo.val;
    const pr = v.primary, ex = v.extrap;
    const tone = x => x <= 15 ? 'var(--color-pass)' : (x <= 30 ? 'var(--color-warn)' : 'var(--color-fail)');

    $('validation-kpis').innerHTML = `
      <div class="kpi-card"><span class="kpi-label">同模型标定 中位误差 (LOO + hold-out)</span>
        <span class="kpi-value" style="color:${pr ? tone(pr.median) : 'inherit'}">${pr ? fmt(pr.median, 1) + '%' : '—'}</span>
        <span class="kpi-sub">n = ${pr ? pr.n : 0} 条 · MAPE ${pr ? fmt(pr.mape, 1) : '—'}%</span></div>
      <div class="kpi-card"><span class="kpi-label">±15% / ±30% 命中率</span>
        <span class="kpi-value" style="color:var(--chart-c1)">${pr ? fmt(pr.within15, 0) : '—'}% / ${pr ? fmt(pr.within30, 0) : '—'}%</span>
        <span class="kpi-sub">系统偏差 ${pr ? (pr.bias >= 0 ? '+' : '') + fmt(pr.bias, 1) : '—'}%（正 = 预测偏慢）</span></div>
      <div class="kpi-card"><span class="kpi-label">跨模型 / 先验 外推误差</span>
        <span class="kpi-value" style="color:${ex ? tone(ex.median) : 'inherit'}">${ex ? fmt(ex.median, 1) + '%' : '—'}</span>
        <span class="kpi-sub">n = ${ex ? ex.n : 0} 条 · MAPE ${ex ? fmt(ex.mape, 1) : '—'}%</span></div>
      <div class="kpi-card"><span class="kpi-label">标定样本 / 验证样本</span>
        <span class="kpi-value" style="color:var(--chart-c3)">${window.VLAEngine.getFitPool(DATA).length} / ${v.rows.length}</span>
        <span class="kpi-sub">排除 bug / antipattern 记录；hold-out 为无分阶段数据的记录</span></div>`;

    // Findings
    const out = [];
    const modelName = id => (DATA.models.find(m => m.id === id) || {}).shortName || id;
    Object.keys(v.byModel).forEach(k => {
      const s = v.byModel[k];
      out.push(`<div class="finding-item tone-${s.median <= 15 ? 'pass' : (s.median <= 30 ? 'warn' : 'fail')}"><b>${esc(modelName(k))}</b>：中位误差 <b>${fmt(s.median, 1)}%</b>，MAPE ${fmt(s.mape, 1)}%，±15% 命中 ${fmt(s.within15, 0)}%（n=${s.n}）。</div>`);
    });
    const worst = v.rows.filter(r => r.level !== null && r.level <= 1).slice().sort((a, b) => Math.abs(b.errPct) - Math.abs(a.errPct)).slice(0, 3);
    if (worst.length) {
      out.push(`<div class="finding-item tone-warn"><b>最差 3 条</b>：${worst.map(r => `${esc(r.run.platformLabel.split(' ')[0])} ${esc(r.run.scheme.slice(0, 22))} <b>${r.errPct >= 0 ? '+' : ''}${fmt(r.errPct, 0)}%</b>`).join('；')}。多为 Eager / 实现类稀少的组，roofline 之外的派发与非 GEMM 开销没有被显式建模。</div>`);
    }
    const exceeds = window.VLAEngine.getFitPool(DATA).filter(e => e.exceeds);
    if (exceeds.length) {
      out.push(`<div class="finding-item tone-info"><b>η &gt; 1 的记录 ${exceeds.length} 条</b>：实测吞吐超过所用的标称稠密峰值，说明标称口径需复核（例：RTX 3090 的 FP16 71T 为 FP32 累加口径，TRT FP16 引擎按 FP16 累加可达 142T；INT8 稠密 284 TOPS，不是 142）。</div>`);
    }
    out.push(`<div class="finding-item tone-info"><b>昇腾 310B1 实测标定说明</b>：香橙派 AIpro 20T 已补齐 CANN 9.0 分阶段实测进入标定池（<code>mte2_ratio=99.9%</code> 致 <code>mac_ratio</code> 仅 13.3%，有效算力 2.73T INT8 / 8.29 GB/s）；未实测芯片（如地瓜 S600 等）使用先验 η 外推。</div>`);
    $('validation-findings').innerHTML = out.join('');

    window.VLACharts.renderParityChart($('chart-parity'), v.rows);

    // Calibration summary by (hw, model, cls)
    const pool = window.VLAEngine.getFitPool(DATA);
    const groups = {};
    pool.forEach(e => {
      const k = `${e.hwId}|${e.modelId}|${e.cls}`;
      (groups[k] = groups[k] || []).push(e);
    });
    const med = xs => { const s = xs.slice().sort((a, b) => a - b); const n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
    const hwName = id => (DATA.hardware.find(h => h.id === id) || {}).shortName || id;
    const gl = Object.keys(groups).map(k => {
      const g = groups[k]; const [hid, mid, cls] = k.split('|');
      const cs = g.reduce((a, e) => a.concat([e.etaCv, e.etaCl]), []);
      const bs = g.map(e => e.etaB);
      return { hid, mid, cls, n: g.length, ec: med(cs), eb: med(bs), cmin: Math.min.apply(null, cs), cmax: Math.max.apply(null, cs), bmin: Math.min.apply(null, bs), bmax: Math.max.apply(null, bs), cpu: med(g.map(e => e.cpuMs)) };
    }).sort((a, b) => (a.hid + a.mid + a.cls).localeCompare(b.hid + b.mid + b.cls));
    $('table-calibration').innerHTML = `
      <thead><tr><th>芯片</th><th>模型</th><th>实现类</th><th class="num">n</th><th class="num">η<sub>c</sub> (中位)</th><th class="num">η<sub>c</sub> 区间</th><th class="num">η<sub>b</sub> (中位)</th><th class="num">η<sub>b</sub> 区间</th><th class="num">T<sub>cpu</sub> (ms)</th></tr></thead>
      <tbody>${gl.map(g => `<tr>
        <td><span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${window.VLACharts.hwColor(g.hid)};margin-right:5px;"></span><b>${esc(hwName(g.hid))}</b></td>
        <td>${esc(modelName(g.mid))}</td><td><span class="badge badge-neutral">${esc(CLS_LABEL[g.cls])}</span></td>
        <td class="num">${g.n}</td>
        <td class="num ${g.ec > 1 ? 'cell-over' : ''}"><b>${fmt(g.ec, 3)}</b></td><td class="num" style="color:var(--text-muted)">${fmt(g.cmin, 2)}–${fmt(g.cmax, 2)}</td>
        <td class="num ${g.eb > 1 ? 'cell-over' : ''}"><b>${fmt(g.eb, 3)}</b></td><td class="num" style="color:var(--text-muted)">${fmt(g.bmin, 2)}–${fmt(g.bmax, 2)}</td>
        <td class="num">${fmt(g.cpu, 2)}</td></tr>`).join('')}</tbody>`;

    // Per-run validation rows
    const implied = Object.fromEntries(pool.map(e => [e.runId, e]));
    const vr = v.rows.slice().sort((a, b) => (a.run.hwId + a.run.modelId).localeCompare(b.run.hwId + b.run.modelId) || a.meas - b.meas);
    $('table-validation-rows').innerHTML = `
      <thead><tr><th>芯片</th><th>模型</th><th>方案</th><th>实现类</th><th>精度 V/L/E</th><th class="num">实测 (ms)</th><th class="num">预测 (ms)</th><th class="num">误差</th><th>标定层级</th><th>角色</th><th class="num">η<sub>c,vis</sub></th><th class="num">η<sub>c,vlm</sub></th><th class="num">η<sub>b,exp</sub></th></tr></thead>
      <tbody>${vr.map(r => {
        const e = implied[r.run.id];
        const precs = window.VLAEngine.inferPrecisions(r.run).map(plabel).join('/');
        return `<tr>
          <td><b>${esc(hwName(r.run.hwId))}</b></td><td>${esc(modelName(r.run.modelId))}</td><td style="white-space:normal;min-width:170px">${esc(r.run.scheme)}</td>
          <td>${esc(CLS_LABEL[window.VLAEngine.implClass(r.run)])}</td><td class="mono" style="font-size:0.74rem">${esc(precs)}</td>
          <td class="num">${fmt(r.meas, 1)}</td><td class="num">${fmt(r.pred, 1)}</td>
          <td class="num ${errClass(r.errPct)}">${r.errPct >= 0 ? '+' : ''}${fmt(r.errPct, 1)}%</td>
          <td style="font-size:0.74rem">${r.level === null ? '先验' : esc(r.levelLabel)}${r.n ? ' · n=' + r.n : ''}</td>
          <td>${r.inFit ? '<span class="badge badge-info">LOO</span>' : '<span class="badge badge-neutral">hold-out</span>'}</td>
          <td class="num ${e && e.etaCv > 1 ? 'cell-over' : ''}">${e ? fmt(e.etaCv, 2) : '—'}</td>
          <td class="num ${e && e.etaCl > 1 ? 'cell-over' : ''}">${e ? fmt(e.etaCl, 2) : '—'}</td>
          <td class="num ${e && e.etaB > 1 ? 'cell-over' : ''}">${e ? fmt(e.etaB, 2) : '—'}</td></tr>`;
      }).join('')}</tbody>`;
  }

  function renderDesignSpace(an) {
    const key = JSON.stringify([state.modelId, state.cameras, state.horizon, state.denoiseSteps, state.targetFps, state.calMode, state.useMeasuredBw, DATA.runs.length, state.hwId, state.computeEffOverride, state.computeEff, state.bwEffOverride, state.bwEff, state.hwOverride]);
    if (memo.dsKey !== key) {
      const hwList = HANDSON_IDS.map(id => DATA.hardware.find(h => h.id === id)).filter(Boolean);
      const base = Object.assign({}, state, { rosReserveGB: state.rosReserveGB });
      const steps = Array.from({ length: 20 }, (_, i) => i + 1);
      const colors = { thor_t4000: '#059669', agx_orin_64g: '#0d9488', orin_nx_16g: '#dc2626', orangepi_aipro_20t: '#d97706', rtx_3090: '#2563eb' };
      const stepSeries = hwList.map(hw => {
        const st2 = nativeState(hw, base);
        const probe = window.VLAEngine.computeAnalysis(DATA, st2);
        return {
          name: hw.shortName, color: colors[hw.id] || '#64748b', isSelected: hw.id === state.hwId,
          prior: probe.calibration.mode === 'prior',
          sub: st2._cfgLabel + (probe.calibration.mode === 'prior' ? ' · 先验' : ''),
          points: steps.map(s => ({ x: s, y: window.VLAEngine.computeAnalysis(DATA, Object.assign({}, st2, { denoiseSteps: s })).totals.estFps }))
        };
      });
      const rows = hwList.map(hw => {
        const st2 = nativeState(hw, base);
        const a2 = window.VLAEngine.computeAnalysis(DATA, st2);
        const req = window.VLAEngine.requiredScales(DATA, st2, state.targetFps);
        const best = window.VLAEngine.findBestMeasuredRun(DATA.runs, state.modelId, hw.id);
        return { hw, st2, a2, req, best };
      });
      const bwScales = [0.5, 0.75, 1, 1.5, 2, 3, 4];
      const selHw = DATA.hardware.find(h => h.id === state.hwId) || DATA.hardware[0];
      const palette = ['#64748b', '#2563eb', '#059669', '#d97706'];
      const bwSeries = [1, 2, 4].map((c, i) => ({
        name: `算力 ×${c}`, color: palette[i + 1], isSelected: c === 1, sub: c === 1 ? '当前芯片算力' : '',
        points: bwScales.map(b => ({ x: b, y: window.VLAEngine.computeAnalysis(DATA, Object.assign({}, state, { hwScale: { bw: b, compute: c } })).totals.estFps }))
      }));
      memo.ds = { stepSeries, rows, bwSeries, selName: selHw.shortName };
      memo.dsKey = key;
    }
    const ds = memo.ds;
    window.VLACharts.renderSensitivityChart($('chart-sens-steps'), ds.stepSeries, state.targetFps,
      { xLabel: '去噪步数 S（Flow-Matching Euler 步数）', xName: 'S', currentX: state.denoiseSteps, currentLabel: 'S=' + state.denoiseSteps, xTicks: [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20] });
    $('sens-bw-title').textContent = `带宽 × 算力缩放（${ds.selName}，当前配置）`;
    window.VLACharts.renderSensitivityChart($('chart-sens-bw'), ds.bwSeries, state.targetFps,
      { xLabel: '内存带宽缩放倍数 (× 当前 B_eff)', xName: '带宽 ×', currentX: 1, currentLabel: '当前', xTicks: [0.5, 1, 1.5, 2, 3, 4] });

    $('design-space-title').textContent = `达标所需：目标 ${state.targetFps.toFixed(1)} FPS（≤ ${Math.round(1000 / state.targetFps)} ms）· ${an.model.shortName} · ${state.cameras} 路 / h=${state.horizon} / S=${state.denoiseSteps}`;
    $('table-design-space').innerHTML = `
      <thead><tr><th>芯片</th><th>配置 / 标定</th><th class="num">预测 FPS</th><th class="num">同模型最佳实测</th><th>专家瓶颈</th><th class="num">仍达标的最大 S</th><th class="num">仅提带宽</th><th class="num">仅提算力</th><th class="num">带宽+算力同提</th><th>结论</th></tr></thead>
      <tbody>${ds.rows.map(r => {
        const prior = r.a2.calibration.mode === 'prior';
        const ok = r.req.fps0 >= state.targetFps;
        const verdict = ok ? '<span class="badge badge-pass">当前即达标</span>'
          : (r.req.maxSteps ? `<span class="badge badge-warn">减步数至 S≤${r.req.maxSteps}</span>`
            : (r.req.both === null ? '<span class="badge badge-fail">单纯堆硬件不可达</span>' : '<span class="badge badge-fail">需更强硬件</span>'));
        return `<tr style="${r.hw.id === state.hwId ? 'background:var(--accent-soft);' : ''}">
          <td><b>${esc(r.hw.shortName)}</b></td>
          <td style="font-size:0.76rem">${esc(r.st2._cfgLabel)}<div style="color:var(--text-muted)">${prior ? '先验·未标定（外推）' : esc(r.a2.calibration.levelLabel) + ' · n=' + r.a2.calibration.n}</div></td>
          <td class="num ${ok ? 'cell-good' : 'cell-over'}"><b>${fmt(r.req.fps0, 2)}</b></td>
          <td class="num">${r.best ? fmt(r.best.fps, 2) + ' FPS' : '<span style="color:var(--text-muted)">待测</span>'}</td>
          <td>${r.a2.modules.expert.bound === 'memory' ? '带宽受限' : '算力受限'} · ${fmt(r.a2.shares.expertPct, 0)}%</td>
          <td class="num">${r.req.maxSteps ? (r.req.maxSteps >= 30 ? 'S ≥ 30 (扫描上限)' : 'S ≤ ' + r.req.maxSteps) : '<span class="cell-over">S=1 仍不足</span>'}</td>
          <td class="num">${scaleCell(r.req.bw)}</td><td class="num">${scaleCell(r.req.compute)}</td><td class="num">${scaleCell(r.req.both)}</td>
          <td>${verdict}</td></tr>`;
      }).join('')}</tbody>`;
  }

  function renderRooflineTab(an, matchedRun) {
    renderLiveParams(an, matchedRun);

    const isFlux = state.modelId === 'flux3_action';
    const chipIds = isFlux
      ? ['thor_t4000', 'rtx_4090', 'rtx_3090', 'agx_orin_64g', 'orin_nx_16g', 'a800_80g']
      : ['thor_t4000', 'agx_orin_64g', 'rtx_3090', 'orin_nx_16g', 'orangepi_aipro_20t', 'a800_80g'];
    if (!chipIds.includes(state.hwId)) chipIds.unshift(state.hwId);
    const chips = window.VLAEngine.computeMultiChipRoofline(DATA, state, chipIds, state.rooflinePrec);

    const measuredPts = [];
    const roofStepFilter = modelHasMultiSteps(state.modelId) ? state.fltSteps : null;
    chipIds.forEach(cid => {
      const best = window.VLAEngine.findBestMeasuredRun(DATA.runs, state.modelId, cid, roofStepFilter);
      if (best && best.modelMs > 0) {
        const achievedTflops = an.totals.flopsG / best.modelMs;
        let wGB;
        if (best.prec) {
          const m = an.model.modules;
          wGB = m.vision.baseWeightReadGB_bf16 * (window.VLAEngine.getPrecisionMeta(best.prec.vision).bytes / 2)
            + m.vlm.baseWeightReadGB_bf16 * (window.VLAEngine.getPrecisionMeta(best.prec.vlm).bytes / 2)
            + m.expert.baseWeightReadGB_bf16 * (window.VLAEngine.getPrecisionMeta(best.prec.expert).bytes / 2);
        } else {
          const qFactor = best.quant.includes('NVFP4') ? 0.42 : (best.quant.includes('FP8') || best.quant.includes('INT8') ? 0.52 : 1.0);
          wGB = an.model.totalWeightReadGB_bf16 * qFactor;
        }
        const ai = wGB > 0 ? (an.model.totalFlopsT * 1000) / wGB : an.model.totalAI_bf16;
        measuredPts.push({ hwId: cid, platformLabel: best.platformLabel, scheme: best.scheme, modelMs: best.modelMs, fps: best.fps, ai, achievedTflops });
      }
    });
    window.VLACharts.renderRooflineChart($('chart-roofline'), chips, an, measuredPts);

    renderBottleneckMatrix(an);
    renderCostStack(an);

    const rows = isFlux ? [
      { code: '① Video VAE 编码', mod: an.modules.vision, share: an.shares.visionPct },
      { code: '② Qwen3-VL CoT', mod: an.modules.vlm, share: an.shares.vlmPct },
      { code: '③ FLUX.3 DiT 去噪', mod: an.modules.expert, share: an.shares.expertPct }
    ] : [
      { code: '① 视觉编码', mod: an.modules.vision, share: an.shares.visionPct },
      { code: '② VLM 预填充', mod: an.modules.vlm, share: an.shares.vlmPct },
      { code: '③ 动作专家', mod: an.modules.expert, share: an.shares.expertPct }
    ];
    $('table-modules').innerHTML = `
      <thead>
        <tr>
          <th>模块</th><th>精度</th>
          <th class="num">参数量 (M)</th><th class="num">F (GFLOPs)</th><th class="num">FLOPs 占比</th>
          <th class="num">W (GB)</th><th class="num">AI (FLOPs/B)</th>
          <th class="num">T<sub>ideal,c</sub> (ms)</th><th class="num">T<sub>ideal,b</sub> (ms)</th>
          <th class="num">T (标定, ms)</th><th class="num">耗时占比</th><th>瓶颈判定</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map(r => `
          <tr>
            <td><b>${r.code}</b><div style="font-size:0.72rem;color:var(--text-muted);">${esc(r.mod.label)}</div></td>
            <td><span class="badge ${r.mod.nativeSupport ? 'badge-info' : 'badge-fail'}">${esc(r.mod.precLabel)}</span></td>
            <td class="num">${fmt(r.mod.paramsM, 1)}</td>
            <td class="num">${fmt(r.mod.flopsG, 1)}</td>
            <td class="num">${fmt((r.mod.flopsG / an.totals.flopsG) * 100, 1)}%</td>
            <td class="num">${fmt(r.mod.weightReadGB, 2)}</td>
            <td class="num"><b>${fmt(r.mod.ai, 1)}</b></td>
            <td class="num ${r.mod.idealComputeMs >= r.mod.idealBwMs ? 'cell-warn' : ''}">${fmt(r.mod.idealComputeMs, 2)}</td>
            <td class="num ${r.mod.idealBwMs > r.mod.idealComputeMs ? 'cell-warn' : ''}">${fmt(r.mod.idealBwMs, 2)}</td>
            <td class="num"><b>${fmt(r.mod.estMs, 1)}</b></td>
            <td class="num">${fmt(r.share, 1)}%</td>
            <td><span class="badge ${r.mod.bound === 'memory' ? 'badge-warn' : 'badge-info'}">${r.mod.bound === 'memory' ? '显存带宽受限' : 'TensorCore 算力受限'}</span></td>
          </tr>
        `).join('')}
        <tr style="background:var(--bg-subtle);font-weight:700;">
          <td>单帧合计 + T<sub>cpu</sub> (${fmt(an.totals.cpuPrePostMs, 1)} ms${an.totals.dispatchPenaltyMs > 0 ? ' + 派发 ' + fmt(an.totals.dispatchPenaltyMs, 1) + ' ms' : ''})</td>
          <td>—</td>
          <td class="num">${fmt(an.model.activeParamsB * 1000, 0)}</td>
          <td class="num">${fmt(an.totals.flopsG, 1)} (${fmt(an.totals.flopsT, 3)}T)</td>
          <td class="num">100%</td>
          <td class="num">${fmt(an.totals.weightReadGB, 2)}</td>
          <td class="num">${fmt(an.totals.ai, 1)}</td>
          <td class="num" colspan="2">T<sub>ideal</sub> = ${fmt(an.totals.idealGpuMs, 2)}</td>
          <td class="num">${fmt(an.totals.estTotalMs, 1)} (${fmt(an.totals.estFps, 2)} FPS)</td>
          <td class="num">100%</td>
          <td><span class="badge ${an.totals.estFps >= state.targetFps ? 'badge-pass' : 'badge-fail'}">${an.totals.estFps >= state.targetFps ? '预计达标' : '低于红线'}</span></td>
        </tr>
      </tbody>
    `;

    renderValidation();
    renderDesignSpace(an);

    const simIds = isFlux
      ? ['thor_t4000', 'rtx_4090', 'rtx_3090', 'agx_orin_64g', 'orin_nx_16g', 'a800_80g', 'thor_t5000']
      : ['thor_t4000', 'agx_orin_64g', 'orin_nx_16g', 'orangepi_aipro_20t', 'rtx_3090', 'a800_80g', 'thor_t5000'];
    const simRows = simIds.map(id => {
      const subState = Object.assign({}, state, { hwId: id, hwOverride: id === state.hwId ? state.hwOverride : { enabled: false } });
      return window.VLAEngine.computeAnalysis(DATA, subState);
    });
    $('table-handson-sim').innerHTML = `
      <thead>
        <tr>
          <th>芯片平台</th><th class="num">可用内存</th><th class="num">有效带宽 (GB/s)</th><th class="num">Roofline 拐点</th>
          <th class="num">T<sub>ideal</sub> (ms)</th><th class="num">当前配置预测</th><th class="num">同模型最佳实测</th><th>标定</th><th>内存余量</th><th>核心瓶颈</th>
        </tr>
      </thead>
      <tbody>
        ${simRows.map(s => `
          <tr style="${s.hw.id === state.hwId ? 'background:var(--accent-soft);' : ''}">
            <td><b>${esc(s.hw.name)}</b> ${s.hw.group === 'handson' ? '<span class="badge badge-info">手头</span>' : ''}</td>
            <td class="num">${fmt(s.hw.usableMemGB, 1)} GB</td>
            <td class="num">${fmt(s.bwGBs, 1)}${s.bwIsMeasured ? ' (实测)' : ' (理论)'}</td>
            <td class="num">${fmt(s.totals.ridgePoint, 0)} FLOPs/B</td>
            <td class="num">${fmt(s.totals.idealGpuMs, 1)} ms</td>
            <td class="num"><b>${fmt(s.totals.estTotalMs, 1)} ms</b> (${fmt(s.totals.estFps, 2)} FPS)</td>
            <td class="num">${s.bestMeasured ? `<b>${fmt(s.bestMeasured.totalMs, 1)} ms</b> (${fmt(s.bestMeasured.fps, 2)} FPS)` : '<span style="color:var(--text-muted)">待测</span>'}</td>
            <td style="font-size:0.74rem">${s.calibration.mode === 'prior' ? '<span class="badge badge-warn">先验·外推</span>' : `<span class="badge badge-pass">η 标定 n=${s.calibration.n}</span>`}</td>
            <td><span class="badge ${s.totals.memMarginGB < 0 ? 'badge-fail' : (s.totals.memMarginGB < 4 ? 'badge-warn' : 'badge-pass')}">${s.totals.memMarginGB >= 0 ? '+' : ''}${fmt(s.totals.memMarginGB, 1)} GB</span></td>
            <td>${s.modules.expert.bound === 'memory' && s.shares.expertPct > 40 ? '动作专家带宽墙' : (s.modules.expert.bound === 'compute' && s.shares.expertPct > 55 ? 'DiT 动作/视频算力墙' : (s.modules.vlm.nativeSupport ? 'VLM 算力主导' : '缺原生低比特指令'))}</td>
          </tr>
        `).join('')}
      </tbody>
    `;
  }

  /* ------------------------------------------------------------------------
     Tab 3: Full Benchmark Table & Stage Breakdown
     ------------------------------------------------------------------------ */
  function getFilteredRuns() {
    const handsonSet = new Set(DATA.hardware.filter(h => h.group === 'handson').map(h => h.id));
    const q = state.fltSearch.trim().toLowerCase();

    if (state.fltOptChain) {
      return DATA.runs.filter(r => r.optStep != null).sort((a, b) => a.optStep - b.optStep);
    }

    return DATA.runs.filter(r => {
      if (state.fltModel !== 'all' && r.modelId !== state.fltModel) return false;
      if (state.fltSteps !== 'all' && !matchesStepFilter(r, state.fltSteps)) return false;
      if (r.modelId === 'flux3_action' && !matchesCoreFilter(r)) return false;
      if (state.fltHw === 'handson' && !handsonSet.has(r.hwId)) return false;
      if (state.fltHw !== 'all' && state.fltHw !== 'handson' && r.hwId !== state.fltHw) return false;
      if (state.fltQuant !== 'all' && !(r.quant || '').toUpperCase().includes(state.fltQuant.toUpperCase())) return false;
      if (state.fltEngine !== 'all' && r.engine !== state.fltEngine) return false;
      if (state.fltPassOnly && !(typeof r.fps === 'number' && r.fps >= state.targetFps && r.tag !== 'bug')) return false;
      if (q) {
        const hay = `${r.platformLabel} ${r.scheme} ${r.engine} ${r.quant} ${r.note || ''} ${r.scope || ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    }).sort((a, b) => {
      const col = state.sortCol;
      const va = a[col], vb = b[col];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === 'number' && typeof vb === 'number') {
        return state.sortAsc ? va - vb : vb - va;
      }
      return state.sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
    });
  }

  function renderStageSection(stageModel) {
    const bar = $('stage-filter-bar');
    const badge = $('stage-count-badge');
    const chartEl = $('chart-stages');
    if (!chartEl) return;

    const stageMulti = modelHasMultiSteps(stageModel);
    const stageStepSuffix = stageMulti ? ` · ${stepFilterLabel(state.fltSteps)}` : '';
    const stageTitle = $('stage-breakdown-title');
    if (stageTitle) {
      stageTitle.textContent = stageModel === 'flux3_action'
        ? `多阶段端到端耗时堆叠拆解（CPU / Video VAE / Qwen3-VL / DiT${stageStepSuffix}）`
        : '多阶段端到端耗时堆叠拆解（CPU / 视觉 ViT / VLM 预填充 / 10步动作专家）';
    }

    const allStageRuns = DATA.runs.filter(r => r.modelId === stageModel && r.stages && (!stageMulti || (matchesStepFilter(r, state.fltSteps) && matchesCoreFilter(r))));
    const hwColorMap = {
      thor_t4000: '#059669',
      thor_t5000: '#0891b2',
      agx_orin_64g: '#0d9488',
      rtx_4090: '#4f46e5',
      rtx_3090: '#2563eb',
      orin_nx_16g: '#dc2626',
      orangepi_aipro_20t: '#d97706',
      a800_80g: '#7c3aed'
    };
    const hwNameMap = {
      thor_t4000: 'Thor T4000',
      thor_t5000: 'Thor T5000',
      agx_orin_64g: 'AGX Orin 64G',
      rtx_4090: 'RTX 4090',
      rtx_3090: 'RTX 3090',
      orin_nx_16g: 'Orin NX 16G',
      orangepi_aipro_20t: '香橙派 20T',
      a800_80g: 'A800 80G (云端)'
    };

    // Preferred display order: edge chips first, cloud A800 last
    const preferredOrder = ['thor_t4000', 'agx_orin_64g', 'rtx_4090', 'rtx_3090', 'orin_nx_16g', 'orangepi_aipro_20t', 'thor_t5000', 'a800_80g'];
    const hwCounts = new Map();
    allStageRuns.forEach(r => {
      const k = r.hwId || 'other';
      hwCounts.set(k, (hwCounts.get(k) || 0) + 1);
    });
    const hwList = Array.from(hwCounts.keys()).sort((a, b) => {
      const ia = preferredOrder.indexOf(a);
      const ib = preferredOrder.indexOf(b);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });

    const hasMany = allStageRuns.length > 10;
    const filtered = allStageRuns.filter(r => {
      if (state.stageHwHidden[r.hwId]) return false;
      if (hasMany && state.stageKeyOnly) {
        if (r.tag === 'opt_step' || r.tag === 'bug' || r.tag === 'antipattern') return false;
      }
      return true;
    });

    if (badge) {
      badge.textContent = `显示 ${filtered.length} / ${allStageRuns.length} 条`;
    }

    if (bar) {
      if (!allStageRuns.length) {
        bar.innerHTML = '';
        bar.style.display = 'none';
      } else {
        bar.style.display = 'flex';
        const pillsHtml = hwList.map(hwId => {
          const checked = !state.stageHwHidden[hwId];
          const dot = hwColorMap[hwId] || '#64748b';
          const label = hwNameMap[hwId] || hwId;
          const cnt = hwCounts.get(hwId) || 0;
          return `<label class="stage-hw-pill ${checked ? 'active' : ''}">
            <input type="checkbox" data-stage-hw="${esc(hwId)}" ${checked ? 'checked' : ''}>
            <span class="stage-hw-dot" style="background:${dot};"></span>
            <span>${esc(label)}</span>
            <span class="stage-hw-cnt">(${cnt})</span>
          </label>`;
        }).join('');

        const hasThor = hwCounts.has('thor_t4000');
        const quickHtml = `
          <span class="stage-filter-sep"></span>
          ${hasThor ? `<button type="button" class="stage-quick-btn" id="btn-stage-only-thor">仅看 Thor</button>` : ''}
          <button type="button" class="stage-quick-btn" id="btn-stage-all-hw">全选机器</button>
        `;
        const keyToggleHtml = hasMany ? `
          <span class="stage-filter-sep"></span>
          <label class="stage-hw-pill ${state.stageKeyOnly ? 'active' : ''}" title="仅展示各芯片关键基线 / 推荐 / 最优方案，隐藏中间优化步骤与异常项">
            <input type="checkbox" id="chk-stage-key-only" ${state.stageKeyOnly ? 'checked' : ''}>
            <span>精简模式（仅关键方案）</span>
          </label>
        ` : '';

        bar.innerHTML = `<span class="stage-filter-label">显示机器：</span>${pillsHtml}${quickHtml}${keyToggleHtml}`;

        bar.querySelectorAll('input[data-stage-hw]').forEach(cb => {
          cb.addEventListener('change', () => {
            const k = cb.dataset.stageHw;
            state.stageHwHidden[k] = !cb.checked;
            renderStageSection(stageModel);
          });
        });
        const btnOnlyThor = $('btn-stage-only-thor');
        if (btnOnlyThor) {
          btnOnlyThor.addEventListener('click', () => {
            hwList.forEach(k => { state.stageHwHidden[k] = (k !== 'thor_t4000'); });
            renderStageSection(stageModel);
          });
        }
        const btnAllHw = $('btn-stage-all-hw');
        if (btnAllHw) {
          btnAllHw.addEventListener('click', () => {
            hwList.forEach(k => { state.stageHwHidden[k] = false; });
            renderStageSection(stageModel);
          });
        }
        const chkKey = $('chk-stage-key-only');
        if (chkKey) {
          chkKey.addEventListener('change', () => {
            state.stageKeyOnly = chkKey.checked;
            renderStageSection(stageModel);
          });
        }
      }
    }

    if (!filtered.length && allStageRuns.length > 0) {
      chartEl.innerHTML = '<div class="chart-empty">请至少勾选一台机器查看分阶段耗时拆解</div>';
      return;
    }
    window.VLACharts.renderStageBreakdownChart(chartEl, filtered);
  }

  function renderAbSummary() {
    const el = $('ab-summary-bar');
    if (!el) return;
    const a = DATA.runs.find(r => r.id === state.abRunA);
    const b = DATA.runs.find(r => r.id === state.abRunB);
    const nm = r => `${r.platformLabel} · ${r.scheme}`;
    const side = (tag, r) => `<span class="ab-side"><span class="ab-tag ${tag.toLowerCase()}">${tag}</span><span class="ab-name" title="${esc(nm(r))}">${esc(nm(r))}</span></span>`;

    if (!a || !b) {
      el.className = 'ab-summary-bar empty';
      el.innerHTML = '在下表每行点 <b>A</b>（基准）和 <b>B</b>（对照），这里会立刻给出 B 相对 A 的变化。';
      return;
    }
    if (a.id === b.id) {
      el.className = 'ab-summary-bar';
      el.innerHTML = `${side('A', a)}<span>A 和 B 是同一条记录，请在下表给 B 选另一行。</span><button type="button" class="btn btn-primary" id="btn-ab-full">查看完整对比 →</button>`;
    } else {
      let verdict;
      if (typeof a.totalMs === 'number' && typeof b.totalMs === 'number' && a.totalMs > 0 && b.totalMs > 0) {
        const pct = ((a.totalMs - b.totalMs) / a.totalMs) * 100;
        const fast = pct >= 0;
        verdict = `<span class="ab-verdict ${fast ? 'good' : 'bad'}">B 比 A ${fast ? '快' : '慢'} ${fmt(Math.abs(pct), 1)}%</span>` +
          `<span style="color:var(--text-secondary)">${fmt(a.totalMs, 1)} → ${fmt(b.totalMs, 1)} ms${(a.fps && b.fps) ? `（${fmt(a.fps, 2)} → ${fmt(b.fps, 2)} FPS）` : ''}</span>`;
      } else {
        verdict = '<span class="ab-verdict bad">其中一条尚无实测延迟，无法比较速度</span>';
      }
      const chip = (label, va, vb, digits, unit, lowerBetter) => {
        if (va == null || vb == null) return '';
        const d = vb - va;
        const good = lowerBetter ? d < 0 : d > 0;
        const cls = Math.abs(d) < 1e-9 ? '' : (good ? 'good' : 'bad');
        return `<span class="ab-delta ${cls}">${label} ${fmt(va, digits)}→${fmt(vb, digits)}${unit}</span>`;
      };
      const deltas = [
        chip('余弦', a.cosineMean, b.cosineMean, 5, '', false),
        chip('内存', a.memPeakGB, b.memPeakGB, 2, ' GB', true),
        chip('功耗', a.powerW, b.powerW, 1, ' W', true),
        chip('CPU', a.cpuCoresUsed, b.cpuCoresUsed, 2, ' 核', true),
        chip('体积', a.sizeGB, b.sizeGB, 2, ' GB', true)
      ].filter(Boolean).join('');
      el.className = 'ab-summary-bar';
      el.innerHTML = `${side('A', a)}<span style="color:var(--text-muted)">｜</span>${side('B', b)}${verdict}<span class="ab-deltas">${deltas}</span><button type="button" class="btn btn-primary" id="btn-ab-full">查看完整对比 →</button>`;
    }
    const btn = $('btn-ab-full');
    if (btn) {
      btn.addEventListener('click', () => {
        state.abMode = 'runs';
        document.querySelectorAll('[data-ab-mode]').forEach(x => x.classList.toggle('active', x.dataset.abMode === 'runs'));
        const tabBtn = document.querySelector('.tab-btn[data-tab="matrix"]');
        if (tabBtn) tabBtn.click();
        renderAll();
        window.scrollTo({ top: 0, behavior: 'smooth' });
      });
    }
  }

  function renderBenchmarksTab(an) {
    renderAbSummary();
    const list = getFilteredRuns();
    const modelNameMap = Object.fromEntries(DATA.models.map(m => [m.id, m.shortName]));
    $('table-count-badge').textContent = `显示 ${list.length} / ${DATA.runs.length} 条记录`;

    const cols = [
      { key: 'modelId', label: '模型' },
      { key: 'platformLabel', label: '硬件平台' },
      { key: 'engine', label: '推理框架' },
      { key: 'scheme', label: '推理与量化方案' },
      { key: 'denoiseSteps', label: '步数', num: true },
      { key: 'quant', label: '精度' },
      { key: 'totalMs', label: '总延迟 (ms)', num: true },
      { key: 'modelMs', label: '模型延迟 (ms)', num: true },
      { key: 'fps', label: 'FPS', num: true },
      { key: 'cosineMean', label: '余弦均值', num: true },
      { key: 'sizeGB', label: '体积 (GB)', num: true },
      { key: 'memPeakGB', label: '核心显存 / 内存 (GB)', num: true },
      { key: 'gpuUtil', label: 'GPU%', num: true },
      { key: 'cpuCoresUsed', label: 'CPU 占核', num: true },
      { key: 'powerW', label: '功耗 (W)', num: true },
      { key: 'note', label: '结论 / 备注' }
    ];

    $('table-benchmarks').innerHTML = `
      <thead>
        <tr>
          <th>A/B</th>
          ${cols.map(c => `<th class="${c.num ? 'num' : ''}" data-sort="${c.key}">${c.label}${state.sortCol === c.key ? (state.sortAsc ? ' ▲' : ' ▼') : ''}</th>`).join('')}
        </tr>
      </thead>
      <tbody>
        ${list.map(r => {
          const isPass = typeof r.fps === 'number' && r.fps >= state.targetFps && r.tag !== 'bug';
          const statusCls = r.status === 'pending' ? 'badge-neutral' : (r.tag === 'bug' || r.status === 'fail' ? 'badge-fail' : (isPass ? 'badge-pass' : 'badge-warn'));
          return `
            <tr>
              <td>
                <div style="display:flex;gap:3px;">
                  <button type="button" class="chip-btn ${state.abRunA === r.id ? 'active' : ''}" data-pin-a="${r.id}" title="设为对比基准 A">A</button>
                  <button type="button" class="chip-btn ${state.abRunB === r.id ? 'active' : ''}" data-pin-b="${r.id}" title="设为对照方案 B">B</button>
                </div>
              </td>
              <td><span class="badge badge-neutral">${esc(modelNameMap[r.modelId] || r.modelId)}</span></td>
              <td><span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${window.VLACharts.hwColor(r.hwId)};margin-right:5px;"></span><b>${esc(r.platformLabel)}</b>${sourceTagPill(r.sourceTag)}</td>
              <td><span class="badge ${engineBadgeClass(r.engine)}" style="font-size:0.7rem;">${esc(r.engine || 'PyTorch')}</span></td>
              <td>${esc(r.scheme)} ${r.cudaGraph ? '<span class="badge badge-info" style="font-size:0.66rem;">Graph</span>' : ''}</td>
              <td class="num"><span class="badge ${r.archAblation ? 'badge-warn' : 'badge-neutral'}" style="font-size:0.7rem;">${getRunSteps(r)}步${r.archAblation ? '·减帧' : ''}</span></td>
              <td><span class="badge badge-neutral">${esc(r.quant)}</span></td>
              <td class="num"><b>${r.totalMs != null ? fmt(r.totalMs, 2) : (r.estRangeMs ? '~' + r.estRangeMs : '待测')}</b></td>
              <td class="num">${r.modelMs != null ? fmt(r.modelMs, 2) : '—'}</td>
              <td class="num"><span class="badge ${statusCls}">${r.fps != null ? fmt(r.fps, 2) : (r.estFpsRange || '待测')}</span></td>
              <td class="num">${r.cosineMean != null ? r.cosineMean.toFixed(5) : '—'}</td>
              <td class="num">${r.sizeGB != null ? fmt(r.sizeGB, 2) : '—'}</td>
              <td class="num" title="${esc(r.memNote || '')}">${r.memPeakGB != null ? fmt(r.memPeakGB, 2) : '—'}${r.rssOfflineGB != null ? `<div style="font-size:0.68rem;color:var(--color-pass);">离线RSS ${fmt(r.rssOfflineGB, 2)}G</div>` : ''}</td>
              <td class="num">${r.gpuUtil != null ? fmt(r.gpuUtil, 1) + '%' : '—'}</td>
              <td class="num" title="${esc(r.cpuNote || '')}">${r.cpuCoresUsed != null ? fmt(r.cpuCoresUsed, 2) + '核' : '—'}</td>
              <td class="num">${r.powerW != null ? fmt(r.powerW, 1) : '—'}</td>
              <td class="wrap-cell" style="font-size:0.75rem;color:var(--text-secondary);"><div class="note-clamp" title="${esc(r.note || '')}">${esc(r.note || '')}</div></td>
            </tr>
          `;
        }).join('')}
      </tbody>
    `;

    // Bind sorting & A/B pinning
    $('table-benchmarks').querySelectorAll('th[data-sort]').forEach(th => {
      th.addEventListener('click', () => {
        const k = th.dataset.sort;
        if (state.sortCol === k) state.sortAsc = !state.sortAsc;
        else { state.sortCol = k; state.sortAsc = true; }
        renderBenchmarksTab(an);
      });
    });
    $('table-benchmarks').querySelectorAll('[data-pin-a]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.abRunA = btn.dataset.pinA;
        $('sel-ab-a').value = state.abRunA;
        renderBenchmarksTab(an);
        renderMatrixTab(an);
      });
    });
    $('table-benchmarks').querySelectorAll('[data-pin-b]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.abRunB = btn.dataset.pinB;
        $('sel-ab-b').value = state.abRunB;
        renderBenchmarksTab(an);
        renderMatrixTab(an);
      });
    });

    // Stacked stage chart with per-machine checkbox filters
    const stageModel = state.fltModel !== 'all' ? state.fltModel : state.modelId;
    renderStageSection(stageModel);

    // 12-Step Perfetto card (show prominently for LingBot, keep accessible)
    const s12Card = $('lingbot-steps12-card');
    if (s12Card) {
      s12Card.classList.toggle('hidden', stageModel !== 'lingbot_vla_v2');
      if (stageModel === 'lingbot_vla_v2' && DATA.lingbotSteps12) {
        window.VLACharts.renderSteps12WaterfallChart($('chart-steps12'), DATA.lingbotSteps12, state.targetFps);
        const guideTbl = $('table-steps12-guide');
        if (guideTbl) {
          const modBadge = m => {
            if (m === '动作专家') return 'badge-info';
            if (m === 'VLM 主干') return 'badge-pass';
            if (m === 'ViT 视觉') return 'badge-warn';
            return 'badge-neutral';
          };
          guideTbl.innerHTML = `
            <thead><tr>
              <th>优化步骤</th><th>改动模块</th><th>具体改动内容（痛点与做法）</th><th>量化方案 (VLM/MoE/稠密)</th>
              <th>被改模块耗时变化 (ms)</th><th class="num">端到端 (ms)</th><th class="num">纯模型 (ms)</th>
              <th class="num">FPS</th><th class="num">本步省时</th>
              <th class="num">vs A800 余弦 (Min)</th><th>vs A800 偏差 (全50步)</th><th class="num">GT 误差 (前10/全50)</th>
            </tr></thead>
            <tbody>${DATA.lingbotSteps12.map(s => `
              <tr style="${(s.idx === 9 || s.idx === 12) ? 'background:var(--accent-soft);' : ''}">
                <td><b>${esc(s.step)}</b></td>
                <td><span class="badge ${modBadge(s.module)}">${esc(s.module)}</span></td>
                <td class="wrap-cell" style="min-width:250px;">
                  <div><b>${esc(s.change)}</b></div>
                  ${s.problem ? `<div style="font-size:0.72rem;color:var(--text-secondary);margin-top:2px;">痛点：${esc(s.problem)}</div>` : ''}
                  ${s.method ? `<div style="font-size:0.72rem;color:var(--text-muted);margin-top:1px;">做法：${esc(s.method)}</div>` : ''}
                </td>
                <td><span class="badge badge-neutral" style="font-size:0.71rem;">${esc(s.quantScheme || '—')}</span></td>
                <td class="mono" style="font-size:0.76rem;white-space:nowrap;">${esc(s.moduleDelta || '—')}</td>
                <td class="num"><b>${fmt(s.totalMs, 2)}</b></td>
                <td class="num">${fmt(s.modelMs, 2)}</td>
                <td class="num"><span class="badge ${s.fps >= state.targetFps ? 'badge-pass' : 'badge-warn'}">${fmt(s.fps, 2)}</span></td>
                <td class="num mono" style="color:${s.saveMs > 0 ? 'var(--color-pass)' : 'var(--text-muted)'};font-weight:600;">${s.saveMs > 0 ? '−' + fmt(s.saveMs, 1) + ' ms' : '—'}</td>
                <td class="num mono">${s.idx === 2 ? '~0.9996' : s.cos.toFixed(5)} ${s.cosMin && s.idx !== 2 ? `<span style="color:var(--text-muted)">(${s.cosMin.toFixed(4)})</span>` : ''}</td>
                <td style="font-size:0.74rem;color:var(--text-secondary);white-space:nowrap;">${esc(s.vsA800Note || (fmt(s.vsA800Deg, 3) + '°'))}</td>
                <td class="num mono">${s.gt10Deg != null ? fmt(s.gt10Deg, 2) + '°' : '—'} / ${fmt(s.gt50Deg, 2)}°</td>
              </tr>`).join('')}
            </tbody>`;
        }
        $('table-step12-ops').innerHTML = `
          <thead><tr><th>排名</th><th>Action Expert 算子（第12步）</th><th class="num">每帧调用</th><th class="num">第10步 (ms)</th><th class="num">第12步 (ms)</th><th class="num">单次 (µs)</th><th class="num">占比</th><th>说明</th></tr></thead>
          <tbody>${(DATA.lingbotStep12Ops || []).map(o => `
            <tr>
              <td class="mono">${esc(o.rank)}</td>
              <td class="mono"><b>${esc(o.op)}</b></td>
              <td class="num">${o.calls}</td>
              <td class="num">${fmt(o.step10Ms, 2)}</td>
              <td class="num"><b>${fmt(o.step12Ms, 2)}</b></td>
              <td class="num">${fmt(o.us, 2)}</td>
              <td class="num">${fmt(o.pct, 1)}%</td>
              <td class="wrap-cell" style="font-size:0.74rem;color:var(--text-secondary);">${esc(o.desc)}</td>
            </tr>`).join('')}
          </tbody>`;
        const int8Tbl = $('table-int8-compare');
        if (int8Tbl && DATA.lingbotInt8Compare) {
          int8Tbl.innerHTML = `
            <thead><tr>
              <th>步骤</th><th>量化方案 (VLM/MoE/稠密)</th><th class="num">端到端 (ms)</th><th class="num">纯模型 (ms)</th>
              <th class="num">FPS</th><th class="num">VLM / 专家 (ms)</th><th class="num">权重</th>
              <th class="num">vs A800 余弦 (Min)</th><th class="num">vs A800 / GT50</th><th class="num">功耗 / 能耗</th><th>同步骤 FP8/NVFP4 对照</th>
            </tr></thead>
            <tbody>${DATA.lingbotInt8Compare.map(x => `
              <tr>
                <td><b>${esc(x.step)}</b></td>
                <td><span class="badge badge-neutral">${esc(x.quantScheme)}</span></td>
                <td class="num"><b>${fmt(x.totalMs, 2)}</b></td>
                <td class="num">${fmt(x.modelMs, 2)}</td>
                <td class="num"><b>${fmt(x.fps, 2)}</b></td>
                <td class="num">${fmt(x.vlmMs, 1)} / ${fmt(x.expertMs, 1)}</td>
                <td class="num">${fmt(x.weightGB, 2)} GB</td>
                <td class="num">${x.cos.toFixed(5)} <span style="color:var(--text-muted)">(${x.cosMin.toFixed(4)})</span></td>
                <td class="num">${fmt(x.vsA800Deg, 3)}° / ${fmt(x.gt50Deg, 2)}°</td>
                <td class="num">${fmt(x.powerW, 1)} W · ${fmt(x.energyJ, 1)} J</td>
                <td style="font-size:0.74rem;color:var(--text-secondary);">${esc(x.refLabel)}: <b>${fmt(x.refMs, 2)} ms</b> (Cos ${x.refCos.toFixed(5)})</td>
              </tr>`).join('')}
            </tbody>`;
        }
      }
    }

    // FLUX3-action dedicated Optimization & Bottleneck card
    const fluxCard = $('flux3-opt-card');
    if (fluxCard) {
      const showFlux = stageModel === 'flux3_action' && !!DATA.flux3OptSteps;
      fluxCard.classList.toggle('hidden', !showFlux);
      if (showFlux) {
        window.VLACharts.renderFluxOptWaterfallChart($('chart-flux3-waterfall'), DATA.flux3OptSteps, state.targetFps);
        const ffcTbl = $('table-flux3-fusion-cmp');
        if (ffcTbl && DATA.flux3FusionCompare) {
          const stepNum = (state.fltSteps === '4' || state.fltSteps === '2' || state.fltSteps === '1') ? Number(state.fltSteps) : null;
          const rowsCmp = stepNum ? DATA.flux3FusionCompare.filter(x => x.steps === stepNum) : DATA.flux3FusionCompare;
          const grpBadge = g => g === 'thor_fused' ? 'badge-pass' : (g === 'thor_nofusion' ? 'badge-fail' : ((g === 'thor_trt' || g === 'thor_framework') ? 'badge-warn' : (g === 'desktop_fused' ? 'badge-info' : 'badge-neutral')));
          const grpTxt = g => g === 'thor_fused' ? 'Thor 量化+融合' : (g === 'thor_nofusion' ? 'Thor 仅量化/无融合' : (g === 'thor_trt' ? 'TRT 单块实测' : (g === 'thor_framework' ? '社区框架实测' : (g === 'desktop_fused' ? '3090 同款融合亲测' : '桌面卡基线'))));
          ffcTbl.innerHTML = `
            <thead><tr>
              <th>步数</th><th>分组</th><th>平台 / 来源</th><th>推理框架</th><th>配置方案</th>
              <th class="num">端到端 / 纯模型 (ms)</th><th class="num">FPS</th><th>相对 RTX 3090</th><th>相对 RTX 4090</th><th>核心解读</th>
            </tr></thead>
            <tbody>${rowsCmp.map(x => `
              <tr style="${x.highlight ? 'background:var(--accent-soft);' : ''}">
                <td><b>${x.steps} 步</b></td>
                <td><span class="badge ${grpBadge(x.group)}" style="font-size:0.7rem;">${grpTxt(x.group)}</span></td>
                <td><b>${esc(x.platform)}</b><div style="font-size:0.69rem;color:var(--text-muted);">${esc(x.source)}</div></td>
                <td><span class="badge ${engineBadgeClass(x.framework)}" style="font-size:0.7rem;">${esc(x.framework)}</span></td>
                <td class="wrap-cell" style="min-width:200px;"><b>${esc(x.scheme)}</b></td>
                <td class="num mono"><b>${fmt(x.totalMs, 1)}</b>${x.modelMs != null ? ` <span style="color:var(--text-muted)">/ ${fmt(x.modelMs, 1)}</span>` : ''}</td>
                <td class="num mono"><b>${fmt(x.fps, 2)}</b></td>
                <td class="mono ${x.group === 'thor_fused' ? 'cell-good' : (x.group === 'thor_nofusion' ? 'cell-over' : '')}">${esc(x.vs3090)}</td>
                <td class="mono" style="font-size:0.74rem;">${esc(x.vs4090)}</td>
                <td class="wrap-cell" style="font-size:0.74rem;color:var(--text-secondary);min-width:200px;">${esc(x.note)}</td>
              </tr>`).join('')}
            </tbody>`;
        }
        const fpmTbl = $('table-flux3-precision-matrix');
        if (fpmTbl && DATA.flux3PrecisionMatrix) {
          fpmTbl.innerHTML = `
            <thead><tr>
              <th>方案名称与白话说明</th><th>推理框架</th><th>量化配比 (VAE/Qwen/DiT)</th>
              <th class="num">端到端 / 纯模型 (ms)</th><th class="num">FPS</th><th class="num">显存 (GB)</th>
              <th class="num">功耗 / 结温</th><th class="num">vs BF16 余弦 (Min) / 均差·最差</th>
              <th class="num">GT 双臂 / 夹爪</th><th class="num">JPEG 峰</th><th>选型结论</th>
            </tr></thead>
            <tbody>${DATA.flux3PrecisionMatrix.map(p => `
              <tr style="${p.highlight ? 'background:var(--accent-soft);' : ''}">
                <td class="wrap-cell" style="min-width:230px;">
                  <div><b>${esc(p.name)}</b></div>
                  <div style="font-size:0.72rem;color:var(--text-secondary);margin-top:2px;">${esc(p.plainDesc)}</div>
                </td>
                <td><span class="badge ${engineBadgeClass(p.framework)}" style="font-size:0.7rem;">${esc(p.framework)}</span></td>
                <td><span class="badge badge-neutral" style="font-size:0.7rem;">${esc(p.quantSplit)}</span></td>
                <td class="num mono"><b>${fmt(p.totalMs, 1)}</b> / ${fmt(p.modelMs, 1)}${p.coldMs ? `<div style="font-size:0.69rem;color:var(--text-muted);">冷态 ${p.coldMs} ms</div>` : ''}</td>
                <td class="num mono"><b>${fmt(p.fps, 3)}</b></td>
                <td class="num mono ${p.vramGB <= 13.6 ? 'cell-good' : ''}"><b>${fmt(p.vramGB, 2)}</b></td>
                <td class="num mono">${p.powerW ? fmt(p.powerW, 1) + ' W' : '—'}${p.tjC ? `<div style="font-size:0.69rem;color:var(--text-muted);">${fmt(p.tjC, 1)}°C</div>` : ''}</td>
                <td class="num mono">${p.cos != null ? p.cos.toFixed(5) : '—'}${p.cosMin != null ? ` <span style="color:var(--text-muted)">(${p.cosMin.toFixed(4)})</span>` : ''}${p.vbDeg != null ? `<div style="font-size:0.69rem;color:var(--text-secondary);">${fmt(p.vbDeg, 2)}°${p.vbMaxDeg != null ? ` / 最差 ${fmt(p.vbMaxDeg, 1)}°` : ''}</div>` : (p.accNote ? `<div style="font-size:0.69rem;color:var(--text-secondary);">${esc(p.accNote)}</div>` : '')}</td>
                <td class="num mono ${p.gtDeg != null ? (p.gtDeg <= 1.55 ? 'cell-good' : (p.gtDeg >= 2.0 ? 'cell-over' : 'cell-warn')) : ''}">${p.gtDeg != null ? `<b>${fmt(p.gtDeg, 2)}°</b>` : '—'}${p.gtGrip != null ? ` / ${p.gtGrip.toFixed(4)}` : ''}</td>
                <td class="num mono">${p.jpegRad != null ? p.jpegRad.toFixed(3) : '—'}</td>
                <td><span class="badge badge-${esc(p.tone)}">${esc(p.verdict)}</span></td>
              </tr>`).join('')}
            </tbody>`;
        }
        const fvaTbl = $('table-flux3-vpred-ablation');
        const fvaBar = $('flux3-vpred-filter');
        if (fvaTbl && DATA.flux3VpredAblation) {
          if (!state.vpredSuite) state.vpredSuite = 'all';
          const renderVpredTable = () => {
            const rows = state.vpredSuite === 'all'
              ? DATA.flux3VpredAblation
              : DATA.flux3VpredAblation.filter(r => r.suite === state.vpredSuite);
            fvaTbl.innerHTML = `
              <thead><tr>
                <th>引擎档位 / 未来帧</th><th class="num">Token</th><th class="num">端到端 p50 / p99</th><th class="num">FPS</th>
                <th class="num">上游固定 / DiT</th><th class="num">算量 / 权重访存</th><th class="num">全帧 / DiT 实测算力</th>
                <th class="num">整机 / GPU 功耗 (J/帧)</th><th class="num">GT 双臂 / 夹爪</th><th class="num">最差单关节 / 余弦</th><th>Roofline 瓶颈定性</th>
              </tr></thead>
              <tbody>${rows.map(r => {
                const rc = r.regimeTone === 'info' ? 'badge-info' : (r.regimeTone === 'warn' ? 'badge-warn' : 'badge-fail');
                const upPct = ((r.upMs / r.e2e) * 100).toFixed(0);
                const hl = r.frames === 0 ? 'background:rgba(5,150,105,0.06);' : (r.frames === 8 ? 'background:var(--accent-soft);' : '');
                const subTag = r.dbcache ? '全 4-bit + 第3步跳26层' : '全 4-bit · 不跳层';
                return `
                <tr style="${hl}">
                  <td><div><b>${esc(r.suiteLabel)}</b> · <span class="mono"><b>${r.frames} 帧</b></span></div><div style="font-size:0.69rem;color:var(--text-muted);">${subTag}</div></td>
                  <td class="num mono">${r.tok.toLocaleString()}</td>
                  <td class="num mono"><b>${fmt(r.e2e, 1)}</b> / ${fmt(r.p99, 1)} ms</td>
                  <td class="num mono ${r.fps >= 5 ? 'cell-good' : ''}"><b>${fmt(r.fps, 2)}</b></td>
                  <td class="num mono">${fmt(r.upMs, 1)} (${upPct}%) / ${fmt(r.ditMs, 1)}</td>
                  <td class="num mono">${fmt(r.flopsT, 2)}T / <b>${fmt(r.wtGB, 2)} GB</b></td>
                  <td class="num mono">${fmt(r.achT, 1)}T / ${fmt(r.achDitT, 1)}T</td>
                  <td class="num mono">${fmt(r.powerW, 1)}W / ${fmt(r.gpuW, 1)}W (${fmt(r.jpf, 1)}J)</td>
                  <td class="num mono ${r.gtDeg > 2.5 ? 'cell-over' : 'cell-good'}"><b>${fmt(r.gtDeg, 2)}°</b> / ${r.gtGrip.toFixed(4)}</td>
                  <td class="num mono ${r.vbMaxDeg > 15 ? 'cell-over' : 'cell-good'}">${fmt(r.vbMaxDeg, 2)}° / ${r.cosMean.toFixed(5)}</td>
                  <td class="wrap-cell" style="font-size:0.74rem;"><span class="badge ${rc}" style="font-size:0.68rem;margin-right:4px;">${esc(r.regime)}</span><span style="color:var(--text-secondary);">${esc(r.regimeDetail)}</span></td>
                </tr>`;
              }).join('')}
              </tbody>`;
          };
          if (fvaBar && !fvaBar.dataset.bound) {
            fvaBar.dataset.bound = '1';
            fvaBar.querySelectorAll('[data-vpred-suite]').forEach(btn => {
              btn.addEventListener('click', () => {
                state.vpredSuite = btn.dataset.vpredSuite;
                fvaBar.querySelectorAll('[data-vpred-suite]').forEach(b => b.classList.toggle('active', b === btn));
                renderVpredTable();
              });
            });
          }
          renderVpredTable();
        }
        const fgTbl = $('table-flux3-guide');
        if (fgTbl) {
          fgTbl.innerHTML = `
            <thead><tr>
              <th>优化步骤</th><th>改动模块</th><th>具体改动内容（痛点与做法）</th><th>量化方案 (VAE/Qwen/DiT)</th>
              <th>被改模块耗时变化 (ms)</th><th class="num">端到端 (ms)</th><th class="num">纯模型 (ms)</th>
              <th class="num">FPS</th><th class="num">本步省时</th><th class="num">显存 (GB)</th>
              <th class="num">vs BF16 余弦 (Min) / 偏差</th><th class="num">GT 双臂 / 夹爪</th>
            </tr></thead>
            <tbody>${DATA.flux3OptSteps.map(s => `
              <tr style="${s.highlight ? 'background:var(--accent-soft);' : ''}">
                <td><b>${esc(s.step)}</b></td>
                <td><span class="badge ${s.group === 'anti' ? 'badge-fail' : (s.group === 'fp8' || s.group === 'fp4' || s.group === 'v4' ? 'badge-pass' : (s.group === 'step' ? 'badge-info' : 'badge-neutral'))}">${esc(s.module)}</span></td>
                <td class="wrap-cell" style="min-width:250px;">
                  <div><b>${esc(s.title)}</b></div>
                  ${s.problem ? `<div style="font-size:0.72rem;color:var(--text-secondary);margin-top:2px;">痛点：${esc(s.problem)}</div>` : ''}
                  ${s.method ? `<div style="font-size:0.72rem;color:var(--text-muted);margin-top:1px;">做法：${esc(s.method)}</div>` : ''}
                </td>
                <td><span class="badge badge-neutral" style="font-size:0.71rem;">${esc(s.schemeTag)}</span></td>
                <td class="mono" style="font-size:0.75rem;white-space:nowrap;">${esc(s.moduleDelta || `${fmt(s.vaeMs, 0)}/${fmt(s.textMs, 0)}/${fmt(s.ditMs, 0)}`)}</td>
                <td class="num"><b>${fmt(s.totalMs, 1)}</b>${s.coldMs ? `<div style="font-size:0.69rem;color:var(--text-muted);">冷 ${fmt(s.coldMs, 0)}</div>` : ''}</td>
                <td class="num mono">${fmt(s.modelMs != null ? s.modelMs : (s.totalMs - 4.4), 1)}</td>
                <td class="num"><span class="badge ${s.fps >= 1.0 ? 'badge-pass' : (s.fps >= 0.8 ? 'badge-info' : 'badge-warn')}">${fmt(s.fps, 3)}</span></td>
                <td class="num mono" style="color:${s.saveMs > 0 ? 'var(--color-pass)' : 'var(--text-muted)'};font-weight:600;">${s.saveMs > 0 ? '−' + fmt(s.saveMs, 1) + ' ms' : '—'}</td>
                <td class="num mono">${fmt(s.vramGB, 2)}</td>
                <td class="num mono">${s.cos ? s.cos.toFixed(5) : '—'}${s.cosMin ? ` <span style="color:var(--text-muted)">(${s.cosMin.toFixed(4)})</span>` : ''}${s.vsBf16Deg != null ? `<div style="font-size:0.70rem;color:var(--text-secondary);">${fmt(s.vsBf16Deg, 3)}°</div>` : ''}</td>
                <td class="num mono">${fmt(s.gtDeg, 2)}° / ${fmt(s.gtGrip, 4)}</td>
              </tr>`).join('')}
            </tbody>`;
        }
        const fcTbl = $('table-flux3-colleague');
        if (fcTbl && DATA.flux3ColleagueCompare) {
          fcTbl.innerHTML = `
            <thead><tr>
              <th>去噪步数</th><th>RTX 3090（同事基线 ｜ 我方亲测融合 INT8）</th><th>同事 Thor T4000 最优</th>
              <th>我方 Thor 全栈 FP8（纯模型）</th><th>我方 Thor 4-bit / 极限（纯模型）</th>
              <th>较同事 Thor 提速</th><th>精度与鲁棒性说明 (8窗 GT / vs BF16 / JPEG)</th>
            </tr></thead>
            <tbody>${DATA.flux3ColleagueCompare.map(c => {
              const stepMatch = (state.fltSteps === '1' && c.steps === 1) || (state.fltSteps === '2' && c.steps === 2) || (state.fltSteps === '4' && c.steps === 4);
              return `
              <tr style="${stepMatch ? 'background:var(--accent-soft);' : ''}">
                <td><b>${esc(c.stepsLabel)}</b></td>
                <td class="mono">${esc(c.colleague3090)}</td>
                <td class="mono">${esc(c.colleagueThor)}</td>
                <td class="mono cell-good"><b>${esc(c.ourThorFp8)}</b></td>
                <td class="mono cell-good"><b>${esc(c.ourThorNvfp4)}</b></td>
                <td class="mono cell-good"><b>${esc(c.speedupVsColleagueThor)}</b></td>
                <td class="wrap-cell" style="font-size:0.75rem;color:var(--text-secondary);">${esc(c.accNote)}</td>
              </tr>`;
            }).join('')}
            </tbody>`;
        }
        const fpTbl = $('table-flux3-perfetto');
        if (fpTbl && DATA.flux3PerfettoOps) {
          fpTbl.innerHTML = `
            <thead><tr>
              <th>算子类别</th><th class="num">起点 BF16 (ms / 占比)</th><th class="num">旧 v2 全 NVFP4 (ms)</th>
              <th class="num">第 9 步全栈 FP8 (ms)</th><th class="num">第 10 步混精 (ms / 占比)</th><th class="num">优化效果</th><th>瓶颈根因与算子融合改法</th>
            </tr></thead>
            <tbody>${DATA.flux3PerfettoOps.map(o => `
              <tr>
                <td><b>${esc(o.cat)}</b></td>
                <td class="num mono">${fmt(o.s0Ms, 1)} (${fmt(o.s0Pct, 1)}%)</td>
                <td class="num mono">${fmt(o.s4cMs, 1)}</td>
                <td class="num mono">${fmt(o.s9Ms, 1)}</td>
                <td class="num mono"><b>${fmt(o.s10Ms, 1)}</b> (${fmt(o.s10Pct, 1)}%)</td>
                <td class="num mono ${o.deltaTone === 'good' ? 'cell-good' : (o.deltaTone === 'warn' ? 'cell-warn' : '')}">${esc(o.deltaText)}</td>
                <td class="wrap-cell" style="font-size:0.75rem;color:var(--text-secondary);">${esc(o.note)}</td>
              </tr>`).join('')}
            </tbody>`;
        }
      }
    }

    // Dynamic spotlight cards
    if (stageModel === 'lingbot_vla_v2') {
      $('spotlight-left-title').textContent = '优化前（第 3 步）动作专家 6 项热点剖析（Perfetto 定位依据）';
      $('spotlight-left-desc').textContent = '第 1 步 CUDA Graph 消除 228.9 ms 派发气泡，第 4–9 步精准击破 ④c 注意力 + ④d RoPE/Norm/Router';
      window.VLACharts.renderLingbotInternalChart($('chart-spotlight-left'), DATA.lingbotExpertInternal);

      $('spotlight-right-title').textContent = 'LingBot 端侧优化总览：已落地 12 步 (167 ms) + 剩余 2 处无损融合 (→ 145 ms)';
      $('spotlight-right-desc').textContent = '剩余仅剩 TRT VLM FMHA_v2 (-11ms) 与 ViT 2D RoPE 融合 (-9ms)，预计可达 ~6.9 FPS';
      window.VLACharts.renderRoadmapChart($('chart-spotlight-right'), DATA.lingbotRoadmap, state.targetFps);
    } else if (stageModel === 'flux3_action') {
      $('spotlight-left-title').textContent = 'FLUX3-action Perfetto 算子 X 光剖析（13,766 核 → 4,218 核）';
      $('spotlight-left-desc').textContent = 'Eager 逐元素 (1,597→14.5ms, −99.1%) + 拷贝 (311→5.9ms, −98.1%) + TE 量化税 (127→5.6/40.6ms) + NA2D (34→15.5ms) 全面击破';
      window.VLACharts.renderFluxPerfettoCompareChart($('chart-spotlight-left'), DATA.flux3PerfettoProfiles);

      $('spotlight-right-title').textContent = '算法-硬件协同消融：减步数（保 8 帧）vs 同引擎 v4 砍视频帧（8→0 帧）';
      $('spotlight-right-desc').textContent = '绿/紫线保 8 帧减步数（GT 始终 ≤1.8°）；红/橙线为同引擎 v4 实测 8→4→2→1→0 帧（0 帧达 170–186 ms / 5.4–5.9 FPS，但不重训 4 帧最差单关节即歪 33.6°、0 帧误差升至 6.87°，证实 5–6 FPS 必须算法重训纯动作）';
      window.VLACharts.renderFluxAblationTradeoffChart($('chart-spotlight-right'), DATA.flux3Ablations);
    } else {
      $('spotlight-left-title').textContent = 'TRT 10.16 #5012 NVFP4 掉精度排查与 gateup_proj 满血修复';
      $('spotlight-left-desc').textContent = '17 层 MLP Myelin 哈希串台导致 -0.587 / 0.676，合并 gateup_proj 后恢复 0.99938 + 63.5 ms Graph';
      window.VLACharts.renderBug5012Chart($('chart-spotlight-left'), DATA.bug5012Steps);

      $('spotlight-right-title').textContent = '当前模型能效排行榜 (FPS / Watt)';
      $('spotlight-right-desc').textContent = '车载 Thor T4000 vs 桌面 RTX 3090 vs 云端 A800 vs Orin NX 16G';
      window.VLACharts.renderEfficiencyChart($('chart-spotlight-right'), DATA.runs.filter(r => r.modelId === stageModel));
    }
  }

  /* ------------------------------------------------------------------------
     Tab 4: System Resources (Memory / CPU Cores / Power & Efficiency)
     ------------------------------------------------------------------------ */
  function renderResourcesTab(an) {
    const resMulti = modelHasMultiSteps(state.modelId);
    const modelRuns = DATA.runs.filter(r => r.modelId === state.modelId && r.tag !== 'bug' && (!resMulti || (matchesStepFilter(r, state.fltSteps) && matchesCoreFilter(r))));
    const thorBest = modelRuns
      .filter(r => r.hwId === 'thor_t4000' && r.memPeakGB)
      .sort((a, b) => (a.memPeakGB - b.memPeakGB) || ((a.totalMs || 9999) - (b.totalMs || 9999)))[0];
    const thorBf16 = modelRuns.find(r => r.hwId === 'thor_t4000' && r.quant === 'BF16' && r.memPeakGB);
    const memSavedPct = (thorBest && thorBf16) ? ((1 - thorBest.memPeakGB / thorBf16.memPeakGB) * 100) : null;

    const lowestCpu = modelRuns.filter(r => r.hwId === 'thor_t4000' && typeof r.cpuCoresUsed === 'number').sort((a, b) => a.cpuCoresUsed - b.cpuCoresUsed)[0];
    const bestEff = modelRuns.filter(r => r.fps && r.powerW).map(r => ({ ...r, eff: r.fps / r.powerW })).sort((a, b) => b.eff - a.eff)[0];

    // Model-scoped CPU KPI (never mix LingBot 12-step data into other models)
    const thorCpuRuns = modelRuns.filter(r => r.hwId === 'thor_t4000' && typeof r.cpuCoresUsed === 'number');
    let cpuKpiHtml;
    if (state.modelId === 'lingbot_vla_v2') {
      cpuKpiHtml = `<div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">LingBot 在 Thor 上最忙单核均值 (Eager → 融合图)</span><span class="src-pill src-measured">真机实测</span></div>
        <span class="kpi-value" style="color:var(--color-pass)">93.9% → 6.8%–7.6%</span>
        <span class="kpi-sub">双 Graph 降 86.6%，ViT 静态图再降 5.4%；全核均值仅 1.2%–1.8%</span>
      </div>`;
    } else {
      const noG = thorCpuRuns.filter(r => !r.cudaGraph).map(r => r.cpuCoresUsed);
      const gr = thorCpuRuns.filter(r => r.cudaGraph).map(r => r.cpuCoresUsed);
      const gmin = gr.length ? Math.min.apply(null, gr) : null;
      const gmax = gr.length ? Math.max.apply(null, gr) : null;
      const val = !gr.length ? '—' : (noG.length ? `${fmt(Math.max.apply(null, noG), 2)} 核 → ${fmt(gmin, 2)}–${fmt(gmax, 2)} 核` : `${fmt(gmin, 2)}–${fmt(gmax, 2)} 核`);
      cpuKpiHtml = `<div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">${an.model.shortName} 在 Thor 上 CPU 占核${noG.length ? '：未开 Graph → 开 CUDA Graph' : '（开 CUDA Graph）'}</span><span class="src-pill src-measured">真机实测</span></div>
        <span class="kpi-value" style="color:var(--color-pass)">${val}</span>
        <span class="kpi-sub">${gr.length ? `Thor 共 12 核，开 Graph 后仅占 ${fmt((gmax / 12) * 100, 1)}% 以内，其余留给 ROS2 / SLAM` : '暂无 CPU 实测'}</span>
      </div>`;
    }

    $('resource-kpis').innerHTML = `
      ${cpuKpiHtml}
      <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Thor 最低常驻内存 / GPU 显存 (${an.model.shortName})</span><span class="src-pill src-measured">真机实测</span></div>
        <span class="kpi-value" style="color:var(--chart-c1)">${state.modelId === 'lingbot_vla_v2' ? '5.28 GB 显存' : (thorBest ? fmt(thorBest.memPeakGB, 2) + ' GB' : '—')}</span>
        <span class="kpi-sub">${state.modelId === 'lingbot_vla_v2' ? '离线部署 RSS 8.38 GB (峰 8.39 GB，较在线脚本 -71%；64G 实测剩 ~43 GB)' : (memSavedPct ? `相对 BF16 压缩 ${fmt(memSavedPct, 0)}% (${esc(thorBest.scheme)})` : '统一内存 59 GiB 可用')}</span>
      </div>
      <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">全场最高能效比 / 单帧能耗</span><span class="src-pill src-measured">真机实测</span></div>
        <span class="kpi-value" style="color:var(--chart-c5)">${bestEff ? bestEff.eff.toFixed(3) + ' FPS/W' : '—'}</span>
        <span class="kpi-sub">${bestEff ? `${esc(bestEff.platformLabel)} · ${fmt(bestEff.powerW, 1)}W · ${fmt(bestEff.powerW / bestEff.fps, 1)} J/帧` : '—'}</span>
      </div>
      <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">${state.modelId === 'flux3_action' ? '24G 独显 vs 64G Thor 显存红线' : 'Orin NX 16G / 香橙派 20T CPU 状态'}</span><span class="src-pill src-measured">真机实测</span></div>
        <span class="kpi-value" style="color:${state.modelId === 'flux3_action' ? 'var(--color-pass)' : 'var(--color-warn)'}">${state.modelId === 'flux3_action' ? 'Thor 零 Offload' : 'Orin 最忙核 82.9%'}</span>
        <span class="kpi-sub">${state.modelId === 'flux3_action' ? '25.4 GB 权重在 24G 3090/4090 必卸载，Orin 16G 直接 OOM；Thor 64G 全常驻仍剩 &gt;30 GB，但满载功耗达 72–79W' : 'Orin NX 4 块 INT8 隔离进程占 0.83 核（最忙核 82.9%，无 Graph）；香橙派 CANN .om 离线整图仅占 0.05–0.08 核（最忙核 4.3%–7.2%），瓶颈 100% 在 NPU 访存'}</span>
      </div>
    `;

    // CPU focus card: LingBot shows its 12-step evolution, other models show their own per-run CPU table
    const isLb = state.modelId === 'lingbot_vla_v2';
    $('cpu-focus-lingbot').classList.toggle('hidden', !isLb);
    $('cpu-focus-generic').classList.toggle('hidden', isLb);
    if (isLb && DATA.lingbotSteps12) {
      $('cpu-focus-title').textContent = 'LingBot-VLA-V2 · Thor T4000 端侧 CPU 占用专题：12 步优化中最忙单核的两阶段下降';
      $('cpu-focus-desc').innerHTML = '只看全核均值会漏掉问题，要盯「最忙单核」：起点 Python 逐算子派发顶满单核 93.9%，经双 Graph + ViT 静态图后降至 6.8%–7.6%，释放 &gt;98% 算力给 ROS2 / SLAM / 运控';
      window.VLACharts.renderCpuStepCurveChart($('chart-cpu-step-curve'), DATA.lingbotSteps12);
      window.VLACharts.renderPowerMemoryStepChart($('chart-power-step-curve'), DATA.lingbotSteps12);
      $('table-steps12-hw').innerHTML = `
        <thead>
          <tr>
            <th>步骤</th><th>阶段方案</th><th>量化方案 (VLM/MoE/稠密)</th><th class="num">FPS</th><th class="num">活跃权重</th>
            <th class="num">GPU 核显存</th><th class="num">RSS (HWM)</th>
            <th class="num">CPU 全核均值</th><th class="num">最忙单核均值</th>
            <th class="num">GPU 利用率</th><th class="num">整板 (GPU核) W</th><th class="num">温度</th><th class="num">单帧能耗 / 能效</th>
          </tr>
        </thead>
        <tbody>
          ${DATA.lingbotSteps12.map(s => `
            <tr style="${(s.idx === 9 || s.idx === 12) ? 'background:var(--accent-soft);font-weight:600;' : ''}">
              <td><b>${esc(s.step)}</b></td>
              <td>${esc(s.short)}<div style="font-size:0.71rem;color:var(--text-muted);">${esc(s.module)}</div></td>
              <td><span class="badge badge-neutral" style="font-size:0.71rem;">${esc(s.quantScheme || '—')}</span></td>
              <td class="num"><b>${fmt(s.fps, 2)}</b></td>
              <td class="num">${fmt(s.weightGB, 2)} GB</td>
              <td class="num">${fmt(s.gpuVramGB, 2)} GB</td>
              <td class="num" title="${esc(s.rssNote || '')}">${fmt(s.rssGB, 2)} <span style="color:var(--text-muted)">(${fmt(s.hwmGB, 1)})</span>${(s.idx === 9 || s.idx === 12) ? ' <span style="font-size:0.68rem;color:var(--color-pass);font-weight:700;">离线</span>' : ' <span style="font-size:0.67rem;color:var(--text-muted);">在线</span>'}</td>
              <td class="num">${fmt(s.cpuAvgPct, 1)}%</td>
              <td class="num ${s.cpuMaxCorePct > 50 ? 'cell-over' : (s.cpuMaxCorePct > 10 ? 'cell-warn' : 'cell-good')}"><b>${fmt(s.cpuMaxCorePct, 1)}%</b></td>
              <td class="num">${fmt(s.gpuUtil, 1)}%</td>
              <td class="num">${fmt(s.powerTotalW, 1)} <span style="color:var(--text-muted)">(${fmt(s.powerGpuW, 1)})</span></td>
              <td class="num">${fmt(s.tempC, 1)}°C</td>
              <td class="num"><b>${fmt(s.energyJ, 1)} J</b> <span style="color:var(--text-muted)">(${s.fpsPerW.toFixed(3)})</span></td>
            </tr>
          `).join('')}
        </tbody>
      `;
    } else {
      $('cpu-focus-title').textContent = `${an.model.name} · 各芯片 CPU 占用实测对比`;
      $('cpu-focus-desc').textContent = '端侧最关心 CPU 能不能留给 ROS2 / SLAM：下表按芯片列出每种方案占用的等效核数、占总核数比例与是否开启 CUDA Graph（数据仅来自当前所选模型）';
      const hwMapCpu = Object.fromEntries(DATA.hardware.map(h => [h.id, h]));
      const cpuRows = modelRuns.filter(r => typeof r.cpuCoresUsed === 'number')
        .slice().sort((x, y) => x.hwId.localeCompare(y.hwId) || x.cpuCoresUsed - y.cpuCoresUsed);
      $('table-cpu-model').innerHTML = cpuRows.length ? `
        <thead><tr><th>平台</th><th>方案</th><th>CUDA Graph</th><th class="num">CPU 占核</th><th class="num">占总核数</th><th class="num">最忙单核均值</th><th class="num">单核峰值</th><th class="num">GPU 利用率</th><th>采样说明</th></tr></thead>
        <tbody>${cpuRows.map(r => {
          const tot = (hwMapCpu[r.hwId] || {}).cpuCores || 0;
          const pct = tot ? (r.cpuCoresUsed / tot) * 100 : null;
          const cls = r.cpuCoresUsed >= 0.5 ? 'cell-warn' : 'cell-good';
          return `<tr>
            <td><span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${window.VLACharts.hwColor(r.hwId)};margin-right:5px;"></span><b>${esc(r.platformLabel)}</b></td>
            <td style="white-space:normal;min-width:200px">${esc(r.scheme)}</td>
            <td>${r.cudaGraph ? '<span class="badge badge-pass">开启</span>' : '<span class="badge badge-warn">未开</span>'}</td>
            <td class="num ${cls}"><b>${fmt(r.cpuCoresUsed, 2)}</b> / ${tot || '—'} 核</td>
            <td class="num">${pct != null ? fmt(pct, 1) + '%' : '—'}</td>
            <td class="num">${r.cpuMaxCorePct != null ? fmt(r.cpuMaxCorePct, 1) + '%' : '<span style="color:var(--text-muted)">未测</span>'}</td>
            <td class="num">${r.cpuPeakCorePct != null ? fmt(r.cpuPeakCorePct, 0) + '%' : '<span style="color:var(--text-muted)">未测</span>'}</td>
            <td class="num">${r.gpuUtil != null ? fmt(r.gpuUtil, 1) + '%' : '—'}</td>
            <td style="font-size:0.74rem;color:var(--text-secondary);white-space:normal;min-width:180px">${esc(r.cpuNote || '—')}</td></tr>`;
        }).join('')}</tbody>` : '<tbody><tr><td style="padding:20px;text-align:center;color:var(--text-muted)">该模型暂无 CPU 实测记录</td></tr></tbody>';
    }

    // 60-minute continuous soak test card (LingBot only)
    const soakCard = $('lingbot-soak60-card');
    if (soakCard) {
      const soak = DATA.lingbotSoak60;
      const showSoak = isLb && !!soak;
      soakCard.classList.toggle('hidden', !showSoak);
      if (showSoak) {
        $('soak60-subtitle').textContent = `${soak.window} · ${soak.platform} 满速连跑 ${fmt(soak.durationS, 1)} s（${soak.frames.toLocaleString()} 帧，冷启 ${fmt(soak.coldStart.procToReadyS, 1)} s），验证长时热稳、锁频、P99 抖动与零内存泄漏`;
        const vItems = [
          { label: '可用性 (21,414 帧 / 0 NaN)', cls: 'badge-pass', val: 'PASS' },
          { label: '延迟与抖动 (P99 168.4ms / 超250ms 0%)', cls: 'badge-pass', val: 'PASS' },
          { label: '温控与锁频 (100% 1530MHz / 峰 79.9°C)', cls: 'badge-pass', val: 'PASS' },
          { label: '内存泄漏 (CUDA Δ0.00MB / RSS +1.35MB)', cls: 'badge-pass', val: 'PASS' },
          { label: '热态精度 (GT 0.78°/1.98°不变 · 单维极值触警)', cls: 'badge-warn', val: '单维告警' }
        ];
        $('soak60-verdicts').innerHTML = vItems.map(v => `<span class="badge ${v.cls}">${esc(v.label)} · <b>${v.val}</b></span>`).join('');
        $('soak60-kpis').innerHTML = `
          <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">60 分钟端到端延迟 / 帧率</span><span class="src-pill src-measured">21,414 帧</span></div>
            <span class="kpi-value" style="color:var(--color-pass)">${fmt(soak.latency.meanMs, 2)} ms · ${fmt(soak.latency.fps, 2)} FPS</span>
            <span class="kpi-sub">P99 ${fmt(soak.latency.p99Ms, 2)} / Max ${fmt(soak.latency.maxMs, 2)} ms · 首尾漂移 ${soak.latency.driftPct}% · 超 250ms 为 0%</span>
          </div>
          <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">GPU / CPU 频率与占核</span><span class="src-pill src-measured">零降频</span></div>
            <span class="kpi-value" style="color:var(--chart-c1)">1530 MHz (100%)</span>
            <span class="kpi-sub">CPU 锁 ${fmt(soak.hw.cpuFreqMinMHz, 0)} MHz · 等效 ${fmt(soak.hw.cpuEqCores, 2)}/12 核 (${fmt(soak.hw.cpuAvgPct, 2)}%) · 最忙核均 ${fmt(soak.hw.cpuMaxCoreMeanPct, 2)}%</span>
          </div>
          <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">稳态结温 / 功耗 / 风扇</span><span class="src-pill src-measured">Δoc = 0</span></div>
            <span class="kpi-value" style="color:var(--chart-c5)">${fmt(soak.hw.tjMeanC, 1)}°C · ${fmt(soak.hw.pwrTotMeanW, 1)} W</span>
            <span class="kpi-sub">芯片结温 tj 峰 ${fmt(soak.hw.tjMaxC, 1)}°C (降频线 109°C · 风扇仅 ${fmt(soak.hw.fanPctMax, 1)}%) · 2 分钟回温至 ${fmt(soak.hw.cooldownEndC, 1)}°C · ${fmt(soak.hw.energyJ, 2)} J/帧</span>
          </div>
          <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">1 小时内存 / 显存稳定性</span><span class="src-pill src-measured">零泄漏</span></div>
            <span class="kpi-value" style="color:var(--color-pass)">CUDA Δ0.00 MB</span>
            <span class="kpi-sub">CUDA 常驻 ${fmt(soak.memory.cudaAllocGB, 2)} GB + TRT ${fmt(soak.memory.trtEngineGB, 2)} GB · RSS ${fmt(soak.memory.bootRssGB, 2)}→${fmt(soak.memory.endRssGB, 2)} GB (+${fmt(soak.memory.rssDeltaMB, 2)} MB/h)</span>
          </div>
        `;
        window.VLACharts.renderSoakLatencyChart($('chart-soak60-latency'), soak);
        window.VLACharts.renderSoakThermalPowerChart($('chart-soak60-thermal'), soak);
        $('table-soak60-buckets').innerHTML = `
          <thead>
            <tr>
              <th>桶</th><th>时段</th><th class="num">帧数</th><th class="num">均值 (ms)</th><th class="num">P95</th><th class="num">P99</th><th class="num">Max</th>
              <th class="num">CPU 均/最忙 (%)</th><th class="num">GPU 均 (%)</th><th class="num">GPU 最低频</th>
              <th class="num">结温 tj 峰 (°C)</th><th class="num">整板/GPU (W)</th><th class="num">PWM 峰</th><th class="num">RSS (MB)</th>
            </tr>
          </thead>
          <tbody>
            ${soak.buckets.map(b => `
              <tr>
                <td><b>#${b.bucket + 1}</b></td>
                <td class="mono">${esc(b.label)}</td>
                <td class="num">${b.frames}</td>
                <td class="num"><b>${fmt(b.meanMs, 2)}</b></td>
                <td class="num">${fmt(b.p95Ms, 2)}</td>
                <td class="num">${fmt(b.p99Ms, 2)}</td>
                <td class="num">${fmt(b.maxMs, 2)}</td>
                <td class="num">${fmt(b.cpuAvgPct, 2)} / ${fmt(b.cpuMaxPct, 2)}</td>
                <td class="num">${fmt(b.gpuUtilPct, 1)}</td>
                <td class="num cell-good"><b>${fmt(b.clockMinMHz, 0)}</b></td>
                <td class="num">${fmt(b.tjMaxC, 2)}</td>
                <td class="num">${fmt(b.pwrTotW, 2)} / ${fmt(b.pwrGpuW, 2)}</td>
                <td class="num">${b.pwmMax} <span style="color:var(--text-muted)">(${fmt(b.pwmMax / 2.55, 0)}%)</span></td>
                <td class="num">${fmt(b.rssMB, 1)}</td>
              </tr>
            `).join('')}
          </tbody>
        `;
        $('soak60-acc-note').innerHTML = `<b>热态精度核查说明（脚本原始判定：hot_accuracy = ${esc(soak.verdicts.hot_accuracy)}）</b>：${esc(soak.accuracy.note)}`;
        const cr = soak.accuracy.coldRepeat;
        const hv = soak.accuracy.hotVsT0;
        const t0 = soak.accuracy.t0;
        const ht = soak.accuracy.hot;
        $('table-soak60-drift').innerHTML = `
          <thead>
            <tr>
              <th>检查节点</th><th class="num">累计帧数</th><th class="num">vs t0 最低余弦</th><th class="num">物理双臂均差 (°)</th><th class="num">物理双臂最大差 (°)</th>
              <th class="num">归一化最大差</th><th class="num">vs A800 全50步 (°)</th><th class="num">GT 前10/全50 (°)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><b>t=0 冷态重复性基线</b></td><td class="num">0</td>
              <td class="num">${cr.cosMin.toFixed(6)}</td><td class="num">${fmt(cr.physArmMeanDeg, 4)}°</td><td class="num">${fmt(cr.physArmMaxDeg, 3)}°</td>
              <td class="num">${cr.normMaxDiff.toFixed(4)}</td><td class="num">${fmt(t0.vsA800All50Deg, 3)}°</td><td class="num">${fmt(t0.gtF10Deg, 2)}° / ${fmt(t0.gtAll50Deg, 2)}°</td>
            </tr>
            ${soak.driftChecks.map(d => `
              <tr>
                <td>压中巡检 · <b>${d.min} 分钟</b> (${esc(d.ts)})</td><td class="num">${d.frames.toLocaleString()}</td>
                <td class="num cell-good">${d.cosMin.toFixed(6)}</td><td class="num">${fmt(d.physArmMeanDeg, 4)}°</td><td class="num">${fmt(d.physArmMaxDeg, 3)}°</td>
                <td class="num">${d.normMaxDiff.toFixed(4)}</td><td class="num" style="color:var(--text-muted)">—</td><td class="num" style="color:var(--text-muted)">—</td>
              </tr>
            `).join('')}
            <tr style="background:var(--accent-soft);font-weight:600;">
              <td><b>t=60m 压后全量 64 帧热态复检</b></td><td class="num">${soak.frames.toLocaleString()}</td>
              <td class="num">${hv.cosMin.toFixed(6)}</td><td class="num cell-good">${fmt(hv.physArmMeanDeg, 4)}°</td><td class="num cell-warn">${fmt(hv.physArmMaxDeg, 3)}°</td>
              <td class="num cell-warn"><b>${hv.normMaxDiff.toFixed(4)}</b></td><td class="num cell-good">${fmt(ht.vsA800All50Deg, 3)}°</td><td class="num cell-good">${fmt(ht.gtF10Deg, 2)}° / ${fmt(ht.gtAll50Deg, 2)}°</td>
            </tr>
          </tbody>
        `;
      }
    }

    window.VLACharts.renderMemoryResourceChart($('chart-mem-res'), modelRuns, DATA.hardware);
    window.VLACharts.renderCpuResourceChart($('chart-cpu-res'), modelRuns, DATA.hardware);
    window.VLACharts.renderEfficiencyChart($('chart-efficiency'), modelRuns);

    $('table-cpu-notes').innerHTML = `
      <thead>
        <tr>
          <th>平台</th>
          <th>CPU 规格</th>
          <th>采样口径</th>
          <th>Eager / 拆块占核</th>
          <th>CUDA Graph 稳态占核</th>
          <th>工程部署建议</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><b>Jetson Thor T4000</b></td>
          <td>12 核 Arm Neoverse-V3AE</td>
          <td>tegrastats 250ms 逐核均值</td>
          <td class="mono">0.76–1.01 核 (单核 100%)</td>
          <td class="mono" style="color:var(--color-pass);font-weight:700;">0.04–0.16 核 (0.3%–1.4%)；最忙单核均值 5.0%–8.5%</td>
          <td class="wrap-cell">必须保持整图/双图 CUDA Graph，释放 >98.7% CPU 给真机 ROS2、相机驱动与 SLAM</td>
        </tr>
        <tr>
          <td><b>Jetson AGX Orin 64G</b></td>
          <td>12 核 Arm Cortex-A78AE @ 2.2 GHz</td>
          <td>tegrastats + /proc 隔离进程 250ms 稳态</td>
          <td class="mono">0.90 核 (最忙线程均值 88.7%, 峰 95.2%)</td>
          <td class="mono" style="color:var(--color-pass);font-weight:700;">0.026 核 (0.21%)；最忙线程均值 2.2% (峰 7.8%)</td>
          <td class="wrap-cell">TRT 10.3 3 块单图 CUDA Graph 达 5.85 FPS (55.3 W, 2.4 GB HWM)，CPU 占用压低 97% 释放绝大部分核给 ROS2；受 Ampere 无 FP8/FP4 限制仍慢于 Thor 2.15×</td>
        </tr>
        <tr>
          <td><b>Jetson Orin NX 16G</b></td>
          <td>8 核 Arm Cortex-A78AE</td>
          <td>tegrastats 逐核 (含真机后台)</td>
          <td class="mono">h=50 隔离进程 0.83 核，最忙单核均值 82.9%；h=10 整机差分口径 5.37 核 (净增 +0.22)</td>
          <td class="mono">4 块拆块无法单 Graph</td>
          <td class="wrap-cell">纯 TRT 零 PyTorch 可将整机内存从 14.24 GB 压至 7.62 GB，但算力与 25W 墙限制仅 0.95 FPS；TRT 8.6 无 Graph 拆块逐层派发吃掉近 1 个 ARM 核（开 BlockingSync 仍 84.0%），CPU 同样吃紧</td>
        </tr>
        <tr>
          <td><b>香橙派 AIpro 20T</b></td>
          <td>4 核 Arm (3 Ctrl + 1 AI CPU)</td>
          <td>/proc/self/task + npu-smi 250ms 稳态</td>
          <td class="mono">0.05–0.08 核 (1.3%–2.1%)；最忙单核均值 4.3%–7.2%</td>
          <td class="mono" style="color:var(--color-pass);font-weight:700;">CANN .om 离线硬件整图 (低 CPU 调度)</td>
          <td class="wrap-cell">纯进程 CPU 极低且净内存仅 3.53–4.63 GB，但 NPU 实测 mte2_ratio=99.9% 搬运堵死（仅 0.12–0.37 FPS）；适合 2D 质检 / YOLO / 小脑节点</td>
        </tr>
        <tr>
          <td><b>RTX 3090 (24G)</b></td>
          <td>20 核 x86 宿主机</td>
          <td>/proc/self/stat 10s 稳态</td>
          <td class="mono">1.00–1.10 核 (5.0%–5.5%)</td>
          <td class="mono">1.15–1.20 核 (5.8%–6.0%)</td>
          <td class="wrap-cell">Linux CUDA 默认 spin-wait 占满 ~1 个等待核，纯前后处理仅 ~0.15 核；可设 BlockingSync 释放</td>
        </tr>
        <tr>
          <td><b>A800 80G (云端)</b></td>
          <td>14 核容器配额 (128 核宿主)</td>
          <td>/proc/self/stat 10s 稳态</td>
          <td class="mono">1.83 核 (64线程 OpenMP 抢占)</td>
          <td class="mono">1.00–1.11 核 (限 4 线程)；最忙单核均值 97%+ (CUDA 自旋等待)</td>
          <td class="wrap-cell">共享宿主机务必设置 OMP_NUM_THREADS=4 防线程抢占，可将 CPU 预处理从 1,132 ms 降至 9.8 ms</td>
        </tr>
      </tbody>
    `;
  }

  /* ------------------------------------------------------------------------
     Tab 5: Accuracy, Tail Risk & GT Analysis
     ------------------------------------------------------------------------ */
  function renderAccuracyTab() {
    const key = state.accModel;
    document.querySelectorAll('#acc-model-switch [data-acc-model]').forEach(b => {
      b.classList.toggle('active', b.dataset.accModel === key);
    });
    const acc = DATA.accuracyDetail[key];
    if (!acc) return;

    const isFluxAcc = key === 'flux3_action';
    const fluxPanel = $('acc-flux3-panel');
    const stdCharts = $('acc-standard-charts');
    const subCard = $('subtask-card');
    const jCard = $('joints14-card');
    const accStepBar = $('acc-step-filter-bar');

    if (fluxPanel) fluxPanel.classList.toggle('hidden', !isFluxAcc);
    if (stdCharts) stdCharts.classList.toggle('hidden', isFluxAcc);
    if (subCard) subCard.classList.toggle('hidden', isFluxAcc);
    if (accStepBar) accStepBar.classList.toggle('hidden', !isFluxAcc);

    if (isFluxAcc) {
      const activeAccStep = state.fltSteps || '4';
      const accRowsAll = acc.rows || [];
      if (accStepBar) {
        const cnt = {
          '4': accRowsAll.filter(r => !r.archAblation && r.steps === 4).length,
          '2': accRowsAll.filter(r => !r.archAblation && r.steps === 2).length,
          '1': accRowsAll.filter(r => !r.archAblation && r.steps === 1).length,
          arch_ablation: accRowsAll.filter(r => !!r.archAblation).length,
          all: accRowsAll.length
        };
        const items = [
          { key: '4', label: '4 步 (默认)', n: cnt['4'] },
          { key: '2', label: '2 步', n: cnt['2'] },
          { key: '1', label: '1 步', n: cnt['1'] },
          { key: 'arch_ablation', label: '减视频帧消融', n: cnt.arch_ablation },
          { key: 'all', label: '全部', n: cnt.all }
        ].filter(x => x.n > 0);
        accStepBar.innerHTML = `<span class="step-filter-label">按去噪步数拆分精度表：</span>` + items.map(it =>
          `<button type="button" class="step-pill ${activeAccStep === it.key ? 'active' : ''}" data-acc-step="${it.key}">${esc(it.label)} <span class="step-cnt">(${it.n})</span></button>`
        ).join('');
        accStepBar.querySelectorAll('[data-acc-step]').forEach(btn => {
          btn.addEventListener('click', () => setStepFilter(btn.dataset.accStep));
        });
      }
      const accRows = accRowsAll.filter(r => {
        if (activeAccStep === 'all') return true;
        if (activeAccStep === 'arch_ablation') return !!r.archAblation;
        const n = Number(activeAccStep);
        if (!Number.isFinite(n)) return true;
        return !r.archAblation && r.steps === n;
      });
      $('acc-tail-title').textContent = `【FLUX3-action CoT · ${stepFilterLabel(activeAccStep)} · zerith_flux15p 8 窗口】量化精度实测总表（vs Thor BF16 & GT 真值）`;
      $('table-tail-acc').innerHTML = `
        <thead>
          <tr>
            <th>配置方案</th>
            <th>步数 / 视频帧</th>
            <th class="num">端到端 (ms)</th>
            <th class="num">GT 双臂 (rad / °)</th>
            <th class="num">GT 夹爪</th>
            <th class="num">GT 腰部</th>
            <th class="num">vs BF16 均差 (°)</th>
            <th class="num">vs BF16 最大 (°)</th>
            <th class="num">余弦均值 (Min)</th>
            <th class="num">JPEG vs Raw 峰 (rad)</th>
            <th>结论</th>
          </tr>
        </thead>
        <tbody>
          ${accRows.map(r => `
            <tr style="${r.highlight ? 'background:var(--accent-soft);' : ''}">
              <td><b>${esc(r.name)}</b></td>
              <td><span class="badge badge-neutral">${esc(r.cfg)}</span></td>
              <td class="num mono">${fmt(r.totalMs, 1)}</td>
              <td class="num mono ${r.gtDeg != null ? (r.gtDeg <= 1.6 ? 'cell-good' : (r.gtDeg >= 2.5 ? 'cell-over' : 'cell-warn')) : ''}">${r.gtRad != null ? `<b>${r.gtRad.toFixed(4)}</b> (${fmt(r.gtDeg, 2)}°)` : (r.gtDeg != null ? `<b>${fmt(r.gtDeg, 2)}°</b>` : '—')}</td>
              <td class="num mono ${r.gtGrip != null && r.gtGrip >= 0.05 ? 'cell-over' : ''}">${r.gtGrip != null ? r.gtGrip.toFixed(4) : '—'}</td>
              <td class="num mono">${r.gtWaist != null ? r.gtWaist.toFixed(4) : '—'}</td>
              <td class="num mono">${r.vbDeg != null ? fmt(r.vbDeg, 2) + '°' : '—'}</td>
              <td class="num mono ${r.vbMaxDeg != null && r.vbMaxDeg >= 15 ? 'cell-warn' : ''}">${r.vbMaxDeg != null ? fmt(r.vbMaxDeg, 2) + '°' : '—'}</td>
              <td class="num mono">${r.cosMean != null ? r.cosMean.toFixed(5) : '—'}${r.cosMin != null ? ` <span style="color:var(--text-muted)">(${r.cosMin.toFixed(4)})</span>` : ''}</td>
              <td class="num mono ${r.jpegMaxRad != null && r.jpegMaxRad >= 0.15 ? 'cell-warn' : ''}">${r.jpegMaxRad != null ? r.jpegMaxRad.toFixed(4) : '—'}</td>
              <td><span class="badge ${r.tone === 'pass' ? 'badge-pass' : (r.tone === 'fail' ? 'badge-fail' : 'badge-warn')}">${esc(r.verdict)}</span></td>
            </tr>
          `).join('')}
        </tbody>
      `;
      if (DATA.flux3Ablations) {
        window.VLACharts.renderFluxAblationTradeoffChart($('chart-acc-flux3-ablation'), DATA.flux3Ablations);
      }
      const ff = $('flux3-acc-findings');
      if (ff && acc.findings) {
        ff.innerHTML = acc.findings.map(f => `
          <div class="finding-item tone-${esc(f.tone || 'info')}">
            <b>${esc(f.title)}</b><br/>${esc(f.body)}
          </div>
        `).join('');
      }
      if (jCard) jCard.classList.add('hidden');
      return;
    }

    const isBox = key === 'pi05_bimanual';
    $('acc-tail-title').textContent = isBox
      ? '【π0.5 双臂操作任务 A · val_120】量化偏差分位数与长尾稳定性 (vs 原版 JAX)'
      : '【LingBot-VLA-V2 6B · val_64】量化偏差分位数与长尾稳定性 (vs A800 BF16)';

    $('table-tail-acc').innerHTML = `
      <thead>
        <tr>
          <th>平台与方案</th>
          <th>溢出帧</th>
          <th class="num">前10步 MAE (°)</th>
          <th class="num">前10步 P95 (°)</th>
          <th class="num">前10步 P99 (°)</th>
          <th class="num">前10步 Max (°)</th>
          <th class="num">全50步 MAE (°)</th>
          <th class="num">全50步 P95 (°)</th>
          <th class="num">全50步 P99 (°)</th>
          <th class="num">全50步 Max (°)</th>
          <th class="num">夹爪差 (${isBox ? 'mm' : 'norm'})</th>
        </tr>
      </thead>
      <tbody>
        ${acc.tailRows.map(r => `
          <tr>
            <td><b>${esc(r.name)}</b></td>
            <td><span class="badge badge-pass">${esc(r.overflow)}</span></td>
            <td class="num">${fmt(r.m10, 3)}°</td>
            <td class="num">${fmt(r.p95_10, 2)}°</td>
            <td class="num"><b>${fmt(r.p99_10, 2)}°</b></td>
            <td class="num" style="${r.max10 > 10 ? 'color:var(--color-warn);font-weight:700;' : ''}">${fmt(r.max10, 2)}°</td>
            <td class="num">${fmt(r.m50, 3)}°</td>
            <td class="num">${fmt(r.p95_50, 2)}°</td>
            <td class="num">${fmt(r.p99_50, 2)}°</td>
            <td class="num" style="${r.max50 > 25 ? 'color:var(--color-fail);font-weight:700;' : ''}">${fmt(r.max50, 2)}°</td>
            <td class="num">${fmt(r.grip, isBox ? 3 : 4)}</td>
          </tr>
        `).join('')}
      </tbody>
    `;

    window.VLACharts.renderHorizonCurveChart($('chart-horizon-curve'), acc.horizonSteps, acc.horizonSeries);
    window.VLACharts.renderBug5012Chart($('chart-acc-bug5012'), DATA.bug5012Steps);

    $('subtask-title').textContent = isBox
      ? '双臂操作任务 A 六阶段全 50 步 GT 关节 MAE (°) 对比'
      : '多任务人形操作 8 个子任务全 50 步 GT 双臂关节 MAE (°) 对比';
    window.VLACharts.renderSubtaskChart($('chart-subtasks'), acc.subtasks, key);

    if (acc.joints14) {
      jCard.classList.remove('hidden');
      window.VLACharts.renderJoints14Chart($('chart-joints14'), acc.joints14);
    } else {
      jCard.classList.add('hidden');
    }
  }

  /* ------------------------------------------------------------------------
     Tab 6: A/B Workbench & 24-Chip Survey Matrix
     ------------------------------------------------------------------------ */
  function renderMatrixTab(an) {
    // 1. A/B Diff Table
    const isRuns = state.abMode === 'runs';
    $('ab-runs-controls').classList.toggle('hidden', !isRuns);

    if (isRuns) {
      const a = DATA.runs.find(r => r.id === state.abRunA);
      const b = DATA.runs.find(r => r.id === state.abRunB);
      if (a && b) {
        const ratio = (va, vb, lowerBetter) => {
          if (va == null || vb == null || va === 0) return '—';
          const pct = ((vb - va) / Math.abs(va)) * 100;
          const good = lowerBetter ? vb <= va : vb >= va;
          const sign = pct >= 0 ? '+' : '';
          return `<span class="${good ? 'delta-pos' : 'delta-neg'}">${sign}${pct.toFixed(1)}%${lowerBetter && vb > 0 ? ` (${(va / vb).toFixed(2)}×)` : ''}</span>`;
        };
        const effA = (a.fps && a.powerW) ? a.fps / a.powerW : null;
        const effB = (b.fps && b.powerW) ? b.fps / b.powerW : null;

        const metrics = [
          { label: '硬件平台', va: a.platformLabel, vb: b.platformLabel, diff: '—' },
          { label: '推理与量化方案', va: a.scheme, vb: b.scheme, diff: '—' },
          { label: '端到端总延迟 (ms)', va: fmt(a.totalMs, 2), vb: fmt(b.totalMs, 2), diff: ratio(a.totalMs, b.totalMs, true) },
          { label: '纯模型延迟 (ms)', va: fmt(a.modelMs, 2), vb: fmt(b.modelMs, 2), diff: ratio(a.modelMs, b.modelMs, true) },
          { label: '控制帧率 (FPS)', va: fmt(a.fps, 2), vb: fmt(b.fps, 2), diff: ratio(a.fps, b.fps, false) },
          { label: '余弦相似度均值', va: a.cosineMean != null ? a.cosineMean.toFixed(5) : '—', vb: b.cosineMean != null ? b.cosineMean.toFixed(5) : '—', diff: (a.cosineMean != null && b.cosineMean != null) ? fmt(b.cosineMean - a.cosineMean, 5) : '—' },
          { label: '模型体积 (GB)', va: fmt(a.sizeGB, 2), vb: fmt(b.sizeGB, 2), diff: ratio(a.sizeGB, b.sizeGB, true) },
          { label: '峰值显存 / 内存 (GB)', va: fmt(a.memPeakGB, 2), vb: fmt(b.memPeakGB, 2), diff: ratio(a.memPeakGB, b.memPeakGB, true) },
          { label: 'GPU / NPU 利用率 (%)', va: a.gpuUtil != null ? fmt(a.gpuUtil, 1) + '%' : '—', vb: b.gpuUtil != null ? fmt(b.gpuUtil, 1) + '%' : '—', diff: (a.gpuUtil != null && b.gpuUtil != null) ? `${(b.gpuUtil - a.gpuUtil) >= 0 ? '+' : ''}${fmt(b.gpuUtil - a.gpuUtil, 1)}%` : '—' },
          { label: 'CPU 等效占核', va: a.cpuCoresUsed != null ? fmt(a.cpuCoresUsed, 2) + ' 核' : '—', vb: b.cpuCoresUsed != null ? fmt(b.cpuCoresUsed, 2) + ' 核' : '—', diff: ratio(a.cpuCoresUsed, b.cpuCoresUsed, true) },
          { label: '稳态功耗 (W)', va: fmt(a.powerW, 1), vb: fmt(b.powerW, 1), diff: ratio(a.powerW, b.powerW, true) },
          { label: '推理能效 (FPS / W)', va: effA ? effA.toFixed(4) : '—', vb: effB ? effB.toFixed(4) : '—', diff: ratio(effA, effB, false) }
        ];
        $('table-ab-diff').innerHTML = `
          <thead><tr><th>对比维度</th><th>方案 A (基准)</th><th>方案 B (对照)</th><th>B 相对 A 变化</th></tr></thead>
          <tbody>${metrics.map(m => `<tr><td><b>${m.label}</b></td><td class="mono">${esc(m.va)}</td><td class="mono">${esc(m.vb)}</td><td class="mono">${m.diff}</td></tr>`).join('')}</tbody>
        `;
      }
    } else {
      const snap = state.analyticalSnapshotA;
      if (!snap) {
        $('table-ab-diff').innerHTML = `<tbody><tr><td style="padding:24px;text-align:center;color:var(--text-muted);">尚未保存理论快照 A。请先点击页面顶部的 <b>「保存理论快照 A」</b>，再调整左侧芯片/步数/量化参数即可实时并排对比。</td></tr></tbody>`;
      } else {
        const diffNum = (va, vb, lowerBetter, unit) => {
          const pct = va > 0 ? ((vb - va) / va) * 100 : 0;
          const good = lowerBetter ? vb <= va : vb >= va;
          return `<span class="${good ? 'delta-pos' : 'delta-neg'}">${pct >= 0 ? '+' : ''}${pct.toFixed(1)}% (${(vb - va) >= 0 ? '+' : ''}${fmt(vb - va, 2)}${unit || ''})</span>`;
        };
        const rows = [
          ['硬件平台', snap.hw.name, an.hw.name, '—'],
          ['VLA 模型', snap.model.name, an.model.name, '—'],
          ['精度配置 (视/VLM/专)', `${snap.modules.vision.precLabel}/${snap.modules.vlm.precLabel}/${snap.modules.expert.precLabel}`, `${an.modules.vision.precLabel}/${an.modules.vlm.precLabel}/${an.modules.expert.precLabel}`, '—'],
          ['单帧总 FLOPs (T)', fmt(snap.totals.flopsT, 3), fmt(an.totals.flopsT, 3), diffNum(snap.totals.flopsT, an.totals.flopsT, true, 'T')],
          ['单帧权重访存 (GB)', fmt(snap.totals.weightReadGB, 2), fmt(an.totals.weightReadGB, 2), diffNum(snap.totals.weightReadGB, an.totals.weightReadGB, true, 'GB')],
          ['理论 Roofline 下限 (ms)', fmt(snap.totals.idealGpuMs, 2), fmt(an.totals.idealGpuMs, 2), diffNum(snap.totals.idealGpuMs, an.totals.idealGpuMs, true, 'ms')],
          ['校准预估总延迟 (ms)', fmt(snap.totals.estTotalMs, 1), fmt(an.totals.estTotalMs, 1), diffNum(snap.totals.estTotalMs, an.totals.estTotalMs, true, 'ms')],
          ['校准预估帧率 (FPS)', fmt(snap.totals.estFps, 2), fmt(an.totals.estFps, 2), diffNum(snap.totals.estFps, an.totals.estFps, false, '')],
          ['预计总内存需求 (GB)', fmt(snap.totals.totalMemReqGB, 1), fmt(an.totals.totalMemReqGB, 1), diffNum(snap.totals.totalMemReqGB, an.totals.totalMemReqGB, true, 'GB')],
          ['预估能效 (FPS/W)', fmt(snap.totals.fpsPerWatt, 3), fmt(an.totals.fpsPerWatt, 3), diffNum(snap.totals.fpsPerWatt, an.totals.fpsPerWatt, false, '')]
        ];
        $('table-ab-diff').innerHTML = `
          <thead><tr><th>理论协同指标</th><th>快照 A (已锁定)</th><th>实时配置 B (当前)</th><th>B vs A 变化</th></tr></thead>
          <tbody>${rows.map(r => `<tr><td><b>${r[0]}</b></td><td class="mono">${esc(r[1])}</td><td class="mono">${esc(r[2])}</td><td class="mono">${r[3]}</td></tr>`).join('')}</tbody>
        `;
      }
    }

    // 2. 24-Chip Survey Matrix
    const surveyList = (DATA.chipSurvey || []).filter(c => {
      if (state.surveyForm !== 'all' && c.form !== state.surveyForm) return false;
      if (state.surveyVendor !== 'all' && c.vendor !== state.surveyVendor) return false;
      if (state.surveyVerdict !== 'all' && c.verdict !== state.surveyVerdict) return false;
      return true;
    }).slice();

    if (state.surveySortCol) {
      const col = state.surveySortCol;
      surveyList.sort((a, b) => {
        const va = a[col];
        const vb = b[col];
        const na = va == null || Number.isNaN(va);
        const nb = vb == null || Number.isNaN(vb);
        if (na && nb) return 0;
        if (na) return 1;
        if (nb) return -1;
        if (typeof va === 'number' && typeof vb === 'number') {
          return state.surveySortAsc ? (va - vb) : (vb - va);
        }
        return state.surveySortAsc
          ? String(va).localeCompare(String(vb))
          : String(vb).localeCompare(String(va));
      });
    }

    const sArrow = key => {
      if (state.surveySortCol === key) return state.surveySortAsc ? ' ▲' : ' ▼';
      return ' <span style="opacity:0.35;font-size:0.7em;">⇅</span>';
    };
    const renderPrecCell = (num, txt) => {
      if (num != null) return `<td class="num mono"><b>${esc(txt || (num + 'T'))}</b></td>`;
      const isPending = txt === '待核' || txt === '未标';
      return `<td class="num mono" style="color:var(--text-muted);font-size:0.74rem;">${esc(isPending ? txt : '—')}</td>`;
    };

    $('table-chip-survey').innerHTML = `
      <thead>
        <tr>
          <th>形态</th>
          <th>阵营</th>
          <th>芯片型号</th>
          <th>架构</th>
          <th class="num" data-survey-sort="memGB" style="cursor:pointer;" title="点击按内存排序">内存 (GB)${sArrow('memGB')}</th>
          <th class="num" data-survey-sort="bwGBs" style="cursor:pointer;" title="点击按带宽排序">带宽 (GB/s)${sArrow('bwGBs')}</th>
          <th class="num" data-survey-sort="denseFp16" style="cursor:pointer;" title="点击按 FP16 稠密算力排序">FP16 稠密${sArrow('denseFp16')}</th>
          <th class="num" data-survey-sort="denseFp8" style="cursor:pointer;" title="点击按 FP8 稠密算力排序">FP8 稠密${sArrow('denseFp8')}</th>
          <th class="num" data-survey-sort="denseFp4" style="cursor:pointer;" title="点击按 FP4 稠密算力排序">FP4 稠密${sArrow('denseFp4')}</th>
          <th class="num" data-survey-sort="denseInt8" style="cursor:pointer;" title="点击按 INT8 稠密算力排序">INT8 稠密${sArrow('denseInt8')}</th>
          <th>官标/稀疏</th>
          <th>原生精度</th>
          <th>TDP / 价格</th>
          <th data-survey-sort="estMsNum" style="cursor:pointer;" title="点击按 pi0.5 延迟排序">pi0.5 延迟 / FPS${sArrow('estMsNum')}</th>
          <th>口径 / 迁移难度</th>
          <th>4 FPS 选型结论</th>
        </tr>
      </thead>
      <tbody>
        ${surveyList.map(c => `
          <tr style="${c.chip.includes('★') ? 'background:var(--accent-soft);' : ''}">
            <td><span class="badge ${c.form === '本体' ? 'badge-info' : 'badge-neutral'}">${esc(c.form)}</span></td>
            <td>${esc(c.vendor)}</td>
            <td><b>${esc(c.chip)}</b></td>
            <td style="font-size:0.75rem;color:var(--text-secondary);">${esc(c.arch)}</td>
            <td class="num">${c.memGB != null ? c.memGB : '待核'}</td>
            <td class="num">${c.bwGBs != null ? fmt(c.bwGBs, 1) : '待核'}</td>
            ${renderPrecCell(c.denseFp16, c.denseFp16Text)}
            ${renderPrecCell(c.denseFp8, c.denseFp8Text)}
            ${renderPrecCell(c.denseFp4, c.denseFp4Text)}
            ${renderPrecCell(c.denseInt8, c.denseInt8Text)}
            <td class="mono" style="font-size:0.74rem;color:var(--text-muted);">${esc(c.sparse)}</td>
            <td style="font-size:0.75rem;">${esc(c.precisions)}</td>
            <td style="font-size:0.75rem;">${esc(c.tdp)}<div style="color:var(--text-muted)">${esc(c.price)}</div></td>
            <td class="mono"><b>${esc(c.estMs)} ms</b><div style="font-size:0.73rem;color:var(--text-muted)">${esc(c.estFps)} FPS</div></td>
            <td style="font-size:0.74rem;">${esc(c.source)}<div style="color:var(--text-muted)">${esc(c.difficulty)}</div></td>
            <td><span class="badge badge-${c.verdict}">${esc(c.conclusion)}</span></td>
          </tr>
        `).join('')}
      </tbody>
    `;

    $('table-chip-survey').querySelectorAll('th[data-survey-sort]').forEach(th => {
      th.addEventListener('click', () => {
        const k = th.dataset.surveySort;
        if (state.surveySortCol === k) {
          state.surveySortAsc = !state.surveySortAsc;
        } else {
          state.surveySortCol = k;
          state.surveySortAsc = (k === 'estMsNum');
        }
        renderMatrixTab(an);
      });
    });
  }

  /* ========================================================================
     Event Listeners
     ======================================================================== */
  function bindEvents() {
    // Light theme only (dark mode removed); clear any previously stored preference
    document.documentElement.setAttribute('data-theme', 'light');
    try { localStorage.removeItem(STORAGE_THEME_KEY); } catch (e) {}

    // Sidebar toggle (desktop collapse + mobile drawer)
    $('btn-sidebar-toggle').addEventListener('click', () => {
      const shell = $('app-shell');
      const isCollapsed = shell.classList.contains('sidebar-collapsed');
      const isMobile = window.innerWidth <= 920;
      if (isMobile) {
        setSidebarOpen(!$('sidebar').classList.contains('open'));
      } else {
        setSidebarOpen(isCollapsed);
      }
    });

    // Main tab switcher (auto-expand sidebar on Tab 2 Roofline/Cost Model, collapse on empirical tabs)
    document.querySelectorAll('.tab-btn[data-tab]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.activeTab = btn.dataset.tab;
        document.querySelectorAll('.tab-btn[data-tab]').forEach(b => b.classList.toggle('active', b === btn));
        document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === 'tab-' + state.activeTab));
        if (window.innerWidth > 920) {
          setSidebarOpen(state.activeTab === 'roofline');
        }
      });
    });

    // Hardware select (auto-align precision to natively supported / best tested scheme)
    $('hw-select').addEventListener('change', e => {
      state.hwId = e.target.value;
      syncSchemeForHardware(state.hwId, state.modelId);
      if (!state.hwOverride.enabled) syncHwOverrideFields();
      syncInputsFromState();
      renderAll();
    });

    // Reset params
    $('btn-reset-params').addEventListener('click', () => {
      state.targetFps = 4.0;
      state.cudaGraph = true;
      state.useMeasuredBw = true;
      state.rosReserveGB = 2.5;
      state.computeEffOverride = false;
      state.bwEffOverride = false;
      state.calMode = 'fit';
      state.hwOverride.enabled = false;
      $('chk-eff-override').checked = false;
      $('eff-override-box').classList.add('hidden');
      $('chk-hw-override').checked = false;
      $('hw-override-fields').classList.add('hidden');
      applyModelDefaults(state.modelId);
      syncHwOverrideFields();
      renderAll();
    });

    // Sidebar sliders & selects
    $('inp-target-fps').addEventListener('input', e => { state.targetFps = parseFloat(e.target.value); syncInputsFromState(); renderAll(); });
    $('inp-cameras').addEventListener('input', e => { state.cameras = parseInt(e.target.value, 10); syncInputsFromState(); renderAll(); });
    $('inp-steps').addEventListener('input', e => { state.denoiseSteps = parseInt(e.target.value, 10); syncInputsFromState(); renderAll(); });
    $('inp-horizon').addEventListener('input', e => { state.horizon = parseInt(e.target.value, 10); syncInputsFromState(); renderAll(); });
    $('inp-ros-reserve').addEventListener('input', e => { state.rosReserveGB = parseFloat(e.target.value); syncInputsFromState(); renderAll(); });

    document.querySelectorAll('.quick-chips').forEach(group => {
      const targetId = group.dataset.target;
      if (!targetId) return;
      group.querySelectorAll('.chip-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          const inp = $(targetId);
          inp.value = btn.dataset.val;
          inp.dispatchEvent(new Event('input'));
          group.querySelectorAll('.chip-btn').forEach(b => b.classList.toggle('active', b === btn));
        });
      });
    });

    $('sel-prec-vision').addEventListener('change', e => { state.visionPrec = e.target.value; renderAll(); });
    $('sel-prec-vlm').addEventListener('change', e => { state.vlmPrec = e.target.value; renderAll(); });
    $('sel-prec-expert').addEventListener('change', e => { state.expertPrec = e.target.value; renderAll(); });
    $('sel-runtime').addEventListener('change', e => { state.runtime = e.target.value; renderAll(); });
    $('chk-cuda-graph').addEventListener('change', e => { state.cudaGraph = e.target.checked; renderAll(); });
    $('chk-measured-bw').addEventListener('change', e => { state.useMeasuredBw = e.target.checked; renderAll(); });
    $('sel-cal-mode').addEventListener('change', e => { state.calMode = e.target.value; renderAll(); });

    $('chk-eff-override').addEventListener('change', e => {
      const on = e.target.checked;
      state.computeEffOverride = on;
      state.bwEffOverride = on;
      $('eff-override-box').classList.toggle('hidden', !on);
      renderAll();
    });
    $('inp-comp-eff').addEventListener('input', e => {
      state.computeEff = parseFloat(e.target.value) / 100;
      $('val-comp-eff').textContent = `${e.target.value}%`;
      renderAll();
    });
    $('inp-bw-eff').addEventListener('input', e => {
      state.bwEff = parseFloat(e.target.value) / 100;
      $('val-bw-eff').textContent = `${e.target.value}%`;
      renderAll();
    });

    // Hardware overrides
    $('chk-hw-override').addEventListener('change', e => {
      state.hwOverride.enabled = e.target.checked;
      $('hw-override-fields').classList.toggle('hidden', !e.target.checked);
      if (e.target.checked) syncHwOverrideFields();
      renderAll();
    });
    const ovMap = [
      ['ov-mem', 'memGB'], ['ov-bw', 'bwGBs'], ['ov-fp16', 'fp16Tflops'],
      ['ov-int8', 'int8Tflops'], ['ov-fp4', 'fp4Tflops'], ['ov-cpu', 'cpuCores'], ['ov-tdp', 'tdpW']
    ];
    ovMap.forEach(([id, key]) => {
      $(id).addEventListener('input', e => {
        state.hwOverride[key] = parseFloat(e.target.value) || 0;
        renderAll();
      });
    });

    // Roofline precision switcher
    $('sel-roofline-prec').addEventListener('change', e => {
      state.rooflinePrec = e.target.value;
      renderAll();
    });

    // Benchmark table filters
    $('flt-model').addEventListener('change', e => {
      state.fltModel = e.target.value;
      if (state.fltModel !== 'all' && !modelHasMultiSteps(state.fltModel) && state.fltSteps !== 'all' && state.fltSteps !== '10') {
        state.fltSteps = 'all';
      } else if (state.fltModel === 'flux3_action' && state.fltSteps === '10') {
        state.fltSteps = '4';
      }
      syncInputsFromState();
      renderAll();
    });
    if ($('flt-steps')) {
      $('flt-steps').addEventListener('change', e => setStepFilter(e.target.value));
    }
    $('flt-hw').addEventListener('change', e => { state.fltHw = e.target.value; renderAll(); });
    $('flt-quant').addEventListener('change', e => { state.fltQuant = e.target.value; renderAll(); });
    $('flt-engine').addEventListener('change', e => { state.fltEngine = e.target.value; renderAll(); });
    $('flt-pass-only').addEventListener('change', e => { state.fltPassOnly = e.target.checked; renderAll(); });
    $('flt-opt-chain').addEventListener('change', e => {
      state.fltOptChain = e.target.checked;
      if (e.target.checked) { state.sortCol = 'optStep'; state.sortAsc = true; }
      renderAll();
    });
    $('flt-search').addEventListener('input', e => { state.fltSearch = e.target.value; renderAll(); });

    // Accuracy model switcher
    document.querySelectorAll('#acc-model-switch .pill-tab').forEach(btn => {
      btn.addEventListener('click', () => {
        state.accModel = btn.dataset.accModel;
        syncInputsFromState();
        renderAccuracyTab();
      });
    });

    // A/B mode & selectors
    document.querySelectorAll('[data-ab-mode]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.abMode = btn.dataset.abMode;
        document.querySelectorAll('[data-ab-mode]').forEach(b => b.classList.toggle('active', b === btn));
        renderAll();
      });
    });
    $('sel-ab-a').addEventListener('change', e => { state.abRunA = e.target.value; renderAll(); });
    $('sel-ab-b').addEventListener('change', e => { state.abRunB = e.target.value; renderAll(); });

    // Save analytical snapshot A
    $('btn-snapshot').addEventListener('click', () => {
      state.analyticalSnapshotA = window.VLAEngine.computeAnalysis(DATA, state);
      $('snapshot-badge').classList.remove('hidden');
      state.abMode = 'analytical';
      document.querySelectorAll('[data-ab-mode]').forEach(b => b.classList.toggle('active', b.dataset.abMode === 'analytical'));
      renderAll();
    });

    // Survey filters
    $('flt-survey-form').addEventListener('change', e => { state.surveyForm = e.target.value; renderAll(); });
    $('flt-survey-vendor').addEventListener('change', e => { state.surveyVendor = e.target.value; renderAll(); });
    $('flt-survey-verdict').addEventListener('change', e => { state.surveyVerdict = e.target.value; renderAll(); });

    // Export JSON
    $('btn-export-json').addEventListener('click', () => {
      const blob = new Blob([JSON.stringify(DATA, null, 2)], { type: 'application/json;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'benchmarks.json';
      a.click();
      URL.revokeObjectURL(url);
    });

    // Modal open / close / tabs
    const closeModal = () => $('modal-add').classList.add('hidden');
    $('btn-open-add').addEventListener('click', () => {
      $('add-model').value = state.modelId;
      $('add-hw').value = state.hwId;
      $('modal-add').classList.remove('hidden');
    });
    $('btn-close-modal').addEventListener('click', closeModal);
    $('btn-cancel-add').addEventListener('click', closeModal);
    $('modal-add').addEventListener('click', e => { if (e.target === $('modal-add')) closeModal(); });

    // Glossary modal open / close + smart model tab auto-select
    const modalGlossary = $('modal-glossary');
    const closeGlossary = () => modalGlossary && modalGlossary.classList.add('hidden');
    const switchGlossaryTab = (tabKey) => {
      if (!modalGlossary) return;
      modalGlossary.querySelectorAll('[data-glossary-tab]').forEach(b => {
        b.classList.toggle('active', b.dataset.glossaryTab === tabKey);
      });
      modalGlossary.querySelectorAll('[data-glossary-pane]').forEach(p => {
        p.classList.toggle('hidden', p.dataset.glossaryPane !== tabKey);
      });
    };
    if ($('btn-open-glossary') && modalGlossary) {
      modalGlossary.querySelectorAll('[data-glossary-tab]').forEach(btn => {
        btn.addEventListener('click', () => switchGlossaryTab(btn.dataset.glossaryTab));
      });
      $('btn-open-glossary').addEventListener('click', () => {
        const autoTab = state.modelId === 'flux3_action'
          ? 'flux3'
          : (state.modelId === 'lingbot_vla_v2' ? 'lingbot' : (state.modelId && state.modelId.startsWith('pi05') ? 'pi05' : 'common'));
        switchGlossaryTab(autoTab);
        modalGlossary.classList.remove('hidden');
      });
      $('btn-close-glossary').addEventListener('click', closeGlossary);
      modalGlossary.addEventListener('click', e => { if (e.target === modalGlossary) closeGlossary(); });
      document.addEventListener('keydown', e => { if (e.key === 'Escape') { closeGlossary(); closeModal(); } });
    }

    document.querySelectorAll('[data-modal-pane]').forEach(btn => {
      btn.addEventListener('click', () => {
        const p = btn.dataset.modalPane;
        document.querySelectorAll('[data-modal-pane]').forEach(b => b.classList.toggle('active', b === btn));
        $('form-add-run').classList.toggle('hidden', p !== 'form');
        $('pane-import').classList.toggle('hidden', p !== 'import');
      });
    });

    // Add single benchmark run
    $('form-add-run').addEventListener('submit', e => {
      e.preventDefault();
      const hw = DATA.hardware.find(h => h.id === $('add-hw').value);
      const totalMs = parseFloat($('add-total-ms').value);
      const modelMs = parseFloat($('add-model-ms').value) || totalMs;
      const fps = totalMs > 0 ? Number((1000 / totalMs).toFixed(2)) : null;
      const cpuCoresUsed = $('add-cpu-cores').value ? parseFloat($('add-cpu-cores').value) : null;
      const newRun = {
        id: 'custom_' + Date.now(),
        modelId: $('add-model').value,
        hwId: hw.id,
        platformLabel: hw.shortName,
        scheme: $('add-scheme').value.trim(),
        engine: $('add-engine').value,
        quant: $('add-quant').value,
        cudaGraph: true,
        scope: '用户新增实测',
        totalMs,
        modelMs,
        fps,
        speedup: null,
        cosineMean: $('add-cosine').value ? parseFloat($('add-cosine').value) : null,
        cosineMin: null,
        sizeGB: null,
        memPeakGB: $('add-mem').value ? parseFloat($('add-mem').value) : null,
        memNote: '用户录入',
        gpuUtil: $('add-gpu-util').value ? parseFloat($('add-gpu-util').value) : null,
        cpuUtilPct: (cpuCoresUsed && hw.cpuCores) ? Number(((cpuCoresUsed / hw.cpuCores) * 100).toFixed(1)) : null,
        cpuCoresUsed,
        cpuNote: cpuCoresUsed ? `${cpuCoresUsed} / ${hw.cpuCores} 核` : '—',
        powerW: $('add-power').value ? parseFloat($('add-power').value) : null,
        tempC: null,
        status: fps >= state.targetFps ? 'pass' : 'fail',
        tag: 'custom',
        note: $('add-note').value.trim() || '网页端新增实测记录'
      };
      DATA.runs.unshift(newRun);
      try {
        const saved = JSON.parse(localStorage.getItem(STORAGE_CUSTOM_RUNS_KEY) || '[]');
        saved.unshift(newRun);
        localStorage.setItem(STORAGE_CUSTOM_RUNS_KEY, JSON.stringify(saved));
      } catch (err) { /* ignore */ }

      populateABRunSelectors();
      $('form-add-run').reset();
      closeModal();
      renderAll();
    });

    // Import JSON
    $('inp-import-file').addEventListener('change', e => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      const reader = new FileReader();
      reader.onload = () => { $('txt-import-json').value = reader.result; };
      reader.readAsText(f, 'utf-8');
    });
    $('btn-do-import').addEventListener('click', () => {
      try {
        const parsed = JSON.parse($('txt-import-json').value);
        if (!parsed.hardware || !parsed.models || !parsed.runs) {
          alert('JSON 格式缺少 hardware / models / runs 字段');
          return;
        }
        DATA = parsed;
        populateSelectors();
        applyModelDefaults(DATA.models[0].id);
        syncHwOverrideFields();
        closeModal();
        renderAll();
      } catch (err) {
        alert('JSON 解析失败：' + err.message);
      }
    });
  }

  /* ========================================================================
     Init
     ======================================================================== */
  async function init() {
    await loadData();
    populateSelectors();
    bindEvents();
    applyModelDefaults('pi05_libero');
    syncHwOverrideFields();
    renderAll();
  }

  document.addEventListener('DOMContentLoaded', init);
})();
