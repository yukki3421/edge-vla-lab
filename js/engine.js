/* ==========================================================================
   Edge VLA Co-Design & Roofline Analytical Engine
   Computes per-module FLOPs, weight memory traffic, arithmetic intensity,
   theoretical roofline bounds, calibrated estimates, measured MFU/BW util,
   and 6 hardware-algorithm co-design constraints (C1..C6).
   ========================================================================== */

(function (global) {
  'use strict';

  const PREC_META = {
    bf16:  { label: 'BF16',  bytes: 2.0,    computeKey: 'bf16',  color: '#7c3aed' },
    fp16:  { label: 'FP16',  bytes: 2.0,    computeKey: 'fp16',  color: '#6366f1' },
    fp8:   { label: 'FP8',   bytes: 1.0,    computeKey: 'fp8',   color: '#2563eb' },
    int8:  { label: 'INT8',  bytes: 1.0,    computeKey: 'int8',  color: '#d97706' },
    nvfp4: { label: 'NVFP4', bytes: 0.5625, computeKey: 'nvfp4', color: '#059669' },
    w4a16: { label: 'W4A16', bytes: 0.5625, computeKey: 'fp16',  color: '#0891b2' }
  };

  function getPrecisionMeta(prec) {
    return PREC_META[prec] || PREC_META.bf16;
  }

  function resolveHardware(baseHw, overrides) {
    const hw = JSON.parse(JSON.stringify(baseHw));
    if (overrides && overrides.enabled) {
      if (overrides.memGB > 0) {
        hw.memGB = overrides.memGB;
        hw.usableMemGB = Math.max(1, overrides.memGB * (hw.unifiedMemory ? 0.92 : 0.96));
      }
      if (overrides.bwGBs > 0) {
        hw.bwTheoryGBs = overrides.bwGBs;
        hw.bwMeasuredGBs = overrides.bwGBs;
      }
      if (overrides.fp16Tflops > 0) {
        hw.tflops.fp16 = overrides.fp16Tflops;
        if (hw.nativeSupport.bf16) hw.tflops.bf16 = overrides.fp16Tflops;
        hw.tflops.w4a16 = overrides.fp16Tflops;
      }
      if (overrides.int8Tflops > 0) {
        hw.tflops.int8 = overrides.int8Tflops;
        if (hw.nativeSupport.fp8) hw.tflops.fp8 = overrides.int8Tflops;
      }
      if (overrides.fp4Tflops > 0 && hw.nativeSupport.nvfp4) {
        hw.tflops.nvfp4 = overrides.fp4Tflops;
      }
      if (overrides.cpuCores > 0) hw.cpuCores = overrides.cpuCores;
      if (overrides.tdpW > 0) hw.tdpW = overrides.tdpW;
    }
    return hw;
  }

  function getEffectiveBandwidth(hw, useMeasuredBw) {
    if (useMeasuredBw && hw.bwMeasuredGBs && hw.bwMeasuredGBs > 0) {
      return { bwGBs: hw.bwMeasuredGBs, isMeasured: true };
    }
    return { bwGBs: hw.bwTheoryGBs, isMeasured: false };
  }

  function getComputeForPrecision(hw, prec) {
    const meta = getPrecisionMeta(prec);
    const native = !!(hw.nativeSupport && hw.nativeSupport[prec]);
    let tflops = hw.tflops ? hw.tflops[meta.computeKey] : null;
    let fallbackNote = null;

    if (!native || !tflops || tflops <= 0) {
      // Fallback to highest natively supported precision <= requested
      if (prec === 'nvfp4' && hw.tflops.fp8) {
        tflops = hw.tflops.fp8;
        fallbackNote = '不支持原生 NVFP4，回退至 FP8 算力估算';
      } else if ((prec === 'fp8' || prec === 'nvfp4') && hw.tflops.fp16) {
        tflops = hw.tflops.fp16;
        fallbackNote = `硬件不支持原生 ${meta.label}，算力回退 FP16`;
      } else if (prec === 'bf16' && hw.tflops.fp16) {
        tflops = hw.tflops.fp16;
        fallbackNote = '硬件不支持原生 BF16，回退 FP16';
      } else if (prec === 'w4a16' && hw.tflops.fp16) {
        tflops = hw.tflops.fp16;
        fallbackNote = '软件反量化 W4A16，算力按 FP16 估算';
      } else {
        tflops = hw.tflops.fp16 || hw.tflops.int8 || 10.0;
        fallbackNote = `回退至可用算力 (${tflops} TFLOPS)`;
      }
    }

    return {
      tflops,
      native,
      bytes: meta.bytes,
      label: meta.label,
      fallbackNote
    };
  }

  function getDefaultCalibration(hw, model) {
    const map = model.calibrations || {};
    if (map[hw.id]) return map[hw.id];
    // Generic fallback by formFactor
    if (hw.formFactor === '台下独显' || hw.formFactor === '云端对照') {
      return { computeEff: 0.55, bwEff: 0.55, cpuPrePostMs: 3.5, graphOverheadMs: 12.0 };
    }
    return { computeEff: 0.28, bwEff: 0.62, cpuPrePostMs: 8.0, graphOverheadMs: 25.0 };
  }

  function evaluateModule(modSpec, flopsG, weightReadGB, hw, bwGBs, prec, effCompute, effBw) {
    const comp = getComputeForPrecision(hw, prec);
    const ai = weightReadGB > 0 ? flopsG / weightReadGB : 0;
    const ridgePoint = (comp.tflops * 1000) / bwGBs;

    // 1 GFLOP / 1 TFLOPS = 1 ms
    const idealComputeMs = flopsG / comp.tflops;
    const idealBwMs = (weightReadGB / bwGBs) * 1000;
    const idealMs = Math.max(idealComputeMs, idealBwMs);

    const estComputeMs = idealComputeMs / Math.max(0.02, effCompute);
    const estBwMs = idealBwMs / Math.max(0.02, effBw);
    // Efficiency-derated roofline: T_m = max(F/(eta_c*P), W/(eta_b*B))
    const estMs = Math.max(estComputeMs, estBwMs);

    const bound = estBwMs >= estComputeMs ? 'memory' : 'compute';
    const achievedTflops = estMs > 0 ? flopsG / estMs : 0;
    const achievedBwGBs = estMs > 0 ? (weightReadGB / (estMs / 1000)) : 0;

    return {
      label: modSpec.label,
      detail: modSpec.detail,
      paramsM: modSpec.paramsM,
      prec,
      precLabel: comp.label,
      nativeSupport: comp.native,
      fallbackNote: comp.fallbackNote,
      peakTflops: comp.tflops,
      ridgePoint,
      flopsG,
      weightReadGB,
      ai,
      idealComputeMs,
      idealBwMs,
      idealMs,
      estComputeMs,
      estBwMs,
      estMs,
      bound,
      achievedTflops,
      achievedBwGBs
    };
  }

  function findBestMeasuredRun(runs, modelId, hwId, stepsFilter) {
    const base = (runs || []).filter(r =>
      r.modelId === modelId &&
      r.hwId === hwId &&
      typeof r.totalMs === 'number' &&
      r.totalMs > 0 &&
      r.tag !== 'bug' &&
      r.tag !== 'antipattern'
    );
    let matching = base;
    if (stepsFilter === 'arch_ablation') {
      matching = base.filter(r => !!r.archAblation);
    } else if (stepsFilter && stepsFilter !== 'all' && Number.isFinite(Number(stepsFilter))) {
      const targetS = Number(stepsFilter);
      matching = base.filter(r => !r.archAblation && r.tag !== 'ablation' && r.denoiseSteps === targetS);
    } else {
      const nonAbl = base.filter(r => !r.archAblation && r.tag !== 'ablation');
      // For multi-step models in 'all' mode, prefer default-step (highest step count, e.g. 4-step) unless none exist
      const defaultOnly = nonAbl.filter(r => r.denoiseSteps == null || r.denoiseSteps >= 4);
      matching = defaultOnly.length ? defaultOnly : nonAbl;
    }
    if (!matching.length) return null;
    // Prefer passing accuracy (cos >= 0.985 or null) & fastest totalMs
    const validAcc = matching.filter(r => r.cosineMean === null || r.cosineMean === undefined || r.cosineMean >= 0.985);
    const pool = validAcc.length ? validAcc : matching;
    return pool.slice().sort((a, b) => a.totalMs - b.totalMs)[0];
  }

  /* ======================================================================
     Cost-model calibration: back-solve efficiency factors from measured
     per-stage profiles (eta_c = F/(P*T), eta_b = W/(B*T)), with hierarchical
     fallback  (hw+model+class) -> (hw+model) -> (hw+class) -> (hw) -> prior.
     ====================================================================== */
  const EXCLUDE_TAGS = ['bug', 'antipattern', 'opt_step', 'ablation'];

  function implClass(run) {
    const e = run.engine || '';
    if (e.indexOf('TensorRT') >= 0 || e.indexOf('TRT') >= 0 || e.indexOf('CANN') >= 0) return 'trt';
    if (e.indexOf('Triton') >= 0 || e.indexOf('TE') >= 0) return 'fused';
    return run.cudaGraph ? 'ptg' : 'pte';
  }

  function classFromState(state) {
    if (state.calCls) return state.calCls;
    if (state.modelId === 'flux3_action' && state.runtime === 'hybrid') return 'fused';
    if (state.runtime === 'trt' || state.runtime === 'hybrid') return 'trt';
    return state.cudaGraph ? 'ptg' : 'pte';
  }

  function inferPrecisions(run) {
    const q = run.quant || '';
    const hyb = (run.engine || '').indexOf('Hybrid') >= 0;
    if (run.prec && typeof run.prec === 'object' && run.prec.vision && run.prec.vlm && run.prec.expert) {
      return [run.prec.vision, run.prec.vlm, run.prec.expert];
    }
    if (run.modelId === 'flux3_action') {
      if (q.indexOf('NVFP4') >= 0) return ['bf16', 'fp8', 'nvfp4'];
      if (q.indexOf('FP8') >= 0) return ['bf16', 'fp8', 'fp8'];
      if (q.indexOf('INT8') >= 0) return ['bf16', 'bf16', 'int8'];
      if (q.indexOf('BF16') >= 0) return ['bf16', 'bf16', 'bf16'];
    }
    if (q === 'BF16') return ['bf16', 'bf16', 'bf16'];
    if (q === 'FP16') return ['fp16', 'fp16', 'fp16'];
    if (q === 'FP8') return [hyb ? 'bf16' : 'fp8', 'fp8', 'fp8'];
    if (q === 'INT8') return [hyb ? 'bf16' : 'int8', 'int8', 'int8'];
    if (q === 'FP8+NVFP4') return [hyb ? 'bf16' : 'fp8', 'nvfp4', 'fp8'];
    if (q === 'BF16+INT8 MoE') return ['bf16', 'bf16', 'int8'];
    if (q === 'FP16+INT8 MoE') return ['bf16', 'fp16', 'int8'];
    return ['fp16', 'fp16', 'fp16'];
  }

  function impliedEfficiency(data, run) {
    if (!run.stages || !run.stages.nonGraphSum || !(run.modelMs > 0)) return null;
    const hw = data.hardware.find(h => h.id === run.hwId);
    const model = data.models.find(m => m.id === run.modelId);
    if (!hw || !model) return null;
    if (run.archAblation) return null;
    if (typeof run.denoiseSteps === 'number' && run.denoiseSteps !== model.defaultDenoiseSteps) return null;
    const [pv, pl, pe] = inferPrecisions(run);
    const k = run.modelMs / run.stages.nonGraphSum; // normalise profile to real (graph) model latency
    const m = model.modules;
    const bw = getEffectiveBandwidth(hw, true).bwGBs;
    const pkV = getComputeForPrecision(hw, pv).tflops;
    const pkL = getComputeForPrecision(hw, pl).tflops;
    const pkE = getComputeForPrecision(hw, pe).tflops;
    const wE = m.expert.baseWeightReadGB_bf16 * getPrecisionMeta(pe).bytes / 2.0;
    const wL = m.vlm.baseWeightReadGB_bf16 * getPrecisionMeta(pl).bytes / 2.0;
    const expertIsCompute = (m.expert.baseFlopsG / pkE) > ((wE / bw) * 1000);
    let etaCv, etaCl, etaB;
    if (expertIsCompute) {
      // Compute-dominant DiT / world-model expert (e.g. FLUX3-action): calibrate compute eff from DiT & BW eff from VLM
      const etaCe = (m.expert.baseFlopsG / pkE) / (run.stages.expert * k);
      etaCv = etaCe;
      etaCl = etaCe;
      etaB = run.stages.vlm > 0 ? ((wL / bw) * 1000) / (run.stages.vlm * k) : 0.35;
    } else {
      etaCv = (m.vision.baseFlopsG / pkV) / (run.stages.vision * k);
      etaCl = (m.vlm.baseFlopsG / pkL) / (run.stages.vlm * k);
      etaB = ((wE / bw) * 1000) / (run.stages.expert * k);
    }
    return {
      runId: run.id, hwId: run.hwId, modelId: run.modelId, cls: implClass(run),
      label: run.platformLabel + ' · ' + run.scheme,
      precs: [pv, pl, pe], etaCv, etaCl, etaB,
      cpuMs: Math.max(0, run.totalMs - run.modelMs),
      stageScale: k,
      exceeds: etaCv > 1.0 || etaCl > 1.0 || etaB > 1.0
    };
  }

  function getFitPool(data) {
    const key = data.runs.length + ':' + data.hardware.length;
    if (data.__fitPool && data.__fitPool.key === key) return data.__fitPool.list;
    const list = [];
    data.runs.forEach(r => {
      if (EXCLUDE_TAGS.indexOf(r.tag) >= 0) return;
      const e = impliedEfficiency(data, r);
      if (e) list.push(e);
    });
    Object.defineProperty(data, '__fitPool', { value: { key, list }, enumerable: false, configurable: true, writable: true });
    return list;
  }

  function median(xs) {
    if (!xs.length) return null;
    const s = xs.slice().sort((a, b) => a - b);
    const n = s.length;
    return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
  }

  const FIT_LEVELS = [
    { key: 'exact', label: '同芯片·同模型·同实现类', f: (e, q) => e.hwId === q.hwId && e.modelId === q.modelId && e.cls === q.cls },
    { key: 'model', label: '同芯片·同模型 (跨实现类)', f: (e, q) => e.hwId === q.hwId && e.modelId === q.modelId },
    { key: 'class', label: '同芯片·同实现类 (跨模型外推)', f: (e, q) => e.hwId === q.hwId && e.cls === q.cls },
    { key: 'hw', label: '同芯片 (跨模型/类外推)', f: (e, q) => e.hwId === q.hwId }
  ];

  function getCalibration(data, hwId, modelId, cls, excludeRunId) {
    const pool = getFitPool(data).filter(e => e.runId !== excludeRunId);
    const q = { hwId, modelId, cls };
    for (let lvl = 0; lvl < FIT_LEVELS.length; lvl++) {
      const g = pool.filter(e => FIT_LEVELS[lvl].f(e, q));
      if (!g.length) continue;
      const cs = g.reduce((a, e) => a.concat([e.etaCv, e.etaCl]), []);
      const bs = g.map(e => e.etaB);
      return {
        level: lvl, levelKey: FIT_LEVELS[lvl].key, levelLabel: FIT_LEVELS[lvl].label, n: g.length,
        etaC: median(cs), etaB: median(bs), cpuMs: median(g.map(e => e.cpuMs)),
        spreadC: [Math.min.apply(null, cs), Math.max.apply(null, cs)],
        spreadB: [Math.min.apply(null, bs), Math.max.apply(null, bs)]
      };
    }
    return null;
  }

  function bestNativeConfig(hw) {
    const ns = hw.nativeSupport || {};
    if (ns.nvfp4) return { visionPrec: 'fp8', vlmPrec: 'nvfp4', expertPrec: 'fp8', label: 'FP8 + NVFP4' };
    if (ns.fp8) return { visionPrec: 'fp8', vlmPrec: 'fp8', expertPrec: 'fp8', label: 'FP8' };
    if (ns.int8) return { visionPrec: 'int8', vlmPrec: 'int8', expertPrec: 'int8', label: 'INT8' };
    return { visionPrec: 'fp16', vlmPrec: 'fp16', expertPrec: 'fp16', label: 'FP16' };
  }

  function computeAnalysis(data, state) {
    const baseHw = data.hardware.find(h => h.id === state.hwId) || data.hardware[0];
    const hw = resolveHardware(baseHw, state.hwOverride);
    if (state.hwScale) {
      const sb = state.hwScale.bw || 1, sc = state.hwScale.compute || 1;
      hw.bwTheoryGBs *= sb;
      if (hw.bwMeasuredGBs) hw.bwMeasuredGBs *= sb;
      Object.keys(hw.tflops).forEach(k => { if (hw.tflops[k]) hw.tflops[k] *= sc; });
    }
    const model = data.models.find(m => m.id === state.modelId) || data.models[0];

    const { bwGBs, isMeasured: bwIsMeasured } = getEffectiveBandwidth(hw, state.useMeasuredBw);
    const priorCal = getDefaultCalibration(hw, model);
    const calCls = classFromState(state);
    const fit = (state.calMode === 'prior') ? null : getCalibration(data, hw.id, model.id, calCls, state.calExcludeRunId);
    const usingFit = !!fit;
    const cal = usingFit
      ? { computeEff: fit.etaC, bwEff: fit.etaB, cpuPrePostMs: fit.cpuMs, graphOverheadMs: 0 }
      : priorCal;

    const computeEff = state.computeEffOverride ? state.computeEff : cal.computeEff;
    const bwEff = state.bwEffOverride ? state.bwEff : cal.bwEff;
    const calibration = {
      mode: state.computeEffOverride ? 'manual' : (usingFit ? 'fit' : 'prior'),
      cls: calCls,
      level: usingFit ? fit.level : null,
      levelLabel: usingFit ? fit.levelLabel : '先验 (未标定: 无该芯片实测分阶段数据)',
      n: usingFit ? fit.n : 0,
      etaC: computeEff, etaB: bwEff, cpuMs: cal.cpuPrePostMs,
      spreadC: usingFit ? fit.spreadC : null,
      spreadB: usingFit ? fit.spreadB : null
    };

    // 1. Scale workloads from exact baseline FLOPs & weight traffic
    const camScale = state.cameras / model.defaultCameras;
    const prefixTokens = state.cameras * model.tokensPerCamera + model.textTokens;
    const prefixScale = prefixTokens / model.prefixTokens;
    const horizonScale = state.horizon / model.defaultHorizon;
    const stepScale = state.denoiseSteps / model.defaultDenoiseSteps;

    const visPrecMeta = getPrecisionMeta(state.visionPrec);
    const vlmPrecMeta = getPrecisionMeta(state.vlmPrec);
    const expPrecMeta = getPrecisionMeta(state.expertPrec);

    const visFlopsG = model.modules.vision.baseFlopsG * camScale;
    const visWeightReadGB = model.modules.vision.baseWeightReadGB_bf16 * (visPrecMeta.bytes / 2.0);

    const vlmFlopsG = model.modules.vlm.baseFlopsG * prefixScale;
    const vlmWeightReadGB = model.modules.vlm.baseWeightReadGB_bf16 * (vlmPrecMeta.bytes / 2.0);

    const expFlopsG = model.modules.expert.baseFlopsG * horizonScale * stepScale;
    const expWeightReadGB = model.modules.expert.baseWeightReadGB_bf16 * stepScale * (expPrecMeta.bytes / 2.0);

    // 2. Evaluate 3 core modules
    const vision = evaluateModule(model.modules.vision, visFlopsG, visWeightReadGB, hw, bwGBs, state.visionPrec, computeEff, bwEff);
    const vlm = evaluateModule(model.modules.vlm, vlmFlopsG, vlmWeightReadGB, hw, bwGBs, state.vlmPrec, computeEff, bwEff);
    const expert = evaluateModule(model.modules.expert, expFlopsG, expWeightReadGB, hw, bwGBs, state.expertPrec, computeEff, bwEff);

    // 3. Aggregate full-frame metrics
    const totalFlopsG = vision.flopsG + vlm.flopsG + expert.flopsG;
    const totalWeightReadGB = vision.weightReadGB + vlm.weightReadGB + expert.weightReadGB;
    const totalAI = totalWeightReadGB > 0 ? totalFlopsG / totalWeightReadGB : 0;

    const cpuPrePostMs = state.cpuPrePostOverride ? state.cpuPrePostMs : cal.cpuPrePostMs;
    // Fitted classes (trt / ptg / pte) already embed launch behaviour; penalties only apply to the uncalibrated prior.
    const dispatchPenaltyMs = (!usingFit && !state.cudaGraph) ? (cal.graphOverheadMs * stepScale) : 0;
    const runtimePenaltyFactor = usingFit ? 1.0 : (state.runtime === 'pytorch' ? 1.38 : (state.runtime === 'hybrid' ? 1.06 : 1.0));

    const idealGpuMs = vision.idealMs + vlm.idealMs + expert.idealMs;
    const estGpuCoreMs = (vision.estMs + vlm.estMs + expert.estMs) * runtimePenaltyFactor;
    const estModelMs = estGpuCoreMs + dispatchPenaltyMs;
    const estTotalMs = estModelMs + cpuPrePostMs;
    const estFps = estTotalMs > 0 ? 1000 / estTotalMs : 0;
    const idealFps = idealGpuMs > 0 ? 1000 / idealGpuMs : 0;

    // 4. Memory footprint estimation
    const embedM = model.modules.vlm.embedParamsM || 0;
    const weightGB = (
      model.modules.vision.paramsM * visPrecMeta.bytes +
      model.modules.vlm.paramsM * vlmPrecMeta.bytes +
      embedM * 2.0 +
      model.modules.expert.paramsM * expPrecMeta.bytes
    ) / 1024;

    const runtimeOverheadGB = state.runtime === 'trt'
      ? Math.min(4.5, Math.max(1.2, weightGB * 0.30))
      : (state.runtime === 'hybrid'
        ? Math.min(7.5, Math.max(3.0, weightGB * 0.45))
        : Math.min(12.0, Math.max(5.0, weightGB * 0.65)));

    const kvActivationGB = (prefixTokens + state.horizon) * 0.0006; // ~0.6 GB order
    const processMemGB = weightGB + runtimeOverheadGB + kvActivationGB;
    const systemReserveGB = hw.unifiedMemory ? state.rosReserveGB : 0;
    const totalMemReqGB = processMemGB + systemReserveGB;
    const memMarginGB = hw.usableMemGB - totalMemReqGB;

    // 5. Real measured run lookup & MFU / Effective BW calculation
    const activeStepFilter = (model.id === 'flux3_action' && state.fltSteps) ? state.fltSteps : null;
    const bestMeasured = findBestMeasuredRun(data.runs, model.id, hw.id, activeStepFilter);
    const dominantPrec = state.vlmPrec;
    const dominantPeakTflops = getComputeForPrecision(hw, dominantPrec).tflops;

    let measuredMfuPct = null;
    let measuredEffBwGBs = null;
    let measuredBwUtilPct = null;
    if (bestMeasured && bestMeasured.modelMs > 0) {
      // Compute achieved TFLOPS using active step-scaled totalFlopsG
      const achievedTflops = totalFlopsG / bestMeasured.modelMs;
      measuredMfuPct = (achievedTflops / dominantPeakTflops) * 100;
      measuredEffBwGBs = totalWeightReadGB / (bestMeasured.modelMs / 1000);
      measuredBwUtilPct = (measuredEffBwGBs / bwGBs) * 100;
    }

    // 6. Power & Efficiency estimate
    const hwPowers = (data.runs || []).filter(r => r.hwId === hw.id && r.modelId === model.id && r.powerW && EXCLUDE_TAGS.indexOf(r.tag) < 0).map(r => r.powerW);
    const medPower = median(hwPowers);
    const powerSource = medPower ? 'measured-median' : 'tdp-prior';
    const estPowerW = medPower ? medPower : hw.tdpW * 0.75;
    const fpsPerWatt = estPowerW > 0 ? estFps / estPowerW : 0;
    const measuredFpsPerWatt = (bestMeasured && bestMeasured.fps && bestMeasured.powerW)
      ? bestMeasured.fps / bestMeasured.powerW
      : null;

    // 7. Expert latency share & bottleneck summary
    const rawGpuSum = vision.estMs + vlm.estMs + expert.estMs;
    const visionSharePct = rawGpuSum > 0 ? (vision.estMs / rawGpuSum) * 100 : 0;
    const vlmSharePct = rawGpuSum > 0 ? (vlm.estMs / rawGpuSum) * 100 : 0;
    const expertSharePct = rawGpuSum > 0 ? (expert.estMs / rawGpuSum) * 100 : 0;

    // 8. Six Co-Design Constraints (C1..C6)
    const refFps = bestMeasured && bestMeasured.fps ? bestMeasured.fps : estFps;
    const targetFps = state.targetFps;

    // C1: Real-time Control Frequency Gate
    let c1Status = 'pass';
    let c1Title = '达标';
    if (refFps < targetFps * 0.7) {
      c1Status = 'fail';
      c1Title = '严重不达标';
    } else if (refFps < targetFps) {
      c1Status = 'warn';
      c1Title = '低于目标线';
    }
    const c1Detail = bestMeasured
      ? `同平台最佳实测 ${bestMeasured.fps.toFixed(2)} FPS (${bestMeasured.totalMs.toFixed(1)} ms)，当前仿真估算 ${estFps.toFixed(2)} FPS，目标 ≥ ${targetFps.toFixed(1)} FPS (${(1000 / targetFps).toFixed(0)} ms)。`
      : `当前仿真估算 ${estFps.toFixed(2)} FPS (${estTotalMs.toFixed(1)} ms)，理想 Roofline 上限 ${idealFps.toFixed(1)} FPS，目标 ≥ ${targetFps.toFixed(1)} FPS。`;

    // C2: Memory / Unified RAM Capacity Wall
    let c2Status = 'pass';
    let c2Title = '余量充足';
    if (memMarginGB < 0) {
      c2Status = 'fail';
      c2Title = 'OOM 溢出';
    } else if (memMarginGB < Math.max(3, hw.usableMemGB * 0.15)) {
      c2Status = 'warn';
      c2Title = '内存吃紧';
    }
    const c2MeasuredNote = (bestMeasured && bestMeasured.memPeakGB > 0)
      ? ` 同平台最优实测显存峰 ${bestMeasured.memPeakGB.toFixed(2)} GB。`
      : '';
    const c2Detail = `权重 ${weightGB.toFixed(2)} GB + 运行时 ${runtimeOverheadGB.toFixed(1)} GB${hw.unifiedMemory ? ` + 系统/ROS2 ${systemReserveGB.toFixed(1)} GB` : ''} = 预计需求 ${totalMemReqGB.toFixed(1)} GB / 可用 ${hw.usableMemGB.toFixed(1)} GB（余量 ${memMarginGB >= 0 ? '+' : ''}${memMarginGB.toFixed(1)} GB）。${c2MeasuredNote}`;

    // C3: Action Expert Bandwidth Wall OR World-Model DiT Compute Wall
    let c3Name = '动作专家带宽倒挂墙';
    let c3Status = 'pass';
    let c3Title = '带宽均衡';
    let c3Detail = '';
    if (expert.bound === 'compute' && expertSharePct >= 55) {
      c3Name = 'DiT 动作/视频算力墙';
      if (refFps < targetFps) {
        c3Status = 'fail';
        c3Title = '严重算力受限';
      } else {
        c3Status = 'warn';
        c3Title = '算力主导瓶颈';
      }
      c3Detail = `${expert.label} ${state.denoiseSteps} 步去噪算量高达 ${(expert.flopsG / 1000).toFixed(2)} TFLOPs（占全网 ${((expert.flopsG / totalFlopsG) * 100).toFixed(1)}%），算术强度 ${expert.ai.toFixed(0)} FLOPs/B（远超芯片拐点 ${expert.ridgePoint.toFixed(0)} FLOPs/B），吃掉 ${expertSharePct.toFixed(1)}% 耗时。纯压缩显存带宽收益有限，需靠减步数（4→2 步）或算法侧重训削减推理期未来视频 Token。`;
    } else {
      if (expert.bound === 'memory' && expertSharePct >= 48) {
        c3Status = 'fail';
        c3Title = '严重带宽倒挂';
      } else if (expert.bound === 'memory' && expertSharePct >= 32) {
        c3Status = 'warn';
        c3Title = '带宽主导瓶颈';
      }
      c3Detail = `动作专家 ${state.denoiseSteps} 步去噪重读权重 ${expert.weightReadGB.toFixed(2)} GB，算术强度仅 ${expert.ai.toFixed(1)} FLOPs/B（远低于芯片拐点 ${expert.ridgePoint.toFixed(0)} FLOPs/B），以 ${((expert.flopsG / totalFlopsG) * 100).toFixed(1)}% 算量吃掉 ${expertSharePct.toFixed(1)}% 耗时。建议：减步数 (10→5) 或降 4-bit 专家权重。`;
    }

    // C4: Quantization Native Support & Tail Stability Gate
    const unsupportedList = [];
    if (!vision.nativeSupport) unsupportedList.push(`视觉 ${vision.precLabel}`);
    if (!vlm.nativeSupport) unsupportedList.push(`VLM ${vlm.precLabel}`);
    if (!expert.nativeSupport) unsupportedList.push(`专家 ${expert.precLabel}`);

    const usesInt8 = [state.visionPrec, state.vlmPrec, state.expertPrec].includes('int8');
    const usesNvfp4 = [state.visionPrec, state.vlmPrec, state.expertPrec].includes('nvfp4');

    let c4Status = 'pass';
    let c4Title = '原生支持 · 稳健';
    let c4Detail = `三段所选精度（${vision.precLabel} / ${vlm.precLabel} / ${expert.precLabel}）均为 ${hw.shortName} 硬件原生支持。`;
    if (unsupportedList.length > 0) {
      c4Status = 'fail';
      c4Title = '硬件无原生指令';
      c4Detail = `${hw.shortName} 不支持原生 ${unsupportedList.join('、')}，实际部署须改走 ${hw.nativeSupport.int8 ? 'INT8 / FP16' : 'FP16'} 路线（算力已自动按回退精度计算）。`;
    } else if (model.id === 'flux3_action' && usesNvfp4) {
      c4Status = 'pass';
      c4Title = '原生 sm_110a FP4 · SmoothQuant 稳态';
      c4Detail = `v4 去 TE 改手写 sm_110a PTX 原生 NVFP4 + 离线 SmoothQuant：无跳块压至 852 ms（11.16 GB / GT 1.75°），敏感块保 FP8 884 ms（GT 1.65° / 最大差 5.38°），叠双静态图 DBCache 达 687.5–731.1 ms（反超 4090）；近无损主力可选 v4 全栈 FP8+FP8Attn（1,124 ms / Cos 0.99984 / 最大差 2.57°）。`;
    } else if (model.id === 'flux3_action' && expert.prec === 'fp8') {
      c4Status = 'pass';
      c4Title = 'v4 全栈 FP8 近无损 · 避坑 4090 配方';
      c4Detail = `Blackwell 原生融合 FP8 + 零拷贝 cuDNN 9.22 FP8 FMHA 实测 1,124 ms（13.77 GB / Cos 0.99984 / GT 1.52° / 最大差 2.57°）；切勿照搬 4090 的 TorchAO FP8（4,736 ms）或 FP16-mixed（4,154 ms）配方，在 Thor 上均为负优化。`;
    } else if (usesInt8) {
      c4Status = 'warn';
      c4Title = '需防 INT8 长尾翻转';
      c4Detail = `实测表明 SmoothQuant INT8 均值贴近原版且最省电，但存在单帧离群风险（如 LIBERO 第 80 帧跌至 0.8438）；务必对输出头做 FP16 保护并抽检 ≥10 帧长尾。`;
    } else if (usesNvfp4) {
      c4Status = 'pass';
      c4Title = '原生 FP4 · 需 gateup 规避 #5012';
      c4Detail = `Blackwell 原生 4-bit NVFP4 带宽/体积最优；在 TRT 10.16.1 上须合并 gate_proj+up_proj 为 gateup_proj 绕开 #5012 Myelin 哈希 Bug（实测余弦恢复至 0.99938）。`;
    }

    // C5: CPU Core Contention & CUDA Graph Gate
    let c5Status = 'pass';
    let c5Title = 'CPU 释放充分';
    let c5Detail = '';
    if (hw.cpuCores <= 4) {
      c5Status = 'fail';
      c5Title = 'CPU 核数受限 (4核)';
      c5Detail = `${hw.shortName} 仅 ${hw.cpuCores} 核 ARM（含 AI CPU 分摊），多路相机解码 + ROS2 易成为预处理瓶颈。`;
    } else if (!state.cudaGraph) {
      c5Status = 'warn';
      c5Title = '未开 CUDA Graph';
      c5Detail = `未开启 CUDA Graph：同芯片实测显示 Eager 相比静态图会引入数十至数百 ms 的算子派发气泡（如 Thor LingBot 动作专家 528 → 300 ms；FLUX3-action DiT 3,665 → 1,761 ms），CPU 占用升至 ~0.9–1.0 核；务必开启静态图捕获。`;
    } else if (model.id === 'flux3_action') {
      c5Status = 'pass';
      c5Title = '全链路 13 静态图 · 99.4% GPU 活跃';
      c5Detail = `v4 已将 Video VAE、Qwen3-VL (24L ViT + 32L LLM)、dit_prep 与 DiT 全部收入 13 个静态 CUDA Graph（消除 49.2 ms 上游 Eager 空转），Perfetto 实测全帧 GPU 活跃度达 99.1%–99.4%，Thor 仅占 ~1.1 / ${hw.cpuCores} 核（余 ~10.9 核给 ROS2/SLAM）。`;
    } else {
      c5Detail = `静态 CUDA Graph 模式下实测 Thor 仅占 0.08–0.16 / ${hw.cpuCores} 核（释放 >98.7% CPU 给 ROS2/SLAM）；桌面/云端若出现 ~1.0 核自旋等待，可开启 BlockingSync 释放。`;
    }

    // C6: Power & Edge Thermal Envelope
    let c6Status = 'pass';
    let c6Title = '端侧能效优异';
    if (hw.formFactor === '台下独显' || hw.formFactor === '云端对照') {
      c6Status = 'warn';
      c6Title = '高功耗 · 仅限台下/机房';
    } else if (hw.tdpW > 100) {
      c6Status = 'warn';
      c6Title = '高功耗端侧 (需强散热)';
    } else if (estPowerW > hw.tdpW * 1.02) {
      c6Status = 'warn';
      c6Title = '触碰端侧功耗墙';
    }
    const c6Detail = `额定 TDP ${hw.tdpRange}，预计稳态功耗 ~${estPowerW.toFixed(1)} W，推理能效 ${fpsPerWatt.toFixed(3)} FPS/W` +
      (measuredFpsPerWatt ? `（实测最优 ${measuredFpsPerWatt.toFixed(3)} FPS/W）。` : '。');

    const constraints = [
      { code: 'C1', name: '实时控制频率门限', status: c1Status, badge: c1Title, value: `${refFps.toFixed(2)} FPS`, target: `≥ ${targetFps} FPS`, detail: c1Detail },
      { code: 'C2', name: '内存 / 显存容量墙', status: c2Status, badge: c2Title, value: `${totalMemReqGB.toFixed(1)} GB`, target: `≤ ${hw.usableMemGB.toFixed(0)} GB`, detail: c2Detail },
      { code: 'C3', name: c3Name, status: c3Status, badge: c3Title, value: `AI ${expert.ai.toFixed(0)}`, target: `占比 ${expertSharePct.toFixed(0)}%`, detail: c3Detail },
      { code: 'C4', name: '量化原生支持与长尾', status: c4Status, badge: c4Title, value: `${vlm.precLabel}/${expert.precLabel}`, target: hw.nativeSupport.fp8 ? 'FP8/FP4' : 'INT8/FP16', detail: c4Detail },
      { code: 'C5', name: 'CPU 占核与 Graph 派发', status: c5Status, badge: c5Title, value: `${hw.cpuCores} 核`, target: state.cudaGraph ? 'Graph ON' : 'Graph OFF', detail: c5Detail },
      { code: 'C6', name: '端侧功耗与能效包络', status: c6Status, badge: c6Title, value: `${estPowerW.toFixed(0)} W`, target: `${fpsPerWatt.toFixed(3)} FPS/W`, detail: c6Detail }
    ];

    return {
      hw,
      model,
      bwGBs,
      bwIsMeasured,
      prefixTokens,
      computeEff,
      bwEff,
      modules: { vision, vlm, expert },
      shares: { visionPct: visionSharePct, vlmPct: vlmSharePct, expertPct: expertSharePct },
      totals: {
        flopsG: totalFlopsG,
        flopsT: totalFlopsG / 1000,
        weightReadGB: totalWeightReadGB,
        ai: totalAI,
        idealGpuMs,
        idealFps,
        cpuPrePostMs,
        dispatchPenaltyMs,
        estModelMs,
        estTotalMs,
        estFps,
        weightGB,
        runtimeOverheadGB,
        systemReserveGB,
        totalMemReqGB,
        memMarginGB,
        estPowerW,
        fpsPerWatt,
        dominantPeakTflops,
        ridgePoint: (dominantPeakTflops * 1000) / bwGBs
      },
      bestMeasured,
      measuredMfuPct,
      measuredEffBwGBs,
      measuredBwUtilPct,
      measuredFpsPerWatt,
      powerSource,
      calibration,
      constraints
    };
  }

  /* ======================================================================
     Validation (leave-one-out), design-space solving & sensitivity sweeps
     ====================================================================== */
  function stateFromRun(data, run, extra) {
    const model = data.models.find(m => m.id === run.modelId);
    const [pv, pl, pe] = inferPrecisions(run);
    const cls = implClass(run);
    return Object.assign({
      hwId: run.hwId, modelId: run.modelId, targetFps: 4,
      cameras: model.defaultCameras, horizon: model.defaultHorizon,
      denoiseSteps: (typeof run.denoiseSteps === 'number') ? run.denoiseSteps : model.defaultDenoiseSteps,
      visionPrec: pv, vlmPrec: pl, expertPrec: pe,
      runtime: cls === 'trt' ? ((run.engine || '').indexOf('Hybrid') >= 0 ? 'hybrid' : 'trt') : (cls === 'fused' ? 'hybrid' : 'pytorch'),
      cudaGraph: !!run.cudaGraph, useMeasuredBw: true, rosReserveGB: 2.5,
      hwOverride: { enabled: false }, calCls: cls
    }, extra || {});
  }

  function validateModel(data) {
    const pool = new Set(getFitPool(data).map(e => e.runId));
    const rows = [];
    data.runs.forEach(run => {
      if (!(run.modelMs > 0) || !(run.totalMs > 0) || EXCLUDE_TAGS.indexOf(run.tag) >= 0) return;
      if (!data.hardware.find(h => h.id === run.hwId)) return;
      const inFit = pool.has(run.id);
      const an = computeAnalysis(data, stateFromRun(data, run, { calExcludeRunId: run.id }));
      const pred = an.totals.estTotalMs;
      const errPct = ((pred - run.totalMs) / run.totalMs) * 100;
      rows.push({
        run, pred, meas: run.totalMs, errPct, inFit,
        level: an.calibration.level, mode: an.calibration.mode,
        levelLabel: an.calibration.levelLabel, n: an.calibration.n
      });
    });
    const agg = list => {
      if (!list.length) return null;
      const ab = list.map(r => Math.abs(r.errPct));
      return {
        n: list.length,
        mape: ab.reduce((a, b) => a + b, 0) / ab.length,
        median: median(ab),
        within15: ab.filter(x => x <= 15).length / ab.length * 100,
        within30: ab.filter(x => x <= 30).length / ab.length * 100,
        bias: list.reduce((a, r) => a + r.errPct, 0) / list.length
      };
    };
    const primary = rows.filter(r => r.level !== null && r.level <= 1);
    const extrap = rows.filter(r => r.level === null || r.level >= 2);
    const byGroup = {};
    primary.forEach(r => {
      const k = r.run.modelId;
      (byGroup[k] = byGroup[k] || []).push(r);
    });
    const byModel = {};
    Object.keys(byGroup).forEach(k => { byModel[k] = agg(byGroup[k]); });
    return { rows, primary: agg(primary), extrap: agg(extrap), byModel };
  }

  function solveScale(fn, target) {
    if (fn(1) >= target) return 1;
    let lo = 1, hi = 64;
    if (fn(hi) < target) return null;
    for (let i = 0; i < 40; i++) {
      const mid = (lo + hi) / 2;
      if (fn(mid) >= target) hi = mid; else lo = mid;
    }
    return hi;
  }

  function requiredScales(data, st, target) {
    const fps = (sb, sc, steps) => computeAnalysis(data, Object.assign({}, st, {
      hwScale: { bw: sb, compute: sc },
      denoiseSteps: steps == null ? st.denoiseSteps : steps
    })).totals.estFps;
    const out = {
      fps0: fps(1, 1),
      bw: solveScale(s => fps(s, 1), target),
      compute: solveScale(s => fps(1, s), target),
      both: solveScale(s => fps(s, s), target),
      minSteps: null
    };
    for (let s = st.denoiseSteps; s >= 1; s--) {
      if (fps(1, 1, s) >= target) { out.minSteps = s; break; }
    }
    // maximum steps that still meet the target (design headroom)
    out.maxSteps = null;
    for (let s = 1; s <= 30; s++) { if (fps(1, 1, s) >= target) out.maxSteps = s; }
    return out;
  }

  // Compute Roofline comparison curves across multiple chips for the Roofline SVG
  function computeMultiChipRoofline(data, state, chipIds, precMode) {
    const chips = chipIds
      .map(id => data.hardware.find(h => h.id === id))
      .filter(Boolean)
      .map(baseHw => {
        const hw = baseHw.id === state.hwId ? resolveHardware(baseHw, state.hwOverride) : baseHw;
        const { bwGBs, isMeasured } = getEffectiveBandwidth(hw, state.useMeasuredBw);
        // For each chip, pick either requested precMode or its best natively supported fast precision if 'best_native'
        let prec = precMode;
        if (precMode === 'best_native') {
          if (hw.nativeSupport.nvfp4) prec = 'nvfp4';
          else if (hw.nativeSupport.fp8) prec = 'fp8';
          else if (hw.nativeSupport.int8) prec = 'int8';
          else prec = 'fp16';
        }
        const comp = getComputeForPrecision(hw, prec);
        const ridgeAI = (comp.tflops * 1000) / bwGBs;
        return {
          id: hw.id,
          name: hw.shortName,
          fullName: hw.name,
          color: hw.color,
          bwGBs,
          bwIsMeasured: isMeasured,
          peakTflops: comp.tflops,
          precLabel: comp.label,
          native: comp.native,
          ridgeAI,
          isSelected: hw.id === state.hwId
        };
      });
    return chips;
  }

  global.VLAEngine = {
    PREC_META,
    getPrecisionMeta,
    resolveHardware,
    getEffectiveBandwidth,
    getComputeForPrecision,
    computeAnalysis,
    computeMultiChipRoofline,
    findBestMeasuredRun,
    getFitPool,
    getCalibration,
    impliedEfficiency,
    inferPrecisions,
    implClass,
    classFromState,
    bestNativeConfig,
    validateModel,
    requiredScales,
    stateFromRun,
    FIT_LEVELS
  };
})(window);
