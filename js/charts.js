/* ==========================================================================
   Edge VLA Co-Design Lab - Native Theme-Aware Interactive SVG Charts
   Zero external libraries. Supports Light/Dark CSS variables & hover tooltips.
   ========================================================================== */

(function (global) {
  'use strict';

  function esc(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function fmt(num, digits) {
    if (num === null || num === undefined || Number.isNaN(num)) return '—';
    return Number(num).toFixed(digits == null ? 2 : digits);
  }

  function shortPlatform(label, hwId) {
    if (hwId === 'thor_t5000') return 'T5000';
    if (hwId === 'thor_t4000') return (label || '').includes('7.1') ? 'T4000(7.1)' : 'T4000';
    if (hwId === 'rtx_3090') return '3090';
    if (hwId === 'rtx_4090') return '4090';
    if (hwId === 'agx_orin_64g') return 'AGXOrin';
    if (hwId === 'orin_nx_16g') return 'OrinNX';
    if (hwId === 'orangepi_aipro_20t') return 'OPi20T';
    if (hwId === 'a800_80g') return 'A800';
    return (label || '').split(' ')[0];
  }

  function shortScheme(scheme) {
    return String(scheme || '')
      .replace(/Hybrid TRT 1[01]\.\d+\s*/g, 'TRT ')
      .replace(/TRT 11\.5\s*/g, 'TRT ')
      .replace(/TRT 8\.6\s*/g, 'TRT ')
      .replace(/SmoothQuant/g, 'SQ')
      .replace(/PyTorch/g, 'PT')
      .replace(/CUDAGraph/g, 'Graph')
      .replace(/双图 Graph\+SDPA/g, '双图+SDPA')
      .replace(/动作专家 Graph/g, '专家Graph')
      .replace(/gateup PR满血/g, 'gateup满血')
      .replace(/整图\+FP16头保护/g, '整图护头')
      .replace(/4块零PyTorch/g, '4块拆块')
      .replace(/torchao 动态 W8A8/g, 'torchao')
      .replace(/\(compile,\s*合成图\)/g, '(合成)')
      .replace(/\(compile,\s*LIBERO\)/g, '(真图)')
      .replace(/\(torch\.compile\)/g, '(compile)')
      .replace(/Step 9:\s*\+融合 Router \+ 自清零 \(全 FP8 无损版\)/g, 'Step 9 全FP8融合(无损)')
      .replace(/Step 12:\s*\+专家稠密层压原生 FP8 \(满血版\)/g, 'Step 12 满血版(NVFP4+FP8)')
      .replace(/Step 12 \(全 INT8\):\s*INT8 VLM \+ INT8 MoE \+ _int_mm 稠密/g, 'Step 12 全INT8(融合)')
      .replace(/Step 12 \(混合\):\s*双 NVFP4 \+ _int_mm INT8 稠密层/g, 'Step 12 混合(NVFP4+INT8)')
      .replace(/\s+/g, ' ')
      .trim();
  }

  function shortRunLabel(r, maxLen) {
    const lim = maxLen || 30;
    if (r.shortLabel) {
      return r.shortLabel.length > lim ? r.shortLabel.slice(0, lim - 1) + '…' : r.shortLabel;
    }
    const raw = `${shortPlatform(r.platformLabel, r.hwId)} · ${shortScheme(r.scheme)}`;
    return raw.length > lim ? raw.slice(0, lim - 1) + '…' : raw;
  }

  function pickBalancedRuns(valid, maxRows) {
    if (!valid || valid.length <= maxRows) return valid || [];
    const tagRank = t => {
      if (t === 'best' || t === 'recommended_stable' || t === 'recommended' || t === 'best_desktop' || t === 'baseline_cloud' || t === 'int8_best') return 0;
      if (t === 'baseline_graph' || t === 'baseline' || t === 'cross_compare' || t === 'measured' || t === 'step_endpoint') return 1;
      if (t === 'opt_step') return 4;
      if (t === 'antipattern') return 2;
      return 3;
    };
    const hwOrder = [];
    const groups = new Map();
    valid.forEach((r, idx) => {
      const k = r.hwId || 'other';
      if (!groups.has(k)) {
        hwOrder.push(k);
        groups.set(k, []);
      }
      groups.get(k).push({ r, idx });
    });
    const queues = hwOrder.map(k =>
      groups.get(k).slice().sort((a, b) => {
        const d = tagRank(a.r.tag) - tagRank(b.r.tag);
        if (d !== 0) return d;
        const ta = typeof a.r.totalMs === 'number' ? a.r.totalMs : 1e9;
        const tb = typeof b.r.totalMs === 'number' ? b.r.totalMs : 1e9;
        return ta - tb;
      })
    );
    const chosen = new Set();
    let added = true;
    while (chosen.size < maxRows && added) {
      added = false;
      for (const q of queues) {
        if (chosen.size >= maxRows) break;
        if (q.length) {
          chosen.add(q.shift().idx);
          added = true;
        }
      }
    }
    return valid.filter((_, idx) => chosen.has(idx));
  }

  function hwColor(hwId) {
    const map = {
      thor_t4000: '#059669',
      thor_t5000: '#0891b2',
      rtx_3090: '#2563eb',
      rtx_4090: '#4f46e5',
      agx_orin_64g: '#db2777',
      orin_nx_16g: '#dc2626',
      orangepi_aipro_20t: '#d97706',
      a800_80g: '#7c3aed',
      thor_t3000: '#10b981',
      horizon_s600: '#ec4899',
      rtx_5080: '#0ea5e9',
      custom_hw: '#6366f1'
    };
    return map[hwId] || '#64748b';
  }

  function bindTooltips(container) {
    const tip = document.getElementById('chart-tooltip');
    if (!tip || !container) return;
    const nodes = container.querySelectorAll('[data-tip]');
    nodes.forEach(node => {
      node.addEventListener('mouseenter', e => {
        tip.innerHTML = node.getAttribute('data-tip');
        tip.classList.add('visible');
        moveTip(e, tip);
      });
      node.addEventListener('mousemove', e => moveTip(e, tip));
      node.addEventListener('mouseleave', () => {
        tip.classList.remove('visible');
      });
    });
  }

  function moveTip(e, tip) {
    const pad = 14;
    const rect = tip.getBoundingClientRect();
    let x = e.clientX + pad;
    let y = e.clientY + pad;
    if (x + rect.width > window.innerWidth - 10) x = Math.max(10, e.clientX - rect.width - pad);
    if (y + rect.height > window.innerHeight - 10) y = Math.max(10, e.clientY - rect.height - pad);
    tip.style.left = x + 'px';
    tip.style.top = y + 'px';
  }

  function emptyState(container, msg) {
    container.innerHTML = `<div class="chart-empty">${esc(msg || '暂无匹配数据')}</div>`;
  }

  /* ------------------------------------------------------------------------
     1. Multi-Chip Log-Log Roofline Chart
     ------------------------------------------------------------------------ */
  function renderRooflineChart(container, chips, analysis, measuredPoints) {
    if (!container || !chips || !chips.length) return emptyState(container, '无芯片数据');

    const W = 780, H = 430;
    const m = { t: 62, r: 162, b: 50, l: 64 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    const isFlux = analysis && analysis.model && analysis.model.id === 'flux3_action';
    const modList = [
      { key: 'expert', tag: isFlux ? '③ DiT' : '③ 专家', color: '#dc2626', mod: analysis.modules.expert },
      { key: 'vision', tag: isFlux ? '① VAE' : '① 视觉', color: '#0891b2', mod: analysis.modules.vision },
      { key: 'vlm',    tag: isFlux ? '② Qwen' : '② VLM',  color: '#7c3aed', mod: analysis.modules.vlm }
    ].sort((a, b) => a.mod.ai - b.mod.ai);

    const maxDataAI = Math.max(
      4000,
      ...modList.map(i => (i.mod.ai || 0) * 1.4),
      ...(measuredPoints || []).map(p => (p.ai || 0) * 1.4)
    );
    const minX = 1, maxX = maxDataAI > 4000 ? 12000 : 4000;
    const minY = 0.05, maxY = 1500;

    const sx = v => m.l + (Math.log10(Math.max(minX, Math.min(maxX, v))) - Math.log10(minX)) / (Math.log10(maxX) - Math.log10(minX)) * pw;
    const sy = v => m.t + ph - (Math.log10(Math.max(minY, Math.min(maxY, v))) - Math.log10(minY)) / (Math.log10(maxY) - Math.log10(minY)) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Multi-Chip Log-Log Roofline">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    // Grid lines
    const xTicks = maxX > 4000
      ? [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
      : [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 4000];
    const xMajors = new Set([1, 10, 100, 1000, 10000]);
    xTicks.forEach(t => {
      const x = sx(t);
      const isMaj = xMajors.has(t);
      svg += `<line x1="${x}" y1="${m.t}" x2="${x}" y2="${m.t + ph}" stroke="var(--chart-grid)" stroke-width="${isMaj ? 1 : 0.6}" stroke-dasharray="${isMaj ? '' : '2,3'}" opacity="${isMaj ? 0.9 : 0.55}" />`;
      if (isMaj || t === 50 || t === 500 || t === 5000) {
        svg += `<text x="${x}" y="${m.t + ph + 18}" text-anchor="middle" font-size="11" fill="var(--chart-muted)" class="mono">${t >= 10000 ? '10k' : t}</text>`;
      }
    });

    const yTicks = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000];
    const yMajors = new Set([1, 10, 100, 1000]);
    yTicks.forEach(t => {
      const y = sy(t);
      const isMaj = yMajors.has(t);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="var(--chart-grid)" stroke-width="${isMaj ? 1 : 0.6}" stroke-dasharray="${isMaj ? '' : '2,3'}" opacity="${isMaj ? 0.9 : 0.55}" />`;
      if (isMaj || t === 0.2 || t === 5 || t === 50 || t === 500) {
        svg += `<text x="${m.l - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="var(--chart-muted)" class="mono">${t >= 1 ? t : t.toFixed(1)}</text>`;
      }
    });

    // Non-overlapping pill X coordinates in header band (2 rows if needed)
    const pillW = 94;
    const placedPills = [];
    modList.forEach(item => {
      const ai = item.mod.ai;
      if (ai <= 0) return;
      const x = sx(ai);
      svg += `<line x1="${x}" y1="${m.t}" x2="${x}" y2="${m.t + ph}" stroke="${item.color}" stroke-width="1.3" stroke-dasharray="4,3" opacity="0.65" />`;

      let px = Math.min(m.l + pw - pillW, Math.max(m.l, x - pillW / 2));
      let row = 0;
      if (placedPills.some(p => p.row === 0 && Math.abs(p.px - px) < pillW + 6)) {
        row = 1;
      }
      if (placedPills.some(p => p.row === row && Math.abs(p.px - px) < pillW + 6)) {
        px = Math.max(m.l, Math.min(m.l + pw - pillW, placedPills[placedPills.length - 1].px + pillW + 8));
      }
      placedPills.push({ px, row });
      const py = row === 0 ? 8 : 34;
      svg += `<line x1="${x}" y1="${py + 15}" x2="${x}" y2="${m.t}" stroke="${item.color}" stroke-width="1" opacity="0.6" />`;
      svg += `<rect x="${px}" y="${py}" width="${pillW}" height="16" rx="3" fill="var(--chart-bg)" stroke="${item.color}" stroke-width="1" />`;
      svg += `<text x="${px + pillW / 2}" y="${py + 11.5}" text-anchor="middle" font-size="9.5" font-weight="700" fill="${item.color}">${item.tag} AI=${fmt(ai, 0)}</text>`;
    });

    // Plot each chip's Roofline curve
    chips.forEach(chip => {
      const bw = chip.bwGBs;
      const peak = chip.peakTflops;
      const ridge = chip.ridgeAI;

      const x0 = Math.max(minX, (minY * 1000) / bw);
      const y0 = (bw * x0) / 1000;
      const rx = Math.min(maxX, Math.max(minX, ridge));
      const ry = Math.min(peak, (bw * rx) / 1000);

      let pathD = `M ${sx(x0).toFixed(1)} ${sy(y0).toFixed(1)} L ${sx(rx).toFixed(1)} ${sy(ry).toFixed(1)}`;
      if (ridge < maxX) {
        pathD += ` L ${sx(maxX).toFixed(1)} ${sy(peak).toFixed(1)}`;
      }

      const sw = chip.isSelected ? 3.2 : 1.9;
      const op = chip.isSelected ? 1.0 : 0.74;
      const precTxt = chip.native ? chip.precLabel : 'FP16回退';
      const tip = `<b>${esc(chip.fullName)}</b><br/>精度: ${esc(precTxt)} (${chip.native ? '原生支持' : '不支持原生 ' + esc(chip.precLabel) + '，算力已回退 FP16'})<br/>稠密峰值: <b>${fmt(peak, 1)} TFLOPS</b><br/>带宽: <b>${fmt(bw, 1)} GB/s</b> (${chip.bwIsMeasured ? '实测' : '理论'})<br/>Roofline 拐点: <b>${fmt(ridge, 0)} FLOPs/B</b>`;

      svg += `<path d="${pathD}" fill="none" stroke="${chip.color}" stroke-width="${sw}" opacity="${op}" stroke-linecap="round" stroke-linejoin="round" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      if (ridge >= minX && ridge <= maxX) {
        svg += `<circle cx="${sx(rx)}" cy="${sy(ry)}" r="${chip.isSelected ? 4.5 : 3}" fill="${chip.color}" stroke="var(--chart-bg)" stroke-width="1.5" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      }
    });

    // Simulated module operating points on selected chip
    const selChip = chips.find(c => c.isSelected);
    if (selChip) {
      modList.forEach(item => {
        const mod = item.mod;
        const cx = sx(mod.ai);
        const cy = sy(Math.max(minY, mod.achievedTflops));
        const ceilingTflops = Math.min(mod.peakTflops, (analysis.bwGBs * mod.ai) / 1000);
        const utilPct = ceilingTflops > 0 ? (mod.achievedTflops / ceilingTflops) * 100 : 0;
        const tip = `<b>${esc(item.tag)} · ${esc(analysis.hw.shortName)}</b><br/>算量: ${fmt(mod.flopsG, 1)} GFLOPs | 访存: ${fmt(mod.weightReadGB, 2)} GB<br/>算术强度: <b>${fmt(mod.ai, 1)} FLOPs/B</b><br/>预估达成算力: <b>${fmt(mod.achievedTflops, 2)} TFLOPS</b> (屋顶占比 ${fmt(utilPct, 1)}%)<br/>预估耗时: <b>${fmt(mod.estMs, 1)} ms</b> (${mod.bound === 'memory' ? '带宽受限' : '算力受限'})`;
        svg += `<circle cx="${cx}" cy="${cy}" r="6" fill="${item.color}" stroke="var(--chart-bg)" stroke-width="2" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      });
    }

    // Real measured operating points (diamond markers)
    (measuredPoints || []).forEach(pt => {
      const cx = sx(pt.ai);
      const cy = sy(Math.max(minY, pt.achievedTflops));
      const tip = `<b>★ 实测点: ${esc(pt.platformLabel)}</b><br/>方案: ${esc(pt.scheme)}<br/>纯模型延迟: <b>${fmt(pt.modelMs, 2)} ms</b> (${fmt(pt.fps, 2)} FPS)<br/>整网算术强度: ${fmt(pt.ai, 1)} FLOPs/B<br/>实测等效算力: <b>${fmt(pt.achievedTflops, 2)} TFLOPS</b>`;
      svg += `<polygon points="${cx},${cy - 7} ${cx + 7},${cy} ${cx},${cy + 7} ${cx - 7},${cy}" fill="${hwColor(pt.hwId)}" stroke="#ffffff" stroke-width="1.6" data-tip="${esc(tip)}" style="cursor:pointer" />`;
    });

    // Axes & titles
    svg += `<line x1="${m.l}" y1="${m.t}" x2="${m.l}" y2="${m.t + ph}" stroke="var(--chart-axis)" stroke-width="1.2" />`;
    svg += `<line x1="${m.l}" y1="${m.t + ph}" x2="${m.l + pw}" y2="${m.t + ph}" stroke="var(--chart-axis)" stroke-width="1.2" />`;
    svg += `<text x="${m.l + pw / 2}" y="${H - 10}" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--chart-text)">算术强度 Arithmetic Intensity (FLOPs / Byte, Log₁₀)</text>`;
    svg += `<text x="16" y="${m.t + ph / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--chart-text)" transform="rotate(-90 16 ${m.t + ph / 2})">可达算力 Attainable TFLOPS (Log₁₀)</text>`;

    // Right-side Legend
    const lx = m.l + pw + 14;
    let ly = m.t + 8;
    svg += `<text x="${lx}" y="${ly}" font-size="10.5" font-weight="700" fill="var(--chart-muted)">芯片屋顶线 (实测/理论)</text>`;
    ly += 16;
    chips.forEach(chip => {
      svg += `<line x1="${lx}" y1="${ly - 3}" x2="${lx + 16}" y2="${ly - 3}" stroke="${chip.color}" stroke-width="${chip.isSelected ? 3.2 : 2}" />`;
      svg += `<text x="${lx + 22}" y="${ly}" font-size="10.5" font-weight="${chip.isSelected ? 700 : 500}" fill="var(--chart-text)">${esc(chip.name)}</text>`;
      const precTxt = chip.native ? chip.precLabel : 'FP16回退';
      svg += `<text x="${lx + 22}" y="${ly + 12}" font-size="9.2" fill="var(--chart-muted)" class="mono">${fmt(chip.peakTflops, 0)}T ${precTxt} / ${fmt(chip.bwGBs, 0)}G/s</text>`;
      ly += 30;
    });

    ly += 8;
    svg += `<text x="${lx}" y="${ly}" font-size="10.5" font-weight="700" fill="var(--chart-muted)">图例标记</text>`;
    ly += 15;
    svg += `<text x="${lx}" y="${ly}" font-size="9.5" font-weight="600" fill="var(--chart-muted)">● 三段仿真点 (${esc(analysis.hw.shortName)})</text>`;
    ly += 15;
    modList.forEach(item => {
      svg += `<circle cx="${lx + 6}" cy="${ly - 3.5}" r="4" fill="${item.color}" stroke="var(--chart-bg)" stroke-width="1.3" />`;
      svg += `<text x="${lx + 16}" y="${ly}" font-size="9.5" fill="var(--chart-text)">${esc(item.tag)} (AI=${fmt(item.mod.ai, 0)})</text>`;
      ly += 15;
    });
    ly += 4;
    svg += `<polygon points="${lx + 6},${ly - 8} ${lx + 11},${ly - 3.5} ${lx + 6},${ly + 1} ${lx + 1},${ly - 3.5}" fill="none" stroke="var(--chart-text)" stroke-width="1.6" />`;
    svg += `<text x="${lx + 16}" y="${ly}" font-size="9.5" font-weight="600" fill="var(--chart-text)">真机实测落点 (色同芯片)</text>`;

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     2. Pareto Bubble Chart (FPS vs Cosine Similarity vs Power)
     ------------------------------------------------------------------------ */
  function renderParetoChart(container, runs, targetFps) {
    const valid = (runs || []).filter(r =>
      typeof r.fps === 'number' && r.fps > 0 &&
      typeof r.cosineMean === 'number' && r.cosineMean >= 0.97 &&
      r.tag !== 'bug'
    );
    if (!valid.length) return emptyState(container, '当前模型暂无同时含 FPS 与余弦精度数据的记录');

    const W = 560, H = 320;
    const m = { t: 30, r: 24, b: 44, l: 58 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    const maxFps = Math.max(targetFps * 1.4, ...valid.map(r => r.fps)) * 1.14;
    const minCosRaw = Math.min(...valid.map(r => r.cosineMean));
    const minCos = Math.max(0.97, Math.floor(minCosRaw * 200) / 200 - 0.002);
    const maxCos = 1.0012;

    const sx = v => m.l + (Math.max(0, v) / maxFps) * pw;
    const sy = v => m.t + ph - ((Math.max(minCos, Math.min(maxCos, v)) - minCos) / (maxCos - minCos)) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Pareto FPS vs Cosine">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    // Pass zone shading + top-margin target callout (never overlaps bubbles!)
    if (targetFps < maxFps) {
      const tx = sx(targetFps);
      const ty = sy(Math.max(minCos, 0.995));
      svg += `<rect x="${tx}" y="${m.t}" width="${m.l + pw - tx}" height="${Math.max(0, ty - m.t)}" fill="var(--color-pass)" opacity="0.08" />`;
      svg += `<line x1="${tx}" y1="${m.t}" x2="${tx}" y2="${m.t + ph}" stroke="var(--color-pass)" stroke-width="1.5" stroke-dasharray="5,4" />`;
      svg += `<text x="${tx}" y="${m.t - 8}" text-anchor="middle" font-size="10" font-weight="700" fill="var(--color-pass)">达标红线 ${targetFps} FPS →</text>`;
    }

    // Grid
    const ySteps = 4;
    for (let i = 0; i <= ySteps; i++) {
      const v = minCos + (1.0 - minCos) * (i / ySteps);
      const y = sy(v);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="var(--chart-grid)" stroke-width="0.8" />`;
      svg += `<text x="${m.l - 7}" y="${y + 3.5}" text-anchor="end" font-size="10" fill="var(--chart-muted)" class="mono">${v.toFixed(3)}</text>`;
    }
    const xSteps = 5;
    for (let i = 0; i <= xSteps; i++) {
      const v = (maxFps * i) / xSteps;
      const x = sx(v);
      svg += `<line x1="${x}" y1="${m.t}" x2="${x}" y2="${m.t + ph}" stroke="var(--chart-grid)" stroke-width="0.8" />`;
      svg += `<text x="${x}" y="${m.t + ph + 16}" text-anchor="middle" font-size="10" fill="var(--chart-muted)" class="mono">${v.toFixed(1)}</text>`;
    }

    // Choose at most 1 best run per hwId + key tag for non-overlapping text labels
    const labelIds = new Set();
    const bestThor = valid.filter(r => r.hwId === 'thor_t4000' && r.tag === 'best').sort((a, b) => b.cosineMean - a.cosineMean)[0];
    const stableThor = valid.filter(r => r.hwId === 'thor_t4000' && r.tag === 'recommended_stable')[0];
    const best3090 = valid.filter(r => r.hwId === 'rtx_3090' && r.tag === 'best_desktop')[0];
    const bestAgx = valid.filter(r => r.hwId === 'agx_orin_64g').sort((a, b) => b.fps - a.fps)[0];
    const bestOrin = valid.filter(r => r.hwId === 'orin_nx_16g').sort((a, b) => b.fps - a.fps)[0];
    [bestThor, stableThor, best3090, bestAgx, bestOrin].filter(Boolean).forEach(r => labelIds.add(r.id));

    const sorted = valid.slice().sort((a, b) => (b.powerW || 60) - (a.powerW || 60));
    const placedLabels = [];

    sorted.forEach(r => {
      const cx = sx(r.fps);
      const cy = sy(r.cosineMean);
      const p = r.powerW || 60;
      const rad = Math.max(6, Math.min(18, 4.5 + Math.sqrt(p) * 0.72));
      const c = hwColor(r.hwId);
      const tip = `<b>${esc(r.platformLabel)}</b><br/>${esc(r.scheme)}<br/>帧率: <b>${fmt(r.fps, 2)} FPS</b> (${fmt(r.totalMs, 1)} ms)<br/>余弦均值: <b>${r.cosineMean.toFixed(5)}</b>${r.cosineMin ? ` (Min ${r.cosineMin.toFixed(4)})` : ''}<br/>稳态功耗: <b>${r.powerW ? fmt(r.powerW, 1) + ' W' : '—'}</b> | 内存: ${r.memPeakGB ? fmt(r.memPeakGB, 2) + ' GB' : '—'}`;
      svg += `<circle cx="${cx}" cy="${cy}" r="${rad}" fill="${c}" fill-opacity="0.74" stroke="var(--chart-bg)" stroke-width="1.6" data-tip="${esc(tip)}" style="cursor:pointer" />`;

      if (labelIds.has(r.id)) {
        const lbl = r.hwId === 'thor_t4000'
          ? (r.quant.includes('NVFP4') ? 'Thor NVFP4' : 'Thor FP8')
          : (r.hwId === 'rtx_3090' ? '3090 TRT' : 'Orin INT8');
        let ly = cy + rad + 13;
        if (ly > m.t + ph - 6) ly = cy - rad - 5;
        // Avoid vertical collision with already placed labels
        for (let k = 0; k < 4; k++) {
          if (placedLabels.some(pl => Math.abs(pl.x - cx) < 62 && Math.abs(pl.y - ly) < 13)) {
            ly += 14;
          }
        }
        ly = Math.min(m.t + ph - 5, Math.max(m.t + 12, ly));
        const anchor = cx > m.l + pw - 42 ? 'end' : (cx < m.l + 42 ? 'start' : 'middle');
        placedLabels.push({ x: cx, y: ly });
        svg += `<text x="${cx}" y="${ly}" text-anchor="${anchor}" font-size="9.5" font-weight="700" fill="${c}">${esc(lbl)}</text>`;
      }
    });

    svg += `<text x="${m.l + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="11" font-weight="600" fill="var(--chart-text)">端到端推理帧率 (FPS，越高越快)</text>`;
    svg += `<text x="14" y="${m.t + ph / 2}" text-anchor="middle" font-size="11" font-weight="600" fill="var(--chart-text)" transform="rotate(-90 14 ${m.t + ph / 2})">动作余弦相似度 (Cosine)</text>`;
    svg += `</svg>`;

    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     3. Dual Bar Chart: Latency (ms) & Steady Power (W)
     ------------------------------------------------------------------------ */
  function renderLatencyPowerChart(container, runs, targetFps) {
    const valid = (runs || []).filter(r => typeof r.totalMs === 'number' && r.totalMs > 0 && r.tag !== 'bug');
    if (!valid.length) return emptyState(container, '暂无延迟实测数据');

    const rows = pickBalancedRuns(valid, valid.length <= 18 ? 18 : 14);
    const rowH = 27;
    const W = 616;
    const m = { t: 26, r: 44, b: valid.length > rows.length ? 28 : 20, l: 224 };
    const H = m.t + m.b + rows.length * rowH;
    const latW = 190;
    const pwrX = m.l + latW + 58;
    const pwrW = W - pwrX - m.r;

    const maxMs = Math.max(...rows.map(r => r.totalMs), 1000 / targetFps) * 1.06;
    const maxPwr = Math.max(70, ...rows.map(r => r.powerW || 0)) * 1.12;
    const redMs = 1000 / targetFps;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Latency and Power Comparison">`;
    svg += `<text x="${m.l}" y="15" font-size="10.5" font-weight="700" fill="var(--chart-muted)">端到端总延迟 (ms，越短越快)</text>`;
    svg += `<text x="${pwrX}" y="15" font-size="10.5" font-weight="700" fill="var(--chart-muted)">稳态功耗 (W)</text>`;

    // Redline strictly inside Latency panel
    const rx = m.l + Math.min(1, redMs / maxMs) * latW;
    svg += `<line x1="${rx}" y1="${m.t - 4}" x2="${rx}" y2="${H - m.b}" stroke="var(--color-pass)" stroke-width="1.3" stroke-dasharray="4,3" />`;

    rows.forEach((r, i) => {
      const y = m.t + i * rowH;
      const c = hwColor(r.hwId);
      const lbl = shortRunLabel(r, 31);
      const bwLat = Math.max(3, (r.totalMs / maxMs) * latW);
      const tip = `<b>${esc(r.platformLabel)}</b><br/>${esc(r.scheme)}<br/>总延迟: <b>${fmt(r.totalMs, 2)} ms</b> (${fmt(r.fps, 2)} FPS)<br/>模型延迟: ${fmt(r.modelMs, 2)} ms<br/>功耗: <b>${r.powerW ? fmt(r.powerW, 1) + ' W' : '—'}</b> | 温度: ${r.tempC ? fmt(r.tempC, 1) + ' °C' : '—'}`;

      if (i % 2 === 1) svg += `<rect x="0" y="${y}" width="${W}" height="${rowH}" fill="var(--chart-surface)" opacity="0.65" />`;
      svg += `<text x="${m.l - 8}" y="${y + 17}" text-anchor="end" font-size="10" fill="var(--chart-text)">${esc(lbl)}</text>`;
      svg += `<rect x="${m.l}" y="${y + 5}" width="${bwLat}" height="15" rx="3" fill="${c}" opacity="0.86" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<text x="${m.l + bwLat + 5}" y="${y + 16.5}" font-size="9.5" font-weight="600" fill="var(--chart-text)" class="mono">${r.totalMs >= 1000 ? Math.round(r.totalMs) : fmt(r.totalMs, 1)}ms</text>`;

      if (r.powerW) {
        const bwPwr = Math.max(3, (r.powerW / maxPwr) * pwrW);
        svg += `<rect x="${pwrX}" y="${y + 5}" width="${bwPwr}" height="15" rx="3" fill="var(--chart-c4)" opacity="0.82" data-tip="${esc(tip)}" style="cursor:pointer" />`;
        svg += `<text x="${pwrX + bwPwr + 5}" y="${y + 16.5}" font-size="9.5" fill="var(--chart-muted)" class="mono">${fmt(r.powerW, 0)}W</text>`;
      } else {
        svg += `<text x="${pwrX + 2}" y="${y + 16.5}" font-size="9.5" fill="var(--chart-muted)">—</text>`;
      }
    });

    if (valid.length > rows.length) {
      svg += `<text x="${W - 8}" y="${H - 7}" text-anchor="end" font-size="9.2" fill="var(--chart-muted)">已按芯片均衡抽取代表方案 (${rows.length} / ${valid.length} 条)，全部记录见「实测总表」</text>`;
    }

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     4. Stacked Multi-Stage Timing Breakdown Chart
     ------------------------------------------------------------------------ */
  function renderStageBreakdownChart(container, runs) {
    const list = (runs || []).filter(r => r.stages);
    if (!list.length) return emptyState(container, '当前筛选条件下暂无分阶段拆解记录');

    const rowH = 32;
    const W = 800;
    const m = { t: 32, r: 122, b: 22, l: 232 };
    const H = m.t + m.b + list.length * rowH;
    const pw = W - m.l - m.r;

    const maxSum = Math.max(...list.map(r => (r.stages.cpu || 0) + r.stages.vision + r.stages.vlm + r.stages.expert)) * 1.04;

    const isFluxList = list.length > 0 && list.every(r => r.modelId === 'flux3_action');
    const segs = isFluxList ? [
      { key: 'cpu',    label: 'CPU 预处理',     color: '#94a3b8' },
      { key: 'vision', label: 'Video VAE',      color: '#0891b2' },
      { key: 'vlm',    label: 'Qwen3-VL CoT',   color: '#2563eb' },
      { key: 'expert', label: 'FLUX.3 DiT 去噪', color: '#dc2626' }
    ] : [
      { key: 'cpu',    label: 'CPU 前后处理', color: '#94a3b8' },
      { key: 'vision', label: '视觉 ViT',     color: '#0891b2' },
      { key: 'vlm',    label: 'VLM 预填充',   color: '#2563eb' },
      { key: 'expert', label: '10步动作专家', color: '#dc2626' }
    ];

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Stage Breakdown">`;
    let lx = m.l;
    segs.forEach(s => {
      svg += `<rect x="${lx}" y="8" width="11" height="11" rx="2" fill="${s.color}" />`;
      svg += `<text x="${lx + 15}" y="17" font-size="10.5" font-weight="600" fill="var(--chart-text)">${s.label}</text>`;
      lx += 110;
    });

    list.forEach((r, i) => {
      const y = m.t + i * rowH;
      const st = r.stages;
      const total = (st.cpu || 0) + st.vision + st.vlm + st.expert;
      if (i % 2 === 1) svg += `<rect x="0" y="${y}" width="${W}" height="${rowH}" fill="var(--chart-surface)" opacity="0.65" />`;

      const lbl = shortRunLabel(r, 31);
      svg += `<text x="${m.l - 10}" y="${y + 20}" text-anchor="end" font-size="10.2" fill="var(--chart-text)">${esc(lbl)}</text>`;

      let curX = m.l;
      segs.forEach(s => {
        const v = st[s.key] || 0;
        if (v <= 0) return;
        const w = (v / maxSum) * pw;
        const pct = total > 0 ? (v / total) * 100 : 0;
        const tip = `<b>${esc(r.platformLabel)} · ${esc(r.scheme)}</b><br/>阶段: <b>${s.label}</b><br/>耗时: <b>${fmt(v, 2)} ms</b> (${fmt(pct, 1)}%)<br/>四段合计: ${fmt(total, 2)} ms${r.cudaGraph && r.modelMs ? `<br/>CUDA Graph 实测纯模型: <b>${fmt(r.modelMs, 2)} ms</b>` : ''}`;
        svg += `<rect x="${curX}" y="${y + 6}" width="${Math.max(1.5, w)}" height="20" fill="${s.color}" opacity="0.88" data-tip="${esc(tip)}" style="cursor:pointer" />`;
        if (w >= 38) {
          svg += `<text x="${curX + w / 2}" y="${y + 19.5}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff" class="mono">${fmt(pct, 0)}%</text>`;
        }
        curX += w;
      });

      const rightText = r.cudaGraph && r.modelMs && Math.abs(r.modelMs - (st.nonGraphSum || total)) > 3
        ? `${fmt(total, 1)} (G:${fmt(r.modelMs, 1)})`
        : `${fmt(total, 1)} ms`;
      svg += `<text x="${curX + 6}" y="${y + 20}" font-size="9.8" font-weight="600" fill="var(--chart-text)" class="mono">${rightText}</text>`;
    });

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     5. LingBot Action Expert 6-Item Internal Breakdown
     ------------------------------------------------------------------------ */
  function renderLingbotInternalChart(container, items) {
    if (!items || !items.length) return emptyState(container, '暂无动作专家内部剖析数据');
    const rowH = 38;
    const W = 600;
    const m = { t: 28, r: 74, b: 14, l: 224 };
    const H = m.t + m.b + items.length * rowH;
    const pw = W - m.l - m.r;
    const maxV = Math.max(...items.map(x => Math.max(x.eagerMs, x.graphMs, x.optMs))) * 1.08;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="LingBot Expert Internal Profile">`;
    svg += `<rect x="${m.l}" y="6" width="10" height="10" rx="2" fill="#94a3b8" /><text x="${m.l + 14}" y="15" font-size="10" fill="var(--chart-text)">Eager (528ms)</text>`;
    svg += `<rect x="${m.l + 108}" y="6" width="10" height="10" rx="2" fill="#2563eb" /><text x="${m.l + 122}" y="15" font-size="10" fill="var(--chart-text)">Graph (300ms)</text>`;
    svg += `<rect x="${m.l + 216}" y="6" width="10" height="10" rx="2" fill="#059669" /><text x="${m.l + 230}" y="15" font-size="10" fill="var(--chart-text)">FP8 MoE (267ms)</text>`;

    items.forEach((it, i) => {
      const y = m.t + i * rowH;
      const tip = `<b>${esc(it.name)}</b><br/>BF16 Eager: ${fmt(it.eagerMs, 2)} ms<br/>BF16 Graph: ${fmt(it.graphMs, 2)} ms<br/>FP8 MoE 后: <b>${fmt(it.optMs, 2)} ms</b><br/>结论: ${esc(it.note)}`;
      svg += `<text x="${m.l - 10}" y="${y + 20}" text-anchor="end" font-size="10" font-weight="600" fill="var(--chart-text)">${esc(it.name)}</text>`;

      const w1 = (it.eagerMs / maxV) * pw;
      const w2 = (it.graphMs / maxV) * pw;
      const w3 = (it.optMs / maxV) * pw;

      svg += `<rect x="${m.l}" y="${y + 4}" width="${Math.max(1, w1)}" height="8" rx="2" fill="#94a3b8" opacity="0.75" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<rect x="${m.l}" y="${y + 13}" width="${Math.max(1, w2)}" height="8" rx="2" fill="#2563eb" opacity="0.85" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<rect x="${m.l}" y="${y + 22}" width="${Math.max(1, w3)}" height="8" rx="2" fill="#059669" opacity="0.95" data-tip="${esc(tip)}" style="cursor:pointer" />`;

      const labelVal = it.optMs === 0 ? '0ms (消除)' : `${fmt(it.optMs, 1)}ms`;
      svg += `<text x="${m.l + Math.max(w1, w2, w3) + 6}" y="${y + 22}" font-size="9.5" font-weight="700" fill="${it.optMs === 0 ? 'var(--color-pass)' : 'var(--chart-text)'}" class="mono">${labelVal}</text>`;
    });

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     6. Optimization Roadmap Waterfall (LingBot Thor 354ms -> 117ms)
     ------------------------------------------------------------------------ */
  function renderRoadmapChart(container, roadmap, targetFps) {
    if (!roadmap || !roadmap.length) return emptyState(container, '暂无路线图数据');
    const W = 580, H = 275;
    const m = { t: 42, r: 24, b: 56, l: 48 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    const maxMs = Math.max(...roadmap.map(x => x.remainMs)) * 1.18;
    const sy = v => m.t + ph - (v / maxMs) * ph;
    const barW = Math.min(58, (pw / roadmap.length) * 0.54);
    const redMs = 1000 / targetFps;

    const shortSubs = roadmap.map(r => r.label.length > 13 ? r.label.slice(0, 12) + '…' : r.label);

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Optimization Roadmap">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    if (redMs <= maxMs) {
      const ry = sy(redMs);
      svg += `<line x1="${m.l}" y1="${ry}" x2="${m.l + pw}" y2="${ry}" stroke="var(--color-pass)" stroke-width="1.5" stroke-dasharray="5,3" />`;
      svg += `<rect x="${m.l + pw - 118}" y="${ry - 17}" width="116" height="15" rx="3" fill="var(--chart-bg)" opacity="0.92" />`;
      svg += `<text x="${m.l + pw - 4}" y="${ry - 6}" text-anchor="end" font-size="9.5" font-weight="700" fill="var(--color-pass)">红线 ${fmt(redMs, 0)}ms (${targetFps} FPS)</text>`;
    }

    roadmap.forEach((r, i) => {
      const cx = m.l + (pw / roadmap.length) * (i + 0.5);
      const x = cx - barW / 2;
      const y = sy(r.remainMs);
      const h = m.t + ph - y;
      const color = r.remainMs <= redMs ? '#059669' : (i === 0 ? '#64748b' : '#2563eb');
      const tip = `<b>${esc(r.step)}: ${esc(r.label)}</b><br/>预计节省: <b>${r.saveMs > 0 ? '-' + r.saveMs + ' ms' : '基线'}</b><br/>叠加后延迟: <b>${fmt(r.remainMs, 1)} ms (${fmt(r.fps, 2)} FPS)</b><br/>说明: ${esc(r.detail)}`;

      svg += `<rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="4" fill="${color}" opacity="0.88" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<text x="${cx}" y="${y - 17}" text-anchor="middle" font-size="10.2" font-weight="700" fill="${color}" class="mono">${fmt(r.remainMs, 0)}ms</text>`;
      svg += `<text x="${cx}" y="${y - 5}" text-anchor="middle" font-size="9.2" fill="var(--chart-muted)" class="mono">${fmt(r.fps, 1)} FPS</text>`;
      svg += `<text x="${cx}" y="${m.t + ph + 17}" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--chart-text)">${esc(r.step)}</text>`;
      svg += `<text x="${cx}" y="${m.t + ph + 33}" text-anchor="middle" font-size="9.2" fill="var(--chart-muted)">${esc(shortSubs[i] || r.label.slice(0, 10))}</text>`;
    });

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     7. TRT #5012 NVFP4 Bug Recovery Chart
     ------------------------------------------------------------------------ */
  function renderBug5012Chart(container, steps) {
    if (!steps || !steps.length) return emptyState(container, '暂无 #5012 排查数据');
    const rowH = 40;
    const W = 600;
    const m = { t: 22, r: 132, b: 18, l: 162 };
    const H = m.t + m.b + steps.length * rowH;
    const pw = W - m.l - m.r;
    const sx = v => m.l + ((Math.max(-0.7, Math.min(1.0, v)) + 0.7) / 1.7) * pw;
    const zeroX = sx(0);

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="TRT 5012 Recovery">`;
    svg += `<line x1="${zeroX}" y1="${m.t - 6}" x2="${zeroX}" y2="${H - m.b}" stroke="var(--chart-axis)" stroke-width="1" stroke-dasharray="3,3" />`;
    svg += `<text x="${zeroX}" y="12" text-anchor="middle" font-size="9.5" fill="var(--chart-muted)">Cos = 0</text>`;
    svg += `<text x="${sx(1.0)}" y="12" text-anchor="end" font-size="9.5" font-weight="700" fill="var(--color-pass)">Cos = 1.000</text>`;

    const toneColor = { fail: '#dc2626', warn: '#d97706', info: '#2563eb', pass: '#059669' };
    steps.forEach((s, i) => {
      const y = m.t + i * rowH;
      const c = toneColor[s.status] || '#64748b';
      const x1 = Math.min(zeroX, sx(s.cosine));
      const x2 = Math.max(zeroX, sx(s.cosine));
      const tip = `<b>${esc(s.label)}</b><br/>余弦相似度: <b>${s.cosine.toFixed(5)}</b><br/>总延迟: ${s.totalMs ? fmt(s.totalMs, 2) + ' ms' : '诊断模拟'}<br/>${esc(s.note)}`;
      svg += `<text x="${m.l - 8}" y="${y + 18}" text-anchor="end" font-size="10.2" font-weight="600" fill="var(--chart-text)">${esc(s.label)}</text>`;
      svg += `<rect x="${x1}" y="${y + 6}" width="${Math.max(4, x2 - x1)}" height="17" rx="3" fill="${c}" opacity="0.88" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<text x="${x2 + 6}" y="${y + 18}" font-size="9.8" font-weight="700" fill="${c}" class="mono">${s.cosine.toFixed(4)}${s.totalMs ? ' · ' + fmt(s.totalMs, 1) + 'ms' : ''}</text>`;
      svg += `<text x="${m.l}" y="${y + 34}" font-size="9" fill="var(--chart-muted)">${esc(s.note)}</text>`;
    });

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     8. Memory / Unified RAM Footprint vs Capacity Chart
     ------------------------------------------------------------------------ */
  function renderMemoryResourceChart(container, runs, hardwareList) {
    const valid = (runs || []).filter(r => typeof r.memPeakGB === 'number' && r.memPeakGB > 0 && r.tag !== 'bug');
    if (!valid.length) return emptyState(container, '暂无显存 / 统一内存实测记录');

    const rows = pickBalancedRuns(valid, valid.length <= 18 ? 18 : 14);
    const rowH = 28;
    const W = 600;
    const m = { t: 24, r: 108, b: 18, l: 215 };
    const H = m.t + m.b + rows.length * rowH;
    const pw = W - m.l - m.r;
    const hwMap = Object.fromEntries((hardwareList || []).map(h => [h.id, h]));

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Memory Usage vs Capacity">`;
    svg += `<text x="${m.l}" y="14" font-size="10.5" font-weight="700" fill="var(--chart-muted)">实测核心显存 / 内存占可用容量比例 (%)</text>`;

    rows.forEach((r, i) => {
      const y = m.t + i * rowH;
      const hw = hwMap[r.hwId];
      const cap = hw ? hw.usableMemGB : 64;
      const pct = Math.min(100, (r.memPeakGB / cap) * 100);
      const fill = pct >= 85 ? '#dc2626' : (pct >= 60 ? '#d97706' : hwColor(r.hwId));
      const offLine = r.rssOfflineGB != null ? `<br/>离线部署 RSS: <b>${fmt(r.rssOfflineGB, 2)} GB</b>` : '';
      const tip = `<b>${esc(r.platformLabel)} · ${esc(r.scheme)}</b><br/>核心显存 / 内存: <b>${fmt(r.memPeakGB, 2)} GB</b> / 可用 ${fmt(cap, 1)} GB (${fmt(pct, 1)}%)${offLine}<br/>权重体积: ${r.sizeGB ? fmt(r.sizeGB, 2) + ' GB' : '—'}<br/>明细: ${esc(r.memNote || '—')}`;

      if (i % 2 === 1) svg += `<rect x="0" y="${y}" width="${W}" height="${rowH}" fill="var(--chart-surface)" opacity="0.65" />`;
      const lbl = shortRunLabel(r, 27);
      svg += `<text x="${m.l - 8}" y="${y + 18}" text-anchor="end" font-size="10" fill="var(--chart-text)">${esc(lbl)}</text>`;
      svg += `<rect x="${m.l}" y="${y + 6}" width="${pw}" height="15" rx="3" fill="var(--bg-inset)" />`;
      svg += `<rect x="${m.l}" y="${y + 6}" width="${Math.max(4, (pct / 100) * pw)}" height="15" rx="3" fill="${fill}" opacity="0.86" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<text x="${m.l + pw + 6}" y="${y + 17}" font-size="9.5" font-weight="600" fill="${pct >= 85 ? '#dc2626' : 'var(--chart-text)'}" class="mono">${fmt(r.memPeakGB, 1)}/${fmt(cap, 0)}G (${fmt(pct, 0)}%)</text>`;
    });

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     9. CPU Equivalent Cores & GPU Utilization Dual Chart
     ------------------------------------------------------------------------ */
  function renderCpuResourceChart(container, runs, hardwareList) {
    const valid = (runs || []).filter(r => (typeof r.cpuCoresUsed === 'number' || typeof r.gpuUtil === 'number') && r.tag !== 'bug');
    if (!valid.length) return emptyState(container, '暂无 CPU 核数 / GPU 利用率实测记录');

    const rows = pickBalancedRuns(valid, valid.length <= 18 ? 18 : 14);
    const rowH = 28;
    const W = 600;
    const m = { t: 24, r: 20, b: 18, l: 215 };
    const H = m.t + m.b + rows.length * rowH;
    const pw = W - m.l - m.r;
    const cpuW = pw * 0.48;
    const gpuX = m.l + cpuW + 24;
    const gpuW = pw * 0.52 - 24;

    const hwMap = Object.fromEntries((hardwareList || []).map(h => [h.id, h]));
    const maxCores = Math.max(2.0, ...rows.map(r => r.cpuCoresUsed || 0)) * 1.1;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="CPU Cores and GPU Utilization">`;
    svg += `<text x="${m.l}" y="14" font-size="10.5" font-weight="700" fill="var(--chart-muted)">CPU 等效占核 (越低越省核)</text>`;
    svg += `<text x="${gpuX}" y="14" font-size="10.5" font-weight="700" fill="var(--chart-muted)">GPU 利用率 (%)</text>`;

    rows.forEach((r, i) => {
      const y = m.t + i * rowH;
      const hw = hwMap[r.hwId];
      const totalC = hw ? hw.cpuCores : 12;
      const lbl = shortRunLabel(r, 27);
      if (i % 2 === 1) svg += `<rect x="0" y="${y}" width="${W}" height="${rowH}" fill="var(--chart-surface)" opacity="0.65" />`;
      svg += `<text x="${m.l - 8}" y="${y + 18}" text-anchor="end" font-size="10" fill="var(--chart-text)">${esc(lbl)}</text>`;

      const tip = `<b>${esc(r.platformLabel)} · ${esc(r.scheme)}</b><br/>CPU 占用: <b>${r.cpuCoresUsed != null ? fmt(r.cpuCoresUsed, 2) + ' / ' + totalC + ' 核' : '—'}</b> (${r.cpuUtilPct != null ? fmt(r.cpuUtilPct, 1) + '%' : '—'})<br/>CPU 说明: ${esc(r.cpuNote || '—')}<br/>GPU 均值利用率: <b>${r.gpuUtil != null ? fmt(r.gpuUtil, 1) + '%' : '—'}</b>${r.gpuUtilPeak ? ` (峰 ${r.gpuUtilPeak}%)` : ''}<br/>CUDA Graph: ${r.cudaGraph ? '开启' : '未开'}`;

      if (typeof r.cpuCoresUsed === 'number') {
        const cw = Math.max(3, (r.cpuCoresUsed / maxCores) * (cpuW - 48));
        const cCol = r.cpuCoresUsed <= 0.25 ? '#059669' : (r.cpuCoresUsed <= 1.15 ? '#2563eb' : '#d97706');
        svg += `<rect x="${m.l}" y="${y + 6}" width="${cw}" height="15" rx="3" fill="${cCol}" opacity="0.86" data-tip="${esc(tip)}" style="cursor:pointer" />`;
        svg += `<text x="${m.l + cw + 4}" y="${y + 17}" font-size="9.5" font-weight="600" fill="${cCol}" class="mono">${fmt(r.cpuCoresUsed, 2)}核</text>`;
      } else {
        svg += `<text x="${m.l + 4}" y="${y + 17}" font-size="9.5" fill="var(--chart-muted)">${esc((r.cpuNote || '—').slice(0, 14))}</text>`;
      }

      if (typeof r.gpuUtil === 'number') {
        const gw = Math.max(3, (r.gpuUtil / 100) * (gpuW - 40));
        const gCol = r.gpuUtil >= 85 ? '#059669' : (r.gpuUtil >= 55 ? '#0891b2' : '#dc2626');
        svg += `<rect x="${gpuX}" y="${y + 6}" width="${gpuW - 40}" height="15" rx="3" fill="var(--bg-inset)" />`;
        svg += `<rect x="${gpuX}" y="${y + 6}" width="${gw}" height="15" rx="3" fill="${gCol}" opacity="0.86" data-tip="${esc(tip)}" style="cursor:pointer" />`;
        svg += `<text x="${gpuX + gpuW - 35}" y="${y + 17}" font-size="9.5" font-weight="600" fill="var(--chart-text)" class="mono">${fmt(r.gpuUtil, 1)}%</text>`;
      }
    });

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     10. Energy Efficiency Chart (FPS per Watt)
     ------------------------------------------------------------------------ */
  function renderEfficiencyChart(container, runs) {
    const allEff = (runs || [])
      .filter(r => typeof r.fps === 'number' && typeof r.powerW === 'number' && r.powerW > 0 && r.tag !== 'bug');
    const nonOpt = allEff.filter(r => r.tag !== 'opt_step');
    const pool = nonOpt.length >= 6 ? nonOpt : allEff;
    const valid = pool
      .map(r => ({ ...r, eff: r.fps / r.powerW }))
      .sort((a, b) => b.eff - a.eff)
      .slice(0, 10);

    if (!valid.length) return emptyState(container, '暂无功耗与能效实测数据');

    const rowH = 28;
    const W = 620;
    const m = { t: 24, r: 122, b: 16, l: 222 };
    const H = m.t + m.b + valid.length * rowH;
    const pw = W - m.l - m.r;
    const maxEff = Math.max(...valid.map(r => r.eff)) * 1.08;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Energy Efficiency FPS per Watt">`;
    svg += `<text x="${m.l}" y="14" font-size="10.5" font-weight="700" fill="var(--chart-muted)">能效比 (FPS / Watt，越高越省电)</text>`;

    valid.forEach((r, i) => {
      const y = m.t + i * rowH;
      const c = hwColor(r.hwId);
      const bw = Math.max(3, (r.eff / maxEff) * pw);
      const lbl = shortRunLabel(r, 28);
      const tip = `<b>${esc(r.platformLabel)} · ${esc(r.scheme)}</b><br/>能效比: <b>${r.eff.toFixed(4)} FPS/W</b><br/>帧率: ${fmt(r.fps, 2)} FPS | 稳态功耗: ${fmt(r.powerW, 1)} W<br/>单帧能耗: <b>${fmt(r.powerW / r.fps, 2)} J/帧</b>`;
      if (i % 2 === 1) svg += `<rect x="0" y="${y}" width="${W}" height="${rowH}" fill="var(--chart-surface)" opacity="0.65" />`;
      svg += `<text x="${m.l - 8}" y="${y + 18}" text-anchor="end" font-size="10" fill="var(--chart-text)">${esc(lbl)}</text>`;
      svg += `<rect x="${m.l}" y="${y + 6}" width="${bw}" height="15" rx="3" fill="${c}" opacity="0.88" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<text x="${m.l + bw + 6}" y="${y + 17}" font-size="9.5" font-weight="700" fill="var(--chart-text)" class="mono">${r.eff.toFixed(3)} FPS/W (${fmt(r.powerW, 0)}W)</text>`;
    });

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     11. Horizon Step-by-Step GT Error Curve
     ------------------------------------------------------------------------ */
  function renderHorizonCurveChart(container, steps, series) {
    if (!steps || !series || !series.length) return emptyState(container, '当前模型暂无多步 GT 误差曲线');
    const W = 590, H = 265;
    const m = { t: 20, r: 162, b: 38, l: 48 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    const maxY = Math.max(...series.flatMap(s => s.values)) * 1.12;
    const sx = i => m.l + (i / Math.max(1, steps.length - 1)) * pw;
    const sy = v => m.t + ph - (v / maxY) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Horizon GT Error Curve">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    for (let i = 0; i <= 4; i++) {
      const v = (maxY * i) / 4;
      const y = sy(v);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="var(--chart-grid)" stroke-width="0.8" />`;
      svg += `<text x="${m.l - 7}" y="${y + 3.5}" text-anchor="end" font-size="10" fill="var(--chart-muted)" class="mono">${v.toFixed(1)}°</text>`;
    }

    steps.forEach((st, i) => {
      const x = sx(i);
      svg += `<line x1="${x}" y1="${m.t}" x2="${x}" y2="${m.t + ph}" stroke="var(--chart-grid)" stroke-width="0.6" stroke-dasharray="2,3" />`;
      svg += `<text x="${x}" y="${m.t + ph + 18}" text-anchor="middle" font-size="10" fill="var(--chart-text)">${esc(st)}</text>`;
    });

    series.forEach((s, idx) => {
      const pts = s.values.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
      svg += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="${s.dashed ? 1.8 : 2.4}" stroke-dasharray="${s.dashed ? '5,4' : ''}" />`;
      s.values.forEach((v, i) => {
        const tip = `<b>${esc(s.name)}</b><br/>跨度: ${esc(steps[i])}<br/>双臂关节 GT MAE: <b>${v.toFixed(2)}°</b>`;
        svg += `<circle cx="${sx(i)}" cy="${sy(v)}" r="4" fill="${s.color}" stroke="var(--chart-bg)" stroke-width="1.3" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      });
      const ly = m.t + 16 + idx * 22;
      svg += `<line x1="${m.l + pw + 12}" y1="${ly - 3}" x2="${m.l + pw + 26}" y2="${ly - 3}" stroke="${s.color}" stroke-width="2.4" stroke-dasharray="${s.dashed ? '4,3' : ''}" />`;
      svg += `<text x="${m.l + pw + 31}" y="${ly}" font-size="10" fill="var(--chart-text)">${esc(s.name)}</text>`;
    });

    svg += `<text x="14" y="${m.t + ph / 2}" text-anchor="middle" font-size="10.5" font-weight="600" fill="var(--chart-text)" transform="rotate(-90 14 ${m.t + ph / 2})">GT 关节 MAE (°)</text>`;
    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     12. Subtask Grouped Bar Chart
     ------------------------------------------------------------------------ */
  function renderSubtaskChart(container, subtasks, modelId) {
    if (!subtasks || !subtasks.length) return emptyState(container, '当前模型暂无子任务 GT 拆解');
    const W = 760, H = 270;
    const m = { t: 30, r: 20, b: 48, l: 46 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    const keys = modelId === 'pi05_bimanual'
      ? [
          { k: 'stay', label: '原地不动', color: '#94a3b8' },
          { k: 'ref',  label: 'JAX 原版', color: '#7c3aed' },
          { k: 'fp8',  label: 'Thor FP8', color: '#2563eb' },
          { k: 'nvfp4',label: 'Thor NVFP4', color: '#0891b2' },
          { k: 'int8', label: 'Thor INT8', color: '#059669' },
          { k: 'orin', label: 'Orin INT8', color: '#d97706' }
        ]
      : [
          { k: 'stay', label: '原地不动', color: '#94a3b8' },
          { k: 'ref',  label: 'A800 BF16', color: '#7c3aed' },
          { k: 'rtx',  label: '3090 INT8+MoE', color: '#2563eb' },
          { k: 'fp8',  label: 'Thor FP8+MoE', color: '#059669' },
          { k: 'nvfp4',label: 'Thor NVFP4+MoE', color: '#0891b2' }
        ];

    const maxV = Math.max(...subtasks.flatMap(t => keys.map(c => t[c.k] || 0))) * 1.12;
    const sy = v => m.t + ph - (v / maxV) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Subtask GT Error">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    let lx = m.l;
    keys.forEach(c => {
      svg += `<rect x="${lx}" y="8" width="10" height="10" rx="2" fill="${c.color}" />`;
      svg += `<text x="${lx + 14}" y="17" font-size="10" fill="var(--chart-text)">${c.label}</text>`;
      lx += 112;
    });

    for (let i = 0; i <= 4; i++) {
      const v = (maxV * i) / 4;
      const y = sy(v);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="var(--chart-grid)" stroke-width="0.8" />`;
      svg += `<text x="${m.l - 6}" y="${y + 3.5}" text-anchor="end" font-size="10" fill="var(--chart-muted)" class="mono">${v.toFixed(1)}°</text>`;
    }

    const groupW = pw / subtasks.length;
    const innerW = groupW * 0.78;
    const barW = innerW / keys.length;

    subtasks.forEach((st, i) => {
      const gx = m.l + i * groupW + (groupW - innerW) / 2;
      keys.forEach((c, j) => {
        const v = st[c.k] || 0;
        const x = gx + j * barW;
        const y = sy(v);
        const h = m.t + ph - y;
        const tip = `<b>${esc(st.id)} · ${esc(st.name)}</b><br/>方案: ${esc(c.label)}<br/>全50步 GT 双臂 MAE: <b>${v.toFixed(2)}°</b>`;
        svg += `<rect x="${x + 0.6}" y="${y}" width="${Math.max(2, barW - 1.2)}" height="${h}" rx="2" fill="${c.color}" opacity="0.88" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      });
      svg += `<text x="${m.l + (i + 0.5) * groupW}" y="${m.t + ph + 15}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--chart-text)">${esc(st.id)}</text>`;
      svg += `<text x="${m.l + (i + 0.5) * groupW}" y="${m.t + ph + 29}" text-anchor="middle" font-size="9.2" fill="var(--chart-muted)">${esc(st.name)}</text>`;
    });

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     13. 14-DoF Joint Error Chart (pi05_bimanual)
     ------------------------------------------------------------------------ */
  function renderJoints14Chart(container, joints) {
    if (!joints || !joints.length) return emptyState(container, '暂无 14 关节明细');
    const W = 760, H = 220;
    const m = { t: 28, r: 20, b: 40, l: 44 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    const maxV = Math.max(...joints.map(j => j.step50)) * 1.18;
    const sy = v => m.t + ph - (v / maxV) * ph;
    const gw = pw / joints.length;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="14-DoF Joint Errors">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;
    svg += `<rect x="${m.l}" y="8" width="10" height="10" rx="2" fill="#2563eb" /><text x="${m.l + 14}" y="17" font-size="10" fill="var(--chart-text)">全 50 步 MAE (° / mm)</text>`;
    svg += `<rect x="${m.l + 155}" y="8" width="10" height="10" rx="2" fill="#059669" /><text x="${m.l + 169}" y="17" font-size="10" fill="var(--chart-text)">前 10 步 MAE</text>`;

    for (let i = 0; i <= 3; i++) {
      const v = (maxV * i) / 3;
      const y = sy(v);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="var(--chart-grid)" stroke-width="0.8" />`;
      svg += `<text x="${m.l - 6}" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="var(--chart-muted)" class="mono">${v.toFixed(1)}</text>`;
    }

    joints.forEach((j, i) => {
      const cx = m.l + (i + 0.5) * gw;
      const bw = Math.min(20, gw * 0.42);
      const isGrip = j.unit === 'mm';
      const tip = `<b>${esc(j.label)} (${j.id})</b><br/>第 1 步 MAE: ${j.step1}${j.unit}<br/>前 10 步 MAE: <b>${j.step10}${j.unit}</b><br/>全 50 步 MAE: <b>${j.step50}${j.unit}</b><br/>全 50 步 P95: ${j.p95}${j.unit}`;

      svg += `<rect x="${cx - bw}" y="${sy(j.step50)}" width="${bw - 1}" height="${m.t + ph - sy(j.step50)}" rx="2" fill="${isGrip ? '#d97706' : '#2563eb'}" opacity="0.86" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<rect x="${cx + 1}" y="${sy(j.step10)}" width="${bw - 1}" height="${m.t + ph - sy(j.step10)}" rx="2" fill="#059669" opacity="0.86" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<text x="${cx}" y="${m.t + ph + 15}" text-anchor="middle" font-size="9.5" font-weight="600" fill="${isGrip ? '#d97706' : 'var(--chart-text)'}" class="mono">${j.id}</text>`;
      svg += `<text x="${cx}" y="${m.t + ph + 28}" text-anchor="middle" font-size="8.5" fill="var(--chart-muted)">${j.unit}</text>`;
    });

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     14. Cost-model parity plot (predicted vs measured, log-log, LOO)
     ------------------------------------------------------------------------ */
  function renderParityChart(container, rows) {
    if (!rows || !rows.length) return emptyState(container, '暂无可验证的实测记录');
    const W = 600, H = 440;
    const m = { t: 24, r: 24, b: 52, l: 64 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const vals = rows.reduce((a, r) => a.concat([r.meas, r.pred]), []).filter(v => v > 0);
    const lo = Math.pow(10, Math.floor(Math.log10(Math.min.apply(null, vals) * 0.8) * 2) / 2);
    const hi = Math.pow(10, Math.ceil(Math.log10(Math.max.apply(null, vals) * 1.2) * 2) / 2);
    const L = v => (Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo));
    const sx = v => m.l + L(v) * pw;
    const sy = v => m.t + ph - L(v) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Cost model parity plot">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    const ticks = [];
    for (let p = Math.floor(Math.log10(lo)); p <= Math.ceil(Math.log10(hi)); p++) {
      [1, 2, 5].forEach(k => { const v = k * Math.pow(10, p); if (v >= lo && v <= hi) ticks.push({ v, major: k === 1 }); });
    }
    ticks.forEach(t => {
      svg += `<line x1="${sx(t.v)}" y1="${m.t}" x2="${sx(t.v)}" y2="${m.t + ph}" stroke="var(--chart-grid)" stroke-width="${t.major ? 1 : 0.6}" opacity="${t.major ? 0.9 : 0.5}" />`;
      svg += `<line x1="${m.l}" y1="${sy(t.v)}" x2="${m.l + pw}" y2="${sy(t.v)}" stroke="var(--chart-grid)" stroke-width="${t.major ? 1 : 0.6}" opacity="${t.major ? 0.9 : 0.5}" />`;
      if (t.major || t.v === lo) {
        svg += `<text x="${sx(t.v)}" y="${m.t + ph + 16}" text-anchor="middle" font-size="10.5" fill="var(--chart-muted)" class="mono">${t.v}</text>`;
        svg += `<text x="${m.l - 7}" y="${sy(t.v) + 3.5}" text-anchor="end" font-size="10.5" fill="var(--chart-muted)" class="mono">${t.v}</text>`;
      }
    });

    // +/-30% band, +/-15% band, identity line
    const bandLine = (f, color, dash) => {
      // y = f * x  clipped to plot box
      const x0 = Math.max(lo, lo / f), x1 = Math.min(hi, hi / f);
      return `<line x1="${sx(x0)}" y1="${sy(x0 * f)}" x2="${sx(x1)}" y2="${sy(x1 * f)}" stroke="${color}" stroke-width="1.1" stroke-dasharray="${dash}" opacity="0.85" />`;
    };
    svg += bandLine(1.3, '#d97706', '3,3') + bandLine(1 / 1.3, '#d97706', '3,3');
    svg += bandLine(1.15, '#059669', '5,3') + bandLine(1 / 1.15, '#059669', '5,3');
    svg += `<line x1="${sx(lo)}" y1="${sy(lo)}" x2="${sx(hi)}" y2="${sy(hi)}" stroke="var(--chart-text)" stroke-width="1.4" opacity="0.8" />`;
    svg += `<text x="${m.l + pw - 6}" y="${m.t + ph - 10}" text-anchor="end" font-size="9.5" font-weight="700" fill="#059669">虚线 ±15% 带</text>`;
    svg += `<text x="${m.l + pw - 6}" y="${m.t + ph - 24}" text-anchor="end" font-size="9.5" font-weight="700" fill="#d97706">点线 ±30% 带</text>`;

    rows.forEach(r => {
      const cx = sx(r.meas), cy = sy(r.pred);
      const c = hwColor(r.run.hwId);
      const primary = r.level !== null && r.level <= 1;
      const tip = `<b>${esc(r.run.platformLabel)}</b><br/>${esc(r.run.scheme)}<br/>实测: <b>${fmt(r.meas, 1)} ms</b> · 预测: <b>${fmt(r.pred, 1)} ms</b><br/>误差: <b>${r.errPct >= 0 ? '+' : ''}${fmt(r.errPct, 1)}%</b><br/>标定: ${esc(r.levelLabel)}${r.n ? ' (n=' + r.n + ')' : ''}<br/>${r.inFit ? '留一法 (该记录不参与自身标定)' : '未参与标定 (hold-out)'}`;
      svg += primary
        ? `<circle cx="${cx}" cy="${cy}" r="5.5" fill="${c}" fill-opacity="0.82" stroke="var(--chart-bg)" stroke-width="1.4" data-tip="${esc(tip)}" style="cursor:pointer" />`
        : `<circle cx="${cx}" cy="${cy}" r="5.5" fill="var(--chart-bg)" stroke="${c}" stroke-width="2" data-tip="${esc(tip)}" style="cursor:pointer" />`;
    });

    svg += `<text x="${m.l + pw / 2}" y="${H - 24}" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--chart-text)">实测端到端延迟 (ms, log)</text>`;
    svg += `<text x="16" y="${m.t + ph / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--chart-text)" transform="rotate(-90 16 ${m.t + ph / 2})">Cost model 预测延迟 (ms, log)</text>`;
    svg += `<circle cx="${m.l + 8}" cy="${H - 8}" r="4.5" fill="var(--chart-muted)" /><text x="${m.l + 18}" y="${H - 4.5}" font-size="10" fill="var(--chart-text)">同模型标定 (留一法)</text>`;
    svg += `<circle cx="${m.l + 168}" cy="${H - 8}" r="4.5" fill="var(--chart-bg)" stroke="var(--chart-muted)" stroke-width="2" /><text x="${m.l + 178}" y="${H - 4.5}" font-size="10" fill="var(--chart-text)">跨模型外推 / 先验</text>`;
    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     15. Cost-model decomposition (ideal roofline vs efficiency loss vs CPU)
     ------------------------------------------------------------------------ */
  function renderCostStackChart(container, items, targetFps) {
    if (!items || !items.length) return emptyState(container, '暂无数据');
    const rowH = 46;
    const W = 780;
    const m = { t: 38, r: 150, b: 20, l: 190 };
    const H = m.t + m.b + items.length * rowH;
    const pw = W - m.l - m.r;
    const totals = items.map(it => it.an.totals.estTotalMs);
    const maxMs = Math.max.apply(null, totals.concat(items.map(it => it.measured || 0), [1000 / targetFps])) * 1.05;
    const isFluxCost = items[0] && items[0].an && items[0].an.model && items[0].an.model.id === 'flux3_action';
    const segs = isFluxCost ? [
      { key: 'cpu', label: 'CPU 预处理', color: '#94a3b8' },
      { key: 'vision', label: 'Video VAE', color: '#0891b2' },
      { key: 'vlm', label: 'Qwen3-VL CoT', color: '#2563eb' },
      { key: 'expert', label: 'FLUX.3 DiT 去噪', color: '#dc2626' }
    ] : [
      { key: 'cpu', label: 'CPU 前后处理', color: '#94a3b8' },
      { key: 'vision', label: '视觉 ViT', color: '#0891b2' },
      { key: 'vlm', label: 'VLM 预填充', color: '#2563eb' },
      { key: 'expert', label: '动作专家 (去噪)', color: '#dc2626' }
    ];
    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Cost model decomposition">`;
    svg += `<defs><pattern id="hatchLoss" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="#fff" stroke-width="2.2" opacity="0.55"/></pattern></defs>`;
    let lx = 14;
    segs.forEach(s => {
      svg += `<rect x="${lx}" y="8" width="11" height="11" rx="2" fill="${s.color}" />`;
      svg += `<text x="${lx + 15}" y="17" font-size="10.5" font-weight="600" fill="var(--chart-text)">${s.label}</text>`;
      lx += 112;
    });
    svg += `<rect x="${lx + 6}" y="8" width="11" height="11" rx="2" fill="#64748b" /><rect x="${lx + 6}" y="8" width="11" height="11" rx="2" fill="url(#hatchLoss)" />`;
    svg += `<text x="${lx + 21}" y="17" font-size="10.5" font-weight="600" fill="var(--chart-text)">斜纹 = 效率损失 (T − T_ideal)</text>`;

    const rx = m.l + (1000 / targetFps / maxMs) * pw;
    svg += `<line x1="${rx}" y1="${m.t - 6}" x2="${rx}" y2="${H - m.b}" stroke="var(--color-pass)" stroke-width="1.3" stroke-dasharray="5,3" />`;

    items.forEach((it, i) => {
      const y = m.t + i * rowH;
      const an = it.an;
      if (i % 2 === 1) svg += `<rect x="0" y="${y}" width="${W}" height="${rowH}" fill="var(--chart-surface)" opacity="0.65" />`;
      svg += `<text x="${m.l - 10}" y="${y + 19}" text-anchor="end" font-size="10.8" font-weight="700" fill="var(--chart-text)">${esc(it.label)}</text>`;
      svg += `<text x="${m.l - 10}" y="${y + 33}" text-anchor="end" font-size="9.2" fill="var(--chart-muted)">${esc(it.sub || '')}</text>`;
      const parts = [
        { key: 'cpu', est: an.totals.cpuPrePostMs, ideal: 0, mod: null },
        { key: 'vision', est: an.modules.vision.estMs, ideal: an.modules.vision.idealMs, mod: an.modules.vision },
        { key: 'vlm', est: an.modules.vlm.estMs, ideal: an.modules.vlm.idealMs, mod: an.modules.vlm },
        { key: 'expert', est: an.modules.expert.estMs, ideal: an.modules.expert.idealMs, mod: an.modules.expert }
      ];
      let cx = m.l;
      parts.forEach(p => {
        const s = segs.find(x => x.key === p.key);
        const w = (p.est / maxMs) * pw;
        if (w <= 0) return;
        const wi = Math.min(w, (p.ideal / maxMs) * pw);
        const tip = p.mod
          ? `<b>${esc(it.label)} · ${s.label}</b> (${esc(p.mod.precLabel)})<br/>理想 Roofline: <b>${fmt(p.ideal, 2)} ms</b> (算力 ${fmt(p.mod.idealComputeMs, 2)} / 带宽 ${fmt(p.mod.idealBwMs, 2)})<br/>标定预估: <b>${fmt(p.est, 2)} ms</b> (${p.mod.bound === 'memory' ? '带宽受限' : '算力受限'})<br/>效率损失: ${fmt(p.est - p.ideal, 2)} ms`
          : `<b>${esc(it.label)} · CPU 前后处理</b><br/>${fmt(p.est, 2)} ms`;
        svg += `<rect x="${cx}" y="${y + 8}" width="${w}" height="22" fill="${s.color}" opacity="0.9" data-tip="${esc(tip)}" style="cursor:pointer" />`;
        if (p.ideal > 0 && w > wi) {
          svg += `<rect x="${cx + wi}" y="${y + 8}" width="${w - wi}" height="22" fill="url(#hatchLoss)" pointer-events="none" />`;
        }
        if (w >= 44) {
          svg += `<text x="${cx + w / 2}" y="${y + 23}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#fff" class="mono" pointer-events="none">${fmt(p.est, p.est >= 100 ? 0 : 1)}</text>`;
        }
        cx += w;
      });
      svg += `<text x="${cx + 7}" y="${y + 23}" font-size="10.5" font-weight="700" fill="var(--chart-text)" class="mono">${fmt(an.totals.estTotalMs, 1)} ms · ${fmt(an.totals.estFps, 1)} FPS</text>`;
      if (it.measured) {
        const mx = m.l + (it.measured / maxMs) * pw;
        svg += `<polygon points="${mx},${y + 33} ${mx + 5},${y + 40} ${mx},${y + 46} ${mx - 5},${y + 40}" fill="var(--chart-text)" stroke="var(--chart-bg)" stroke-width="1" />`;
        svg += `<text x="${mx + 9}" y="${y + 43}" font-size="9.2" fill="var(--chart-text)" class="mono">实测 ${fmt(it.measured, 1)} ms</text>`;
      }
    });
    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     16. Sensitivity sweep (FPS vs design variable, log-y)
     ------------------------------------------------------------------------ */
  function renderSensitivityChart(container, series, targetFps, opts) {
    if (!series || !series.length) return emptyState(container, '暂无数据');
    opts = opts || {};
    const W = 620, H = 330;
    const m = { t: 24, r: 128, b: 46, l: 56 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const xs = series[0].points.map(p => p.x);
    const xMin = Math.min.apply(null, xs), xMax = Math.max.apply(null, xs);
    const allY = series.reduce((a, s) => a.concat(s.points.map(p => p.y)), []).concat([targetFps]).filter(v => v > 0);
    const yLo = Math.pow(10, Math.floor(Math.log10(Math.min.apply(null, allY) * 0.85) * 4) / 4);
    const yHi = Math.pow(10, Math.ceil(Math.log10(Math.max.apply(null, allY) * 1.15) * 4) / 4);
    const sx = v => m.l + ((v - xMin) / (xMax - xMin || 1)) * pw;
    const sy = v => m.t + ph - ((Math.log10(Math.max(yLo, v)) - Math.log10(yLo)) / (Math.log10(yHi) - Math.log10(yLo))) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Sensitivity sweep">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;
    const yt = [];
    for (let p = Math.floor(Math.log10(yLo)); p <= Math.ceil(Math.log10(yHi)); p++) {
      [1, 2, 5].forEach(k => { const v = k * Math.pow(10, p); if (v >= yLo && v <= yHi) yt.push({ v, major: k === 1 }); });
    }
    yt.forEach(t => {
      svg += `<line x1="${m.l}" y1="${sy(t.v)}" x2="${m.l + pw}" y2="${sy(t.v)}" stroke="var(--chart-grid)" stroke-width="${t.major ? 1 : 0.6}" opacity="${t.major ? 0.9 : 0.5}" />`;
      if (t.major || t.v === 2 || t.v === 5) svg += `<text x="${m.l - 7}" y="${sy(t.v) + 3.5}" text-anchor="end" font-size="10.5" fill="var(--chart-muted)" class="mono">${t.v}</text>`;
    });
    const xt = opts.xTicks || xs.filter((v, i) => i % 2 === 0 || v === xMax);
    xt.forEach(v => {
      svg += `<line x1="${sx(v)}" y1="${m.t}" x2="${sx(v)}" y2="${m.t + ph}" stroke="var(--chart-grid)" stroke-width="0.7" opacity="0.6" />`;
      svg += `<text x="${sx(v)}" y="${m.t + ph + 16}" text-anchor="middle" font-size="10.5" fill="var(--chart-muted)" class="mono">${v}</text>`;
    });
    const ty = sy(targetFps);
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${Math.max(0, ty - m.t)}" fill="var(--color-pass)" opacity="0.06" />`;
    svg += `<line x1="${m.l}" y1="${ty}" x2="${m.l + pw}" y2="${ty}" stroke="var(--color-pass)" stroke-width="1.5" stroke-dasharray="5,3" />`;
    svg += `<text x="${m.l + 6}" y="${ty - 5}" font-size="10" font-weight="700" fill="var(--color-pass)">达标线 ${targetFps} FPS</text>`;
    if (opts.currentX != null && opts.currentX >= xMin && opts.currentX <= xMax) {
      svg += `<line x1="${sx(opts.currentX)}" y1="${m.t}" x2="${sx(opts.currentX)}" y2="${m.t + ph}" stroke="var(--accent)" stroke-width="1.2" stroke-dasharray="2,3" />`;
      svg += `<text x="${sx(opts.currentX)}" y="${m.t - 7}" text-anchor="middle" font-size="9.5" font-weight="700" fill="var(--accent)">${esc(opts.currentLabel || '当前')}</text>`;
    }
    series.forEach((s, idx) => {
      const pts = s.points.map(p => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
      svg += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="${s.isSelected ? 3 : 2}" stroke-dasharray="${s.prior ? '5,4' : ''}" opacity="${s.isSelected ? 1 : 0.85}" />`;
      s.points.forEach(p => {
        const tip = `<b>${esc(s.name)}</b><br/>${esc(opts.xName || 'x')} = <b>${p.x}</b><br/>预测帧率: <b>${fmt(p.y, 2)} FPS</b> (${fmt(1000 / p.y, 1)} ms)${p.note ? '<br/>' + esc(p.note) : ''}`;
        svg += `<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="3.2" fill="${s.color}" stroke="var(--chart-bg)" stroke-width="1" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      });
      const ly = m.t + 14 + idx * 30;
      svg += `<line x1="${m.l + pw + 12}" y1="${ly - 3}" x2="${m.l + pw + 28}" y2="${ly - 3}" stroke="${s.color}" stroke-width="2.6" stroke-dasharray="${s.prior ? '4,3' : ''}" />`;
      svg += `<text x="${m.l + pw + 33}" y="${ly}" font-size="10.5" font-weight="${s.isSelected ? 700 : 500}" fill="var(--chart-text)">${esc(s.name)}</text>`;
      svg += `<text x="${m.l + pw + 33}" y="${ly + 12}" font-size="9" fill="var(--chart-muted)">${esc(s.sub || '')}</text>`;
    });
    svg += `<text x="${m.l + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--chart-text)">${esc(opts.xLabel || '')}</text>`;
    svg += `<text x="14" y="${m.t + ph / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--chart-text)" transform="rotate(-90 14 ${m.t + ph / 2})">预测帧率 FPS (log)</text>`;
    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     17. Edge CPU Load Evolution (12-core Avg % vs Busiest Single Core %)
     ------------------------------------------------------------------------ */
  function renderCpuStepCurveChart(container, steps12) {
    if (!steps12 || !steps12.length) return emptyState(container, '暂无 12 步 CPU 实测数据');
    const W = 620, H = 290;
    const m = { t: 34, r: 22, b: 48, l: 48 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const n = steps12.length;
    const sx = i => m.l + (i / Math.max(1, n - 1)) * pw;
    const sy = v => m.t + ph - (Math.min(100, Math.max(0, v)) / 100) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Edge CPU Busiest Core vs Average">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    // Legend
    svg += `<rect x="${m.l}" y="10" width="11" height="11" rx="2" fill="#dc2626" /><text x="${m.l + 15}" y="19" font-size="10.2" font-weight="700" fill="var(--chart-text)">最忙单核均值 (%) — 关键瓶颈指标</text>`;
    svg += `<rect x="${m.l + 220}" y="10" width="11" height="11" rx="2" fill="#2563eb" /><text x="${m.l + 235}" y="19" font-size="10.2" font-weight="600" fill="var(--chart-text)">全核均值 CPU (%)</text>`;

    [0, 20, 40, 60, 80, 100].forEach(v => {
      const y = sy(v);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="var(--chart-grid)" stroke-width="0.8" />`;
      svg += `<text x="${m.l - 7}" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="var(--chart-muted)" class="mono">${v}%</text>`;
    });

    // Safe ROS2 zone (<15% busiest core)
    svg += `<rect x="${m.l}" y="${sy(15)}" width="${pw}" height="${m.t + ph - sy(15)}" fill="var(--color-pass)" opacity="0.08" />`;
    svg += `<text x="${m.l + pw - 5}" y="${sy(15) + 11}" text-anchor="end" font-size="9" font-weight="700" fill="var(--color-pass)">安全区 &lt;15% 单核</text>`;

    const maxPts = steps12.map((s, i) => `${sx(i).toFixed(1)},${sy(s.cpuMaxCorePct).toFixed(1)}`).join(' ');
    const avgPts = steps12.map((s, i) => `${sx(i).toFixed(1)},${sy(s.cpuAvgPct).toFixed(1)}`).join(' ');
    svg += `<polygon points="${m.l},${m.t + ph} ${maxPts} ${sx(n - 1).toFixed(1)},${m.t + ph}" fill="#dc2626" opacity="0.10" />`;
    svg += `<polyline points="${maxPts}" fill="none" stroke="#dc2626" stroke-width="2.4" />`;
    svg += `<polyline points="${avgPts}" fill="none" stroke="#2563eb" stroke-width="2.0" stroke-dasharray="4,2" />`;

    steps12.forEach((s, i) => {
      const x = sx(i);
      const yMax = sy(s.cpuMaxCorePct);
      const yAvg = sy(s.cpuAvgPct);
      const tip = `<b>${esc(s.step)} · ${esc(s.short)}</b><br/>${esc(s.change)}<br/>最忙单核 CPU: <b>${fmt(s.cpuMaxCorePct, 1)}%</b><br/>全核均值 CPU: <b>${fmt(s.cpuAvgPct, 1)}%</b> (释放 ${fmt(100 - s.cpuAvgPct, 1)}%)<br/>GPU 利用率: ${fmt(s.gpuUtil, 1)}% | 帧率: <b>${fmt(s.fps, 2)} FPS</b>`;
      svg += `<circle cx="${x}" cy="${yMax}" r="4" fill="#dc2626" stroke="var(--chart-bg)" stroke-width="1.3" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<circle cx="${x}" cy="${yAvg}" r="3.2" fill="#2563eb" stroke="var(--chart-bg)" stroke-width="1.1" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      if (i === 0 || i === 1 || i === 4 || i === 7 || i === 8 || i === 12) {
        svg += `<text x="${x}" y="${m.t + ph + 15}" text-anchor="middle" font-size="9.2" font-weight="600" fill="var(--chart-text)">${esc(s.step)}</text>`;
        svg += `<text x="${x}" y="${m.t + ph + 28}" text-anchor="middle" font-size="8.4" fill="var(--chart-muted)">${esc(s.short)}</text>`;
      }
    });

    // Two key engineering callouts
    const callout = (idx, dx, dy, text, color) => {
      const x = sx(idx), y = sy(steps12[idx].cpuMaxCorePct);
      svg += `<line x1="${x}" y1="${y}" x2="${x + dx}" y2="${y + dy}" stroke="${color}" stroke-width="1" stroke-dasharray="2,2" />`;
      svg += `<text x="${x + dx + (dx >= 0 ? 3 : -3)}" y="${y + dy + 3}" text-anchor="${dx >= 0 ? 'start' : 'end'}" font-size="9.2" font-weight="700" fill="${color}">${text}</text>`;
    };
    callout(0, 14, 4, '起点 93.9% (单核顶满)', '#dc2626');
    callout(1, 10, -28, '① 双Graph: 骤降至 7.3%', '#059669');
    callout(7, -8, -42, 'ViT Eager 回升至 12.2%', '#d97706');
    callout(8, 10, -24, '② ViT静态图: 降至 6.8%', '#059669');

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     18. Whole-Board Power vs GPU Core Power & Energy/Frame (12 Steps)
     ------------------------------------------------------------------------ */
  function renderPowerMemoryStepChart(container, steps12) {
    if (!steps12 || !steps12.length) return emptyState(container, '暂无功耗与能耗演进数据');
    const W = 620, H = 290;
    const m = { t: 34, r: 48, b: 48, l: 48 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const n = steps12.length;
    const sx = i => m.l + (i / Math.max(1, n - 1)) * pw;
    const syW = v => m.t + ph - (Math.min(65, Math.max(0, v)) / 65) * ph;
    const syJ = v => m.t + ph - (Math.min(30, Math.max(0, v)) / 30) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="Power and Energy per Frame">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    svg += `<rect x="${m.l}" y="10" width="11" height="11" rx="2" fill="#d97706" /><text x="${m.l + 15}" y="19" font-size="10" font-weight="600" fill="var(--chart-text)">整板功耗 (W, 左轴)</text>`;
    svg += `<rect x="${m.l + 145}" y="10" width="11" height="11" rx="2" fill="#7c3aed" /><text x="${m.l + 160}" y="19" font-size="10" font-weight="600" fill="var(--chart-text)">GPU 核心功耗 (W, 左轴)</text>`;
    svg += `<rect x="${m.l + 305}" y="10" width="11" height="11" rx="2" fill="#059669" /><text x="${m.l + 320}" y="19" font-size="10" font-weight="700" fill="var(--chart-text)">单帧能耗 (J/帧, 右轴)</text>`;

    [0, 15, 30, 45, 60].forEach(v => {
      const y = syW(v);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="var(--chart-grid)" stroke-width="0.8" />`;
      svg += `<text x="${m.l - 7}" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="var(--chart-muted)" class="mono">${v}W</text>`;
    });
    [0, 10, 20, 30].forEach(v => {
      const y = syJ(v);
      svg += `<text x="${m.l + pw + 6}" y="${y + 3.5}" text-anchor="start" font-size="9.5" fill="#059669" class="mono">${v}J</text>`;
    });

    const totPts = steps12.map((s, i) => `${sx(i).toFixed(1)},${syW(s.powerTotalW).toFixed(1)}`).join(' ');
    const gpuPts = steps12.map((s, i) => `${sx(i).toFixed(1)},${syW(s.powerGpuW).toFixed(1)}`).join(' ');
    const engPts = steps12.map((s, i) => `${sx(i).toFixed(1)},${syJ(s.energyJ).toFixed(1)}`).join(' ');

    svg += `<polyline points="${totPts}" fill="none" stroke="#d97706" stroke-width="2.2" />`;
    svg += `<polyline points="${gpuPts}" fill="none" stroke="#7c3aed" stroke-width="1.9" stroke-dasharray="4,2" />`;
    svg += `<polyline points="${engPts}" fill="none" stroke="#059669" stroke-width="2.6" />`;

    steps12.forEach((s, i) => {
      const x = sx(i);
      const tip = `<b>${esc(s.step)} · ${esc(s.short)}</b><br/>整板总功耗: <b>${fmt(s.powerTotalW, 1)} W</b> (GPU核 ${fmt(s.powerGpuW, 1)} W)<br/>单帧能耗: <b>${fmt(s.energyJ, 1)} J/帧</b> (能效 ${s.fpsPerW.toFixed(3)} FPS/W)<br/>GPU 核心显存: <b>${fmt(s.gpuVramGB, 2)} GB</b> | 温度: ${fmt(s.tempC, 1)}°C`;
      svg += `<circle cx="${x}" cy="${syW(s.powerTotalW)}" r="3.5" fill="#d97706" stroke="var(--chart-bg)" stroke-width="1.1" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<circle cx="${x}" cy="${syW(s.powerGpuW)}" r="3" fill="#7c3aed" stroke="var(--chart-bg)" stroke-width="1" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<circle cx="${x}" cy="${syJ(s.energyJ)}" r="4" fill="#059669" stroke="var(--chart-bg)" stroke-width="1.3" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      if (i === 0 || i === 3 || i === 6 || i === 9 || i === 12) {
        svg += `<text x="${x}" y="${m.t + ph + 15}" text-anchor="middle" font-size="9.2" font-weight="600" fill="var(--chart-text)">${esc(s.step)}</text>`;
        svg += `<text x="${x}" y="${m.t + ph + 28}" text-anchor="middle" font-size="8.4" fill="var(--chart-muted)">${esc(s.short)}</text>`;
      }
    });

    svg += `<text x="${sx(0) + 6}" y="${syJ(26.2) - 8}" font-size="9.2" font-weight="700" fill="#059669">26.2 J/帧</text>`;
    svg += `<text x="${sx(12) - 4}" y="${syJ(8.4) - 8}" text-anchor="end" font-size="9.2" font-weight="700" fill="#059669">8.4 J/帧 (能效 3.16×)</text>`;
    svg += `<text x="${sx(12) - 4}" y="${syW(50.0) - 8}" text-anchor="end" font-size="9" font-weight="600" fill="#d97706">50.0 W (访存降→省电)</text>`;

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     19. 12-Step Real Measured Latency Progression (673.3 ms -> 167.2 ms)
     ------------------------------------------------------------------------ */
  function renderSteps12WaterfallChart(container, steps12, targetFps) {
    if (!steps12 || !steps12.length) return emptyState(container, '暂无 12 步实测数据');
    const W = 760, H = 285;
    const m = { t: 36, r: 112, b: 56, l: 50 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const maxMs = 740;
    const sy = v => m.t + ph - (v / maxMs) * ph;
    const slotW = pw / steps12.length;
    const barW = Math.min(36, slotW * 0.64);
    const redMs = 1000 / (targetFps || 4);

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="LingBot 12-Step Latency Progression">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    [0, 200, 400, 600].forEach(v => {
      const y = sy(v);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="var(--chart-grid)" stroke-width="0.8" />`;
      svg += `<text x="${m.l - 7}" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="var(--chart-muted)" class="mono">${v}</text>`;
    });

    // Reference lines: 4 FPS (250ms) and RTX 3090 INT8 (182.2ms)
    if (redMs <= maxMs) {
      const ry = sy(redMs);
      svg += `<line x1="${m.l}" y1="${ry}" x2="${m.l + pw}" y2="${ry}" stroke="var(--color-pass)" stroke-width="1.4" stroke-dasharray="5,3" />`;
      svg += `<text x="${m.l + pw + 6}" y="${ry - 2}" text-anchor="start" font-size="9.5" font-weight="700" fill="var(--color-pass)">红线 ${fmt(redMs, 0)}ms·${targetFps}FPS</text>`;
    }
    const rtxY = sy(182.2);
    svg += `<line x1="${m.l}" y1="${rtxY}" x2="${m.l + pw}" y2="${rtxY}" stroke="#2563eb" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.85" />`;
    svg += `<text x="${m.l + pw + 6}" y="${rtxY - 1}" text-anchor="start" font-size="9" font-weight="700" fill="#2563eb">RTX 3090 INT8</text>`;
    svg += `<text x="${m.l + pw + 6}" y="${rtxY + 10}" text-anchor="start" font-size="9" fill="#2563eb">182.2 ms (5.49 FPS)</text>`;

    steps12.forEach((s, i) => {
      const cx = m.l + (i + 0.5) * slotW;
      const x = cx - barW / 2;
      const y = sy(s.totalMs);
      const h = m.t + ph - y;
      const col = i === 0 ? '#64748b' : (i <= 3 ? '#2563eb' : (i <= 9 ? '#0891b2' : '#059669'));
      const tip = `<b>${esc(s.step)} · ${esc(s.short)}</b> (${esc(s.module)})<br/>量化方案 (VLM/MoE/稠密): <b>${esc(s.quantScheme || '—')}</b><br/>${esc(s.change)}<br/>端到端延迟: <b>${fmt(s.totalMs, 2)} ms (${fmt(s.fps, 2)} FPS)</b>${s.saveMs > 0 ? ` · 本步省 <b>-${fmt(s.saveMs, 1)} ms</b>` : ''}<br/>余弦均值: ${s.cos.toFixed(5)} | GT全50步: ${fmt(s.gt50Deg, 2)}°<br/>最忙单核 CPU: <b>${fmt(s.cpuMaxCorePct, 1)}%</b> | 整板功耗: ${fmt(s.powerTotalW, 1)} W`;
      svg += `<rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="3" fill="${col}" opacity="0.9" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      if (i === 0 || i === 1 || i === 3 || i === 4 || i === 6 || i === 9 || i === 11 || i === 12) {
        svg += `<text x="${cx}" y="${y - 5}" text-anchor="middle" font-size="9" font-weight="700" fill="${col}" class="mono">${fmt(s.totalMs, 0)}</text>`;
      }
      svg += `<text x="${cx}" y="${m.t + ph + 15}" text-anchor="middle" font-size="8.8" font-weight="700" fill="var(--chart-text)">${esc(s.step)}</text>`;
      svg += `<text x="${cx}" y="${m.t + ph + 28}" text-anchor="middle" font-size="7.8" fill="var(--chart-muted)">${esc(s.short)}</text>`;
    });

    // Phase Legend at top
    svg += `<rect x="${m.l}" y="10" width="10" height="10" rx="2" fill="#64748b" /><text x="${m.l + 14}" y="19" font-size="9.5" fill="var(--chart-text)">起点</text>`;
    svg += `<rect x="${m.l + 54}" y="10" width="10" height="10" rx="2" fill="#2563eb" /><text x="${m.l + 68}" y="19" font-size="9.5" fill="var(--chart-text)">第1–3步 Graph+FP8</text>`;
    svg += `<rect x="${m.l + 186}" y="10" width="10" height="10" rx="2" fill="#0891b2" /><text x="${m.l + 200}" y="19" font-size="9.5" fill="var(--chart-text)">第4–9步 无损算子融合 (核数-82.5%)</text>`;
    svg += `<rect x="${m.l + 388}" y="10" width="10" height="10" rx="2" fill="#059669" /><text x="${m.l + 402}" y="19" font-size="9.5" font-weight="700" fill="var(--color-pass)">第10–12步 4-bit NVFP4+FP8稠密 (反超3090)</text>`;

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     20. 60-Min Soak Test Latency & Jitter Trend (12 x 5-Min Buckets)
     ------------------------------------------------------------------------ */
  function renderSoakLatencyChart(container, soak) {
    if (!soak || !soak.buckets || !soak.buckets.length) return emptyState(container, '暂无 60 分钟压测数据');
    const buckets = soak.buckets;
    const W = 620, H = 280;
    const m = { t: 36, r: 22, b: 42, l: 50 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const n = buckets.length;
    const yMin = 158, yMax = 176;
    const sx = i => m.l + (i / Math.max(1, n - 1)) * pw;
    const sy = v => m.t + ph - ((Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin)) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="60-Minute Soak Latency Trend">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    svg += `<rect x="${m.l}" y="10" width="10" height="10" rx="2" fill="#059669" /><text x="${m.l + 14}" y="19" font-size="9.8" font-weight="700" fill="var(--chart-text)">端到端均值 (ms)</text>`;
    svg += `<rect x="${m.l + 122}" y="10" width="10" height="10" rx="2" fill="#d97706" /><text x="${m.l + 136}" y="19" font-size="9.8" font-weight="600" fill="var(--chart-text)">P99 (ms)</text>`;
    svg += `<rect x="${m.l + 206}" y="10" width="10" height="10" rx="2" fill="#dc2626" /><text x="${m.l + 220}" y="19" font-size="9.8" font-weight="600" fill="var(--chart-text)">桶内 Max (ms)</text>`;
    svg += `<text x="${m.l + pw}" y="19" text-anchor="end" font-size="9.2" font-weight="700" fill="var(--color-pass)">红线 250ms 超标 0.0% (0 / ${soak.frames} 帧)</text>`;

    [160, 164, 168, 172, 176].forEach(v => {
      const y = sy(v);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="var(--chart-grid)" stroke-width="0.8" />`;
      svg += `<text x="${m.l - 7}" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="var(--chart-muted)" class="mono">${v}</text>`;
    });

    const meanPts = buckets.map((b, i) => `${sx(i).toFixed(1)},${sy(b.meanMs).toFixed(1)}`).join(' ');
    const p99Pts = buckets.map((b, i) => `${sx(i).toFixed(1)},${sy(b.p99Ms).toFixed(1)}`).join(' ');
    const maxPts = buckets.map((b, i) => `${sx(i).toFixed(1)},${sy(b.maxMs).toFixed(1)}`).join(' ');
    const revMean = buckets.slice().reverse().map((b, j) => `${sx(n - 1 - j).toFixed(1)},${sy(b.meanMs).toFixed(1)}`).join(' ');

    svg += `<polygon points="${p99Pts} ${revMean}" fill="#059669" opacity="0.11" />`;
    svg += `<polyline points="${maxPts}" fill="none" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="3,2" />`;
    svg += `<polyline points="${p99Pts}" fill="none" stroke="#d97706" stroke-width="2.0" />`;
    svg += `<polyline points="${meanPts}" fill="none" stroke="#059669" stroke-width="2.5" />`;

    buckets.forEach((b, i) => {
      const x = sx(i);
      const tip = `<b>第 ${b.bucket + 1} 桶 (${esc(b.label)} · ${b.frames} 帧)</b><br/>端到端均值: <b>${fmt(b.meanMs, 2)} ms</b> (${fmt(b.fps, 3)} FPS)<br/>P50 / P95 / P99 / Max: ${fmt(b.p50Ms, 2)} / ${fmt(b.p95Ms, 2)} / <b>${fmt(b.p99Ms, 2)}</b> / <b>${fmt(b.maxMs, 2)} ms</b><br/>纯模型均值: ${fmt(b.modelMeanMs, 2)} ms · 超 250ms: 0 帧<br/>GPU 最低频: ${fmt(b.clockMinMHz, 0)} MHz · tj 峰: ${fmt(b.tjMaxC, 1)}°C`;
      svg += `<circle cx="${x}" cy="${sy(b.meanMs)}" r="3.6" fill="#059669" stroke="var(--chart-bg)" stroke-width="1.2" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<circle cx="${x}" cy="${sy(b.p99Ms)}" r="3.0" fill="#d97706" stroke="var(--chart-bg)" stroke-width="1.0" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<circle cx="${x}" cy="${sy(b.maxMs)}" r="2.8" fill="#dc2626" stroke="var(--chart-bg)" stroke-width="1.0" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      if (i % 2 === 0 || i === n - 1) {
        svg += `<text x="${x}" y="${m.t + ph + 16}" text-anchor="middle" font-size="8.8" fill="var(--chart-muted)" class="mono">${esc(b.label)}</text>`;
      }
    });

    svg += `<text x="${m.l + 6}" y="${sy(166.77) + 15}" font-size="9" font-weight="700" fill="#059669">全程均值 ${fmt(soak.latency.meanMs, 2)} ms · 首尾漂移 ${soak.latency.driftPct}%</text>`;
    svg += `<text x="${m.l + pw - 4}" y="${sy(170.58) - 8}" text-anchor="end" font-size="9" font-weight="700" fill="#dc2626">全局 Max ${fmt(soak.latency.maxMs, 2)} ms</text>`;
    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     21. 60-Min Soak Thermal & Power Steady-State Chart (12 x 5-Min Buckets)
     ------------------------------------------------------------------------ */
  function renderSoakThermalPowerChart(container, soak) {
    if (!soak || !soak.buckets || !soak.buckets.length) return emptyState(container, '暂无温控与功耗压测数据');
    const buckets = soak.buckets;
    const W = 620, H = 280;
    const m = { t: 36, r: 48, b: 42, l: 48 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const n = buckets.length;
    const sx = i => m.l + (i / Math.max(1, n - 1)) * pw;
    const syT = v => m.t + ph - ((Math.min(88, Math.max(58, v)) - 58) / 30) * ph;
    const syW = v => m.t + ph - ((Math.min(64, Math.max(20, v)) - 20) / 44) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="60-Minute Soak Thermal and Power Trend">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    svg += `<rect x="${m.l}" y="10" width="10" height="10" rx="2" fill="#dc2626" /><text x="${m.l + 14}" y="19" font-size="9.3" font-weight="700" fill="var(--chart-text)">结温 tj 峰 (°C, 左)</text>`;
    svg += `<rect x="${m.l + 124}" y="10" width="10" height="10" rx="2" fill="#f97316" /><text x="${m.l + 138}" y="19" font-size="9.3" font-weight="600" fill="var(--chart-text)">结温 tj 均 (°C, 左)</text>`;
    svg += `<rect x="${m.l + 248}" y="10" width="10" height="10" rx="2" fill="#2563eb" /><text x="${m.l + 262}" y="19" font-size="9.3" font-weight="700" fill="var(--chart-text)">整板功耗 (W, 右)</text>`;
    svg += `<rect x="${m.l + 368}" y="10" width="10" height="10" rx="2" fill="#7c3aed" /><text x="${m.l + 382}" y="19" font-size="9.3" font-weight="600" fill="var(--chart-text)">GPU 核 (W, 右)</text>`;

    [60, 68, 76, 84].forEach(v => {
      const y = syT(v);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="var(--chart-grid)" stroke-width="0.8" />`;
      svg += `<text x="${m.l - 7}" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="#dc2626" class="mono">${v}°</text>`;
    });
    [25, 35, 45, 55, 64].forEach(v => {
      const y = syW(v);
      svg += `<text x="${m.l + pw + 6}" y="${y + 3.5}" text-anchor="start" font-size="9.5" fill="#2563eb" class="mono">${v}W</text>`;
    });

    // 85C active fan boost guide (hardware passive throttling at 109C)
    const y85 = syT(85);
    svg += `<line x1="${m.l}" y1="${y85}" x2="${m.l + pw}" y2="${y85}" stroke="#d97706" stroke-width="1.1" stroke-dasharray="4,3" opacity="0.85" />`;
    svg += `<text x="${m.l + pw - 4}" y="${y85 - 4}" text-anchor="end" font-size="8.6" font-weight="700" fill="#d97706">85°C 风扇高转线 (降频线 109°C · 实测峰 ${fmt(soak.hw.tjMaxC, 1)}°C)</text>`;

    const tjMaxPts = buckets.map((b, i) => `${sx(i).toFixed(1)},${syT(b.tjMaxC).toFixed(1)}`).join(' ');
    const tjMeanPts = buckets.map((b, i) => `${sx(i).toFixed(1)},${syT(b.tjMeanC).toFixed(1)}`).join(' ');
    const pwrTotPts = buckets.map((b, i) => `${sx(i).toFixed(1)},${syW(b.pwrTotW).toFixed(1)}`).join(' ');
    const pwrGpuPts = buckets.map((b, i) => `${sx(i).toFixed(1)},${syW(b.pwrGpuW).toFixed(1)}`).join(' ');

    svg += `<polyline points="${tjMaxPts}" fill="none" stroke="#dc2626" stroke-width="2.3" />`;
    svg += `<polyline points="${tjMeanPts}" fill="none" stroke="#f97316" stroke-width="1.7" stroke-dasharray="4,2" />`;
    svg += `<polyline points="${pwrTotPts}" fill="none" stroke="#2563eb" stroke-width="2.2" />`;
    svg += `<polyline points="${pwrGpuPts}" fill="none" stroke="#7c3aed" stroke-width="1.8" stroke-dasharray="4,2" />`;

    buckets.forEach((b, i) => {
      const x = sx(i);
      const tip = `<b>第 ${b.bucket + 1} 桶 (${esc(b.label)})</b><br/>tj 均 / 峰: <b>${fmt(b.tjMeanC, 1)}°C / ${fmt(b.tjMaxC, 2)}°C</b> (CPU ${fmt(b.cpuC, 1)}°C)<br/>整板功耗: <b>${fmt(b.pwrTotW, 2)} W</b> (GPU 核 ${fmt(b.pwrGpuW, 2)} W)<br/>GPU 频率: <b>${fmt(b.clockMinMHz, 0)} MHz</b> (利用率 ${fmt(b.gpuUtilPct, 1)}%)<br/>风扇 PWM 峰: <b>${b.pwmMax}/255</b> (${fmt(b.pwmMax / 2.55, 1)}%) · RSS: ${fmt(b.rssMB, 1)} MB`;
      svg += `<circle cx="${x}" cy="${syT(b.tjMaxC)}" r="3.4" fill="#dc2626" stroke="var(--chart-bg)" stroke-width="1.1" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<circle cx="${x}" cy="${syW(b.pwrTotW)}" r="3.2" fill="#2563eb" stroke="var(--chart-bg)" stroke-width="1.1" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<circle cx="${x}" cy="${syW(b.pwrGpuW)}" r="2.8" fill="#7c3aed" stroke="var(--chart-bg)" stroke-width="1.0" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      if (i % 2 === 0 || i === n - 1) {
        svg += `<text x="${x}" y="${m.t + ph + 16}" text-anchor="middle" font-size="8.8" fill="var(--chart-muted)" class="mono">${esc(b.label)}</text>`;
      }
    });

    svg += `<text x="${sx(6)}" y="158" text-anchor="middle" font-size="8.8" font-weight="700" fill="#2563eb">整板稳在 54.7–55.0 W · GPU 100% 锁 1530 MHz · 风扇仅 19%</text>`;
    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     22. FLUX3-action Optimization & Co-Design Waterfall Chart
     ------------------------------------------------------------------------ */
  function renderFluxOptWaterfallChart(container, steps, targetFps) {
    if (!steps || !steps.length) return emptyState(container, '暂无 FLUX3-action 优化阶梯数据');
    const W = 1040, H = 320;
    const m = { t: 40, r: 126, b: 58, l: 54 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const n = steps.length;
    const maxMs = Math.max(4100, ...steps.map(s => s.totalMs)) * 1.06;
    const stepW = pw / n;
    const barW = Math.min(40, stepW * 0.68);
    const sy = v => m.t + ph - (Math.max(0, v) / maxMs) * ph;

    const groupColor = g => {
      if (g === 'anti') return '#ef4444';
      if (g === 'base') return '#64748b';
      if (g === 'fused') return '#2563eb';
      if (g === 'fp8') return '#0891b2';
      if (g === 'fp4') return '#059669';
      if (g === 'step') return '#7c3aed';
      return '#d97706';
    };

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="FLUX3-action Optimization Ladder">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    const legends = [
      { c: '#64748b', t: '起点 BF16' },
      { c: '#2563eb', t: '1-5步 无损融合' },
      { c: '#0891b2', t: '6-9步 全栈FP8' },
      { c: '#059669', t: '10步 TE混精' },
      { c: '#d97706', t: '11-16步 v4 4步极限(688ms反超4090)' },
      { c: '#7c3aed', t: '2步甜点' }
    ];
    let lx = m.l;
    legends.forEach(lg => {
      svg += `<rect x="${lx}" y="11" width="9" height="9" rx="2" fill="${lg.c}" /><text x="${lx + 12}" y="19" font-size="8.6" font-weight="600" fill="var(--chart-text)">${lg.t}</text>`;
      lx += lg.t.length * 7.8 + 20;
    });

    [0, 1000, 2000, 3000, 4000, 5000].forEach(v => {
      if (v > maxMs) return;
      const y = sy(v);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="var(--chart-grid)" stroke-width="0.8" />`;
      svg += `<text x="${m.l - 7}" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="var(--chart-muted)" class="mono">${v}</text>`;
    });

    const refs = [
      { ms: 2410, c: '#f97316', label: '同事Thor 4步 2410ms' },
      { ms: 1690, c: '#2563eb', label: '同事3090 4步 1690ms' },
      { ms: 845,  c: '#4f46e5', label: '4090生产版 845ms' },
      { ms: 1000 / (targetFps || 4), c: '#059669', label: `红线 ${Math.round(1000 / (targetFps || 4))}ms·${targetFps || 4}FPS` }
    ];
    refs.forEach(rf => {
      const y = sy(rf.ms);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="${rf.c}" stroke-width="1.2" stroke-dasharray="4,3" opacity="0.82" />`;
      svg += `<text x="${m.l + pw + 5}" y="${y + 3}" font-size="8.6" font-weight="700" fill="${rf.c}">${esc(rf.label)}</text>`;
    });

    steps.forEach((s, i) => {
      const cx = m.l + stepW * i + stepW / 2;
      const x = cx - barW / 2;
      const y = sy(s.totalMs);
      const bh = Math.max(2, m.t + ph - y);
      const col = groupColor(s.group);
      const tip = `<b>${esc(s.step)} · ${esc(s.title)}</b><br/>端到端 / 纯模型: <b>${fmt(s.totalMs, 1)} / ${fmt(s.modelMs != null ? s.modelMs : (s.totalMs - 4.4), 1)} ms</b> (${fmt(s.fps, 3)} FPS)${s.coldMs ? ` · 冷态 <b>${fmt(s.coldMs, 0)} ms</b>` : ''}<br/>本步省时: <b>${s.saveMs > 0 ? '−' + fmt(s.saveMs, 1) + ' ms' : '基准'}</b> · 变化: ${esc(s.moduleDelta || '—')}<br/>显存: ${fmt(s.vramGB, 2)} GB · 功耗: ${s.powerW ? fmt(s.powerW, 1) + ' W' : '—'}<br/>8窗 GT 双臂: <b>${fmt(s.gtDeg, 2)}°</b> · vs BF16 余弦: <b>${s.cos ? s.cos.toFixed(5) : '—'}</b>`;
      svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${col}" opacity="0.9" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      svg += `<text x="${cx.toFixed(1)}" y="${(y - 4).toFixed(1)}" text-anchor="middle" font-size="8.8" font-weight="700" fill="${col}" class="mono">${Math.round(s.totalMs)}</text>`;
      svg += `<text x="${cx.toFixed(1)}" y="${m.t + ph + 15}" text-anchor="middle" font-size="8.6" font-weight="700" fill="var(--chart-text)">${esc(s.shortStep)}</text>`;
      svg += `<text x="${cx.toFixed(1)}" y="${m.t + ph + 28}" text-anchor="middle" font-size="7.8" fill="var(--chart-muted)">${esc(s.shortLabel)}</text>`;
    });

    svg += `<text x="14" y="${m.t + ph / 2}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--chart-text)" transform="rotate(-90 14 ${m.t + ph / 2})">端到端延迟 (ms，越低越快)</text>`;
    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     23. FLUX3-action Perfetto Kernel X-Ray Comparison (Step 0 vs v1 vs v2)
     ------------------------------------------------------------------------ */
  function renderFluxPerfettoCompareChart(container, profiles) {
    if (!profiles || !profiles.length) return emptyState(container, '暂无 Perfetto 算子剖析数据');
    const W = 580, H = 304;
    const m = { t: 44, r: 22, b: 36, l: 132 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const maxMs = Math.max(...profiles.map(p => p.totalGpuMs)) * 1.12;
    const sx = v => (Math.max(0, v) / maxMs) * pw;

    const segMeta = [
      { k: 'gemm', label: 'GEMM 线性层', c: '#2563eb' },
      { k: 'triton', label: '自写 Triton 融合', c: '#059669' },
      { k: 'attn', label: 'Attention', c: '#0891b2' },
      { k: 'quant', label: 'TE 动态量化', c: '#7c3aed' },
      { k: 'elem', label: 'Eager 逐元素', c: '#ef4444' },
      { k: 'copy', label: '拷贝/Padding', c: '#f97316' },
      { k: 'na2d', label: 'VAE NA2D', c: '#64748b' }
    ];

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="FLUX3 Perfetto Kernel Breakdown">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    // 2-row compact legend
    segMeta.forEach((sg, idx) => {
      const row = idx < 4 ? 0 : 1;
      const col = idx < 4 ? idx : idx - 4;
      const lx = m.l + col * 112;
      const ly = row === 0 ? 10 : 25;
      svg += `<rect x="${lx}" y="${ly}" width="9" height="9" rx="2" fill="${sg.c}" /><text x="${lx + 12}" y="${ly + 8}" font-size="8.8" fill="var(--chart-text)">${sg.label}</text>`;
    });

    [0, 1000, 2000, 3000, 4000].forEach(v => {
      if (v > maxMs) return;
      const x = m.l + sx(v);
      svg += `<line x1="${x}" y1="${m.t}" x2="${x}" y2="${m.t + ph}" stroke="var(--chart-grid)" stroke-width="0.8" />`;
      svg += `<text x="${x}" y="${m.t + ph + 15}" text-anchor="middle" font-size="9.5" fill="var(--chart-muted)" class="mono">${v} ms</text>`;
    });

    const rowH = ph / profiles.length;
    const barH = Math.min(34, rowH * 0.54);
    profiles.forEach((p, idx) => {
      const cy = m.t + rowH * idx + rowH / 2;
      const y = cy - barH / 2;
      svg += `<text x="${m.l - 8}" y="${cy - 3}" text-anchor="end" font-size="9.8" font-weight="700" fill="var(--chart-text)">${esc(p.label)}</text>`;
      svg += `<text x="${m.l - 8}" y="${cy + 10}" text-anchor="end" font-size="8.4" fill="var(--chart-muted)" class="mono">${p.kernels.toLocaleString()} 核 · ${fmt(p.totalGpuMs, 0)}ms</text>`;
      let curX = m.l;
      segMeta.forEach(sg => {
        const val = p[sg.k] || 0;
        if (val <= 0) return;
        const w = sx(val);
        const pct = (val / p.totalGpuMs) * 100;
        const tip = `<b>${esc(p.label)} · ${sg.label}</b><br/>单帧 GPU 耗时: <b>${fmt(val, 1)} ms</b> (${fmt(pct, 1)}%)<br/>总 GPU 耗时: ${fmt(p.totalGpuMs, 1)} ms (${p.kernels.toLocaleString()} 核)<br/>${esc(p.note || '')}`;
        svg += `<rect x="${curX.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(1.5, w).toFixed(1)}" height="${barH.toFixed(1)}" fill="${sg.c}" opacity="0.9" data-tip="${esc(tip)}" style="cursor:pointer" />`;
        if (w >= 34) {
          svg += `<text x="${(curX + w / 2).toFixed(1)}" y="${(cy + 3.5).toFixed(1)}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#ffffff" pointer-events="none">${Math.round(val)}</text>`;
        }
        curX += w;
      });
      svg += `<text x="${(curX + 5).toFixed(1)}" y="${(cy + 3.5).toFixed(1)}" font-size="9.2" font-weight="700" fill="var(--chart-text)" class="mono">${fmt(p.totalGpuMs, 0)}ms</text>`;
    });

    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  /* ------------------------------------------------------------------------
     24. FLUX3-action Co-Design Ablation Chart (Steps vs Video Frames Tradeoff)
     ------------------------------------------------------------------------ */
  function renderFluxAblationTradeoffChart(container, ablations) {
    if (!ablations || !ablations.length) return emptyState(container, '暂无结构消融数据');
    const W = 580, H = 268;
    const m = { t: 34, r: 24, b: 44, l: 50 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const maxFps = Math.max(3.8, ...ablations.map(a => a.fps)) * 1.08;
    const maxErr = Math.max(7.5, ...ablations.map(a => a.gtDeg)) * 1.08;
    const sx = v => m.l + (Math.max(0, v) / maxFps) * pw;
    const sy = v => m.t + ph - (Math.max(0, v) / maxErr) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" class="lab-svg" role="img" aria-label="FLUX3 Speed vs Accuracy Tradeoff">`;
    svg += `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="var(--chart-surface)" rx="4" />`;

    svg += `<rect x="${m.l}" y="10" width="9" height="9" rx="2" fill="#059669" /><text x="${m.l + 13}" y="18.5" font-size="8.8" font-weight="700" fill="var(--chart-text)">减步数(保8帧)</text>`;
    svg += `<rect x="${m.l + 106}" y="10" width="9" height="9" rx="2" fill="#7c3aed" /><text x="${m.l + 119}" y="18.5" font-size="8.8" font-weight="600" fill="var(--chart-text)">NVFP4对照</text>`;
    svg += `<rect x="${m.l + 194}" y="10" width="9" height="9" rx="2" fill="#dc2626" /><text x="${m.l + 207}" y="18.5" font-size="8.8" font-weight="700" fill="var(--chart-text)">v4无跳步(8→0帧)</text>`;
    svg += `<rect x="${m.l + 318}" y="10" width="9" height="9" rx="2" fill="#ea580c" /><text x="${m.l + 331}" y="18.5" font-size="8.8" font-weight="700" fill="var(--chart-text)">v4 DBCache(8→0帧)</text>`;

    // Safe accuracy zone (<= 2.0 deg)
    const y2 = sy(2.0);
    svg += `<rect x="${m.l}" y="${y2}" width="${pw}" height="${m.t + ph - y2}" fill="#059669" opacity="0.07" />`;
    svg += `<line x1="${m.l}" y1="${y2}" x2="${m.l + pw}" y2="${y2}" stroke="#059669" stroke-width="1.1" stroke-dasharray="4,3" />`;
    svg += `<text x="${m.l + pw - 4}" y="${y2 + 12}" text-anchor="end" font-size="8.6" font-weight="700" fill="#059669">可用精度带 (GT 双臂 ≤ 2.0°)</text>`;

    [0, 2, 4, 6, 8].forEach(v => {
      if (v > maxErr) return;
      const y = sy(v);
      svg += `<line x1="${m.l}" y1="${y}" x2="${m.l + pw}" y2="${y}" stroke="var(--chart-grid)" stroke-width="0.7" />`;
      svg += `<text x="${m.l - 7}" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="var(--chart-muted)" class="mono">${v}°</text>`;
    });
    [0, 1, 2, 3, 4, 5, 6].forEach(v => {
      if (v > maxFps) return;
      const x = sx(v);
      svg += `<line x1="${x}" y1="${m.t}" x2="${x}" y2="${m.t + ph}" stroke="var(--chart-grid)" stroke-width="0.7" />`;
      svg += `<text x="${x}" y="${m.t + ph + 16}" text-anchor="middle" font-size="9.5" fill="var(--chart-muted)" class="mono">${v.toFixed(1)}</text>`;
    });

    const stepCurve = ablations.filter(a => a.series === 'steps').sort((a, b) => a.fps - b.fps);
    const vpredCurve = ablations.filter(a => a.series === 'vpred').sort((a, b) => a.fps - b.fps);
    const vpredDbCurve = ablations.filter(a => a.series === 'vpred_dbcache').sort((a, b) => a.fps - b.fps);
    if (stepCurve.length > 1) {
      svg += `<polyline points="${stepCurve.map(a => `${sx(a.fps).toFixed(1)},${sy(a.gtDeg).toFixed(1)}`).join(' ')}" fill="none" stroke="#059669" stroke-width="2.3" />`;
    }
    if (vpredCurve.length > 1) {
      svg += `<polyline points="${vpredCurve.map(a => `${sx(a.fps).toFixed(1)},${sy(a.gtDeg).toFixed(1)}`).join(' ')}" fill="none" stroke="#dc2626" stroke-width="2.1" stroke-dasharray="4,2" />`;
    }
    if (vpredDbCurve.length > 1) {
      svg += `<polyline points="${vpredDbCurve.map(a => `${sx(a.fps).toFixed(1)},${sy(a.gtDeg).toFixed(1)}`).join(' ')}" fill="none" stroke="#ea580c" stroke-width="2.0" stroke-dasharray="2,2" />`;
    }

    ablations.forEach(a => {
      const cx = sx(a.fps), cy = sy(a.gtDeg);
      const col = a.series === 'steps' ? '#059669' : (a.series === 'nvfp4' ? '#7c3aed' : (a.series === 'vpred_dbcache' ? '#ea580c' : '#dc2626'));
      const extra = (a.vsBf16MaxDeg != null ? ` · 最差单关节: <b>${fmt(a.vsBf16MaxDeg, 2)}°</b>` : '') + (a.wtGB != null ? `<br/>权重访存: ${fmt(a.wtGB, 2)} GB · 瓶颈: <b>${esc(a.regime || '')}</b>` : '');
      const tip = `<b>${esc(a.label)}</b><br/>延迟 / 帧率: <b>${fmt(a.totalMs, 1)} ms (${fmt(a.fps, 2)} FPS)</b><br/>DiT 耗时: ${fmt(a.ditMs, 1)} ms · 功耗: ${fmt(a.powerW, 1)} W<br/>8窗 GT 双臂: <b>${fmt(a.gtDeg, 2)}°</b> (${fmt(a.gtRad, 4)} rad) · 夹爪: ${fmt(a.gtGrip, 3)}<br/>vs BF16 余弦: <b>${a.cos.toFixed(5)}</b> (偏 ${fmt(a.vsBf16Deg, 2)}°)${extra}<br/>结论: ${esc(a.verdict)}`;
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.8" fill="${col}" stroke="var(--chart-bg)" stroke-width="1.4" data-tip="${esc(tip)}" style="cursor:pointer" />`;
      if (a.tagLabel) {
        const dx = a.labelDx != null ? a.labelDx : 0;
        const dy = a.labelDy != null ? a.labelDy : -8;
        const tx = cx + dx;
        const anchor = a.labelAnchor || (tx > m.l + pw - 50 ? 'end' : (tx < m.l + 45 ? 'start' : 'middle'));
        svg += `<text x="${tx.toFixed(1)}" y="${(cy + dy).toFixed(1)}" text-anchor="${anchor}" font-size="8.4" font-weight="700" fill="${col}">${esc(a.tagLabel)}</text>`;
      }
    });

    svg += `<text x="${m.l + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="10.2" font-weight="600" fill="var(--chart-text)">端到端推理帧率 (FPS，越高越快)</text>`;
    svg += `<text x="14" y="${m.t + ph / 2}" text-anchor="middle" font-size="10.2" font-weight="600" fill="var(--chart-text)" transform="rotate(-90 14 ${m.t + ph / 2})">8 窗 GT 双臂 MAE (°，越低越准)</text>`;
    svg += `</svg>`;
    container.innerHTML = svg;
    bindTooltips(container);
  }

  global.VLACharts = {
    renderFluxOptWaterfallChart,
    renderFluxPerfettoCompareChart,
    renderFluxAblationTradeoffChart,
    renderSoakLatencyChart,
    renderSoakThermalPowerChart,
    renderCpuStepCurveChart,
    renderPowerMemoryStepChart,
    renderSteps12WaterfallChart,
    renderParityChart,
    renderCostStackChart,
    renderSensitivityChart,
    renderRooflineChart,
    renderParetoChart,
    renderLatencyPowerChart,
    renderStageBreakdownChart,
    renderLingbotInternalChart,
    renderRoadmapChart,
    renderBug5012Chart,
    renderMemoryResourceChart,
    renderCpuResourceChart,
    renderEfficiencyChart,
    renderHorizonCurveChart,
    renderSubtaskChart,
    renderJoints14Chart,
    hwColor
  };
})(window);
