(() => {
  const data = window.GLOBAL_EVOLUTION?.nodes;
  const rootEl = document.getElementById("hypothesis-theater");
  if (!data || !rootEl) return;

  const byId = new Map(data.map(n => [n.id, n]));
  const getAncestor = (node, pred) => {
    let cur = node;
    while (cur) {
      if (pred(cur)) return cur;
      cur = cur.parent != null ? byId.get(cur.parent) : null;
    }
    return null;
  };

  const chainsMap = new Map();
  const selectionByRoot = new Map();

  for (const node of data) {
    if (node.kind === "selection" || (node.kind === "version" && node.state === "selected")) {
      const v0 = getAncestor(node, n => n.kind === "version" && n.details?.Version === "V0");
      if (v0) selectionByRoot.set(v0.id, node);
    }
    if (node.kind !== "version" || !node.details?.Version) continue;
    const v0 = getAncestor(node, n => n.kind === "version" && n.details?.Version === "V0");
    if (!v0) continue;
    if (!chainsMap.has(v0.id)) chainsMap.set(v0.id, []);
    chainsMap.get(v0.id).push(node);
  }

  const parseVer = v => {
    const m = String(v || "").match(/(\d+)/);
    return m ? Number(m[1]) : 99;
  };

  const chains = [];
  for (const [v0Id, versions] of chainsMap.entries()) {
    versions.sort((a, b) => parseVer(a.details.Version) - parseVer(b.details.Version));
    const uniq = [];
    const seenV = new Set();
    for (const v of versions) {
      if (!seenV.has(v.details.Version)) {
        seenV.add(v.details.Version);
        uniq.push(v);
      }
    }
    if (uniq.length < 2) continue;

    const v0 = byId.get(v0Id);
    const ds = getAncestor(v0, n => n.kind === "dataset");
    const sel = selectionByRoot.get(v0Id);

    const fvs = uniq.map(v => v.details?.FV?.fv_product).filter(x => typeof x === "number");
    const v0FV = typeof uniq[0].details?.FV?.fv_product === "number" ? uniq[0].details?.FV?.fv_product : 0;
    const maxFV = fvs.length ? Math.max(...fvs) : v0FV;
    const netGain = Math.max(0, maxFV - v0FV);

    // Count rounds with genuine FV gain AND recorded content updates on the parent revision node
    let breakthroughs = 0;
    let contentUpdateRounds = 0;
    for (let i = 1; i < uniq.length; i++) {
      const prevFv = uniq[i - 1].details?.FV?.fv_product ?? 0;
      const curFv = uniq[i].details?.FV?.fv_product ?? 0;
      const parentRev = byId.get(uniq[i].parent);
      const applied = parentRev?.kind === "revision" ? (parentRev.details?.["Applied field updates"] || []) : [];
      if (applied.length > 0) contentUpdateRounds++;
      if (curFv - prevFv > 0.015 && applied.length > 0) breakthroughs++;
    }

    // Require real content updates so every selected case clearly shows what changed
    if (contentUpdateRounds === 0) continue;

    const comeback = (v0FV > 0 && v0FV < 0.65 && maxFV >= 0.70) ? 0.35 : 0;
    const effectiveScore = netGain * 100 + comeback * 100 + breakthroughs * 10 + contentUpdateRounds * 6 + (sel ? 6 : 0);

    const dsShort = (ds?.label || "Dataset").slice(0, 26);
    const gainTag = netGain > 0.005 ? `+${netGain.toFixed(2)} FV` : `${uniq.length}v`;

    chains.push({
      id: v0Id,
      dataset: ds?.label || "Dataset",
      paradigm: v0.details?.Paradigm || "Hypothesis",
      title: `${dsShort} · ${v0.details?.Paradigm || "Hypothesis"} (${gainTag}, ${uniq.length}v)`,
      versions: uniq,
      selectedNode: sel,
      netGain,
      score: effectiveScore
    });
  }

  chains.sort((a, b) => b.score - a.score);
  const topChains = chains.slice(0, 12);
  if (!topChains.length) return;

  const selectEl = document.getElementById("theater-case");
  const playBtn = document.getElementById("theater-play");
  const prevBtn = document.getElementById("theater-prev");
  const nextBtn = document.getElementById("theater-next");
  const timelineEl = document.getElementById("theater-timeline");
  const radarSvg = document.getElementById("theater-radar");
  const metricsEl = document.getElementById("theater-metrics");
  const contentEl = document.getElementById("theater-content");

  topChains.forEach((c, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = c.title;
    selectEl.appendChild(opt);
  });

  const axes = [
    ["idea_operational_coherence", "Coherence"],
    ["mechanism_soundness", "Mechanism"],
    ["claim_defensibility", "Defensibility"],
    ["novelty_frontier", "Novelty"],
    ["discovery_leverage", "Leverage"],
    ["combination_essentiality", "Essentiality"]
  ];

  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[c]);

  const trimAt = (s, max = 145) => {
    const clean = String(s || "").replace(/\s+/g, " ").trim();
    if (clean.length <= max) return clean;
    const cut = clean.slice(0, max);
    const sp = cut.lastIndexOf(" ");
    return (sp > max * 0.6 ? cut.slice(0, sp) : cut) + "…";
  };

  const highlightTerms = raw => {
    let html = esc(raw);
    html = html.replace(/&#39;([^&#]{2,42})&#39;/g, '<mark class="tc-var">$1</mark>');
    html = html.replace(/\b([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)\b/g, '<mark class="tc-var">$1</mark>');
    return html;
  };

  const extractTakeaways = reason => {
    const sents = String(reason || "")
      .replace(/\s+/g, " ")
      .split(/(?<=[.!?])\s+/)
      .map(s => s.trim())
      .filter(Boolean);
    if (!sents.length) return [];
    const used = new Set();
    const out = [];
    const pushItem = (tag, cls, idx, max = 145) => {
      if (idx < 0 || used.has(idx)) return;
      used.add(idx);
      out.push({ tag, cls, text: trimAt(sents[idx], max) });
    };
    pushItem("FIX", "fix", 0, 150);
    const sigIdx = sents.findIndex((s, i) => !used.has(i) && /falsif|signal|test|interact|contrast|observable|control/i.test(s));
    pushItem("SIGNAL", "sig", sigIdx, 140);
    const scpIdx = sents.findIndex((s, i) => !used.has(i) && /scope|constrain|limit|although|however|preserved|intact/i.test(s));
    pushItem("SCOPE", "scp", scpIdx, 130);
    return out;
  };

  const fmt = n => typeof n === "number" ? n.toFixed(3) : "—";

  // Extract human-readable text from structured Idea fields
  const formatFieldVal = (field, val) => {
    if (val == null) return "";
    if (typeof val === "string") return val;
    if (typeof val === "object" && !Array.isArray(val)) {
      if (field === "core_hypothesis") {
        return [val.directional_statement, val.proxy_or_inference_claim].filter(Boolean).join(" — ");
      }
      if (field === "theoretical_mechanism") {
        return val.mechanism_chain || "";
      }
      if (field === "computability_and_falsifiability") {
        const parts = [];
        if (val.mechanism_relevant_contrast) parts.push(`Contrast: ${val.mechanism_relevant_contrast}`);
        if (val.falsification_condition) parts.push(`Falsification: ${val.falsification_condition}`);
        return parts.join(" | ") || val.observable_variable || "";
      }
      if (field === "data_synergy_and_gap") {
        return val.synergy_opportunity || "";
      }
      if (field === "novelty_constraints_and_value") {
        return val.system_value || "";
      }
      return Object.entries(val)
        .map(([k, v]) => `${k.replaceAll("_", " ")}: ${typeof v === "string" ? v : JSON.stringify(v)}`)
        .join(" · ");
    }
    return String(val);
  };

  let chainIdx = 0;
  let stepIdx = 0;
  let timer = null;
  let currentVals = axes.map(() => 0);
  let rafId = null;

  const renderRadar = (targetVals, baseVals) => {
    const cx = 135, cy = 122, r = 82;
    const angle = i => -Math.PI / 2 + (i * 2 * Math.PI) / axes.length;
    const pt = (i, val) => [
      cx + Math.cos(angle(i)) * r * val,
      cy + Math.sin(angle(i)) * r * val
    ];

    let grid = "";
    [0.25, 0.5, 0.75, 1].forEach(lv => {
      const pts = axes.map((_, i) => pt(i, lv).map(n => n.toFixed(1)).join(",")).join(" ");
      grid += `<polygon points="${pts}" fill="none" stroke="#E2E8F0" stroke-width="${lv === 1 ? 1.4 : 1}" stroke-dasharray="${lv === 1 ? "" : "2,2"}"/>`;
    });
    axes.forEach(([, label], i) => {
      const [x, y] = pt(i, 1);
      const [lx, ly] = pt(i, 1.22);
      grid += `<line x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" stroke="#E2E8F0" stroke-width="1"/>`;
      grid += `<text x="${lx.toFixed(1)}" y="${(ly + 3).toFixed(1)}" text-anchor="middle" fill="#475569" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="600">${label}</text>`;
    });

    const basePts = baseVals.map((v, i) => pt(i, v).map(n => n.toFixed(1)).join(",")).join(" ");
    const curPts = targetVals.map((v, i) => pt(i, v).map(n => n.toFixed(1)).join(",")).join(" ");
    const dots = targetVals.map((v, i) => {
      const [x, y] = pt(i, v);
      return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.8" fill="#0D9488" stroke="#fff" stroke-width="1.5"/>`;
    }).join("");

    radarSvg.innerHTML = `${grid}
      <polygon points="${basePts}" fill="rgba(100,116,139,0.12)" stroke="#64748B" stroke-width="1.5" stroke-dasharray="4,3"/>
      <polygon points="${curPts}" fill="rgba(13,148,136,0.20)" stroke="#0D9488" stroke-width="2.2"/>
      ${dots}`;
  };

  const animateRadarTo = (targetVals, baseVals) => {
    cancelAnimationFrame(rafId);
    const startVals = [...currentVals];
    const t0 = performance.now();
    const dur = 420;
    const tick = now => {
      const p = Math.min(1, (now - t0) / dur);
      const ease = 1 - Math.pow(1 - p, 3);
      currentVals = startVals.map((s, i) => s + (targetVals[i] - s) * ease);
      renderRadar(currentVals, baseVals);
      if (p < 1) rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
  };

  const render = () => {
    const chain = topChains[chainIdx];
    const ver = chain.versions[stepIdx];
    const prevVer = stepIdx > 0 ? chain.versions[stepIdx - 1] : null;
    const v0 = chain.versions[0];
    const total = chain.versions.length;

    // 1. Timeline stepper
    const pct = total > 1 ? (stepIdx / (total - 1)) * 100 : 100;
    timelineEl.innerHTML = `
      <div class="theater-track"><div class="theater-track-fill" style="width:${pct}%"></div></div>
      <div class="theater-steps">
        ${chain.versions.map((v, i) => {
          const isCur = i === stepIdx;
          const isDone = i < stepIdx;
          const isSel = v.state === "selected";
          const fv = v.details?.FV?.fv_product;
          const pFv = i > 0 ? chain.versions[i - 1].details?.FV?.fv_product : null;
          const stepUp = (fv != null && pFv != null && fv - pFv > 0.01);
          return `<button type="button" class="t-step ${isCur ? "active" : ""} ${isDone ? "done" : ""}" data-step="${i}">
            <span class="t-dot">${isSel ? "★" : i + 1}</span>
            <span class="t-ver">${esc(v.details.Version)}</span>
            <span class="t-fv">${fv != null ? "FV " + fv.toFixed(2) : ""}${stepUp ? " ↑" : ""}</span>
          </button>`;
        }).join("")}
      </div>`;

    timelineEl.querySelectorAll("[data-step]").forEach(btn => {
      btn.addEventListener("click", () => {
        stopPlay();
        stepIdx = Number(btn.dataset.step);
        render();
      });
    });

    // 2. Radar
    const baseVals = axes.map(([k]) => Number(v0.details?.FV?.[k] ?? 0));
    const targetVals = axes.map(([k]) => Number(ver.details?.FV?.[k] ?? 0));
    const prevVals = prevVer ? axes.map(([k]) => Number(prevVer.details?.FV?.[k] ?? 0)) : targetVals;
    animateRadarTo(targetVals, baseVals);

    // 3. Metrics, 6-Axis Delta Bars & Gates
    const fv = ver.details?.FV || {};
    const v0Prod = v0.details?.FV?.fv_product;
    const delta = (fv.fv_product != null && v0Prod != null) ? fv.fv_product - v0Prod : null;
    const stepDelta = (fv.fv_product != null && prevVer?.details?.FV?.fv_product != null)
      ? fv.fv_product - prevVer.details.FV.fv_product : null;
    const acc = ver.details?.Acceptance || {};
    const gates = [
      ["I_dir", "Directional", acc.directional_sign_consistent],
      ["I_chain", "Coherent", acc.idea_fields_coherent],
      ["I_contrast", "Contrast", acc.discriminating_contrast_updated]
    ];

    const improvedAxes = [];
    const axisRows = axes.map(([key, label], i) => {
      const cur = targetVals[i];
      const dPrev = stepIdx > 0 ? cur - prevVals[i] : 0;
      if (dPrev > 0.005) improvedAxes.push(`${label} (+${dPrev.toFixed(2)})`);
      const dCls = dPrev > 0.005 ? "up" : dPrev < -0.005 ? "down" : "";
      const dText = Math.abs(dPrev) > 0.005
        ? `${dPrev > 0 ? "↑ +" : "↓ "}${dPrev.toFixed(2)}`
        : "—";
      return `<div class="ax-row ${dCls}">
        <span class="ax-name">${label}</span>
        <div class="ax-track"><div class="ax-fill" style="width:${(cur * 100).toFixed(1)}%"></div></div>
        <span class="ax-val">${cur.toFixed(2)}</span>
        <span class="ax-delta ${dCls}">${dText}</span>
      </div>`;
    }).join("");

    metricsEl.innerHTML = `
      <div class="tm-score-row">
        <div class="tm-box"><span>Feasibility</span><strong>${fmt(fv.feasibility)}</strong></div>
        <div class="tm-box"><span>Value</span><strong>${fmt(fv.value)}</strong></div>
        <div class="tm-box main">
          <span>FV Product</span>
          <strong>${fmt(fv.fv_product)}</strong>
          ${delta != null && stepIdx > 0 ? `<em class="tm-delta ${delta >= 0 ? "pos" : "neg"}">${delta >= 0 ? "+" : ""}${delta.toFixed(3)} vs V₀</em>` : ""}
        </div>
      </div>
      <div class="ax-list">${axisRows}</div>
      <div class="tm-gates">
        ${gates.map(([code, name, val]) => {
          const st = val === true ? "pass" : val === false ? "fail" : "na";
          const txt = val === true ? "Pass" : val === false ? "Fail" : "N/A";
          return `<span class="tm-gate ${st}"><i class="tm-gdot"></i>${code} · ${name}: ${txt}</span>`;
        }).join("")}
      </div>`;

    // 4. Content: Pull real Applied field updates & Acceptance reason from parent revision node
    const parentRev = byId.get(ver.parent);
    const appliedUpdates = parentRev?.kind === "revision" ? (parentRev.details?.["Applied field updates"] || []) : [];
    const acceptanceReason = (parentRev?.kind === "revision" ? parentRev.details?.Acceptance?.reason : null)
      || ver.details?.Acceptance?.reason || "";

    const idea = ver.details?.Idea || {};
    const rq = idea.research_question || ver.details?.["Screening record"]?.research_question || "—";
    const hyp = idea.core_hypothesis?.directional_statement || "";
    const fals = idea.computability_and_falsifiability?.falsification_condition || "";

    const qRound = (ver.details?.Questioning?.length ? ver.details.Questioning[0] : prevVer?.details?.Questioning?.[0]);
    const qNodes = qRound?.socratic_dual_tree?.new_nodes || [];
    const topQ = qNodes[0];

    const takeaways = extractTakeaways(acceptanceReason);
    const breakthroughBanner = stepIdx > 0 ? `
      <div class="tc-breakthrough tc-fade">
        <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;width:100%;">
          <span class="tc-bt-tag">${esc(prevVer.details.Version)} → ${esc(ver.details.Version)}</span>
          <span class="tc-bt-text">
            ${stepDelta != null && Math.abs(stepDelta) > 0.001 ? `FV <b>${stepDelta >= 0 ? "+" : ""}${stepDelta.toFixed(3)}</b>` : "Score maintained"}
            ${improvedAxes.length ? ` · Improved: <b>${esc(improvedAxes.join(", "))}</b>` : ""}
          </span>
        </div>
        ${takeaways.length ? `
          <ul class="tc-takeaways">
            ${takeaways.map(t => `<li class="tc-takeaway"><span class="tc-tag ${t.cls}">${t.tag}</span><span>${highlightTerms(t.text)}</span></li>`).join("")}
          </ul>` : ""}
      </div>` : "";

    const contentChangesHtml = appliedUpdates.length ? `
      <div class="tc-changes-wrap tc-fade">
        <div class="tc-spot-head">Content Evolution in ${esc(ver.details.Version)} (${appliedUpdates.length} fields updated)</div>
        ${appliedUpdates.slice(0, 2).map(upd => {
          const bTxt = trimAt(formatFieldVal(upd.field, upd.before), 210);
          const aTxt = trimAt(formatFieldVal(upd.field, upd.after), 230);
          return `<div class="tc-change-card">
            <span class="tc-change-field">${esc(upd.field.replaceAll("_", " "))}</span>
            <div class="tc-change-cols">
              <div class="tc-before"><em>Before (${esc(prevVer?.details?.Version || "Prev")})</em><p>${highlightTerms(bTxt)}</p></div>
              <div class="tc-after"><em>After (${esc(ver.details.Version)})</em><p>${highlightTerms(aTxt)}</p></div>
            </div>
          </div>`;
        }).join("")}
      </div>` : "";

    contentEl.innerHTML = `
      ${breakthroughBanner}
      ${contentChangesHtml}
      <div class="tc-block tc-fade">
        <div class="tc-head">
          <span class="tc-badge">${esc(ver.details.Version)}</span>
          <span class="tc-meta">${esc(chain.paradigm)} · ${esc(chain.dataset)}</span>
        </div>
        <h4>Current Research Question</h4>
        <p class="tc-rq">${highlightTerms(rq)}</p>
        ${hyp ? `<p class="tc-sub"><b>Core Hypothesis:</b> ${highlightTerms(hyp)}</p>` : ""}
        ${fals ? `<p class="tc-sub"><b>Falsification:</b> ${highlightTerms(fals)}</p>` : ""}
      </div>
      ${topQ ? `
      <div class="tc-critique tc-fade">
        <div class="tc-crit-head">Socratic Critique · <b>${esc(topQ.dimension || "axis")}</b> (${esc(topQ.side || "probe")})</div>
        <p>${highlightTerms(trimAt(topQ.question || "", 240))}</p>
      </div>` : ""}
      ${stepIdx === 0 ? `<div class="tc-note tc-fade">Initial V₀ draft — click Next or Auto-Evolve to see how Socratic critiques rewrite the hypothesis and raise FV.</div>` : ""}
    `;

    prevBtn.disabled = stepIdx === 0;
    nextBtn.disabled = stepIdx >= total - 1;
  };

  const stopPlay = () => {
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
    playBtn.textContent = "▶ Auto-Evolve";
    playBtn.classList.remove("playing");
  };

  playBtn.addEventListener("click", () => {
    if (timer) {
      stopPlay();
      return;
    }
    const chain = topChains[chainIdx];
    if (stepIdx >= chain.versions.length - 1) stepIdx = 0;
    render();
    playBtn.textContent = "Ⅱ Pause Evolution";
    playBtn.classList.add("playing");
    timer = setInterval(() => {
      const c = topChains[chainIdx];
      if (stepIdx < c.versions.length - 1) {
        stepIdx++;
        render();
      } else {
        stopPlay();
      }
    }, 2400);
  });

  prevBtn.addEventListener("click", () => {
    stopPlay();
    if (stepIdx > 0) { stepIdx--; render(); }
  });

  nextBtn.addEventListener("click", () => {
    stopPlay();
    const c = topChains[chainIdx];
    if (stepIdx < c.versions.length - 1) { stepIdx++; render(); }
  });

  selectEl.addEventListener("change", () => {
    stopPlay();
    chainIdx = Number(selectEl.value);
    stepIdx = 0;
    render();
  });

  render();
})();
