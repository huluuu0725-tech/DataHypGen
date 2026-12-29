(() => {
  const stage = document.getElementById("pipeline-flow");
  const svg = document.getElementById("pipeline-svg");
  const play = document.getElementById("pipeline-play");
  const subtitle = document.getElementById("pipeline-update");
  if (!stage || !svg || !play || !subtitle) return;

  const buttons = [...stage.querySelectorAll("[data-pipe-step]")];
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const blue = "#1b4965", teal = "#0d9488", green = "#65a30d", orange = "#f97316", slate = "#64748b";
  const duration = [5200, 5600, 6000, 6200];
  const subtitles = [
    "Stage 1 · Scan raw datasets into a clean, structured Dataset Portrait (variables, scope & anomalies)",
    "Stage 2 · Driven by the Dataset Portrait, cluster papers into datasets, applications and methods to guide five lines of inquiry",
    "Stage 3 · Socratic dual-tree optimization: Dataset → Seeds → Feasibility & Value branches → 3 dimensions each",
    "Stage 4 · Draft proposals for the 5 mature hypotheses and send via conveyor belt for ResourceCheck access check"
  ];

  const clamp = n => Math.max(0, Math.min(1, n));
  const lerp = (a, b, p) => a + (b - a) * p;
  const at = (x, y, body, extra = "") => `<g transform="translate(${x} ${y})" ${extra}>${body}</g>`;
  const label = (x, y, text, size = 13, extra = "") => `<text x="${x}" y="${y}" font-size="${size}" ${extra}>${text}</text>`;
  const header = (num, title) => label(30, 38, `0${num} / ${title}`, 15, 'class="bench-mono" font-weight="700"');
  const ring = (x, y, p, tint = teal) => `<circle cx="${x}" cy="${y}" r="${10 + 26 * p}" opacity="${0.65 * (1 - p)}" fill="none" stroke="${tint}" stroke-width="2"/>`;
  let signalOffset = 0;
  const wire = (p, q, f = 1, tint = "#9db8c5", signal = false) =>
    `<line x1="${p[0]}" y1="${p[1]}" x2="${lerp(p[0], q[0], f)}" y2="${lerp(p[1], q[1], f)}" stroke="${tint}" stroke-width="${signal ? 2.2 : 1.5}" ${signal ? `stroke-dasharray="5 12" stroke-dashoffset="${signalOffset}"` : ""}/>`;
  const curve = (p, q, f = 1, tint = "#9db8c5", signal = false) => {
    const mx = (p[0] + q[0]) / 2;
    const ex = lerp(p[0], q[0], f), ey = lerp(p[1], q[1], f);
    return `<path d="M${p[0]} ${p[1]} C${mx} ${p[1]} ${mx} ${ey} ${ex} ${ey}" fill="none" stroke="${tint}" stroke-width="${signal ? 2.2 : 1.4}" ${signal ? `stroke-dasharray="5 12" stroke-dashoffset="${signalOffset}"` : ""}/>`;
  };

  const doc = (x, y, fill = "#fff", stroke = "#9cb4c2") => at(x, y, `
    <rect width="28" height="36" rx="4" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>
    <path d="M6 10h15M6 16h12M6 22h16M6 28h10" stroke="#6d93a3" stroke-width="1.3" stroke-linecap="round"/>
  `);

  const node = (x, y, r, text, stroke, fill = "#fff", textCol = stroke, extra = "") => at(x, y, `
    <circle r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="2.4"/>
    ${label(0, 4.5, text, r > 20 ? 13 : 11.5, `text-anchor="middle" font-weight="700" style="fill:${textCol}"`)}
  `, extra);

  const database = (x, y, name, tint = blue) => at(x, y, `
    <path d="M-24 0v20c0 8 48 8 48 0V0" fill="#e1edf2" stroke="${tint}" stroke-width="1.6"/>
    <ellipse rx="24" ry="7" fill="#fff" stroke="${tint}" stroke-width="1.6"/>
    <path d="M-24 10c0 8 48 8 48 0" fill="none" stroke="${tint}" opacity=".4"/>
    ${label(0, 40, name, 11, 'text-anchor="middle" font-weight="600"')}
  `);

  const scholar = (x, y) => at(x, y, `
    <ellipse cx="0" cy="3" rx="17" ry="4" fill="#84a6b7" opacity=".25"/>
    <path d="M-8-20l-4 20m20-20 5 20" stroke="${blue}" stroke-width="5" stroke-linecap="round"/>
    <rect x="-14" y="-47" width="28" height="31" rx="8" fill="${blue}"/>
    <path d="M11-39l15 9 12-12" stroke="${blue}" stroke-width="4" fill="none"/>
    <circle cx="43" cy="-47" r="8" fill="#fff" stroke="${teal}" stroke-width="3"/>
    <circle cy="-61" r="15" fill="#f4c9a7"/>
    <path d="M-14-64q2-18 21-13l6 12-11-5-15 8" fill="${blue}"/>
    <path d="M-12-61h9v5h-9zm14 0h9v5H2zm-5 1h5" fill="none" stroke="${blue}" stroke-width="1.5"/>
  `);

  const scenes = [
    // 01: Visual Dataset Profiling -> Portrait
    p => {
      let out = header(1, "Dataset Portrait");

      // Left: Raw multi-layer dataset icon (map grid + table + wave)
      out += at(105, 128, `
        <rect x="10" y="10" width="96" height="96" rx="8" fill="#e2e8f0" stroke="${slate}" stroke-width="1.5"/>
        <rect x="0" y="0" width="96" height="96" rx="8" fill="#fff" stroke="${blue}" stroke-width="2"/>
        <path d="M0 24h96M32 24v72M64 24v72M0 58h96" stroke="#cbd5e1" stroke-width="1.2"/>
        <path d="M10 80 Q28 45 48 66 T86 42" fill="none" stroke="${orange}" stroke-width="2.4" stroke-linecap="round"/>
        <circle cx="86" cy="42" r="4" fill="${orange}"/>
        ${label(48, 128, "Raw Dataset", 12.5, 'text-anchor="middle" font-weight="700"')}
      `);

      // Scanning beam over raw dataset
      const scanY = 128 + ((p * 2.4) % 1) * 96;
      out += `<line x1="98" y1="${scanY}" x2="208" y2="${scanY}" stroke="${teal}" stroke-width="2.5" opacity="0.8"/>`;

      // Center: Scholar + 3 extracted visual tokens (Space/Time, Variables, Anomaly)
      out += scholar(305, 232);
      const tokens = [
        [455, 112, "Scope", blue],
        [455, 182, "Variables", teal],
        [455, 252, "Anomaly", orange]
      ];
      tokens.forEach(([tx, ty, name, col], i) => {
        const tp = clamp(p * 3 - i * 0.22);
        out += wire([348, 182], [tx - 22, ty], tp, col, tp > 0.3);
        if (tp > 0.25) {
          out += node(tx, ty, 20, name[0], col, "#fff", col, `opacity="${clamp((tp - 0.25) * 2)}"`);
          out += label(tx + 28, ty + 4, name, 12, `font-weight="600" fill="${col}" opacity="${clamp((tp - 0.25) * 2)}"`);
        }
      });

      // Right: Clean Portrait Sheet (no wireframe wall of text!)
      const outP = clamp((p - 0.35) * 2.2);
      tokens.forEach(([, ty, , col]) => {
        out += wire([538, ty], [655, 182], outP, col, outP > 0.3);
      });
      if (outP > 0.2) {
        out += at(662, 110, `
          <rect x="4" y="6" width="128" height="148" rx="10" fill="#cbd5e1" opacity="0.35"/>
          <rect width="128" height="148" rx="10" fill="#fff" stroke="${teal}" stroke-width="2.2"/>
          <circle cx="32" cy="34" r="14" fill="#f0fdfa" stroke="${teal}" stroke-width="1.8"/>
          <path d="M25 34l5 5 9-10" fill="none" stroke="${teal}" stroke-width="2.2" stroke-linecap="round"/>
          <path d="M56 28h54M56 40h38" stroke="${blue}" stroke-width="2.4" stroke-linecap="round"/>
          <path d="M18 72h92M18 92h74M18 112h84" stroke="#94a3b8" stroke-width="2.4" stroke-linecap="round"/>
          <rect x="18" y="126" width="60" height="8" rx="4" fill="${teal}" opacity="0.3"/>
          ${label(64, 174, "Dataset Portrait", 12.5, `text-anchor="middle" font-weight="700" fill="${teal}"`)}
        `, `opacity="${clamp((outP - 0.2) * 2)}"`);
        out += ring(726, 184, (p * 2.4) % 1, teal);
      }
      return out + label(30, 340, "Raw multi-modal data → Scanned → Grounded Dataset Portrait", 12.5, 'class="bench-mono"');
    },

    // 02: Data-Driven Clustering -> 5 Candidate Ideas
    p => {
      let out = header(2, "Data-Driven Idea Generation");

      // Left PRIMARY DRIVER: Dataset Portrait node
      out += node(112, 188, 32, "Data", teal, teal, "#fff");
      out += label(112, 238, "Dataset Portrait", 12, `text-anchor="middle" font-weight="700" fill="${teal}"`);
      out += label(112, 254, "(Primary Driver)", 10.5, 'text-anchor="middle" fill="#64748b"');
      out += ring(112, 188, (p * 2.2) % 1, teal);

      // Top SUPPORTING POOL: Literature Pool cylinder (clear of header)
      out += at(415, 62, `
        <path d="M-46 0v22c0 9 92 9 92 0V0" fill="#fff7ed" stroke="${orange}" stroke-width="1.8"/>
        <ellipse rx="46" ry="9" fill="#fff" stroke="${orange}" stroke-width="1.8"/>
        <path d="M-46 11c0 9 92 9 92 0" fill="none" stroke="${orange}" opacity=".4"/>
        ${label(0, 4, "Literature Pool", 11, `text-anchor="middle" font-weight="700" style="fill:${orange}"`)}
      `);

      // Center: 3 Data-Anchored Cluster Hubs
      const clusters = [
        [385, 144, "M", "Methods", blue],
        [385, 210, "D", "Datasets", teal],
        [385, 276, "A", "Applications", orange]
      ];
      const pData = clamp(p * 3);
      clusters.forEach(([cx, cy]) => {
        out += curve([144, 188], [cx - 22, cy], pData, teal, pData > 0.3);
      });

      // Literature papers drop from top pool onto the 3 data-anchored clusters
      const pLit = clamp((p - 0.15) * 2.6);
      if (pLit > 0.05) {
        for (let i = 0; i < 6; i++) {
          const t = (p * 2.0 + i * 0.17) % 1;
          const target = clusters[i % 3];
          const px = lerp(415, target[0], t);
          const py = lerp(92, target[1] - 20, t);
          out += `<rect x="${px - 5}" y="${py - 6}" width="10" height="12" rx="2" fill="#fff7ed" stroke="${orange}" stroke-width="1.2" opacity="${1 - t * 0.4}"/>`;
        }
      }

      clusters.forEach(([cx, cy, code, name, col]) => {
        out += node(cx, cy, 20, code, col, "#fff", col);
        out += label(cx + 28, cy + 4, name, 12, `font-weight="700" fill="${col}"`);
      });

      // Right: 5 Candidate Ideas (clean arc of 5 circular nodes)
      const pIdeas = clamp((p - 0.42) * 2.6);
      const ideaYs = [82, 134, 188, 242, 294];
      if (pIdeas > 0.05) {
        ideaYs.forEach((iy, i) => {
          const tp = clamp(pIdeas * 1.4 - i * 0.1);
          clusters.forEach(([, cy]) => {
            if (i % 3 === clusters.findIndex(c => c[1] === cy) || i === 1) {
              out += curve([478, cy], [670, iy], tp, teal, tp > 0.3);
            }
          });
          if (tp > 0.25) {
            for(let j=-1;j<=1;j++) out+='<circle cx="608" cy="'+(iy+j*10)+'" r="3.8" fill="'+(j===0?teal:'#a9bbb8')+'"/>';
            out += node(692, iy, 19, `I${i + 1}`, teal, "#f0fdfa", teal);
            out += label(720, iy + 4, ["Hidden states","Patterns","Relationships","Discrepancies","Impacts"][i], 11.5, 'font-weight="600" fill="#1b4965"');
          }
        });
      }
      return out + label(30, 340, "Screen candidates within each direction → retain one seed per surviving direction", 12, 'class="bench-mono"');
    },

    // 03: Socratic Dual-Tree Optimization (Dataset -> Seeds -> Dual Branches -> 3 Dimensions Each)
    p => {
      let out = header(3, "Socratic Optimization");

      // Layer 1: Root Dataset
      out += node(76, 188, 26, "Dₐ", blue, "#f0f5f9", blue);
      out += label(76, 230, "Dataset", 11.5, 'text-anchor="middle" font-weight="700"');

      // Layer 2: Seeds
      const ideaYs = [84, 136, 188, 240, 292];
      const pIdeas = clamp(p * 4);
      ideaYs.forEach((iy, i) => {
        const tp = clamp(pIdeas * 1.4 - i * 0.1);
        const active = i === 1;
        const col = active ? teal : "#94a3b8";
        out += curve([102, 188], [218, iy], tp, col, active && tp > 0.3);
        if (tp > 0.15) {
          out += node(236, iy, 17, `I${i + 1}`, col, active ? teal : "#fff", active ? "#fff" : slate, active ? "" : 'opacity="0.72"');
        }
      });

      // Layer 3: Dual Branches per Idea
      const pDual = clamp((p - 0.22) * 3.8);
      if (pDual > 0.05) {
        [84, 188, 240, 292].forEach(iy => {
          [-10, 10].forEach(dy => {
            out += wire([253, iy], [286, iy + dy], pDual, "#cbd5e1", false);
            if (pDual > 0.5) out += `<circle cx="290" cy="${iy + dy}" r="3.5" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.2"/>`;
          });
        });
        const branches = [
          [124, "F", "Feasibility", blue],
          [252, "V", "Value", teal]
        ];
        branches.forEach(([by, code, name, col], i) => {
          const tp = clamp(pDual * 1.4 - i * 0.15);
          out += curve([253, 136], [378, by], tp, col, tp > 0.25);
          if (tp > 0.2) {
            out += node(398, by, 20, code, col, "#fff", col);
            out += label(398, by + 34, name, 11, `text-anchor="middle" font-weight="700" fill="${col}"`);
          }
        });
      }

      // Layer 4: 3 Dimensions under each branch (clean dots + labels, NO wireframe boxes!)
      const pDims = clamp((p - 0.45) * 3.6);
      const dims = [
        [78, "Analysis coherence", blue, 124],
        [124, "Mechanism soundness", blue, 124],
        [170, "Claim defensibility", blue, 124],
        [208, "Novelty frontier", teal, 252],
        [252, "Discovery leverage", teal, 252],
        [296, "Combination essentiality", teal, 252]
      ];
      if (pDims > 0.05) {
        dims.forEach(([dy, name, col, by], i) => {
          const tp = clamp(pDims * 1.5 - (i % 3) * 0.12);
          out += curve([418, by], [548, dy], tp, col, tp > 0.35);
          if (tp > 0.25) {
            out += `<circle cx="556" cy="${dy}" r="6" fill="#fff" stroke="${col}" stroke-width="2.2"/>`;
            out += label(570, dy + 4, name, 11.5, `font-weight="600" fill="${col}"`);
          }
        });
      }

      // Layer 5: Converge into Selected Hypotheses stack
      const pEnd = clamp((p - 0.72) * 3.8);
      if (pEnd > 0.05) {
        dims.forEach(([dy, , col]) => {
          out += curve([717, dy], [755, 188], pEnd, col, true);
        });
        if (pEnd > 0.35) {
          for (let i = 0; i < 5; i++) out += doc(768 + i * 3, 174 - i * 4, "#f0fdfa", teal);
          out += label(788, 232, "Selected", 12, `text-anchor="middle" font-weight="700" fill="${teal}"`);
          out += label(788, 247, "Hypotheses ✓", 11, `text-anchor="middle" font-weight="600" fill="${blue}"`);
          out += ring(784, 188, (p * 2.5) % 1, teal);
        }
      }
      return out + label(30, 340, "Dataset → Seeds → Dual Branches (Feasibility & Value) → 3 Dimensions Each", 12, 'class="bench-mono"');
    },

    // 04: Seated Scholar Drafting -> Conveyor Belt -> ResourceCheck Auditor + DB Cylinders
    p => {
      let out = header(4, "Resource Verification");

      // Stack of 5 mature hypotheses on desk
      for (let i = 0; i < 5; i++) out += doc(48 + i * 3, 214 - i * 4, "#f0fdfa", teal);
      out += label(68, 272, "Selected", 11, `text-anchor="middle" font-weight="700" fill="${blue}"`);

      // Seated scholar at computer desk
      out += at(122, 196, `
        <rect x="0" y="34" width="128" height="8" rx="3" fill="#94a3b8"/>
        <rect x="14" y="42" width="6" height="32" fill="#64748b"/>
        <rect x="108" y="42" width="6" height="32" fill="#64748b"/>
        <rect x="16" y="-2" width="24" height="34" rx="7" fill="${blue}"/>
        <circle cx="28" cy="-16" r="13" fill="#f4c9a7"/>
        <path d="M15-19q2-15 19-11l5 10-10-4-13 7" fill="${blue}"/>
        <path d="M34 10l22 14h16" stroke="${blue}" stroke-width="4" stroke-linecap="round" fill="none"/>
        <rect x="64" y="-8" width="52" height="34" rx="4" fill="#0b192c" stroke="${blue}" stroke-width="2"/>
        <rect x="68" y="-4" width="44" height="26" rx="2" fill="#e6fffa"/>
        <path d="M73 3h26M73 9h34M73 15h20" stroke="${teal}" stroke-width="2"/>
        <rect x="86" y="26" width="8" height="8" fill="#64748b"/>
      `);
      out += label(186, 290, "Write Proposals", 11.5, `text-anchor="middle" font-weight="700" fill="${blue}"`);

      // Conveyor belt
      out += at(262, 224, `
        <rect width="320" height="22" rx="11" fill="#e2e8f0" stroke="${blue}" stroke-width="1.8"/>
        ${[0, 1, 2, 3, 4, 5].map(i => `<circle cx="${24 + i * 54}" cy="11" r="6" fill="#fff" stroke="#64748b" stroke-width="1.5"/>`).join("")}
        ${[0, 1, 2, 3, 4].map(i => `<path d="M${((p * 260 + i * 64) % 290) + 14} 7l5 4-5 4" fill="none" stroke="${teal}" stroke-width="1.6" stroke-linecap="round"/>`).join("")}
      `);
      out += label(422, 266, "Data requirements", 11, 'text-anchor="middle" class="bench-mono"');

      // Moving proposal sheets
      for (let i = 0; i < 3; i++) {
        const t = (p * 1.35 + i * 0.33) % 1;
        out += doc(lerp(258, 560, t), 186 - (t < 0.12 ? 14 * Math.sin((t / 0.12) * Math.PI) : 0), "#fff", teal);
      }

      // Second scholar checking against clean Database Cylinders (NO wireframe text box!)
      out += scholar(636, 245);
      const dbs = [
        [758, 102, "Earth Engine"],
        [846, 102, "NASA CMR"],
        [758, 188, "OpenStreetMap"],
        [846, 188, "Planetary Comp."]
      ];
      dbs.forEach(([dx, dy, name]) => {
        out += wire([682, 196], [dx - 26, dy + 10], 1, teal, true);
        out += database(dx, dy, name, teal);
      });
      out += at(802, 276, `
        <rect x="-72" y="-15" width="144" height="30" rx="15" fill="#d4eee6"/>
        ${label(0, 5, "ResourceCheck · data access", 12, `text-anchor="middle" font-weight="700" fill="${teal}"`)}
      `);
      out += ring(679, 198, (p * 2.4) % 1, teal);

      return out + label(30, 340, "Selected Hypotheses → Draft Proposals → Verify data requirements", 12, 'class="bench-mono"');
    }
  ];

  const grid = `<defs><pattern id="pipe-grid" width="19" height="19" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".75" fill="#b9cbd7"/></pattern></defs><rect width="920" height="370" fill="url(#pipe-grid)"/>`;
  svg.innerHTML = grid + '<g id="pipeline-art"></g>';
  const art = document.getElementById("pipeline-art");
  let index = 0, elapsed = 0, previous, running = !reduced, visible = true, frameId;

  const sync = () => {
    subtitle.textContent = subtitles[index];
    buttons.forEach((button, i) => {
      if (i === index) button.setAttribute("aria-current", "step");
      else button.removeAttribute("aria-current");
    });
    stage.dataset.paused = String(!running);
    play.textContent = running ? "Ⅱ Pause" : "▶ Auto demo";
  };

  const render = () => {
    signalOffset = reduced ? 0 : -elapsed * 0.025;
    art.innerHTML = scenes[index](clamp(elapsed / duration[index]));
  };

  const tick = now => {
    frameId = undefined;
    if (!running || !visible) return;
    elapsed += previous === undefined ? 0 : Math.min(now - previous, 70);
    previous = now;
    if (elapsed >= duration[index]) {
      elapsed -= duration[index];
      index = (index + 1) % scenes.length;
      sync();
    }
    render();
    frameId = requestAnimationFrame(tick);
  };

  const resume = () => {
    previous = undefined;
    if (running && visible && frameId === undefined) frameId = requestAnimationFrame(tick);
  };

  play.addEventListener("click", () => { running = !running; sync(); resume(); });
  document.getElementById("pipeline-replay").addEventListener("click", () => {
    index = 0; elapsed = 0; running = true; sync(); render(); resume();
  });
  buttons.forEach((button, i) => button.addEventListener("click", () => {
    index = i; elapsed = reduced || !running ? duration[i] * 0.91 : 0; sync(); render(); resume();
  }));

  new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting;
    if (visible) resume();
    else { cancelAnimationFrame(frameId); frameId = undefined; }
  }).observe(stage);

  if (reduced) elapsed = duration[0] * 0.91;
  sync();
  render();
  resume();
})();
