const byId = id => document.getElementById(id);
const html = (id, content) => { byId(id).innerHTML = content; };
const rows = (labels, values) => labels.map((label, i) => `<div class="row"><b>${label}</b><span>${values[i]}</span></div>`).join("");
const tabs = (id, labels, initial, onSelect) => {
  const container = byId(id);
  html(id, labels.map(label => `<button type="button" aria-pressed="false">${label}</button>`).join(""));
  const buttons = Array.from(container.children);
  const select = index => {
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", i === index));
    onSelect(index);
  };
  buttons.forEach((button, i) => button.addEventListener("click", () => select(i)));
  select(initial);
  return select;
};

const treeStages = [
  [["Dataset → seed hypothesis", "Paired wildfire masks reveal uneven growth. Does weather explain it?"]],
  [["Feasibility", "Build a growth target from paired fire masks"], ["Value", "Test whether ERC adds information beyond the initial mask"]],
  [["Refined branch", "Stratify by starting size"], ["Pruned branch", "Aggregate growth obscures the effect of initial fire size"]],
  [["Converged hypothesis", "Higher ERC tracks next-day expansion within starting-size strata"]]
];
const updateTree = index => {
  const tree = byId("hypothesis_tree");
  if (tree) {
    Array.from(tree.children).forEach((layer, i) => {
      const newlyVisible = layer.dataset.state === "pending" && i <= index;
      layer.dataset.state = i < index ? "past" : i === index ? "current" : "pending";
      layer.toggleAttribute("inert", i > index);
      layer.classList.toggle("growing", newlyVisible);
    });
    tree.querySelectorAll("[data-critic]").forEach(score => {
      score.textContent = DATA.rounds[index].scores[Number(score.dataset.critic)].toFixed(2);
    });
    tree.querySelectorAll("[data-evidence]").forEach(evidence => {
      evidence.textContent = DATA.rounds[index].evidence[Number(evidence.dataset.evidence)];
    });
    byId("tree_progress").textContent = DATA.rounds[index].label + " · " + (index + 1) + " / " + DATA.rounds.length;
    byId("tree_back").disabled = index === 0;
    byId("tree_next").disabled = index === DATA.rounds.length - 1;
  }
};
const syncPlay = playing => {
  const label = playing ? "Ⅱ Pause" : "▶ Play";
  byId("play").textContent = label;
  if (byId("tree_play")) byId("tree_play").textContent = playing ? label : "▶ Grow tree";
};
html("pipeline_steps", DATA.stages.map(([name, text], i) => `<article class="panel"><span class="kicker">Stage 0${i + 1}</span><h3>${name}</h3><p>${text}</p></article>`).join(""));
tabs("screen_stages", ["1 · Generate batch", "2 · Screen within type", "3 · Mature & check"], 0, stage => {
  const candidates = DATA.screening.map(([name, reason, decision, resource], i) => ({
    name, reason, decision, resource, type: DATA.types[Math.floor(i / 2)][0]
  }));
  const retained = candidates.filter(candidate => candidate.decision === "Retain");
  const visible = stage === 2 ? retained : candidates;
  const captions = [
    `${candidates.length} candidates across five inquiry types · two per type in this illustrative batch.`,
    `${retained.length} retained · compare data support and falsification within each type.`,
    `${retained.filter(item => item.resource === "Pass").length} pass the simulated ResourceCheck · open cases return for revision.`
  ];
  html("screening", `<p class="note">${captions[stage]}</p><div class="screen-list">${visible.map(item => `<article><small>${item.type}</small><b>${item.name}</b>${stage ? `<span class="note">${item.reason}</span><strong class="screen-status ${item.decision === "Screen out" || item.resource === "Open" && stage === 2 ? "screen-open" : ""}">${stage === 1 ? item.decision : item.resource}</strong>` : ""}</article>`).join("")}</div>`);
});
html("measured_results", `<figure class="measured"><figcaption><h3>Measured comparison across 69 shared tasks</h3><p class="note">Reported combined means from the repository evaluation. Idea quality and validation design are scored out of 100. ResourceCheck is the first-round pass rate.</p></figcaption><div class="results-scroll" tabindex="0" role="region" aria-label="Measured comparison table"><table><thead><tr><th scope="col">Method</th><th scope="col">Idea quality</th><th scope="col">Validation design</th><th scope="col">ResourceCheck</th></tr></thead><tbody>${DATA.comparison.map(([method,quality,design,pass]) => `<tr><th scope="row">${method}</th><td>${quality.toFixed(2)}</td><td>${design.toFixed(2)}</td><td>${pass}%</td></tr>`).join("")}</tbody></table></div><a class="source" href="../experiments/paper_experiments/evaluation_summary_report.md">Evaluation report and protocol ↗</a></figure>`);
tabs("types", DATA.types.map(type => type[0]), 0, index => {
  const values = DATA.types[index].slice(1);
  html("claim", `<div class="two animate"><div class="panel"><h3>Core claim</h3>${rows(DATA.fields.slice(0, 3), values.slice(0, 3))}</div><div class="panel"><h3>Auxiliary fields</h3>${rows(DATA.fields.slice(3), values.slice(3))}</div></div>`);
});

let roundIndex = 0;
let timer;
const stop = () => {
  window.clearInterval(timer);
  timer = undefined;
  syncPlay(false);
};
const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
const fmt = number => number.toFixed(3);
const showRound = index => {
  roundIndex = index;
  updateTree(index);
  const current = DATA.rounds[index];
  const previous = DATA.rounds[index - 1];
  const f = mean(current.scores.slice(0, 3));
  const v = mean(current.scores.slice(3));
  const critiques = (start, end) => DATA.critics.slice(start, end).map(([label, question], offset) => {
    const i = start + offset;
    return `<details><summary>${label} <strong class="mono">${current.scores[i].toFixed(2)}</strong></summary><p><b>Critic</b> · ${question}</p><p><b>Evidence replay</b> · ${current.evidence[i]}</p></details>`;
  }).join("");
  const gates = ["I_dir · Direction consistency", "I_chain · Logical chain", "I_contrast · Discriminative control"].map((gate, i) => `<span class="gate ${current.gates[i] ? "pass" : ""}">${gate} · ${current.gates[i] ? "Pass" : "Open"}</span>`).join("");
  html("sim", `<div class="two animate"><article class="panel"><span class="kicker">Illustrative replay · 0 / .25 / .50 / .75 / 1</span><h3>Feasibility</h3>${critiques(0, 3)}<br><h3>Value</h3>${critiques(3, 6)}</article><article class="panel"><span class="kicker">Feasibility × Value</span><div class="score">${fmt(f * v)}</div><p class="mono">FV = mean(A_f) × mean(A_v)<br>${fmt(f)} × ${fmt(v)} = ${fmt(f * v)}</p><h3>Semantic gates</h3>${gates}</article></div><article class="panel"><h3>Atomic revision</h3><p class="note">${previous ? previous.label + " → " + current.label + " · rose: previous · teal: current" : "Initial claim · select Iteration 1 to see the first revision."}</p>${rows(DATA.fields.slice(0, 3), current.claim.map((value, i) => previous ? `<del>${previous.claim[i]}</del><ins>${value}</ins>` : value))}</article>`);
};
const selectRound = tabs("rounds", DATA.rounds.map(round => round.label), 0, showRound);
byId("rounds").addEventListener("click", stop);
const togglePlayback = () => {
  if (timer !== undefined) { stop(); return; }
  if (roundIndex === DATA.rounds.length - 1) selectRound(0);
  syncPlay(true);
  timer = window.setInterval(() => {
    selectRound(roundIndex + 1);
    if (roundIndex === DATA.rounds.length - 1) stop();
  }, 3800);
};
byId("play").addEventListener("click", togglePlayback);
tabs("paradigm", ["Question-driven", "Data-driven"], 1, index => {
  if (!index) {
    stop();
    html("flow", '<div class="flow-path animate traditional"><b>Research question</b><span>→</span><b>Scientific hypothesis</b><span>→</span><b>Search for data</b><span>→</span><b>Analysis</b></div>');
    return;
  }
  const edges = [
    "",
    '<path d="M50 0 C50 19 25 7 25 32 M50 0 C50 19 75 7 75 32"/>',
    '<path d="M25 0 V32"/><path class="cut" d="M75 0 V32"/>',
    '<path d="M25 0 V32"/>'
  ];
  const dimensions = branch => {
    const start = branch * 3;
    return `<ul class="tree-dimensions">${DATA.critics.slice(start, start + 3).map(([label, question], i) => `<li><details><summary>${label} <output data-critic="${start + i}"></output></summary><p><b>Critic</b> · ${question}</p><p><b>Evidence replay</b> · <span data-evidence="${start + i}"></span></p></details></li>`).join("")}</ul>`;
  };
  const layers = treeStages.map((nodes, i) => `<div class="tree-layer" data-state="pending">${i ? `<svg viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">${edges[i]}</svg>` : ""}${nodes.map(([label,text], j) => `<article class="tree-node ${i === 2 && j === 1 ? "pruned" : ""}"><small>${label}</small><strong>${text}</strong>${i === 1 ? dimensions(j) : ""}</article>`).join("")}</div>`).join("");
  html("flow", `<figure class="lineage"><figcaption class="tree-header"><h3>A hypothesis takes shape</h3><span class="note">Next-day wildfire spread · illustrative replay</span></figcaption><div id="hypothesis_tree" aria-label="Hypothesis lineage">${layers}</div><div class="tree-controls"><button id="tree_play" class="tree-play">▶ Grow tree</button><button id="tree_back" aria-label="Previous iteration">←</button><button id="tree_next" aria-label="Next iteration">→</button><span id="tree_progress" class="mono note" aria-live="polite"></span><a href="#evolution">Inspect critique &amp; scores ↓</a></div></figure>`);
  byId("tree_play").addEventListener("click", togglePlayback);
  byId("tree_back").addEventListener("click", () => { stop(); selectRound(roundIndex - 1); });
  byId("tree_next").addEventListener("click", () => { stop(); selectRound(roundIndex + 1); });
  syncPlay(timer !== undefined);
  updateTree(roundIndex);
});

const setupCanvas = id => {
  const canvas = byId(id);
  const {width, height} = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  return {ctx, width, height};
};
const drawPath = (ctx, points, stroke, fill, lineWidth = 1, close = false) => {
  ctx.beginPath();
  points.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
  if (close) ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  ctx.strokeStyle = stroke;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
};
const terrain = () => {
  const {ctx,width,height} = setupCanvas("terrain");
  ctx.font = "10px monospace";
  for (let i = 22; i < width; i += 28) drawPath(ctx, [[i,0],[i,height]], "#dce9eb");
  for (let i = 20; i < height; i += 28) drawPath(ctx, [[0,i],[width,i]], "#dce9eb");
  for (let ring = 0; ring < 25; ring++) {
    const radius = .09 + ring * .031;
    const points = Array.from({length: 150}, (_, i) => {
      const t = i * Math.PI * 2 / 150;
      const wave = 1 + .18 * Math.cos(3*t + ring/12) + .105 * Math.sin(5*t - ring/18);
      return [width * (.53 + .48 * radius * wave * Math.cos(t)), height * (.49 + .57 * radius * wave * Math.sin(t) + .14 * radius * Math.cos(t))];
    });
    drawPath(ctx, points, ring % 5 ? "#83afaf" : "#287e81", null, ring % 5 ? .65 : 1.1, true);
  }
  [[.36,.46,"A"],[.57,.36,"B"],[.68,.62,"C"]].forEach(([x,y,label]) => {
    ctx.beginPath();
    ctx.arc(x*width,y*height,4,0,Math.PI*2);
    ctx.fillStyle = "#1b4965";
    ctx.fill();
    ctx.fillText(label,x*width+8,y*height-6);
  });
};
let view = 0;
let rotation = 38;
const axes = ["Direction match", "Analytical depth", "Resource feasibility"];
const drawChart = () => {
  if (view === 2) return;
  const {ctx,width,height} = setupCanvas("visual");
  ctx.font = "12px system-ui";
  ctx.textAlign = "center";
  ctx.fillStyle = "#1b4965";
  if (view === 0) {
    const method = Number(byId("baseline").value);
    const angle = rotation * Math.PI / 180;
    const scale = Math.min(width * .37, height * .48);
    const p = ([x,y,z]) => [width/2 + scale*(x*Math.cos(angle)-y*Math.sin(angle)),height*.76 - scale*(z*.86 + .42*(x*Math.sin(angle)+y*Math.cos(angle)))];
    const cube = ([x,y,z], stroke, fill) => {
      const pts = [[0,0,0],[x,0,0],[x,y,0],[0,y,0],[0,0,z],[x,0,z],[x,y,z],[0,y,z]];
      [[0,1,2,3],[0,1,5,4],[0,3,7,4],[1,2,6,5],[3,2,6,7],[4,5,6,7]].forEach(face => drawPath(ctx, face.map(i => p(pts[i])), stroke, fill, 1, true));
    };
    cube([1,1,1], "#b9cbd3", null);
    cube(DATA.methods[0][1], "#1e847f", "#1e847f22");
    cube(DATA.methods[method][1], "#b95139", "#e07a5f29");
    [[1,0,0],[0,1,0],[0,0,1]].forEach((axis,i) => {
      const end = p(axis);
      drawPath(ctx,[p([0,0,0]),end],"#1b4965",null,1.5);
      ctx.fillText(axes[i], Math.max(67,Math.min(width-67,end[0])), end[1] + (i === 2 ? -12 : 19));
    });
  } else {
    const radius = Math.min(width * .29,height * .34);
    const point = (i,value) => [width/2 + Math.sin(i*2*Math.PI/3)*radius*value,height*.54-Math.cos(i*2*Math.PI/3)*radius*value];
    const polygon = points => points.map((value, i) => point(i,value));
    [.25,.5,.75,1].forEach(scale => drawPath(ctx,polygon([scale,scale,scale]),"#dbe4e9",null,1,true));
    const baseline = DATA.methods.slice(1).map(method => method[1]);
    const extent = operation => axes.map((_,i) => operation(...baseline.map(values => values[i])));
    const outer = polygon(extent(Math.max));
    const inner = polygon(extent(Math.min));
    outer.forEach((p,i) => {
      const j = (i+1)%3;
      drawPath(ctx,[p,outer[j],inner[j],inner[i]],"#94a3b8","#94a3b850",1,true);
    });
    drawPath(ctx,polygon(DATA.methods[0][1]),"#1e847f","#1e847f19",2,true);
    axes.forEach((label,i) => {
      const [x,y] = point(i,1.12);
      ctx.fillText(label, Math.max(67,Math.min(width-67,x)), y+(i ? 14 : 0));
    });
  }
};
const setRotation = value => {
  rotation = ((value % 360) + 360) % 360;
  byId("rotation").value = rotation;
  drawChart();
};
const showView = index => {
  view = index;
  if (view === 2) {
    html("chart", `<div class="chart-panel animate"><h3>101-task ablation · illustrative scores</h3>${DATA.ablations.map(([label,value]) => `<div class="bar-row"><span>${label}</span><span class="bar-track" aria-hidden="true"><i style="width:${value*100}%"></i></span><span class="mono">${value.toFixed(2)}</span></div>`).join("")}</div>`);
    return;
  }
  const legend = view === 0 ? "Selected baseline" : "Eight-baseline min–max envelope";
  html("chart", `<div class="chart-panel animate"><h3>${view === 0 ? "Orthogonal attainment volume" : "Baseline envelope"}</h3><p class="note">Illustrative normalized scores in [0, 1]</p>${view === 0 ? `<label>Compare with <select id="baseline">${DATA.methods.slice(1).map(([name],i) => `<option value="${i+1}">${name}</option>`).join("")}</select></label> &nbsp; <label>Rotation <input id="rotation" type="range" min="0" max="359" value="${rotation}"></label>` : ""}<canvas id="visual" class="${view === 0 ? "draggable" : ""}" role="img" aria-label="${view === 0 ? "Rotatable 3D volume comparison. Dimensions and products follow below." : "Radar chart with DataHypGen and baseline min–max envelope. Values follow below."}"></canvas><div class="legend"><span><i style="background:#1e847f"></i>DataHypGen</span><span><i style="background:${view === 0 ? "#e07a5f" : "#94a3b8"}"></i>${legend}</span></div><div id="chart_values" class="note"></div></div>`);
  const summarize = () => {
    const methods = view === 0 ? [DATA.methods[0], DATA.methods[Number(byId("baseline").value)]] : DATA.methods;
    const entries = methods.map(([name, values]) => `<p><b>${name}</b> · ${values.map(value => value.toFixed(2)).join(" × ")}${view === 0 ? " = " + fmt(values.reduce((product, value) => product * value, 1)) : ""}</p>`).join("");
    html("chart_values", view === 0 ? entries : `<details><summary>Show axis values</summary>${entries}</details>`);
  };
  if (view === 0) {
    byId("baseline").addEventListener("change", () => { drawChart(); summarize(); });
    byId("rotation").addEventListener("input", event => setRotation(Number(event.target.value)));
    const canvas = byId("visual");
    canvas.addEventListener("pointerdown", event => canvas.setPointerCapture(event.pointerId));
    canvas.addEventListener("pointermove", event => {
      if (canvas.hasPointerCapture(event.pointerId)) setRotation(Math.round(rotation + event.movementX * .65));
    });
  }
  summarize();
  drawChart();
};
tabs("views", ["3D attainment", "Radar envelope", "Ablation"], 0, showView);
tabs("case_tabs", DATA.cases.map(item => item.tab), 0, index => {
  const item = DATA.cases[index];
  html("case_content", `<div class="animate"><h3>${item.title}</h3><p class="note">${item.scope}</p><div class="three"><article class="panel"><span class="kicker">Inputs</span><h3>Dataset profiling</h3><p>${item.profiling}</p></article><article class="panel"><span class="kicker">Claim &amp; control</span><h3>Scientific hypothesis</h3><p>${item.claim}</p><p><b>Falsification design</b> · ${item.control}</p><div class="metric">${item.result}</div></article><article class="panel"><span class="kicker">Execution evidence</span><h3>Analysis DAG</h3><ol class="dag">${item.dag.map(step => `<li>${step}</li>`).join("")}</ol><details><summary>Resource provenance</summary>${item.resources.map(resource => `<p><code>${resource}</code></p>`).join("")}<p class="note">Catalog entries are cross-references. Execution evidence comes from the archived inputs.</p></details></article></div><a class="source" href="../reports/verified_ideas_compilation_20261112/${item.source}">Open archived validation ↗</a></div>`);
});
const fullscreen = byId("fullscreen");
if (!document.fullscreenEnabled) fullscreen.hidden = true;
fullscreen.addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    fullscreen.textContent = "Full screen unavailable";
  }
});
document.addEventListener("fullscreenchange", () => {
  fullscreen.textContent = document.fullscreenElement ? "⛶ Exit full screen" : "⛶ Full screen";
});
terrain();
new ResizeObserver(() => { terrain(); drawChart(); }).observe(document.querySelector("main"));
window.addEventListener("resize", () => { terrain(); drawChart(); });
