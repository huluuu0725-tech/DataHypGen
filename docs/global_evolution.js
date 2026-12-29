(() => {
  const get = id => document.getElementById(id);
  const svg = get("forest-svg");
  const map = get("forest-map");
  const inspector = get("forest-inspector");
  const focus = get("forest-focus");
  const play = get("forest-play");
  const forestEl = get("forest");
  const overview = get("forest-overview");
  const nodes = window.GLOBAL_EVOLUTION.nodes;
  const color = {selected:"#0d9488", filtered:"#e11d48", sleeping:"#94a3b8", unknown:"#64748b", unrecorded:"#8796a5"};
  const ns = "http://www.w3.org/2000/svg";
  const make = (tag, attributes, text) => {
    const el = document.createElementNS(ns, tag);
    Object.entries(attributes).forEach(([key,value]) => el.setAttribute(key,value));
    if (text) el.textContent = text;
    return el;
  };
  const width = 184;
  const stride = 230;
  const children = nodes.map(() => []);
  const datasetIds = new Set(nodes.filter(node => node.kind === "dataset").slice(0,10).map(node => node.id));
  nodes.forEach(node => {
    if (node.parent !== null) children[node.parent].push(node);
    node.dataset = node.kind === "dataset" ? node.id : nodes[node.parent]?.dataset;
    node.ideaRoot = node.kind === "version" && node.details.Version === "V0" ? node.id : nodes[node.parent]?.ideaRoot;
    if (datasetIds.has(node.id)) focus.add(new Option(node.label,node.id));
  });
  get("forest-scope").textContent = `Showing ${datasetIds.size} of ${children[0].length} datasets / tasks`;
  const scene = make("g",{});
  svg.append(scene);
  let selected = 0, step = Infinity, timer, drag, motion, ideaFocus;
  let camera = {x:0,y:0,k:1};
  let bounds;
  let intro = true;
  const clearIntro = () => { intro = false; };
  const positioned = [];
  const hidden = node => node.kind === "dataset" && !datasetIds.has(node.id) || !get("forest-pruned").checked && ["filtered","sleeping"].includes(node.state);
  const active = node => node.depth <= step &&
    (!focus.value || node.depth <= 1 || node.dataset === Number(focus.value)) &&
    (ideaFocus === undefined || node.depth <= nodes[ideaFocus].depth || node.ideaRoot === ideaFocus);
  const fmt = n => typeof n === "number" ? n.toFixed(3) : "Unavailable";
  const esc = value => String(value).replace(/[&<>"']/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[char]);
  const stringify = value => typeof value === "object" ? JSON.stringify(value,null,2) : String(value);
  const detail = (key,value) => value == null ? "" : typeof value === "object"
    ? `<details><summary>${esc(key)}</summary><pre>${esc(stringify(value))}</pre></details>`
    : `<p><b>${esc(key)}</b> · ${esc(key.endsWith("rate") ? (value*100).toFixed(1)+"%" : value)}</p>`;
  const stageOrder = ["profile", "literature", "questioning", "evolution"];
  const kindToStage = kind => {
    if (kind === "profile") return 0;
    if (kind === "literature") return 1;
    if (["candidate", "version", "axis-group", "axis"].includes(kind)) return 2;
    if (["revision", "selection", "terminal"].includes(kind)) return 3;
    return -1;
  };
  const updateStageBar = node => {
    const idx = kindToStage(node?.kind);
    document.querySelectorAll("#forest-stages .fs-step").forEach((el, i) => {
      el.classList.toggle("active", i === idx);
      el.classList.toggle("done", idx > -1 && i < idx);
    });
  };
  const inspect = node => {
    selected = node.id;
    updateStageBar(node);
    scene.querySelector(".active")?.classList.remove("active");
    scene.querySelectorAll('.forest-node[tabindex="0"]').forEach(el => el.setAttribute("tabindex", "-1"));
    const activeEl = scene.querySelector(`[data-node="${node.id}"]`);
    activeEl?.classList.add("active");
    activeEl?.setAttribute("tabindex", "0");
    inspector.hidden = node.kind === "root";
    if (inspector.hidden) {
      inspector.replaceChildren();
      return;
    }
    const info = node.details;
    const {FV:fv, Acceptance:acceptance, Questioning:rounds, Diff:diff, ...rest} = info;
    const stateBadge = node.state ? `<span class="fi-badge ${esc(node.state)}">${esc(node.state)}</span>` : "";
    const head = `<div class="fi-head"><div class="fi-badges"><span class="fi-badge">${esc(node.kind)}</span>${stateBadge}</div><h3>${esc(node.label)}</h3></div>`;
    const score = fv ? `<div class="fi-scores">
      <div class="fi-score-box"><span>Feasibility</span><strong>${fmt(fv.feasibility)}</strong></div>
      <div class="fi-score-box"><span>Value</span><strong>${fmt(fv.value)}</strong></div>
      <div class="fi-score-box hi"><span>FV Product</span><strong>${fmt(fv.fv_product)}</strong></div>
    </div>` : "";
    const gates = fv ? `<div class="fi-gates">` + [["I_dir","directional_sign_consistent"],["I_chain","idea_fields_coherent"],["I_contrast","discriminating_contrast_updated"]].map(([label,key]) => {
      const state = acceptance?.[key];
      const cls = state === true ? "pass" : state === false ? "fail" : "";
      const txt = state === true ? "Pass" : state === false ? "Fail" : "N/A";
      return `<span class="fi-gate ${cls}"><i></i>${label}: ${txt}</span>`;
    }).join("") + `</div>` : "";
    const debate = (rounds ?? []).map(round => {
      const tree = round.socratic_dual_tree;
      const questions = (tree?.new_nodes ?? []).map(q => `<li><b>${esc(q.side)} · ${esc(q.dimension)}</b><p>${esc(q.question ?? "Question unavailable")}</p><p>Axis score · ${fmt(round.selection_fv_axes?.[q.dimension])}</p>${detail("Recorded adjudication",q.adjudication)}</li>`).join("");
      return `<details><summary>Archived round ${round.round}</summary>${questions ? "<ul>"+questions+"</ul>" : detail("Recorded findings",round.questioning_findings)}${detail("Revision package",round.revision_package)}${detail("Dormant branches",tree?.dormant_branches)}${detail("Budget-pruned branches",tree?.budget_pruned_branches)}</details>`;
    }).join("");
    const changes = Object.entries(diff ?? {}).map(([field,[before,after]]) => `<div class="forest-diff"><b>${esc(field.replaceAll("_"," "))}</b><del>${esc(stringify(before))}</del><ins>${esc(stringify(after))}</ins></div>`).join("");
    const scalarMeta = [];
    const detailBlocks = [];
    Object.entries(rest).forEach(([key, value]) => {
      if (value == null || value === "") return;
      if (typeof value === "object") {
        detailBlocks.push(detail(key, value));
      } else {
        const display = key.endsWith("rate") ? (value * 100).toFixed(1) + "%" : String(value);
        scalarMeta.push(`<div class="fi-meta-row"><b>${esc(key)}</b><span>${esc(display)}</span></div>`);
      }
    });
    const metaBox = scalarMeta.length ? `<div class="fi-meta-list">${scalarMeta.join("")}</div>` : "";
    inspector.innerHTML = `${head}${score}${gates}${changes}${metaBox}${debate}${detailBlocks.join("")}`;
    inspector.scrollTop = 0;
  };
  const layout = () => {
    let row = 0, depthMax = 0;
    positioned.length = 0;
    const place = (node,depth) => {
      node.depth = depth;
      node.x = 20 + depth * stride;
      positioned.push(node);
      depthMax = Math.max(depthMax,depth);
      const visible = children[node.id].filter(child => !hidden(child));
      if (visible.length) {
        visible.forEach(child => {
          const afterQuestioning = ["revision","selection","terminal"].includes(child.kind);
          const hasQuestions = visible.some(sibling => sibling.kind === "axis-group");
          place(child,depth + (afterQuestioning && hasQuestions ? 3 : 1));
        });
        node.y = (visible[0].y+visible.at(-1).y)/2;
      } else node.y = 25 + row++ * 43;
    };
    place(nodes[0],0);
    bounds = {w:stride*(depthMax+1)+20,h:row*43+36,depth:depthMax};
  };
  const mapGeometry = () => {
    const k = Math.min(142/bounds.w,100/bounds.h);
    return {k,x:(150-bounds.w*k)/2,y:(108-bounds.h*k)/2};
  };
  const update = () => {
    scene.setAttribute("transform",`translate(${camera.x} ${camera.y}) scale(${camera.k})`);
    const g = mapGeometry();
    const ctx = map.getContext("2d");
    ctx.clearRect(0,0,150,108);
    for (const node of positioned) {
      if (!active(node)) continue;
      ctx.fillStyle = color[node.state] ?? "#1b4965";
      ctx.fillRect(g.x+node.x*g.k,g.y+node.y*g.k,Math.max(1,width*g.k),1);
    }
    ctx.strokeStyle = "#e11d48";
    ctx.strokeRect(g.x-camera.x*g.k/camera.k,g.y-camera.y*g.k/camera.k,
      svg.clientWidth*g.k/camera.k,svg.clientHeight*g.k/camera.k);
  };
  const paint = (grow = false) => {
    if (!grow) scene.replaceChildren();
    const chosen = focus.value;
    const edges = make("g",{"aria-hidden":"true"});
    const dots = make("g",{});
    positioned.filter(node => active(node) && (!grow || node.depth === step)).forEach(node => {
      const parent = nodes[node.parent];
      const tint = color[node.state] ?? (node.kind === "axis" || node.kind === "axis-group" ? "#557d86" : "#1b4965");
      const outsideDataset = chosen && node.dataset !== Number(chosen) && node.id !== 0;
      const outsideIdea = ideaFocus !== undefined && node.depth >= nodes[ideaFocus].depth && node.ideaRoot !== ideaFocus;
      const opacity = outsideDataset || outsideIdea ? .13 : 1;
      const siblingIndex = parent ? children[parent.id].indexOf(node) : 0;
      const delay = Math.min(300,siblingIndex * 21);
      const sources = node.merge_from?.length ? node.merge_from.map(id => nodes[id]) : parent ? [parent] : [];
      sources.forEach(source => {
        const bend = (source.x + node.x) / 2;
        edges.append(make("path",{
          d:`M${source.x} ${source.y} C${bend} ${source.y} ${bend} ${node.y} ${node.x} ${node.y}`,
          fill:"none",stroke:tint,opacity,"pathLength":1,
          class:`forest-edge ${grow ? "forest-edge-grow" : ""} ${node.state === "sleeping" ? "forest-edge-sleep" : ""}`,
          style:`--split-delay:${delay}ms`
        }));
      });
      const g = make("g",{class:`forest-node ${grow ? "forest-node-grow" : ""}${selected===node.id?" active":""}`,
        transform:`translate(${node.x} ${node.y})`,opacity,"data-node":node.id,tabindex:selected===node.id?"0":"-1",role:"button",
        style:`--split-delay:${delay}ms;--node-ink:${tint}`,"aria-label":node.label});
      const prefix = {selected:"★ ",sleeping:"◌ ",filtered:"× "}[node.state] ?? "";
      const label = prefix+(node.label.length>30?node.label.slice(0,29)+"…":node.label);
      const major = ["root","dataset","selection"].includes(node.kind);
      g.append(make("rect",{x:-11,y:-25,width:207,height:38,fill:"transparent"}),
        make("title",{},prefix+node.label),
        make("circle",{r:major?6:4,fill:major?tint:"#f8fafc",stroke:tint}),
        make("text",{x:10,y:-8,class:major?"forest-major":""},label));
      g.addEventListener("click",() => { if (!drag?.moved) inspect(node); });
      g.addEventListener("keydown",event => {
        if (event.key==="Enter" || event.key===" ") { event.preventDefault(); inspect(node); }
      });
      dots.append(g);
    });
    scene.prepend(edges);
    scene.append(dots);
    update();
  };
  svg.addEventListener("keydown", event => {
    const directions = {ArrowRight:[1,0],ArrowLeft:[-1,0],ArrowDown:[0,1],ArrowUp:[0,-1]};
    const dir = directions[event.key];
    if (!dir || !event.target.closest(".forest-node")) return;
    const current = nodes[selected];
    if (!current) return;
    const [dx,dy] = dir;
    const candidates = positioned.filter(node => node.id !== selected && active(node)
      && node.dataset === current.dataset
      && (dx ? (node.x - current.x) * dx > 0 : (node.y - current.y) * dy > 0));
    candidates.sort((a,b) => {
      const primary = dx ? Math.abs(a.x-current.x)-Math.abs(b.x-current.x) : Math.abs(a.y-current.y)-Math.abs(b.y-current.y);
      return primary || Math.abs(a.y-current.y)-Math.abs(b.y-current.y);
    });
    const next = candidates[0];
    if (!next) return;
    event.preventDefault();
    inspect(next);
    scene.querySelector(`[data-node="${next.id}"]`)?.focus({ preventScroll: true });
  });

  const frame = (smooth = false) => {
    cancelAnimationFrame(motion);
    const visible = positioned.filter(active);
    const subset = ideaFocus !== undefined ? visible.filter(n => n.ideaRoot === ideaFocus)
      : focus.value ? visible.filter(n => n.dataset === Number(focus.value)) : visible;
    const minX = Math.min(...subset.map(n=>n.x))-32, maxX = Math.max(...subset.map(n=>n.x))+width+36;
    const minY = Math.min(...subset.map(n=>n.y))-42, maxY = Math.max(...subset.map(n=>n.y))+30;
    const w = svg.clientWidth, h = svg.clientHeight;
    const k = Math.min(w/(maxX-minX),h/(maxY-minY),1.15);
    const target = {k,x:(w-(maxX+minX)*k)/2,y:(h-(maxY+minY)*k)/2};
    if (!smooth || matchMedia("(prefers-reduced-motion: reduce)").matches) { camera=target; update(); return; }
    const started = performance.now(), initial = camera;
    const animate = now => {
      const t = Math.min(1,(now-started)/620), p = 1-(1-t)**3;
      camera = {k:initial.k+(target.k-initial.k)*p,x:initial.x+(target.x-initial.x)*p,y:initial.y+(target.y-initial.y)*p};
      update();
      if (t<1) motion=requestAnimationFrame(animate);
    };
    motion=requestAnimationFrame(animate);
  };
  const zoom = (x,y,factor) => {
    clearIntro();
    cancelAnimationFrame(motion);
    const k=Math.max(.008,Math.min(4,camera.k*factor)), ratio=k/camera.k;
    camera={k,x:x-(x-camera.x)*ratio,y:y-(y-camera.y)*ratio};
    update();
  };
  get("forest-zoom-in").addEventListener("click",()=>zoom(svg.clientWidth/2,svg.clientHeight/2,1.5));
  get("forest-zoom-out").addEventListener("click",()=>zoom(svg.clientWidth/2,svg.clientHeight/2,1/1.5));
  svg.addEventListener("wheel",event => {
    event.preventDefault();
    const box=svg.getBoundingClientRect();
    zoom(event.clientX-box.left,event.clientY-box.top,Math.exp(-event.deltaY*.0017));
  },{passive:false});
  svg.addEventListener("pointerdown",event => {
    if (event.button!==0) return;
    clearIntro();
    cancelAnimationFrame(motion);
    drag={x:event.clientX,y:event.clientY,left:camera.x,top:camera.y,moved:false};
  });
  svg.addEventListener("pointermove",event => {
    if (!drag) return;
    const dx=event.clientX-drag.x,dy=event.clientY-drag.y;
    if (!drag.moved && Math.hypot(dx,dy)<4) return;
    drag.moved=true;
    svg.setPointerCapture(event.pointerId);
    camera.x=drag.left+dx; camera.y=drag.top+dy; update();
  });
  window.addEventListener("pointerup",()=>setTimeout(()=>{drag=null;},0));
  svg.addEventListener("pointercancel",()=>{drag=null;});
  map.addEventListener("click",event=>{
    clearIntro();
    cancelAnimationFrame(motion);
    const g=mapGeometry();
    camera.x=svg.clientWidth/2-(event.offsetX-g.x)*camera.k/g.k;
    camera.y=svg.clientHeight/2-(event.offsetY-g.y)*camera.k/g.k;
    update();
  });
  const stop = () => { clearInterval(timer); timer=undefined; play.textContent="▶ Play Split Animation"; };
  play.addEventListener("click",()=>{
    clearIntro();
    hideOverview();
    if (timer!==undefined) { stop(); return; }
    const preferred = Array.from(datasetIds).find(id => /probfire/i.test(nodes[id].label));
    if (step===Infinity || play.dataset.done==="true") {
      play.dataset.done="false";
      play.dataset.target = focus.value || String(preferred ?? [...datasetIds][0] ?? "");
      step=0;
      ideaFocus=undefined;
      focus.value="";
      paint();
      inspect(nodes[0]);
      frame();
    }
    play.textContent="Ⅱ Pause";
    timer=setInterval(()=>{
      if (step === 1 && !focus.value && play.dataset.target) {
        focus.value=play.dataset.target;
        paint();
        inspect(nodes[Number(focus.value)]);
        frame(true);
        return;
      }
      if (ideaFocus === undefined && focus.value) {
        const initialIdeas = positioned.filter(n => n.ideaRoot === n.id && n.dataset === Number(focus.value) && n.depth === step);
        const preferredIdea = /probfire/i.test(nodes[Number(focus.value)].label)
          ? initialIdeas.find(n => n.details.Candidate === "anomaly_discrepancy_idea_1") : undefined;
        const choice = initialIdeas.find(n => n.id === selected) ?? preferredIdea ?? initialIdeas[0];
        if (choice) {
          ideaFocus=choice.id;
          paint();
          inspect(choice);
          frame(true);
          return;
        }
      }
      step++;
      paint(true);
      frame(true);
      const visibleNow = positioned.filter(active);
      const subsetNow = ideaFocus !== undefined ? visibleNow.filter(n => n.ideaRoot === ideaFocus)
        : focus.value ? visibleNow.filter(n => n.dataset === Number(focus.value)) : visibleNow;
      const atStep = subsetNow.filter(n => n.depth === step);
      const stageFocus = atStep.find(n => n.kind === "profile")
        ?? atStep.find(n => n.kind === "literature")
        ?? atStep.find(n => n.kind === "axis-group")
        ?? atStep.find(n => n.kind === "revision");
      if (stageFocus) inspect(stageFocus);
      const end = ideaFocus !== undefined ? Math.max(...positioned.filter(n=>n.ideaRoot===ideaFocus).map(n=>n.depth))
        : focus.value ? Math.max(...positioned.filter(n=>n.dataset===Number(focus.value)).map(n=>n.depth)) : bounds.depth;
      if(step>=end) {
        play.dataset.done="true";
        stop();
        const winner = subsetNow.find(n => n.state === "selected")
          ?? subsetNow.filter(n => n.kind === "selection" || n.kind === "terminal").at(-1)
          ?? subsetNow.reduce((best, n) => (n.depth >= best.depth ? n : best), subsetNow[0]);
        if (winner) inspect(winner);
        frame(true);
      }
    },1250);
  });
  get("forest-reset").addEventListener("click",()=>{ clearIntro(); stop(); ideaFocus=undefined; step=Infinity; focus.value=""; buildOverview(); showOverview(); });
  focus.addEventListener("change",()=>{ clearIntro(); stop(); ideaFocus=undefined; step=Infinity; if(!focus.value){ buildOverview(); showOverview(); return; } hideOverview(); paint(); inspect(nodes[Number(focus.value)]); syncScope(); introView(); });
  get("forest-pruned").addEventListener("change",()=>{ clearIntro(); layout(); buildOverview(); if(forestEl.classList.contains("forest--overview")){ showOverview(); return; } if(hidden(nodes[selected])) inspect(nodes[0]); paint(); frame();});
  get("forest-full").addEventListener("click",async ()=>{
    if(document.fullscreenElement) await document.exitFullscreen();
    else await get("forest").requestFullscreen();
  });
  const featured = [...datasetIds].find(id => /probfire/i.test(nodes[id].label)) ?? [...datasetIds][0];
  const scope = get("forest-scope");
  const syncScope = () => {
    const chosen = focus.value ? nodes[Number(focus.value)] : null;
    scope.textContent = chosen
      ? `Focused on ${chosen.label} · use Full overview to return to all tasks`
      : `Showing ${datasetIds.size} task trees · select one to explore its 1,743-node lineage`;
  };
  const buildOverview = () => {
    if (!overview) return;
    overview.replaceChildren();
    [...datasetIds].forEach((id, index) => {
      const task = nodes[id];
      const members = nodes.filter(node => node.dataset === id);
      const maxDepth = members.reduce((max, node) => {
        let d = 0, p = node;
        while (p.parent !== null && nodes[p.parent]) { d++; p = nodes[p.parent]; }
        return Math.max(max, d);
      }, 0);
      const card = document.createElement("button");
      card.type = "button";
      card.className = "forest-ov-card";
      card.innerHTML = `<span class="fo-kicker">Task ${String(index + 1).padStart(2,"0")} · ${members.length} nodes · ${maxDepth} levels</span><strong></strong><span class="fo-go">Explore lineage →</span>`;
      card.querySelector("strong").textContent = task.label;
      card.setAttribute("aria-label", `Explore the recorded lineage for ${task.label}`);
      card.addEventListener("click", () => {
        focus.value = String(id);
        focus.dispatchEvent(new Event("change", { bubbles: true }));
        requestAnimationFrame(() => scene.querySelector(".forest-node")?.focus({ preventScroll: true }));
      });
      overview.append(card);
    });
  };
  const hideOverview = () => forestEl.classList.remove("forest--overview");
  const showOverview = () => {
    forestEl.classList.add("forest--overview");
    inspect(nodes[0]);
    syncScope();
  };
  const introView = () => {
    if (forestEl.classList.contains("forest--overview")) return false;
    const id = Number(focus.value);
    if (!id || !svg.clientWidth) return false;
    const n = nodes[id], k = Math.min(.85, Math.max(.55, svg.clientWidth / 1500));
    camera = {k, x: Math.min(svg.clientWidth * .28, 260) - n.x * k, y: svg.clientHeight / 2 - n.y * k};
    update();
    return true;
  };
  layout();
  buildOverview();
  if (overview) {
    focus.value = "";
    showOverview();
  } else if (featured) {
    focus.value = String(featured);
    paint();
    inspect(nodes[featured]);
    syncScope();
    if (!introView()) requestAnimationFrame(introView);
  } else {
    paint();
    inspect(nodes[0]);
  }
  new ResizeObserver(()=>{ if (forestEl.classList.contains("forest--overview")) return; if (intro) introView(); else frame(); }).observe(svg);
})();
