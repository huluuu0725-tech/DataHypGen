(() => {
  const stage = document.getElementById("benchmark-flow");
  const svg = document.getElementById("benchmark-svg");
  const play = document.getElementById("benchmark-play");
  const subtitle = document.getElementById("benchmark-update");
  const buttons = [...stage.querySelectorAll("[data-bench-step]")];
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const blue="#1b4965", teal="#0d9488", green="#65a30d", orange="#f97316";
  const duration = [5800, 5000, 5500, 6500];
  const subtitles = [
    "Search academic sources · screen papers · stack verified reports",
    "Extract papers, instances and dataset anchors · assemble the reference graph",
    "Follow the anchor to related instances · retrieve variables and methods",
    "Compare the generated idea with retrieved instances · inspect three evaluation dimensions"
  ];
  const graph = [
    ["Dₐ",448,190,blue],["I₁",310,136,green],["I₂",445,94,green],
    ["I₃",583,132,green],["I₄",534,260,green],["D₁",354,261,blue],
    ["D₂",654,225,blue],["P₁",220,81,orange],["P₂",374,62,orange],
    ["P₃",563,62,orange],["P₄",681,86,orange],["P₅",636,302,orange]
  ];
  const edges = [[0,1],[0,2],[0,3],[0,4],[0,5],[0,6],[1,7],[2,8],[2,9],[3,10],[4,11],[4,6],[1,5]];
  const visits = [0,1,2,4];
  const captions = ["Product identity","Observation equivalence","Eligible references"];
  const clamp = n => Math.max(0,Math.min(1,n));
  const lerp = (a,b,p) => a+(b-a)*p;
  const label = (x,y,text,size=14,extra="") => `<text x="${x}" y="${y}" font-size="${size}" ${extra}>${text}</text>`;
  const at = (x,y,body,extra="") => `<g transform="translate(${x} ${y})" ${extra}>${body}</g>`;
  const doc = (x,y,fill="#fff") => at(x,y,`<rect width="31" height="40" rx="3" fill="${fill}" stroke="#9cb4c2"/><path d="M7 11h16M7 17h14M7 23h17M7 29h11" stroke="#6d93a3" stroke-width="1.4"/>`);
  const scholar = (x,y) => at(x,y,`<ellipse cx="0" cy="3" rx="17" ry="4" fill="#84a6b7" opacity=".25"/><path d="M-8-20l-4 20m20-20 5 20" stroke="${blue}" stroke-width="5" stroke-linecap="round"/><rect x="-14" y="-47" width="28" height="31" rx="8" fill="${blue}"/><path d="M11-39l15 9 12-12" stroke="${blue}" stroke-width="4" fill="none"/><circle cx="43" cy="-47" r="8" fill="#fff" stroke="${teal}" stroke-width="3"/><circle cy="-61" r="15" fill="#f4c9a7"/><path d="M-14-64q2-18 21-13l6 12-11-5-15 8" fill="${blue}"/><path d="M-12-61h9v5h-9zm14 0h9v5H2zm-5 1h5" fill="none" stroke="${blue}" stroke-width="1.5"/>`);
  const header = (num,title) => label(30,39,`0${num} / ${title}`,15,'class="bench-mono" font-weight="700"');
  const ring = (x,y,p,tint=teal) => `<circle cx="${x}" cy="${y}" r="${8+25*p}" opacity="${.7*(1-p)}" fill="none" stroke="${tint}" stroke-width="2"/>`;
  let signalOffset = 0;
  const wire = (p,q,f=1,tint="#9db8c5",signal=false) => `<line x1="${p[0]}" y1="${p[1]}" x2="${lerp(p[0],q[0],f)}" y2="${lerp(p[1],q[1],f)}" stroke="${tint}" stroke-width="${signal?2.4:1.5}" ${signal?`stroke-dasharray="5 12" stroke-dashoffset="${signalOffset}"`:""}/>`;
  const database = (x,y,name) => at(x,y,`<path d="M-28 0v25c0 10 56 10 56 0V0" fill="#e1edf2" stroke="${blue}"/><ellipse rx="28" ry="8" fill="#fff" stroke="${blue}"/><path d="M-28 13c0 10 56 10 56 0" fill="none" stroke="${blue}" opacity=".4"/>${label(0,49,name,12,'text-anchor="middle"')}`);
  const stack = (x,y,count) => Array.from({length:count},(_,i)=>doc(x+i*1.4,y-i*3)).join("");
  const coords = i => graph[i].slice(1,3);
  const network = (progress,lit=[]) => edges.map(([a,b],i)=>{
    const t=clamp(progress*1.6-i*.035);
    return wire(coords(a),coords(b),t)+(progress>.65?wire(coords(a),coords(b),t,"#55b7ac",true):"");
  }).join("")+graph.map(([name,x,y,color],i)=>{
    const t=clamp(progress*1.7-i*.05);
    return at(x,y,`<circle r="${i===0?23:16}" fill="${lit.includes(i)?teal:"#fff"}" stroke="${color}" stroke-width="2.4"/><text y="5" text-anchor="middle" font-size="13" style="fill:${lit.includes(i)?"white":color}" font-weight="700">${name}</text>`,`opacity="${t}"`);
  }).join("");
  const scenes = [
    p => {
      const bases=[[334,91,"OpenAlex"],[334,163,"arXiv"],[334,235,"Nature"]];
      let out=header(1,"Literature retrieval & stacking")+scholar(92,275)+label(50,308,"Search",13);
      out+=at(145,158,`<rect width="135" height="36" rx="6" fill="white" stroke="${blue}"/>${label(10,23,"Dataset aliases",13)}`);
      for(const [x,y,name] of bases) out+=wire([280,175],[x-30,y],1,"#a1b9c5",true)+database(x,y,name);
      for(let i=0;i<3;i++) out+=ring(152,176,(p*4+i/3)%1);
      out+=`<ellipse cx="505" cy="173" rx="47" ry="72" fill="none" stroke="${teal}" stroke-width="2"/><ellipse cx="555" cy="173" rx="47" ry="72" fill="none" stroke="${orange}" stroke-width="2"/>${label(487,270,"LLM + Expert Audit",13)}`;
      for(let i=0;i<9;i++){
        const t=(p*3-i*.1+1)%1;
        out+=doc(lerp(367,728,t),lerp(bases[i%3][1],210,t)-50*Math.sin(Math.PI*t),"#f7fffc");
      }
      out+=`<path d="M682 250h156" stroke="${blue}" stroke-width="3"/>`+stack(734,210,Math.max(2,Math.round(p*19)))+label(701,275,"Stacked reports",13);
      const n=new Intl.NumberFormat("en-US");
      return out+label(407,322,`${n.format(Math.round(clamp(p/.9)*10224))} Unique DOIs`,16,'font-weight="700" class="bench-mono"');
    },
    p => {
      let out=header(2,"Metadata extraction → knowledge graph")+stack(95,230,17)+scholar(71,280)+network(p);
      out+=at(118,180,`<path d="M0 31q15 ${-22-28*Math.sin(p*7)} 60-12l-7 26z" fill="white" stroke="${teal}"/>`);
      for(let i=0;i<9;i++){
        const t=(p*2+i*.12)%1, node=graph[(i+1)%graph.length];
        out+=label(lerp(142,node[1],t),lerp(183,node[2],t)-40*Math.sin(t*Math.PI),["Pᵢ","Iᵢ","Dₐ"][i%3],14,`opacity="${1-t*.65}" font-weight="700"`);
      }
      return out+label(32,329,"Paper → Research instance → Dataset anchor",14,'class="bench-mono"');
    },
    p => {
      const t=Math.min(3.999,p*4);
      const i=Math.floor(t), u=t-i, from=i?coords(visits[i-1]):[115,279], to=coords(visits[i]);
      const x=lerp(from[0],to[0],u), y=lerp(from[1],to[1],u)-58*Math.sin(Math.PI*u);
      const lit=visits.slice(0,i+1);
      let out=header(3,"Graph traversal & hopping")+network(1,lit)+scholar(x,y-21)+ring(to[0],to[1],clamp((u-.68)*3));
      for(let j=1;j<=i;j++) out+=label(705,132+j*44,captions[j-1],14,'font-weight="700"');
      return out;
    },
    p => {
      let out=header(4,"Independent generation and reference construction");
      const box=(x,y,t,col,w=196)=>at(x,y,'<rect width="'+w+'" height="52" rx="11" fill="white" stroke="'+col+'" stroke-width="2"/>'+label(w/2,31,t,15,'text-anchor="middle" font-weight="600"'));
      out+=box(15,157,"Input datasets",blue,150);
      for(let i=0;i<2;i++){
        let y=88+i*139,c=i?blue:teal;
        out+=wire([165,183],[221,y+26],clamp(p*4),c,true)+wire([417,y+26],[458,y+26],clamp(p*4-1),c,true)+wire([654,y+26],[705,183],clamp(p*4-2),c,true);
        if(p>.12)out+=box(221,y,i?"Published studies":"DataHypGen",c);
        if(p>.36)out+=box(458,y,i?"Reference graph":"Hypotheses",c);
      }
      if(p>.62)out+=at(705,105,'<rect width="200" height="156" rx="12" fill="#ebf6ee" stroke="'+teal+'"/>'+["Joint evaluation","Direction Alignment","Ideation Depth","Resource Feasibility"].map((t,i)=>label(100,30+i*33,t,15,'text-anchor="middle" font-weight="600"')).join(""));
      return out;
    }
  ];
  const grid = `<defs><pattern id="bench-grid" width="19" height="19" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".75" fill="#b9cbd7"/></pattern></defs><rect width="920" height="370" fill="url(#bench-grid)"/>`;
  svg.innerHTML = grid+'<g id="benchmark-art"></g>';
  const art = document.getElementById("benchmark-art");
  let index=0, elapsed=0, previous, running=!reduced, visible=true, frameId;
  const sync = () => {
    subtitle.textContent=subtitles[index];
    buttons.forEach((button,i)=>{
      if(i===index) button.setAttribute("aria-current","step");
      else button.removeAttribute("aria-current");
    });
    stage.dataset.paused=String(!running);
    play.textContent=running?"Ⅱ Pause":"▶ Auto demo";
  };
  const render = () => { signalOffset=reduced?0:-elapsed*.025; art.innerHTML=scenes[index](clamp(elapsed/duration[index])); };
  const tick = now => {
    frameId=undefined;
    if(!running || !visible) return;
    elapsed+=previous===undefined?0:Math.min(now-previous,70);
    previous=now;
    if(elapsed>=duration[index]) { elapsed-=duration[index]; index=(index+1)%scenes.length; sync(); }
    render();
    frameId=requestAnimationFrame(tick);
  };
  const resume = () => {
    previous=undefined;
    if(running && visible && frameId===undefined) frameId=requestAnimationFrame(tick);
  };
  play.addEventListener("click",()=>{running=!running;sync();resume();});
  document.getElementById("benchmark-replay").addEventListener("click",()=>{
    index=0; elapsed=0; running=true; sync(); render(); resume();
  });
  buttons.forEach((button,i)=>button.addEventListener("click",()=>{
    index=i; elapsed=reduced || !running ? duration[i]*.91 : 0; sync(); render(); resume();
  }));
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;resume();}).observe(stage);
  if(reduced) elapsed=duration[0]*.91;
  sync();
  render();
})();
