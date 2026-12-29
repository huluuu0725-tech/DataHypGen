(()=>{const [names,bench,rows,metrics]=[["RAG\u2013LLM", "Agent Scientific Skills", "AutoResearchClaw", "DeepScientist", "OmniScientist", "IdeaAgent", "Denario", "DataHypGen"], ["RAG\u2013LLM", "Agent Scientific Skills", "AutoResearchClaw", "DeepScientist", "OmniScientist", "IdeaAgent", "Denario", "EO-Agents", "DataHypGen"], [[65.3, 70, 59.8, 82, 73, 49.4, 51.9, 65.7], [69.7, 72.3, 60.8, 79.6, 73.1, 49.2, 49.8, 66.6], [87.8, 67.6, 38.6, 70.8, 75.7, 45.6, 27.2, 61.9], [67.9, 64.2, 65.6, 74.1, 62.7, 59.8, 50.7, 64.8], [73.4, 64.6, 57.2, 73.4, 63.9, 53.1, 39.5, 62.9], [83, 62.6, 53.9, 66.9, 72.6, 56, 34, 63.3], [80.9, 60, 54.2, 65.6, 74.5, 50.4, 42.2, 62.6], [77.9, 73, 67, 79.5, 73.1, 59.5, 58.9, 71.3], null, null, [77.88, 72.97, 67.05, 79.45, 73.13, 59.46, 58.86, 71.29], [-0.78, 0.85, 0.18, -2.42, -1.58, -1.38, 0.5, -0.54], [-3.64, 1.73, 0.25, -3.64, 2.53, -4.91, -0.42, -1.24], [-0.78, 1.84, -6.51, -6.01, -5.74, -18.84, -11.72, -5.31], [-4.94, 0.25, -3.41, -3.3, -4.86, -6.23, -4.9, -3.5], [-11.39, 0.56, -8.01, -4.61, -7.97, -11.68, -4.55, -6.58], [0.332, 0.542, 0.179, 0.032, 0.17], [0.33, 0.511, 0.124, 0.021, 0.11], [0.26, 0.43, 0.17, 0.019, 0.1], [0.419, 0.565, 0.627, 0.148, 0.77], [0.335, 0.487, 0.632, 0.103, 0.53], [0.317, 0.614, 0.713, 0.139, 0.72], [0.367, 0.57, 0.608, 0.127, 0.66], [0.345, 0.507, 0.495, 0.087, 0.45], [0.415, 0.588, 0.79, 0.193, 1]], ["Novelty", "Logical coherence", "Data grounding", "Realizability", "Significance", "Validation design quality", "Reproducibility readiness", "Overall"]];
const el=id=>document.getElementById(id), fix=x=>x.toFixed(3), green='#007659',colors=[green,'#b45116','#505ec8'];
const bar=(name,x,w,col)=>'<span>'+name+'</span><i><em style="width:'+w+'%;background:'+col+'"></em></i><b>'+x+'</b>';
el('rankings').innerHTML='<div class="plot"><b>Capability Overall · 0–100</b>'+names.map((n,i)=>[n,rows[i][7]]).sort((a,b)=>b[1]-a[1]).map(([n,x])=>'<div class="score">'+bar(n,x.toFixed(1),x,n==='DataHypGen'?green:'#9cb5b0')+'</div>').join('')+'</div>';
const ab=['Dataset profile','Hypothesis maturation','Field refinement','Retrieval and domain knowledge organization','Domain knowledge organization'];
el('metric').onchange=()=>el('drops').innerHTML=ab.map((n,i)=>{let x=rows[11+i][+el('metric').value];return '<div class="score">'+bar('Without '+n,(x>0?'+':'')+x.toFixed(2),Math.abs(x)/12*100,x<0?'#ac502d':green)+'</div>'}).join('');
el('metric').onchange();
const pairs=[77.29,67.76,53.67,73.21,66.61,45.44,41.46];
pairs.forEach((x,i)=>{let y=rows[10][i],b=document.createElement('button');b.className='score';b.innerHTML='<span>'+metrics[i]+'</span><i><u style="left:'+((x-40)*2.2)+'%;width:'+((y-x)*2.2)+'%"></u></i><b>+'+(y-x).toFixed(2)+'</b>';b.title=metrics[i]+' · '+x+' → '+y;b.onclick=()=>el('pairinfo').textContent=b.title;el('paired').append(b);if(i===6)b.click()});
let selected=[8,3,5],az=.76,tilt=.46,active=null,drag,targets=[];
const svg=el('space'),rank=el('rank'),list=el('readout');
const axis=['Direction Alignment','Ideation Depth','Resource Feasibility'];
svg.setAttribute('viewBox','0 0 800 670');
svg.nextElementSibling.textContent='Hover over an edge or a system to inspect scores. Drag or use arrow keys to rotate. Select up to two baselines alongside DataHypGen.';
const panel=document.createElement('div');panel.id='inspect';rank.after(panel);
const color=i=>colors[selected.indexOf(i)]||'#854696';
const pts=[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]];
const edges=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
function draw(){
const point=([x,y,z])=>[400+452*(x*Math.cos(az)-y*Math.sin(az)),438+452*((x*Math.sin(az)+y*Math.cos(az))*Math.sin(tilt)-z*Math.cos(tilt))];
const line=(a,b,c,w,d='')=>'<path d="M'+a+'L'+b+'" fill="none" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+d+'"/>';
const text=(x,y,n,size=18)=>'<text x="'+x+'" y="'+y+'" text-anchor="middle" font-size="'+size+'" font-weight="600" fill="#21443e" stroke="white" stroke-width="5" paint-order="stroke">'+n+'</text>';
let h='',labels='',tip='';targets=[];
for(let i=1;i<=4;i++){
 const v=i*.2;
 h+=line(point([v,0,0]),point([v,.8,0]),'#dae6df',1.3)+line(point([0,v,0]),point([.8,v,0]),'#dae6df',1.3);
}
const boxes=selected.includes(active)||active===null?[...selected]:[...selected,active];
boxes.sort((a,b)=>Number(a===active)-Number(b===active));
for(let i of boxes){
 const p=pts.map(v=>point(v.map((n,k)=>n*rows[16+i][k]))),c=color(i),on=i===active,fade=active!==null&&!on;
 h+='<g data-system="'+i+'" opacity="'+(fade?.10:1)+'">';
 for(let f of [[4,5,6,7],[1,2,6,5],[2,3,7,6]])h+='<polygon points="'+f.map(j=>p[j]).join(' ')+'" fill="'+c+'" fill-opacity="'+(on?.26:active===null&&i===8?.085:.025)+'"/>';
 for(let [a,b] of edges){
 h+=line(p[a],p[b],c,on?4:2.6,on||i===8?'':selected.indexOf(i)===1?'11 5':'4 5');
 targets.push([i,p[a],p[b]])}
 targets.push([i,p[6],p[6],true]);
 if(on){
  const tx=p[6][0]<400?492:12,ty=65;
  tip='<g pointer-events="none" transform="translate('+tx+' '+ty+')"><rect width="296" height="175" rx="12" fill="white" fill-opacity=".97" stroke="'+c+'" stroke-width="2"/><text x="14" y="30" fill="'+c+'" font-size="21" font-weight="700">'+bench[i]+'</text>'+[...axis,'Volume'].map((name,k)=>'<text x="14" y="'+(64+k*30)+'" fill="#193b33" font-size="18">'+name+'</text><text text-anchor="end" font-weight="700" x="282" y="'+(64+k*30)+'" fill="'+c+'" font-size="18">'+fix(rows[16+i][k])+'</text>').join('')+'</g>';
 }
 h+='<circle cx="'+p[6][0]+'" cy="'+p[6][1]+'" r="'+(on?11:8)+'" fill="'+c+'" stroke="white" stroke-width="3"/></g>';
}
for(let k=0;k<3;k++){
 const at=t=>point([0,1,2].map(j=>j===k?t:0)),[x,y]=at(k===2?.94:.84);
 h+=line(at(0),[x,y],'#415e54',2);
 for(let v of [.2,.4,.6,.8]){
  const [a,b]=at(v);
 h+='<circle cx="'+a+'" cy="'+b+'" r="3" fill="#415e54"/>';
  labels+=text(a+(k===2?-24:0),b+(k===2?5:24),v.toFixed(1),16);
 }
 labels+=text(k===2?400:Math.max(135,Math.min(665,x)),k===2?y-15:y+52,axis[k],22)
}
svg.innerHTML=h+labels+tip;
}
function focusSystem(i,force=false){
 if(!force&&active===i)return;
 active=i;
 for(let b of [...rank.children,...list.querySelectorAll('[data-id]')])b.classList.toggle('picked',+b.dataset.id===i);
 const n=i??8;
 panel.innerHTML='<strong style="color:'+color(n)+'">'+bench[n]+'</strong>'+[...axis,'Volume'].map((t,k)=>'<div><span>'+t+'</span><b>'+fix(rows[16+n][k])+'</b></div>').join('');
 draw()
}
function bind(b,i){
 b.onpointerenter=e=>{if(e.pointerType==='mouse')focusSystem(i)};
 b.onpointerleave=()=>focusSystem(null);
 b.onfocus=()=>focusSystem(i);b.onblur=()=>focusSystem(null);
}
function refresh(){
 list.innerHTML='<div><b>System</b><b>Alignment</b><b>Depth</b><b>Feasibility</b><b>Volume</b></div>'+selected.map(i=>'<div tabindex="0" data-id="'+i+'" style="color:'+color(i)+'"><strong>'+bench[i]+'</strong>'+rows[16+i].slice(0,4).map(x=>'<span>'+fix(x)+'</span>').join('')+'</div>').join('');
 for(let row of list.querySelectorAll('[data-id]'))bind(row,+row.dataset.id);
 for(let b of rank.children){let i=+b.dataset.id,k=selected.indexOf(i);b.setAttribute('aria-pressed',k>=0);b.innerHTML=bar(bench[i],fix(rows[16+i][3]),rows[16+i][3]/.2*100,colors[k]||'#b7c8c2');b.style.color=colors[k]||'#40524e'}
 focusSystem(null,true)
}
bench.map((_,i)=>i).sort((a,b)=>rows[16+b][3]-rows[16+a][3]).forEach(i=>{let b=document.createElement('button');b.className='score';b.dataset.id=i;bind(b,i);b.onclick=()=>{selected=i===8?[8]:selected.includes(i)?selected.filter(j=>j!==i):[8,...selected.slice(1).slice(-1),i];refresh()};rank.append(b)});
function hit(e){
 const {x,y}=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
 let best=14,id=null;
 for(let [i,[a,b],[c,d],vertex] of targets){
 const dx=c-a,dy=d-b,t=Math.max(0,Math.min(1,((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy||1))),dist=Math.hypot(x-a-t*dx,y-b-t*dy);
 const score=vertex&&dist<13?dist-15:dist;if(score<best){best=score;id=i}}
 focusSystem(id)
}
svg.onpointerenter=e=>{if(!drag)hit(e)};svg.onmouseover=e=>{if(!drag)hit(e)};
svg.onpointerdown=e=>{svg.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,az,tilt];hit(e)};
svg.onlostpointercapture=()=>drag=null;
svg.onpointerleave=e=>{if(!drag&&e.pointerType==='mouse')focusSystem(null)};
function rotate(a,t){az=Math.min(1.22,Math.max(.32,a));tilt=Math.max(.29,Math.min(.49,t));draw()}
document.addEventListener("pointermove",e=>{const rect=svg.getBoundingClientRect();if(drag)rotate(drag[2]+(e.clientX-drag[0])*.005,drag[3]+(e.clientY-drag[1])*.003);else if(e.clientX>=rect.left&&e.clientX<=rect.right&&e.clientY>=rect.top&&e.clientY<=rect.bottom)hit(e)},true);
svg.onkeydown=e=>{if(e.key.startsWith('Arrow')){e.preventDefault();rotate(az+.08*((e.key==='ArrowRight')-(e.key==='ArrowLeft')),tilt+.04*((e.key==='ArrowUp')-(e.key==='ArrowDown')))}};
el('resetview').onclick=()=>{selected=[8,3,5];az=.76;tilt=.46;refresh()};refresh();
})();
