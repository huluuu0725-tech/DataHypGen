(() => {
  const rows = JSON.parse(document.getElementById("probfire-data").textContent);
  const change = (row, metric) => 100 * (row.gfa[metric] / row.base[metric] - 1);
  const year = rows.filter(row => row.kind === "year");
  const tint = row => row.label === "2019" ? "#c54141" : row.kind === "year" ? "#316a9d" : "#1e847f";
  const text = (x,y,value,anchor="middle",size=12) =>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="#1b4965" font-size="${size}">${value}</text>`;
  const line = (x1,y1,x2,y2,color="#dbe4eb",dash="") =>
    `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-dasharray="${dash}"/>`;
  const range = (values, step) => [
    Math.floor(Math.min(0,...values)/step)*step,
    Math.ceil(Math.max(0,...values)/step)*step
  ];
  const brierRange = range(rows.map(row => change(row,"brier")),2);
  const aucRange = range(rows.map(row => change(row,"auc")),.25);
  const scale = ([lo,hi],start,end) => value => start+(end-start)*(value-lo)/(hi-lo);
  const ys = scale(brierRange,222,43);
  const xj = scale(brierRange,57,527);
  const yj = scale(aucRange,222,43);
  const tick = (bounds,step,format) => Array.from({length:Math.round((bounds[1]-bounds[0])/step)+1},(_,i)=>format(bounds[0]+i*step)).join("");
  const tip = row => `<title>${row.label}: Brier ${change(row,"brier").toFixed(2)}%, AUC ${change(row,"auc").toFixed(2)}%</title>`;
  const bar = year.map((row,i)=>{
    const x=57+i*26, value=change(row,"brier"), y=ys(value);
    return `<rect x="${x-8}" y="${Math.min(y,ys(0))}" width="16" height="${Math.abs(y-ys(0))}" fill="${tint(row)}">${tip(row)}</rect>`+
      `<g transform="rotate(-55 ${x} 235)">${text(x,235,row.label,"end",10)}</g>`;
  }).join("");
  document.getElementById("probfire-years").innerHTML =
    text(24,25,"a  ·  Brier change by held-out year","start",16)+
    tick(brierRange,2,v=>line(49,ys(v),532,ys(v),v===0?"#64748b":undefined,v===0?"4 3":"")+text(42,ys(v)+4,v+"%","end"))+
    bar+text(291,276,"Leave-one-year-out fold");
  const points = rows.map(row=>{
    const x=xj(change(row,"brier")), y=yj(change(row,"auc"));
    if(row.kind==="spatial") return `<rect x="${x-4}" y="${y-4}" width="8" height="8" fill="${tint(row)}">${tip(row)}</rect>`;
    return `<circle cx="${x}" cy="${y}" r="${row.label==="2019"?7:4}" fill="${tint(row)}">${tip(row)}</circle>`;
  }).join("");
  document.getElementById("probfire-joint").innerHTML =
    text(24,25,"b  ·  Joint Brier and AUC change","start",16)+
    `<rect x="57" y="43" width="${xj(0)-57}" height="${yj(0)-43}" fill="#edf7f8"/>`+
    tick(aucRange,.25,v=>line(57,yj(v),527,yj(v),v===0?"#64748b":undefined,v===0?"4 3":"")+text(51,yj(v)+4,v.toFixed(2)+"%","end",10))+
    tick(brierRange,2,v=>text(xj(v),243,v+"%","middle",10))+
    line(xj(0),43,xj(0),222,"#64748b","4 3")+points+
    text(292,276,"Brier change (%)")+text(66,57,"AUC change (%)","start",10);
})();
