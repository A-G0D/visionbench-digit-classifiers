"use strict";
const $ = s => document.querySelector(s);
const app = $("#app"), modal = $("#modal");
const colors = {centroid:"#748196", neighbor:"#f35a29", ridge:"#198a82"};
const icons = {
  download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  rerun:'M4 11a8 8 0 1 1 2 7M4 4v7h7',
  info:'M12 11v5m0-9v.2M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
  close:'M6 6l12 12M6 18 18 6'
};
const icon = key => `<svg fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" aria-hidden="true"><path d="${icons[key]}"/></svg>`;
const esc = value => String(value).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const pct = v => (100*v).toFixed(2)+"%";
const num = n => n.toLocaleString("en-US");
const option = (value,label,selected) => `<option value="${esc(value)}" ${String(value)===String(selected)?"selected":""}>${esc(label)}</option>`;
const btn = (action,title,cls="",id="") => `<button type="button" data-action="${action}" data-id="${id}" class="${cls}">${title}</button>`;
const download = (path,label) => `<a class="button" download href="/api/${path}?download">${icon("download")} ${label}</a>`;
const swatch = key => `<span class="swatch" style="--color:${colors[key]}"></span>`;
const isActive = j => ["queued","running","canceling"].includes(j.status);
const dataPage = () => location.hash==="#data";
const dataset = id => state.datasets.find(d => d.id===id);
const methods = () => Object.keys(report.models);
const runName = id => "Run #"+String(id).padStart(3,"0");
let state, job, report, manifest, selectedModel, timer, currentRender, generation=0;
let slice, page, from, to, errorsOnly;

async function api(path, body) {
  const opts = body===undefined ? {} : {
    method:"POST", headers:{"Content-Type":"application/json","X-Benchmark":"1"},
    body:typeof body==="string" ? body : JSON.stringify(body)
  };
  const response = await fetch("/api/"+path,opts);
  const data = await response.json();
  if(!response.ok) throw new Error(data.error || "Request failed");
  return data;
}

function notice(e) {
  const node = modal.open ? $("#issue") : $("#warning");
  node.hidden=false;
  node.textContent=e.message;
}

function dialog(title,content) {
  modal.innerHTML=`<div class="row between heading"><h2 id="modal-title">${title}</h2>
    <button type="button" aria-label="Close" data-action="close" class="mini">${icon("close")}</button></div>
    <div class="stack">${content}<p id="issue" role="alert" class="error" hidden></p></div>`;
  modal.showModal();
}

function pixels(canvas, value, side) {
  const scale=5;
  const ctx=canvas.getContext("2d");
  canvas.width=canvas.height=side*scale+12;
  ctx.fillStyle="#191d21";
  ctx.fillRect(0,0,canvas.width,canvas.height);
  for(let i=0;i<side*side;i++){
    const v=parseInt(value.slice(2*i,2*i+2),16);
    ctx.fillStyle=`rgba(255,255,251,${.025+.975*v/255})`;
    ctx.fillRect(6+(i%side)*scale,6+Math.floor(i/side)*scale,scale,scale);
  }
}
function image(i,label){
  return `<canvas data-index="${i}" role="img" aria-label="${esc(label)}"></canvas>`;
}
function paint(node) {
  node.querySelectorAll("canvas").forEach(c=>pixels(c,manifest.test[c.dataset.index][1],manifest.side));
}

async function refresh(force=false) {
  clearTimeout(timer);
  const ticket=++generation;
  try {
    const s=await api("state");
    if(ticket!==generation) return;
    state=s;
    $("#warning").hidden=true;
    $("#data").classList.toggle("selected",dataPage());
    $("#runs").classList.toggle("selected",!dataPage());
    const requested = Number(location.hash.split("/")[1]);
    const j=s.jobs.find(j=>j.id===requested) || s.jobs[0];
    const signature=JSON.stringify([location.hash,s.jobs,s.datasets.map(d=>d.id)]);
    if(force || currentRender!==signature) {
      if(dataPage()) catalog();
      else if(!j) app.innerHTML=`<div class="panel pad stack"><h2>Start your first experiment</h2><p>Choose a dataset and compare the classifiers on its held-out images.</p>${btn("new","New experiment","primary")}</div>`;
      else {
        if(j.status==="complete" && report?.id!==j.id){
          const [r,m]=await Promise.all([api("runs/"+j.id),api("datasets/"+j.config.dataset)]);
          if(ticket!==generation) return;
          report=r; manifest=m;
          selectedModel=methods().sort((a,b)=>r.models[b].accuracy-r.models[a].accuracy)[0];
          resetFilters();
        }
        job=j;
        renderRun();
      }
      currentRender=signature;
    }
    if(state.jobs.some(isActive)) timer=setTimeout(refresh,250);
  } catch(e) {
    if(ticket===generation){notice(e); timer=setTimeout(refresh,2200);}
  }
}

function go(id) {
  const hash="#runs/"+id;
  if(location.hash===hash) refresh(true);
  else location.hash=hash;
}

function renderRun() {
  const d=dataset(job.config.dataset), complete=job.status==="complete";
  const options=state.jobs.map(j=>option(j.id, j.id===job.id ? runName(j.id) : runName(j.id)+" · "+dataset(j.config.dataset).name+" · "+j.status, job.id)).join("");
  const actions=complete ? btn("rerun",icon("rerun")+" Rerun")+download("runs/"+job.id,"Export JSON")
    : isActive(job) ? (job.status==="canceling"?"":btn("cancel","Cancel run")) : btn("resume","Resume run","primary");
  app.innerHTML=`<div class="toolbar row between">
      <div class="row"><select aria-label="Run history" id="history">${options}</select>
        <span class="status ${complete?'':'busy'}"><i></i>${job.status}</span></div>
      <div class="row">${actions}</div></div>
    <section class="hero"><div>
      <h1>${esc(d.name)}</h1>
      <div class="meta"><span>${d.side} × ${d.side} px</span><span>${num(complete?report.train_ids.length:d.train)} ${complete?"train":"available"}</span><span>${num(d.test)} held out</span><span>${d.classes.length} classes</span></div>
    </div>${complete?`<div class="strip" style="max-width:${d.classes.length*48}px" aria-label="Held-out samples">${d.classes.map(c=>image(report.expected.indexOf(c),"Digit "+c)).join("")}</div>`:""}</section>
    ${complete?comparison()+diagnostics()+record():`<section class="panel pad stack" aria-live="polite"><h2>${esc(job.stage || job.status)}</h2>
      <progress value="${job.done}" max="${job.total||1}"></progress>
      <p>${job.done} / ${job.total || "…"} stages · Attempt ${job.attempts} · ${job.config.methods.map(k=>state.methods[k].name).join(" / ")}</p>
      ${job.error?`<p class="error">${esc(job.error)}</p>`:""}
      ${!isActive(job)?'<p>Resume reuses verified stages when caching is enabled. Timing always restarts.</p>':""}</section>`}`;
  const cols=app.querySelectorAll("th");
  app.querySelectorAll('table[aria-label="Model comparison"] td').forEach(td=>td.dataset.label=cols[td.cellIndex].textContent);
  $("#history").onchange=e=>go(e.target.value);
  if(complete){paint($(".strip"));inspect();}
}

function comparison(){
  const max=Math.max(...methods().map(k=>report.models[k].timing.p50));
  const bar=(text,ratio)=>`<div class="row"><span class="metric">${text}</span><div class="bar"><b style="width:${ratio*100}%"></b></div></div>`;
  return `<section class="panel"><div class="heading row between"><h2>Model comparison</h2>
      ${btn("protocol",icon("info")+" Measurement details","mini")}</div>
    <div class="scroller"><table aria-label="Model comparison"><thead><tr><th>Model</th><th>Accuracy ↑</th><th>Median, µs ↓</th><th>p95, µs ↓</th><th>Macro recall ↑</th><th>Errors</th></tr></thead>
    <tbody>${methods().sort((a,b)=>report.models[b].accuracy-report.models[a].accuracy).map(k=>{
      const m=report.models[k], t=m.timing;
      return `<tr style="--color:${colors[k]}"><td><div class="row">${swatch(k)}<strong>${m.spec.name}</strong>${k==="centroid"?'<span class="tag">Baseline</span>':""}</div></td>
        <td>${bar(pct(m.accuracy),m.accuracy)}</td><td>${bar(t.p50.toFixed(2),t.p50/max)}</td><td>${t.p95.toFixed(2)}</td><td>${pct(m.recall)}</td><td>${m.errors}</td></tr>`;
    }).join("")}</tbody></table></div></section>`;
}

function diagnostics() {
  return `<div class="grid">
    <section class="panel"><div class="row between heading"><h2>Confusion matrix</h2>
      <select id="model" aria-label="Diagnostic model">${methods().map(k=>option(k,report.models[k].spec.name,selectedModel)).join("")}</select></div>
      <div class="matrixbox"><div class="row between sub"><span>Actual ↓</span><span>Predicted →</span></div>
        <div id="matrix" class="matrix"></div><p>Choose a count to inspect its images. Darker orange marks a higher error rate within that row.</p></div></section>
    <section class="panel" id="examples"></section></div>`;
}

function resetFilters(){
  slice=""; page=0; from=to=null; errorsOnly=true;
}

function inspect(){
  const m=report.models[selectedModel], labels=report.dataset.classes;
  $("#model").onchange=e=>{selectedModel=e.target.value; resetFilters(); inspect();};
  const matrix=$("#matrix");
  matrix.style.setProperty("--n",labels.length);
  const label=c=>`<span class="label">${c}</span>`;
  matrix.innerHTML="<span></span>"+labels.map(label).join("")+labels.map(y=>label(y)+labels.map(p=>{
    const n=m.confusion[y][p], ratio=n/m.slices.find(s=>s.label===String(y)).count;
    const bg=!n?"#f4f5f4":y===p?`rgba(30,50,55,${.3+.7*ratio})`:`rgba(248,89,36,${Math.min(.95,.14+4*ratio)})`;
    return `<button class="cell ${from===y&&to===p?"focus":""}" data-action="cell" data-id="${y}${p}" aria-label="Actual ${y}, predicted ${p}, ${n} images" style="--bg:${bg};--fg:${!n?"#a6acaa":p===y?"white":"#752709"}" ${n?"":"disabled"}>${n}</button>`;
  }).join("")).join("");
  let ids=report.expected.map((_,i)=>i).filter(i=>{
    const y=report.expected[i], p=m.predictions[i];
    if(from!==null) return from===y && to===p;
    if(errorsOnly && y===p) return false;
    return !slice || slice===String(y) || slice===["Light","Medium","Heavy"][report.ink[i]];
  });
  const choices=m.slices.map(s=>option(s.label,`${s.label} · ${s.errors}/${s.count} errors`,slice)).join("");
  const start=page*12;
  $("#examples").innerHTML=`<div class="heading row between"><h2>Image inspector</h2><span class="row sub">${swatch(selectedModel)}${m.spec.name}</span></div>
    <div class="controls row">${from!==null?`<strong>Actual ${from} → predicted ${to}</strong>${btn("reset","Clear cell ×")}`:
      `<select aria-label="Outcomes" id="outcome">${option("errors","Errors only",errorsOnly?"errors":"all")}${option("all","All outcomes",errorsOnly?"errors":"all")}</select>
       <select aria-label="Failure slice" id="slice">${option("","All slices",slice)}${choices}</select>`}
       ${btn("slices","Compare slices","mini")}</div>
    <div class="samples">${ids.slice(start,start+12).map(i=>{
      const y=report.expected[i], p=m.predictions[i];
      return btn("sample",image(i,"Test "+i)+`<span class="mono">${y} → ${p===y?p:'<em>'+p+'</em>'}</span>`,"",i);
    }).join("")}</div>
    <div class="row between pager"><span class="sub">${ids.length? (start+1)+"–"+Math.min(start+12,ids.length)+" of "+ids.length+" · Actual → predicted":"No images match these filters."}</span><div class="row">${page?btn("prev","Previous"):""}${ids.length>start+12?btn("next","Next"):""}</div></div>`;
  if($("#slice")){
    $("#slice").onchange=e=>{slice=e.target.value; page=0; inspect();};
    $("#outcome").onchange=e=>{errorsOnly=e.target.value==="errors"; page=0; inspect();};
  }
  paint($("#examples"));
}

function record(){
  const r=report;
  return `<details class="panel"><summary>Run details &amp; fingerprints</summary><div class="pad stack">
    <p>Submitted ${r.created} · Attempt ${r.attempts} · ${r.elapsed_ms} ms worker time · ${r.config.percent}% training target · Seed ${r.config.seed} · ${r.config.passes} timing passes</p>
    <div><b>Dataset SHA-256</b><code>${r.dataset.id}</code><p>${esc(r.dataset.split)}</p></div>
    <div><b>Training selection</b><code>${r.selection}</code></div>
    <div><b>Engine</b><code>${r.runtime.engine}</code><p>${esc(r.runtime.machine)} · Python ${esc(r.runtime.python)} · NumPy ${esc(r.runtime.numpy)} · 1 BLAS thread</p></div>
    ${methods().map(k=>`<div><b>${r.models[k].spec.name}</b> · ${r.models[k].dimensions} features · ${num(r.models[k].bytes)} bytes of parameters<code>${r.models[k].model}</code></div>`).join("")}
    <div class="row">${download("datasets/"+r.dataset.id,"Dataset manifest")}${btn("configure","Edit as new run")}</div></div>
    <table class="log"><thead><tr><th>Stage</th><th>Result</th><th>Time, ms</th></tr></thead><tbody>${r.stages.map(s=>`<tr><td>${s.stage}</td><td>${s.status}</td><td>${s.ms}</td></tr>`).join("")}</tbody></table>
    </details><p class="foot">${esc(r.dataset.credit)} · ${esc(r.dataset.source)} · ${esc(r.dataset.license)}</p>`;
}

function catalog(){
  app.innerHTML=`<div class="row between hero"><h1>Datasets</h1>${btn("import","Import manifest","primary")}</div>
    <div class="catalog">${state.datasets.map(d=>`<article class="panel pad data-card">
      <div class="row between"><h2>${esc(d.name)}</h2><span class="tag">${d.license}</span></div>
      <div>${d.side} × ${d.side} px · ${d.train} train · ${d.test} test · ${d.classes.length} classes</div>
      <p>${esc(d.split)}</p><p>${esc(d.credit)}<br>${esc(d.source)}</p>
      <div><small>SHA-256</small><code>${d.id}</code></div>
      <div class="row">${btn("use","New experiment","primary",d.id)}${download("datasets/"+d.id,"Manifest")}</div></article>`).join("")}</div>
      <p>Imported license and attribution details are provided by the uploader.</p>`;
}

function configure(cfg={}){
  const id=cfg.dataset||state.default;
  dialog("New experiment",`<form id="experiment" class="stack">
    <label>Dataset<select name="dataset">${state.datasets.map(d=>option(d.id,d.name+" · "+d.id.slice(0,8),id)).join("")}</select></label>
    <p id="split"></p><h3>Methods</h3>
    ${Object.entries(state.methods).map(([key,spec])=>`<label class="option"><input type="checkbox" name="methods" value="${key}" ${!cfg.methods||cfg.methods.includes(key)?"checked":""}>${swatch(key)}<span>${spec.name}<small>${spec.rule}</small></span></label>`).join("")}
    <div class="fields">${[["percent","Train %",1,100,100],["seed","Seed",0,999999,42],["passes","Timing passes",1,10,3]].map(([k,label,min,max,v])=>`<label>${label}<input name="${k}" required type="number" min="${min}" max="${max}" value="${cfg[k]??v}"></label>`).join("")}</div>
    <p>The seed controls per-class training subsets below 100%. The test split stays fixed.</p>
    <label class="option"><input type="checkbox" name="fresh" ${cfg.fresh?"checked":""}>Recompute all stages without cache reads</label>
    <button class="primary">Run experiment</button></form>`);
  const form=$("#experiment");
  function showSplit(){const d=dataset(form.elements.dataset.value); $("#split").textContent=d.split+" · "+d.test+" held out";}
  showSplit();
  form.elements.dataset.onchange=showSplit;
  form.onsubmit=async e=>{
    e.preventDefault();
    const f=new FormData(form);
    const cfg={dataset:f.get("dataset"),methods:f.getAll("methods"),percent:+f.get("percent"),seed:+f.get("seed"),passes:+f.get("passes"),fresh:f.has("fresh")};
    try {e.submitter.disabled=true; await submit(cfg);}
    catch(error){notice(error);}
    finally{e.submitter.disabled=false;}
  };
}

async function submit(cfg){
  const j=await api("runs",cfg);
  modal.close();
  go(j.id);
}

function importManifest(){
  dialog("Import manifest",`<form id="upload" class="stack">
    <p>Choose a vb-1 JSON manifest up to 5 MB. Use only public CC BY 4.0 or CC0 data with accurate credit. Files stay in this workspace.</p>
    <p>Each row pairs a digit with row-major, lowercase hex grayscale pixels. Exact duplicate images are rejected. Reimporting the same file reuses its fingerprint.</p>
    <label>Manifest file<input required type="file" name="file" accept=".json"></label>
    <div class="row">${download("datasets/"+state.default,"Example JSON")}<button class="primary">Validate &amp; import</button></div>
    </form>`);
  $("#upload").onsubmit=async e=>{
    e.preventDefault();
    const f=e.target.elements.file.files[0];
    try{
      if(f.size>5000000) throw Error("File exceeds 5 MB.");
      e.submitter.disabled=true;
      const d=await api("datasets",await f.text());
      modal.close();
      await refresh(true);
      configure({dataset:d.id});
    }catch(error){notice(error);}
    finally{e.submitter.disabled=false;}
  };
}

function showSample(i){
  dialog("Test image #"+i,`${image(i,"Actual digit "+report.expected[i])}
    <h3>Actual ${report.expected[i]} · ${["Light","Medium","Heavy"][report.ink[i]]} ink</h3>
    ${methods().map(k=>`<div class="row between"><span class="row">${swatch(k)}${report.models[k].spec.name}</span>
      <b>Predicted ${report.models[k].predictions[i]}</b></div>`).join("")}`);
  paint(modal);
}

function showSlices(){
  const rows=report.models[selectedModel].slices;
  dialog("Errors by slice",`<p>Errors / samples in each group. Light, medium and heavy split mean pixel intensity at the training tertiles (${report.thresholds.map(t=>t.toFixed(2)).join(", ")} of 255).</p>
    <div class="scroller"><table class="log"><thead><tr><th>Slice</th>${methods().map(k=>`<th>${swatch(k)} ${k}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((s,i)=>`<tr><td>${s.label}</td>${methods().map(k=>`<td>${s.count?report.models[k].slices[i].errors+"/"+s.count:"—"}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
}

document.addEventListener("click",async e=>{
  const el=e.target.closest("[data-action]");
  if(!el || el.disabled) return;
  const {action,id}=el.dataset;
  try{
    switch(action){
      case "close": modal.close();break;
      case "new": configure();break;
      case "configure":configure(job.config);break;
      case "use": configure({dataset:id});break;
      case "import":importManifest();break;
      case "rerun":el.disabled=true;await submit(job.config);break;
      case "resume":case "cancel":el.disabled=true;await api("runs/"+job.id+"/"+action,{});await refresh(true);break;
      case "cell":from=+id[0];to=+id[1];page=0;inspect();break;
      case "sample":showSample(+id);break;
      case "reset":resetFilters();inspect();break;
      case "next":page++;inspect();break;
      case "prev":page--;inspect();break;
      case "slices":showSlices();break;
      case "protocol":
        dialog("Measurement details",`<p>${esc(report.dataset.split)}. Accuracy counts all correct predictions. Macro recall averages per-digit recall equally.</p>
        <p>Timing covers feature extraction and prediction for one in-memory image. Each method warms up on up to 16 images, then runs ${report.config.passes} passes (${num(report.dataset.test*report.config.passes)} calls). Latency bars use the slowest median as their full width. Accuracy bars run from 0 to 100%.</p>
        <p>Timing is always fresh. These are wall-clock measurements on this CPU and include Python overhead. Host load can change the rankings. Repeated test inspection can bias subsequent choices.</p>`);
    }
  }catch(error){notice(error);}
  finally{el.disabled=false;}
});
window.addEventListener("hashchange",()=>{window.scrollTo(0,0);refresh(true);});
refresh();
