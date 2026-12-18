const N = ATLAS.nodes;
const el = id => document.getElementById(id);
for(const node of Object.values(N)){
 // Keep the original figure paths for offline copies, slides and comparisons.
 Object.defineProperty(node, "html", {get(){return el("rep-"+node.id).querySelector(".chapter-copy").innerHTML}});
}
function afterIntro(panel) {
 const body=article.querySelector(".prose");
 const intro=body.querySelector(":scope > p:nth-child(2)")||body.firstElementChild;
 if(intro)intro.after(panel);else body.append(panel);
}
const svg=el("treeSvg"), wrap=el("canvasWrap"), reader=el("readerPane"), article=el("articleWrap");
const small=()=>window.innerWidth<=960;
const esc=s=>String(s??"").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const children=n=>n.childIds.map(id=>N[id]);
const steps=n=>children(n).filter(q=>q.kind==="step");
const link=(n,label)=>'<button type="button" class="go" data-go="'+n.id+'">'+esc(label??n.code+" · "+n.label)+'</button>';
const product=id=>N[id]?.stageId?.startsWith("P");
const allStages=ATLAS.spine;
const reportTitle=document.querySelector(".report-banner h1"),reportSub=document.querySelector(".report-banner p");
const oldTitle=reportTitle.textContent,oldSub=reportSub.textContent;
let homeId,job,planning;
function switchTree(id){
 const active=!!product(id);
 if(active===planning)return;
 planning=active;homeId=planning?"P0":"M0";job=planning?"P3":ATLAS.current;
 ATLAS.spine=allStages.filter(n=>product(n.id)===planning);
 document.body.classList.toggle("product",planning);
 document.querySelector(".stage-chip").textContent=planning?"产品研发 · 对象级粗模":"技术预研 · 归档";
 document.title=planning?"三维重建 · 产品研发路线与粗模验收":"三维重建 · 技术预研";
 el("switchTree").textContent=planning?"技术预研":"产品研发";
 reportTitle.textContent=planning?"三维重建产品研发路线与粗模验收标准":oldTitle;
 reportSub.textContent=planning?"全 A 区 · 对象粗模 · "+ATLAS.buildTs:oldSub;
 el("reportToggleBtn").textContent=planning?"完整方案":"整篇报告";
}
el("switchTree").onclick=()=>{selectNode(planning?"M0":"P0",false);if(small())setMobileTab("graph")};

const fromHash=()=>new URLSearchParams(location.hash.slice(1)).get("node");
const pick=id=>Object.hasOwn(N,id)?id:"P0";
switchTree(pick(fromHash()));
const state={id:pick(fromHash()),filter:"all",expanded:new Set(),focus:true,report:false,tx:0,ty:0,k:1};
function navNode() {return N[state.id===homeId?job:state.id]}
function stage() {return N[navNode().stageId]}
function branch() {
 const n=navNode();
 if(n.depth===2)return N[n.parentId];
 if(n.depth===1)return n;
 return children(n).find(q=>q.id===N[job].parentId)||children(n)[0]||n;
}
const focus=()=>{state.focus=true;state.expanded=new Set([stage().id])};
function overview(){
 state.overview=true;state.focus=false;state.fullTopic=null;
 state.expanded=new Set(ATLAS.spine.map(n=>n.id));
}
if(N[state.id].kind==="step")focus();else overview();
function card(n,more="") {
 return '<button type="button" data-go="'+n.id+'" class="step-entry '+(n.id===state.id?"here":"")+'"><span class="ref">'+esc(n.code)+'</span><span class="name">'+esc(n.label)+more+'</span><span class="pill pill-'+n.status+'">'+esc(n.statusText)+'</span></button>';
}
function group(label,list,classes="") {
 return list.length?'<section class="step-set '+classes+'"><h3>'+esc(label)+'</h3>'+list.map(n=>card(n)).join("")+'</section>':"";
}
function refs(title,list) {
 const block=list.length?'<div class="step-refs"><strong>'+title+'</strong><div>'+list.map(n=>link(n)).join("")+'</div></div>':""; 
 return list.length>4?'<details class="ref-fold"><summary>'+esc(title)+' · '+list.length+' 个关联步骤</summary>'+block+'</details>':block;
}
function proofButton(id) {
 const fragment=document.createElement("template");
 fragment.innerHTML=N[id]?.html||"";
 // The first overview illustration is the workflow, never the map baseline.
 const selector=id==="M0"?'.fig-zoom-btn[data-src$="/fig_3e_top_e.png"]':".fig-zoom-btn";
 return fragment.content.querySelector(selector);
}
function previewStrip() {
 const rows=[["M0","全 A 原版"],["3E-06","核心区"],["3B-11","点云支撑"],["3B-12","删面对照"]];
 const buttons=rows.map(([id,label])=>{
  const btn=proofButton(id);
  if(!btn)return "";
  btn.classList.add("proof-tile");
  btn.querySelector(".zoom-hint")?.remove();
  const caption=document.createElement("span");caption.textContent=label;
  btn.appendChild(caption);
  btn.setAttribute("aria-label","放大"+label+"结果图");
  return btn.outerHTML;
 }).join("");
 return buttons?'<div class="proof-strip" role="group" aria-label="成果图，点击放大">'+buttons+'</div>':"";
}
function compareMaps(target=article.querySelector(".atlas-fig .fig-zoom-btn"),base=proofButton("M0"),captionText="删面副本") {
 if(!target||!base)return;
 const compare=document.createElement("div");
 compare.className="proof-compare";
 compare.innerHTML='<div class="proof-pair-label"><span>左 · 原始粗模</span><span>右 · 删面副本</span></div><div class="proof-pair"><div class="left-panel"></div><span class="split-guide" aria-hidden="true"></span></div><label>在图上左右拖动，或使用下方滑块<input type="range" aria-label="原图与副本的分界位置" min="0" max="100" value="50" step="1"></label>';
 const pair=compare.querySelector(".proof-pair"),range=compare.querySelector("input");
 const before=base.querySelector("img").cloneNode(),after=target.querySelector("img").cloneNode();
 compare.querySelector(".proof-pair-label span:last-child").textContent="右 · "+captionText;
 after.alt=captionText;before.alt="原始粗模";
 pair.prepend(after);
 pair.querySelector(".left-panel").append(before);
 const move=()=>pair.style.setProperty("--position",range.value+"%");
 range.addEventListener("input",move);
 function point(e){
  const box=pair.getBoundingClientRect();
  range.value=String(Math.round(100*(e.clientX-box.left)/box.width));
  move();
 }
 pair.onpointerdown=e=>{
  if(e.button!==0 || !e.isPrimary)return;
  pair.setPointerCapture(e.pointerId);point(e);
 };
 pair.onpointermove=e=>{if(pair.hasPointerCapture(e.pointerId))point(e)};
 pair.ondragstart=e=>e.preventDefault();
 move();
 const caption=target.parentNode.querySelector("figcaption");
 target.replaceWith(compare);
 const links=document.createElement("div");links.className="proof-full";
 for(const [btn,label] of [[base,"放大原版"],[target,"放大副本"]]){
  btn.textContent=label;links.append(btn);
 }
 compare.append(links);
 if(caption)caption.setAttribute("aria-live","off");
 return compare;
}
function groundCompare(){
 const figs=[...article.querySelectorAll(".atlas-fig")];
 if(figs.length!==2)return;
 const original=[proofButton("M0"),proofButton("3E-06")];
 const next=figs.map(s=>s.querySelector(".fig-zoom-btn"));
 if(!original.every(Boolean)||!next.every(Boolean))return;
 const modes=[
  ["外围近看",0,1000,336,160,12275],
  ["核心近看",1,56,0,160,1739],
  ["全 A",0,0,0,0,25602],
  ["核心全貌",1,0,0,0,2390]
 ];
 const body=document.createElement("section");
 body.className="ground-view";body.setAttribute("aria-label","对照原始类别和铺装改判建议");
 body.innerHTML='<div class="ground-choices" role="group" aria-label="切换对照范围"></div><p class="ground-intro" aria-live="polite"></p><p class="ground-key"><span>原判裸土</span><span>候选铺装</span></p>';
 const modeBox=body.firstElementChild;
 const wrap=compareMaps(next[0],original[0],"铺装候选");
 const pair=wrap.querySelector(".proof-pair");
 const [right,left]=[pair.firstElementChild,pair.querySelector(".left-panel img")];
 const [full0,full1]=wrap.querySelectorAll(".proof-full button");
 const range=wrap.querySelector("input");
 const modeNote=document.createElement("p");modeNote.className="ground-note";modeNote.textContent="近看取各区改动最多的 80 m × 80 m 范围。黑色为未判定，白色为无面或区外。";
 const templates=next.map((el,j)=>[original[j],el].map(b=>[b.dataset.src,b.dataset.caption]));
 const buttons=modes.map(([name],i)=>{
   const b=document.createElement("button");b.type="button";b.textContent=name;
   b.onclick=()=>draw(i);modeBox.append(b);return b;
 });
 function draw(i){
   const [name,zone,x,y,side,count]=modes[i];
   const [w,h]=zone?[400,600]:[1488,1860];
   pair.style.aspectRatio=side?"1":w+" / "+h;
   buttons.forEach((b,j)=>b.setAttribute("aria-pressed",String(j===i)));
   body.querySelector(".ground-intro").textContent=name+" · "+count.toLocaleString("zh-CN")+" 个格心从棕色变为灰色";
   for(const [j,im] of [left,right].entries()){
      const [src,caption]=templates[zone][j];
      const b=j?full1:full0;b.dataset.src=src;b.dataset.caption=caption;
      im.src=src;im.loading="eager";
      im.style.cssText="position:absolute;max-width:none;top:"+(-100*y/(side||h))+"%;left:"+(-100*x/(side||w))+"%;width:"+(100*w/(side||w))+"%;height:"+(100*h/(side||h))+"%;image-rendering:"+(side?"pixelated":"auto")+";";
   }
   range.value=50;pair.style.setProperty("--position","50%");
 }
 full1.textContent="放大候选";body.append(wrap,modeNote);
 figs.forEach(f=>f.remove());
 afterIntro(body);
 draw(0);
}

function showBlocks(){
 const rows=ATLAS.periphery,figure=article.querySelector(".atlas-fig"),labels=["缺面率","未判定率","实拍支持率","前景更近"];
 if(!rows?.length||!figure)return;
 const pickTile=new URLSearchParams(location.hash.slice(1)).get("tile");
 let current=rows.find(v=>v.id===pickTile)||rows.find(v=>v.id==="P60")||rows[0],metric=0;
 const panel=document.createElement('section');panel.className="block-review";
 panel.innerHTML='<div class="block-menu" role="group" aria-label="切换外围统计">'+labels.map((key,i)=>'<button type="button" data-metric="'+i+'">'+key+'</button>').join('')+'</div><div class="block-panel"><div><div class="block-grid" role="group" aria-label="外围分块，点选查看详情"><span class="inside-core">核心</span></div><div class="block-key"></div></div><div class="block-read" aria-live="polite"></div></div><p class="block-definition"></p>';
 const buttons=new Map(),grid=panel.querySelector('.block-grid');
 const display=v=>Number.isFinite(v)?v.toLocaleString("zh-CN",{maximumFractionDigits:2}):"—";
 const pct=v=>Number.isFinite(v)?(100*v).toFixed(2)+"%":"无样本";
 const rate=r=>[r.missing/r.area,r.unknown/r.area,r.observed/r.area,r.multi?r.front/r.multi:null][metric];
 const source=figure.querySelector(".fig-zoom-btn");
 source.textContent="放大缺面率分区图";
 source.classList.add("block-print");
 const themes=[["#e0edf2","#93c9d0","#f2d397","#df8f4c","#a44135"],["#eef1f8","#c6d3ec","#99b4d9","#477bb6","#284d84"]];
 function draw(){
  const scheme=metric===2?1:0,colors=themes[scheme];
  for(const el of panel.querySelectorAll("[data-metric]"))el.setAttribute("aria-pressed",String(Number(el.dataset.metric)===metric));
  for(const row of rows){
   const el=buttons.get(row.id),a=rate(row);
   const bin=a==null?-1:a===0?0:a<0.1?1:a<0.25?2:a<0.5?3:4;
   el.style.backgroundColor=bin<0?"#f6f7fa":colors[bin];
   el.style.color=bin>=4-scheme?"white":bin<0?"#687487":"#132b42";
   el.setAttribute('aria-pressed',String(row.id===current.id));
   el.title=row.id+" · "+labels[metric]+" "+pct(a)+(row.partial?" · 小块":"");
   el.setAttribute("aria-label",el.title);
  }
  const r=current,extra=r.check.length?" · 重点复核":"";
  const bold=["缺面率","未判定率","实拍支持率","前景更近"][metric];
  panel.querySelector(".block-key").innerHTML=["0%","0–10%","10–25%","25–50%","≥50%"].map((s,i)=>'<span><i style="background:'+colors[i]+'"></i>'+esc(s)+'</span>').join('')+(metric===3?'<span><i style="background:#f6f7fa"></i>无样本</span>':'');
  panel.querySelector(".block-definition").textContent=(metric===3?"仅统计至少有 3 条有效深度的抽样位置。多数测量提前超过 1 m 计作前景更近。见 3B-13。":"比例按每块有效面积计算。颜色按原值分级。")+" 虚线框表示有效面积不足 2,500 m²。格子表示位置，不代表填满整个方格。";
  const stats=[["有效面积",display(r.area)+" m²"],["实拍支持",display(r.observed)+" m²"],["推断",display(r.inferred)+" m²"],["未判定",display(r.unknown)+" m²"],["缺面",display(r.missing)+" m²"],["建筑高度 P95",r.high==null?"无样本":display(r.high)+" m"],["乔灌木",display(r.tree)+" m²"],["三视角及以上",r.sites?display(r.multi)+" / "+display(r.sites):"无网格样本"],["前景更近",r.multi?display(r.front)+" / "+display(r.multi):"无样本"],["多数前景可解释",r.front?display(r.explained)+" / "+display(r.front):"无样本"]];
  const note=r.missing===r.area?"整块无网格，未指定虚拟表面。":r.multi===0?"缺少三视角深度，前景比例留空。":r.id==="P56"?"前景首交以建筑为主。":r.id==="P60"?"该块缺面面积最大。":r.observed===0?"没有实拍支持标签。":"";
  panel.querySelector(".block-read").innerHTML='<div class="block-name"><strong>'+esc(r.id)+'</strong><span>'+(r.partial?"小块":"常规块")+extra+'</span></div><h4>'+bold+" "+pct(rate(r))+'</h4><dl>'+stats.map(([label,v])=>'<div><dt>'+esc(label)+'</dt><dd>'+esc(v)+'</dd></div>').join("")+'</dl>'+(note?'<p>'+note+'</p>':'');
 }
 for(const r of rows){
  const el=document.createElement("button");el.type="button";el.textContent=r.id;
  el.style.gridArea=r.row+' / '+r.col;
  if(r.partial)el.className="partial";
  el.onclick=()=>{
   current=r;draw();
   const p=new URLSearchParams(location.hash.slice(1));p.set("node","L3-03");p.set("tile",r.id);
   history.replaceState(null,"","#"+p);
  };
  buttons.set(r.id,el);grid.append(el);
 }
 panel.querySelectorAll("[data-metric]").forEach(el=>el.onclick=()=>{metric=Number(el.dataset.metric);draw()});
 figure.prepend(panel);draw();
}

// Only the two interactive maps use the dense cell records. The offline document
// already contains them. Nodes may change while the script is still in flight.
const pendingMaps=new Map();
function loadMap(key,render){
 if(ATLAS[key])return render();
 const msg=document.createElement("div");
 msg.className="body-study";
 msg.setAttribute("role","status");
 msg.textContent="正在打开"+(key==="surface"?"七类地图":"楼体检查图")+"…";
 afterIntro(msg);
 if(!pendingMaps.has(key)){
   const task=new Promise((resolve,reject)=>{
     const tag=document.createElement("script");
     tag.async=true;tag.src=ATLAS.mapFiles[key];
     tag.onload=()=>{tag.remove();ATLAS[key]?resolve():reject()};
     tag.onerror=()=>{tag.remove();reject()};
     document.head.append(tag);
   });
   pendingMaps.set(key,task);
 }
 pendingMaps.get(key).then(()=>{
   if(!msg.isConnected)return;
   msg.remove();render();
 },()=>{
   pendingMaps.delete(key);
   if(!msg.isConnected)return;
   msg.textContent="地图暂时没有载入，仍可先阅读下方结果。 ";
   const retry=document.createElement("button");
   retry.type="button";retry.className="go";retry.textContent="重新加载";
   retry.onclick=()=>{msg.remove();loadMap(key,render)};
   msg.append(retry);
 });
}
let surfaceCache;
async function readSurface(){
 const a=ATLAS.surface;
 const bytes=Uint8Array.from(atob(a.data),c=>c.charCodeAt(0));
 const decoded=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer();
 if(decoded.byteLength!==2*a.width*a.height)throw Error('网格数据不完整');
 const cells=new Uint16Array(decoded);
 if(new Uint8Array(new Uint16Array([1]).buffer)[0]!==1)for(let i=0;i<cells.length;i++)cells[i]=(cells[i]>>8)|(cells[i]<<8);
 const regions={E:new Uint32Array(27),EC:new Uint32Array(27),out:new Uint32Array(27)};
 const objects=new Map(a.objects.map(r=>[r.id,{...r,bbox:[Infinity,Infinity,-1,-1],first:-1}]));
 const index=[null,[],null,null,null,null,null,[]];
 for(const row of objects.values())index[row.id[0]==='V'?7:1][Number(row.id.slice(1))]=row;
 for(let i=0;i<cells.length;i++){
   const c=cells[i];if(!c)continue;
   const key=(c&15)-1,ev=(c>>4)&3,k=key*3+ev;
   regions.E[k]++;(c&64?regions.EC:regions.out)[k]++;
   if(c>>7){
     const item=index[key][c>>7],b=item.bbox,x=i%a.width,y=Math.floor(i/a.width);
     if(item.first<0)item.first=i;
     b[0]=Math.min(b[0],x);b[1]=Math.min(b[1],y);b[2]=Math.max(b[2],x);b[3]=Math.max(b[3],y);
   }
 }
 return {cells,regions,objects,index};
}
async function showSurface(){
 const a=ATLAS.surface,section=document.createElement('section');
 section.className='body-study surface-study';
 const query=new URLSearchParams(location.hash.slice(1));
 const names=['未判定','建筑','道路与铺装','乔灌木','草地','裸土','水体','车辆','缺面'];
 const desc=['类别未定','实拍支持','推断'];
 const zones={E:"全 A",EC:"核心区",out:"外围"};
 const fmt=v=>v.toLocaleString('zh-CN',{maximumFractionDigits:2});
 const whole=[0,0,a.width,a.height];
 const box=()=>zone==="EC"?a.core:whole;
 const palette=[...a.palette,[255,255,255]];
 const context=[178,190,218,203,232,211,220,195].map(x=>[x,x+5,x+8]);
 const code=v=>v&15?(v&15)-1:-1;
 const coreOnly=(c,z)=>z==="E"||Boolean(c&64)===(z==="EC");
 const colour=rgb=>'rgb('+rgb.join(',')+')';
 section.innerHTML='<div class="surf-loading">读取原始格心记录…</div>';
 afterIntro(section);
 let result;
 try{
   surfaceCache=surfaceCache||readSurface();
   result=await surfaceCache;
 }catch(e){
   section.innerHTML='<b>当前浏览器无法展开地图。</b> 可在 3E-06 查看原始类别图和面积。 '+link(N["3E-06"],"看原图");
   return;
 }
 if(!section.isConnected)return;
 const {cells,regions,objects,index}=result;
 const at=(x,y)=>cells[y*a.width+x];
 const byCell=c=>(c>>7)?index[code(c)][c>>7]:null;
 const permitted=(c,z)=>c!==0&&coreOnly(c,z);
 const finite=(key,low,high,other)=>{
    const n=Number(query.get(key));
    return query.has(key)&&Number.isInteger(n)&&n>=low&&n<=high?n:other;
 };
 let zone=Object.hasOwn(zones,query.get('zone'))?query.get('zone'):'E';
 let lab=finite('class',0,8,-1),ev=finite('support',1,2,0);
 let item=null,selected=null,zoom=0,centre=null,view=null;
 section.innerHTML='<div class="body-hot surf-zones" role="group" aria-label="选择范围">'+Object.entries(zones).map(([k,t])=>'<button type="button" data-zone="'+k+'">'+t+'</button>').join('')+'</div>'+
  '<div class="surf-filters"><select aria-label="筛选七类" class="surf-class"><option value="-1">全部类别</option>'+[1,2,3,4,5,6,7,0,8].map(i=>'<option value="'+i+'">'+names[i]+'</option>').join("")+'</select>'+
  '<select aria-label="筛选证据" class="surf-ev"><option value="0">全部证据</option><option value="1">实拍支持</option><option value="2">推断</option></select>'+
  '<div class="surf-search"><input type="search" class="surf-obj" list="atlas-choice" placeholder="C47 / V312" autocomplete="off" aria-label="查找建筑或车辆编号"><datalist id="atlas-choice">'+a.objects.map(r=>'<option value="'+r.id+'">'+(r.id[0]==="V"?"车辆":"建筑")+(r.cells?"":" · 顶视未见")+'</option>').join("")+'</datalist><button type="button" aria-label="查找候选编号">查</button></div></div>'+
  '<div class="surf-metric"></div>'+
  '<div class="surf-plot"><div class="surf-fit"><canvas tabindex="0" aria-label="顶视格网，点图查看。方向键选格，加减号缩放。"></canvas><span class="surf-pin" hidden></span></div></div>'+
  '<div class="surf-zoom"><span class="surf-scale"></span><button type="button" data-zoom="-1" aria-label="缩小地图">−</button><button type="button" data-zoom="1" aria-label="放大地图">＋</button><button type="button" data-zoom="0">复位</button></div>'+
  '<div class="surf-read" aria-live="polite"></div><div class="surf-legend" role="group" aria-label="点击类别筛选">'+[1,2,3,4,5,6,7,0,8].map(i=>'<button data-class="'+i+'"><i style="background:'+colour(palette[i])+'"></i>'+names[i]+'</button>').join('')+'</div>';
 const one=s=>section.querySelector(s), many=s=>[...section.querySelectorAll(s)];
 const field=one('.surf-class'),evidence=one('.surf-ev'),target=one('.surf-obj');
 const fit=one('.surf-fit'),canvas=one('canvas'),ctx=canvas.getContext('2d',{willReadFrequently:true});
 const pin=one('.surf-pin'),info=one('.surf-read'),notes=one('.surf-metric');
 const inView=([x,y],b)=>x>=b[0]&&y>=b[1]&&x<b[0]+b[2]&&y<b[1]+b[3];
 const middle=b=>[b[0]+Math.floor(b[2]/2),b[1]+Math.floor(b[3]/2)];
 const clamp=(v,a,b)=>Math.min(b,Math.max(v,a));
 function save(){
   const h=new URLSearchParams();h.set('node','D-09');
   if(zone!=='E')h.set('zone',zone);
   if(lab>=0)h.set('class',lab);
   if(ev)h.set('support',ev);
   if(item)h.set('item',item.id);
   if(selected){h.set("x",selected[0]);h.set("y",selected[1])}
   if(zoom)h.set("z",zoom);
   history.replaceState(null,'','#'+h.toString());
 }
 function locationOf(r){
    if(r.first<0)return null;
    const [x0,y0,x1,y1]=r.bbox;
    const mid=[(x0+x1)/2,(y0+y1)/2];
    let best=Infinity,target=null;
    for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
      const dist=(x-mid[0])**2+(y-mid[1])**2;
      if(dist<best&&byCell(at(x,y))===r){target=[x,y];best=dist}
    }
    return target;
 }
 function selectItem(id){
    item=objects.get(id)||null;zone="E";lab=-1;ev=0;zoom=0;centre=null;selected=null;
    if(!item)return;
    selected=locationOf(item);
    if(!selected)return;
    const [x,y,x2,y2]=item.bbox;centre=selected;
    const extent=Math.max((x2-x+1)/a.width,(y2-y+1)/a.height);
    zoom=clamp(Math.floor(Math.log2(.55/extent)),0,6);
 }
 function missing(r){
    if(r.reason==='outside')return '仅在有效区外的 '+r.solo+' 个格心命中。';
    if(r.reason==='no_grid_centre')return '单独取出仍未命中半米格心。';
    if(r.reason==='occluded')return '有效区内全部被挡住。上层为'+r.cover.map((n,i)=>n?names[i]+' '+n+' 格':'').filter(Boolean).join('、')+'。';
    return '未在顶视格心命中。';
 }
 function describeItem(r){
    const b=ATLAS.buildings.find(m=>m.id===r.id);
    const status=b?(b.official?'建筑原编号 '+b.official:'建筑候选，未编号'):'车辆候选';
    const text='<div><b>'+r.id+' · '+status+'</b>　共 '+fmt(r.faces)+' 面，其中 '+fmt(r.observed_faces)+' 面有实拍支持。</div>';
    let detail=!r.cells?missing(r):'整组顶面 '+fmt(r.cells/4)+' m²，'+fmt(r.observed/4)+' m² 有实拍支持。';
    if(b?.trial==="canopy_conflict")detail+='照片提示可能是树冠。';
    return text+detail+' '+(b?'<a class="case-cross" href="#node=3B-16&amp;case='+r.id+'">查楼体证据 →</a>':'<a class="case-cross" href="#node=D-10">查车辆遮挡 →</a>');
 }
 function read(){
    pin.hidden=!selected||!inView(selected,view);
    if(!selected){
       info.innerHTML=item?describeItem(item):((lab!==-1||ev)?'已淡化其他表面。点击可查原始类别。':'点图查证据，按 ＋ 放大。灰蓝为范围外，缺面留白。');
       return;
    }
    const [x,y]=selected,c=at(x,y);
    pin.style.left=(100*(x-view[0]+.5)/view[2])+'%';pin.style.top=(100*(y-view[1]+.5)/view[3])+'%';
    if(!permitted(c,zone)){info.textContent='所选位置在当前统计范围外。';return}
    const key=code(c),id=byCell(c);
    const details=key===8?'无三角面，保持空白':key===0?'有网格，类别未定':desc[(c>>4)&3];
    let txt='<b>'+names[key]+' · '+details+'</b>　'+(c&64?'核心区':'外围')+' · 第 '+(x+1)+' 列，第 '+(y+1)+' 行';
    if(id)txt+=describeItem(id);
    else if(key===1||key===7)txt+='<div>这一格已有类别，未分到候选组。</div>';
    info.innerHTML=txt;
 }
 function fitCanvas(){
   if(!view||!section.isConnected)return;
   const plot=one('.surf-plot');
   const scale=Math.min((plot.clientWidth-8)/view[2],(plot.clientHeight-8)/view[3]);
   if(scale>0){fit.style.width=(view[2]*scale)+'px';fit.style.height=(view[3]*scale)+'px'}
 }
 function render(persist=true){
   if(lab===0||lab===8)ev=0;
   evidence.disabled=lab===0||lab===8;
   target.setCustomValidity('');field.value=String(lab);evidence.value=String(ev);target.value=item?.id||'';
   many('[data-zone]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.zone===zone)));
   many('[data-class]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.class===lab)));
   const region=box(),mid=centre||middle(region);
   const [ox,oy,ow,oh]=region,w=Math.ceil(ow/2**zoom),h=Math.ceil(oh/2**zoom);
   const dx=clamp(mid[0]-Math.floor(w/2),ox,ox+ow-w),dy=clamp(mid[1]-Math.floor(h/2),oy,oy+oh-h);
   view=[dx,dy,w,h];
   const pixels=ctx.createImageData(w,h),pix=pixels.data;
   const chosenClass=item?(item.id[0]==='V'?7:1):-1,chosenID=item?Number(item.id.slice(1)):0;
   for(let y=dy,t=0;y<dy+h;y++){
     const end=y*a.width+dx+w;
     for(let p=end-w;p<end;p++,t+=4){
        const c=cells[p];if(!permitted(c,zone))continue;
        const key=code(c),level=(c>>4)&3;
        const on=item?(chosenClass===key&&(c>>7)===chosenID):(lab===-1||key===lab)&&(!ev||ev===level);
        const rgb=key===8||on?palette[key]:context[key];
        pix[t]=rgb[0];pix[t+1]=rgb[1];pix[t+2]=rgb[2];pix[t+3]=255;
     }
   }
   canvas.width=w;canvas.height=h;
   ctx.putImageData(pixels,0,0);
   canvas.style.imageRendering=zoom>=2?'pixelated':'auto';
   fitCanvas();
   const r=regions[zone],coverage=r.reduce((a,b)=>a+b,0);
   const total=r.reduce((n,x,i)=>n+((lab===-1||Math.floor(i/3)===lab)&&(!ev||ev===i%3)?x:0),0);
   const count=item?item.cells:total;
   const full=!item&&lab===-1&&!ev;
   const text=item?item.id+' 顶视':(lab===-1?(ev?desc[ev]:'有效范围'):names[lab]+(ev?' · '+desc[ev]:''));
   const totalNote=full?'有面 '+(100*(1-r[24]/coverage)).toFixed(2)+'%':zones[zone]+'　'+fmt(coverage/4)+' m²';
   notes.innerHTML='<b>'+text+'　'+fmt(count/4)+' m²</b><span>'+totalNote+'</span>';
   one('.surf-scale').textContent='图宽 '+fmt(w/2)+' m　·　'+2**zoom+' 倍';
   one('[data-zoom="-1"]').disabled=zoom===0;
   one('[data-zoom="1"]').disabled=zoom===6;
   read();if(persist)save();
 }
 function choose(x,y){
    if(item){item=null;target.value=''}
    selected=[clamp(x,0,a.width-1),clamp(y,0,a.height-1)];
    if(!inView(selected,view)){
       if(!inView(selected,box())){selected=null;read();save();return}
       centre=selected;render();return;
    }
    read();save();
 }
 function scale(step){
   if(!step){selectItem('');render();return}
   zoom=clamp(zoom+step,0,6);centre=selected||middle(view);
   render();
 }
 many('[data-zoom]').forEach(b=>b.onclick=()=>scale(+b.dataset.zoom));
 many('[data-zone]').forEach(b=>b.onclick=()=>{zone=b.dataset.zone;item=null;selected=null;zoom=0;centre=null;render()});
 const changeClass=k=>{lab=k;item=null;selected=null;render()};
 field.onchange=()=>changeClass(+field.value);
 evidence.onchange=()=>{ev=+evidence.value;item=null;selected=null;render()};
 many('[data-class]').forEach(b=>b.onclick=()=>changeClass(+b.dataset.class===lab?-1:+b.dataset.class));
 const lookup=()=>{
    const key=target.value.trim().toUpperCase(), m=/^([BCV])0*(\d{1,3})$/.exec(key);
    if(!key){selectItem('');render();return}
    const id=m?(m[1]==='B'?ATLAS.buildings.find(b=>b.official===Number(m[2]))?.id:
      m[1]+String(+m[2]).padStart(m[1]==="C"?2:3,"0")):null;
    if(!objects.has(id)){
      target.setCustomValidity("输入 C01 至 C53、V001 至 V396 或原建筑编号 B01 至 B39");
      target.reportValidity();return;
    }
    target.setCustomValidity("");selectItem(id);render();
 };
 target.onkeydown=e=>{if(e.key==="Enter"&&!e.isComposing){e.preventDefault();lookup();target.blur()}};
 target.oninput=()=>{target.setCustomValidity("");if(/^(?:C\d\d|V\d\d\d)$/i.test(target.value)&&objects.has(target.value.toUpperCase()))lookup()};
 target.onfocus=()=>target.select();
 one('.surf-search button').onclick=lookup;
 canvas.onclick=e=>{
    const box=canvas.getBoundingClientRect(),[x,y,w,h]=view;
    const px=x+clamp(Math.floor(w*(e.clientX-box.left)/box.width),0,w-1);
    const py=y+clamp(Math.floor(h*(e.clientY-box.top)/box.height),0,h-1);
    const previous=item;
    choose(px,py);
    if(previous)render();
 };
 canvas.onkeydown=e=>{
    e.stopPropagation();
    const shift={ArrowUp:[0,-1],ArrowRight:[1,0],ArrowDown:[0,1],ArrowLeft:[-1,0]}[e.key];
    if(shift){
      e.preventDefault();const [x,y]=selected||middle(view),previous=item;
      choose(x+shift[0],y+shift[1]);if(previous)render();
    }else if(['+','=','-','0'].includes(e.key)){
      e.preventDefault();scale(e.key==='-'?-1:e.key==='0'?0:1);
    }
 };
 if(objects.has(query.get("item")))selectItem(query.get('item'));
 const mark=[finite('x',0,a.width-1,-1),finite('y',0,a.height-1,-1)];
 if(inView(mark,box())&&(!item||byCell(at(...mark))===item))selected=mark;
 zoom=finite('z',0,6,zoom);centre=selected;
 render(false);
 if(typeof ResizeObserver!=="undefined"){
   const resize=new ResizeObserver(fitCanvas);
   resize.observe(one('.surf-plot'));
   const closer=new MutationObserver(()=>{if(!section.isConnected){resize.disconnect();closer.disconnect()}});
   closer.observe(article,{childList:true});
 }
}
function showDevelopment(){
 const {seeds,links}=ATLAS.development,bands=[...new Set(links.map(l=>l.band))];
 const panel=document.createElement('section');
 panel.className="body-study rt-study";
 const h=new URLSearchParams(location.hash.slice(1));
 let route=links.find(r=>r.index===Number(h.get("link")))||links[1];
 let j=seeds.indexOf(Number(h.get("seed")));
 if(j<0)j=0;
 panel.innerHTML='<div class="body-control"><b>每条链路算了六次</b><span>数字为有效路径数</span></div>'+
  '<div class="body-hot" role="group" aria-label="切换频段">'+bands.map(b=>'<button data-band="'+b+'">'+b+' GHz</button>').join('')+'</div>'+
  '<div class="rt-info"></div><div class="rt-grid"></div>'+
  '<div class="rt-readout" aria-live="polite"></div>';
 const grid=panel.querySelector(".rt-grid"),buttons=[...panel.querySelectorAll("[data-band]")];
 const caption=(l,i)=>l.counts[i]?l.counts[i]+' 条有效路径，损耗 '+l.loss_db[i].toFixed(2)+' dB，'+(l.los[i]?'有直达路径':'无直达路径'):'没有有效路径，损耗无可用值';
 const code=l=>'L'+String(l.index).padStart(2,'0');
 const cell=(l,i)=>code(l)+' · 种子 '+seeds[i]+' · '+caption(l,i);
 function mark(save){
   grid.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.idx===route.index&&+b.dataset.run===j)));
   const samples=j<3?'100 万':'300 万';
   panel.querySelector('.rt-readout').innerHTML='<b>'+code(route)+' · '+route.band+' GHz · 种子 '+seeds[j]+'</b><div>'+caption(route,j)+'。</div><div>本次每源采样 '+samples+' 条射线。'+code(route)+' 共 '+route.outages+' 次未找到有效路径。</div>';
   if(save)history.replaceState(null,'','#node=D-08&link='+route.index+'&seed='+seeds[j]);
 }
 function draw(save){
   const batch=links.filter(r=>r.band===route.band);
   buttons.forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.band===route.band)));
   panel.querySelector('.rt-info').textContent='共 '+batch.length+' 条链路，'+batch.reduce((c,r)=>c+r.outages,0)+' / 72 次无路径。点格子查损耗。';
   grid.innerHTML='<span>每源</span><b>100 万条</b><b>300 万条</b><span>种子</span>'+seeds.map(k=>'<span>'+k+'</span>').join('')+
    batch.map(r=>'<span>'+code(r)+'</span>'+r.counts.map((n,i)=>'<button type="button" data-idx="'+r.index+'" data-run="'+i+'" aria-label="'+cell(r,i)+'" class="'+(n?'ok':'outage')+'">'+n+'</button>').join('')).join('');
   mark(save);
 }
 buttons.forEach(b=>b.onclick=()=>{route=links.find(l=>l.band===Number(b.dataset.band));draw(true)});
 grid.onclick=event=>{
    const b=event.target.closest('button');if(!b)return;
    route=links[+b.dataset.idx-1];j=+b.dataset.run;mark(true);
 };
 afterIntro(panel);
 draw(false);
}
function showTowers(){
 const rows=ATLAS.towers, q=new URLSearchParams(location.hash.slice(1));
 const rules=[
  ['above24','24 米点云','同列采样点高出局部地面 24 米以上，属于与该候选重合最多的共边连片区。'],
  ['above48','48 米点云','同列采样点高出局部地面 48 米以上，属于与该候选重合最多的共边连片区。'],
  ['near','2 米内有点','格心到最近保留点的三维距离不超过 2 米。这个点也可能在侧墙上。'],
  ['depth','三张支持','至少三张训练照片中，深度与从相机看到的第一层网格都在预计位置的 1 米内。'],
  ['face','命中原面','至少三张照片同时满足深度条件，且从相机首先看到的都是格心所在的原三角面。']
 ];
 const fmt=v=>v.toLocaleString("zh-CN",{maximumFractionDigits:2});
 const study=document.createElement('section');
 study.className="body-study tower-study";
 const name=r=>{
   const b=ATLAS.buildings.find(v=>v.id===r.id);
   return r.id+" · "+(b.official?"原编号 "+b.official:"未编号")+" · "+fmt(b.height)+" m";
 };
 const hot=ATLAS.buildings.filter(b=>b.trial==="building_review");
 study.innerHTML='<div class="body-control"><b>看轮廓里的证据</b><select aria-label="高处点云与深度候选">'+rows.map(r=>'<option value="'+r.id+'">'+name(r)+'</option>').join('')+'</select></div>'+
 '<div class="body-hot" role="group" aria-label="五组疑似漏收">'+hot.map(b=>'<button type="button" data-tower="'+b.id+'">'+b.id+'</button>').join('')+'</div>'+
 '<div class="tower-deck"><div class="tower-map"></div><div class="tower-pick" role="group" aria-label="选择一种检查">'+rules.map(([key,label])=>'<button type="button" data-rule="'+key+'"><span>'+label+'</span><b></b><i></i></button>').join('')+'</div></div>'+
 '<div class="tower-key"><span>符合</span><span>未达条件</span><span>空白不计</span><span>每格 0.5 m</span></div>'+
 '<div class="tower-summary" aria-live="polite"></div><div class="tower-extra"></div>';
 const select=study.querySelector("select");
 const quick=[...study.querySelectorAll('[data-tower]')],choices=[...study.querySelectorAll('[data-rule]')];
 let r=rows.find(r=>r.id===q.get("case"))||rows.find(r=>r.id==="C47");
 let k=rules.findIndex(d=>d[0]===q.get('metric'));
 if(k<0)k=3;
 function plot(){
   const paths=["",""],label=r.id+" "+rules[k][1]+"，"+r.n+" 格中 "+r.hits[k]+" 格符合";
   r.map.forEach((line,y)=>{
     const type=x=>line[x]==="0"?-1:((parseInt(line[x],36)-1)>>k)&1;
     let x=0;
     while(x<line.length){
       const a=x,bin=type(x++);
       while(x<line.length&&bin===type(x))x++;
       if(bin>=0)paths[bin]+="M"+a+" "+y+"h"+(x-a)+"v1H"+a+"z";
     }
   });
   return '<svg role="img" shape-rendering="crispEdges" aria-label="'+label+'" viewBox="-1 -1 '+(r.map[0].length+2)+' '+(r.map.length+2)+'">'+paths.map((p,i)=>p?'<path fill="'+(i?'#0b756f':'#ced9e4')+'" d="'+p+'"/>':'').join('')+'</svg>';
 }
 function draw(save){
   select.value=r.id;
   quick.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.tower===r.id)));
   choices.forEach((button,i)=>{
     const share=100*r.hits[i]/r.n;
     button.setAttribute("aria-pressed",String(k===i));
     button.querySelector('b').textContent=share.toFixed(1)+"%";
     button.querySelector('i').style.setProperty('--fraction',share+"%");
   });
   study.querySelector(".tower-map").innerHTML=plot();
   study.querySelector(".tower-summary").innerHTML='<b>'+r.id+' · '+rules[k][1]+'　'+fmt(r.hits[k])+' / '+fmt(r.n)+' 格</b><div>'+rules[k][2]+'</div>';
   study.querySelector(".tower-extra").innerHTML='整组 '+fmt(r.n/4)+' m²，核心内 '+fmt(r.core/4)+' m²。四种点云检查通过 '+r.matches+' 次。<br><a class="case-cross" href="#node=3E-10&amp;case='+r.id+'">看 '+r.id+' 的楼体筛选与照片核对 →</a>　<a class="case-cross" href="#node=D-09&amp;item='+r.id+'">在全区定位 →</a>';
   if(save)history.replaceState(null,"","#node=3B-16&case="+r.id+"&metric="+rules[k][0]);
 }
 const change=id=>{r=rows.find(v=>v.id===id);draw(true)};
 select.onchange=()=>change(select.value);
 quick.forEach(b=>b.onclick=()=>change(b.dataset.tower));
 choices.forEach((b,i)=>b.onclick=()=>{k=i;draw(true)});
 afterIntro(study);
 draw(false);
}
function showBuildings(){
 const rows=ATLAS.buildings, table=article.querySelector(".prose .table-wrap");
 if(!rows?.length||!table)return;
 const chosen=new URLSearchParams(location.hash.slice(1)).get('case');
 const review=rows.filter(v=>v.trial!=="unchanged");
 const fmt=v=>v.toLocaleString("zh-CN",{maximumFractionDigits:2});
 const sum=a=>a.reduce((x,y)=>x+y,0);
 const percent=(n,d)=>d?(100*n/d).toFixed(1)+"%":"—";
 const status=v=>v.official?"原编号 "+v.official:v.gate.includes('roof_fraction')?"屋面占比不足":"面积不足";
 const body=document.createElement('section');body.className='body-study';
 const bar=(key,v)=>{
   const names=["不足","建筑","地表","乔灌木","车辆"],colors=["#d7dfe6","#396c9f","#be8744","#25786b","#8b6b9c"];
   const desc=[1,3,2,4,0].filter(i=>v[i]).map(i=>names[i]+" "+fmt(v[i])+" ("+percent(v[i],sum(v))+")").join(" · ");
   return '<div class="row-bar"><b>'+key+'</b><span aria-hidden="true">'+[1,3,2,4,0].map(i=>'<i style="width:'+100*v[i]/(sum(v)||1)+'%;background:'+colors[i]+'"></i>').join('')+'</span><div>'+esc(desc)+'</div></div>';
 };
 body.innerHTML='<div class="body-control"><b>逐候选复查</b><select aria-label="查看全部楼体候选">'+rows.map(r=>'<option value="'+r.id+'">'+r.id+' · '+status(r)+'</option>').join('')+'</select></div><div class="body-hot" role="group" aria-label="跳转到六个复核项">'+review.map(r=>'<button type="button" data-case="'+r.id+'">'+r.id+'</button>').join('')+'</div><div class="body-focus" aria-live="polite"></div>';
 const select=body.querySelector('select'),hot=[...body.querySelectorAll('[data-case]')];
 function draw(r,save){
  select.value=r.id;
  for(const b of hot)b.setAttribute("aria-pressed",String(b.dataset.case===r.id));
  const reason=r.trial==='canopy_conflict'?'疑似树冠，暂缓使用':r.trial==='building_review'?'疑似漏收，未自动编号':r.official?'保留原编号':'维持原筛选结果';
  const marks=r.pairs.map((n,i)=>n?n+' 处'+['屋面','墙面','树冠','难辨'][i]:'').filter(Boolean).join("，");
  const foot=sum(r.pairs)?'其中有 '+marks+'。':'没有符合条件的配对。';
  const walls=r.wall.map((w,i)=>'<div><span>'+['低','中','高'][i]+'层</span><i><em style="width:'+100*w/72+'%"></em></i><b>'+w+' / 72</b></div>').join('');
  body.querySelector('.body-focus').innerHTML='<div class="body-decision"><b>'+r.id+' · '+status(r)+'</b><span>'+reason+'</span></div><div class="body-facts">相对高度 '+fmt(r.height)+' m　屋面占比 '+r.roof.toFixed(2)+'%　实拍屋面投影 '+fmt(r.direct)+' m²</div><div class="body-walls"><b>先遇到实拍墙面的方向数</b>'+walls+'</div>'+bar("上部格",r.top)+bar("全部面",r.face)+'<div class="body-pairs"><b>双视角核对</b>　'+r.points+' 处中 '+sum(r.pairs)+' 处配对。'+foot+'</div>';
  body.querySelector('.body-focus').insertAdjacentHTML('beforeend','<a class="case-cross" href="#node=3B-16&amp;case='+r.id+'">看 '+r.id+' 的点云与深度证据 →</a>');
  if(save){
    const h=new URLSearchParams();h.set('node','3E-10');h.set('case',r.id);
    history.replaceState(null,"","#"+h.toString());
  }
 }
 for(const b of hot)b.onclick=()=>draw(rows.find(v=>v.id===b.dataset.case),true);
 select.onchange=()=>draw(rows.find(v=>v.id===select.value),true);
 const fold=document.createElement("details");fold.innerHTML="<summary>对照 6 个复核项的数值</summary>";
 table.before(fold);fold.append(table);
 afterIntro(body);
 draw(rows.find(r=>r.id===chosen)||review[0],false);
}
function reviewPaths(){
 const rows=ATLAS.reviewPaths||[];
 if(!rows.length)return '';
 return '<section class="review-paths" aria-label="待核问题的回查路径"><strong>从问题回到对应步骤</strong>'+rows.map(x=>'<details><summary>'+esc(x.title)+'</summary><div class="return-body">'+esc(x.finding)+'<div class="return-links">'+link(N[x.to],"回查 "+x.to+" "+N[x.to].label)+'<span aria-hidden="true">→</span>'+link(N[x.back],"复核 "+x.back+" "+N[x.back].label)+'</div>'+esc(x.how)+'</div></details>').join('')+'</section>';
}
function latestChecks(){
 const latest=ATLAS.recentChecks||[];
 if(!latest.length)return "";
 const row=k=>link(N[k],(N[k].status==="active"?"进行中 · ":"")+N[k].label);
 return '<nav class="recent-checks" aria-label="近期核查"><span>近期核查</span>'+latest.map(row).join("")+'</nav>';
}
function shortcuts(){
 return '<nav class="quick-study" aria-label="快速核查">'+[['L3-02','核心楼体'],['3E-10','候选查询'],['L3-03','外围地图'],['L3-04','回查问题'],['D','浏览说明']].map(([k,t])=>link(N[k],t)).join('')+'</nav>';
}
let homeImages;
function showReading(n,markup){
 homeImages?.disconnect();
 if(n.id!=="M0"||!("IntersectionObserver" in window)){article.innerHTML=markup;return}
 // Load the summary diagram now and defer the four large inspection images until scrolling.
 const tpl=document.createElement("template");
 tpl.innerHTML=markup;
 const targets=[...tpl.content.querySelectorAll(".proof-strip img, img[src$='/fig_3e_top_e.png']")];
 for(const img of targets){
    img.dataset.deferred=img.getAttribute("src");
    img.removeAttribute("src");
 }
 article.replaceChildren(tpl.content);
 homeImages=new IntersectionObserver((entries,observer)=>{
   for(const item of entries)if(item.isIntersecting){
      const img=item.target;
      img.src=img.dataset.deferred;observer.unobserve(img);
   }
 },{root:reader,rootMargin:"20px"});
 for(const img of targets)homeImages.observe(img);
}
function teachM2(n){
 const body=article.querySelector(".prose");
 for(const row of body.querySelectorAll("tr")){
    const c=row.cells[2], palette={"红色":"#dc3c3c","灰色":"#78787d","深绿色":"#288c3c","浅绿色":"#6ec86e","棕色":"#967850","蓝色":"#3c6ec8","黄色":"#fad23c","黑色":"#000"};
    if(c&&Object.hasOwn(palette,c.textContent.trim())){
       const swatch=document.createElement("i");
       swatch.style.cssText="display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;background:"+palette[c.textContent.trim()];
       c.prepend(swatch);c.style.whiteSpace="nowrap";
    }
 }
 const drill={"2A":["2A-02","2A-02","2A-03","2A-01","2A-03"],"2B":["2B-01","2B-02","2B-02"],"M2":["2A","2B","2C"],"2C":["2C-01","2C-02"],"2D":["2D-01","2D-02","2D-02"]}[n.id];
 if(drill)body.querySelectorAll("ol:first-of-type > li").forEach((li,i)=>{
   const id=drill[i];if(id)li.insertAdjacentHTML("beforeend"," "+link(N[id],id+" ›"));
 });
}
// Treat each crop as one optional, checksum-pinned asset, not a second navigation.
// Offline copies load local HTML directly (file URLs cannot use fetch).
let closePreview;
async function openPreview(frame,file,suffix){
 if(location.protocol==="file:"){frame.src=file+suffix;return}
 const pending=new AbortController();
 let href;
 closePreview=()=>{
   pending.abort();
   if(href)URL.revokeObjectURL(href);
   closePreview=null;
 };
 const slot=frame.parentNode;
 slot.dataset.loading="正在打开三维局部…";
 try{
   const path=location.hostname==="3d.mingqiguo.com"?file.replace(/\.html$/,""):file;
   const res=await fetch(path,{signal:pending.signal,mode:"same-origin"});
   if(!res.ok)throw Error("mesh");
   const raw=await res.arrayBuffer();
   const hash=new Uint8Array(await crypto.subtle.digest("SHA-256",raw));
   if(Array.from(hash,b=>b.toString(16).padStart(2,"0")).join("")!==ATLAS.previewHashes[file])throw Error("checksum");
   if(!frame.isConnected||pending.signal.aborted)return;
   // A blob has no relative base URL. Resolve the bundled Three.js script here.
   const content=new TextDecoder().decode(raw).replace('src="view-mesh.js"','src="'+new URL("view-mesh.js",location.href).href+'"');
   href=URL.createObjectURL(new Blob([content],{type:"text/html;charset=utf-8"}));
   frame.src=href+suffix;
 }catch(e){
   if(!pending.signal.aborted){
     const hint=document.createElement("p");
     hint.textContent="三维文件尚未完整载入。可以关闭后重试，或查看下方静态图。";
     frame.replaceWith(hint);
   }
 }finally{
   if(!pending.signal.aborted)delete slot.dataset.loading;
 }
}
// A single click loads only the requested crop. Remove the canvas and its context on close.
function offerPreview(n){
 const mode={"1C":"shape","2B":"color","3B":"shape","3E-06":"proof","D-01":"color"}[n.id];
 if(!mode)return;
 const early=n.id==="1C"||n.id==="2B", kb=ATLAS.previewKiB[early?0:1];
 const what=early?"东侧小样":"核心区局部", title=what+" · 三维预览";
 const launch="打开"+what+"三维预览 · "+kb+" KiB";
 const box=document.createElement("section");
 box.className="sample-view";
 box.innerHTML='<button type="button" aria-expanded="false"></button><p>拖动旋转，滚轮或双指缩放。在同一视角切换白模、类别和证据。</p><div></div>';
 const btn=box.querySelector("button"),slot=box.querySelector("div");
 btn.textContent=launch;
 btn.onclick=()=>{
   const open=!slot.firstChild;
   if(open){
     const f=document.createElement("iframe");
     f.title=title;
     slot.append(f);
     openPreview(f,early?ATLAS.l1Viewer:ATLAS.streetViewer,mode==="color"?"":"#"+mode);
   }else{
     closePreview?.();
     delete slot.dataset.loading;
     slot.replaceChildren();
   }
   btn.textContent=open?"关闭三维预览":launch;
   btn.setAttribute("aria-expanded",String(open));
   if(open){
     // A trigger at the bottom of a phone screen can place all the controls below the fold.
     const fits=box.offsetHeight<=reader.clientHeight;
     (fits?box:slot.firstChild).scrollIntoView({block:fits?"nearest":"start",behavior:"instant"});
   }
 };
 article.querySelector(".prose .atlas-fig").before(box);
}
function drawArticle(){
 closePreview?.();
 const n=N[state.id], siblings=n.depth===2?children(N[n.parentId]).filter(a=>(a.kind==="step")===(n.kind==="step")):[], pos=siblings.indexOf(n);
 const jump=n.depth===2?link(N[n.parentId],"← "+N[n.parentId].code+" "+N[n.parentId].label):n.depth===1?link(N[n.parentId],"← "+N[n.parentId].code+" 阶段总览"):"";
 const total=n.depth===1?steps(n).length:0;
 const toc=total>6?'<button type="button" class="go goto-steps">查看全部 '+total+' 步 ↓</button>':'';
 const meta='<div class="meta-row">'+jump+toc+'<span class="pill pill-'+n.status+'">'+esc(n.statusText)+'</span>'+(n.depth===0?'<span>'+esc(n.chapter)+'</span>':"")+'</div>';
 const detail=n.kind==="step";
 const leads=n.requires.map(i=>N[i]);
 const next=ATLAS.order.map(id=>N[id]).filter(q=>q.requires.includes(n.id));
 let head="",tail="";
 if(n.id==="M3"){
   head='<div class="focus-card"><div class="now-label"><span>全 A 作业快照</span><span>'+esc(ATLAS.queueTs)+'</span></div><strong>'+esc(ATLAS.queueHeadline)+'</strong><p>'+esc(ATLAS.queueDetail)+'</p>'+link(N[job],"查看 "+N[job].code+" · "+N[job].label+" →")+latestChecks()+'</div>';
 }
 if(n.id==="M0"){
    tail=latestChecks()+previewStrip()+shortcuts();
 } else if (n.depth===0) {
    head+=group(n.id==="M4"?"已归档试验":"支线与进度",children(n));
 } else if (n.depth===1){
    const list=steps(n);
    head+=sectionList(n,group("分步查看 · "+list.length+" 步",list));
    tail+=group("相关风险与工程记录",children(n).filter(q=>q.kind!=="step"));
 } else if(detail) {
    if(n.job)head+='<div class="job-note"><strong>'+esc(n.job.status)+'</strong>　'+esc(n.job.note==="—"?n.job.task:n.job.note)+'<small>'+esc(ATLAS.queueTs)+'</small></div>';
    head+=refs("依据",leads);
    tail+=refs("后续",next);
 }
 const seq=detail?siblings:ATLAS.order.map(id=>N[id]).filter(x=>product(x.id)===planning&&x.kind!=="step");
 const i=seq.indexOf(n), prev=seq[i-1], nextPage=seq[i+1];
 if(i>=0)tail+='<div class="node-nav">'+(prev?link(prev,"← "+prev.code+" "+prev.label):"<span></span>")+(nextPage?link(nextPage,nextPage.code+" "+nextPage.label+" →"):link(N[homeId],"回到总览"))+'</div>';
 showReading(n,meta+'<h2 class="article-title">'+esc(n.title)+'</h2><div class="prose">'+n.html+'</div>'+head+tail);
 if(toc)article.querySelector(".goto-steps").onclick=()=>{
   const menu=article.querySelector(".step-set");
   menu.querySelector("button")?.focus({preventScroll:true});menu.scrollIntoView({block:"start"});
 };
 if(n.id==="P0"){
 const nav=document.createElement("nav");nav.className="plan-links";
 nav.setAttribute("aria-label","按对象查看建模和验收");
 nav.innerHTML=[["P2B","建筑"],["P2C","车辆"],["P2D","树冠"],["P2A","地面"],["P4A","验收总表"]].map(([i,label])=>link(N[i],label)).join("");
 afterIntro(nav);
 }
 if(n.stageId==="M2")teachM2(n);
 offerPreview(n);
 reader.scrollTop=0;
 if (n.id==="L3-04"&&n.status==="risk"){
   const temp=document.createElement("template");temp.innerHTML=reviewPaths();
   afterIntro(temp.content);
 }
 if (n.id==="3B-12")compareMaps();
 if (n.id==="3E-20")groundCompare();
 if (n.id==="L3-03")showBlocks();
 if (n.id==="3E-10")showBuildings();
 if (n.id==="3B-16")loadMap("towers",showTowers);
 if (n.id==="D-08")showDevelopment();
 if (n.id==="D-09")loadMap("surface",showSurface);
 bindLightboxButtons(article);
}
function topicList(n) {
 const spec=ATLAS.stepTopics?.[n.id];
 if(!spec)return [];
 const all=steps(n),pos=spec.map(([id])=>all.findIndex(v=>v.id===id));
 return spec.map(([id,text],i)=>({id,text,items:all.slice(pos[i],pos[i+1])}));
}
function sectionList(n,all) {
 const topics=topicList(n);
 if(!topics.length)return all;
 return topics.map(({text,items})=>group(text+" · "+items.length+" 步",items)).join("");
}
function selectedTopic(n) {
 const list=topicList(n);
 if(!list.length||state.filter!=="all"||small()||state.fullTopic===n.id)return null;
 return list.find(t=>t.items.some(i=>i.id===state.id))||list[0];
}
function topicBar(n,x,y,w){
 const list=topicList(n);
 if(!list.length||state.filter!=="all"||small())return "";
 const active=selectedTopic(n)?.id||"all";
 const segment=(w-4*list.length)/(list.length+1);
 const items=list.concat([{id:"all",text:"全部",items:steps(n)}]);
 return items.map(({id,text,items},i)=>{
     const a=id===active, name=text+" "+items[0].code+" 至 "+items[items.length-1].code;
     return '<g class="topic-btn" data-topic="'+id+'" transform="translate('+(x+i*(segment+4))+' '+y+')" role="button" aria-label="'+esc(name)+'" aria-pressed="'+a+'" tabindex="0"><title>'+esc(name)+'</title><rect width="'+segment+'" height="28" rx="6"/><text y="18.5" x="'+(segment/2)+'">'+esc(text)+'</text></g>';
 }).join("");
}
function setTopic(id){
 if(id==="all"){state.fullTopic=branch().id;drawMap();return}
 state.fullTopic=null;selectNode(id);fit();
}
function collect(){
 const cols=[[],[],[]],chosen=branch(),normal=state.filter==="all";
 for (const s0 of ATLAS.spine){
    const s=N[s0.id],kids=children(s),shown=normal?kids:kids.filter(b=>children(b).some(l=>l.kind===state.filter));
    if(!normal&&!shown.length)continue;
    cols[0].push(s);
    if(normal&&!state.expanded.has(s.id))continue;
    for(const b of shown){
        cols[1].push(b);
        if(!normal)cols[2].push(...children(b).filter(l=>l.kind===state.filter));
        else if(b.id===chosen.id){
           const group=selectedTopic(b);
           cols[2].push(...(group?group.items:steps(b)),...children(b).filter(n=>n.kind!=="step"));
        }
    }
 }
 return cols;
}
// Keep the overview independent of the number of fine-grained steps.
// A branch and its side notes occupy one aligned block within its stage.
function drawOverview(reset) {
 const lines=[], markup=[], positions={};
 const compact=!small()&&wrap.clientHeight<700;
 const row=compact?30:42, gap=compact?5:6;
 const branchWidth=planning?(compact?294:240):(compact?267:188), noteX=205+branchWidth+31;
 const noteWidth=compact?270:232;
 let cursor=6, previous=null;
 const current=N[state.id];
 const path=new Set([current.id,current.parentId,current.stageId]);
 function place(n,x,y,w,h){
    positions[n.id]={n,x,y,w,h};
    const a=positions[n.parentId];
    if(!a)return;
    const left=a.x+a.w, mid=(left+x)/2, sy=a.y+a.h/2, ey=y+h/2;
    lines.push('<path class="edge-branch'+(path.has(n.id)?' highlighted':'')+'" d="M'+left+' '+sy+' C'+mid+' '+sy+', '+mid+' '+ey+', '+x+' '+ey+'"/>');
 }
 const mobile=[];
 for(const top of ATLAS.spine){
    const stage=N[top.id], start=cursor;
    const rows=state.expanded.has(stage.id)?children(stage):[];
    const blocks=rows.map(b=>{
       const notes=children(b).filter(n=>n.kind!=="step");
       const y=cursor,h=Math.max(row,notes.length*(row+gap)-gap);
       cursor+=h+gap;
       return {b,notes,y,h};
    });
    const h=rows.length?cursor-start-gap:47;
    const sy=start+Math.max(0,(h-47)*.25);
    place(stage,10,sy,162,47);
    if(previous)lines.push('<path class="edge-spine" d="M29 '+(previous.y+previous.h)+' V'+sy+'"/>');
    previous=positions[stage.id];
    for(const {b,notes,y,h} of blocks){
       place(b,205,y+(h-row)/2,branchWidth,row);
       notes.forEach((n,i)=>place(n,noteX,y+i*(row+gap),noteWidth,row));
    }
    cursor=start+Math.max(47,h)+(compact?12:17);
    if(small()){
       const item=(n,cls)=>'<button type="button" class="tree-item '+cls+' tree-'+n.status+'" data-go="'+n.id+'" aria-pressed="'+(n.id===state.id)+'"><b>'+esc(n.code)+'</b><span>'+esc(n.label)+'</span><small>'+esc(n.statusText)+'</small></button>';
       mobile.push('<div class="tree-stage">'+item(stage,"tree-main")+blocks.map(({b,notes})=>'<div class="tree-arm">'+item(b,"tree-branch")+notes.map(n=>item(n,"tree-note")).join("")+'</div>').join("")+'</div>');
    }
 }
 if(small())el("mobileIndex").innerHTML=mobile.join("");
 state.w=planning?205+branchWidth+12:noteX+noteWidth+10;state.h=cursor-(compact?5:10);
 paintNodes(positions,path,lines,markup,reset,true);
}
function drawMap(reset=true){
 const showingTree=state.overview&&state.filter==="all";
 document.body.classList.toggle("overview",!!showingTree);
 const home=document.querySelector('[data-filter="all"]');
 home.textContent=showingTree?"进度树":"返回进度树";
 home.classList.toggle("active",!!showingTree);
 if(showingTree){drawOverview(reset);return}
 const cols=collect(),chosen=branch();
 const current=navNode(), path=new Set([current.stageId,chosen.id,current.id]);
 const titles=["里程碑","支线",state.filter==="all"?chosen.code+" · "+(steps(chosen).length?steps(chosen).length+" 个步骤":"相关记录"):(state.filter==="risk"?"风险记录":"工程经验")];
 const X=[14,208,432], widths=[161,190,230], heights=[56,52,50];
 const P={}, fan=[],markup=[];
 const bar=cols[2].length?topicBar(chosen,X[2],32,widths[2]):"";
 const more=bar?34:0;
 const H=Math.max(445, ...cols.map((c,i)=>c.length*(heights[i]+[17,11,9][i])-8+(i===2?more:0)));
 if(bar)markup.push(bar);
 state.w=676; state.h=H+50;
 if(small()){
    const open=cols[2].length?(state.filter==="all"&&topicList(chosen).length?sectionList(chosen,"")+group("相关记录",cols[2].filter(n=>n.kind!=="step")):group(titles[2],cols[2])):"";
    el("mobileIndex").innerHTML='<div class="mob-stages">'+cols[0].map(s=>link(s,s.code)).join("")+'</div>'+group("支线",cols[1])+open;
    el("mobileIndex").querySelectorAll(".go").forEach(b=>b.classList.toggle("on",b.dataset.go===stage().id));
 }
 for(let i=0;i<3;i++){
   const rows=cols[i], h=heights[i], gap=[17,11,9][i];
   if(rows.length===0)continue;
   const ch=rows.length*(h+gap)-gap;
   const offset=i===2?more:0, free=H-offset;
   const stepGap=rows.length===1?0:Math.min((free-ch)/(rows.length-1),i===0?34:16);
   const total=ch+Math.max(0,rows.length-1)*stepGap;
   const y0=37+offset+Math.max(0,Math.min(free-total,i===2&&P[chosen.id]?P[chosen.id].y-37-offset+h/2-total/2:(free-total)/2));
   markup.push('<text class="col-label" x="'+(X[i]+3)+'" y="20">'+esc(titles[i])+'</text>');
   rows.forEach((n,j)=>{
     const p={n,x:X[i],y:y0+j*(h+gap+stepGap),w:widths[i],h};
     P[n.id]=p;
     if(i>0)fan.push([P[n.parentId],p]);
   })
 }
 const lines=[];
 const line=(a,b,c,d,cls)=>'<path class="'+cls+'" d="M'+a+' '+b+' L'+c+' '+d+'"/>';
 cols[0].slice(1).forEach((s,i)=>{
   const a=P[cols[0][i].id],b=P[s.id];
   lines.push(line(a.x+18,a.y+a.h,b.x+18,b.y,"edge-spine"));
 });
 for(const [a,b] of fan) {
   if(!a)continue;
   const x=a.x+a.w,y=a.y+a.h/2,v=b.x,w=b.y+b.h/2,m=(x+v)/2;
   const on=path.has(b.n.id);
   const isStep=b.n.kind==="step";
   if(isStep){
      const all=steps(a.n).map(n=>P[n.id]).filter(Boolean);
      if(b===all[0]){
        const first=all[0],last=all[all.length-1];
        lines.push(line(x,y,m,y,"edge-branch highlighted"));
        lines.push(line(m,Math.min(y,first.y+first.h/2),m,Math.max(y,last.y+last.h/2),"edge-branch"));
      }
      lines.push(line(m,w,v,w,"edge-branch"+(on?" highlighted":"")));
   }else{
      lines.push('<path class="edge-branch '+(on?"highlighted":"")+'" d="M'+x+' '+y+' C'+m+' '+y+', '+m+' '+w+', '+v+' '+w+'"/>');
   }
 }
 // Only join adjacent steps when the successor really consumes this output.
 cols[2].forEach((q,i)=>{
   if(!i||q.kind!=="step"||!q.requires.includes(cols[2][i-1].id))return;
   const p=P[q.id],a=P[cols[2][i-1].id], x=p.x+p.w/2;
   lines.push(line(x,a.y+a.h,x,p.y-4,"edge-branch")+'<path fill="#7893ae" d="M'+(x-4)+' '+(p.y-6)+'h8l-4 5z"/>');
 });
 paintNodes(P,path,lines,markup,reset,false);
}
function paintNodes(P,path,lines,markup,reset,tree){
 for(const {n,x,y,w,h} of Object.values(P)){
   const spine=n.depth===0,sty=STATUS_STYLE[n.status],sel=n.id===state.id,on=path.has(n.id);
   const color=spine?((n.id==="M3"||n.id==="P1")?"#1d4ed8":n.status==="done"?"#115e59":n.status==="pending"?"#52637b":"#1e3a5f"):sty.bg;
   const expand=state.expanded.has(n.id);
   const cnt=steps(n).length;
   const title=n.code+(!tree&&cnt?" · "+cnt+" 步":"");
   const aria=n.code+" "+n.label+" "+n.statusText;
   markup.push('<g class="node-g '+(spine?"node-spine ":"")+(sel?"selected":"")+'" data-id="'+n.id+'" tabindex="0" role="button" aria-label="'+esc(aria)+'" aria-pressed="'+sel+'" transform="translate('+x+' '+y+')"><title>'+esc(aria)+'</title>');
   markup.push('<rect class="node-rect" width="'+w+'" height="'+h+'" fill="'+color+'" stroke="'+(spine?color:sty.border)+'" stroke-width="'+(on?2:1.1)+'"/>');
   if(!spine)markup.push('<circle cx="13" cy="'+(tree&&h===42?12:15)+'" r="3.6" fill="'+sty.dot+'"/>');
   const flat=tree&&!spine&&h===30;
   const codeY=tree?(flat?19:16):19;
   const labelX=flat?(n.depth===1?50:73):11;
   const labelY=flat?20:tree?h-8:h-10;
   markup.push('<text class="node-code" x="'+(spine?12:22)+'" y="'+codeY+'" fill="'+sty.code+'">'+esc(title+(spine?" · "+n.statusText:""))+'</text>');
   if(!spine&&(!flat||n.depth===1))markup.push('<text class="node-sub" x="'+(w-9)+'" y="'+codeY+'" text-anchor="end">'+esc(n.statusText)+'</text>');
   markup.push('<text class="node-label" x="'+labelX+'" y="'+labelY+'">'+esc(n.label)+'</text>');
   if(spine&&state.filter==="all"&&n.childIds.length){
      markup.push('<g class="toggle-btn" data-toggle="'+n.id+'" transform="translate('+w+' '+h/2+')"><circle r="9"/><text y="-1">'+(expand?"−":"+")+'</text></g>');
   }
   markup.push('</g>');
 }
 svg.innerHTML='<g id="viewport">'+lines.join("")+markup.join("")+'</g>';
 if(reset)fit();else apply();
}
function apply(){el("viewport").setAttribute("transform","translate("+state.tx+","+state.ty+") scale("+state.k+")")}
function fit(){
 const {width:w,height:h}=wrap.getBoundingClientRect();if(w<1||h<1)return;
 state.k=Math.min(1.28,(w-14)/state.w,(h-6)/state.h);
 state.tx=(w-state.w*state.k)/2;state.ty=(h-state.h*state.k)/2;apply();
}
function zoom(k,x=wrap.clientWidth/2,y=wrap.clientHeight/2){
 k=Math.max(.33,Math.min(2.25,k));
 state.tx=x-(x-state.tx)*k/state.k;state.ty=y-(y-state.ty)*k/state.k;state.k=k;apply()
}
function setMobileTab(tab){
 document.body.classList.toggle("mob-graph",tab==="graph");
 document.body.classList.toggle("mob-reader",tab==="reader");
 document.querySelectorAll("[data-mob]").forEach(b=>b.classList.toggle("active",b.dataset.mob===tab))
}
function modeReport(active){
 state.report=active;document.body.classList.toggle('report-mode',active);
 el('reportToggleBtn').classList.toggle('active',active);
 if(active){bindLightboxButtons(el('fullReportWrap'));window.scrollTo(0,0)}
 else fit();
}
function selectNode(id,open=true,push=true){
 if(!Object.hasOwn(N,id))return;
 if(state.report)modeReport(false);
 const beforeTree=state.overview,previousCount=state.expanded.size;
 const old=branch().id,oldStage=stage().id,oldTopic=selectedTopic(branch())?.id;
 const switched=planning!==!!product(id);
 switchTree(id);state.id=id;
 if(switched){state.filter="all";overview()}
 if(old!==branch().id)state.fullTopic=null;
 if(state.filter!=="all"&&N[id].kind!==state.filter&&!children(N[id]).some(n=>n.kind===state.filter))state.filter="all";
 if(id===homeId)overview();
 else if(N[id].kind==="step"||state.filter!=="all"){
    if(state.overview)state.focus=true;
    state.overview=false;
 }
 if(state.focus)focus();else state.expanded.add(stage().id);
 if(push&&location.hash!=="#node="+id)history.pushState(null,"","#node="+id);
 document.querySelectorAll("[data-filter]").forEach(btn=>btn.classList.toggle('active',btn.dataset.filter===state.filter));
 drawMap(id===homeId||previousCount!==state.expanded.size||beforeTree!==state.overview||(!state.overview&&(old!==branch().id||oldStage!==stage().id||N[id].depth<2||oldTopic!==selectedTopic(branch())?.id)));
 if(small()&&id===homeId)el("mobileIndex").parentElement.scrollTop=0;
 drawArticle();
 if(small()&&open)setMobileTab("reader");
}
svg.addEventListener("click",e=>{
 const topic=e.target.closest("[data-topic]");
 if(topic){setTopic(topic.dataset.topic);return}
 const toggle=e.target.closest("[data-toggle]");
 if(toggle){
    const id=toggle.dataset.toggle;
    state.focus=false;
    if(state.expanded.has(id))state.expanded.delete(id);else state.expanded.add(id);
    drawMap();return
 }
 const node=e.target.closest("[data-id]");if(node)selectNode(node.dataset.id);
});
document.addEventListener("click",e=>{
 const anchor=e.target.closest("a.node-link");
 if(anchor){
   if(e.ctrlKey||e.metaKey||e.shiftKey||e.altKey||e.button!==0)return;
   const id=anchor.hash.slice(6);
   if(!Object.hasOwn(N,id))return;
   e.preventDefault();
   if(state.report&&product(id)===planning){
     el("rep-"+id).scrollIntoView({block:"start"});
   }else selectNode(id);
   return;
 }
 const b=e.target.closest("[data-go]"); if(!b)return;
 e.preventDefault();selectNode(b.dataset.go);
});
document.addEventListener("keydown",e=>{
 if(e.key==="Escape")closeLightbox();
 if(state.report||lb.classList.contains("open")||e.target.closest("input,select,textarea,[contenteditable=true]"))return;
 const topic=e.target.closest("[data-topic]");
 if(topic&&["Enter"," "].includes(e.key)){e.preventDefault();setTopic(topic.dataset.topic);return}
 const node=e.target.closest("[data-id]");
 if(node&&["Enter"," "].includes(e.key)){e.preventDefault();selectNode(node.dataset.id);return}
 if(!["ArrowDown","ArrowUp"].includes(e.key))return;
 const a=ATLAS.order.filter(i=>state.overview?N[i].kind!=="step":state.filter==="all"||N[i].kind===state.filter);
 const n=a[a.indexOf(state.id)+(e.key==="ArrowDown"?1:-1)];
 if(n){e.preventDefault();selectNode(n)}
});
let drag=null;
wrap.addEventListener("pointerdown",e=>{
 if(e.target.closest(".node-g,.topic-btn"))return;
 drag=[e.clientX-state.tx,e.clientY-state.ty];wrap.setPointerCapture(e.pointerId);wrap.classList.add("dragging")
});
wrap.addEventListener("pointermove",e=>{if(drag){state.tx=e.clientX-drag[0];state.ty=e.clientY-drag[1];apply()}});
for(const a of ["pointerup","pointercancel","lostpointercapture"])wrap.addEventListener(a,()=>{drag=null;wrap.classList.remove("dragging")});
wrap.addEventListener("wheel",e=>{
 e.preventDefault();const b=wrap.getBoundingClientRect();zoom(state.k*(e.deltaY<0?1.1:1/1.1),e.clientX-b.left,e.clientY-b.top)
},{passive:false});
el("btnFit").onclick=fit;
el("btnZoomIn").onclick=()=>zoom(state.k*1.16);
el("btnZoomOut").onclick=()=>zoom(state.k/1.16);
el("btnExpandAll").onclick=()=>{state.filter="all";selectNode(homeId,false)};
el("btnCollapseOthers").onclick=()=>{state.overview=false;focus();drawMap()};
el("btnNow").onclick=()=>{state.overview=false;focus();selectNode(job);fit()};
el("reportToggleBtn").onclick=()=>modeReport(!state.report);
document.querySelectorAll("[data-filter]").forEach(btn=>btn.onclick=()=>{
 state.filter=btn.dataset.filter;state.focus=true;
 const id=state.filter==="all"?homeId:ATLAS.order.find(i=>N[i].kind===state.filter);
 selectNode(id,!small());fit();
 if(small())setMobileTab("graph");
});
document.querySelectorAll("[data-mob]").forEach(b=>b.onclick=()=>{
 if(b.dataset.mob==="graph"&&state.filter==="all"&&!state.overview){
   overview();drawMap();
 }
 setMobileTab(b.dataset.mob);
 if(b.dataset.mob==="graph"&&state.overview){
   const id=N[state.id].kind==="step"?N[state.id].parentId:state.id;
   el("mobileIndex").querySelector('[data-go="'+id+'"]')?.scrollIntoView({block:"nearest"});
 }
});
let wasNarrow=small();
window.addEventListener("resize",()=>{
 const narrow=small();
 if(narrow&&!wasNarrow&&state.id!==homeId&&state.filter==="all")setMobileTab("reader");
 wasNarrow=narrow;
 if(!state.report)drawMap();
});
window.addEventListener("hashchange",()=>{state.filter="all";const id=pick(fromHash());if(N[id].kind!=="step")overview();selectNode(id,id!==homeId,false);if(small()&&id===homeId)setMobileTab("graph");fit()});
drawMap();drawArticle();
if(small()&&fromHash())setMobileTab("reader");

