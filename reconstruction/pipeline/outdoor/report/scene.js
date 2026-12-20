'use strict';
const $=s=>document.querySelector(s),all=s=>Array.from(document.querySelectorAll(s));
const canvas=$('canvas'),stage=$('#stage'),fmt=(x,d=0)=>x.toLocaleString('zh-CN',{maximumFractionDigits:d,minimumFractionDigits:d});
const labels=['地面','建筑','车辆','树木','水面'],modes=['完整浏览','工程可见层','地表来源'];
const groups=['建筑','车辆','树木与树群','地面观测','地面推算','植被表层','水面推算','地面补面','临时水面','存在已确认，属性待核'];
const srcColors=[['107e77','已有观测或对象'],['ebb13e','推算地面'],['48af4b','可见植被'],['2f96c3','推算水面'],['d74c94','浏览补面或临时水面'],['ff741d','属性待核']];
const classColors=[['dc3c3c','建筑'],['fad23c','车辆'],['288c3c','树木'],['6ec86e','草地'],['78787d','硬地'],['967850','裸土'],['3c70cb','水面'],['111111','未判']];
const mid=SC.lo.map((v,i)=>(v+SC.hi[i])/2),diag=Math.hypot(...SC.lo.map((v,i)=>v-SC.hi[i]))||1;
const dot=(x,y)=>x.reduce((s,t,j)=>s+t*y[j],0);
function fallback(note){
 $('#still').hidden=false;$('#still').src=SC.static;$('#pos').textContent='固定视角';$('#status').textContent=note+' 可下载 Blender 文件交互检查。';
 canvas.hidden=true;canvas.dataset.state='fixed';$('#north').setAttribute('hidden','');
 for(const el of all('button,select,input'))el.disabled=true;
 $('#count').textContent=fmt(SC.faces)+' 个三角面';$('#scale').hidden=true;
}
function toBytes(s){
 if(Uint8Array.fromBase64)return Uint8Array.fromBase64(s);
 let n=Math.floor(s.length/4)*3,out=new Uint8Array(n),offset=0;
 for(let j=0;j<s.length;j+=262144){const part=atob(s.slice(j,j+262144));for(let i=0;i<part.length;i++)out[offset++]=part.charCodeAt(i)}
 return out.subarray(0,offset);
}
async function load(){
 const gl=canvas.getContext('webgl2',{alpha:false,antialias:true,preserveDrawingBuffer:true});
 if(!gl||!window.DecompressionStream)return fallback('浏览器缺少 WebGL 2 或解压支持。');
 canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();fallback('显卡上下文已中断。')});
 const elem=$('#stream'),bytes=toBytes(elem.textContent.trim());elem.remove();
 const binary=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
 if(binary.byteLength!==SC.vertices*20+12*SC.faces)throw new Error('模型记录长度异常');
 if(window.crypto?.subtle){
  let digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',binary))).map(t=>t.toString(16).padStart(2,'0')).join('');
  if(digest!==SC.digest)throw new Error('文件校验失败');
  canvas.dataset.verified='1';
 }
 function shader(kind,src){
  const s=gl.createShader(kind);gl.shaderSource(s,src);gl.compileShader(s);
  if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;
 }
 const pv=shader(gl.VERTEX_SHADER,`#version 300 es
 precision highp float;
 layout(location=0) in vec3 p;
 layout(location=1) in vec3 color;
 layout(location=2) in uint info;
 layout(location=3) in uint number;
 uniform vec3 rightV,upV,front,focus;
 uniform vec3 scale;
 uniform int viewMode;
 uniform uint mask;
 flat out uint oid;
 flat out vec3 rgb;
 out vec3 world;
 void main(){
   uint k=info/16u; uint l=info&15u;oid=number;rgb=color;
   vec3 v=p-focus;world=v;
   if((mask&(1u<<k))==0u || (viewMode==1 && l>=7u)) {gl_Position=vec4(-4.,-4.,0.,1.);return;}
   if(viewMode==2){
    vec3 c=vec3(16.,126.,119.);
    if(l==4u)c=vec3(235.,177.,62.);
    if(l==5u)c=vec3(72.,175.,75.);
    if(l==6u)c=vec3(47.,150.,195.);
    if(l==7u||l==8u)c=vec3(215.,76.,148.);
    if(l==9u)c=vec3(255.,116.,29.);
    rgb=c/255.;
   }
   gl_Position=vec4(vec3(dot(v,rightV),dot(v,upV),-dot(v,front))*scale,1.);
 }`);
 const pf=shader(gl.FRAGMENT_SHADER,`#version 300 es
 precision highp float;
 precision highp int;
 flat in uint oid;
 flat in vec3 rgb;
 in vec3 world;
 uniform uint chosen;
 uniform bool picking;
 out vec4 frag;
 void main(){
   if(picking){frag=vec4(float(oid&255u),float((oid>>8u)&255u),0.,255.)/255.;return;}
   vec3 n=normalize(cross(dFdx(world),dFdy(world)));
   if(!gl_FrontFacing)n=-n;
   float light=.64+.18*n.z+.30*max(-.2,dot(n,normalize(vec3(-.38,-.51,.8))));
   vec3 t=rgb*light;
   if(chosen!=0u && chosen==oid)t=mix(t,vec3(1.,.66,.09),.61);
   frag=vec4(t,1.);
 }`);
 let pr=gl.createProgram();gl.attachShader(pr,pv);gl.attachShader(pr,pf);gl.linkProgram(pr);
 if(!gl.getProgramParameter(pr,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(pr));
 gl.useProgram(pr);gl.disable(gl.DITHER);gl.enable(gl.DEPTH_TEST);
 function push(target,array){const buffer=gl.createBuffer();gl.bindBuffer(target,buffer);gl.bufferData(target,array,gl.STATIC_DRAW)}
 push(gl.ARRAY_BUFFER,new Uint8Array(binary,0,20*SC.vertices));
 for(let i=0;i<4;i++)gl.enableVertexAttribArray(i);
 gl.vertexAttribPointer(0,3,gl.FLOAT,false,20,0);gl.vertexAttribPointer(1,3,gl.UNSIGNED_BYTE,true,20,12);
 gl.vertexAttribIPointer(2,1,gl.UNSIGNED_BYTE,20,15);gl.vertexAttribIPointer(3,1,gl.UNSIGNED_INT,20,16);
 push(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(binary,20*SC.vertices));
 if(gl.getError()!==gl.NO_ERROR)throw Error('显卡未能载入全部网格');
 const u={};for(const k of ['rightV','upV','front','focus','scale','viewMode','mask','picking','chosen'])u[k]=gl.getUniformLocation(pr,k);
 let degree=Math.PI/180,az=0,el=0,eye=mid.slice(),zoom=1,selected=0,mode=0,mask=31,raf=0,panMode=false;
 let right=[1,0,0],up=[0,1,0],back=[0,0,1],ppm=1;
 const ids=SC.items,chooser=$('#choose');
 function visible(t){return ((1<<t.kind)&mask)!==0&&(mode!==1||t.layer<7)}
 function fit(){
   az=0;el=90;eye=mid.slice();zoom=1;
 }
 function home(){
  fit();az=24;el=44;selected=0;sync();
 }
 function matrix(){
  el=Math.min(90,Math.max(6,el));az=(az+3600)%360;
  const s=Math.sin(az*degree),c=Math.cos(az*degree),h=Math.sin(el*degree),l=Math.cos(el*degree);
  right=[c,s,0];up=[-s*h,c*h,l];back=[s*l,-c*l,h];
  const w=canvas.clientWidth,hh=canvas.clientHeight;
  const v=SC.hi.map((r,i)=>r-SC.lo[i]);
  const box=t=>v.reduce((x,a,j)=>x+a*Math.abs(t[j]),0);
  ppm=Math.max(1.e-5,zoom*.936*Math.min(w/box(right),hh/box(up)));
  gl.uniform3fv(u.rightV,right);gl.uniform3fv(u.upV,up);gl.uniform3fv(u.front,back);
  gl.uniform3fv(u.focus,eye);
  gl.uniform3f(u.scale,2*ppm/w,2*ppm/hh,.6/diag);
  gl.uniform1i(u.viewMode,mode);gl.uniform1ui(u.mask,mask);gl.uniform1ui(u.chosen,selected);
 }
 function draw(pick=false){
  if(canvas.hidden||canvas.clientWidth<1||canvas.clientHeight<1)return;
  let r=Math.min(window.devicePixelRatio||1,1.7),w=Math.round(canvas.clientWidth*r),h=Math.round(canvas.clientHeight*r);
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;gl.viewport(0,0,w,h)}
  matrix();gl.uniform1i(u.picking,pick?1:0);
  if(pick)gl.clearColor(0,0,0,1);else gl.clearColor(.935,.953,.965,1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.drawElements(gl.TRIANGLES,3*SC.faces,gl.UNSIGNED_INT,0);
  if(pick)return;
  canvas.dataset.state=[az.toFixed(2),el.toFixed(2),zoom.toFixed(4),mode,mask,selected,...eye.map(x=>x.toFixed(2))].join(',');
  const hAngle=Math.atan2(right[1],up[1])/degree;
  $('#compass').setAttribute('transform','rotate('+hAngle+' 30 30)');
  $('#letter').setAttribute('x',30+20*Math.sin(hAngle*degree));$('#letter').setAttribute('y',34-20*Math.cos(hAngle*degree));
  $('#north').removeAttribute('hidden');
  $('#pos').textContent=modes[mode]+'　'+Math.round(el)+'° 俯角';
  const bx=$('#scale');let target=80/ppm,f=Math.pow(10,Math.floor(Math.log10(target))),coef=target/f;
  const bar=f*(coef>=5?5:coef>=2?2:1);
  bx.hidden=false;$('#scale span').textContent=Number(bar.toPrecision(3))+' m';$('#scale i').style.width=(bar*ppm)+'px';
 }
 function queue(){if(!raf)raf=requestAnimationFrame(()=>{raf=0;draw()})}
 function select(i,fly){
  if(i<0||i>ids.length)i=0;
  selected=i;
  if(i&&fly){
   const x=ids[i-1];if(mode===1&&x.layer>=7)mode=0;
   mask|=1<<x.kind;eye=x.c.slice();az=24;el=42;zoom=1;matrix();
   zoom=Math.min(120,Math.max(1,.55*Math.min(canvas.clientWidth,canvas.clientHeight)/(ppm*Math.hypot(...x.span))));
  }
  sync();
 }
 function sync(){
  const list=ids.filter(t=>visible(t));let current=ids[selected-1];
  if(!current||!visible(current)){selected=0;current=null}
  chooser.value=current?.kind===1?String(selected):'0';
  for(const b of all('[data-mode]'))b.setAttribute('aria-pressed',Number(b.dataset.mode)===mode);
  for(const b of all('#objects input'))b.checked=Boolean(mask&(1<<Number(b.value)));
  const palette=mode===2?srcColors:classColors;
  $('#palette').innerHTML=palette.map(([c,t])=>'<span><i style="--swatch:#'+c+'"></i>'+t+'</span>').join('');
  $('#count').textContent=fmt(list.length)+' / '+fmt(ids.length)+' 个网格　·　'+fmt(list.reduce((n,t)=>n+t.faces,0))+' 个三角面';
  $('#status').textContent=(mode===1?'沿用工程工作区，隐藏补面、临时水面和属性待核对象。':mode===2?'地表来源着色。可见植被表层不等同于树下裸地。':'展示所有确认存在的对象，含属性待核项和浏览补面。')+(mask!==31?' 部分类别已手动隐藏。':'')+(SC.hidden?' 存在性待核的 '+SC.hidden+' 个候选仅在 Blender 证据工作区显示。':'');
  $('#detail').hidden=!SC.actions;
  $('#legendbox').hidden=!current;
  $('#legendbox').textContent=current?'已选 '+current.id:'';
  if(current){
   $('#desc').textContent=labels[current.kind]+' '+current.id+'　·　'+groups[current.layer]+'　·　'+(current.kind>0&&current.kind<4?'包围盒高度 '+fmt(current.span[2],2)+' m　·　'+current.views+' 张支持照　·　':'')+fmt(current.faces)+' 个面。选中网格以橙色高亮。';
  }else $('#desc').textContent=SC.focus?'本次精修目标为 '+ids[SC.focus-1].id+'。可定位到它所在的位置，再打开单栋精修对照。':'点选对象后可查看编号和网格来源。';
  queue();
 }
 function pick(x,y){
  const b=canvas.getBoundingClientRect();
  if(x<b.left||x>=b.right||y<b.top||y>=b.bottom)return;
  draw(true);let px=new Uint8Array(4);
  gl.readPixels(Math.floor((x-b.left)*canvas.width/b.width),canvas.height-1-Math.floor((y-b.top)*canvas.height/b.height),1,1,gl.RGBA,gl.UNSIGNED_BYTE,px);
  const id=px[0]+256*px[1];select(id>0&&id<=ids.length&&visible(ids[id-1])?id:0,false);draw();
 }
 function pan(dx,dy){eye=eye.map((v,j)=>v+(-right[j]*dx+up[j]*dy)/ppm)}
 function enlarge(fac,x=0,y=0){
  const prev=zoom;zoom=Math.max(.37,Math.min(160,fac*zoom));
  pan(-x*(1-prev/zoom),-y*(1-prev/zoom));queue();
 }
 chooser.add(new Option('定位建筑…','0'));
 ids.forEach((t,i)=>{if(t.kind===1)chooser.add(new Option('建筑 '+t.id+' · '+fmt(t.span[2],1)+' m',String(i+1)))});
 chooser.disabled=chooser.options.length<2;
 chooser.onchange=()=>{if(chooser.value==='0')home();else select(Number(chooser.value),true)};
 $('#go').hidden=!SC.focus;$('#go').onclick=()=>select(SC.focus,true);
 for(const t of all('[data-mode]'))t.onclick=()=>{mode=Number(t.dataset.mode);mask=31;sync()};
 labels.forEach((name,i)=>{
  const n=ids.filter(t=>t.kind===i).length;
  let label=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.value=i;check.checked=true;check.disabled=!n;
  label.append(check,document.createTextNode(name+(i>0&&i<4?' '+n:'')));$('#objects').append(label);
  check.onchange=()=>{mask^=1<<i;sync()};
 });
 $('#hash').textContent='Blender SHA-256　'+SC.scene.slice(0,16)+'…';
 $('#over').onclick=()=>{az=0;el=90;queue()};$('#home').onclick=()=>{mode=0;mask=31;home()};
 $('#in').onclick=()=>enlarge(1.35);$('#out').onclick=()=>enlarge(1/1.35);
 $('#pan').onclick=()=>{panMode=!panMode;$('#pan').setAttribute('aria-pressed',panMode)};
 const down=new Map();let dragged=false;
 const pair=()=>{const [a,b]=[...down.values()];return [Math.hypot(a[0]-b[0],a[1]-b[1]),(a[0]+b[0])/2,(a[1]+b[1])/2]};
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);down.set(e.pointerId,[e.clientX,e.clientY]);dragged=down.size>1};
 canvas.onpointermove=e=>{
  const p=down.get(e.pointerId);if(!p)return;
  const dx=e.clientX-p[0],dy=e.clientY-p[1];
  if(!dragged&&Math.hypot(dx,dy)<3)return;
  dragged=true;
  if(down.size===2){
   const [dist,a,b]=pair();down.set(e.pointerId,[e.clientX,e.clientY]);const [now,c,d]=pair();
   pan(c-a,d-b);if(dist>3)enlarge(now/dist);
  }else{
   if(panMode||e.shiftKey||(e.buttons&6))pan(dx,dy);
   else{az-=dx*.31;el+=dy*.27}
   down.set(e.pointerId,[e.clientX,e.clientY]);
  }
  queue();
 };
 canvas.onpointerup=e=>{if(down.has(e.pointerId)&&!dragged&&e.button===0)pick(e.clientX,e.clientY);down.delete(e.pointerId)};
 canvas.onlostpointercapture=canvas.onpointercancel=e=>down.delete(e.pointerId);
 canvas.oncontextmenu=e=>e.preventDefault();
 canvas.addEventListener('wheel',e=>{e.preventDefault();const b=canvas.getBoundingClientRect();enlarge(Math.exp(-Math.max(-1,Math.min(e.deltaY*.0013,1))),e.clientX-b.left-b.width/2,e.clientY-b.top-b.height/2)},{passive:false});
 canvas.onkeydown=e=>{
  switch(e.key){
   case 'ArrowLeft':az-=8;break;case 'ArrowRight':az+=8;break;case 'ArrowUp':el+=6;break;case 'ArrowDown':el-=6;break;
   case '+':case '=':enlarge(1.25);break;case '-':enlarge(.8);break;case '0':mode=0;mask=31;home();break;case 'Escape':select(0,false);break;default:return
  }e.preventDefault();queue();
 };
 new ResizeObserver(()=>queue()).observe(stage);
 home();draw();if(gl.getError()!==gl.NO_ERROR)throw Error('网格渲染失败');
}
load().catch(e=>{console.error(e);fallback('模型载入不完整。')});
