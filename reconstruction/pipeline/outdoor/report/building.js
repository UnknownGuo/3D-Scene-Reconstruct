'use strict';
const $=s=>document.querySelector(s), cv=$('canvas'),stage=$('#stage');
const dot=(a,b)=>a.reduce((n,v,i)=>n+v*b[i],0),sub=(a,b)=>a.map((v,i)=>v-b[i]);
const unit=a=>{let n=Math.hypot(...a);return a.map(v=>v/(n||1))};
function cross(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
function fixed(){
 cv.hidden=true;$('#fallback').hidden=false;$('#fallback').src=D.thumb;
 $('#angles').textContent='固定视角';$('.key').style.display='none';
 document.querySelectorAll('button').forEach(el=>el.disabled=true);$('.legend').hidden=true;
 $('#description').textContent='当前浏览器没有可用的 WebGL。这里显示固定视角，其他方向可用 Blender 查看。';
}
async function boot(){
 const gl=cv.getContext('webgl',{alpha:false,antialias:true,preserveDrawingBuffer:true});
 if(!gl){fixed();return}
 const vert='attribute vec3 pos, normal;attribute vec2 st;uniform vec3 axisX, axisY, axisZ, shift;varying vec2 uv;varying float lit;void main(){gl_Position=vec4(dot(pos,axisX)+shift.x,dot(pos,axisY)+shift.y,dot(pos,axisZ)+shift.z,1.0);uv=st;lit=.67+.17*normal.z+.30*max(-.22,dot(normal,vec3(-.38,-.51,.77)));}';
 const frag='precision mediump float;varying vec2 uv;varying float lit;uniform sampler2D atlas;uniform int mode;void main(){vec3 c=vec3(.74,.705,.64)*lit;if(mode==0)c=vec3(.82,.265,.22)*lit;if(mode==2){c=uv.x<0.0?vec3(.74,.725,.68)*lit:texture2D(atlas,uv).rgb;}if(mode==3)c=(uv.x<0.0?vec3(.886,.878,.847):texture2D(atlas,uv).rgb)*(.54+.46*lit);if(mode==4)c=vec3(.08,.20,.24);if(mode==5)c=vec3(.02,.86,.78);gl_FragColor=vec4(c,1.0);}';
 const prog=gl.createProgram();
 for(const [kind,code] of [[gl.VERTEX_SHADER,vert],[gl.FRAGMENT_SHADER,frag]]){
  const shader=gl.createShader(kind);gl.shaderSource(shader,code);gl.compileShader(shader);
  if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));
  gl.attachShader(prog,shader);
 }
 gl.linkProgram(prog);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(prog));
 gl.useProgram(prog);
 const uni=name=>gl.getUniformLocation(prog,name);
 const loc=['pos','normal','st'].map(k=>gl.getAttribLocation(prog,k));
 for(let k of loc)gl.enableVertexAttribArray(k);
 const mloc=uni('mode'),axisx=uni('axisX'),axisy=uni('axisY'),axisz=uni('axisZ'),shift=uni('shift');
 function buf(arr){
  const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(arr),gl.STATIC_DRAW);return {b,n:arr.length/8}
 }
 function bufferMesh(q){
  let tr=[],ln=[],pl=[];
  q.f.forEach((f,i)=>{
   let p=f.map(k=>q.v[k]), n=unit(cross(sub(p[1],p[0]),sub(p[2],p[0])));
   for(let j=0;j<3;j++)tr.push(...p[j],...n,...(q.uv?q.uv[i][j]:[-1,-1]));
   for(let j of [0,1,1,2,2,0])ln.push(...p[j],...n,-1,-1);
  });
  for(const face of q.panels)for(let j=0;j<face.length;j++)for(let k of [j,(j+1)%face.length])pl.push(...face[k],0,0,1,-1,-1);
  return {tr:buf(tr),ln:buf(ln),pl:buf(pl)}
 }
 const geo=[bufferMesh(D.coarse),bufferMesh(D.fine)];
 async function texture(src,filter){
  const t=gl.createTexture(),img=new Image();img.src=src;await img.decode();
  const lim=gl.getParameter(gl.MAX_TEXTURE_SIZE);let bitmap=img;
  if(Math.max(img.width,img.height)>lim){
   const ratio=lim/Math.max(img.width,img.height);
   bitmap=document.createElement('canvas');bitmap.width=Math.round(img.width*ratio);bitmap.height=Math.round(img.height*ratio);
   const c=bitmap.getContext('2d');c.imageSmoothingEnabled=filter===gl.LINEAR;c.drawImage(img,0,0,bitmap.width,bitmap.height);
  }
  gl.bindTexture(gl.TEXTURE_2D,t);gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,gl.NONE);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,bitmap);
  for(const param of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,param,gl.CLAMP_TO_EDGE);
  for(const param of [gl.TEXTURE_MAG_FILTER,gl.TEXTURE_MIN_FILTER])gl.texParameteri(gl.TEXTURE_2D,param,filter);
  if(gl.getError()!==0)throw Error('texture upload');
  return t
 }
 const rgb=await texture(D.fine.rgb||D.thumb,gl.LINEAR), proof=D.fine.proof&&await texture(D.fine.proof,gl.NEAREST);
 let mode=proof?2:1,wire=false,zoom=1,[angle,elev]=D.angle;
 const all=D.coarse.v.concat(D.fine.v), rad=Math.PI/180;
 function draw(buf,kind,m){
  if(buf.n===0)return;
  gl.bindBuffer(gl.ARRAY_BUFFER,buf.b);
  for(let i=0;i<loc.length;i++)gl.vertexAttribPointer(loc[i],i==2?2:3,gl.FLOAT,false,32,i*12);
  gl.uniform1i(mloc,m);gl.drawArrays(kind,0,buf.n)
 }
 gl.clearColor(.914,.934,.942,1);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);gl.uniform1i(uni('atlas'),0);
 function frame(){
  if(cv.hidden)return;
  const w=stage.clientWidth,h=stage.clientHeight,dpr=Math.min(window.devicePixelRatio||1,2);
  if(!w||!h)return;
  const W=Math.round(w*dpr),H=Math.round(h*dpr);
  if(cv.width!==W||cv.height!==H){cv.width=W;cv.height=H}
  angle=(((angle+180)%360)+360)%360-180;elev=Math.max(-20,Math.min(90,elev));zoom=Math.max(.35,Math.min(6,zoom));
  const a=angle*rad,e=elev*rad,r=[Math.cos(a),Math.sin(a),0],v=[Math.sin(a)*Math.cos(e),-Math.cos(a)*Math.cos(e),Math.sin(e)],u=cross(v,r);
  const ax=[r,u,v],extent=ax.map(d=>{let lo=Infinity,hi=-Infinity;for(let p of all){let x=dot(d,p);lo=Math.min(x,lo);hi=Math.max(x,hi)}return [lo,hi]});
  const [dx,dy,dz]=extent.map(p=>Math.max(1e-4,p[1]-p[0])), scale=zoom*.84*Math.min(W/dx,H/dy);
  const factors=[2*scale/W,2*scale/H,-1.7/dz],delta=extent.map((b,i)=>-.5*(b[0]+b[1])*factors[i]);
  [axisx,axisy,axisz].forEach((loc,i)=>gl.uniform3fv(loc,ax[i].map(x=>x*factors[i])));
  gl.uniform3fv(shift,delta);gl.viewport(0,0,W,H);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  const g=geo[mode===0?0:1];
  gl.bindTexture(gl.TEXTURE_2D,mode===3?proof:rgb);
  gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(1.1,2.4);
  draw(g.tr,gl.TRIANGLES,mode);gl.disable(gl.POLYGON_OFFSET_FILL);
  if(wire)draw(g.ln,gl.LINES,4);
  if(mode===1||wire)draw(g.pl,gl.LINES,5);
  const l=90*dpr/scale,exp=10**Math.floor(Math.log10(l)),bar=exp*[5,2,1].find(k=>k<=l/exp+1e-8);
  $('.key i').style.width=(bar*scale/dpr)+'px';$('.key span').textContent=Number(bar.toPrecision(3))+' m';
  $('#angles').textContent='水平旋转 '+Math.round(angle)+'°　仰角 '+Math.round(elev)+'°';
  cv.dataset.state=[mode,wire?1:0,angle,elev,zoom].join(',');
 }
 const messages=['最初的独立建筑体块。可切换“精修几何”核对体量、屋面与出檐的变化。','关闭照片颜色，以表面明暗显示真实几何。'+(D.fine.panels.length?'青色边界为可编辑的共面窗区。':''),'显示投影到模型上的航片。切换“贴图来源”可查看照片没有覆盖的区域。','按贴图像素的来源着色。局部补缝仅补颜色，没有增加测量点。'];
 function update(){
  $('.legend').hidden=mode!==3;$('#description').textContent=messages[mode];
  document.querySelectorAll('[data-mode]').forEach(el=>{el.disabled=+el.dataset.mode>=2&&!proof;el.setAttribute('aria-pressed',+el.dataset.mode===mode)});
  $('#wire').setAttribute('aria-pressed',wire);frame()
 }
 const reset=()=>{[angle,elev]=D.angle;zoom=1;frame()};
 document.querySelectorAll('[data-mode]').forEach(el=>{el.onclick=()=>{mode=+el.dataset.mode;update()}});
 $('#wire').onclick=()=>{wire=!wire;update()};$('#reset').onclick=reset;
 $('#plus').onclick=()=>{zoom*=1.22;frame()};$('#minus').onclick=()=>{zoom/=1.22;frame()};
 $('#top').onclick=()=>{angle=0;elev=90;zoom=1;frame()};
 let drag;
 cv.onpointerdown=e=>{if(e.button||drag)return;drag=[e.pointerId,e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};
 cv.onpointermove=e=>{
  if(!drag||drag[0]!==e.pointerId)return;angle-=(e.clientX-drag[1])*.48;elev+=(e.clientY-drag[2])*.38;
  drag=[e.pointerId,e.clientX,e.clientY];frame()
 };
 cv.onlostpointercapture=cv.onpointercancel=cv.onpointerup=e=>{if(drag&&drag[0]===e.pointerId)drag=null};
 cv.addEventListener('wheel',e=>{if(e.ctrlKey||e.metaKey)return;e.preventDefault();zoom*=Math.exp(-e.deltaY*.0016);frame()},{passive:false});
 cv.onkeydown=e=>{
  if(e.key==='0'){reset();return}
  const cmd={ArrowRight:[10,0,1],ArrowLeft:[-10,0,1],ArrowUp:[0,8,1],ArrowDown:[0,-8,1],'+':[0,0,1.2],'=':[0,0,1.2],'-':[0,0,1/1.2]}[e.key];
  if(!cmd)return;e.preventDefault();angle+=cmd[0];elev+=cmd[1];zoom*=cmd[2];frame()
 };
 cv.addEventListener('webglcontextlost',fixed);new ResizeObserver(frame).observe(stage);update();
}
boot().catch(error=>{console.error(error);fixed()});
