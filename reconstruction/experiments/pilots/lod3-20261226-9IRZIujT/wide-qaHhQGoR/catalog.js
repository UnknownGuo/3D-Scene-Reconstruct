const $=id=>document.getElementById(id),ALL=q=>[...document.querySelectorAll(q)]
const places={village_farm:'村庄',industrial:'工业区',b_block:'B 区',plymouth:'Plymouth',vineyard:'葡萄园'}
const type={solar_thermal:'太阳能热水器',pv_array:'光伏阵列',vent:'通风口',hvac:'机组',clerestory:'高侧窗',window:'窗',door:'门',duct:'风管',chimney:'烟囱',tank:'储罐'}
const source={roof:'屋面',second:'多视角补查',geometric_rescan:'几何判断',facade:'立面',strip:'重复分格'}
const why={'ambiguous route':'管路不明','height not resolved':'高度依据不足','unsupported roof type':'暂不支持该类型','unit footprint mismatch':'占地尺寸不符','proposal far from peak':'距高度峰太远','duplicate support':'支点重复','low visual confidence':'视觉证据不足','no stable dark aperture on one plane':'未定位到同平面门窗','unresolved wall type':'立面类型不明','same peak resolved by multi-view rescan':'位置已处理','inclined skylight unresolved':'斜天窗未证实','incompatible with one collector or support discontinuity':'尺寸或支承不符','no corroborating depth peak':'缺少对应高度峰','weak duct depth':'管路深度弱','insufficient host area':'宿主面积不足','support intersects roof':'支架穿入屋面','no supporting surface':'缺少支承面','unreliable height':'高度不可靠','ambiguous heater in secondary views':'热水器证据不明','no coherent panel colour region':'板面颜色不连续','uncertain module spacing':'间距不明','no safe rail pair within module row':'无可用支点','incoherent solar grid':'分格不连续','unlocalized':'位置不明','invalid box':'框坐标越界','empty box':'框太小'}
const name={up:'上升',down:'下降',same:'持平',na:'无评分',empty:'无新增',failed:'未完成',work:'处理中'}
const color={up:'#127664',down:'#c67a43',same:'#8abfca',na:'#9a89ad',empty:'#bdc9c4',failed:'#90351f',work:'#e9ebe7'}
const pct=x=>(100*x).toFixed(2)+'%',num=x=>x.toLocaleString('en-US')
const esc=t=>String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const format=o=>Object.entries(o).map(([k,n])=>type[k]+' × '+n).join('、')
const change=x=>x.score?.pixels?100*(x.score.after30-x.score.before30):null
const delta=x=>change(x)===null?'—':(change(x)>0?'+':'')+change(x).toFixed(2)
const range=s=>s.pixels?pct(s.before30)+' → '+pct(s.after30):'—'
const error=s=>s.pixels?s.preMAE2.toFixed(3)+' → '+s.postMAE2.toFixed(3)+' m':'—'
const label=x=>places[x.site]+' '+x.id
const row=items=>'<tr>'+items.map(x=>'<td>'+x+'</td>').join('')+'</tr>'
const tag=x=>'<span class="tag '+x.rating+'">'+name[x.rating]+'</span>'
for(const x of D) if(!x.done)x.rating=x.stage.endsWith('_failed')?'failed':'work'
const ds=D.filter(x=>x.done),cnt=(arr,key)=>arr.filter(x=>x.rating===key).length,total=(arr,k)=>arr.reduce((a,x)=>a+x[k],0)
const plus=ds.filter(x=>x.kept>0),unscored=ds.filter(x=>x.mode)
const residual=ds.filter(x=>x.oldrating!==x.rating).length,under=ds.filter(x=>x.kept&&x.score.pixels&&(x.score.views<2||x.score.pixels<100)).length
$('outcome').textContent='沿用同一套 Agent，排除上一轮的 9 栋。当前已有 '+ds.length+' 栋导出单栋和回装模型，其中 '+plus.length+' 栋生成 '+num(total(ds,'kept'))+' 个构件组，共 '+num(total(ds,'n'))+' 件可单独编辑的零件。'
$('strip').innerHTML=[[ds.length+' / 171','已导出'],[plus.length,'有新增'],[cnt(ds,'up'),'局部吻合率上升'],[cnt(ds,'down'),'下降'],[cnt(ds,'same')+cnt(ds,'na'),'持平或无评分'],[cnt(ds,'empty'),'没有新增']].map(([v,k])=>'<div><b>'+v+'</b>'+k+'</div>').join('')
$('sub').textContent=(cnt(D,'work')?'当前是批处理中的快照，尚有 '+cnt(D,'work')+' 栋排队或运行。':'全部楼号均已尝试。')+(cnt(D,'failed')?cnt(D,'failed')+' 栋未完成导出。':'')+'其中 '+unscored.length+' 栋缺少专用复核机位，另行导出展示，未用拟合照片计分。'
$('qc').textContent='按两种墙体分别计算后，结果分类有 '+residual+' 栋不同。新增且能够评分的楼里，'+under+' 栋只涉及一个有效视角或不足 100 个像素，数值尤其容易波动。'
const ticks=Object.keys(color).filter(k=>cnt(D,k))
$('legend').innerHTML=ticks.map(k=>'<i class="legend" style="background:'+color[k]+'"></i>'+name[k]).join('')
for(const [k,s] of Object.entries(places)){
const a=D.filter(x=>x.site===k),all=a.filter(x=>x.done)
$('sites').insertAdjacentHTML('beforeend',row(['<button class="link" data-filter="'+k+'">'+s+'</button>',all.length+' / '+a.length,all.filter(x=>x.kept).length,...['up','down','same','na','empty'].map(key=>cnt(all,key)),'<div class="bar">'+ticks.map(t=>'<i style="--color:'+color[t]+';width:'+100*cnt(a,t)/a.length+'%"></i>').join('')+'</div>']))
$('site').add(new Option(s,k))}
for(const [k,s] of Object.entries(type)){let n=ds.filter(x=>x.kinds[k]).length;if(n)$('family').add(new Option(s+' · '+n+' 栋',k))}
for(const k of ticks)$('rating').add(new Option(name[k]+' · '+cnt(D,k),k))
const left={photo:['航片裁图','是本栋复核机位的建模照片。点击放大，右侧“同机位”可直接对照。'],visible_overlay:['投影','橙、青、绿、粉按组循环，仅表示位置。邻楼和树木可能挡住真物。'],roof:['屋面','从建模视角融合的正射图，深灰为宿主投影之外。'],walls:['立面','墙面条带拼接。灰区缺少依据，暗区可能只是阴影。'],closeup:['补查','每行中央是同一位置的不同角度。空格表示可用视角不足。']}
const right={overview:['整栋','按实际显示墙体、屋面和可见新增构件生成的几何预览。'],detail:['构件近景','可编辑构件近景。颜色为示意，细管、栅格和脚座等含先验。'],aligned:['同机位','与左侧“航片裁图”共用相机和裁图范围，仅显示本栋。'],before:['原粗模','相同机位关闭新增层，保留原墙面和屋顶。']}
let selected,filtered=[],p=0,table=false;const pagesize=12
function picture(side,menu,id,key){
let x=selected,root=$(side)
root.innerHTML=Object.keys(menu).filter(k=>x.images[k]).map(k=>'<button data-img="'+k+'" aria-pressed="'+(k===key)+'">'+menu[k][0]+'</button>').join('')
root.querySelectorAll('button').forEach(b=>b.onclick=()=>picture(side,menu,id,b.dataset.img))
$(id).src=x.images[key];$(id).alt=label(x)+' '+menu[key][0]
$(side+'note').textContent=x.mode&&key==='photo'?'此楼无复核机位。这里是拟合视角，仅供观察。':!x.kept&&['detail','overview','visible_overlay'].includes(key)?'本栋无新增构件，保留原几何。':menu[key][1]
}
function show(key,scroll=true){
const x=ds.find(y=>y.key===key);if(!x)return
selected=x;let s=x.score
$('title').textContent=label(x)+'　·　'+(x.kept?x.kept+' 组 / '+x.n+' 件':'保留原粗模')
$('flag').innerHTML=tag(x)
$('kinds').textContent=(format(x.kinds)||'未采纳新增构件')+'。 '+x.views+' 个建模机位，其中 '+x.review+' 个用于复核。'+(x.clip?'测区边缘裁切。':'')+(x.status==='review'?'宿主粗模待复核。':'')
const reading=readings[key]
$('example').hidden=!reading
if(reading){$('example').textContent='实图抽查 · '+reading[1];$('example').className='callout'+(x.rating==='down'||reading[4]==='可疑'?' negative':'')}
picture('left',left,'photo',reading&&x.images[reading[2]]?reading[2]:'photo');picture('right',right,'shape',reading?.[3]||'overview')
$('metric').className='callout'+(x.rating==='down'?' negative':'')
$('metric').textContent=!x.kept?'没有新增实体。空结果可能源于真实屋面简单、遮挡、漏识别或几何筛选。':!s.pixels?'没有有效的复核像素。几何仅供观察，未给出改善幅度。':'30 cm 内占比 '+range(s)+'（'+delta(x)+' 个百分点），截断平均误差 '+error(s)+'。共 '+s.views+' 个有效视角、'+num(s.pixels)+' 个像素。'
$('notesOne').textContent='推断件均可关闭。'+(x.weak?x.weak+' 组在拟合时的深度依据偏少。':'')+(x.kept&&(!x.only.pixels)?'最终可见新增件没有有效的复核深度。':'')+'另有 '+(x.count-x.kept)+' 组因深度检查默认隐藏。'+(x.oldrating===x.rating?'':'更换墙体口径后结论有变化，见下表。')
$('diff').innerHTML=[['显示墙体 · 全部候选',x.score],['原口径 · 全部候选',x.base],['显示墙体 · 可见新增件',x.only]].map(([n,z])=>row([n,z.views,num(z.pixels),range(z),error(z)])).join('')
$('groups').innerHTML=x.groups.map(([id,k,ph,active,fit,prior,v,n,grid])=>row([id,type[k]+(grid?' · '+grid+(k==='pv_array'?' 块':' 管'):''),source[ph],fit+' / '+prior,v+' / '+num(n),active?'显示':'关闭'])).join('')||row(['—','没有成组的构件','—','—','—','—'])
$('reasons').textContent='未成组的提议共 '+x.proposals+' 条。'+(x.proposals?Object.entries(x.reject).map(([k,n])=>(why[k]||'其他几何约束')+' × '+n).join('、')+'。多条提议可能指向同一设备。':'')
$('path').textContent='pipeline/pilots/lod3-20261226-9IRZIujT/jobs/___BATCH___/'+key+'/'
ALL('.card').forEach(c=>c.classList.toggle('sel',c.dataset.key===key))
if(scroll){try{history.replaceState(null,'','#'+key)}catch(e){location.hash=key}$('viewer').scrollIntoView()}
}
function update(reset=true){
if(reset)p=0
const q=$('query').value.trim().toLowerCase(),t=$('sort').value
filtered=D.filter(x=>(!$('site').value||$('site').value===x.site)&&(!$('family').value||x.kinds?.[$('family').value])&&(!$('rating').value||x.rating===$('rating').value)&&((x.key+' '+label(x)).toLowerCase().includes(q)))
const byId=(a,b)=>a.key.localeCompare(b.key)
filtered.sort((a,b)=>t==='area'?b.area-a.area:t==='id'?byId(a,b):t==='up'?(change(b)??-999)-(change(a)??-999):t==='down'?(change(a)??999)-(change(b)??999):(b.kept??-1)-(a.kept??-1)||byId(a,b))
const pages=Math.max(1,Math.ceil(filtered.length/pagesize));p=Math.min(Math.max(0,p),pages-1)
$('matches').textContent=filtered.length?'匹配 '+filtered.length+' 栋 · 点击楼号或图片查看对照':'没有匹配项，可清除筛选条件'
ALL('.back').forEach(b=>b.disabled=p===0);ALL('.forward').forEach(b=>b.disabled=p===pages-1);ALL('.page').forEach(b=>b.textContent=(p+1)+' / '+pages)
$('cards').style.display=table?'none':'grid';$('listing').hidden=!table
let page=filtered.slice(p*pagesize,(p+1)*pagesize)
$('cards').innerHTML=table?'':page.map(x=>'<button class="card '+(x.key===selected?.key?'sel':'')+'" data-key="'+x.key+'" '+(x.done?'':'disabled')+'>'+(x.done?'<img src="'+x.key+'/thumb.webp" alt="'+label(x)+'">':'')+'<article><div class="flex"><b>'+label(x)+'</b>'+tag(x)+'</div><p>'+(x.done?(format(x.kinds)||'未采纳新增构件'):name[x.rating])+'</p><strong>'+(x.done&&x.kept?range(x.score):'—')+'</strong></article></button>').join('')
$('listbody').innerHTML=table?page.map(x=>row(['<button class="link" data-key="'+x.key+'" '+(x.done?'':'disabled')+'>'+label(x)+'</button>',x.done?format(x.kinds)||'—':'—',x.kept??'—',delta(x),x.done?range(x.score):'—',x.done?num(x.score.pixels):'—',tag(x)])).join(''):''
ALL('[data-key]').forEach(b=>b.onclick=()=>show(b.dataset.key))
}
function reset(){for(const k of ['site','family','rating','query'])$(k).value='';$('sort').value='more'}
for(const k of ['site','family','rating','query','sort'])$(k).oninput=()=>update()
$('clear').onclick=()=>{reset();update()};$('layout').onclick=()=>{table=!table;$('layout').textContent=table?'切换为图片':'切换为表格';update(false)}
function catalog(){$('catalog').scrollIntoView()}
ALL('[data-filter]').forEach(b=>b.onclick=()=>{reset();$('site').value=b.dataset.filter;update();catalog()})
for(const [tagName,step] of [['back',-1],['forward',1]])ALL('.'+tagName).forEach(b=>b.onclick=()=>{p+=step;update(false);catalog()})
function step(n){let list=filtered.filter(x=>x.done);if(!list.length)list=ds;const i=list.indexOf(selected);show(list[i<0?0:(i+list.length+n)%list.length].key)}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1)
let z=$('zoom');ALL('.view').forEach(b=>b.onclick=()=>{z.querySelector('img').src=b.querySelector('img').src;z.showModal()});z.onclick=()=>z.close()
for(const [key,note]of Object.entries(readings))if(['village_farm/B045','village_farm/B060','plymouth/B146','plymouth/B077','village_farm/B095','b_block/B004'].includes(key)&&ds.some(x=>x.key===key)){const btn=document.createElement('button');btn.textContent=note[0];btn.dataset.example=key;btn.onclick=()=>show(key);$('examples').appendChild(btn)}
let key=location.hash.slice(1),given=ds.find(x=>x.key===key),first=given||ds.find(x=>x.key==='village_farm/B045')||ds.find(x=>x.kinds.pv_array&&x.rating==='up')||ds.find(x=>x.kinds.solar_thermal&&x.rating==='up')||ds.find(x=>x.kept>5&&x.rating==='up')||ds[0]
if(first)show(first.key,false);update()
function go(){const k=location.hash.slice(1);if(ds.some(x=>x.key===k)){show(k,false);$('viewer').scrollIntoView()}}
window.addEventListener('hashchange',go);if(given)go()

const ht=ds.filter(x=>x.kinds.solar_thermal).sort((a,b)=>a.key.localeCompare(b.key))
const sums=['有支持','部分支持','待确认','可疑','待查看'].map(k=>[k,ht.filter(x=>(readings[x.key]?.[4]||'待查看')===k).length]).filter(([k,n])=>n)
$('thermalCounts').textContent=ht.length+' 栋共展示 '+ht.reduce((n,x)=>n+x.kinds.solar_thermal,0)+' 组热水器假设。逐栋查看后，'+sums.map(([k,n])=>n+' 栋'+k).join('、')+'。'
for (const x of ht){
let t=readings[x.key]||['—'],v=t[4]||'待查看';
$('heatRows').insertAdjacentHTML('beforeend',row(['<button class="link" data-heat="'+x.key+'">'+label(x)+'</button>',x.kinds.solar_thermal,'<strong class="'+(v==='有支持'?'up':'down')+'">'+v+'</strong>',delta(x),t[0]]))
}
for(const k of ['village_farm/B095','village_farm/B082','village_farm/B086','b_block/B004','b_block/B005','industrial/B049','plymouth/B065']){
const x=ds.find(d=>d.key===k);if(x)$('miss').insertAdjacentHTML('beforeend','<button class="link" data-heat="'+x.key+'">'+label(x)+'</button>　')}
ALL('[data-heat]').forEach(b=>b.onclick=()=>show(b.dataset.heat))

const units=Object.keys(type).map(k=>[k,ds.filter(x=>x.kinds[k]).length,ds.reduce((n,x)=>n+(x.kinds[k]||0),0),ds.reduce((n,x)=>n+x.groups.filter(g=>g[3]&&g[1]===k).reduce((a,g)=>a+g[4]+g[5],0),0)]).filter(a=>a[1]).sort((a,b)=>b[2]-a[2])
for(const [k,n,m,j] of units)$('types').insertAdjacentHTML('beforeend',row(['<button class="link" data-family="'+k+'">'+type[k]+'</button>',n,m,num(j)]))
ALL('[data-family]').forEach(b=>b.onclick=()=>{reset();$('family').value=b.dataset.family;update();catalog()})
const fromView=ds.reduce((n,x)=>n+x.groups.filter(g=>g[3]).reduce((a,g)=>a+g[4],0),0)
$('origins').textContent='所有零件都属于推断。其中 '+num(fromView)+' 件依据影像或深度拟合，'+num(total(ds,'n')-fromView)+' 件依据结构先验补全。零件数体现建模拆分程度，不能按实测物体数量理解。'
const blank=ds.filter(x=>x.rating==='empty'),closed=blank.filter(x=>x.count>0),declined=blank.filter(x=>x.count===0&&x.proposals>0)
$('emptydetail').textContent=blank.length+' 栋没有新增。'+(blank.length-closed.length-declined.length)+' 栋没有提出可处理的候选，'+declined.length+' 栋提出候选后未能成组。'+(closed.length?'另有 '+closed.length+' 栋已经拟合出构件，但在深度检查后全部关闭。':'')
const reasonT={}
for(const x of blank)for(const k of Object.keys(x.reject)) reasonT[k]=(reasonT[k]||0)+1
$('rejections').textContent='无新增建筑里，常见的筛除原因有 '+Object.entries(reasonT).sort((a,b)=>b[1]-a[1]).slice(0,4).map(([k,n])=>(why[k]||k)+'（'+n+' 栋）').join('、')+'。同一栋可涉及多种原因。'
const solar=ds.filter(x=>x.kinds.pv_array)
if(solar.length){
$('pvlist').textContent='另看光伏候选　'
for(const x of solar){
let a=document.createElement('button')
a.textContent=label(x)+' · '+x.groups.filter(g=>g[3]&&g[1]==='pv_array').reduce((n,g)=>n+g[8],0)+' 块'
a.className='link';a.onclick=()=>show(x.key);$('pvlist').appendChild(a)
}}
const ab=ds.filter(x=>['village_farm/B069','village_farm/B033','plymouth/B111','plymouth/B093'].includes(x.key))
if(ab.length===4)$('alternatives').textContent='附加对照中，村庄 B033、B069 和 Plymouth B093、B111 也跑了只靠本地影像与几何规则的方案，均无新增。原 Agent 在这四栋中有 '+ab.filter(x=>x.kept).length+' 栋生成构件。附加结果不重复计数，样本不足以判定优劣。'

for(const key of ['plymouth/B004','plymouth/B007','plymouth/B141','industrial/B047','village_farm/B051','plymouth/B013']){
if(!ds.some(x=>x.key===key))continue
const btn=document.createElement('button');btn.textContent=readings[key][0];btn.onclick=()=>show(key);$('otherExamples').appendChild(btn)
}
