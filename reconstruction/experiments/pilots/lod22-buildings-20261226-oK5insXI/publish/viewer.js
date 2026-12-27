'use strict'
const $=s=>document.querySelector(s), all=s=>Array.from(document.querySelectorAll(s))
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
const num=(x,n=2)=>x==null?'—':Number(x).toFixed(n)
const cm=x=>x==null?'—':num(100*x)
const pc=x=>x==null?'—':num(x)+'%'
const key=x=>x.site+'-'+x.code, count=x=>Number(x).toLocaleString('en-US')
const nameOf={main:'01 更新并有候选',option:'仅候选',kept:'仅原楼',suspect:'身份待核',canopy:'保留敞棚'}
const badge=x=>'<span class="badge '+x.status+'">'+nameOf[x.status]+'</span>'
const btn=(src,label)=>'<figure><button class="imagebutton" aria-label="放大 '+esc(label)+'"><img alt="'+esc(label)+'" src="'+esc(src)+'"></button><figcaption>'+esc(label)+'</figcaption></figure>'
const metricLoss=x=>x.review.n?Math.min(x.review.on[1]-x.review.old[1],x.review.on[2]-x.review.old[2]):1000
const gain=x=>x.review.n?x.review.on[0]-x.review.old[0]:-1000
const body=$('#list tbody')
let page=0,chosen=[],per=16
function select(force=true){
    let code=$('#code').value.toUpperCase().trim(),s=$('#site').value,a=$('#status').value,r=$('#risk').value,b=$('#sort').value
    chosen=data.filter(x=>(!s||x.site===s)&&(!code||x.code.includes(code))&&(!a||x.status===a||a==='other'&&x.kind!=='building'||a==='allopts'&&x.offer||a==='included10'&&x.active10||a==='excluded10'&&x.offer&&!x.active10)
      &&(!r||x.kind==='building'&&({tail:metricLoss(x)<0,absent:!x.review.n,rejected:x.screen===false,new:!x.explicit,second:x.retry,crease:x.seam!=null||x.repartitioned,normal:x.local?.used})[r]))
    if(b==='p90')chosen.sort((x,y)=>(y.fit[1]??-1)-(x.fit[1]??-1))
    if(b==='risk')chosen.sort((x,y)=>metricLoss(x)-metricLoss(y))
    if(b==='gain')chosen.sort((x,y)=>gain(y)-gain(x))
    if(force)page=0
    const sub=chosen.slice(page*per,(page+1)*per)
    body.innerHTML=sub.length?sub.map(x=>'<tr data-key="'+key(x)+'"><td>'+x.name+'</td><td><button class="cellbtn" aria-label="查看 '+x.name+' '+x.code+'">'+x.code+'</button></td><td>'+badge(x)+'</td><td>'+x.method+'</td><td>'+cm(x.old[1])+'</td><td>'+cm(x.fit[1])+'</td><td>'+cm(x.recovery)+'</td><td>'+pc(x.review.old[0])+'</td><td>'+pc(x.review.main[0])+'</td><td class="'+(gain(x)>0?'good':'')+'">'+pc(x.review.on[0])+'</td><td>'+pc((x.active10?x.review.on:x.review.main)[0])+'</td></tr>').join(''):'<tr><td colspan="11">当前条件下没有楼栋。水库场景没有登记建筑。</td></tr>'
    $('#count').textContent=(sub.length?'第 '+(page*per+1)+'–'+(page*per+sub.length)+' 条，共 ':'共 ')+chosen.length+' 条记录'
    $('#prev').disabled=page===0;$('#next').disabled=(page+1)*per>=chosen.length
}
function reset(){all('.filters select,.filters input').forEach(t=>t.value=t.id==='sort'?'normal':'');select()}
all('.filters select').forEach(t=>t.addEventListener('change',()=>select()));$('#code').addEventListener('input',()=>select())
$('#prev').onclick=()=>{page--;select(false);$('#gallery').scrollIntoView()}
$('#next').onclick=()=>{page++;select(false);$('#gallery').scrollIntoView()}
$('#reset').onclick=reset
$('#show-tail').onclick=()=>{reset();$('#risk').value='tail';$('#sort').value='risk';select();$('#gallery').scrollIntoView()}
for(const [id,choice] of [['only10','included10'],['no10','excluded10']]){
    $('#'+id).onclick=()=>{reset();$('#status').value=choice;select();$('#gallery').scrollIntoView()}
}
const mod=$('#modal'),zoom=$('#zoom')
function openCase(k){
    const x=data.find(x=>key(x)===k)
    if(!x)return
    $('#heading').textContent=x.name+'　'+x.code
    const label={rgb:'开发航片',frozen:'冻结粗模',actual:'01 默认更新',enabled:'08 候选开启',diagnostic:'未采用 · 仅诊断'}
    const parts=['rgb','frozen','actual','enabled','diagnostic'].filter(j=>x.fig.includes(j))
    const img=parts.map(j=>btn('assets/cases/'+key(x)+'-'+j+'.jpg',label[j])).join('')
    const near=metricLoss(x)<0
    let start='<div class="tags">'+badge(x)+(x.option?'<span class="badge option">'+x.option+'</span>':'')+(near?'<span class="badge warn">50 或 80 厘米口径退步</span>':'')+'</div>'
    if(x.kind==='building'){
        let d=x.review,p=x.primary
        const rows=(role,t)=>['old','main','on'].map((j,i)=>'<tr><td>'+role+' · '+['冻结','默认','候选开'][i]+'</td><td>'+count(t.n)+'</td>'+t[j].map((v,h)=>'<td class="'+(v!=null&&v<t.old[h]?'bad':'')+'">'+pc(v)+'</td>').join('')+'</tr>').join('')
        let warning=!d.n?'<p class="callout amber"><strong>无有效复核像素</strong>保留建模视角与全部高度样本，无法给出复核视角的结论。</p>':''
        let second=x.retry?'<p><b>二次试算</b>　'+x.retry+'，P90 为 '+(x.recovery==null?'未完成':cm(x.recovery)+' 厘米')+'。'+(x.guard?'限制为'+esc(x.guard)+'。':'')+(x.notes?' 原始诊断为 '+esc(x.notes)+'。':'')+'</p>':''
        let tail=x.offer&&near?'<p class="callout amber">此候选在较宽阈值下有退步。请对照表中红色数据和原轮廓，再检查边缘遮挡。</p>':''
        let switchNote=''
        if(x.offer){
          switchNote='<p class="gap"><b>10 号视图</b>　'+(x.active10?'开启本楼的 08 候选。':'本楼使用 01，候选仍在 08 和 09。')+'</p>'
          const q=x.changes
          if(q?.n){
            switchNote+='<p class="note">从 01 切到 08，按'+(q.role==='primary'?'建模':'复核')+'机位的 '+q.threshold+' 厘米口径统计。'+count(q.gained)+' 个像素由不符合转为符合，'+count(q.lost)+' 个反向变化。后者中 '+count(q.miss)+' 个漏击，'+count(q.roof)+' 个击中屋盖，'+count(q.wall)+' 个击中墙面。命中位置无法单独说明误差成因。</p>'
          }
        }
        let group=x.local?.used?'<p><b>坡面规整</b>　同批三折 P90 从 '+cm(x.local.local.p90)+' 降到 '+cm(x.local.regular.p90)+' 厘米，屋面三角面从 '+count(x.local.local.faces)+' 减为 '+count(x.local.regular.faces)+'。</p>':''
        let repair=x.seam!=null?'<p><b>数值共边修复</b>　最大位移 '+num(x.seam*1000,3)+' 毫米，候选层另建墙底，保持原采样格。</p>':x.repartitioned?'<p><b>相邻遮挡</b>　按已装配相邻候选的范围重新分区后通过复核。</p>':''
        let missed=x.reject?'<p><b>装配限制</b>　'+esc(x.reject)+'</p>':''
        let a='<div class="grid '+(parts.length===4?'four':'three')+' proof gap">'+img+'</div>'
        let frame=x.frame?'<p class="note gap">'+esc(x.frame)+' · '+(x.role==='primary'?'建模':'复核')+'视角。模型图只显示目标楼，不含实景中的树木等遮挡物。蓝绿为旧楼、默认或诊断，橙色为可切换候选。</p>':''
        let geom='<h3 class="topgap">原边界高度误差</h3><div class="twrap"><table><thead><tr><th>版本</th><th>中位</th><th>P90</th><th>P95</th></tr></thead><tbody>'+['old','fit'].map((j,i)=>'<tr><td>'+['冻结文件','首轮三折'][i]+'</td>'+x[j].map(v=>'<td>'+cm(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div><p class="note">单位为厘米。三折的 P90 分别为 '+x.folds.map(cm).join('、')+'。冻结文件可能使用过全量样本，不能解读为独立测试。</p>'
        const support=x.support
        let bandNote=''
        if(support&&support.lower.n){
            let showBand=a=>count(a.n)+' 格，P90 为 '+cm(a.p90)+' 厘米'
            bandNote='<p class="note gap"><b>上下分格诊断</b>　上层 '+showBand(support.upper)+'，低层 '+showBand(support.lower)+'。低层格比冻结参考高程低至少 1.85 米。两组均计入首轮全样本 P90，分组后只用于排查。上层也可能含设备、遮挡或其他回波。</p>'
        }
        let screen=x.screen==null?'无原登记筛选':(x.screen?'原筛选通过':'原筛选未通过')
        let metadata='<p class="gap">'+x.method+' · '+(x.explicit?'原登记':'补充')+'分格 '+count(x.bins)+' 个，其中上层 '+count(x.upper)+' 个。原屋檐投影 '+num(x.a)+' 平方米。</p><p><b>首轮</b>　'+screen+'。'+(x.alerts?'记录了'+esc(x.alerts)+'。':'')+(x.edge?esc(x.edge)+'。':'')+'</p>'
        let outcome='<p><b>当前处置</b>　'+(x.main?'01 使用新屋面。': '01 保留冻结几何。')+(x.offer?'08 可查看'+x.option+'。候选未写入 02 电磁层。':'试算仅保留诊断，不进入 08。')+'</p>'
        let camera='<h3 class="topgap">已保存几何的深度符合率</h3><div class="twrap"><table><thead><tr><th>分组</th><th>像素样本</th><th>≤30 cm</th><th>≤50 cm</th><th>≤80 cm</th></tr></thead><tbody>'+rows('建模',p)+rows('复核',d)+'</tbody></table></div><p class="note">同一行组使用相同的冻结像素，漏击计失败。红色为低于冻结版的数值。</p>'
        let note=x.status==='kept'&&x.initialDepth!=null?'<p class="gap note">未采用的首轮试验在核心墙体口径下，复核 30 厘米符合率为 '+pc(x.initialDepth)+'。该数值单列，与已保存的浏览墙体分开。'+(x.candidateDepth!=null?'二次试验复核为 '+pc(x.candidateDepth)+'。':'')+'</p>':''
        start+=a+frame+warning+'<div class="sideby"><div>'+geom+metadata+bandNote+second+group+repair+missed+'</div><div>'+camera+switchNote+tail+note+'</div></div><div class="callout">'+outcome+'</div>'
    }else start+='<p class="gap">'+esc(x.alerts)+'。此记录不进入建筑试算分母，未进行封闭式楼房替换。</p>'
    $('#details').innerHTML=start+'<p class="note gap">核查位置　<code>batch/'+x.site+'/objects/'+x.code+'/</code></p>'
    mod.showModal();mod.scrollTop=0
}
body.addEventListener('click',e=>{let row=e.target.closest('[data-key]');if(row)openCase(row.dataset.key)})
all('[data-open]').forEach(t=>t.onclick=()=>openCase(t.dataset.open))
all('[data-pilot]').forEach(t=>t.onclick=()=>{
  all('[data-pilot]').forEach(u=>u.setAttribute('aria-pressed',String(t===u)))
  all('.panel').forEach(u=>u.hidden=t.dataset.pilot!==u.dataset.name)
})
all('.frame').forEach(s=>s.onchange=()=>{
 let pan=s.closest('.panel'),k=pan.dataset.name,idx=s.value
 let pre='assets/'+k+'-'+idx+'-',names={rgb:'开发实景',baseline:'冻结粗模',main:'01 · 固定边界',enabled:'08 · 候选开启'}
 let g=pan.querySelector('.imagegrid')
 g.classList.toggle('three',idx==='overview');g.style.gridTemplateColumns=idx==='overview'&&innerWidth>900?'repeat(3,minmax(0,1fr))':''
 g.innerHTML=Object.entries(names).filter(([k])=>k!=='rgb'||idx!=='overview').map(([key,tag])=>btn(pre+key+'.png',tag)).join('')
})
let setPics=[],now=0
function switchTo(offset){now=(now+setPics.length+offset)%setPics.length;let img=setPics[now];$('#picture').src=img.src;$('#picTitle').textContent=img.alt+'　'+(now+1)+' / '+setPics.length;$('#left').disabled=$('#right').disabled=setPics.length<2}
document.addEventListener('click',e=>{
 let v=e.target.closest('.imagebutton')
 if(v){let img=v.querySelector('img'),root=img.closest('.proof,.imagegrid');setPics=root?Array.from(root.querySelectorAll('img')):[img];now=setPics.indexOf(img);switchTo(0);zoom.showModal()}
 const close=e.target.closest('[data-close]');if(close)close.closest('dialog').close()
})
$('#left').onclick=()=>switchTo(-1);$('#right').onclick=()=>switchTo(1)
document.addEventListener('keydown',e=>{if(zoom.open&&['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();switchTo(e.key==='ArrowLeft'?-1:1)}})
;[mod,zoom].forEach(t=>t.addEventListener('click',e=>{if(e.target===t){const r=t.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)t.close()}}))
select()
