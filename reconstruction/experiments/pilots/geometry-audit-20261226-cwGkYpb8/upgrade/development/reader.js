const rows=JSON.parse(document.getElementById('ledger').textContent);
const $=id=>document.getElementById(id);
const site={industrial:'工业区',b_block:'B 区',plymouth:'Plymouth',village_farm:'村庄',vineyard:'葡萄园'};
const shape={gable:'双坡',deck:'平顶',shed:'单坡',hip:'四坡',tiers:'多层',compound_hip:'复合四坡',parallel:'多跨'};
const lab=r=>site[r.site]+' '+r.id;
const cm=n=>n==null?'—':(n*100).toFixed(2);
const val=n=>n==null?'—':n.toFixed(2)+'%';
const change=r=>r.before==null?'未配对':r.before-r.after>.001?'改善':r.after-r.before>.001?'退化':'持平';
const decision=r=>r.status==='measured'?'拒绝 / 拒绝':'无候选 / 无候选';
const why=r=>r.status==='separate_family'?'屋型另列':r.status==='no_supported_change'?'缺少有支持的改动':'已测';
const chunks=a=>(a||[]).join('、')||'无';
const filters={all:()=>true,pair:r=>r.before!=null,gain:r=>change(r)==='改善',loss:r=>change(r)==='退化',same:r=>change(r)==='持平',oldloss:r=>!!r.dropped,local:r=>r.lost_folds>0,protect:r=>r.protected,none:r=>r.before==null,missing:r=>!r.pixels,needs:r=>r.pending>0,edited:r=>r.layer13,view:r=>r.layer15};
function detail(r){
 if(!r){$('detail').innerHTML='没有符合条件的楼栋。';return}
 let html='<h3>'+lab(r)+'　'+shape[r.shape]+'</h3><p>'+why(r)+' · '+r.pixels.toLocaleString()+' 个复核像素 · '+(r.protected?'保护楼 · ':'')+'原规则 / 试评均为'+(r.before==null?'无配对候选':'拒绝')+'</p>';
 html+='<p><b>30 厘米符合率</b>　11 号 '+val(r.p11)+'　13 号 '+val(r.p13)+'　15 号 '+val(r.p15)+'</p>';
 if(r.before!=null){
 html+='<p><b>规整候选 → 联解</b>　P90 由 '+cm(r.before)+' 变为 '+cm(r.after)+' 厘米。整栋逐折'+(r.whole0?'通过':'未通过')+' → '+(r.whole1?'通过':'未通过')+'。局部分区恢复 '+r.restored_folds+' 折，新增失败 '+r.lost_folds+' 折。</p>';
 const a=r[$('role').value];if(a&&a.n)html+='<p><b>固定射线</b>　'+a.n.toLocaleString()+' 条。原有命中丢失 '+a.lost+' 条，新命中 '+a.gained+' 条。30 厘米内新增 '+a.fixed30+' 条，转出 '+a.bad30+' 条。</p>';
 html+='<p><b>联解限制</b>　'+chunks(r.blocks)+'</p><p><b>原候选分区</b>　失败 '+r.actual_failed+' 项，缺证 '+r.pending+' 项。试评未放宽。</p>';
 const label={pass:'通过',failed:'失败',needs_evidence:'缺证',sparse:'稀疏'};
 if(r.zones)html+='<details><summary>分区编号与三折 P90（厘米）</summary><p>每格按“样本数 · 原规整 → 联解”排列。主分区与补充分区可能重叠，不能合计为独立面积。状态同时考虑样本、中位数和 P90。</p><div class="data"><table><thead><tr><th>区域</th><th>原判 → 联解</th><th>第 1 折</th><th>第 2 折</th><th>第 3 折</th></tr></thead><tbody>'+r.zones.map(z=>'<tr><td>'+z.name+'</td><td>'+(label[z.a]||z.a)+' → '+(label[z.b]||z.b)+'</td>'+z.folds.map(x=>'<td>'+x[0]+' · '+cm(x[1])+' → '+cm(x[2])+'</td>').join('')+'</tr>').join('')+'</tbody></table></div></details>';
 if(r.dropped)html+='<p><b>历史退步折</b>　'+r.dropped.map(x=>'第 '+(x.fold+1)+' 折 · 最差局部 '+(x.worst||'待核')+' · P90 '+cm(x.worst_fold?.p90)+' 厘米').join('，')+'</p>';
 }
 html+='<p><b>原规则记录</b>　'+chunks(r.reference)+'</p><p><b>既有拒绝记录</b>　'+chunks(r.historical)+'</p><p><b>本次对照前的结构与筛查记录</b>　'+chunks(r.current)+'</p>';
 $('detail').innerHTML=html;
}
let active=null;
function display(){
 const text=$('query').value.toLowerCase().trim(),f=$('which').value;
 const x=rows.filter(r=>filters[f](r)&&(lab(r)+' '+r.site+' '+shape[r.shape]).toLowerCase().includes(text));
 $('count').textContent=x.length+' / 180 栋';
 if(!x.includes(active))active=x[0];detail(active);
 $('items').innerHTML=x.map((r,i)=>'<tr class="'+(r===active?'active':'')+'"><td><button data-i="'+i+'">'+lab(r)+'</button></td><td>'+shape[r.shape]+'</td><td>'+cm(r.before)+'</td><td>'+cm(r.after)+'</td><td class="'+(change(r)==='退化'?'down':change(r)==='改善'?'up':'')+'">'+change(r)+'</td><td>'+val(r.p11)+'</td><td>'+val(r.p13)+'</td><td>'+val(r.p15)+'</td><td>'+decision(r)+'</td></tr>').join('');
 $('items').querySelectorAll('button').forEach(b=>b.onclick=()=>{active=x[+b.dataset.i];display();if($('detail').getBoundingClientRect().top<58)$('detail').scrollIntoView()});
}
$('query').oninput=display;$('which').onchange=display;$('role').onchange=()=>detail(active);
$('reset').onclick=()=>{$('query').value='';$('which').value='all';$('role').value='review';active=null;display()};
document.querySelectorAll('.slide').forEach(s=>{const r=s.querySelector('input');r.oninput=()=>{s.querySelector('.old').style.clipPath='inset(0 '+(100-r.value)+'% 0 0)';s.querySelector('.bar').style.left=r.value+'%'}});
active=rows.find(r=>r.id==='B014'&&r.site==='plymouth');display();
