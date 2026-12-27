'use strict';
const el=id=>document.getElementById(id),fmt=(x,n=2)=>x===null||x===undefined?'—':Number(x).toFixed(n),cm=x=>x==null?'—':fmt(x*100),num=x=>Number(x).toLocaleString('zh-CN'),yes=x=>x===true?'通过':x===false?'未过':'—';
function table(head,rows,on=-1){
 return '<table><thead><tr>'+head.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map((r,i)=>'<tr'+(on===i?' class="focus"':'')+'>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
const modes={frozen:'冻结粗模',main:'原 01 默认',old08:'上轮 08 全部候选',old10:'上轮 10 完整复核',previous_fixed:'上轮 10 固定轮廓对照',dev01:'本轮 01 默认',review11:'本轮 11 固定轮廓复核',proposed:'新试算（含未过项）'};
const kinds={deck:'平顶',shed:'单坡',gable:'双坡',hip:'多坡',compound_hip:'多翼',parallel:'多跨拱顶',tiers:'多层板式'};
const gate={screen_steep:'坡面过陡',screen_clearance:'净空',clearance:'净空',coverage:'覆盖',inherited_joint_gap:'既有接缝异常',insufficient_camera_votes:'支持机位不足',insufficient_plane_support:'平面支持不足','One of the Geometry inputs is of incorrect geometry type.':'有空几何输入','float32 eave vertex collision':'写出后檐口顶点重合','insufficient wall clearance':'墙顶净空不足','nonmanifold boundary':'非流形边界','not a numerical seam':'接缝偏差过大','observed floor reaches proposed eave':'墙脚与拟合檐口冲突','terrain conflicts too large to attribute to local triangulation':'地形冲突过大','under eave height':'檐下高度不足','unsupported change to original wall boundary':'墙边线位移无依据','unusable cell':'分区无效','wall clearance':'墙顶净空不足',R1_mesh:'实体构网',R1_fold_geometry:'网格不全',R2_supplementary:'仅补充分格',R2_errors:'整栋折误差',R3_prior_or_assembly:'原结构或装配',R3_structure:'结构核查',R4_views:'机位下降或缺证',R4_depth:'机位下降或缺证',R5_not_sole_proxy:'旧拒绝原因不能豁免',R6_geometry:'面片不规整',R7_regions:'局部超限或缺证',no_new_geometry:'保留原模型',supplementary:'补充分格',clipped:'边界裁切',low_coverage:'覆盖不足',joint_gap:'既有接缝',holdout_or_local:'留折或分区未通过',depth_or_missing:'机位退步或缺测',no_p90_gain:'P90 缺增益',retain_if_no_proven_gain:'高符合率保护',irregular:'不规整',review_missing:'复核缺测',screen_gradient:'坡度',screen_depth_agreement:'深度',screen_gain:'增益',screen_wall_conflict:'墙体冲突',prior_screen:'原筛选',registered_depth_regression:'登记深度退步',validation_error:'留折高度误差',existing_joint_gap:'既有接缝异常',supplementary_only:'仅补充分格',boundary_clipped:'边界被截',family_unstable:'屋形不稳定', 'holdout fit':'留折代理面', 'lower bins':'带低层的代理面','depth agreement':'深度一致性', gradient:'梯度',steep:'过陡',gain:'增益','wall conflict':'墙体冲突','unstable partition count':'各折分区数量不同','previous_nonheight':'既有非高度问题', 'six-camera comparisons':'两组机位比较','scene contacts':'场景接触','protected prior 10':'保护组原复核对比','insufficient global fit':'整栋三折','irregular surface':'表面不规整','weak or partial coverage':'覆盖不足','no P90 gain':'P90 未改善',unstable_family:'各折屋型变化'};
const labels=a=>(a||[]).map(q=>gate[q]||q).join('、')||'无';
const choices=Object.keys(sites).filter(s=>s!=='reservoir').sort((a,b)=>a==='all'?-1:b==='all'?1:0).map(s=>'<option value="'+s+'">'+sites[s]+'</option>').join('');
el('where').innerHTML=el('site').innerHTML=choices;
function sums(){
 const a=summaryRows.filter(x=>x.site===el('where').value&&x.role===el('role').value&&x.cm===Number(el('cut').value));
 el('sums').innerHTML='<div class="scroll">'+table(['版本','有像素 / 原栋数','按像素','按栋等权','符合像素','漏击像素','较 01 改善 / 退步'],a.map(x=>[modes[x.mode],x.n_valid+' / '+x.n_all,fmt(x.weighted_pct)+'%',fmt(x.equal_pct)+'%',num(x.hits),num(x.missed),x.gained_vs_01+' / '+x.worse_vs_01]),6)+'</div>';
}
for(const id of ['where','role','cut'])el(id).onchange=sums;sums();
const tag=r=>r.site+'-'+r.id,percent=(q,h)=>q&&q[0]?fmt(q[h]*100/q[0])+'%':'—',txt=r=>r.inspect11?'11 复核':r.diagnostic12?'12 试验':r.new_p90!=null?'仅试算':r.trial_status==='separate_family'?'原多层模型':'沿用原楼';
const rule={all:r=>true,new:r=>r.new_p90!=null,'11':r=>r.inspect11,bad:r=>r.regular===false,lost:r=>r.new_p90!=null&&r.new_p90-r.prior_p90>.001,none:r=>!r.old_candidate,high:r=>r.high_group==='high',missing:r=>r.high_group==='missing'};
let current='plymouth-B014';
function select(b,move=false){
 current=tag(b);const root=el('detail');
 const pic=(name,label)=>{const src='assets/'+current+'-'+name;return '<figure><a target="_blank" href="'+src+'"><img src="'+src+'" alt="'+b.siteName+' '+b.id+' '+label+'"></a><figcaption>'+label+'</figcaption></figure>'};
 let body='<div class="spread"><h3>'+b.siteName+'　'+b.id+'　·　'+kinds[b.shape]+'</h3><span class="tag">'+txt(b)+'　 /　'+(b.registered?'原登记':'补充分格')+'　'+num(b.n)+' 格</span></div>';
 body+='<div class="'+(b.new_p90==null?'triptych':'quad')+'">'+pic('rgb.jpg','同机位原图')+pic('frozen.jpg','冻结粗模')+pic('before.png','上轮固定轮廓试算')+(b.new_p90==null?'':pic('new.png','本轮新试算'))+'</div>';
 body+='<p>上轮固定试算的三折 P90 为 '+b.former_folds.map(cm).join('、')+' 厘米。上轮最终面规整度'+yes(b.former_regular)+'。'+(b.new_p90==null?'本轮未增加其他屋面。':'本轮规整度'+yes(b.regular)+'，多视不退步检查'+yes(b.dep)+'。')+'</p>';
 body+='<p><b>本轮未替换 01</b>　'+labels(b.fail01)+'</p><p class="note">原拒绝项　'+labels(b.prior_reasons)+'<br>旧试算重判　'+labels(b.prior_rejected)+'<br>原筛选明细　'+labels(b.screen_evidence)+'<br>原输入及试算诊断　'+labels(b.why)+'</p>';
 if(b.new_p90!=null)body+='<p class="note">新筛选附加项　'+labels(b.causes)+'<br>新筛选明细　'+labels(b.screen)+'<br>未进入 11 的原因　'+labels(b.review_block)+'<br>试算接触对象　'+(Object.keys(b.contacts||{}).join('、')||'无')+(Object.keys(b.trials||{}).length?'<br>早期试验失败记录　'+labels(Object.values(b.trials)):'')+'</p>';
 body+='<h4>同一组射线上的符合率</h4>';
 const tr=[];
 for(const mode of ['frozen','main','previous_fixed','old10','proposed','review11']){
  if(mode==='proposed'&&b.new_p90==null)continue;
  let q=b.cam.primary[mode],u=b.cam.review[mode];
  tr.push([modes[mode],...([2,3,4].map(h=>percent(q,h))),...([2,3,4].map(h=>percent(u,h))),!u?'—':num(u[1])+' / '+num(u[0])]);
 }
 body+='<div class="scroll">'+table(['模型','建模 30','建模 50','建模 80','复核 30','复核 50','复核 80','复核漏击 / 总像素'],tr,tr.length-1)+'</div>';
 if(b.regions){
  const state={pass:'通过',failed:'超限',needs_evidence:'待核',sparse:'稀疏'};
  const zone=k=>({all:'含低层全格',original:'原上层格',low:'低层'}[k]||k.replace('raised_observation_','凸起观测 ').replace('raised_','额外凸起 ').replace('roof_feature_','附属分区 ').replace('span_','跨度 ').replace('wing_','翼 ').replace('low_zone_','低层片区 ').replace('plane_','坡面 ').replace('slope_','坡段 '));
  body+='<h4>新试算的分折高度误差</h4><p class="note">各折依次显示格数、中位数、P90，误差单位为厘米。区域可以重叠，不能相加。空白值记作缺证。</p><div class="scroll boxlist">'+table(['来源与分区','总格数','合并 P90','折一','折二','折三','判定'],b.regions.map(([cat,k,s,n,p,f])=>[cat+' · '+zone(k),n,cm(p),...f.map(t=>t[0]+' / '+cm(t[1])+' / '+cm(t[2])),(s==='failed'?'<b>':s==='pass'?'<strong>':'<span>')+state[s]+(s==='failed'?'</b>':s==='pass'?'</strong>':'</span>')]))+'</div>';
 }
 root.innerHTML=body;
 for(const r of el('listing').querySelectorAll('tbody tr'))r.classList.toggle('focus',r.dataset.id===current);
 if(move)root.scrollIntoView({block:'start'});
}
function listing(){
 const value=el('query').value.trim().toLowerCase(),site=el('site').value,filter=el('filter').value;
 const a=buildings.filter(r=>(site==='all'||r.site===site)&&rule[filter](r)&&(r.siteName+' '+tag(r)+' '+kinds[r.shape]).toLowerCase().includes(value));
 el('count').textContent='显示 '+a.length+' / 180 栋';
 el('listing').innerHTML=table(['场景','编号','屋形组','旧 P90 · cm','新 P90 · cm','新网格规整度','冻结 30','11 复核 30','输出'],a.map(r=>[r.siteName,'<button class="flat">'+r.id+'</button>',kinds[r.shape],cm(r.prior_p90),r.new_p90==null?'—':'<span class="'+(r.new_p90<r.prior_p90?'up':'down')+'">'+cm(r.new_p90)+'</span>',yes(r.regular),percent(r.cam.review.frozen,2),percent(r.cam.review.review11,2),txt(r)]));
 el('listing').querySelectorAll('tbody tr').forEach((row,i)=>{row.dataset.id=tag(a[i]);row.onclick=()=>select(a[i],true)});
 if(a.length)select(a.find(r=>tag(r)===current)||a[0]);else el('detail').textContent='没有符合条件的建筑。';
}
el('site').onchange=el('filter').onchange=el('query').oninput=listing;
el('clear').onclick=()=>{el('query').value='';el('site').value=el('filter').value='all';current='plymouth-B014';listing()};
listing();
