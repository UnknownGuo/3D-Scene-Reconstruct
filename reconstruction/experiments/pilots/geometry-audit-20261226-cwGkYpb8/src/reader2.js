const $=k=>document.getElementById(k),fmt=n=>n.toLocaleString('zh-CN');
const delta=(v,n)=>n?((v>0?'+':'')+(100*v/n).toFixed(3)):'—';
const rate=(v,n)=>n?(100*v/n).toFixed(2)+'%':'—';
const pic=(id,cap)=>'<figure><a href="assets/'+id+'" target="_blank"><img src="assets/'+id+'" alt="'+cap+'"></a><figcaption>'+cap+'</figcaption></figure>';
let focus=rows.find(r=>r.id==='B020'&&r.site==='plymouth');
const mode={without:'保护组 · 原无候选',with:'保护组 · 原有候选','':'普通对象'};
function show(r,scroll){
 focus=r;
 const key=r.site+'-'+r.id;
 const more=r.applied?pic('p2-'+key+'-11.png','11 号视图')+pic('p2-'+key+'-13.png','13 号视图'):pic(key+'-frozen.jpg','冻结粗模，供识别原对象');
 let detail='<h3>'+r.place+' '+r.id+'　'+r.result+'</h3><p>'+mode[r.protected]+'。'+(r.applied?'开发视图 13 调整了原楼。':'13 保留第一阶段几何。')+(r.neighbours.length?' 首轮会影响 '+r.neighbours.join('、')+'，已退回该方案。':'')+(r.extra.length?' 14 另有待核推断。':'')+'</p>';
 detail+='<div class="'+(r.applied?'triptych':'pair')+'">'+pic(key+'-rgb.jpg','登记原图')+more+'</div>';
 detail+='<div class="scroll"><table><thead><tr><th>机位组</th><th>有效像素</th><th>阈值</th><th>11</th><th>13</th><th>百分点</th><th>净增像素</th></tr></thead><tbody>';
 for(const g of ['primary','review']){
 const n=r[g+'_n'];
 for(const cut of [30,50,80]){
 const before=r[g+'_before'+cut],after=r[g+'_after'+cut],v=after-before;
 detail+='<tr><td>'+(g==='primary'?'建模':'复核')+'</td><td>'+fmt(n)+'</td><td>'+cut+' 厘米</td><td>'+rate(before,n)+'</td><td>'+rate(after,n)+'</td><td>'+delta(v,n)+'</td><td>'+ (n?fmt(v):'—')+'</td></tr>'
 }}
 detail+='</tbody></table></div><p class="note">原编号保留。内部空隙检查中，'+fmt(r.gap)+' 格有低位回波线索，'+fmt(r.unknown)+' 格缺少有效证据。'+r.open_sides+' 个立面方向进入开口检索。只有缺测不能据此分栋。</p>';
 $('detail').innerHTML=detail;
 document.querySelectorAll('#listing tr[data-id]').forEach(z=>z.classList.toggle('focus',z.dataset.id===key));
 if(scroll)$('detail').scrollIntoView({block:'start'})
}
function paint(){
 const status=$('sub').value,q=$('query').value.trim().toLowerCase(),role=$('role').value;
 let subset=rows.filter(r=>({all:true,change:r.applied,with:r.protected==='with',without:r.protected==='without',neighbour:!!r.neighbours.length,missing:!r.review_n})[status]&&(r.place+' '+r.id+' '+r.site).toLowerCase().includes(q));
 $('num').textContent=subset.length+' / 180 栋';
 $('listing').innerHTML='<table><thead><tr><th>场景与编号</th><th>本轮处理</th><th>保护组</th><th>11</th><th>13</th><th>百分点</th></tr></thead><tbody>'+subset.map((r,i)=>{
 let n=r[role+'_n'],v=r[role+'_gain30'];
 return '<tr data-id="'+r.site+'-'+r.id+'" data-index="'+i+'"><td><button type="button" class="flat">'+r.place+' '+r.id+'</button></td><td>'+r.result+'</td><td>'+({'':'—',with:'有候选',without:'无候选'})[r.protected]+'</td><td>'+rate(r[role+'_before30'],n)+'</td><td>'+rate(r[role+'_after30'],n)+'</td><td>'+delta(v,n)+'</td></tr>'
 }).join('')+'</tbody></table>';
 $('listing').onclick=e=>{const tr=e.target.closest('tr[data-id]');if(tr)show(subset[Number(tr.dataset.index)],true)};
 if(subset.length)show(subset.includes(focus)?focus:subset[0],false);else $('detail').textContent='没有匹配的对象。';
 $('listing').scrollTop=0
}
$('sub').onchange=paint;$('role').onchange=paint;$('query').oninput=paint;
$('clear').onclick=()=>{$('sub').value='all';$('role').value='review';$('query').value='';paint()};
paint();
