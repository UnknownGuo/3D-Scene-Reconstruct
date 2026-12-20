function reference_A(s){
 const f=s.files;
 if(!f.reference)return '';
 return '<details><summary>与全 A 区第三版并排看</summary><div class="half"><figure>'+pic(f.reference,'全 A 区第三版参考图')+
 '<figcaption>全 A 区第三版现有总览。浏览地面含推算和临时占位，分区验收仍未通过。只借用显示标准，未读取 A 区原片。</figcaption></figure><figure>'+pic(f.scene,s.name+'修订粗模')+
 '<figcaption>'+esc(s.name)+'。与参考图采用相同的主要对象颜色和分层原则。场地大小、建筑密度、朝向与拍摄高度不同。两图不等比例，不能据此判断测量精度。</figcaption></figure></div>'+
 '<p class="note">检查时先看主体是否可辨、道路与空地是否被建筑占用，再看地表来源和遮挡处是否有证据。黑色表示已有表面且材质未判，浅色背景为未显示几何的位置。精修件单独比较。</p></details>';
}
function gridResult(s){
 const g=s.grid;
 if(!g)return '';
 const a=g.before,b=g.after;
 const names={B:'建筑',G:'地表与低植被',T:'乔木',V:'车辆',W:'水面'};
 const same=(x,k)=>fmt(x.classes[k].matched)+' / '+fmt(x.classes[k].observed);
 let rows=Object.keys(names).filter(k=>b.classes[k].observed||b.classes[k].predicted||a.classes[k].predicted).map(k=>[names[k]+' '+k,same(a,k),same(b,k),fmt(a.classes[k].predicted)+' → '+fmt(b.classes[k].predicted)]);
 let out='<h3>隔离照片上，哪些位置放对了</h3><div class="grid"><div><div id="checkGrid"></div><div class="switch" id="splates">'+g.samples.map((q,i)=>'<button type="button" data-probe="'+i+'">图 '+fmt(i+1)+'</button>').join('')+'</div>';
 out+=colors([['3de8bb','都对'],['54ccff','修正'],['f4543e','退化'],['fec92f','仍有差异'],['acadc0','未判读']]);
 out+='<p class="note">圆心是判读位置。标签最左侧为照片判读，后面依次是初版和修订版预测。N 表示无覆盖，X 表示照片上不确定。点击图片可放大。</p></div>';
 out+='<div><div class="brief"><strong>'+fmt(a.hits)+' → '+fmt(b.hits)+' / '+fmt(b.valid)+' 个可辨位置与照片一致</strong><p>取 '+fmt(g.samples.length)+' 张照片、'+fmt(b.total)+' 个固定位置。'+fmt(b.unknown)+' 个不可判读。'+fmt(g.better)+' 处修正、'+fmt(g.worse)+' 处退化。未被模型覆盖的可辨位置从 '+fmt(a.missing)+' 处变为 '+fmt(b.missing)+' 处。</p></div>';
 out+=table(['类别','初版一致 / 判读','修订一致 / 判读','模型给出'],rows);
 out+='<p>实际为地面却被当作建筑的点有 '+fmt(a.counts.GB||0)+' → '+fmt(b.counts.GB||0)+' 个。只计本组照片中可辨读的采样点。</p>';
 if(g.edges[0])out+='<p>在抽查中有 '+fmt(g.edges[0].n)+' 幅图前后都含足够的建筑轮廓。3 像素内的图像边缘支持中位比例从 '+pct(g.edges[0].p50)+' 变为 '+pct(g.edges[1].p50)+'。屋面纹理和树影也会产生边缘。</p>';
 out+='</div></div><p class="note">抽样和类别事先固定。助手先看去畸变后的照片标点，封存记录后才计算这些位置的模型类别。只抽查已定位的照片。同一位置可在不同照片重复出现，面积小的对象可能没有样本。助手已经见过建模结果，未做独立人工复标。结果不能换算成逐栋召回率。参见 <a href="照片抽查规则.md">照片抽查规则</a>。</p>';
 return out;
}
function bindChecks(s){
 if(!s.grid||!s.grid.samples.length)return;
 const buttons=document.querySelectorAll('[data-probe]');
 function select(i){
  buttons.forEach((b,j)=>{b.classList.toggle('on',j===i);b.setAttribute('aria-pressed',String(j===i))});
  const t=s.grid.samples[i],r=s.files;
  $('#checkGrid').innerHTML='<figure>'+pic(r[t.media],'照片上 24 个判读位置')+'<figcaption>图 '+fmt(i+1)+' · '+esc(t.frame)+'　<a href="'+esc(r[t.markers])+'" target="_blank" rel="noopener">仅查看抽查位置</a></figcaption></figure>';
 }
 buttons.forEach((b,i)=>b.onclick=()=>select(i));
 select(0);
}
