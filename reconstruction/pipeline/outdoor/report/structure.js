function structureEvidence(s){
 const p=s.footprints, f=s.files;
 if(!p||!p.after||!p.before||!p.before.positive)return '';
 const b=p.before,t=p.after;
 const pair=(tag,nz,d=0)=>[tag,fmt(b[nz],d),fmt(t[nz],d)];
 const shown=(r,key)=>fmt(r[key].covered)+' / '+fmt(r[key].size)+' · '+pct(r[key].covered/r[key].size);
 let text='<details open id="broad"><summary>大跨度屋面修正前后</summary><div class="grid"><figure>'+compare(f.footprintBefore,f.footprintAfter,'修正前','修正后');
 text+=colors([['ffca42','建筑轮廓'],['2de9be','屋顶抽查区'],['2d70f7','地面抽查区']]);
 text+='<figcaption>拖动对比俯视轮廓。两图采用相同点云与手工圈定区域。<a target="_blank" href="'+esc(f.footprintBefore)+'">打开原图</a>　<a target="_blank" href="'+esc(f.footprintAfter)+'">查看修订图</a></figcaption></figure>';
 text+='<div>'+table(['固定范围','修正前','修正后'],[[fmt(t.positive.places)+' 处屋顶覆盖',shown(b,'positive'),shown(t,'positive')],[fmt(t.negative.places)+' 处地面被占',shown(b,'negative'),shown(t,'negative')],pair('高屋面用作地面 · 格','roof_as_ground'),pair('建筑互相重叠 · m²','overlap',3),pair('建筑外未判材质 · 格','outside'),pair('建筑内未判材质 · 格','under')]);
 text+='<p>从地面中移出 '+fmt(b.ground-t.ground)+' 个高屋面观测，仍保留为屋顶证据。其余 '+fmt(t.ground)+' 个原有地面锚点高程保持不变。'+(b.separation_pass?'':'修正前有相邻对象重叠，未通过分隔检查。')+'</p>';
 text+='</div></div><p class="note">以完成地表连续性修订的版本为对照。屋顶和道路范围来自修订前的实色点云，编写分区算法前已记录，未输入建模器。抽查只能说明这些区域内的覆盖，无法给出全场建筑召回率或权属边界。楼下补面用于浏览。详见 <a href="大跨度屋面处理.md">约束与检查</a>。</p></details>';
 return text;
}
function tileEvidence(a,f){
 if(!a.tiles||!f.montage)return '';
 let r=a.tiles;
 let s='<details><summary>查看多视角选楼与轮廓约束</summary><div class="grid"><figure>'+pic(f.montage,'多张照片投影在同一屋面上与两张原视角')+'<figcaption>每行一个屋面。左侧是只用选楼照片拼成的俯视投影，灰色为缺失区域。中、右两图为局部航片裁剪。</figcaption></figure><div>';
 s+=table(['从上到下','建模覆盖','至少复见一次','复核覆盖'],r.rows);
 s+='<p>选择了 '+esc(a.plan.id)+'。屋面采样点经相机投影与深度检验后统计覆盖。可见屋面过大时，一张照片只需覆盖其中一部分。</p>';
 s+='<p>精修前后外轮廓面积差异为 '+fmt(r.changed,3)+' m²。新增水面占用 '+fmt(r.wet)+' 格，新增相邻建筑侵入 '+fmt(r.intrusion,3)+' m²。查看 <a href="多视角选楼规则.md">多视角选楼规则</a>。</p></div></div></details>';
 return s;
}
