const $=s=>document.querySelector(s), esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const fmt=(n,d=0)=>n===null||n===undefined?'—':Number(n).toLocaleString('zh-CN',{minimumFractionDigits:d,maximumFractionDigits:d});
const pct=n=>n==null?'—':fmt(100*n,1)+'%';
const stats=(s,n=2)=>s?[s.p50,s.p90,s.max].map(v=>fmt(v,n)).join(' / '):'—';
const own=(a,k)=>a[k]||0;
function table(head,rows,cls=''){
 return '<div class="tablebox"><table class="'+cls+'"><thead><tr>'+head.map(r=>'<th>'+esc(r)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(t=>'<td>'+esc(t)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
function pic(a,alt,hero=false){return !a?'':'<div class="pic '+(hero?'hero':'')+'"><a href="'+esc(a)+'" target="_blank" rel="noopener"><img alt="'+esc(alt)+'" src="'+esc(a)+'"></a></div>'}
function compare(a,b,lab1,lab2){
 return '<div class="compare"><img src="'+esc(b)+'" alt="'+esc(lab2)+'"><img class="initial" src="'+esc(a)+'" alt="'+esc(lab1)+'"><span class="badge">'+esc(lab1)+'</span><span class="badge right">'+esc(lab2)+'</span><div class="blade"></div><input type="range" min="0" max="100" value="44" aria-label="拖动比较前后模型"></div>';
}
function btn(file,txt,primary=false){return file?'<a class="button'+(primary?' primary':'')+'" download href="'+esc(file)+'">'+esc(txt)+'</a>':''}
function colors(rows){return '<div class="legend">'+rows.map(([color,label])=>'<span><i style="--c:#'+color+'"></i>'+label+'</span>').join('')+'</div>'}
const modes={scene:'斜俯视',overhead:'正上方',orthophoto:'点云实色',map:'地表来源',ui:'Blender',initial:'初试'};
const palettes={scene:[['d83d39','建筑'],['f8d137','车辆'],['268242','树木'],['6bc76b','草地'],['7b7b80','硬地'],['96784f','裸土'],['3c70cb','水'],['111111','未判']],map:[['24857f','裸露地表观测'],['74ad5b','可见植被'],['d2886c','浏览补面'],['4978b5','水面'],['a680c3','临时水面'],['a94237','建筑范围']]};
function showLayer(s,mode){
 const captions={scene:'斜俯视图由保存后重新打开的 Blender 三角面绘制。显示规则与“完整浏览”一致。',overhead:'正上方投影。正北朝上，颜色按地物类别区分。',orthophoto:'融合点云的格内平均实色。无可靠点的位置可能留黑，仅供识别场景，未经正射校正。',map:'红色覆盖建筑范围。补面可供浏览，不能当作地面观测。可见植被不代表裸土高程。',ui:'Linux 原生 Blender 的完整浏览视口。工程编辑和证据核查也经过自动切换检查。',initial:'同一批照片第一次装配的结果，尚未进行坡面延伸和临时水面复核。'};
 $('#mainpic').innerHTML=pic(s.files[mode],s.name+' · '+modes[mode],true)+'<figcaption>'+captions[mode]+'</figcaption>'+colors(palettes[mode]||(mode==='orthophoto'?[]:palettes.scene));
 document.querySelectorAll('[data-layer]').forEach(el=>{el.classList.toggle('on',el.dataset.layer===mode);el.setAttribute('aria-pressed',el.dataset.layer===mode)});
}
function detail(s){
 const a=s.agent,f=s.files;
 if(!a||a.status==='abstain')return '<div class="k">02　/　建筑精修</div><h2>未生成精修件</h2><p>'+esc(s.noAgent||'正在等待多视角复核。')+'</p>';
 const v=a.plan,old=v.before,cur=v.after,kind=v.surface;
 const qual=kind&&kind.roof?'<p>屋面有 '+pct(kind.roof.direct)+' 的贴图像素直接来自投影，墙面为 '+pct(kind.walls&&kind.walls.direct)+'。小缝可用近邻补色，米灰色表示没有足够的直接观测。</p>':'<p>本件没有通过纹理编辑，保留几何外观。</p>';
 let text='<div class="k">02　/　建筑精修</div><h2>'+esc(s.name)+' · '+esc(v.id)+'　'+esc(a.title)+'</h2>';
 text+='<div class="grid"><figure>'+compare(f.before,f.after,'原始粗模','保留结果')+'<figcaption>拖动竖线查看同位置、同尺度的原始体块与精修结果。也可以直接打开 <a href="'+f.after+'">精修图</a> 或 <a href="'+f.detailUI+'">Blender 实际视口</a>。</figcaption></figure>';
 text+='<div><div class="brief"><strong>'+esc(a.note)+'</strong>'+qual+'<p>模型有 '+fmt(a.faces)+' 个三角面，'+fmt(v.panels)+' 个共面窗区。底层保留同位置原始粗模，默认隐藏。</p></div><div class="actions">'+'<a class="button primary" href="'+esc(f.inspect)+'">旋转查看建筑</a>'+btn(f.building,'单栋精修 .blend')+btn(f.context,'放回场景 .blend')+'</div>';
 text+=table(['内部重绘对照','原始','保留'],[['屋面深度平均差 · m',fmt(old.mean_depth,3),fmt(cur.mean_depth,3)],['0.60 m 内命中',pct(old.hit),pct(cur.hit)],['平均颜色差 · 0–255',fmt(old.mae,1),fmt(cur.mae,1)]]);
 text+='<p class="note">上述 '+cur.views+' 个内部反馈视角曾参与几何重建，没有提供贴图像素。深度差超过 2 米或投影缺失按 2 米计。颜色差同时受纹理和轮廓变化影响。</p></div></div>';
 text+=tileEvidence(a,f)+timeline(s);
 if(f.contextPic)text+='<p><a href="'+esc(f.contextPic)+'" target="_blank" rel="noopener">查看精修放回原位的 Blender 视口</a>　·　在副本中原位替换，周边对象保持不动。</p>';
 text+='<details open><summary>查看真实观察与精修过程</summary><div class="grid"><figure>'+pic(f.evidence,'同机位照片、粗模、精修对照')+'<figcaption>每行从左到右为建模照裁片、原始几何、修改后的同相机投影。最多展示三个反馈视角。</figcaption></figure><div>'+table(['工具','决定','依据或约束'],a.events)+'<p class="note">模型决定操作，几何门槛可否决修改。粗模与精修使用同一局部米制坐标。</p></div></div>';
 if(f.features&&v.panels>0)text+='<div class="half"><figure>'+pic(f.features,'青色窗面标注')+'<figcaption>青色外框是已经拆分的共面区域，进入编辑模式可通过 Panel 顶点组选中。</figcaption></figure><figure>'+pic(f.panels,'多角度窗面证据')+'<figcaption>窗面工具提出的候选，每行对应两张不同的建模照片，标注数量以最终文件为准。</figcaption></figure></div>';
 text+='</details>';
 for(const r of (a.retry||[])){
  text+='<details open><summary>复查'+esc(r.tool)+'的实际投影</summary><div class="grid"><figure>'+pic(f[r.media],'屋缘及屋脊的额外观察')+'<figcaption>每行从左到右为航片、原体块投影、拟议方案投影。金色为可见屋缘，青色为屋脊。位置来自几何投影，亮线并非手工标注。</figcaption></figure>';
  text+='<div><p>首次复核要求重试。程序又检查了 '+fmt(r.model_views)+' 个建模角度，平均投影损失由 '+fmt(r.before,3)+' 降至 '+fmt(r.after,3)+'，再把 '+fmt(r.evidence)+' 组叠图交给视觉模型。'+(r.accepted?'模型接受了本次几何提议。':'模型仍未接受这项几何提议。')+'</p><p class="note">这是一次内部复判。额外检查使用了参与建模的照片，各版本均保留。见 <a href="建筑重试规则.md">重试规则</a>。</p></div></div></details>';
 }
 if(a.competition&&f.roofCompare){
  const duel=a.competition,last=a.previous,open=last&&last.same_review&&Math.abs(last.depth-cur.mean_depth)>.025?' open':'';
  text+='<details'+open+'><summary>查看屋脊与各候选方案</summary><div class="grid"><figure>'+pic(f.roofCompare,'各屋面折线投回同一照片')+'<figcaption>每行对应表中一个候选。左为同一张建模照片，中间用青色标出屋面折线的投影，右侧按屋面朝向着色。折线只标出相邻屋面夹角超过 8°、长度超过 14 厘米的可见边。</figcaption></figure><div><p>视觉模型初选为 <strong>'+esc(duel.nominee)+'</strong>。程序继续检查能通过几何条件的工具，视觉模型可再次否决。</p>';
  text+=table(['屋面候选','分数','深度差 · m','视角','处理'],duel.rows);
  if(last&&last.same_review){
    text+='<p>在相同粗模、相同内部反馈照片上，<a href="'+esc(f.singlePass)+'">单次选择版本</a>为'+esc(last.form)+'，平均深度差从该版的 '+fmt(last.depth,3)+' 米变为 '+fmt(cur.mean_depth,3)+' 米，平均颜色差从 '+fmt(last.color,1)+' 变为 '+fmt(cur.mae,1)+'。</p>';
  }
  text+='<p class="note">分数综合深度差、命中、重合与复杂度，越小越好。折面用点云局部插值，可能生成不必要的碎面。表中记录加檐前的候选，最终数字以上方成品为准。详见 <a href="建筑复核规则.md">建筑复核规则</a>。</p></div></div></details>';
 }
 return text;
}
function show(idx,remember=true){
 const s=D.scenes[idx],f=s.files,h=s.health,z=s.agent,c=s.poses;
 document.querySelectorAll('[data-site]').forEach(b=>{b.classList.toggle('on',Number(b.dataset.site)===idx);b.setAttribute('aria-pressed',Number(b.dataset.site)===idx)});
 let v='<section id="model"><div class="k">01　/　户外粗模</div><h2>'+esc(s.name)+'　'+esc(s.camera)+'</h2><div class="facts">';
 const nums=[[fmt(s.raw),'张原始照片 · '+s.resolution],[fmt(s.registered)+' / '+fmt(s.model),'注册 / 建模照'],[fmt(s.cloud/10000,1)+' 万','融合三维点'],[fmt(own(h.visible,'building'))+' / '+fmt(own(h.visible,'vehicle'))+' / '+fmt(own(h.visible,'tree')),'可见建筑 / 车辆 / 树木单元']];
 for(const [val,label] of nums)v+='<div><strong>'+val+'</strong><span>'+esc(label)+'</span></div>';
 v+='</div><div class="grid"><div><div class="switch" style="margin-bottom:10px">'+Object.entries(modes).filter(([key])=>f[key]).map(([k,m])=>'<button data-layer="'+k+'">'+esc(m)+'</button>').join('')+'</div><figure id="mainpic"></figure></div>';
 v+='<div><div class="brief"><strong>场地观察</strong><p>'+esc(s.comment)+'</p></div><div class="actions">'+'<a class="button primary" href="'+esc(f.explore)+'">旋转检查整场</a>'+btn(f.coarse,'场景粗模 .blend')+btn(f.building,'单栋精修 .blend')+(f.inspect?'<a href="'+esc(f.inspect)+'">旋转查看建筑</a>':'')+'</div>';
 v+=table(['检查项目','结果'],[['地表覆盖范围',fmt(h.width)+' × '+fmt(h.height)+' m'],['浏览补面比例',pct(s.base.fill_share)+' → '+pct(h.fill_share)],['地表高差超过 1 m 的邻接边',fmt(s.base.step_gt1)+' → '+fmt(h.step_gt1)],['水域 / 其中临时格',fmt(h.water)+' / '+fmt(h.water_provisional)],['待核对象 / 未分地类的格子',fmt(h.candidates.length)+' / '+fmt(h.unclassified_active)],['三种工作区可见网格数',Object.values(h.layers).join(' / ')]]);
 v+='<p class="note">每格 0.5 × 0.5 米。箭头左侧为初试，右侧为修订结果。物体数量按存在性规则统计，属性待核的对象仍可见。树木可按树群表达。</p></div></div>';
 v+='<details><summary>查看接地、证据和未解决问题</summary><div class="half"><div>'+table(['项目','检查值'],[['车轮接地绝对差 · m（中位 / P90 / 最大）',stats(h.wheels,3)],['车轮高差超过 20 cm / 无参照',fmt(h.wheel_gt20cm)+' / '+fmt(h.missing_contacts)],['树基高差超过 40 cm 或无参照',fmt(h.tree_gt40cm)],['周围 2.5 m 内无观测格的建筑',fmt(h.no_nearby_anchor)],['补面到最近实测格的距离 · m',stats(h.fill_to_anchor)],['有多帧语义支持的格子',fmt(h.semantic_supported)]])+'</div><div><p>'+esc(s.risk)+'</p><p class="note">车轮参照来自导出的几何面，可能是补面。相邻地面高差包括真实台阶和坡坎。小样视觉复查每行左右各取一个观察角度，黄色小框标出目标附近。</p><div class="actions">'+['building','vehicle','tree','water'].map((k,i)=>f[k+'Checks']?'<a href="'+f[k+'Checks']+'">'+['建筑照片','车辆照片','树木照片','水面照片'][i]+'</a>':'').join(' ')+'</div></div></div></details>';
 v+=structureEvidence(s)+reference_A(s)+methods(s)+elevation(s)+missed(s)+'</section>';
 v+='<section id="detail">'+detail(s)+'</section>';
 if(c){
  v+='<section id="checks"><div class="k">核查照片　/　'+esc(s.name)+'</div><h2>隔离的 '+c.tested+' 张照片中，'+c.located+' 张定位成功</h2>';
  v+='<p>'+esc(s.checknote)+'</p>';
  if(s.overlays&&s.overlays.coverage){
    const ov=s.overlays;
    v+='<p class="note">定位成功的照片中，画面有模型覆盖的比例中位数为 '+pct(ov.coverage.p50)+'。其中 '+fmt(ov.building_frames)+' 张图有至少 60 个建筑边界像素。'+(ov.edge3?'在这些图里，投影边界 3 像素内有影像边缘支持的比例中位数为 '+pct(ov.edge3.p50)+'。':'')+'画面长边至多 1500 像素。树影、地面纹理和遮挡都会影响该值，无法据此判断每栋楼是否准确。</p>';
  }
  v+=gridResult(s);
  if(f.query)v+=pic(f.query,'留出照片、场景模型、建筑轮廓')+'<figcaption>从左到右为核查原片缩图、同机位投影、红色建筑外轮廓叠图。按建模区可见面积选例，全部照片的定位成败均计入总表。</figcaption>';
  if(f.queryDetail)v+='<figure style="max-width:870px">'+pic(f.queryDetail,'留出投影建筑核查')+'<figcaption>留出照片里目标建筑的可见例。左为核查照，中为粗模，右为精修。</figcaption></figure>';
  v+=table(['与随片位置的差异','东西 · m','南北 · m','高程 · m','平面 · m','三维 · m'],[['未参与尺度拟合的相机',...axis(s.fit)],['隔离照片回定位',...axis(c.geotag_residual_m)]],'data');
  v+='<p class="note">每项依次为绝对误差中位数 / P90 / 最大值。参照为 '+esc(s.ref)+'。未能定位或没有有效位置数据的照片不进入偏差分位数。</p></section>';
 }
 $('#scene').innerHTML=v;
 bindChecks(s);bindTimeline(s);
 document.querySelectorAll('[data-layer]').forEach(b=>b.onclick=()=>showLayer(s,b.dataset.layer));
 document.querySelectorAll('.compare input').forEach(r=>r.oninput=()=>r.parentElement.style.setProperty('--fraction',r.value+'%'));
 showLayer(s,'scene');
 if(remember){try{history.replaceState(null,'','#'+s.code)}catch(e){};document.getElementById('sites').scrollIntoView({block:'start'})}
}
function gapControl(u){
 const test=u.controls;
 if(!test)return '';
 const rows=[];
 for(const group of test.runs){
  for(const [i,r] of group.records.entries()){
    const keys=r.models.filter(m=>m.tests).sort((a,b)=>b.common-a.common);
    const t=keys.length?keys[0]:null;
    rows.push([fmt(group.size)+' px', ['穷举 · 增量','位置辅助匹配 · 增量','同一匹配图 · 全局'][i],r.models.length,r.localized,r.diagnostic,t?.tests||'—',fmt(t?.centers?.p90,3),fmt(t?.angles?.p90,3)]);
  }
 }
 const c=test.comparison;
 let content='<h3>把失去联系的航片单独建图</h3>'+table(['特征长边','方法','局部模型数','局部解出','通过诊断','检查机位数','中心 P90 · m','角差 P90 · °'],rows);
 content+='<p>两次全局解算中有 '+fmt(c.joint)+' 张照片同时通过。'+(c.joint?'这些相机中心互差（中位 / P90 / 最大）为 '+stats(c.center,3)+' m，旋转差为 '+stats(c.angle,3)+'°。':'')+'</p>';
 content+='<p class="note">局部解出只说明求解器返回了位姿。一次可能得到多个不相连的模型。表中中心和转角检查取与主模型共享机位最多的一块。通过诊断还要核验每张有效点、画面分布和所在块的独立机位对齐。此处使用的是建图照，位置差不能当作实测误差。<a href="航带局部匹配.md">局部方法</a>　<a href="航带尺度对照.md">对照口径</a></p>';
 return content;
}

function missed(s){
 const u=s.missing;
 if(!u)return '';
 let out='<details><summary>检查 '+fmt(u.count)+' 张未注册的建模照片</summary><div class="half"><figure>'+pic(s.files.missed,'未注册建模照缩略图')+'<figcaption>仅展示未能加入主模型的建模照片。末尾若有空白，只为对齐排版。</figcaption></figure><div>';
 out+='<p>在这些照片中，'+fmt(u.linked)+' 张与主模型至少有一对图像达到 15 个几何内点。按主模型的特征再次做单张定位，有 '+fmt(u.direct)+' 张通过。';
 if(u.recovered!=null)out+='提高特征提取分辨率、对局部照片组合穷举后，'+fmt(u.recovered)+' 张获得有共同相机支持的补充位姿。';
 out+='这些诊断未回写主模型或增加初试注册数。</p>';
 if(u.zones){
  let n=u.zones,c=n.counts;
  out+='<p>在未注册照的估计视场中心周围各取 10 米半径。合并后网格范围内共有 '+fmt(n.union)+' 格，其中 '+fmt(c.obs)+' 格有地表观测，'+fmt(c.placeholder)+' 格只有浏览补面，'+fmt(c.water)+' 格为水面，'+fmt(n.union-c.active)+' 格没有表面。</p>';
 }
 out+='<p class="note">中心位置按云台朝向与起飞平面近似。林冠高度、相机位置误差和视角都会影响估计，详见 <a href="未注册照片核查.md">检查方法</a>。</p></div></div>'+gapControl(u)+'</details>';return out;
}
function elevation(s){
 const d=s.flights;if(!d||!d.alternative)return '';
 const a=d.alternative;
 let msg='<details'+(d.warning?' open':'')+'><summary>检查多次起飞的高度基准</summary>';
 if(d.span!=null)msg+='<p>'+esc(s.name)+'的建模照片按超过一分钟的时间间隔分为 '+d.blocks.length+' 段。在至少有四张双高度记录的分段中，绝对高度与相对高度之差的分段中位数相差最多 <strong>'+fmt(d.span,2)+' 米</strong>。这是航片元数据的基准差，不能直接解释成建筑错高。</p>';
 if(a.abs_alt?.held&&a.rel_alt?.held){
  msg+=table(['重算相似变换的高度参照','拟合候选数','检查位置数','三维位置差 · m','竖向绝对差 · m'],['rel_alt','abs_alt'].map(k=>[(k==='rel_alt'?'相对高度':'绝对高度')+(a.reference===k?'（当前）':''),a.train,a.test,stats(a[k].held.xyz,3),stats(a[k].held.z,3)]));
 }
 if(d.blocks.length>1){
  msg+=table(['时间段','建模照','两种高度之差 · m','检查位置数','竖向偏差中位 · m','三维位置差 · m'],d.blocks.map(b=>['第 '+b.index+' 段',b.n,fmt(b.offset?.p50,2),b.check,fmt(b.vertical_signed?.p50,3),stats(b.errors?.xyz,3)]));
 }
 msg+='<p class="note">按拍摄时间分组，分段数量不等于真实架次。两种参照使用相同的建模相机和拟合位置索引，仅替换高度列，三维和竖向绝对差依次为中位 / P90 / 最大值。逐段的竖向偏差保留正负号。对照不改动场景坐标，也没有用隔离的核查照重拟合。</p></details>';
 return msg;
}
function methods(s){
 const m=s.metrics;
 const rows=[['输入文件 / 重复文件',fmt(s.raw)+' / '+fmt(m.duplicates)],['相机分组 / 注册分量规模',fmt(m.cameras)+' / '+m.models.map(x=>fmt(x)).join(' + ')],['测试图对 / 至少 15 个几何内点',fmt(m.matching)+' / '+fmt(m.verified)],['未注册 / 未参与位置拟合',fmt(m.miss)+' / '+fmt(m.excluded)],['稀疏点 / 平均重投影差',fmt(m.points)+' / '+fmt(m.error,3)+' px'],['稠密深度 / 语义帧',fmt(m.depth_views)+' / '+fmt(m.semantic_views)],['去畸变后尺寸与张数',Object.entries(m.size).map(([size,n])=>JSON.parse(size).join(' × ')+'（'+fmt(n)+'）').join('，')],['深度有效像素比例',pct(m.valid_fraction)],['稠密匹配用时 · 小时',fmt(m.stereo_time/3600,2)]];
 return '<details><summary>查看相机、分辨率和建图用时</summary><div class="half"><div>'+table(['项目','当前场地'],rows)+'</div><div><p>根据照片的相机型号、焦距和像幅划分内参组。特征长边上限 1600 像素，稠密重建长边上限 1440 像素，语义按去畸变图及真实内参投影。建筑投影贴图回到有畸变的原图取色。</p><p class="note">图对为做过测试的照片组合，内点数用于检查相互匹配的证据。稠密匹配时间只统计显卡上的多视角立体计算，不含数据下载、排队、位姿、语义、装配与精修。本次展示的批次为 '+esc(m.batch)+'。</p></div></div></details>';
}
function axis(d){return ['x','y','z','xy','xyz'].map(k=>stats(d&&d[k],3))}
$('#sites').innerHTML=D.scenes.map((s,i)=>'<button data-site="'+i+'">'+esc(s.name)+'</button>').join('');
document.querySelectorAll('[data-site]').forEach(b=>b.onclick=()=>show(+b.dataset.site));
$('#overview').innerHTML=table(['数据集','原片','建模照 / 已注册','核查照 / 已定位','定位参照','相机内检三维 · m','核查三维 · m'],D.scenes.map(s=>[s.name,fmt(s.raw),fmt(s.model)+' / '+fmt(s.registered),fmt(s.check)+' / '+(s.poses?fmt(s.poses.located):'待核'),s.ref,stats(s.fit.xyz,3),s.poses&&s.poses.geotag_residual_m?stats(s.poses.geotag_residual_m.xyz,3):'—']),'data')+
'<p class="note">三维位置的每一格依次为中位 / P90 / 最大值。相机内检只留出位置，拍摄内容参与了建图。核查照在模型冻结前完全不参与建图。</p>'+
table(['场地','阶段','建筑','车辆','树木单元','浏览补面','水面格数','地表未判格数'],D.scenes.flatMap(s=>[s.base,s.health].map((t,j)=>[s.name,j===0?'初试':'修订',own(t.visible,'building'),own(t.visible,'vehicle'),own(t.visible,'tree'),pct(t.fill_share),fmt(t.water),fmt(t.unclassified_active)])));
$('#stress').innerHTML=table(['输入','已注册 / 总数','相机内参组','稀疏点','中心差中位 · m','中心差 P90 · m','转角中位 · °','随片位置内检中位 · m'],D.resolution.map(t=>[t.name,fmt(t.registered)+' / '+fmt(t.training),t.cameras.length,fmt(t.points),fmt(t.vs_native_m?.p50,3),fmt(t.vs_native_m?.p90,3),fmt(t.vs_native_angle_deg?.p50,3),fmt(t.check.xyz.p50,3)]),'data');
const variants=D.resolution.filter(t=>t.agreement);
if(variants.length){
 const row=(t,k)=>{
  const d=t.agreement[k],g=d.ground,o=d.objects;
  const pairs=x=>fmt(x.matched)+' / '+fmt(x.original)+' / '+fmt(x.variant);
  return [t.name,fmt(d.points/1e4,1),pct(g.iou),stats(g.abs_dh,3),pct(g.agreement),pairs(o.building),pct(o.building.footprint_iou?.p50),pairs(o.vehicle),pairs(o.tree)];
 };
 const renderRows=k=>table(['派生输入','融合点数 · 万','观测格交并比','共同格高差 · m','地类一致','建筑','楼体足迹交并比','车辆','树木单元'],variants.map(t=>row(t,k)),'data');
 $('#stable').innerHTML='<h3>分辨率变化会影响最终物体吗</h3>'+renderRows('lo02')+'<p class="note">建筑、车辆和树木均按“配对 / 原版总数 / 派生版总数”列出。共同观测格高差依次为绝对值中位 / P90 / 最大值。地类一致只比较两边均有类别的共同观测格。足迹交并比为已匹配建筑的中位数。原尺寸解仅作比较，三组均非外部盲测。</p><details><summary>展开坡地和水面修订前的对照</summary>'+renderRows('first')+'<p>判据及分母见 <a href="分辨率对照口径.md">分辨率对照口径</a>。</p></details>';
}
$('#mixnote').textContent=D.mixed;
$('#credits').innerHTML=D.scenes.map(s=>'<p><a href="'+esc(s.url)+'">'+esc(s.name)+'</a>　'+esc(s.credit)+'<br><code>发布版本 '+esc(s.revision.slice(0,12))+'　·　压缩包 SHA-256 '+esc(s.archive)+'</code></p>').join('');
show(Math.max(0,D.scenes.findIndex(s=>s.code===location.hash.slice(1))),false);
