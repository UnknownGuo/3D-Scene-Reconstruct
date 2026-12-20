from common import *
import shutil,html
dest=P/'releases/rc5-dev/reader/审查材料/RC5'
dest.mkdir(exist_ok=True,parents=True)
parts=[]
def emit(s):parts.append(s)
def table(headers,rows):
 def tr(row,kind):return '<tr>'+''.join('<'+kind+'>'+str(v)+'</'+kind+'>' for v in row)+'</tr>'
 emit('<div class="table"><table><thead>'+tr(headers,'th')+'</thead><tbody>'+''.join(tr(row,'td') for row in rows)+'</tbody></table></div>')
def title(n,a):emit(f'<h2 id="s{n}"><small>{n:02}</small>{a}</h2>')
def p(a):emit('<p>'+a+'</p>')
def num(x):return f'{x:,}'
def tri(a):
 q=a['p50_p90_max']
 return '缺测' if q is None else ' / '.join('%.3f'%v for v in q)
def copy(file,name):
 f=dest/name
 shutil.copyfile(file,f)
 return name
def pic(f,t):
 emit(f'<figure><a href="{f}"><img src="{f}" loading="lazy" alt="{t}"></a><figcaption>{t}</figcaption></figure>')
sites=list(zip(SITES,['水库','村庄农田','B 区']))
def read(s,f):return load(work(s)/(f+'.json'))
emit("""<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>三地粗模复核与整改实测 · RC5</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f4ef;color:#172f38;font:16px/1.78 system-ui,"PingFang SC",sans-serif}main{width:min(1180px,94%);margin:28px auto 65px}header{padding:38px 5%;background:#12383c;color:#fff;border-radius:12px}header p{max-width:57em}h1{font-size:clamp(27px,4.5vw,44px);line-height:1.24;margin:18px 0}header b,small{color:#88d4ba}nav{display:flex;flex-wrap:wrap;gap:14px;padding:14px 0}a{color:#075a63;text-underline-offset:4px}h2{font-size:25px;border-top:2px solid #2f645f;padding:20px 0 0;margin:38px 0 12px}h2 small{color:#457671;font:600 16px monospace;margin-right:15px}h3{font-size:20px;margin:22px 0 8px}p{max-width:68em;margin:12px 0}table{width:100%;border-collapse:collapse;background:white;text-align:left;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:9px 12px;vertical-align:top;border-bottom:1px solid #dde4de}th{background:#deebe6;color:#184b43;white-space:nowrap}td:first-child{white-space:nowrap;font-weight:600}.table{overflow-x:auto;margin:13px 0}figure{margin:16px 0;background:white;border-radius:9px;overflow:hidden}img{width:100%;display:block}figcaption,.note{color:#465e65;font-size:14px;padding:10px 14px}details{padding:12px 16px;background:#fff;border:1px solid #d4dfd9;border-radius:9px;margin:16px 0}summary{cursor:pointer;font-weight:650}code{overflow-wrap:anywhere;font:14px/1.55 ui-monospace,monospace}strong{color:#9c402b}.bar{display:flex;height:19px;border-radius:2px;overflow:hidden}.legend{display:flex;gap:15px;flex-wrap:wrap;font-size:14px}.section{margin:14px 0}svg{width:100%;display:block}footer{margin:26px auto}.hint{color:#d0e9e0;font-size:14px}@media(max-width:620px){main{width:92%}body{font-size:15px}header{padding:23px}h2{font-size:21px}td,th{min-width:84px;padding:7px}td:last-child{min-width:136px}details{padding:8px}figure{overflow:auto}figure.wide img{min-width:910px}nav{gap:10px}}
</style><main id="top"><header><b>三维重建　/　跨场景通用粗模　/　2026.12.19</b><h1>三地均未通过粗模验收</h1><p>复核推翻了 v4 的全部通过结论。RC5 完成了开发试验和 6 份失败预览的重开检查，当前卡在几何与语义的联合放行。正式复跑和新留出核查尚未启动。</p><div class="hint">仅供本地阅读，含建模航片。禁止上传本页及所附图像。备用 60 张及 A 区封存 140 张均未打开。</div></header>
<nav><a href="#s1">逐地判定</a><a href="#s2">原件复核</a><a href="#s3">几何</a><a href="#s4">语义</a><a href="#s5">地形水面</a><a href="#s6">装配与重开</a><a href="#s7">私有对照图</a><a href="#s8">外审逐条</a><a href="#s9">执行与后续</a></nav>""")
title(1,'原判、现有证据和重新验收')
p('原判表将五项全部记为通过。复核发现 v4 交付和复现存在明确失败，原判原文单独保留。下表判定当前能否据现有证据交付。诊断预览中可见的漏建仍需处理。没有独立照片或参照时保留证据缺口。')
table(['必查项','水库','村庄农田','B 区'],[
['① 纯照片全流程']+['<strong>未通过</strong><br>旧复跑止于语义，新版仅独立重跑至稀疏几何']*3,
['② 独立视角关键结构']+['待补证<br>坝顶、岸线及岛状斑块','待补证<br>主排村屋、池塘及通道','待补证<br>楼间路、树列及停车排'],
['③ 尺度和偏移']+['待补证<br>相对航高，独立容差未锁定']*3,
['④ 地形、水面和来源']+['<strong>未通过</strong><br>旧水层缺格，坝岸仍有空缺','<strong>未通过</strong><br>旧水位来源无效，池塘范围不稳','<strong>未通过</strong><br>旧占位缺失，疑似真水未解决'],
['⑤ 可编辑交付']+['<strong>未通过</strong><br>原件超限，预览缺建筑和车辆','<strong>未通过</strong><br>原件超限，预览缺车辆和多处建筑','<strong>未通过</strong><br>原件超限，部分轮地残差过大']])
p('正式精度另表沿用 P4A。三地核心区与外围均缺独立全对象清单，建筑、车辆、树冠的查全率、查准率、几何合格率及自动合格率均待补证。水岸、道路和地面缺独立真值。不能用已导出对象补齐分母。')
p('冻结分组保留建模 135 / 135 / 115、历史留出各 25、备用各 20。新候选仅按元数据各取得 5 个连续五张单元。历史接触记录、跨组近重复与关键方向的充分性仍需独立核准，可正式启封数均为 0。B 区为 220 × 220 米，保留 214 条共有路径排除、旧版改名比对记录及地理共视豁免。未为补证重新读取任何封存影像。')
title(2,'直接检查 v4 原件')
rows=[]
for s,label in sites:
 a=read(s,'v4_failures');b=read(s,'v4_mesh')
 rows.append([label,a['frames'],a['repeated_masks'],len(a['moved']),str(len(a['missing']))+' / '+str(len(a['flipped'])),str(a['nonfinite'])+' / '+str(a['windows']),a['lost_placeholder'],b['over_budget'],num(b['peak'])])
table(['场地','已注册','同类掩膜重叠帧','楼足迹偏移','缺地面 / 上下倒置','非有限回测窗','未导出水占位格','超限网格','最大单件面数'],rows)
p('逐件检查了三份原始 Blender 文件，未发现非有限顶点。三份场景自定义属性均为空。水库两项超限为实测水与推算水，农田为推算地形，B 区为推算地形和 B0 楼。v4 只移动 B0 的旧验证不能代表其他对象。旧导出要求四角同来源，三地分别跳过 1,684、18,641、15,433 个混合来源地形四边形。')
p('另见 B 区 V17 旧车体尺寸约 461.16 × 52.72 × 0.50 米。按水平旋转矩形相交面积大于 0.02 平方米且竖向相交筛查，农田和 B 区旧车辆分别有 10、243 对可疑交叠。此处为包围体筛查，和网格穿插或其他阈值的计数应区分。旧建筑高点与全点聚类复用编号，半米原点强制取整，缺地面支撑时写零，三类错误会叠加。')
rows=[]
for s,l in sites:
 a=read(s,'historical_comparison');rows.append([l,a['overlap'],' → '.join(map(str,a['total'])),a['count_different'],' → '.join(map(str,a['building'][:2])),a['building'][2]])
table(['v4 与旧复跑','共同照片','全类别框','框数不同的照片','建筑框','建筑框数不同的照片'],rows)
p('按原始图名映射对齐。旧复跑缺少完整的下游模型、来源和重开链条。农田两次均为 1,475 个建筑框，有 26 张照片的建筑框数却不同。上游几何也发生变化，不能将差异全部归给网络或显卡。')
title(3,'从原片独立重跑稀疏几何')
p('从建模原片重新提取特征、全匹配、稀疏重建、相似变换和交接文件校验。相机按名称稳定排序，每四台留一台不参与对齐。它们仍参与建模。表中均为绝对残差的 P50 / P90 / 最大值，单位米，Z 为相对航高。')
rows=[]
for s,l in sites:
 a=load(work(s,'rc5-sparse01')/'T05/metrics.json');rows.append([l,str(a['n'])+'/'+str(len(model(s))),len(a['held']),round(a['reproj'],3),round(a['time_s'],1)])
table(['场地','注册','不参与拟合','平均重投影 / px','T05 用时 / 秒'],rows)
table(['场地','X','Y','Z','水平','三维'],[[l]+[tri(load(work(s,'rc5-sparse01')/'T05/metrics.json')['XYZ'][k]) for k in ('x','y','z','xy','xyz')] for s,l in sites])
p('原 T12 将世界到相机的外参当作逆变换。对旧 360 台建模相机复算，改用 −Rᵀt 后，水平偏差超过 30 米的由 45、42、84 台降为三地均零。全数相机已有轨迹的 PnP 自检可解，去畸变相机、完整外参和残差保存在工作站。自检复用了建模轨迹，不能替代新留出。原核查只保存了部分中心信息，旧可信子集和精度数字停用。')
p('下表为旧几何的空间留组复查。东侧取 X 最大约 20% 的相机，北侧取 Y 最大约 20% 的相机，分别重新拟合。相机参考元数据的 RTK 标志记录为 50，不能据此确认绝对高程。水库东北部弱纹理仍需独立观测。')
table(['场地','东侧水平 P50 / P90 / 最大值','北侧 Z P50 / P90 / 最大值','旧轨迹 PnP 成功 / 建模总数'],[[l,tri(read(s,'geometry')['variants']['east']['err']['xy']),tri(read(s,'geometry')['variants']['north']['err']['z']),str(read(s,'pose_dev')['located'])+'/'+str(len(model(s)))] for s,l in sites])
p('双机仅比较 B 区 9 张相同输入，影像和稀疏文件逐件校验。两端 COLMAP 3.12.6，长边 800 像素，3 次迭代，几何一致性开启。Linux 3060 与 Windows 5090 分别融合 225,039 与 224,303 点。1 米格覆盖交并比 0.849，双向最近邻距离 P90 约 0.336 米。9 张共同有效深度差的逐帧 P90 中位为 0.356 米。该小样不能给出全量复现容差或提速结论。')
title(4,'建筑阈值与提示词分别对照')
p('同一建模池、裁片、类别映射和去重规则。横向只比较同词不同阈值，或同阈值不同用词。下表为检测框数，按固定与补充组分开。水库的 5 张未注册开发照仍列缺失。')
rows=[]
for s,l in sites:
 a=read(s,'experiments');sp=read(s,'split')
 for t,n,count in [('fixed','固定',len(sp['dev'])),('extra','补充',len(sp['extra'])),('all','合计',30)]:
  q=a[t];rows.append([l+' · '+n,count]+[q[k]['count'][0] for k in ('orig0.45','orig0.3','ext0.45','ext0.3')])
table(['样本','帧','原词 0.45','原词 0.30','扩展词 0.45','扩展词 0.30'],rows)
p('原词下调阈值已使农田从 28 增至 294 框。固定 0.45 时，扩展词使农田由 28 降至 23 框，B 区由 72 降至 32 框。两项效果方向随场地与阈值改变，不能用历史的捆绑改动认定重标定成立。')
rows=[]
for s,l in sites:
 a=read(s,'experiments')['all'];q=read(s,'trial/summary');m=read(s,'cap')
 rows.append([l,' / '.join(map(str,a['ext0.3']['count'])),a['noTree']['count'][2],a['tree30']['count'][2],sum(x['cap_removed'] for x in m),num(q['changed']),num(q['low_only_support'])])
table(['场地','七类框数','去掉 tree 后木本','木本降至 0.30','前五限制少用掩膜','深度门差异点','建筑仅有低分支持点'],rows)
p('七类顺序为建筑、硬地、木本、草本、裸土、水、车。低分支持指建筑胜出且没有 ≥0.45 支持的点，不能直接当成误删地面。每张照片对同一点同类只投一票，至少两张照片且无并列才给标签。剔除无效深度后，对比 ±3 米与 ±0.6 米，较窄者仅为开发假设。B0 改为全类别归一化后再合并，水和车的增益分开记录，尚无可靠证据支持正式融合。')
p('初次缩略图记录的整帧有无目标在局部放大后发现误判，保留原表并撤出验收。按固定序列等距抽框，黄框内以目标类别主体可见为粗筛，局部屋面不证明单栋正确。下表按命中 / 明显错误 / 不可判计数，样本有同景重复，不能外推正式 Precision 或召回率。')
table(['场地','低分建筑','高分建筑','水','木本'],[['水库','2 / 4 / 1','4 / 0 / 1','7 / 0 / 0','3 / 2 / 2'],['村庄农田','6 / 0 / 1','6 / 0 / 1','7 / 0 / 0','7 / 0 / 0'],['B 区','3 / 1 / 3','5 / 0 / 2','4 / 0 / 0','7 / 0 / 0']])
for s,l in sites:
 emit('<details><summary>'+l+' · 逐框复核图</summary>')
 pic(copy(work(s)/'spot.jpg',s+'-spot.jpg'),'从上到下依次为低分建筑、高分建筑、水、木本。黑色空栏表示可抽框不足。水库 0、2、3、6 为可见反例。')
 emit('</details>')

title(5,'地形、水面与空缺')
p('以下数字取 30 帧新推理的开发预览。每格 0.5 × 0.5 米，右上边界不重复取格。地形来源 0 包含水面占用位置，图中进一步拆为水和未知。米制坐标向下取格，界外点舍弃。')
palette=['#22695b','#b79352','#8eac5a','#c9618e','#378ab5','#d0d6d6']
emit('<div class="legend">'+''.join(f'<span><b style="color:{c}">■</b> {a}</span>' for a,c in zip(['地形观测候选','地形推算','植被表面','地形占位','候选水面','未知'],palette))+'</div>')
rows=[]
for s,l in sites:
 tc=read(s,'trial/terrain')['source_counts'];wc=read(s,'trial/surface')['water'];wat=sum(wc[1:]);v=[*tc[1:],wat,tc[0]-wat]
 rows.append([l]+[num(i) for i in v])
 emit('<div class="section">'+l+'<div class="bar">'+''.join(f'<div style="background:{col};width:{k/sum(v)*100}%"></div>' for k,col in zip(v,palette))+'</div></div>')
table(['场地','观测候选','推算','植被','占位','候选水面','未知'],rows)
p('旧 T09 采用排除法，未标注点有资格进入地形。新诊断只选有地面证据的点，植被表面单列。结果出现大范围空缺，现有锚点不足以支撑粗模。水陆分离先重建低平面连通域，再按格从相机投影。单格至少两帧、支持不少于可见帧的一半，近前遮挡与实体冲突另记。30% 只用于开发对照。')
table(['场地','旧掩膜全帧诊断','新掩膜 30 帧诊断','复核结论'],[
['水库','58,202 格','51,746 格','约 50.4 万个主低平面候选点，水平两轴斜率约 +0.128、−0.093 米 / 百米。去趋势前后 MAD 约 0.157、0.151 米。仍有岸线与水面空洞。'],
['村庄农田','0 格','4,942 格','旧版主平面约 −7.50 米未通过覆盖门槛。另寻局部水位候选约 −9.26、−9.54、−8.79 米，不能当作独立实测水位。旧 568 个零票观测水格均退出。'],
['B 区','0 格','0 格','3 个低平面域均未获足够支持。旧 917 个占位格未沿用，两帧水掩膜在 5 个假设高程下共同覆盖 92–296 格，存在漏水风险。']])
p('上述两列同时改变了照片数量和掩膜，禁止按单变量解读。局部水位仍由平面边缘推断，独立岸线和真实地物高度尚未核实。B 区投影敏感性只检查候选位置，未作真水定性。水库东北角、农田池塘和 B 区阴影都不能放行。')
p('遮挡回测按 4.5、9.5、19.5 米各 30 窗做固定位置诊断。先屏蔽窗内观测、窗内水标签，再重算滤波与趋势，另算边界中位数。用人为替换窗内高程测试预测不变。参考与预测覆盖均要求至少 80%，独立保留窗仍未建立。')
table(['场地','原始窗口 / 非有限','旧掩膜诊断合格覆盖窗','新掩膜诊断合格覆盖窗','地形结论'],[[l,str(read(s,'v4_failures')['windows'])+' / '+str(read(s,'v4_failures')['nonfinite'])]+[str(sum(row['eligible'] for row in read(s,t+'/windows')))+' / 90' for t in ('legacy_masks','trial')]+['参考不足，分组性能待证'] for s,l in sites])
p('原始窗口仍为 72、72、50，旧程序会保留完整图的推算值与断边。新程序保留缺预测和缺参照，且不把窗口级覆盖当作误差合格。旧掩膜诊断中由单侧近邻改为补充环向支撑，可判窗只由 0 增至 2。停止继续调阈值。地形参考仍是模型自估，未做到从独立原始观测重建所有派生层。')
for s,l in sites:
 emit('<details><summary>'+l+' · 十条开发横断面</summary>')
 p('灰线为每格点高 P90，绿色为地形候选，紫色为占位，浅蓝为水面候选范围。横轴为样块自西向东，纵轴为相对高程。断线为空缺。固定等距断面不代替对树列、坝后与道路的定点核查。')
 for q in read(s,'trial/profiles'):
  a=q['surface'];b=q['ground'];lo=min([k for k in a+b if k!=None]+[0]);hi=max([k for k in a+b if k!=None]+[1]);dx=900/len(a)
  emit(f'<svg viewBox="0 0 1000 98"><text x="0" y="18" font-size="13">#{q["index"]+1}　{hi:.1f} m</text><text x="0" y="86" font-size="13">{lo:.1f} m</text>')
  for i,n in enumerate(q['water']):
   if n:emit(f'<rect x="{90+i*dx:.2f}" y="7" width="{dx+.1:.2f}" height="78" fill="#d5eefa"/>')
  for data,col,sel in [(a,'#9ba6a9',[1]*len(a)),(b,'#0f705b',[i in (1,2) for i in q['src']]),(b,'#c55a9d',[i==4 for i in q['src']])]:
   path='';live=False
   for i,z in enumerate(data):
    if z is None or not sel[i]:live=False;continue
    path+=('L' if live else 'M')+f'{90+i*dx:.1f} {85-78*(z-lo)/(hi-lo):.1f}';live=True
   emit(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="1.6"/>')
  emit('</svg>')
 emit('</details>')
title(6,'试装与实际 Blender 文件复测')
p('两组都使用核验过的旧建模几何。甲组使用全部注册帧的旧掩膜与修复后的辅助图。乙组只使用每地 30 帧新掩膜和对应辅助图。相同检测对象经拆分、粘连或漏检会改变数量。以下均为失败预览，数量没有查全率含义。')
rows=[]
for s,l in sites:
 for k,key in enumerate(('legacy_masks','trial')):
  a=read(s,key+'/objects');b=read(s,key+'/reopen');c=a['summary']
  rows.append([l+' · '+'甲乙'[k],' / '.join(str(c.get(j,0)) for j in ['building','vehicle','tree']),len(a['rejected']),str(b['traced'])+' / '+str(b['objects']),num(b['faces'])+' / '+num(b['max_faces']),round(b['bytes']/1e6,2),round(b['seconds_open'],2),round(b['peakKiB']/1024)])
table(['场地','建筑 / 车 / 树群','未采纳簇','索引可达网格','总面 / 最大单件','MB','重开秒','峰值 MiB'],rows)
p('Blender 5.2.2 后台打开原件，按已有类别移动一个对象，另存副本，重开并核对位移、父子联动、其他对象、面数、顶点及面索引摘要和图层状态。6 份程序检查无剩余报错。甲组 B 区还覆盖重复使用的轿车与 SUV 网格。初版角点取样出现空均值，已修正并增加非有限检查。首次重开核查遇到隐藏对象矩阵未刷新，已先核对开关再恢复可见性，尺寸改用不含平移的几何计算。')
p('能解析文件内的证据索引，只说明程序追溯检查通过。水占位集合为空，独立开关的实际效果未证。属性保存局部米制原点、反向平移、轴向和相对航高说明，B 区到地理坐标的完整变换仍缺。应用级模板匹配、单栋可编辑性、树下净空、真实接地和完整水陆拓扑均未验收。')
p('B 区甲组 6 辆车共 24 个轮位，绝对残差 P50 / P90 / 最大值为 0.044 / 0.121 / 0.238 米。乙组 3 辆车共 12 个轮位，对应 0.044 / 0.157 / 0.180 米。两组均有 2 个轮位超过 0.15 米。乙组 V3 同时出现正负残差。数值取自模型内部支撑。水库和农田无可靠匹配，未输出车辆。树冠等效体过大，乙组水库单个候选横跨约 71.5 米，未证实可作为单一树群。')
title(7,'同视角私有证据')
p('每幅从左到右依次是建模照片去畸变图、冻结矩形内的稠密点云、打开占位的粗模、关闭占位的粗模。照片显示全幅，模型只覆盖样块，画面外缘的深色不一定是漏建。深色也表示无点或无模型。蓝色为水，橙色为建筑，红色为车，深绿为树，黄绿为植被，棕色为地形，粉色为占位。')
p('粗模图由重开后读出的网格，经相同内外参和深度缓冲投影。点击原图可放大。以下 23 个不同机位各有两组对照，来自建模侧，未使用正式留出或备用照片。')
for s,l in sites:
 emit('<h3>'+l+'</h3>')
 p({'reservoir':'检查混凝土岸坡、坝顶、亮斑及岛状区域。水面存在空缺，局部岸侧地物过度延伸。','village_farm':'重点看村屋排布与池塘。可见多处屋顶无对应体量，候选树冠范围过大。','b_block':'重点看道路、长楼和树列。11 号机位能看到水面，试装未生成对应水面。'}[s])
 for key,name in [('trial','乙组 · 30 帧新推理'),('legacy_masks','甲组 · 全帧旧掩膜')]:
  views=read(s,key+'/views')
  for i,row in enumerate(views):
   if i==1:emit(f'<details><summary>其余 {len(views)-1} 个视角 · {name}</summary>')
   file=copy(work(s)/key/row['file'],s+'-'+key+'-'+row['file'])
   emit(f'<figure class="wide"><a href="{file}"><img loading="lazy" alt="{l}同视角" src="{file}"></a><figcaption>{name}　开发机位 {row["id"]:02}　照片　·　点云　·　粗模　·　关闭占位</figcaption></figure>')
  emit('</details>')
title(8,'对外审 12 条意见的逐条核查')
table(['条目','核查结果','处置'],[
['1　语义混改','成立。原提示词、阈值与实现缺陷相互混杂。','已跑四组配对，低分假框仍在。缺框级独立标注与真实误删地面统计。'],
['2　树类归零','摘要反映早期状态。无独立清单不能从输出数推导召回率。','新试验有非空树群，冠层过大和污染地形仍需处理。'],
['3　水面门槛','成立。旧候选按外框统计，像素次数可重复，拒绝水位仍可能被沿用。','重算实际连通域及逐照片票数。B 区真水待核，两地岸线未放行。'],
['4　冻结复跑','成立。旧复跑没有完成下游全链。','保留为开发稳定性记录。未把新 T05 重跑冒充 T13。'],
['5　地形推算','需按版本复算。旧回测存在泄漏和非有限量。','原分母与失败窗保留。固定窗口覆盖不足，不作合格推断。'],
['6　对象与接地','早期 B 区视觉缺口已有旧图，但顶视不足。','本次补同视角，发现支撑、模板和连通体量不合格。'],
['7　尺度','原核查已运行过，但相机中心错误使可信子集失效。','重做建模侧残差。无独立地控，不承诺绝对精度。'],
['8　遮挡与异构','旧判无效深度放行，未标点可入地形。','补双机小样、不同深度门和独立照片计票，未完成三地全链等价性证明。'],
['9　场景持久化','旧三份场景无坐标自定义属性，且均有单件超限。','试装分块，原点与证据索引可查。正式坐标还原与水陆穿插仍待验。'],
['10　屋面外观','可延期。','位置错移、身份混并和缺地面导致的倒置必须先处理。'],
['11　单木和小车','部分可延期。','细节可延期，整类缺失、过大树冠和已发现的接地异常仍是问题。'],
['12　弱纹理补注册','可有条件延期。','保留 110 与 111 两次结果。东北角岸带连续性仍须独立复核。']])
title(9,'执行边界、成本与恢复点')
p('Linux 工程根目录为 <code>reconstruction/pipeline/</code>。新代码放在 <code>src/rc5/</code>，各场地在 <code>runs/&lt;site&gt;/rc5-dev/</code> 下保留 <code>trial/UNACCEPTED.blend</code> 和 <code>legacy_masks/UNACCEPTED.blend</code>，编辑副本另存。稀疏重跑在 <code>rc5-sparse01/T05/</code>。v4 备份清单 4,279 项校验无变化。')
p('90 张开发推理累计约 1,052 秒，含多组对照与并发资源竞争。新稀疏重建三地合计约 722 秒。模型修改为零件手工补模、零次手工替换模板。人工判图用时未独立计时，GPU 全程峰值和跨机全链耗时尚未测得。15 项回归测试通过。执行过真实拒收检查，正式组打开数为零。')
table(['阶段','状态','实际完成与剩余工作'],[
['1　保护与检查','部分完成','新批次、来源摘要、旧失败样本、建模输入检查和故障回归已做。候选照片接触证明、独立对象清单与保留窗仍缺。'],
['2　几何与语义','未通过','先用建模材料独立登记主楼、池塘、坝岸、车位排和树列，在同一组照片上验证低分掩膜和真实地面。复核 B 区两处水面视线及样块边界。'],
['3　地形水面','开发诊断','第一方案漏塘，局部水位方案对视角敏感。停止调低门槛。需要独立岸段、空间分层地面参照及真实空洞匹配的保留窗。'],
['4　装配与导出','开发诊断','已输出 6 份预览。保留被拒对象、模板和高差异常。先解决屋面跨栋、整类车辆缺失和树群过大，再检查全部对象与遮挡。'],
['5　冻结复验','阻断','入口可核对开发产物、重跑稀疏和拒绝不合格批次。生产全链自动恢复、同版双机复跑、正式容差与独立核查尚未完成。不得启动 T14。']])
p('各阶段均做了自查。未取得可用并获准的指定外审通道，本轮未外送任何原始数据。网站只生成脱敏候选，未发布。三地须重新满足共同开发条件，再冻结同一版本、比对全链并按场地核准独立核查。即使新照片不足，备用组仍封存。')
emit('<footer><a href="#top">回到顶部</a>　·　<a href="../../00_三维重建报告.html">本地报告首页</a>　·　<a href="../../研发进度树.html#node=C7">离线图谱</a>　·　<a href="../20261219_T12五项必查终判.md">原判归档</a></footer></main></html>')
(dest/'index.html').write_text('\n'.join(parts).replace('模型修改为零件手工补模、零次手工替换模板。','未手工补模或替换模板。'))
print('RC5 report',len(list(dest.glob('*.jpg'))),'private figures')
