from core import *
import sys,hashlib,base64,html,os
from dossier6 import table,update
from collections import Counter
old=Path('book5/final6/index.html');cut='<script id="packet" type="application/json">';prefix,body=old.read_text().split(cut);packet,tail=body.split('</script>',1);source=json.loads(packet);gates=Path('control7');modes=('split','joined');seeds=(42,73)

def evaluate(s):
 rd=gates/s;mf=rd/'cold.json';rec=load(mf);raw=Path('assembled_d5',s);cert=load(Path('cert5',s+'.json'));req(rec['producer']==sha('review/control7.py')and rec['adapter']==sha('src/rf.py')and rec['version']=='2.2.0'and rec['threads']==1 and rec['freq']==[3500000000]*2 and rec['seeds']==list(seeds) and rec['n']==262144,'wrong solver');req(rec['native']==cert['hashes']['rt/scene.xml']and rec['map']==cert['hashes']['rt/topology/split_membership.npz'] and rec['plan']==sha(raw/'eaves/plan.json') and rec['bridge']==source['x6']['serial'][s]['binding'] and rec['script']==sha(P/'src/rtlinks.py'),'changed binding');a=load(raw/'eaves/plan.json');names=[v['name']for v in a['edges']if 'probe'in v];done=sorted(rd.glob('done*.json'));n=load(rd/'done0.json')['shards'];req(len(done)==n and set(load(p)['slot']for p in done)==set(range(n)),'unfinished '+s);iv={}
 for p in done:
  z=load(p);req(set(z['inventory'])==set(names[z['slot']::n])and z['binding']==sha(mf)and z['shards']==n,'partial shard');iv.update(z['inventory'])
 req(set(iv)==set(names)=={p.stem for p in rd.glob('B*.json')},'selection');hash0=hashlib.sha256();allrows=[]
 for name in names:
  p=rd/(name+'.json');req(sha(p)==iv[name],'stale '+name);hash0.update((name+':'+iv[name]+'\n').encode());val=load(p);req(val['binding']==sha(mf),'unbound');report={'site':s,'name':name};p0=Path('serial6/a',s,p.name);req(val['serial']==sha(p0)==sha(Path('serial6/b',s,p.name)),'frozen input');st=load(p0);req(st['probe']==val['probe'],'probe')
  for seed in seeds:
   k=str(seed);v=val['trials'][k];ref=v['parent'];req(v['joined']==st['points']['on'+k] and all(t['free_edges']and t['seed']==seed and t['samples']==262144 for t in v.values()),'different toggles');report[k]=dict(parent=ref['pass_physics'],parent_off=st['points']['parent'+k]['pass_physics']);
   for kind in modes:
    w=v[kind];before,after=ref['pass_physics'],w['pass_physics'];both=before and after;gain=delay=None
    if both:gain=w['best']['gain_db']-ref['best']['gain_db'];delay=w['best']['delay_ns']-ref['best']['delay_ns']
    report[k][kind]=dict(on=after,paired=both,lost=before and not after,new=after and not before,gain=gain,delay=delay)
  allrows.append(report)
 meta=dict(site=s,receipt=sha(mf),digest=hash0.hexdigest(),n=len(allrows));meta.update({str(k):stat(allrows,k) for k in seeds});return meta,allrows

def stat(rows,seed):
 sub=[x[str(seed)]for x in rows];res={'seed':seed,'n':len(rows),'switch_lost':sum(x['parent_off']and not x['parent']for x in sub),'switch_gained':sum(not x['parent_off']and x['parent']for x in sub)}
 for mode in modes:
  t=[v[mode]for v in sub];d=dict(parent=sum(x['parent']for x in sub),active=sum(v['on']for v in t),shared=sum(v['paired']for v in t),lost=sum(v['lost']for v in t),new=sum(v['new']for v in t));req(d['parent']==d['shared']+d['lost']and d['active']==d['shared']+d['new'],'lost/gained')
  for key in ['gain','delay']:
   q=[x[key]for x in t if x['paired']];d[key]=[min(q),max(q)]if q else None
  res[mode]=d
 return res

def analyze():
 dispatch=Path.home()/'logs';codes={p.name:p.read_text().strip()for p in dispatch.glob('s2r2_ctl7*.rc')};req(len(codes)==15 and set(codes.values())=={'0'},str(codes));out=dict(builder=sha(__file__),source=sha(old),controller=sha('review/control7.py'),sites={},events=[],views={},water=[],rc=codes)
 for s in sites:
  m,t=evaluate(s);out['sites'][s]=m;out['events']+=t;qa=Path('water/out',s,'audit.json');w=load(qa);r=w['rescanned_previous'];req(w['site']==s and all(t['water_verified']and t['dz_after_m']==0 for t in r),'revisit');zones=w['patches'];out['water'].append(dict(site=s,digest=sha(qa),water=w['water_cells'],views=w.get('cells_three_views'),depth=w.get('cells_depth_corroborated'),rescanned=len(r),repaired_cells=sum(len(u['cells'])for u in r),pending=w['high_islands_pending'],floating=w.get('spectral_candidates',{}).get('floating_vegetation'),shoal=w.get('spectral_candidates',{}).get('shoal'),color=len(zones),area=sum(v['area_m2']for v in zones),points=sum(v['cells']for v in zones)))
 req(len(out['events'])==939,'roster');out['tests']=[stat(out['events'],seed)for seed in seeds];
 for k in ['shore','riser','car']:
  d=Path('audit/visible7all');u=(d/(k+'.json'));a=load(u);v=load(d/(k+'-overlay.json'));req(v['input']==sha(u)and v['visible']==sha(d/(k+'-overlay.png'))and v['code']==sha('review/overlay7.py')and a['code']==sha('review/visible7all.py')and a['image']==next(q for q in source['cards']if q['id']==k)['sha']['after'] and a['blend']==next(q['hash']for q in source['scenes']if q['id']==a['site']),'overlay drift');out['views'][k]=dict(**a,overlay=v['visible'],disagreements=v['changes'])
 req(sum(x['different_hits']for x in out['views'].values())==1,'new first hit discrepancy');return out

def switch_panel(q):
    rows=[];e=q['events'];idx={(v['id'],row['name']):row for v in source['scenes']for row in v['rows']};req(len(idx)==len(e)and set(idx)=={(x['site'],x['name'])for x in e},'old selection')
    lost=[{(x['site'],x['name'])for x in e if x[k]['split']['lost']}for k in ['42','73']];old_missing={p for p,v in idx.items()if v['welded'] and not v['on']};changed=[(x['site'],x['name']) for x in e if idx[x['site'],x['name']]['on']!=x['42']['split']['on']];req(not(lost[0]^old_missing)and changed==[('village_farm','B054_1008_1066')],'old question changed');req(all(not x['switch_lost']and not x['switch_gained'] for x in q['tests']),'toggle effect');q['unions']={'either':len(lost[0]|lost[1]),'both':len(lost[0]&lost[1]),'changed':changed}
    for t in q['tests']:
        for mode,name in [('split','原生分体'),('joined','焊接按面')]:
            v=t[mode];vals=[u[str(t['seed'])][mode]['gain']for u in e if u[str(t['seed'])][mode]['paired']];req(len(vals)==v['shared'],'gain mismatch');v['median']=float(np.median(vals));rows.append([str(t['seed'])+' · '+name,v['parent'],v['active'],v['shared'],v['lost'],v['new'],f'{v["median"]:+.4f}',f'{v["gain"][0]:+.3f} 至 {v["gain"][1]:+.3f}',f'{max(map(abs,v["delay"])):.8f}'])
    nums=table('种子 · 方案|参照|方案命中|共同|丢失|独有|中位 ΔdB|共同 ΔdB 范围|最大绝对 Δns',rows,'sameFlagSummary')
    detail=table('场景|可布站|42 参照|42 分体丢失|73 参照|73 分体丢失',[[s,v['n'],v['42']['split']['parent'],v['42']['split']['lost'],v['73']['split']['parent'],v['73']['split']['lost']]for s,v in q['sites'].items()],'zeroCases7')
    oc=table('场景 / 边号|焊接参照|分体结果|分体 ΔdB|分体 Δns|按面结果|按面 ΔdB|按面 Δns',[],'controlRows');count=q['unions']
    blocks=[];q['examples']=[]
    for mode,label in [('split','原生分体'),('joined','焊接按面')]:
        worst=min((row for row in e if row['42'][mode]['paired']),key=lambda row:row['42'][mode]['gain']);v=load(gates/worst['site']/(worst['name']+'.json'))['trials']['42'];a,b=v['parent']['best'],v[mode]['best'];req(b['gain_db']-a['gain_db']==worst['42'][mode]['gain'],'example not paired');q['examples'].append(dict(site=worst['site'],name=worst['name'],mode=mode,ref=a['gain_db'],candidate=b['gain_db']));edge=worst['name'];blocks.append(f'{label}的最大负偏差在 <button class="jump7" type="button" data-edge7="{edge}">{worst["site"]} / {edge}</button>，由 {a["gain_db"]:.3f} 变为 {b["gain_db"]:.3f} dB。')
    return f"""<div id="sameFlag"><h3>同开关补测：原生分体仍有 {count['both']} 个站位两次都丢</h3><p>将焊接参照也改成开启自由边绕射。三种方案均设 <code>diffraction=True</code>、<code>edge_diffraction=True</code>，每次 262,144 个样本，单次交互，固定收发点、垂直极化、同一批 939 个站位。两种子分开统计。焊接参照开关前后的目标命中集合相同，不代表全部路径或增益相同。</p>{nums}
    <p>分体至少一次丢失 <b>{count['either']}</b> 个不同站位；两次均丢 {count['both']} 个。种子 42 的丢失名单与冻结 D5 完全相同。分体总命中从原记录的 372 变为 371，唯一变化是村庄 <button class="jump7" type="button" data-edge7="B054_1008_1066">B054_1008_1066</button> 不再单独命中；两次都没有焊接参照命中。不能把原记录改成 371。</p>
    <p class="note warn"><b>位置命中而功率极弱的反例。</b> 对种子 42 的共同命中逐条检查：{''.join(blocks)}增益差和时延差均按方案减参照计算，只统计各自共同命中的边。未用自定的功率阈值把低值剔除。</p>
    <details id="examine7"><summary>按种子查全部站位，或只看原生分体丢失</summary><div class="tools"><label>种子 <select id="seed7"><option>42</option><option>73</option></select></label><input type="search" id="station7" aria-label="查同开关场景或边号" placeholder="如 industrial 或 B045_3550_3535"><label><input type="checkbox" id="diff7">仅分体丢失</label><output id="ctrlCount7" aria-live="polite"></output></div>{oc}<p>“丢失”指参照命中而该方案未命中；“独有”反之。没有共同命中时不求差。原始站位按场景和边号共同标识。</p>{detail}<p>两景没有可布站的此类父体檐口，不代表其全部屋顶通过。采光顶独立框边、凹折和其他非枚举边不在本试验范围。</p></details>
    <p>本组用同一焊接几何的按面系数求解，并不等价于直接打开 XML。按面回执来自单线程的两次独立复算，不是第三次新求解。原生分体和焊接参照另算，不能把按面结果记成原生修复。</p></div>"""

def first_panel(q):
    entries=[];tab=[];names={'shore':'水库内岸','riser':'岸边断差','car':'车前草地'}
    tips={'shore':'外侧水线较圆，但岛内灰绿切线和折齿仍在。橙色标记沿断差密集出现。','riser':'白线表示两像素的首交面没有共享一条边，不能仅凭白线判为缺口。','car':'车旁部分边界穿过保护区，仍有折角。车身遮挡段不作地表连续性证据。'}
    for k,label in names.items():
        a=q['views'][k];c=a['reasons'];req(sum(c.values())==a['visible_breaks']and a['n']==a['terrain']+a['miss']+a['object'],'visible partition');values=[c.get(t,0)+c.get('near_'+t,0)for t in ['riser','wet']];protect=c.get('locked',0)+c.get('near_lock',0);v=[values[0],protect,values[1]+c.get('near_water',0),c.get('free',0),c.get('occlusion',0)];req(sum(v)==a['visible_breaks'],'legend');tab.append([label,f'{a["terrain"]:,}',f'{a["visible_breaks"]:,}']+[f'{n:,}'for n in v]);data=base64.b64encode(Path('audit/visible7all',k+'-overlay.png').read_bytes()).decode('ascii');entries.append(f'<details><summary>{label} · {a["visible_breaks"]:,} 次材质过渡 · 查看两张大图</summary><p>{tips[k]} <a href="#view={k}">回到同机位原片和两轮模型</a></p><figure><figcaption>上图 · 本轮 D5 渲染，未加标记</figcaption><img src="views/after/{k}.png" width="1280" height="800" alt="{label}，无标记"></figure><figure><figcaption>下图 · 材质过渡位置（线宽仅为辨认）</figcaption><img src="data:image/png;base64,{data}" width="1280" height="800" alt="{label}首交面材质过渡归类"></figure></details>')
    m=table('机位|地形像素|材质过渡|断差及邻接|保护及邻接|涉水及邻接|自由干地|不共边',tab,'firstTable7');keys=''.join(f'<span style="--mark:{col}">{text}</span>'for col,text in [('#ff9209','断差或邻接'),('#fc43ad','保护或邻接'),('#00c8ff','涉水或邻接'),('#9eff35','自由干地'),('#ffffff','不共边')]);err=q['views']['shore']['disagreements'][0];req(err['shared_edge']and err['equal_semantics']and err['material']==[6,6]and err['brute']in(err['local'],err['full']),'visibility mismatch');req(load('assembled_d5/reservoir/rt/manifest.json')['material_names'][6]=='water','material identity')
    return f"""<div id="firstFace7"><h3>从实际模型核对：哪些折线就在画面里？</h3><p>逐张读回 D5，按相机穿过每个像素中心的射线，记录最先遇到的网格面（首交面）。只对横向或纵向相邻、均先命中地形且材质不同的像素计一次过渡。三图合计 3,072,000 个像素，不是独立地面测点。按不透明网格求交，不模拟反射、折射和抗锯齿。</p>{m}
    <div class="key7"><b>叠图图例</b>{keys}</div>{''.join(entries)}<p>先把不共边项分出，再依次判断涉水、断差、保护和邻接区域，余项记入自由干地。白线可能来自遮挡或跨过微小面。表内数目不是长度和缺陷率，同材质的尖刺也可能没有标线。</p>
    <p class="note warn"><b>首交面编号一致性未过。</b> 全量与视锥裁剪两次网格求交使用相同算法。水库图像素 {tuple(err['px'])} 的面号分别为 {err['full']} 与 {err['local']}，双精度遍历地形命中 {err['brute']}。两面共边，都是同来源水面。三张图的横纵材质过渡数组均相同；这不等于地形连续性通过。</p></div>"""

def chain(q):
    from bind7 import bind
    b=bind(source);q['chain7']=b;comp=[];masks=0;moves=0
    for s in sites:
        d=Path('assembled_d5',s);p=Path('audit/switch5',s+'.json');a=load(p);md=load(d/'rt/manifest.json');cold=load(d/'cold.json');row=next(t for t in source['scenes']if t['id']==s);v=b['proof'][s];req(a['hash']==cold['sha']==row['hash'] and a['radio']==sha(d/'rt/manifest.json') and a['code']==sha('review/switch5.py') and a['can_restore'] and not a['errors'],'switch stale '+s);req(sorted(md['entities'])==a['ids'] and len(a['ids'])==row['mask_n']and set(a['tests'])==set(md['source_labels'])and all(t['tested']==row['mask_n'] for t in a['tests'].values()),'switch coverage '+s);wet=load(d/'rf.json')['water'];req((wet is None)==(not next(o['water']for o in q['water']if o['site']==s)) and (wet is None or wet['status']=='pass'),'water '+s);v.update(switch=sha(p),tested=len(a['ids']),edits=len(cold['edit_samples']),water='pass'if wet else None);masks+=v['tested'];moves+=v['edits'];comp.append([s,v['tested'],v['edits'],f'{v["world_difference_m"]*1000:.6f}', '是' if v['absolute_equal']else '否','相同' if cold['copy_digest']==cold['first_digest'] else '不同',v['nfiles']])
    req(masks==8367 and len({c['site'] for c in source['cards']})==7,'omitted scene');b['context'].update(masks=masks,moves=moves,nonzero=sum(not item['absolute_equal'] for item in b['proof'].values()),max_mm=max(v['world_difference_m']for v in b['proof'].values())*1000)
    details=table('场景|来源开关 ID|移位样本|最大分量差 mm|跨端严格零差|副本几何摘要|冻结文件',comp,'chain7scenes')
    return f"""<details id="binding7"><summary>如何切换来源，复核模型与图像是否相符</summary><p>建议另存副本。打开 Blender 的第三个视图层，在几何节点组 <code>R2 · 来源分层开关</code> 内切换 <code>hide_observed</code> 或 <code>hide_inferred</code>，恢复时取消勾选。无需开启自动执行脚本。开关逐对象核查过滤后的面数与来源分布，移动、保存、重新打开只抽测各类代表。</p>{details}
    <p>共 {moves} 个编辑样本。重开副本后的位置符合预期，几何、面材和标签摘要相同。另一项比对是未改件在 Blender 世界坐标与 RT 网格之间的逐坐标差，{b['context']['nonzero']} 景并非严格为零，最大 {b['context']['max_mm']:.6f} mm。保留零差检查失败；既有读回线为 0.8 mm。两项都不是实景测量精度。</p><p>“冻结文件”是每景绑定核验的关键文件数。25 个机位的首轮、本轮图都与对应模型、射线清单、裁图与相机记录相符。下方逐景模型有完整 SHA-256，近景查看器能查单帧凭据。</p></details>"""

def waters(q):
    w=q['water'];res=next(v for v in w if v['site']=='reservoir');req(sum(v['color']for v in w)==4 and res['points']==180 and res['shoal']==253 and res['floating']==2,'water evidence');req(all(t['inferred'] and t['rt_omit']and t['kind']=='shoal'and t['material']=='soil_wet' for t in load('water/out/reservoir/audit.json')['patches']),'water track')
    data=table('场景|水格|至少三视|深度支持|旧登记处 / 格|漂浮植被候选格|浅滩候选格|入模色区',[[v['site'],v['water'],v['views'] if v['views']is not None else '—',v['depth']if v['depth']is not None else '—',str(v['rescanned'])+' / '+str(v['repaired_cells']),v['floating']if v['floating']is not None else '—',v['shoal']if v['shoal']is not None else '—',v['color']]for v in w],'water7');return f'<p>水库旧记录覆盖 57 格，复核后均在相应水位。光谱筛出 2 格疑似漂浮植被、253 格疑似浅滩；只有浅滩类的 180 格组成 4 片展示色区，网格面积 {res["area"]:.2f} m²，标为推断。水草与浮萍尚不能区分。不能据此排除未登记区域的新伪影。</p><details><summary>按七景查水格、观测与光谱候选</summary>{data}<p>按格统计，不等于独立物体数。横线表示没有相应水面可评。旧记录复核与内部光谱筛查不是同一批目标。</p></details>'

def evidence(q):
    rows=[['七景放行','未通过','test_cert5 的内容绑定通过；七景均有未清项，禁止替换首轮。'],['同开关对照','未通过','test_control7 的采样与绑定检查通过；原生分体在村庄和工业区丢失目标边。'],['并行与单线程','旧复跑失败','test_portable5b 仍有路径总数不等。单线程 test_repeat6 按站一致，不覆盖旧失败。'],['干地试切','未合入','dry6 首次超面数预算，当前脚本摘要与旧产物不同。指定 dry6b 重验几何通过，近景仍有阶梯。'],['首交面','未通过','test_visibility_ids7：水库 1 个像素面号不同；横纵材质过渡数组相同。'],['实物正确性','未验证','同机位近景来自建模集；车底绝对高程、墙脚真悬空、树冠遮挡差和真实构件覆盖率没有独立真值。'],['外场与迁移','未验证','射线为仿真；未用外场功率标定，也未启用未调参新场景。']];q['extra_checks']=rows
    return '<div id="evidence7"><h3>其余复核结果 · 不计入上方 68 次</h3>'+table('检查对象|结果|证据与边界',rows,'extraQA7')+'<p>后一批检查没有另定放行线。自动化日志和原始逐站回执保留在实验室工程，模型与近景只作本地查验。</p></div>'


def enrich(doc,q):
    from detail7 import details
    h=details(source,q);q['readout']=h;u=h['visibility'];rows=[]
    for key,label in [('shore','水库内岸'),('riser','岸边断差'),('car','车前草地')]:
        t=u[key];v=q['views'][key]['reasons'];keys=['riser','near_riser','locked','near_lock','wet','near_water','free','occlusion'];rows.append([label,t['x'],t['y'],t['coincide'],t['disagree']]+[v.get(w,0)for w in keys]);req(t['x']+t['y']==sum(v.values()),'direction total')
    vtab=table('机位|横向|纵向|同像素起点|其中不同类|断差|邻断差|保护|邻保护|涉水|邻水|自由|不共边',rows,'axisRows7');vinfo=f"""<details><summary>首交面算法、线宽与重叠处的原始计数</summary><p>只取默认视图层内未设置隐藏渲染的网格，沿 3,000 m 限距射线找第一个几何面，不检查透明度。两个场景分别从清单查到水面编号 6。所有三角面法向的竖直分量均非负且无零面积面；竖直分量恰好为零的是垂直面，水库 {u['shore']['vertical']:,} 个，B 区 {u['car']['vertical']:,} 个。这并不判定它们是实景台阶还是噪声。</p>{vtab}<p>同一像素可同时向右和向下发生过渡。表格分别计数；叠图让纵向标记盖住同起点的横向标记，两类不同时共有 {sum(v['disagree']for v in u.values())} 处。颜色合并了相邻类别，线向外扩展 1.5 像素，暗边小于 3.2 像素，不能反推面积。异常像素的双精度遍历只用导出单精度地形坐标转双精度，未遍历所有非地形物。</p></details>"""
    doc=update(doc,'<div id="drycuts">',vinfo+'<div id="drycuts">');doc=update(doc,'按不透明网格求交，不模拟反射、折射和抗锯齿。','不按透明材质透视，不模拟反射、折射和抗锯齿。');doc=update(doc,'只解释该白块，','这里另用首个网格交点检查高亮区域，不是水岸三图的材质统计。只解释该白块，')
    rows=[]
    for t in h['extremes']:
        rows.append(['分体' if t['arm']=='split' else '按面',('增益 dB' if t['metric']=='gain' else '时延 ns')+('下界' if t['side']=='min' else '上界'),t['site']+' / '+t['name'],str(t['target'])+' / '+str(t['parent']),t['ref_material']+' → '+t['material'],' / '.join(map(str,t['counts'])),f'{t["delta"]:+.8f}'])
    etab=table('方案|指标|两种子同一极值站|参照 / 回投父面|参照 → 方案材质|返回条数 42 / 73|共同差值',rows,'extRows7');info=f"""<details id="extreme7"><summary>为什么两种子的极值完全相同？核查父面、材质与逐站记录</summary><p>各自先求极值，再追到原始记录。两种子的极值落在同一站位，且参照与方案各自选中的目标路径记录逐字段相同；若并列，表内只列首个代表。例如工业区 B045_3550_3535 分体返回 23 和 24 条路径，但选中的子面同为玻璃面 80，映回父面 3550，目标路径的增益未变。不能从极值相同推断完整路径集合相同。</p>{etab}
    <p>工业区 B050_12529_12524 的按面取材与参照都选父面 12529。参照是混凝土，按面表是金属屋面，两者电参不同；几何点、路程相同并不保证功率相同。分体极小值还涉及拆缝，现有结果不足以把幅度差唯一归因于材质或楔边。</p>
    <p>对 939 站 × 两种子 × 三方案共 {h['claim_checks']:,} 条返回记录，重算最近目标路径判定，核查 {h['split_hits']} 次原生分体命中的子对象归属和子面到父面的映射。判断只针对代码保留的最佳路径；未保存所有候选路径的复数场和极化分量。按面表验了极值父面的介电常数、电导率，未把载入器外推到其他频率或并发环境。</p>
    <p>在下方“按种子查全部站位”里，点场景及边号可查该站的三种求解回执与摘要。</p></details>"""
    doc=update(doc,'<details id="examine7">',info+'<details id="examine7">');doc=update(doc,'<div class="tools"><label>种子 <select id="seed7">','<div class="tools"><label>种子 <select id="seed7">');doc=update(doc,'<output id="ctrlCount7" aria-live="polite"></output></div>','<output id="ctrlCount7" aria-live="polite"></output></div><details id="receipt7"><summary>查看所选边的原始记录</summary><pre id="raw7">点击下表的边号后查看。</pre></details>');return doc


def negative_panel(q):
    import re
    rows=[];q['matrix']=[];q['matrix_source']=sha('review/regress7.py')
    legend={'test_cert5':'七景均未清空暂缓项，逐景原因见下方。','test_control7':'村庄、工业区未保住参照路径。双种子分别统计，不相加当作不同的边。','test_portable5b':'双线程复算中，村庄 35 对 34、工业区 35 对 36、葡萄园 31 对 30。为各景首个路径条数不等的样例。','test_visibility_ids7':'水库图一个像素对应的三角面编号有差异。','test_zero7':'未改件跨端逐坐标差的严格零值试验。6 景非零；副本编辑、保存和重开另测。','test_drape6':'默认 dry6 两景的脚本与旧回执摘要不符。dry6b 另验，不覆盖默认结果。'}
    for k,t in legend.items():
        root=Path('audit/negative7');p=root/(k+'.json');d=load(p);f=root/(k+'.log');req(d['sha']==sha('review/'+k+'.py') and sha(f)==d['log'] and d['test']==k and d['result']==1 and d['failures']==len(d['cases'])>0 and d['cases']==re.findall(r'^FAIL: ([^\n]+)',f.read_text(),re.M),'changed assertion '+k);q['matrix'].append({**d,'receipt':sha(p)});rows.append([k,d['result'],d['failures'],t]);
    grid=table('补测脚本|退出码|失败子项|复核说明',rows,'negativeRows7');return '<details id="red7"><summary>六组仍失败的补测 · 展开看退出码和失败位置</summary><p>以下是同一批问题的脚本级记录，与上表有重叠。按失败子项核对，不是六个独立缺陷，也不与 D5 的 68 次调用合并。退出码 1 表示断言未通过。</p>'+grid+'<p>实验室目录 <code>round2/audit/negative7/</code> 保留各脚本的标准输出、用例名和校验值。坐标严格零差是附加诊断，不把亚毫米差异当作实景精度，也不据此更改放行条件。</p></details>'

def build_offline():
    q=analyze();req(sha(old)=="1b3173268d1cca061b2b203fb52273502ce679ec5b42145f3ed07ab96e55cf91" and not source['accept']and not source['transfer'],'wrong base');req(len(source['fail'])==6 and source['checks']==68,'frozen tests');doc=update(prefix,'<div id="sameFlag"></div>',switch_panel(q));doc=update(doc,'<div id="drycuts">',first_panel(q)+'<div id="drycuts">');doc=update(doc,'<h3>静水面：色区不是水草鉴定</h3>','<h3>静水面：色区不是水草鉴定</h3>'+waters(q));doc=update(doc,'<div id="audit"></div>','<div id="audit"></div>'+evidence(q));doc=update(doc,'对同一位置、同一收发点和采样种子，','<b>冻结记录 · 种子 42。</b> 对同一位置、同一收发点和采样种子，');doc=update(doc,'<h3>单线程冷启动：可复现的按面取材对照</h3>','<h3>单线程复算 · 先检验按面取材记录能否重现</h3>');doc=update(doc,'保护区、真实断差和噪声的贡献尚未拆清。','三张首交面图标出断差和保护区，但没有把真实台阶和噪声完全分开。');doc=update(doc,'手头未覆盖的任意新类别','未覆盖的新类别');doc=update(doc,'<a href="#radio">绕射</a>','<a href="#radio">绕射</a><a href="#sameFlag">同开关补测</a>');doc=update(doc,'<h2>锁定装配结果相同，原始航片链仍有差异</h2>','<h2>锁定装配内容一致，容器和原片复算有差异</h2>');doc=update(doc,'<h2>打开边缘绕射后，分体 XML 仍丢 44 条路径</h2>','<h2>原生分体仍丢檐口路径：冻结记录丢 44 条，同开关复测也未消除</h2>');doc=update(doc,'<h2>七景 Blender 模型</h2>','<h2>七景 Blender 模型 · D5 候选</h2>');

    doc=update(doc,'<div id="modelTable"></div>','<div id="modelTable"></div>'+chain(q));doc=update(doc,'连续父体按面取材保留了原来 397 条，差值仍为','冻结的连续父体按面取材共命中 398 条，包含参照的 397 条；共同命中的增益差仍为');doc=update(doc,'不再单独命中；两次都没有焊接参照命中。不能把原记录改成 371。','在焊接参照中始终未命中，但原记录的分体和按面方案均命中。单线程种子 42 两者均不再命中，因此分体 372 → 371、按面 398 → 397。该边并非新丢的参照边。');doc=update(doc,'两景没有可布站的此类父体檐口，不代表其全部屋顶通过。','村庄与工业区占 891 / 939 个站位。B 区和水库无此类可布站边；葡萄园有 25 站但参照未命中。没有基准命中就无法检验保留率。');doc=update(doc,'两轮均由实际 .blend 以同一相机内外参、裁幅和光照重渲。','两轮均由实际 .blend 以同一相机内外参、裁幅和光照设定重渲。');doc=update(doc,'水库 4 处色区只作为推断显示','4 个展示色区的网格均在相应水位上方 3 mm，只作为推断显示');doc=update(doc,'<div id="holdList"></div>','<div id="holdList"></div><p>仍需按原口径解决的例子：屋面组间孤岛、天窗下的金属承托层、短灯是否重复、长椅样式与靠背、管道两端及疑似支管。切换来源、减面或减少高光都不能代替实物核对。</p>')
    doc=enrich(doc,q)
    from echofold7 import proof
    doc=update(doc,'<details id="extreme7">',proof(q)+'<details id="extreme7">')
    doc=update(doc,"img-src 'self' file: data:","img-src 'self' data:")
    doc=update(doc,'<div id="holdList"></div>',negative_panel(q)+'<div id="holdList"></div>')
    doc=update(doc,'此表焊接参照关闭自由边，按面取材开启自由边。','上一组对照中，焊接参照关闭自由边绕射，按面取材开启自由边绕射。')
    doc=update(doc,'同开关补测：原生分体仍有 38 个站位两次都丢','同开关补测：原生分体有 38 个站位在两个种子下都丢失参照路径')
    doc=update(doc,'两种子分开统计。','种子 42、73 分开统计。')
    doc=update(doc,'不代表全部路径或增益相同。','不代表全部路径或增益相同。表中计数按站位；丢失指只有焊接参照命中，独有指只有待测方案命中。Δ 为方案减参照，比较共同命中站位的单条路径增益和时延。')
    doc=update(doc,'位置命中而功率极弱的反例。','命中位置相同，路径增益仍可相差很大。')
    doc=update(doc,'分体至少一次丢失','原生分体至少丢失一次的共有')
    doc=update(doc,'个不同站位；两次均丢 38 个。','个站位，两个种子均丢的有 38 个。')
    doc=update(doc,'分体总命中从原记录的 372 变为 371，唯一变化是村庄','唯一改变判定的是村庄的')
    doc=update(doc,'在焊接参照中始终未命中，但原记录的分体和按面方案均命中。单线程种子 42 两者均不再命中，因此分体 372 → 371、按面 398 → 397。该边并非新丢的参照边。','。焊接参照未命中该边。冻结时，分体和按面均命中；单线程下均未命中，分体总命中 372 → 371、按面 398 → 397。它不属于新增的参照丢失。')
    doc=update(doc,'另起进程复算，939 份逐站记录完全相同','939 个站位，复算与原记录逐站一致')
    doc=update(doc,'两种方案的复算都重现了分体丢边。','两个种子的复算均重现了原生分体相对焊接参照的丢失名单。')
    doc=update(doc,'只对横向或纵向相邻、均先命中地形且材质不同的像素计一次过渡。','只对横向或纵向相邻、均先命中地形且材质不同的像素对计一次过渡。')
    src=Path('review');css=src/'inspect7.css';js=src/'inspect7.js';q['ui']=[sha(css),sha(js)];doc=update(doc,'</style>',css.read_text()+'</style>');t=update(tail,'</script></body>',js.read_text()+'</script></body>');source['contrast7']=q;full=doc+cut+json.dumps(source,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')+'</script>'+t
    req(all(t not in full for t in ['@@','http://','https://','fetch(','/home/','/Users/','api_key=','Bearer ']),'external or private reference');dst=Path('book5/inspect7/index.html');dst.parent.mkdir(exist_ok=True);out=dst.with_suffix('.pending');out.write_text(full);out.replace(dst);print('inspect7',sha(dst),dst.stat().st_size,q['unions'],q['examples'])
if __name__=='__main__':build_offline()
