from policy import *
from collections import defaultdict
from html import escape
import subprocess
U=O.parent;D=U/'docs';base=U/'development';summary=load(O/'verification.json')
labels_site={'plymouth':'Plymouth','industrial':'工业区','village_farm':'村庄','b_block':'B 区','vineyard':'葡萄园'}
def table0(header,data):
    return '<div class="data"><table><thead><tr>'+''.join('<th>'+str(x)+'</th>' for x in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in data)+'</tbody></table></div>'
def plot(n,cap):
    return '<figure><a href="'+n+'"><img src="'+n+'" alt="'+cap.split('。')[0]+'"></a><figcaption>'+cap+'</figcaption></figure>'
def delta(v):return '<span class="'+('up' if v>0 else 'down' if v<0 else '')+'">'+f'{v:+,}'+'</span>'
def mode(r):
    if 'before'not in r:return 3
    x=r['before']-r['after']
    return 0 if x>.001 else 2 if x<-.001 else 1
def data(folder):return [q for p in sorted((O/folder).glob('*.json'))for q in load(p)]
def stage(key,tag):
    q=third[key];site=q['site'];s=q['status'];cat=q['categories'];e=q['check'];m=e['counts'];r=q['input']
    def im(var,group):
        a=m.get(var+'_'+group+'_near3',0);b=m.get(var+'_'+group+'_n',0)
        return f'{a:,} / {b:,}　{a/b:.2%}' if b else '无可评轮廓'
    def local(p):return p['scores']['review']['modified']['n']>0 if 'scores'in p else False
    def individual(v,variant):
        if 'scores'not in v:return '未定位'
        x=v['scores'][variant]['modified']
        return ('%s / %s'%(x['near3'],x['n'])) if x['n'] else '不可见'
    result=table0(['轮廓','粗模','复核版'],[['修改对象',im('base','modified'),im('review','modified')],['全部建筑',im('base','all'),im('review','all')]])
    fail='、'.join(v['id']for v in q['failures'])or'无'
    options=table0(['核查帧','定位','粗模命中 / 轮廓','复核命中 / 轮廓'],[[a['name'].split('.')[0],a['status'],individual(a,'base'),individual(a,'review')]for a in e['records']])
    sub=load(W/'products/phase3'/site/'detail'/site/'ledger.json')
    qa=load(W/'products/phase3'/site/'coarse'/site/'native_qa.json')['summary'];bg=qa['buildings'];vv=qa['vehicles']
    inv=load(W/'products/phase3'/site/'detail'/site/'inventory.json')
    m0=sum(c['category']=='building'and c['registered']for c in inv.values())
    m1=sum(c['category']=='building'and c['registered']and c['covered']>.52 and not c['clipped']for c in inv.values())
    diag=f"粗模中，{m0} 栋有原登记格，其中 {m1} 栋同时满足轮廓未截断、登记覆盖率超过 52%。{bg['walls_ground']} 栋检出墙地相交，另有 {len(qa['buildings_vs_buildings'])} 对建筑相交。{vv['cars']} 辆车中 {len(vv['over6'])} 辆的最大轮胎间隙超过 6 厘米。"
    if q['preview']:
        diag+='没有证据表明复核版已清除所有这些问题。'
    else:
        diag+='本次没有对象进入复核场景，滑块两侧几何相同，无法从该组估计精修收益。'
    failrows='<p>失败记录</p>'+''.join('<p><code>'+v['id']+'　'+escape(str(v['reason'])[:190])+'</code></p>'for v in q['failures']) if q['failures']else ''
    return f'''<div class="slide"><h3>{tag}</h3>
    <p>{q['registered']} / {r['model']} 张建模照片配准，融合 {q['fused']:,} 点。生成 {cat.get('building',0)} 栋建筑与 {cat.get('suspect',0)} 个疑似对象。{s.get('measured',0)} 个完成精修试算，{s.get('failed',0)} 个试算失败，{s.get('retain',0)} 个未进入试算。失败与未进入者均保留粗模。</p>
    <figure><div class="paired"><img src="{site}-review.jpg" alt="{tag}复核几何"><img class="old" src="{site}-base.jpg" alt="{tag}粗模几何"><span class="bar"></span></div>
    <div class="slider">左 · 粗模<input type="range" value="50" min="0" max="100" aria-label="{tag}前后对比">右 · 复核</div></figure>
    <p>尝试修正 {q['boundaries']} 个边界。复核视图选用固定边界 {q['attempts'].get('review_fixed',0)} 栋、调整边界 {q['attempts'].get('review_boundary',0)} 栋。{e['localized']} / {e['input']} 张核查照片定位，{sum(map(local,e['records']))} 张可见复核版的修改对象。</p>{result}<p class="note">{diag}</p>
    <details><summary>逐帧与逐栋记录</summary>{options}<p>{q['whole']} 个试算对象通过整栋高度检查。成功回退 {q['local_edits']} 次局部编辑，02 中的 {q['radio']} 个网格对象保持不变。</p>
    {table0(['本轮编号','试算','复核动作','整栋高度'],[[r['id'],r['status'],r['action'],'通过' if r.get('whole') else '未通过' if r['status']=='measured'else '—'] for r in sub])}{failrows}</details></div>'''
def run():
    global third
    if len(sys.argv)>1:
        from verify_survey import summary as test
        third={'known':test('known')}
    else:third=load(W/'products/phase3/verified.json')
    q=load(O/'fixed180.json');lost=load(O/'rules/losses.json')
    for r in q:
        t=[x for x in lost if x['site']==r['site']and x['id']==r['id']and not (x['all']['passed']and x['registered']['passed'])]
        if t:r['dropped']=t
        if 'before'in r:
            zones=[]
            for channel in ['regions','features']:
                before=load(A/r['site']/r['id']/(channel+'.json'))['detail']
                after=load(O/'fit'/r['site']/r['id']/'linked'/(channel+'.json'))['detail']
                assert set(before)==set(after)
                for k,z in after.items():
                    u=before[k]
                    assert len(z['folds'])==len(u['folds'])and u['all']['n']==z['all']['n']
                    zones.append(dict(name=channel+'/'+k,n=z['all']['n'],a=u['status'],b=z['status'],folds=[[a['n'],a['p90'],b['p90']] for a,b in zip(u['folds'],z['folds'])]))
            r['zones']=zones
        if 'before'not in r:
            x=load(A/'rows.json')[q.index(r)]
            r['historical']=x['prior_reasons']
    matched=summary['matched']['review'];by=summary['roster']['review'];steps=load(O/'step.json')
    scales=table0(['场景与复核视图','有像素楼栋','30 cm · 按像素','30 cm · 按栋','漏击'],[[l,z['n'],f"{z['weighted30']:.4f}%",f"{z['equal30']:.4f}%",f"{z['miss']:,}"]for k,l in [('frozen','冻结粗模'),('dev01','01 默认'),('review11','11 原规整复核'),('review13','13 原边界纠错'),('highlight','15 联解三栋对照')]for z in [by[k]]])
    bysite=table0(['场景','总计','改善','持平','退化','未配对','缺复核像素¹'],[[l,len(a),*[sum(mode(x)==i for x in a)for i in range(4)],sum(not x['pixels']for x in a)]for k,l in labels_site.items()for a in [[x for x in q if x['site']==k]]])
    subsets=defaultdict(dict)
    for x in data('movable_rim'):subsets[x['site'],x['id']][x['variant']]=x
    signs=[]
    for (s,k),t in subsets.items():
        if not t['C']['edited']:continue
        v=lambda label,field:t[label]['review'][field]
        diff=lambda a,b,n:delta(v(b,n)-v(a,n))if b in t else '未生成'
        signs.append([labels_site[s]+' '+k,diff('A','B','within30'),diff('A','C','within30'),diff('C','D','within30'),f"+{v('C','missing')-v('A','missing'):,}",f"{t['C']['scene']['first_changed']:,}"])
    interactions=table0(['对象','A→B 命中','A→C 命中','C→D 命中','A→C 净增漏击','整景首击对象变化'],signs)
    foldt=table0(['原整栋退步楼','失败折数','新超 30 cm 格','恢复格','联解后整栋'],[[labels_site[x['site']]+' '+x['id'],len(x['dropped']),sum(t['new_over30']for t in z),sum(t['recovered']for t in z),'通过'if x['whole1']else'未通过']for x in q if x.get('dropped')for z in [[t for t in lost if t['site']==x['site']and t['id']==x['id']]]])
    known=stage('known','Plymouth · 已见场地试跑')
    public=stage('public','Karlsruhe · 未见街区首测')if 'public'in third else ''
    headline=''
    if 'public'in third:
        pub=third['public'];obs=pub['check'];c=obs['counts']
        r0=c.get('base_modified_n',0);r1=c.get('review_modified_n',0)
        if r0 and r1:
            old=c['base_modified_near3']/r0;new=c['review_modified_near3']/r1
            headline=f"Karlsruhe 仅有 {len(pub['preview'])} 个修改对象进入复核视图，修改对象的轮廓支持率从 {old:.2%} 到 {new:.2%}。样本与覆盖有限，仍需独立几何参照。"
        elif not pub['preview']:
            headline="Karlsruhe 首测完成了从原片到可编辑粗模和逐栋精修试算。没有一个精修改动进入复核场景，粗模与复核版相同。该结果不能证明精修改善。"
        else:headline="核查影像没有同时覆盖两版的修改轮廓，无法估计精修收益。"
    study=''
    if 'public'in third:
        a=load(O/'tier_replay/karlsruhe100/summary.json')
        assert len(a)==7 and {r['id'] for r in a}=={q['id'] for q in third['public']['failures']}
        assert all(not v['admissible'] and v['status']=='reproduced' and len(v['training'])==4 and all(z['locked_model']and z['closed']for z in v['training'])for v in a)
        assert not any(z['all_height'] for z in a)
        tiers=table0(['编号','层数','上游 P90 · 米','联解 P90 · 米','原门槛'],[[t['id'],t['levels'],round(t['before']['p90'],3),round(t['after']['p90'],3),'未通过']for t in a])
        study=f"""<h3>Karlsruhe B041 的两组证据方向相反</h3>
<p>图中的红圈标记唯一改动位置。按 724 个留出格的合并统计，粗模与精修的高度 P90 分别为 2.102 米和 0.100 米。精修三折 P90 分别为 9.01、8.19、11.43 厘米。在建模组内部 23,384 个复核像素上，30 厘米符合率由 12.49% 提高到 94.41%。这些数据来自同一重建流程。</p>
{plot('silhouette.png','左图为 01 粗模，右图为 08 复核版。两图使用同一核查照 H000060 的同一裁剪范围。灰线为照片边缘，浅蓝为投影可见区。绿色轮廓在边缘 3 像素内，橙色超出。下方已到画面边界。')}
<p>4 张核查照片中只有这一张看到 B041。可见投影面积从 13,180 减至 7,760 像素，轮廓像素从 521 减至 399，靠近图像边缘的比例下降 13.67 个百分点。它提示可见轮廓可能发生退化，单帧截边、遮挡和定位误差限制了判断。<strong>保留 01，不能用这张照片重新调整模型后再报告为首测。</strong></p>
<details open><summary>7 栋多层屋面的接口故障和独立复算</summary><p>上游对有多个高度层的屋面，按层取训练带。首次精修重放统一调用了普通平面分支，参数一致性检查拒绝了七栋。保留这七条首测失败。冻结后只在开发副本实现分层重放，核对原分层参数和留出格高度，再联解。28 组原参数全部重现，21 个留出折与上游网格预测一致。这七栋使用补充分格，复算后仍无一栋通过整栋逐折高度。结果不回填首测。</p>{tiers}</details>"""
    stageinfo=load(O/'gps.json');hold=stageinfo['residuals']['xyz']
    def time_cost(code):
        out=[]
        for proc in ['photogrammetry','grid','semantic','objects','frame','export_scene','check_scene','adapt','coarse','bind','transfer']:
            file=W/'logs'/(code+'-'+proc+'.log')
            if not file.exists():continue
            z=[l.split('): ')[-1] for l in file.read_text(errors='replace').splitlines()if 'Elapsed (wall clock)'in l]
            if z:out.append([proc,z[-1]])
        return out
    cost=table0(['工序','已见场地','未见街区'],[[n,v,dict(time_cost('public')).get(n,'—')]for n,v in time_cost('known')])
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>建筑自主纠错 · 180 栋对照与原片首测</title><style>'''+(base/'style.css').read_text()+'''</style>
<body><nav><div><a href="#start">建筑重建　/　12.26</a><a href="#roofs">屋面</a><a href="#boundary">纠错</a><a href="#flight">原片首测</a><a href="#roster">逐栋查找</a><a href="#restore">复核与回退</a></div></nav>
<main id="start"><header><span class="eyebrow">建筑自主纠错　 /　 2026.12.26　 /　 私有开发副本</span>
<h1>联解改善了部分屋面，原标准继续保留</h1>
<p class="lead">对同一批网格执行两套规则，判定完全相同。重新计算 83 栋的真实网格后，只有村庄 B069 新跨过整栋高度门槛。它仍有局部和多视问题。建议保留已验证的编辑、对照和回退能力，暂不批量替换屋面。</p>
<div class="stats"><div><b>180 栋</b>原清单保留，178 栋可复核</div><div><b>46 → 47</b>83 栋中整栋高度逐折通过</div><div><b>0 栋</b>仅因放宽分区规则可新增</div><div><b>0 / 0</b>写入默认版 01 / 电磁版 02</div></div></header>'''
    html+=f'''<section id="roofs"><span class="eyebrow">01　/　固定原轮廓与样本</span><h2>同一栋楼，先改算法，再单独比规则</h2>
<p>原规整候选与共享顶点高度联解共用三折、机位和分区。训练时只使用该折训练格，留出格投到实体三角网格。共边上约束同一顶点，保留断高上下层。83 栋共跑 166 组，另一个变体为平面间正则化或两栋工业厂房的主壳单独拟合。</p>
<div class="row"><div><h3>几何变化</h3><p>按每栋合并留出格 P90 分组，42 栋改善，19 栋持平，22 栋退化。±1 毫米只用于显示微小变动。逐栋 P90 的中位数从 <strong>19.67 增至 19.94 厘米</strong>。整栋逐折符合数增加 1 栋，局部分区恢复 14 个分区折，同时新增 5 个失败折，分布在 Plymouth B013、B070 和 B 区 B001。</p></div>
<div><h3>覆盖与深度变化</h3><p>83 栋复核组共 {matched['n']:,} 条射线。30 厘米符合率按像素从 {matched['a30_px']:.3f}% 到 {matched['b30_px']:.3f}%，按栋从 {matched['a30_eq']:.3f}% 到 {matched['b30_eq']:.3f}%。新命中 {matched['gained']:,} 条，原有命中丢失 {matched['lost']:,} 条，涉及 72 栋，原命中保留率 {matched['retained']/matched['prior']:.4%}。深度准入单项从 55 栋增至 57 栋。</p></div></div>
{bysite}<p class="note">¹ 缺复核像素的工业区 B027、B 区 B006 仍计入清单。97 栋没有本轮配对，其中 90 栋缺少有证据支持的改动，7 栋按其他屋型另列。屋型和逐栋明细见<a href="#roster">查询表</a>。</p>
<h3>两套规则为什么都没有新增</h3><p>原候选 83 栋均被现行规则拒绝。其中 82 栋触发分区检查 R7，全部伴有其他限制，81 栋还受历史拒绝规则 R5 限制。68 栋有关键分区缺证。现存 18 个非关键区全部稀疏，没有可单独检验例外的实楼。联解副本也没有满足其余条件的候选。</p>
<div class="call"><strong>保留每折中位数 ≤ 12.5 厘米、P90 ≤ 30 厘米。</strong> 试评只允许事先登记的非关键分区、三折都支持、无覆盖损失、相对冻结版不退化且改善超过波动和残余误差上限已标定的情况进入待查清单。本轮没有补填标签或事后标定。构造例仅检验逻辑，无法估计放宽后的真实收益或风险。</div>
<details><summary>原七项与核算边界</summary><p>R1 留出格按实体计分，R2 原登记与全部样本逐折核对，R3 结构、接地、净空及邻接，R4 建模和复核组在 30 / 50 / 80 厘米逐项比较，R5 保留历史失败，仅连续代理面单项拒绝才有资格适用原例外，R6 规整实体，R7 分区逐折。原候选核对了样本、候选网格与训练折，按原记录复算高度、深度、规整和分区决定。历史筛查、结构和未重跑的上游条件沿用原拒绝记录。联解对照另查覆盖、接触、共边及局部退化，保留未消除的拒绝项。</p></details>
<h3>退步集中在哪里</h3><p>上次从旧拟合改为规整屋面后，有 10 栋在规整度改善的同时失去整栋高度通过状态。30 个折中有 13 个未通过，新增 648 格超过 30 厘米，恢复 332 格。误差常见于局部凸起与边缘，单凭高回波无法断定是风管、树冠还是错配。</p>
{plot('errors.png','10 栋原规整候选的留出格误差。红色表示观测高于模型，蓝色表示观测低于模型，色标截断在 ±60 厘米。P 代表 Plymouth，V 代表村庄。标题数字为超出 30 厘米的格数与总格数，图幅比例各自独立。')}
<details><summary>10 栋失败与恢复明细</summary>{foldt}</details>
<p><strong>退台 B014。</strong> 198 格低跨 P90 从 18.06 厘米降至 16.30 厘米，16 个超限格全部仍在。另 4,888 格从 309 个超限减为 308 个，无新增。复核组 30 厘米命中反而少 284 条，净漏击多 7 条。联解后两个凸起区仍超限，另四区缺证。</p>
<p><strong>两栋工业厂房。</strong> B045、B046 仅拟合主壳时 P90 分别为 17.05、22.09 厘米，保留构件交替拟合后为 15.03、17.52 厘米。相对已有带构件候选，变化都不足 0.01 厘米。8 个与 14 个构件中分别有 7 个与 9 个跨多个表面标签。记录了推断间隙，实体支撑未知，不能把第六跨残差全归给风管。</p>
<p><strong>22 栋屋面分区对照。</strong> 原规整候选 12 栋通过整栋高度，联解、二维分隔线优化、二元图割选择保留或重拟合均为 13 栋。多视边缘只用于全量拟合，未计留出折成绩。这三种扩展各有 21 栋通过深度单项。另试凸起盒体，13 栋的构件数量跨折或全量拟合不一致。未将临时凸块当作观测，也未证明全局多标签排布或通用三维拆分可用。</p></section>'''
    html+=f'''<section id="boundary"><span class="eyebrow">02　/　独立纠错副本</span><h2>边界纠错提高平均命中，也带来了新增漏击</h2>
<p>分母固定为 178 栋、54,892,806 个复核像素。11 号在原方案上试用 29 栋屋面。13 号以 11 号为父版，沿用前次七项边界修正。15 号单独从 11 号出发，只对比三栋联解结果。各视图不可把收益相加。</p>{scales}
<p>七栋在复核组的 30 厘米命中都增加，也都出现净漏击增加。原有命中丢失 37,368 条，恢复 1,969 条。<strong>保护楼中的村庄 B056</strong> 在 13 号试用过边界收缩和屋面重拟合，复核组新增漏击 175 条、恢复 173 条。三个深度指标虽有改善，仍不能判为逐射线零退化。</p>
<p>38 栋保护楼包括已有候选 15 栋和无候选 23 栋。15 号全部保留 11 号几何。两个改动场地重投影 39 栋，其中保护楼 34 栋，未见组合后任一阈值的命中总数下降。另 4 栋所在场地没有 15 号改动。</p>
<h3>七栋组合试验</h3><p>A 为 11 号，B 在 A 上调整共享屋面和檐高，C 为 13 号，D 在 C 上做同样调整。B 和 D 使用全部建模格作诊断。C 含原纠错必要的重拟合。前 3 列为固定目标复核组 30 厘米内的命中数差，末列是建模与复核组合并的局部整景射线数量。</p>{interactions}
{plot('depth.png','Plymouth B001 的四组冲突投影。橙色为模型过近，蓝色为观测更近，深色为漏击。标题是最大过近连通区的水平投影面积。按原屋面外扩 2 米、基底以下 3 米以上的有效深度取样，25 厘米体素至少两机位支持，按三维六邻接聚类。面积不等同于墙面面积，也不能证明存在通道。')}
<p>七栋中五栋得到完整四组。Plymouth B070 和村庄 B036 在原边界上的实体检查失败，保留失败。村庄 B056 的 D 比 C 少 319 个命中。三栋对照另保留退台 B014 及保护楼 B006、B060。没有深度的位置保持未知，穿透证据不能直接证明新侧墙。</p>
<details><summary>分栋与完整性的证据边界</summary><p>原清单未发生身份拆并。四个可疑对象没有补入，Plymouth B113 仍待核。没有把共墙、防火墙、阴影或屋脊单独当成独立实例证据。上轮 Minnesota 内区外部轮廓比较在 IoU 0.5 时，11 和 13 号都只配对 12 项，参考 37 项，模型 79 项。按该参考清单查全 32.43%，查准 15.19%，各有 25 项和 67 项无法配对。年份、坐标配准和对象定义可能不同，不能据此断言真实漏建或错建。未用该清单调参。其他原场地与新街区缺独立对象清单。</p></details></section>'''

    html+=f'''<section id="flight"><span class="eyebrow">03　/　从原片到可编辑场景</span><h2>只用建模组选择候选，冻结后核查影像</h2>
<p>先在 Plymouth 上跑通入口，再固定 459 个程序、配置、依赖和输入登记文件，换用 Karlsruhe 原片。两地编号均在本次重建后生成，不能直接对应上面 180 栋的同名编号。下图是从实际场景网格绘制的同视角投影。拖动滑块对照，橙色和青绿色分别标出同一批被修改对象，灰蓝表示其余建筑，浅灰表示地面和环境。</p>
<div class="call"><strong>{headline}</strong></div><div class="row">{known}{public}</div>{study}
<p class="note">核查照片长边缩放至 1,440 像素，统计模型可见建筑轮廓到图像边缘不超过 3 像素的比例。核查照片仅定位和评价，不参与拟合或选版。两版可见轮廓的分母不同，阴影、纹理和遮挡也会产生边缘。分母为零时不计百分比。各帧的像素不相互独立。这里既没有独立三维真值，也没有可据以估计真实分栋准确率的标签。</p>
<div class="warn"><strong>位置与尺度仍待核。</strong> Karlsruhe 从 46 个相机位置中用 34 个拟合相似变换，另 12 个只留出定位坐标用于核对。三维差异中位数 {hold['p50']:.2f} 米，P90 为 {hold['p90']:.2f} 米，最大 {hold['max']:.2f} 米。该检查与 4 张独立核查照片分开，不能将相机位置偏差当作建筑高度误差。没有独立控制点，不能认定绝对定位或分米级几何精度达标。</div>
{plot('gps.png','左图为建模照片的 GNSS 航迹。右图为对齐后相机与 GNSS 的南北向坐标差。空心点只留出了定位坐标，蓝色向南，橙色向北。9 个航段的首末偏差变化方向均与航行方向一致。时间同步、定位和相机模型仍需独立核查，图中规律不能单独确定原因。')}
<details><summary>采样、隔离与人工干预</summary><p>Plymouth 仅从历史建模许可清单的交集重新划分 63 / 7 / 7 张，属开发验证。Karlsruhe 使用 <a href="https://zenodo.org/records/7360996">TBBR 原始航片</a> 的 Flug_100.zip。首批 960 MiB 中有 238 张完整 RGB，按元数据选一个覆盖区域。全包 498 张 RGB，另 260 张没有参与选样。最终完整压缩包 MD5 与文件内 238 项的 SHA-256 都核对通过。</p>
<p>预先按航段划分建模 46、核查 4、备用 4，另 184 张未用。近位置同朝向过滤，三组文件摘要、航段不交叉。各组有意拍摄相同区域，没有排除所有视觉近重复。未用标注图或核查、备用影像训练和选版。没有动用项目封存测试集。</p>
<p>人工工作限于接续旧程序、选择航次与抽样策略、适配相机元数据、确定诊断方式和检查输出。没有手绘轮廓、手工补楼、用预期栋数定分界，或根据核查结果改版。这里只代表一个抽样区的一次迁移。新场景会试算规整屋面和外轮廓并检查联动接触。共墙分栋、复杂通道和漏建恢复还没有在此获得独立验证。</p></details></section>'''
    html+='''<section id="roster"><span class="eyebrow">04　/　保留全部原始编号</span><h2>逐栋查找</h2>
<p>选择楼栋查看原判、缺证、分区变化和新旧命中。P90 单位为厘米，比较原规整候选和联解。11、13、15 三列是各复核视图的 30 厘米符合率。末列对同一个原规整候选判两次。未配对时仍保留原楼。</p>
<div class="fields"><input id="query" type="search" placeholder="搜索 B014、村庄、双坡…" aria-label="搜索场景、屋型和编号">
<select id="which" aria-label="筛选楼栋"><option value="all">全部楼栋</option><option value="pair">有配对</option><option value="gain">P90 改善</option><option value="same">P90 持平</option><option value="loss">P90 退化</option><option value="oldloss">原整栋退步</option><option value="local">联解新增失败折</option><option value="needs">分区缺证</option><option value="protect">保护楼</option><option value="none">未配对</option><option value="missing">缺复核像素</option><option value="edited">13 号调整</option><option value="view">15 号联解</option></select>
<select id="role" aria-label="详情中的射线组"><option value="review">复核射线</option><option value="primary">建模射线</option></select>
<button id="reset">清除筛选</button><span id="count"></span></div>
<div class="detail" id="detail" aria-live="polite"></div>
<div class="data"><table><thead><tr><th>楼栋</th><th>屋型</th><th>原 P90</th><th>联解 P90</th><th>变化</th><th>11 号</th><th>13 号</th><th>15 号</th><th>现行 / 试评</th></tr></thead><tbody id="items"></tbody></table></div><p class="note">“原规整候选”包含未进入 11 号视图的失败项，不能把这两列 P90 直接解释成当前 01 的精度。支持不足的判定保留待核原因。诊断场景中的所有新结构均为推断。</p></section>'''
    html+=f'''<section id="restore"><span class="eyebrow">05　/　复核与回退</span><h2>保留哪些修改</h2>
<p><strong>保留联解作为诊断工具。</strong> 15 号视图相对 11 号突出 Plymouth B090、B100 和村庄 B033。它们满足开发对照的 P90 降低超过 1 毫米、无新增局部分区失败折、两个机位组净命中不降、最大超限连通区不扩大等条件。该筛选仍允许显示历史结构拒绝及分区问题。B090 和 B100 各丢失 8 条和 9 条复核命中。B033 未丢旧命中，仍有局部高度问题。三栋均不自动采用。</p>
<p><strong>保留独立电磁接口检查。</strong> 从三地五栋抽样，相同父对象、相同代理材料且坐标完全相同的墙屋交界只在测试副本焊接。Sionna RT 2.2.0 两套导出均已读回，网格数 32 → 27，三角面均为 46,642。单网格自由边 248 → 0，按 15° 检出的断开棱边对 3 → 0。逐面保留来源，样本没有异材交界，异材隔离仅做构造测试。未计算传播路径，不能据此判定绕射或信道精度。没有向 02 写入任何推断或占位。</p>
<p><strong>下一步优先查两件事。</strong> 先用独立控制点或核准的内参和同步记录排查定位漂移。再在下一批已见场地中，查看误差前分开登记结构重要性和逐折样本支持，重点补充不影响接缝、共墙和通道的独立小构件。在这两件事完成前，保留现行门槛和本次首测。</p>
<details open><summary>实验室主机项目与 Blender 复核位置</summary><p class="path"><code>{W}</code></p>
<ul><li>原场地在 <code>upgrade/results/scenes/场景名/development.blend</code>。四个场景为 <code>plymouth</code>、<code>village_farm</code>、<code>industrial</code>、<code>b_block</code>。11 → 15 查看局部改善，16 单独看所有联解，两个纠错场地可用 13 → 17 看调整檐高。切回 11、13 或 01 即可回看父版。</li>
<li>新场地在 <code>products/phase3/场景名/detail/场景名/development.blend</code>。用 <code>control_raw</code> 或 <code>karlsruhe100</code> 替换两处场景名。选择“屋面与边界复核”查看备选，01 为原粗模。原文件在 <code>products/phase3/场景名/coarse/场景名/model.blend</code>。</li>
<li>完整判定和逐条命中统计在 <code>upgrade/results/fixed180.csv</code>、<code>upgrade/results/coverage</code>，七栋冲突图在 <code>upgrade/results/movable_rim</code>。读取 <code>upgrade/复核与恢复.md</code> 查看程序入口、依赖与恢复方法。</li></ul></details>
<details><summary>检查、工时与限制</summary>
<p>两个原检查点分别核对 7,889 与 9,667 个文件，上游 7,436 个基线文件也通过校验。另在独立目录复算，六份判定与统计文件逐字节一致。四个新增复核场景在 Blender 重开，原视图成员和候选网格逐一对照，{summary['native_edits']} 次局部编辑回退成功。既有 23 项和新增 8 项测试通过。这里只记录本次开发验证，原产品验收状态不变。</p>
<p>83 栋 166 次拟合与复核逐项耗时和为约 368 秒，按场景并行，不能当作端到端墙钟耗时。下表列出有独立计时的原片工序，格式为分和秒，未包括数据下载、环境准备、最后的视图组装、重开与核查。</p>{cost}
<p>本轮在实验室 Linux 和 RTX 3060 上完成。外部程序、输入与环境依赖实验室主机。未做全流程二次重建。实际执行记录和校验清单与报告同版保存。</p></details>
</section><footer>本地私有报告　·　最后记录于 2026 年 12 月 26 日　·　<a href="#start">返回结论</a></footer></main>
<script type="application/json" id="ledger">{json.dumps(q,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')}</script><script>'''+(base/'reader.js').read_text()+'''</script></body></html>'''
    (D/'index.html').write_text(html)
if __name__=='__main__':run()
