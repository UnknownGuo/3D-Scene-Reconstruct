from layout import *
def row(items,h,overview=False):
    tags=''.join(f"""<figure class="{'bare'if overview else ''}"><img alt="{escape(label)}" src="assets/{u}"><figcaption>{label}</figcaption></figure>"""for u,label in items)
    return f'<div class="pics cols{len(items)}" style="--h:{h}px">'+tags+'</div>'
def titlepage(i,t,body):
    return f"""<article class="sheet p{i}"><header><b>建筑精修　/　LoD2 – 2.2</b><span>{t}</span><span>2026.12.26</span></header><div class="body">{body}</div>
    <div class="pagefoot"><span>仅供内部开发复核　·　含开发影像　·　未启封独立验收照片</span><b>0{i} / 06</b></div></article>"""
def head(t,s):
    return f'<h1>{t}</h1><p class="lead">{s}</p>'
def sub(a):return f'<h2>{a}</h2>'
def call(a,b,amber=False):return '<div class="callout'+(' amber'if amber else'')+'"><b>'+a+'</b>　'+b+'</div>'
def two(items):return '<div class="keybox">'+''.join('<div><b>'+k+'</b>'+v+'</div>'for k,v in items)+'</div>'
def intro(r,o,q):
    w=r['unweighted']['review'];n0,n1,n2=rates(r)
    header=f"""<div class="decktop"><div><div class="kicker">六个场景　/　{r['buildings']} 栋建筑</div>
    <h1>从七跨厂房到<br>六景屋面复核</h1>
    <p>四栋通过开发扩样检查。默认场景更新工业区 B045 和村庄 B035，另有 {r['options_only']} 栋只提供候选。其余 {r['preserved']} 栋沿用旧楼。</p></div>
    <figure><img src="assets/hall-overview-main.png"><figcaption>工业区 B045 · 固定边界，没有叠加候选高窗</figcaption></figure></div>
    <div class="stats"><div><label>冻结粗模</label><strong>{pct(n0)}</strong></div><div><label>01 默认场景</label><strong>{pct(n1)}</strong></div><div><label>08 候选全部开启</label><strong>{pct(n2)}</strong></div></div>"""
    text=f"""<p>以上按 {r['display']['all']['rays']:,} 个复核像素样本统计深度差在 30 厘米内的比例。若按 {w['n']} 栋等权，三版依次为 {'、'.join(metric(w['rates'][a][0])for a in ['old','main','on'])}。</p>"""
    return header+text+sub('六景逐栋处置')+site_table(r,True)+note(f"P90 下降指首轮三折网格相对冻结文件的高度绝对残差下降。{r['options']} 栋可选中含 01 更新的两栋。另有 4 个疑似对象和 1 处敞棚，独立保留。水库为零建筑对照。")+sub('四栋试点的同口径对比')+pilot_summary(q,r)+note('高度比较固定分格上的对照和新网格。后三个百分比按各试点同机位的核心墙体和屋面计算，区别于整景显示墙面。')+call('建议使用方式',f"01 供内部浏览。查验时用 review.blend 的 10 号视图，开启 {r['review10']['selected']} 栋候选，符合率 {pct(r['review10']['review']['mixed']['rates'][0])}。候选均未进电磁包。复核机位参与了上游重建与选版，不能用作独立验收。",True)
def factory(r,o,q):
    v=q['hall'];d=v['depth']['review']
    old=d['coarse'];main=d['main'];on=d['enabled']
    labels=[('hall-0-rgb.png','开发航片 · F000490'),('hall-0-main.png','同机位 · 01 固定边界')]
    return head('B045 恢复了七跨屋面','从原有的平顶恢复出七跨拱顶和平顶侧翼。谷线间距约 4.98 米。主屋面保留 22 个高窗体量和 8 条低采光带。')+row(labels,241)+row([('hall-overview-'+tag+'.png',cap)for tag,cap in [('baseline','冻结版 · 平顶'),('main','01 · 主屋面'),('enabled','08 · 橙色为两处补全')]],116,True)+sub('同一批 59,175 个采样格上的高度绝对残差')+sample_table(v)+note('单位为厘米。三折空间留出时，实体网格 P90 分别为 16.41、15.92、15.94。用于原筛选的连续代理为 29.84、29.72、29.44，均低于原 30 厘米上限。历史分片为全样本拟合文件。')+sub('整栋有改善，风管仍是局部缺口')+f"""<p>在 {main['nframes']} 个复核视角和 {main['n']:,} 个像素样本上，平顶、固定边界、启用候选的 30 厘米符合率分别为 {metric(old['pct30'])}、{metric(main['pct30'])}、{metric(on['pct30'])}。历史分片为 {metric(d['facets']['pct30'])}。主屋面在 50 和 80 厘米阈值下仍低于历史分片。照片中的折角风管、开窗和设备细部留在下一阶段。</p>"""+call('可编辑性','局部抬高 7.5 厘米，36 个顶点移动。范围外零变化，试改已恢复。')
def detail(r,o,q):
    v=q['hall'];m=v['cover']['main'];a=v['cover']['addition']
    return head('第 6 跨仍有明显误差','第 6 跨 P90 达 75.37 厘米，补全后仍高于历史分片。表内高度单位为厘米。')+band_table(v,True)+note('多视覆盖按网格计数，至少两张建模航片的深度差在 30 厘米内。参考为平顶，分片为历史拟合。')+sub('对比屋面支撑范围')+"""<img class="figwide" style="height:141px" src="assets/hall-support.png">
    <div class="keys"><span><i style="--color:#0a8282"></i>至少两视</span><span><i style="--color:#fab151"></i>单视</span><span><i style="--color:#c7ccd6"></i>无符合深度</span><span><i style="--color:#b82754"></i>候选区域</span></div>"""+f"""<p>两处高窗只依据相邻跨及局部观测补全，改变约 {a['plan_area_m2']:.2f} 平方米的投影。其中 {a['multi_enabled']:,} / {a['samples']:,} 格有多视支持。主屋面 {m['absent']:,} 格没有深度支持，继续保留缺测记录。</p>"""+"""<img class="figwide" style="height:239px" src="assets/hall-sections.png">"""+note('A、C 横穿屋脊，B 沿屋脊方向。深青线为主屋面，金线叠加候选，灰线为历史分片，虚线为平顶。散点取剖面两侧各 0.20 米范围。横轴与高程均为米。')
def others(r,o,q):
    txt=head('另外三栋的处置各不相同','三栋均完成固定边界、小范围边界变化和可编辑性试验。图像按相同机位配对。橙色表示独立候选，未进入 02 电磁层。')
    extra={'tower':'复核仅一个机位。固定边界 P90 下降，中位数和 30 厘米深度符合率略差。候选按相邻檐线退墙约 0.38 米，保留一处凸起。坡面 0 的 P90 仍为 43.68 厘米。','village':'原边界分段双坡得到更好的深度符合率，保留临街退让。候选扩大檐口后，50 和 80 厘米口径下低于旧版。坡面 0 只有 41 个验证格，P90 为 51.72 厘米。','home':'本批 B001 轮廓为 765.57 平方米，与旧批同号轮廓交并比约 0.497。P95 从 37.54 升到 39.51 厘米。旧筛选仍未通过，固定边界还保留与相邻楼 B019 的既有相交。'}
    for k in ['tower','village','home']:
        v=q[k];a=v['depth']['review'];cap=v['frames'][0]
        frame=('DJI '+cap['frame'][-4:]) if k=='village' else cap['frame'];role='复核' if cap['role']=='review'else '建模'
        txt+=f"""<div class="pilotbox"><div class="capline"><h3>{v['id']}　{v['name']} · {v['type']}</h3><strong>{'01 更新'if k=='village'else '整景仅候选'}　/　{frame} · {role}</strong></div>"""
        txt+=row([(k+'-0-'+t+'.png',z)for t,z in [('rgb','开发航片'),('baseline','冻结粗模'),('main','试点固定边界'),('enabled','候选开启')]],135)
        txt+=f"""<p><strong>复核 {a['main']['n']:,} 个像素</strong>　{' → '.join(metric(a[s]['pct30'])for s in ['coarse','main',v['alt']])}。{extra[k]}</p></div>"""
    txt+=call('比较范围','上列百分比依次为冻结版、试点固定边界、候选开启的 30 厘米深度符合率。逐段误差、单视和缺测面积、纵横剖面及其他机位均收在离线查验页。')
    return txt
def iterate(r,o,q):
    n=sum(x['n']for x in r['regular']);tri=sum(x['local']['faces']for x in r['regular']);after=sum(x['regular']['faces']for x in r['regular'])
    txt=head('多翼住宅需要按坡面交线建模',f'Plymouth 六栋长住宅共有 {n:,} 个空间采样格。原来的邻域插值能恢复主脊，却在屋檐留下锯齿。利用相邻坡向划分连续交线与高差后，六栋的 P90 均降低。')
    txt+=row([('cases/plymouth-B095-'+t+'.jpg',cap)for t,cap in [('rgb','B095 · 开发航片'),('frozen','原楼 · 默认保留'),('enabled','08 · 规整后候选')]],142)
    txt+=note('同一开发机位 F000529。模型图只画目标楼。首轮按单一屋型拟合，B095 的 P90 为 163.84 厘米。下表对比其后两版候选。')
    txt+=long_table(r)+note(f'表中符合率按 30 厘米统计。规整后屋面三角面从 {tri:,} 减为 {after:,}，减少 {pct(1-after/tri,1)}。六栋均保留为推断候选。')
    txt+=sub('相邻厂房的屋面也恢复了起伏')
    txt+=row([('cases/industrial-B046-'+t+'.jpg',cap)for t,cap in [('rgb','B046 · 开发航片'),('frozen','旧楼 · 蓝绿'),('enabled','08 · 候选屋面')]],132)
    txt+='<p>合并重叠的采光带并修正屋脊平台及内缘坡度后，B046 的 P90 从冻结版的 92.46 厘米降至 21.88 厘米。原连续场筛选仍拒绝，01 沿用旧楼。</p>'
    txt+=call('装配修正',f"""Plymouth 的 {'、'.join(z['id']for z in r['seams'])} 出现单精度共边重叠。候选改为向内取整，最大平面位移 {max([z['shift']for z in r['seams']]or[0]):.3f} 毫米，另按邻近地面处理墙底。位移只表明数值修复范围。""")
    txt+=sub('分段转折必须参与接墙')+'<p>村庄 B043 的最低檐点恰好在两个外轮廓角之间。纳入转折交点后，三折均生成完整网格。首轮仍有一折超限，邻域试算将整栋 P90 从 25.81 厘米降至 14.93 厘米，只进入候选层。</p>'
    return txt
def limits(r,o,q):
    w=r['unweighted']['review'];rt=r['rt'];z=r['band_overview']['b_block']
    txt=head('全量运行后，哪些结果仍需保留疑问',f"从 08 的 {r['options']} 栋中，10 号视图开启了 {r['review10']['selected']} 栋。每栋在建模、复核两组机位分别汇总，三档都不低于冻结版和 01 才开启。这个结果受开发选版影响。")
    txt+=scoretable(r)+note('¹ 08 相对冻结版的百分点增量，改善和退步按栋统计。工业区 B027 和 B 区 B006 缺复核像素，保留在清单。')
    txt+=sub('未采用的试验也保留对照')
    txt+=row([('cases/industrial-B048-'+t+'.jpg',cap)for t,cap in [('rgb','工业区 B048 · 实景'),('frozen','实际保留的旧屋面'),('diagnostic','未采用的诊断试验')]],133)
    txt+='<p>B048 原屋面 P90 为 3.74 厘米，首轮新试验达 44.18 厘米，继续保留旧楼。Plymouth B014 分层后，整栋 P90 降至 16.17 厘米，但仍有 28 个低层格被分到上层。</p>'+f"""<p>B 区 {z['total']:,} 格中有 {z['lower']:,} 格低于参考顶高至少 1.85 米。单看上层格仍有 {z['upper_still_over']} 栋 P90 超过 30 厘米，完整分母保留。14 栋均未替换。</p>"""
    txt+=two([('有效样本和推断',f"{r['registered']} 栋沿用登记分格，另 {r['buildings']-r['registered']} 栋仅作补充诊断。共 {r['bins']:,} 格。只允许相邻结构支持的补全。拟合面均为 inferred，保留 observed、placeholder、unknown 的原意。"),('既有问题','B045 有 247.49 米浏览墙脚接在占位面上，电磁层仍有 16 对墙地相交。B001 旧边界有 30.65 米墙脚未接合，保留 485 对邻楼相交。相交对数无法表示穿透深度。')])
    txt+=sub('如何复核交付文件')
    txt+=f"""<p><code>index.html</code> 可按场景和楼号查图。Linux 的 <code>runs/</code> 为试点，<code>batch/</code> 为整景。01 看默认，02 看电磁，08 全开，09 单看候选。四景的 <code>review.blend</code> 可切换到 10。</p>
    <p>六景 <code>rt/scene.xml</code> 均已在 Sionna RT 中重载，核对了 {rt['objects']:,} 个对象、{rt['triangles']:,} 个三角面和 {rt['closed_cars']} 辆封闭车。候选和浏览占位面均已隔离，缺口见 <code>rt/gaps.json</code>。未做材质标定或信道求解。</p>"""
    txt+=call('本轮边界','仅做开发复核。未修改 M4.4、v5-01p 或项目网页。未使用生产 Agent、人工骨架或 SAM 3。风管、窗洞和写实材质留到 LoD3。',True)
    return txt
def render(r,o,q):
    pages=[('全量结果',intro),('工业区 B045',factory),('分跨证据',detail),('扩样试点',others),('批量纠错',iterate),('使用边界',limits)]
    html=''.join(titlepage(i,s,fn(r,o,q)) for i,(s,fn)in enumerate(pages,1))
    style=(BASE/'base.css').read_text().split('@media')[0]+(BASE/'brief.css').read_text()
    def write(fn,body):
        (ROOT_OUT/fn).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>建筑屋面开发复核 · LoD2 至 LoD2.2</title><style>'+style+'</style><body>'+body+'</body></html>')
    write('print.html',html)
    pair=row([('hall-0-rgb.png','开发实景 · F000490'),('hall-0-main.png','同机位重建 · 关闭推断高窗')],357)
    write('pair.html','<article id="b045-compare"><div class="kicker">工业区　/　B045　/　开发视角复核</div><h2>七跨拱顶与高窗体量</h2>'+pair+'<p>原边界三折高度 P90 从 88.43 降至 16.13 厘米。图中的折角风管仍未建模。</p><p class="note">同一相机与裁切范围。右图为米制几何的无纹理渲染。开发航片参与过上游重建。</p></article>')
