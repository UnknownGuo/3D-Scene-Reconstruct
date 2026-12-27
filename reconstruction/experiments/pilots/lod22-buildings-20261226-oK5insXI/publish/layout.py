from records import *
from plotpoints import chart
BASE=Path(__file__).resolve().parent
def table(headers,rows,footer=None,cl=''):
    def tr(a,tag='td'):
        return '<tr>'+''.join('<'+tag+'>'+str(t)+'</'+tag+'>'for t in a)+'</tr>'
    foot='<tfoot>'+tr(footer)+'</tfoot>' if footer else ''
    return '<div class="twrap"><table class="'+cl+'"><thead>'+tr(headers,'th')+'</thead><tbody>'+''.join(tr(a)for a in rows)+'</tbody>'+foot+'</table></div>'
def photo(url,cap='',imgclass='',lazy=True):
    a=escape(cap or '查看原图',quote=True);lazy='loading="lazy"' if lazy else ''
    return f'<figure class="{imgclass}"><button class="imagebutton" type="button" aria-label="放大 {a}"><img src="{url}" alt="{a}" {lazy}></button>'+('<figcaption>'+cap+'</figcaption>'if cap else '')+'</figure>'
def green(x):return f'<span class="good">{x}</span>'
def alert(x):return f'<span class="bad">{x}</span>'
def metric(x):return '—' if x is None else fmt(x)+'%'
def cm(x):return '—'if x is None else fmt(x*100)
def note(a):return f'<p class="note">{a}</p>'
def label(active):return '<span class="badge main">01 已更新</span>'if active else'<span class="badge option">整景仅候选</span>'
def title(n,txt):return f'<div class="sectiontitle"><span>{n}</span><h2>{txt}</h2></div>'
def rates(r,which='all',h=30):
    v=r['display'][which]
    return [v['within'][key][str(h)]/v['rays']for key in ('old','main','on')]
def scoretable(r,short=False):
    a=[]
    for h in [30,50,80]:
        v=rates(r,'all',h);w=r['unweighted']['review'];j=[30,50,80].index(h)
        a.append([str(h)+' 厘米',*[pct(t) for t in v],pct(r['review10']['review']['mixed']['rates'][j]),f'{100*(v[2]-v[0]):+.2f}',w['gain']['on'][j],w['drop']['on'][j]])
    return table(['深度差','冻结版','01 默认','08 全开','10 复核','全开增量¹','08 改善','08 退步'],a)
def site_table(r,small=False):
    a=[]
    for z in r['sites']:
        cells=[z['name'],z['n'],z['fit'],z['n01'],z['n08'],z['kept']]
        if not small:cells.extend([z['n10'],z['display'],*[metric(y)for y in z['depth']],pct(z['p10'])if z['p10']is not None else '—'])
        a.append(cells)
    hdr=['场景','建筑','P90 下降','01 更新','可选','仅保留']
    last=['合计',r['buildings'],r['reduced_first_oof_against_frozen'],r['main'],r['options'],r['preserved']]
    if not small:
        hdr+=['10 开启','有复核','冻结版','01 默认','08 全开','10 复核'];last.extend([r['review10']['selected'],r['paired_views'],*[pct(t)for t in rates(r)],pct(r['review10']['review']['mixed']['rates'][0])])
    return table(hdr,a,last)
def pilot_summary(q,r):
    rows=[]
    for k,v in q.items():
        s=v['scores'];ref=s[v['ref']];m=s['main'];d=v['depth']['review'];on=v['alt']
        rows.append([v['name']+' '+v['id'],f"{m['n']:,}",cm(ref['p90'])+' → '+green(cm(m['p90'])),metric(d['coarse']['pct30']),metric(d['main']['pct30']),metric(d[on]['pct30']),label(v['id']in r['scenes'][v['site']]['main'])])
    return table(['试点','采样格','高度 P90 / 厘米','旧楼','固定边界','开候选','整景处置'],rows)
def band_table(v,small=False):
    hall=v['key']=='hall'
    labels=['屋段','格数','参考中位','新中位','参考 P90','新 P90']
    if hall:labels+=['分片 P90','08 P90']
    labels+=['多视覆盖']
    if not small:labels+=['单视 / ㎡','无支持 / ㎡']+(['补全 / ㎡']if hall else [])
    rows=[]
    for b in v['bands']:
        p=fmt(b['p']);c=v['cover']['main']['grid_step']**2
        z=[b['label'],f"{b['n']:,}",fmt(b['m0']),fmt(b['m']),fmt(b['p0']),alert(p)if (b['p']or 0)>30 else green(p)]
        if hall:z+=[fmt(b['facets']),fmt(b['enabled'])]
        z.append(pct(b['multi']/b['samples'],1) if b['samples'] else '—')
        if not small:z+=[fmt(c*b['one']),fmt(c*b['absent'])]+([fmt(c*b['candidate'])]if hall else [])
        rows.append(z)
    return table(labels,rows)
def long_table(r):
    rows=[]
    for j in r['regular']:
        a=j['local'];b=j['regular']
        rows.append([j['id'],f"{j['n']:,}",cm(a['p90'])+' → '+green(cm(b['p90'])),f"{a['faces']:,} → {b['faces']:,}",metric(a['review30'])+' → '+green(metric(b['review30']))])
    return table(['住宅','采样格','P90 / 厘米','屋面三角面','复核符合率'],rows)
def depths(v):
    d=v['depth'];h=v['key']=='hall';tags=[('coarse','冻结版')]+([('facets','历史分片')] if h else [])+[('main','固定边界'),(v['alt'],'开候选')]
    return table(['目标','建模 30','复核 30','复核 50','复核 80','复核漏击'],[[text,metric(d['primary'][key]['pct30']),*[metric(d['review'][key]['pct'+str(t)])for t in [30,50,80]],f"{d['review'][key]['missing']:,}"] for key,text in tags])
def sample_table(v):
    keys=[(v['ref'],'对照')]+([('facets','历史分片'),('envelope','连续代理')]if v['key']=='hall'else[('coarse','冻结文件')])+[('main','新屋面')]+([('enabled','叠加高窗')] if v['key']=='hall'else [])
    return table(['模型','采样格','中位数','P90','P95','≤30 厘米'],[[tag,f"{v['scores'][k]['n']:,}",*[cm(v['scores'][k][s])for s in ('median','p90','p95')],pct(v['scores'][k]['within30'])]for k,tag in keys])
def compare_text(k):
    return {'hall':'对照为 8.428 米平顶。历史分片是已拟合的全样本结果。连续代理用于沿用旧筛选，实体屋面另算。','tower':'对照为每折重拟合的 bounded 曲面。整景保留原楼。','village':'对照为每折重拟合的原双坡算法。整景 01 更新原边界屋面。','home':'对照为冻结上游屋面。该楼原筛选的坡度、收益、深度和墙体冲突仍未通过。'}[k]
def evidence_text(v):
    cov=v['cover'];m=cov['main'];b=v['bounds'];f=v['contact'];q=f['foot'];d=v['depth']['review']['main'];n=v['key']
    measured=f"""<b>{pct(m['ratio2'])}</b> 的固定边界屋面有多视支撑，网格间距 {m['grid_step']*100:g} 厘米。{m['multi']:,} 格有至少两视支持，{m['single']:,} 格仅有一视，{m['absent']:,} 格未获支持，占约 {m['absent']*m['grid_step']**2:.2f} 平方米。"""
    if n=='hall':
        a=cov['addition'];m0=f"""两处候选高窗改变 {a['samples']:,} 个网格，平面投影约 {a['plan_area_m2']:.2f} 平方米。其中 {a['multi_enabled']:,} 格得到多视支持。两处局部支持比例约 34% 和 53%，相邻跨提供高度及轮廓依据。"""
    else:
        m0=f"""候选屋檐投影由 {v['a']:.2f} 变为 {b['area']:.2f} 平方米，新增 {b['gained']:.2f}、退出 {b['lost']:.2f} 平方米。相对屋檐的估计墙线内退 {b['inset']:.2f} 米，{b['unsupported']:.2f} 米墙线缺少直接支撑，约 {b['missing']:.2f} 平方米墙底范围缺地面。候选覆盖率使用自身轮廓。"""
    s=f"""浏览墙脚 {q['perimeter']:.2f} 米中 {q['matched']:.2f} 米接合，{q['unmatched']:.2f} 米未接合。墙脚直接证据按另一条采样线核查，未知 {f['unsupported']:.2f} 米。墙地与邻楼相交对数分别为浏览层 {f['display'][0]} / {f['display'][1]}，电磁层 {f['em'][0]} / {f['em'][1]}。均为保留的旧问题或零。"""
    if n=='hall':s+=f" 其中 {q['levels'][-1]:.2f} 米接在占位面上。"
    return measured,m0,s
def imgs(k,i,overview=False):
    pre='assets/'+k+'-'+('overview' if overview else str(i))+'-'
    names=[('rgb','开发实景'),('baseline','冻结粗模'),('main','01 · 固定边界'),('enabled','08 · 候选开启')]
    return ''.join(photo(pre+q+'.png',t)for q,t in names if not overview or q!='rgb')
def panel(v,current):
    k=v['key'];s=v['scores'];m=s['main'];b=s[v['ref']];d=v['depth']['review']['main'];n=v['depth']['primary']['main']
    fields=evidence_text(v)
    frames=''.join(f"""<option value="{i}">{escape(z['frame'][-8:]if len(z['frame'])>14 else z['frame'])} · {'复核'if z['role']=='review'else '建模'}</option>"""for i,z in enumerate(v['frames']))
    extras=''
    if k=='hall':
        extras="""<div class="callout amber"><strong>第 6 跨须单独看</strong>这一跨的 P90 仍为 75.37 厘米，低于平顶的约 107 厘米，但高于历史分片的约 37 厘米。启用候选后约 44 厘米。整栋在 50 和 80 厘米口径下也低于历史分片。连续代理三折 P90 为 29.84、29.72、29.44 厘米，沿用原 30 厘米上限。</div>"""
    x=escape(v['desc']);screen='通过'if v['screen']else '未通过'
    return f"""<article class="panel" id="p-{k}" data-name="{k}"{'' if current else ' hidden'}>
    <div class="plate"><div><div class="kicker">{v['id']}　/　{SITE[v['site']]}　/　{v['type']}</div><h2>{v['title']}</h2>
    <p class="gap summary">{x}</p><div class="tags gap"><span class="badge main">{v['checks']} 项开发检查通过</span><span class="badge {'main' if v['screen'] else 'warn'}">原连续场筛选{screen}</span></div></div>
    {photo('assets/'+k+'-overview-'+('main'if k in ('hall','village')else'enabled')+'.png','试点全貌 · '+('固定边界' if k in ('hall','village')else'候选开启'))}</div>
    <div class="sub"><h3>同机位对照</h3><select aria-label="{v['id']} 机位" class="frame">{frames}<option value="overview">切换整体轴测图</option></select></div>
    <div class="imagegrid">{imgs(k,0)}</div>
    {note('图中只比较几何。蓝绿色或灰白屋面为固定边界方案，橙色为推断候选。点图可放大，再用左右键切换同机位。')}
    <div class="sideby topgap"><div><h3>高度绝对残差 · 厘米</h3>{sample_table(v)}{note(compare_text(k)+' 新网格三折 P90 分别为 '+'、'.join(cm(x)for x in v['folds'])+' 厘米。')}</div>
    <div><h3>相机深度符合率 · 厘米</h3>{depths(v)}{note(f"建模 {n['nframes']} 个机位，复核 {d['nframes']} 个机位，共 {d['n']:,} 个复核像素样本。漏击计失败。")}</div></div>
    {extras}{chart(v) if k=='hall'else ''}<h3 class="topgap">逐段复核</h3>{band_table(v)}
    {note('高度均为厘米。红色为局部 P90 超过 30 厘米的记录。多视覆盖按屋面网格统计，和三折高度采样格分开计数。'+v['detail'])}
    <h3 class="topgap">哪些位置有航片深度支持</h3><div class="gap">{photo('assets/'+k+'-support.png')}</div>
    <div class="legend note"><span><i style="background:#0a8282"></i>至少两视支持</span><span><i style="background:#fab151"></i>单视支持</span><span><i style="background:#c7ccd6"></i>无符合深度</span><span><i style="background:#b82754"></i>候选边界</span><span>虚线为原轮廓，U、V 为局部米制坐标</span></div>
    <div class="grid two gap"><div class="box">{fields[0]}</div><div class="box">{fields[1]}</div></div>
    <details class="disc"><summary>展开纵横剖面、墙脚接合和局部编辑结果</summary>
    {photo('assets/'+k+'-sections.png','剖面点取线侧各 0.20 米。深青为固定边界，虚线为旧版。若有灰线表示历史分片，金色为开启候选。')}
    <p class="gap">{fields[2]}</p>
    <p>复开后局部抬高 7.5 厘米，移动 {v['edit']} 个顶点。范围外改变 {v['changed']} 个顶点，试改已恢复。文件在 <code>runs/{k}/model.blend</code>。</p></details>
    </article>"""
