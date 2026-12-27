from pathlib import Path
import os,json,sys,hashlib,shutil,html,csv
here=Path(__file__).resolve().parent
P=here.parent
def j(p):return json.loads(Path(p).read_bytes())
def esc(value):return html.escape(str(value))
def json_script(r):return json.dumps(r,ensure_ascii=False,allow_nan=False).replace('</','<\\/')
def btn(ls):return ''.join(f'<button type="button" value="{esc(k)}">{esc(v)}</button>'for k,v in ls)
def stage_scene(out,source,images,vehicles,notes,paid=None):
    labels=['第一阶段完整模型','第一阶段证据来源']
    if paid:labels+=['第二阶段完整模型','第二阶段证据来源']
    names=dict(a_full='全 A 区',b_block='B 区',village_farm='村庄与农田',plymouth='Plymouth',reservoir='水库',industrial='工业区',vineyard='葡萄园')
    scene=[]
    for key in os.environ['SITES'].split():
        folder=source/'stage1'/key;d=j(folder/'rt/manifest.json');counts=d['solid_counts'];u=vehicles[key]
        links=[]
        for q in ([images,paid]if paid else [images]):
            for t in ['overview','evidence']:
                f=f"img/{key}_{len(links)}.png";shutil.copy2(q/key/(t+'.png'),out/f);links.append(f)
        metrics=[['建筑',counts.get('building',0)],['整车',int(u['vehicles'])],['树冠',counts.get('canopy',0)],['RT 形状',d['object_count']]]
        if paid:
            d2=j(source/'stage2'/key/'rt/manifest.json');metrics.extend([['自动替换',len(d2['building_updates'])],['保留底座',counts.get('building',0)-len(d2['building_updates'])]])
        scene.append(dict(key=key,name=d['title'],short=names[key],img=links,labels=labels,metrics=metrics,note=notes[key],fractions=[d['terrain']['evidence']['area_fraction'][x]for x in d['source_labels']]))
    return scene
def pair(out,source,site,objects,title,note):
    paths=[]
    for level in ('stage1','stage2'):
        d=source/level/site
        view=j(d/(objects+'.view.json'))
        if paths:assert view==prev,'pair registration'
        prev=view
        name='img/'+site+'_'+objects+'_'+level+'.png';shutil.copy2(d/(objects+'.png'),out/name);paths.append(name)
    return dict(id=site+objects,title=title,before=paths[0],after=paths[1],note=note)
def page(out,scenes,examples,headline,lead,flag,totals,body,version,summary='',footer=''):
    a=examples[0];first=scenes[1]
    cover=''.join(f'<div><b>{esc(v)}</b><span>{esc(k)}</span></div>' for k,v in totals)
    s=f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>七景三维重建 · 无缝底座与规整屋面</title><style>{(here/'style.css').read_text()}</style></head>
<body><main id="top">
<header><span>三维重建　/　{esc(version)}</span><nav><a href="#compare">屋面前后</a><a href="#scene">七景实图</a><a href="#proof">验收记录</a><a href="#files">交付</a></nav></header>
<div class="hero"><span class="hold">{esc(flag)}</span><h1>{esc(headline)}</h1><p class="lead">{lead}</p><div class="totals">{cover}</div></div>
<section id="compare"><p class="eyebrow">01　/　同一机位</p><h2>规整屋面改变了什么</h2>
<div class="options" id="subjects">{btn([(x['id'],x['title'])for x in examples])}</div>
<figure><div class="slide"><img id="new" src="{a['after']}" alt="第二阶段"><img id="old" src="{a['before']}" alt="第一阶段"><label for="change"></label>
<span class="left">第一阶段</span><span class="right">第二阶段</span><input type="range" id="change" aria-label="调整前后对比位置" min="0" max="100" value="47"></div>
<figcaption class="bar"><span>左右拖动分界线，或用方向键查看完整场景。</span><span><a id="comparea" href="{a['before']}">底座原图</a>　<a id="compareb" href="{a['after']}">升级原图</a></span></figcaption></figure>
<div class="bar gap"><h3 id="subjectTitle">{esc(a['title'])}</h3><div class="options" id="controls">{btn([(100,'看底座'),(50,'对半'),(0,'看升级')])}</div></div>
<p id="detail">{esc(a['note'])}</p>{summary}</section>
<section id="scene"><p class="eyebrow">02　/　Blender 实际渲染</p><h2>七处场景与观测覆盖</h2>
<div class="options" id="sites">{btn([(v['key'],v['short']) for v in scenes])}</div>
<div class="options" id="views">{btn(enumerate(first['labels']))}</div>
<div class="split"><figure><a id="zoom" href="{first['img'][0]}"><img id="terrain" src="{first['img'][0]}" alt="{first['name']}"></a><figcaption id="desc"></figcaption></figure>
<aside><h3 id="siteTitle">{first['name']}</h3><dl id="nums"></dl>
<strong>地形与水面面积来源</strong><div class="track" id="share"></div><div class="legend" id="legend"></div><p id="remark" class="note"></p></aside></div>
<p class="note">按三维三角面实际面积计入断差连接面。完整模式按材质示色，证据模式用青色标观测、蓝色标推断、橙色标占位、灰色标未知。未测区域仍参与封口。材料颜色只供编辑识别。车身、车轮和不同地表材料分开计入 RT 形状。</p></section>
{body}
<footer><span>{esc(footer)}</span><a href="#top">回到页首 ↑</a></footer></main>
<script>const sites={json_script(scenes)},examples={json_script(examples)},levels=['观测','推断','占位','未知'],colors=['#13b7a1','#396ee5','#ed9a28','#92999b'];\n{(here/'reader.js').read_text()}</script></body></html>'''
    (out/'index.html').write_text(s,encoding='utf8')
def preview():
    out=here/'preview';(out/'img').mkdir(parents=True,exist_ok=True)
    notes=dict(a_full='含 55 处原开放高面或顶棚的封闭体，另有 15 处平台。外围大片区域只作封口。',b_block='地面保留推断和封口区域。轮胎支撑点的贴地误差与真实路面高程误差分开记。',village_farm='村塘小桥现已纳入底座。原桥面保留，桥面厚度和桥墩属于推断。',reservoir='范围内没有建筑。水位由岸边资料推断，坝顶 30 个断面未被水面淹没。',plymouth='两个水体分别定水平面。定位标签的高程散布大，不能当成测量控制点。',industrial='本批十栋中六栋自动替换，B045、B046 已在第二阶段包内。',vineyard='一栋主体已自动更新。周边植被与低矮作物地表分开建模。')
    with open(P/'objects/qa/sites.csv')as f:vehicles={x['site']:x for x in csv.DictReader(f)}
    sites=stage_scene(out,P/'outputs/v3',here/'v3',vehicles,notes)
    examples=[pair(out,here/'compare','industrial',a,b,c)for a,b,c in [
    ('B045+B046','工业区 · 两座厂房','两栋各有 7 跨拱形屋顶和 30 个凸起采光体。左栋原底座已有拱形网格，右栋从粗平顶恢复为拱顶。'),
    ('B046','B046 · 平顶改拱顶','主屋面截尾平均残差从 44.1 厘米降至 12.7 厘米，墙面从 23.4 厘米降至 10.5 厘米。'),
    ('B045','B045 · 已有拱面规整','以本轮底座对比，主屋面残差从 6.6 厘米升至 8.7 厘米，墙面从 16.9 厘米降至 14.6 厘米。屋面差异在估计噪声带内，保留此处代价。')]]
    body=f'''<section id="proof"><p class="eyebrow">03　/　开发版验证</p><h2>哪些已经复核</h2>
    <div class="facts"><div><h3>无缝粗模底座</h3><p>七景均已用 Blender 5.2.2 复开，Sionna RT 2.2 按对象加载全部 8,018 个形状并逐面核对。577 台车辆及履带机械的 2,308 个名义支点，最大净距 5.70 厘米。支撑处地面均为推断或占位。</p></div>
    <div><h3>规整建筑</h3><p>两栋多跨厂房在 3.5 GHz 的设计链路中均找到镜面反射和檐口绕射。B045 假设金属屋面、砖墙拆分后，补偿关闭时目标绕射消失，开启后恢复。B020 本次未找到目标绕射。材料参数未实测，这些结果只验证路径。</p></div></div>
    <p class="caption">当前图像对应首轮装配。仍在处理存量建筑局部交叠、推断地表提前截断视线和剩余建筑的逐栋取舍。没有将两个阶段判为整体验收通过。</p></section>
    <section id="files"><p class="eyebrow">04　/　工程位置</p><h2>查看这个中间版本</h2>
    <p>实验室 Linux 主机上的 <code>{P}/outputs/v3/</code>。子目录 <code>stage1/场景名</code> 已覆盖七景，<code>stage2</code> 正在陆续生成。每景包括 <code>model.blend</code>、<code>rt/scene.xml</code> 和 <code>rt/manifest.json</code>。</p></section>'''
    page(out,sites,examples,'七景底座与厂房屋面实图','这是从可编辑工程直接渲染的首轮装配。拖动下方滑块查看同一位置的规整前后变化，或切换七景的证据来源。','开发版 · 两阶段仍在验收',[('底座场景','7 / 7'),('建筑主体','258'),('整车及履带机械','577'),('树冠','2,190')],body,'七景装配　·　V3',footer='2026.12.26　·　仅限本地阅读')
if __name__=='__main__':preview()
