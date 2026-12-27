"""Build the private HTML report from verified scene summaries."""
from html import escape
import json
from pathlib import Path
import sys

SITES={'a_full':'全 A 区','b_block':'丽水 B 区','village_farm':'丽水村庄农田',
       'reservoir':'丽水水库','plymouth':'Plymouth','industrial':'意大利工业区','vineyard':'意大利葡萄园'}


def fig(name, caption):
    return f'<figure><a href="assets/{name}"><img src="assets/{name}" alt="{escape(caption)}" loading="lazy"></a><figcaption>{escape(caption)}</figcaption></figure>'


def report(rows):
    n0=sum(d['terrain']['faces_before'] for d in rows.values())
    n1=sum(d['terrain']['faces_after'] for d in rows.values())
    risers=sum(d['terrain']['dry_riser_faces_exact'] for d in rows.values())
    protected=sum(d['terrain']['protected_top_faces_exact'] for d in rows.values())
    previous=sum(d['frozen_mib'] for d in rows.values())
    slim=sum(d['terrain_candidate_mib'] for d in rows.values())
    full=sum(d['display_candidate_mib'] for d in rows.values())
    trees=sum(d['trees']['upgraded'] for d in rows.values())
    trees_base=sum(d['trees']['source_count'] for d in rows.values())
    roofs=sum(d['buildings']['status'].get('evidence_backed_candidate',0) for d in rows.values())
    links=[x for d in rows.values() for x in d['links']]
    passed=sum(x['candidate'] for x in links)
    water=sum(d['water_link']=='pass' for d in rows.values())
    table=''
    for ident,name in SITES.items():
        d=rows[ident]
        t=d['terrain']
        b=d['buildings']
        a=d['trees']
        def small(s,v):
            return f'{s:,} → {v:,}'
        mat_desc='、'.join(f"{n} {b['material_types'][k]}" for k,n in (('tile','瓦'),('roof_metal','金属')) if b['material_types'][k]) or '无晋级'
        link_count=sum(x['candidate'] for x in d['links'])
        table += f"""<tr><th scope="row">{name}<small>{ident}</small></th>
        <td>{small(t['faces_before'],t['faces_after'])}</td>
        <td>{d['frozen_mib']:.2f} → {d['terrain_candidate_mib']:.2f} → {d['display_candidate_mib']:.2f}</td>
        <td>{a['upgraded']} / {a['source_count']}</td><td>{mat_desc}<small>{b['source_count']} 栋基线</small></td>
        <td>{link_count} / {len(d['links']) if d['links'] else '0'}<small>{'水面镜反通过' if d['water_link']=='pass' else '无水面样点'}</small></td></tr>"""
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LoD2.2–2.3 第二阶段首轮实施</title>
<style>
:root {{color-scheme:light;--ink:#243433;--sub:#53615e;--key:#17665b;--line:#cad6d1;--page:#f7f8f4;--white:#fff}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--page);color:var(--ink);font:16px/1.72 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}}
main{{width:min(1090px,100% - 40px);margin:0 auto;padding:32px 0 64px}}a{{color:var(--key);text-underline-offset:3px}}nav{{display:flex;flex-wrap:wrap;gap:18px;border-bottom:1px solid var(--line);padding-bottom:14px}}
h1{{font-size:clamp(28px,5vw,45px);line-height:1.2;letter-spacing:.015em;margin:28px 0 14px}}h2{{line-height:1.35;margin-top:0}}h3{{margin-bottom:6px}}section{{border-top:1px solid var(--line);margin-top:30px;padding-top:24px}}
p,ul{{margin:8px 0 14px}}.status{{border-left:4px solid var(--key);background:#eaf2ed;padding:11px 14px}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:18px 0}}.metric{{padding:14px;background:var(--white);border:1px solid var(--line)}}.metric strong{{display:block;font-size:24px}}
figure{{margin:14px 0 20px}}figure img{{display:block;width:100%;height:auto;border:1px solid var(--line);background:var(--white)}}figcaption,small{{color:var(--sub);font-size:.88em}}small{{display:block}}figcaption{{margin-top:7px}}
.gallery{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}}.table-scroll{{overflow:auto;border:1px solid var(--line)}}table{{border-collapse:collapse;min-width:760px;width:100%;font-size:14px}}th,td{{text-align:left;padding:10px 12px;border-bottom:1px solid var(--line);vertical-align:top}}thead{{background:#e7efeb}}tbody{{background:white}}
details{{margin:13px 0}}summary{{color:var(--key);cursor:pointer;font-weight:600}}code{{overflow-wrap:anywhere;font-size:.87em}}
@media(max-width:760px){{.grid,.gallery{{grid-template-columns:1fr}}main{{width:calc(100% - 24px);padding-top:20px}}}}
</style>
<main>
<nav><a href="../00_三维重建报告.html">返回报告总览</a><a href="#results">七景结果</a><a href="#evidence">对照图</a><a href="#scope">验收状态</a></nav>
<h1>LoD2.2–2.3 第二阶段首轮实施</h1>
<p>2026 年 12 月 27 日 · 七景第五轮封版的独立开发分支</p>
<p class="status">七景已生成可冷打开的工程候选。地形、展示装配和部分屋面材质已落地，现行第二阶段整体仍待验收。</p>
<div class="grid">
<div class="metric"><strong>{100*(1-n1/n0):.1f}%</strong>七景地形减面</div>
<div class="metric"><strong>{trees:,} / {trees_base:,}</strong>自然树冠候选</div>
<div class="metric"><strong>{roofs} / 258</strong>有多视证据的屋面材质候选</div>
</div>
<section id="results"><h2>七景结果</h2>
<p>地形由 {n0:,} 面减至 {n1:,} 面。下表的体积依次为第五轮封版、地形规整与去重工程、再加树冠与建筑材质的展示工程。七景合计 {previous:.2f} → {slim:.2f} → {full:.2f} MiB。</p>
<div class="table-scroll" tabindex="0" aria-label="七景逐景结果"><table>
<thead><tr><th scope="col">场景</th><th scope="col">地形三角面</th><th scope="col">Blender 体积 MiB</th><th scope="col">树冠候选 / 基线</th><th scope="col">屋面材质候选</th><th scope="col">固定屋面与檐口链路</th></tr></thead>
<tbody>{table}</tbody></table></div>
<ul>
<li>保留 {risers:,} 个干地断差三角面和 {protected:,} 个受保护的地面顶面。七景内部开边和非流形边计数为零。地形在空输出目录重跑，七份几何和属性文件摘要一致。</li>
<li>整合版默认 RT 保持建筑焊接与原有树冠电磁包络。三景可另加载屋面分材变体。两栋金属屋面试验中，焊接与分材使用同一镜面点，两组随机种子均达到指定反射点与路程误差要求。分材檐口绕射未签收。</li>
<li>七景 Blender 5.2.2 和默认 Sionna RT 2.2.0 冷打开已检查。五处存在合适内水面的场景，{water} 条固定水面镜反链路通过。固定屋面与檐口链路 {passed}/{len(links)}，村庄 B060 的两条探针在对照和候选都失败。未观察到原本通过的探针退化，结果限于这些工程探针。</li>
</ul></section>
<section id="evidence"><h2>对照图</h2>
{fig('boundaries.png','同尺度平面图。蓝色为水面，灰色为沥青，深色线为矢量边界。保护范围和若干短折仍可见，图中没有进行独立航测边界验收。')}
{fig('shading_comparison.png','相同几何与视角的着色试验。连续斜坡用平滑法向，水面保持平直，陡折按角度标硬边。该图只对比法向策略。')}
{fig('tree_comparison.png','丽水 B 区同机位树冠。旧树冠与下载模具派生的展示候选，落位继承既有树木；冠型与树种未实测确认。')}
<div class="gallery">
{fig('roof_tile.jpg','葡萄园瓦屋面。照片上的轮廓和着色区对应被选中参与材质更新的实际三角面。')}
{fig('roof_metal.jpg','工业区金属板屋面。只更新通过多视支撑的局部，未确认的采光带沿用原代理材质。')}
</div>
</section>
<section id="scope"><h2>验收状态与范围</h2>
<p>本轮地形从七景冻结表面起步。轮廓平滑覆盖静水岸线和沥青边界的部分区段，自适应约束三角化用于可安全减面的区域。原有硬断差、关键对象支撑和水库上一轮已清理的底座均作为约束。全域地类边界、静水植被、浅滩与完整视线分母尚待重新核验。</p>
<p>材料分类来自开发期航片定性观察与多视深度交叉定位。整个分母中，19 栋有候选，232 栋仍未分类，6 栋有可见线索但无法定材，1 栋证据不足回退。当前分材电参是工程代理值。新增加的实物玻璃、阳台、外围栏、路灯、其它设施和共轴管廊等待可靠定位，屋面平面性和建筑逐栋全域验收仍待补齐。</p>
<p>树冠用 <a href="https://polyhaven.com/a/tree_small_02">Poly Haven 树木模型</a>拆取清洗后的共享模具。落位和冠下净空通过后才替换展示候选，冠下最低通过值约 2.0 m。RT 维持原树冠及树干几何，线上检索、下载、许可记录和缓存接口已用树模具和街灯模具完成下载回放。其他设施类别的检索及安装效果尚未验收。</p>
<p>本轮无需调用 <code>pi</code> 的定性接口，外部 VLM 调用为 0。5090 已有显存占用，本轮工程和 RT 检查使用 Linux。尚未做从原始航片开始的全流程复跑、独立陌生场景迁移、一对一独立参考分母和高配工作站帧率测试。</p>
<details><summary>工程文件与回放入口</summary>
<p>实验室工程根目录 <code>pipeline/pilots/stage2-fullscene-20261227/</code>。<code>integrated/&lt;site&gt;/model.blend</code> 为完整展示候选，<code>rt/scene.xml</code> 为默认焊接 RT。三景另有 <code>rt_material_split/scene.xml</code> 可做分材试验。<code>candidate_v2/</code> 为无树冠和材质覆盖的地形与去重对照。数据保存在实验室主机。</p>
<p><code>terrain/run.sh</code> 生成地形，<code>replay_v2.sh</code> 重建地形及轻量工程，<code>integrate.sh</code> 装配树冠与材质。逐景清单、回退原因、冷开实测和镜面探针见工程目录中的 JSON。第五轮封版继续可用。</p>
</details>
</section>
</main></html>"""


if __name__=='__main__':
    input_path,output_path = map(Path,sys.argv[1:])
    output_path.write_text(report(json.loads(input_path.read_text())),encoding='utf8')
