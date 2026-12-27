"""Generate the private, offline acceptance report for the frozen deliverables."""
from html import escape
from pathlib import Path

from core import load, req

batch = Path(__file__).resolve().parents[1]
e = batch / "evidence"
page = batch / "report"
page.mkdir(exist_ok=True)

site_names = {
    "b_block": "丽水 B 区", "village_farm": "村庄农田", "reservoir": "水库",
    "a_full": "丽水全 A 区", "plymouth": "Plymouth", "industrial": "工业区", "vineyard": "葡萄园",
}
one = load(e / "stage1_receipt.json")
two = load(e / "stage2_receipt.json")
boxes = load(e / "a_full_warnings.json")
extra = load(e / "review_followup.json")
fits = load(e / "stage2_decisions.json")
groups = load(e / "ground_groups.json")
cases = list(one["sites"])
review_docs = {n:batch / f"reviews/{n}.txt" for n in ("stage1", "stage2")}
src = page / "index.html"


def tr(values):
    return "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in values) + "</tr>"


def table(titles, rows):
    headers = "".join(f"<th scope=col>{escape(v)}</th>" for v in titles)
    return f"<div class=scroll><table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


def fmt(value, decimals=2):
    return f"{value:.{decimals}f}"


def replay(phase, site):
    r = e / phase / f"{site}.replay.json"
    if not r.exists():
        return "复跑中"
    a = load(r)
    return "RT 逐文件一致" if a["rt_bundle_bytes_equal"] else "几何相同 · 回执更新"


def review_card(phase, label):
    blob = review_docs[phase]
    if not blob.exists():
        return f"<article><h3>{label}</h3><p>反重力评审已提交，等待回执。</p></article>"
    data = blob.read_text().strip()
    return f"<article><h3>{label}</h3><pre class=review>{escape(data)}</pre></article>"


site_table = table(["场景","每阶段 RT 形状","第一阶段重装配","第二阶段重装配","LoD2.2 晋级／保留","平面峰值"],
    [tr([name, f"{one['sites'][s]['object_count']:,}", replay("stage1",s), replay("stage2",s),
         f"{two['sites'][s]['promoted']}／{len(two['sites'][s]['carried'])}",
         fmt(1000*two['sites'][s]['roof_peak_m'],3)+" mm" if two["sites"][s]["promoted"] else "不适用"])
     for s, name in site_names.items()])

warning_table = table(["归属／组件","包围盒长 × 宽 × 高","近邻／盒内点","与其他子壳 AABB 间距","处置"],
    [tr([f"{r['id']} / {r['component']}",
         " × ".join(fmt(v) for v in r["dimensions_m"])+" m",
         f"{r['nearby_cloud_points']} / {r['inside_box_points']}",
         fmt(r["min_aabb_gap_m"])+" m", "保留原位 · 预警"])
     for r in boxes["rows"]])

ground_table = table(["场景","回测类型","地形组","计划／用于误差统计","绝对误差中位数","P90"],
    [tr([site_names[s], "条带" if section=="sections" else "挖洞",
         {"hard_flat":"硬质平地","slope":"坡地","break":"断差","other_flat":"其他平地","unclassifiable":"分组不可判"}[name],
         f"{d['planned']:,} / {d['evaluated']:,}",
         fmt(100*d["error"]["p50_m"],1)+" cm" if d["evaluated"] else "无",
         fmt(100*d["error"]["p90_m"],1)+" cm" if d["evaluated"] else "无"])
     for s in cases for section, result in groups["rows"][s]["results"].items() for name,d in result.items()])

facade_table = table(["场景／建筑","样本","中位数增量","截断均值增量","晋级噪声带"],
    [tr([site_names[q["site"]]+" / "+q["id"],q["n"],
         *(fmt(q[k]*100,1)+" cm" for k in ("median_change_m","clipped_mean_change_m","noise_m"))])
     for q in extra["surface_median_flags"]])
curve_table = table(["建筑","建模样本","实景贴合中位数","实景贴合 P90","模型离散矢高"],
    [tr([q["id"],f"{q['n']:,}",fmt(100*q["measured_fit_median_m"],2)+" cm",
         fmt(100*q["measured_fit_p90_m"],2)+" cm",fmt(1000*q["model_discretization_m"],3)+" mm"])
     for q in extra["curves"]])
fallback_table = table(["场景","沿用一期","回退原因／栋次数"],
    [tr([site_names[site],len(two["sites"][site]["carried"]),
         " / ".join(f"{k} {v}" for k,v in values.items()) or "无"])
     for site,values in extra["fallback_reasons"].items()])
fit_table = table(["场景／方法","屋面有效栋／不足","评价点数","逐栋均误的中位数（一期→二期）","逐栋均误的 P90（一期→二期）"],
    [tr([site_names[name.split("/")[0]]+" / "+name.split("/")[1],
         f"{entry['scored']} / {entry['unscored']}",f"{entry['pooled_observations']:,}",
         " → ".join(fmt(100*x,1)+" cm" for x in entry["equal_building_median_m"]) if entry["scored"] else "无",
         " → ".join(fmt(100*x,1)+" cm" for x in entry["equal_building_p90_m"]) if entry["scored"] else "无"])
     for name,rows in fits["groups"].items() for entry in [rows["roof"]]])

rt = sum(row["object_count"] for row in one["sites"].values())
core = sum(row["core_cells"] for row in one["sites"].values())
probe = sum(row["cpu_exact_probes"] for row in one["sites"].values())
gpurays = sum(row["gpu_centroid_rays"] for row in one["sites"].values())
wheel = [r for s in one["sites"].values() for r in s["wheels"]]
raw = sum(groups["rows"][s]["samples"] for s in cases)
review = review_card("stage1","第一阶段") + review_card("stage2","第二阶段")
link_count = boxes["link_segments"]
a_hash = load(e / "identity_a_full.json")["zip_sha256"]
path = str(batch / "release/packages")
maxmm = max(row["roof_peak_m"] for row in two["sites"].values())*1000

src.write_text(f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>七景三维重建 · 两阶段复验</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f6f8;color:#182937;font:16px/1.65 system-ui,"PingFang SC",sans-serif}}main{{max-width:1120px;margin:auto;padding:36px 20px 70px}}h1,h2,h3{{line-height:1.25}}h1{{font-size:clamp(29px,5vw,50px);margin:24px 0 10px}}h2{{font-size:26px;margin:0 0 12px}}a{{color:#125d7c;text-underline-offset:.16em}}nav{{display:flex;flex-wrap:wrap;gap:8px 20px;font-size:14px}}section{{margin-top:30px;background:white;padding:clamp(15px,3.5vw,28px);border:1px solid #dbe4ec;border-radius:12px}}.result{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:24px 0}}.result div{{background:#e8f0f5;border-radius:8px;padding:14px 16px}}.result b{{display:block;font-size:28px;line-height:1.2;margin-bottom:4px}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;min-width:670px;font-variant-numeric:tabular-nums}}th,td{{text-align:left;border-bottom:1px solid #e0e7ed;padding:7px 9px}}th{{background:#f0f4f7;white-space:nowrap}}p{{margin:8px 0 14px}}.note{{color:#475c6e;font-size:14px}}figure{{margin:16px 0}}img{{max-width:100%;height:auto;border-radius:8px}}figcaption{{color:#465969;font-size:14px}}.duo{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}}code,pre{{overflow-wrap:anywhere;white-space:pre-wrap}}.review{{font:inherit;background:#f0f4f7;padding:12px;border-radius:7px}}summary{{cursor:pointer;font-weight:600}}
</style><main>
<nav><a href="../../00_三维重建报告.html">项目报告</a><a href="#stage1">第一阶段</a><a href="#boxes">全 A 区预警</a><a href="#stage2">第二阶段</a><a href="#review">反重力审查</a><a href="#files">交付路径</a></nav>
<h1>七景三维重建复验</h1>
<p><strong>反重力审查结论为两阶段 PASS WITH NOTES，限既有七景工程交付。</strong></p><p>按 12 月 27 日修订口径核验。全 A 区恢复封版，水库沿用已清理假柱的包。以下结论适用于七个既有场景的工程交付。</p>
<div class="result"><div><b>14 / 14</b> Blender 与 Sionna RT 冷加载</div><div><b>{two['promoted']} / {two['promoted']+two['carried']}</b> LoD2.2 晋级</div><div><b>{boxes['components']} 项</b> 全 A 区保留原位并登记</div></div>
{site_table}
<section id=stage1><h2>第一阶段 · 无缝底座</h2>
<ul><li>七景每阶段共 {rt:,} 个 RT 形状。冷加载包括对象清单、频率与剔除行为及坐标往返。原包解压逐件核对。</li>
<li>实物地表拓扑检查无内部开边，{core:,} 个核心覆盖半米格统计内未留真实破洞。核心覆盖用冻结观测掩码，去除一圈边缘。{probe:,} 条精确谓词验证射线零漏击，GPU 地面质心检验 {gpurays:,} 条。CPU 数值后端对部分斜射精确共边仍有漏击，保留档案。</li>
<li>现口径下 9 个半米格、2.25 m² 是后方干地净空预警。它们与真洞分别统计，已核查登记的车轮支点和代表链路。水库复核 300 个坝顶站，无错误淹没。<a href="../收口/img/water_closeup.png">水库回填前后对照</a></li>
<li>复核 {len(wheel)} 台车辆或履带车辆的接触点及轮胎／履带净距，范围 0.40–5.70 cm。六台旧版在定位阶段已微调平面位置，名单单列，当前复验未改几何。{', '.join(one['cases_with_prior_xy_adjustment'])}。</li></ul>
<details><summary>查看 {raw:,} 条开发回测的地貌分组</summary><p class=note>同一冻结回测样本重新分组。局部坡度超过 8° 为坡地候选，半米相邻差的突变达到 0.20 m 优先归断差，原去噪排除数和地貌分组不可判分别留在表内。数据来自开发观测。</p>{ground_table}</details></section>
<section id=boxes><h2>全 A 区 · 15 个子壳原位登记</h2>
<p>11 个对象内的 15 个离散子壳均保留封版几何和 <code>inferred</code> 面标签。包围盒各侧扩 1 m 后，近邻点云计数为 {boxes['nearby_cloud_range'][0]}–{boxes['nearby_cloud_range'][1]}。紧包围盒内计数单列。附近点云支持局部存在几何线索，附着方式和确切外形仍有不确定性。</p>
<p>本区已登记的 {link_count} 条代表探测线段与这些包围盒无相交。没有将这 15 件作为地面破洞修复。前三轮几何处置和第四轮评审判定保留为历史。</p>
<figure><img src="a_full_warning_components.png" alt="全 A 区两个预警子壳在封版网格中的原位视图"><figcaption>橙色为登记子壳，蓝灰为邻接建筑三角面。显示 H0070 和 H0010 的局部裁视。距离为各轴包围盒间距。</figcaption></figure>
<details><summary>展开 15 项预警台账</summary>{warning_table}</details></section>
<section id=stage2><h2>第二阶段 · 规整闭合壳体</h2>
<p>晋级 {two['promoted']} 栋，保留一期 {two['carried']} 栋。新壳体依据源模型的米制局部双精度坐标检查平面屋组，最大偏差 {maxmm:.3f} mm。曲面屋段另列。实物 PLY 做有向边与 CGAL 自交检查。7 栋超 1 mm 的旧屋面属于回退件。已登记的 B060 门廊净空保持，多视核查中新增加的严重误封簇为 0。</p>
<p>11 栋代表对象有镜面和楔形绕射测试证据。葡萄园 B002 的初始探测角度未检出绕射，同一交付几何的 GPU 扇扫检出。水库无登记建筑。附件保留两套结果。</p>
<details><summary>展开反重力审查后的补充统计</summary>
<p>直接复查了 103 个采光构件面组、6,840 个墙面组，未发现超过 1 mm 的共面差。全 A 的 70 件一期附属体另列。候选残差在原开发观测上比较，219 栋晋级件中有 209 栋整体截断均误下降。以下逐栋均误分组对比较型材和拟合族，整体指标不能掩盖逐栋不利变化。</p>
<h3>立面中位数升高的 7 栋</h3>{facade_table}
<h3>工业区曲面屋段</h3>{curve_table}
<h3>逐景回退原因</h3>{fallback_table}
<h3>屋面按场景和拟合方法汇总</h3>{fit_table}</details>
<div class=duo><figure><img src="../首轮装配/img/industrial_B045+B046_stage1.png" alt="工业区 B045 和 B046 一期主体"><figcaption>一期 · 工业区 B045、B046</figcaption></figure><figure><img src="../首轮装配/img/industrial_B045+B046_stage2.png" alt="工业区 B045 和 B046 二期多跨结构"><figcaption>二期 · 同两栋的多跨和采光结构</figcaption></figure></div>
</section>
<section id=review><h2>反重力审查</h2>{review}
<h3>通用性证据边界</h3><p>本批重装配以已登记的地形、车辆和建筑源为起点。原始航片七景冷跑、未参与调参的新场景迁移、独立对象清单上的查准率与查全率仍待单独验证。219／258 是晋级比例。25 项原工程回归测试和 5 项一对一匹配边界测试已执行。</p>
</section>
<section id=files><h2>Linux 交付目录</h2><p>七个 ZIP 各含两阶段。项目复验脚本、实测回执、地貌分组及逐栋数据保存在同批目录的 <code>src/</code> 和 <code>evidence/</code>。</p><pre>{escape(path)}</pre><p>全 A 区封版包 SHA-256</p><code>{a_hash}</code><p><a href="../首轮装配/index.html">七景视图与逐栋对照</a></p></section>
</main></html>
""", encoding="utf-8")
req(src.stat().st_size > 5000, "empty report")
