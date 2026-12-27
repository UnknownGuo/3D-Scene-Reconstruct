"""Create the local, image-linked results page and evidence receipt."""
from collections import Counter
from html import escape
import json
import shutil
import sys
from pathlib import Path

from inputs import ROOT, CASE_KEYS, cameras, read, save, sha

ARMS=("G0","G1","G2","G3")
LABELS=dict(G0="旧 V4 重评",G1="旧候选迁入新版",G2="新版＋多视融合",G3="G2＋受控审校")
KEYS=("tp","fp","fn","strict_tp","seats_checked","seats_flagged","verified_cut_matches")

def summarize(rows):
    d={k:sum(p[k] for p in rows) for k in KEYS}
    d["f1"]=2*d["tp"]/max(1,2*d["tp"]+d["fp"]+d["fn"])
    return d

def results(score_root):
    score=read(score_root/"results.json")
    table=score["buildings"]
    pair=[p for p in table if p["key"]!="a_full/B001" and p["status"]=="scoreable"]
    present=tuple(a for a in ARMS if any(p["arm"]==a and p["status"]=="scoreable" for p in table))
    totals={x:summarize([p for p in pair if p["arm"]==x]) for x in present}
    per_family={}
    for kind in ("roof","wall"):
        per_family[kind]={}
        for a in present:
            rows=[r for r in score["regions"] if r["type"]==kind and r["arm"]==a and r["key"]!="a_full/B001"]
            tp,fp,fn,hard=(sum(r[k] for r in rows) for k in ("tp","fp","fn","strict_tp"))
            per_family[kind][a]=dict(tp=tp,fp=fp,fn=fn,strict_tp=hard,f1=2*tp/max(1,2*tp+fp+fn))
    all_new={x:summarize([p for p in table if p["arm"]==x and p["status"]=="scoreable"]) for x in present if x=="G2" or x.startswith("G3")}
    ref=read(ROOT/"reference/windows_and_equipment.json")
    checks=[]
    for row in table:
        k=row["key"]
        a=row["arm"]
        if row["status"]=="not_applicable":
            continue
        folder=ROOT/"results"/k/a
        proof=read(folder/"reopen.json")
        if proof["blend_sha"]!=sha(folder/"candidate.blend") or proof["parts"]<0:
            raise ValueError("unverified Blender")
        if a!="G0" and not row["baseline_mesh_protected"]:
            raise ValueError(f"{k} {a} changed protected shell")
        checks.append(dict(key=k,arm=a,result_sha=sha(folder/"result.json"),**proof))
    previous=read(ROOT/"inputs/frozen.json")
    for k,v in previous["cases"].items():
        path=ROOT/"inputs"/k
        assert v["frames_sha"]==sha(path/"frames.json")
        for row in read(path/"frames.json")["frames"]:
            if sha(path/row["file"])!=row["sha"]:
                raise ValueError(f"{k} primary image crop drift")
    actions=Counter()
    for row in table:
        if row["arm"].startswith("G3"):
            for x in row["metadata"]["actions"]:
                actions[x["status"]]+=1
    receipt=dict(shared_five=totals, matched_five_by_family=per_family, all_six_g2_g3=all_new, inputs=previous, model=next((r["metadata"]["model"] for r in table if r["arm"].startswith("G3")),None), actions=actions, validated_blends=checks,
                 target_count=sum(len(p["items"]) for rows in ref["cases"].values() for p in rows),
                 visual_regions=sum(len(rows) for rows in ref["cases"].values()),
                 source={p.name:sha(p) for p in sorted((ROOT/"src").glob("*.py"))},
                 experiment_reference_sha=score["reference_sha"],stage2_sealed_packages=(ROOT/"logs/p12_packages_sha256.log").read_text().splitlines())
    save(score_root/"receipt.json",receipt)
    return score,receipt

def report(score,receipt,score_root,out):
    out.mkdir(exist_ok=True)
    img=out/"images"
    img.mkdir(exist_ok=True)
    for f in (score_root/"images").glob("*.jpg"):
        shutil.copyfile(f,img/f.name)
    parts=[]
    for key in CASE_KEYS:
        tag=key.replace("/","_")
        relevant=[r for r in score["buildings"] if r["key"]==key]
        parts.append(f'<section id="{tag}"><h2>{key}</h2><div class="scroll"><table><thead><tr><th>组别</th><th>命中 / 误建 / 漏建</th><th>F1</th><th>严格命中</th><th>真洞命中</th><th>支点或净空预警</th><th>场景构件</th></tr></thead><tbody>')
        for q in relevant:
            group=q["arm"]
            if q["status"]=="not_applicable":
                parts.append(f'<tr><td>{group} {LABELS[group]}</td><td colspan="6">旧 V4 未覆盖</td></tr>')
                continue
            parts.append(f'<tr><td>{group} {LABELS[group]}</td><td>{q["tp"]} / {q["fp"]} / {q["fn"]}</td><td>{q["f1"]:.1%}</td><td>{q["strict_tp"]}</td><td>{q["verified_cut_matches"]}</td><td>{q["seats_flagged"]} / {q["seats_checked"]}</td><td>{q["object_count"]}</td></tr>')
        parts.append("</tbody></table></div>")
        regions=sorted({q["region"] for q in score["regions"] if q["key"]==key})
        for i in regions:
            case_regions=[q for q in score["regions"] if q["key"]==key and q["region"]==i]
            frame=case_regions[0]["frame"]
            sz=case_regions[0]["truth"]
            parts.append(f'<details {"open" if i==1 else ""}><summary>开发航片 {frame} · 固定区域 {i} · {sz} 个参照物</summary><div class="proof">')
            for q in case_regions:
                f=f'{tag}_{q["arm"]}_{i}.jpg'
                parts.append(f'<figure><a href="images/{f}"><img src="images/{f}" alt="{key} {q["arm"]} 同机位对照" loading="lazy"></a><figcaption>{q["arm"]} {LABELS[q["arm"]]} · {q["tp"]} 命中，{q["fp"]} 误建，{q["fn"]} 漏建</figcaption></figure>')
            parts.append("</div></details>")
        parts.append("</section>")
    body="".join(parts)
    overall=[]
    for label,key_ in (("共同五栋","shared_five"),("六栋 · 新入口","all_six_g2_g3")):
        for arm, r in receipt[key_].items():
            overall.append(f'<tr><td>{label}</td><td>{arm} {LABELS[arm]}</td><td>{r["tp"]}</td><td>{r["fp"]}</td><td>{r["fn"]}</td><td>{r["f1"]:.1%}</td><td>{r["strict_tp"]}</td><td>{r["verified_cut_matches"]}</td><td>{r["seats_flagged"]} / {r["seats_checked"]}</td></tr>')
    overall="".join(overall)
    links="".join(f'<a href="#{k.replace("/","_")}">{k}</a>' for k in CASE_KEYS)
    stage_note="" if receipt["model"] else "第四组提案和独立复审尚未完成。"
    if out.name=="report_preview":
        stage_note="第四组为已看过开发对照结果的 Codex 预演。反重力同机位审校和独立复审仍待完成。"
    assess=out/"进展与决定.md"
    if assess.is_file():
        reviewed='<p><a href="进展与决定.md">反重力复审结论与全量运行决定</a></p>'
    else:
        reviewed=""
    html=f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LoD3 六栋四组对照</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f8faf8;color:#1d2927;font-family:system-ui,sans-serif;line-height:1.65}}
main{{max-width:1120px;margin:0 auto;padding:34px 22px 60px}}
h1{{margin:0 0 8px;font-size:clamp(1.65rem,3vw,2.65rem);line-height:1.2}}
h2{{margin-top:0}} section{{background:#fff;border:1px solid #d4dfdb;border-radius:10px;padding:20px;margin:24px 0}}
nav{{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}} a{{color:#086550}}
nav a{{background:#e6f0ed;border-radius:6px;padding:5px 9px;text-decoration:none}}
.scroll{{overflow-x:auto}} table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:.91rem}}
td,th{{border-bottom:1px solid #dbe5e1;padding:8px 11px;text-align:left}} th{{background:#eef4f1}}
.proof{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:12px}}
figure{{margin:0;border:1px solid #dce5e1;border-radius:6px;padding:7px}} img{{display:block;max-width:100%;margin:0 auto}}
figcaption{{font-size:.85rem;margin-top:6px}} details{{margin-top:15px}} summary{{cursor:pointer;font-weight:600}}
</style>
<main>
<h1>LoD3 六栋四组对照</h1>
<p>现行 LoD2.2 封版宿主 · 同一批开发航片 · {receipt["visual_regions"]} 个固定区域 · {receipt["target_count"]} 个可见参照构件 · {len(receipt["validated_blends"])} 个候选 Blender 文件已重开</p>
{reviewed}
<p>{stage_note}</p>
<nav aria-label="楼栋">{links}</nav>
<section><h2>共同样本与新增楼型</h2><div class="scroll"><table><thead><tr><th>样本</th><th>组别</th><th>命中</th><th>误建</th><th>漏建</th><th>F1</th><th>严格命中</th><th>真洞命中</th><th>支点或净空预警</th></tr></thead><tbody>{overall}</tbody></table></div>
<p>同一构件组按类别和同机位边界一对一匹配。主口径 IoU 为屋顶 0.20、立面 0.27，另报 IoU ≥0.50 的严格命中。左图黄框为开发图人工目读参照，右图绿色为匹配，红色为未匹配，青色边界为统计区。支点与净空数以同一版 LoD2.2 为参考。</p>
<p>参照由有限开发视图目读，统计仅适用于图示局部。全 A 区 B001 不在旧 V4，G0/G1 保留缺项。新增构件的厚度和内部构造仍包含建筑先验。</p>
</section>
{body}</main>
</html>"""
    (out/"index.html").write_text(html,encoding="utf-8")

if __name__=="__main__":
    preview=sys.argv[1:]==["preview"]
    if preview:
        ARMS=("G0","G1","G2","G3_preview")
        LABELS["G3_preview"]="G3 备选预演 · Codex 非盲"
    score_root=ROOT/("score_preview" if preview else "score")
    out=ROOT/("report_preview" if preview else "report")
    s,r=results(score_root)
    report(s,r,score_root,out)
    print(json.dumps({k:v for k,v in r.items() if k not in ("source","inputs","validated_blends")},ensure_ascii=False,indent=2))
