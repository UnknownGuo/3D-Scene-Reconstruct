#!/usr/bin/env python3
"""
丽水三维重建项目进展图谱构建与发布脚本。

职责：
1. 读取 docs/progress_tree.json、docs/进展章节/*.md 与 docs/全A运行记录.md；
2. 校验所有节点正文、配图文件与学者文风约束（正文不含裸 JSON/CSV 链与运维噪音）；
3. 生成 LangGraph 风格单页交互网页：
   - 云端部署目录：docs/site/dist/（index.html + figures/ + _headers + robots.txt）
   - 本地离线副本：docs/丽水三维重建_进展图谱.html
   - 连续阅读报告：docs/丽水三维重建_研究进展报告.md
4. 传入 --deploy 时调用 cf CLI 发布至 Cloudflare Workers Static Assets（3d.mingqiguo.com）。
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


DOCS_DIR = Path(__file__).resolve().parent
TREE_JSON = DOCS_DIR / "progress_tree.json"
FIGURES_SRC = DOCS_DIR / "assets" / "figures"
WEB_FIGURES = json.loads((DOCS_DIR / "maintenance/web_figures.json").read_text(encoding="utf-8"))
LIVE_QUEUE_MD = DOCS_DIR / "全A运行记录.md"
SITE_DIR = DOCS_DIR / "site"
DIST_DIR = SITE_DIR / "dist"
LOCAL_HTML = DOCS_DIR / "丽水三维重建_进展图谱.html"
MERGED_MD = DOCS_DIR / "丽水三维重建_研究进展报告.md"

# Only these reviewed, cropped web samples and their common renderer are publishable.
PREVIEWS = {
    "l1.html": "c2029363a88342353b8ad4dca207d3375a6ab48394698540917b6fa354ccc27f",
    "street.html": "d601135f36f8ce53468dac710f2eba69a8564c5ad2a8ef63c3d726b04fb631c7",
    "view-mesh.js": "ad9a49fda029e6bb3829e6faec7da03483fefb390bbbb01f740dfa3084fe9994",
}


def preview_size(name: str) -> int:
    root = DOCS_DIR / "assets"
    return ((root / name).stat().st_size + (root / "view-mesh.js").stat().st_size + 1023) // 1024


SEMANTIC_LEGEND_FILES = {
    "fig_2b_semantic_street.png",
    "fig_3a_l2_blocks.png",
    "fig_3e_top_e.png",
    "fig_3e_top_ec.png",
    "fig_3b_span.png",
}

SEMANTIC_LEGEND_HTML = """
<div class="semantic-legend" aria-label="七类宏观语义固定配色图例">
  <span class="leg-title">七类配色图例</span>
  <span class="leg-item"><i style="background:#dc3c3c"></i>建筑</span>
  <span class="leg-item"><i style="background:#78787d"></i>道路与铺装</span>
  <span class="leg-item"><i style="background:#288c3c"></i>乔灌木</span>
  <span class="leg-item"><i style="background:#6ec86e"></i>草地</span>
  <span class="leg-item"><i style="background:#967850"></i>裸土</span>
  <span class="leg-item"><i style="background:#3c6ec8"></i>水体</span>
  <span class="leg-item"><i style="background:#fad23c"></i>车辆</span>
  <span class="leg-item"><i style="background:#000000"></i>有网格未判定</span>
  <span class="leg-item"><i style="background:#ffffff;border:1px solid #cbd5e1"></i>无网格</span>
</div>
""".strip()

FORBIDDEN_PROSE_PATTERNS = [
    (re.compile(r"\]\([^)]+\.(?:json|csv)\)", re.I), "正文含裸露 JSON/CSV 文件链接"),
    (re.compile(r"\bHermes\b", re.I), "正文含 Agent 会话交接词 Hermes"),
    (re.compile(r"audit/t01-r2"), "正文含内部 Git 分支名"),
    (re.compile(r"体检\s*RTK|包饺子|白嫖|滚雪球|一锅端"), "正文含不规范口语比喻"),
]


def strip_annotations(text: str) -> str:
    """移除 Margin Annotations 的空 span 标签，保留纯文本。"""
    return re.sub(r"<span\s+class=\"ann-[se]\"[^>]*></span>", "", text)


def strip_wikilinks(text: str) -> str:
    """将 Obsidian [[target|label]] 或 [[target]] 转为可读文字。"""
    def repl(m: re.Match[str]) -> str:
        inner = m.group(1)
        if "|" in inner:
            return inner.split("|", 1)[1].replace("\\", "")
        return inner
    return re.sub(r"\[\[([^\]]+)\]\]", repl, text)


def parse_live_queue() -> dict[str, Any]:
    """解析 docs/全A运行记录.md 的最新进度、时间戳和队列明细。"""
    info: dict[str, Any] = {
        "headline": "几何深度计算状态待同步",
        "percent": None,
        "detail": "",
        "timestamp": "未记录",
        "rows": [],
    }
    if not LIVE_QUEUE_MD.exists():
        return info

    raw = LIVE_QUEUE_MD.read_text(encoding="utf-8")
    # 剔除 ann-guide 注释块
    raw = re.sub(r"<!--\s*ann-guide:start.*?ann-guide:end\s*-->", "", raw, flags=re.S)
    marks=re.findall(r'<!-- coarse-steps (\{[^\n]+\}) -->',raw)
    if len(marks)>1: raise ValueError("duplicate stage snapshot")
    info['steps']=json.loads(marks[0]) if marks else {}
    lines = [ln.rstrip() for ln in raw.splitlines()]

    for i, ln in enumerate(lines[:12]):
        clean = strip_wikilinks(strip_annotations(ln)).strip()
        header = re.fullmatch(r"\*\*(.+?)\*\*", clean)
        if header:
            info["headline"] = re.sub(r"\s+", " ", header[1]).strip()
            m_pct = re.search(r"(\d+(?:\.\d+)?)%", header[1])
            if m_pct:
                info["percent"] = float(m_pct[1])
            if i+1 < len(lines):
                info["detail"] = strip_annotations(lines[i+1]).strip()
        m_ts = re.search(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}\s*上海时间)", clean)
        if m_ts:
            info["timestamp"] = m_ts.group(1)

    in_table = False
    for ln in lines:
        if ln.startswith("|") and "作业" in ln and "状态" in ln:
            in_table = True
            continue
        if in_table:
            if not ln.startswith("|"):
                break
            if re.match(r"^\|\s*[-:]+", ln):
                continue
            parts = [p.strip() for p in strip_wikilinks(strip_annotations(ln)).strip().strip("|").split("|")]
            if len(parts) >= 4:
                info["rows"].append({
                    "branch": parts[0].replace("\\", ""),
                    "task": parts[1],
                    "status": parts[2],
                    "note": parts[3],
                })
    return info


def link_snapshot(nodes, queue):
    """Map process receipts to work steps. Never infer an acceptance verdict."""
    by_id = {n["id"]: n for n in nodes}
    if len(by_id) != len(nodes):
        raise ValueError("duplicate node")
    seen=set()
    def visit(nid, active):
        if nid in active or nid not in by_id:
            raise ValueError(f"invalid dependency: {nid}")
        if nid in seen:
            return
        for parent in by_id[nid].get("requires", []):
            visit(parent,active|{nid})
        seen.add(nid)
    for nid in by_id:
        visit(nid,set())
    rows={r["branch"]:r for r in queue["rows"]}
    if len(rows)!=len(queue["rows"]) or set(rows)-set(by_id):
        raise ValueError("unbound or duplicate work step in queue")
    current=[]
    for nid,row in rows.items():
        n=by_id[nid]
        n["job"]=row
        status=row["status"]
        if status=="已跑完":
            n.update(status="done",statusText=n.get("verifiedText","执行结束"))
        elif status=="执行中":
            n.update(status="active",statusText="执行中")
            current.append(nid)
        elif status!="等待":
            n.update(status="risk",statusText="受阻" if status=="受阻" else "需核查")
    geo=by_id["3B-03"]
    if queue["percent"] is not None and geo["status"]=="active":
        geo["statusText"]=f"{queue['percent']:.1f}%"
    if geo["status"]=="done":
        by_id["3B-04"].update(status="done",statusText="逐图核验结束")
    if queue["headline"].startswith("深度与法线逐图校验"):
        geo.update(status="done",statusText="1,175 对")
        by_id["3B-04"].update(status="active",statusText="执行中")
        current=["3B-04"]
    for nid,prior,text in [("3B-06","3B-07","去重结束"),("3E-03","3E-02","分栋结束"),("3D-01","3E-04","坐标检查结束")]:
        if by_id[prior]["status"]=="done":
            by_id[nid].update(status="done",statusText=text)
    sub=queue.get("steps",{})
    if sub:
        if not (0 <= sub["parts"] <= 7 and 0 <= sub["voted"] <= 1175):
            raise ValueError("invalid stage counts")
        if by_id["3B-05"]["status"]=="active":
            by_id["3B-05"]["statusText"]=f'{sub["parts"]} / 7 组'
        if by_id["3B-07"]["status"]=="active":
            if not sub["surface"]:
                current=["3B-06"]+[i for i in current if i!="3B-07"]
                by_id["3B-07"].update(status="pending",statusText="待筛选点云",job=None)
                by_id["3B-06"].update(status="active",statusText="执行中",job=rows["3B-07"])
            else:
                by_id["3B-06"].update(status="done",statusText="去重结束")
                by_id["3B-07"]["statusText"]="几何核验" if sub["mesh"] else "建网中"
        if by_id["3E-02"]["status"]=="active":
            if sub["vote"]:
                current=["3E-03"]+[i for i in current if i!="3E-02"]
                by_id["3E-02"].update(status="done",statusText="原票写出",job=None)
                by_id["3E-03"].update(status="active",statusText="分栋中" if sub["roof"] else "屋顶复核",job=rows["3E-02"])
            else:
                current=["3E-02"]+[i for i in current if i!="3E-02"]
                if sub["voted"]:
                    by_id["3E-02"]["statusText"]=f'{sub["voted"]:,} 张'
    for branch in ("3B","3E","3D","D"):
        parent=by_id[branch]
        kids=[by_id[i] for i in parent["childIds"] if by_id[i]["kind"]=="step"]
        live=next((k for k in kids if k["status"]=="active"),None)
        if any(k["status"]=="risk" for k in kids):
            parent.update(status="risk",statusText="作业待核" if any(k.get("job") and k["status"]=="risk" for k in kids) else next(k["statusText"] for k in kids if k["status"]=="risk"))
        elif live:
            parent.update(status="active",statusText=live["code"]+" "+live["statusText"])
        elif parent["status"] != "done" and all(k["status"]=="done" for k in kids if "job" in k) and any("job" in k for k in kids):
            parent.update(status="active",statusText="待核验")
    bad=[k for k,row in rows.items() if row["status"].startswith(("异常","待核查"))]
    queue["current"]=(bad or current or ["L3"])[0]



def render_live_queue_html(queue: dict[str, Any]) -> str:
    pct = queue["percent"] if queue["percent"] is not None else 0.0
    bar = ""
    if queue["percent"] is not None:
        bar = f"<div class='live-bar'><div class='live-bar-fill' style='width:{min(max(pct,0),100):.1f}%'></div></div>"
    rows_html = []
    for r in queue["rows"]:
        st = r["status"]
        cls = "q-run" if "执行" in st else ("q-done" if "完" in st else ("q-wait" if st=="等待" else "q-error"))
        rows_html.append(
            f"<tr><td><button class='go' data-go='{html.escape(r['branch'])}'>{html.escape(r['branch'])}</button></td>"
            f"<td>{html.escape(r['task'])}</td>"
            f"<td><span class='q-badge {cls}'>{html.escape(st)}</span></td>"
            f"<td>{html.escape(r['note'])}</td></tr>"
        )
    table_block = ""
    if rows_html:
        table_block = (
            "<details class='trace-box queue-drawer'>"
            f"<summary>查看实验室后台作业队列明细（共 {len(rows_html)} 项，供核对计算步骤）</summary>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>归属支线</th><th>后台作业步骤</th><th>当前状态</th><th>当前输出或前置依赖</th>"
            "</tr></thead><tbody>"
            + "".join(rows_html)
            + "</tbody></table></div></details>"
        )

    return f"""
<div class="live-card">
  <div class="live-top">
    <span class="live-dot"></span>
    <strong>{html.escape(queue['headline'])}</strong>
    <span class="live-ts">核对时间 · {html.escape(queue['timestamp'])}</span>
  </div>
  {bar}
  <p class="live-desc">{html.escape(queue['detail'])} 深度按文件对计，执行结束与 L3 验收分开记录。</p>
  {table_block}
</div>
""".strip()


def render_inline(text: str) -> str:
    """将行内 Markdown（加粗、斜体、代码、链接、简明数学公式）转为 HTML。"""
    # 先处理简单科学计数法行内公式，例如 $<5\times 10^{-7}\text{ m}$
    def math_repl(m: re.Match[str]) -> str:
        expr = m.group(1)
        expr = expr.replace(r"\times", "×").replace(r"\text{", "").replace("}", "")
        expr = re.sub(r"10\^\{?(-?\d+)\}?", r"10<sup>\1</sup>", expr)
        expr = expr.replace("<", "&lt;").replace(">", "&gt;")
        return f"<span class='math'>{expr}</span>"

    # 保护代码片段
    code_slots: list[str] = []
    def save_code(m: re.Match[str]) -> str:
        code_slots.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(code_slots)-1}\x00"

    s = re.sub(r"`([^`]+)`", save_code, text)

    math_slots: list[str] = []
    def save_math(m: re.Match[str]) -> str:
        math_slots.append(math_repl(m))
        return f"\x00MATH{len(math_slots)-1}\x00"

    s = re.sub(r"\$([^$]+)\$", save_math, s)
    s = html.escape(s)

    # Markdown 链接
    s = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: (f"<a class='node-link' href='{m.group(2)}'>{m.group(1)}</a>"
                   if re.fullmatch(r"#node=[A-Za-z0-9-]+", m.group(2))
                   else f"<a href='{m.group(2)}' target='_blank' rel='noopener'>{m.group(1)}</a>"),
        s,
    )
    # 粗体与斜体
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)

    for idx, val in enumerate(math_slots):
        s = s.replace(f"\x00MATH{idx}\x00", val)
    for idx, val in enumerate(code_slots):
        s = s.replace(f"\x00CODE{idx}\x00", val)
    return s


def figure_size(name: str) -> str:
    """Reserve image space before decoding, including images deferred until scroll."""
    path = FIGURES_SRC / name
    if not path.is_file():
        return ""
    if name in WEB_FIGURES:
        image = WEB_FIGURES[name]
        w, h = int(image["width"]), int(image["height"])
    elif path.suffix.lower() == ".png":
        with path.open("rb") as file:
            header = file.read(24)
        w, h = int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")
    elif path.suffix.lower() == ".svg":
        with path.open(encoding="utf-8") as file:
            box = re.search(r"""viewBox=['"]0\s+0\s+(\d+)\s+(\d+)""",file.read(1024))
        if not box:
            return ""
        w, h = map(int, box.groups())
    else:
        return ""
    return f" width='{w}' height='{h}'"


def md_to_html(md: str, fig_prefix: str, queue: dict[str, Any]) -> tuple[str, list[str]]:
    """将单节学术 Markdown 转为语义 HTML，并返回引用的图片文件名列表。"""
    md = md.replace("<!-- LIVE_QUEUE_STATUS -->", "\n@@LIVE_QUEUE_PLACEHOLDER@@\n")
    lines = md.splitlines()
    out: list[str] = []
    used_figs: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "@@LIVE_QUEUE_PLACEHOLDER@@":
            out.append(render_live_queue_html(queue))
            i += 1
            continue

        # 保留 <details> 折叠块
        if stripped.startswith("<details"):
            block_lines = [line]
            i += 1
            while i < n and "</details>" not in lines[i]:
                block_lines.append(lines[i])
                i += 1
            if i < n:
                block_lines.append(lines[i])
                i += 1
            inner_text = "\n".join(block_lines)
            m_sum = re.search(r"<summary>(.*?)</summary>(.*)</details>", inner_text, flags=re.S)
            if m_sum:
                summary_txt = m_sum.group(1).strip()
                body_md = m_sum.group(2).strip()
                body_html, sub_figs = md_to_html(body_md, fig_prefix, queue)
                used_figs.extend(sub_figs)
                out.append(
                    f"<details class='trace-box'><summary>{html.escape(summary_txt)}</summary>"
                    f"<div class='trace-inner'>{body_html}</div></details>"
                )
            continue

        # 三级/四级标题
        m_h = re.match(r"^(#{2,4})\s+(.+)$", stripped)
        if m_h:
            lvl = len(m_h.group(1))
            out.append(f"<h{lvl}>{render_inline(m_h.group(2).strip())}</h{lvl}>")
            i += 1
            continue

        # 独立图片 + 紧随其后的斜体图题
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            alt = m_img.group(1).strip()
            src_raw = m_img.group(2).strip()
            fname = Path(src_raw).name
            used_figs.append(fname)
            caption_html = ""
            if i + 1 < n and re.match(r"^\*[^*].*\*$", lines[i + 1].strip()):
                cap_raw = lines[i + 1].strip()[1:-1]
                caption_html = render_inline(cap_raw)
                i += 1
            legend = SEMANTIC_LEGEND_HTML if fname in SEMANTIC_LEGEND_FILES else ""
            src_url = f"{fig_prefix}{fname}"
            display = WEB_FIGURES.get(fname, {}).get("file", fname)
            if display != fname:
                used_figs.append(display)
            out.append(
                f"<figure class='atlas-fig'>"
                f"<button type='button' class='fig-zoom-btn' data-src='{html.escape(src_url)}' "
                f"data-caption='{html.escape(alt)}' title='点击放大查看高清原图'>"
                f"<img src='{html.escape(fig_prefix+display)}' alt='{html.escape(alt)}'{figure_size(fname)} loading='lazy' decoding='async' />"
                f"<span class='zoom-hint'>点击放大</span></button>"
                f"{legend}"
                f"<figcaption>{caption_html or html.escape(alt)}</figcaption>"
                f"</figure>"
            )
            i += 1
            continue

        # 表格
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            header_cells = [c.strip() for c in stripped.strip("|").split("|")]
            align_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = []
            for ac in align_cells:
                if ac.endswith(":") and not ac.startswith(":"):
                    aligns.append(" class='num'")
                elif ac.startswith(":") and ac.endswith(":"):
                    aligns.append(" class='ctr'")
                else:
                    aligns.append("")
            i += 2
            body_rows = []
            while i < n and lines[i].strip().startswith("|"):
                row_cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                tds = []
                for idx, cell in enumerate(row_cells):
                    al = aligns[idx] if idx < len(aligns) else ""
                    tds.append(f"<td{al}>{render_inline(cell)}</td>")
                body_rows.append("<tr>" + "".join(tds) + "</tr>")
                i += 1
            ths = "".join(
                f"<th{aligns[idx] if idx < len(aligns) else ''}>{render_inline(c)}</th>"
                for idx, c in enumerate(header_cells)
            )
            table_class = " compact" if len(header_cells) <= 3 else ""
            out.append(
                f"<div class='table-wrap{table_class}'><table><thead><tr>{ths}</tr></thead>"
                f"<tbody>{''.join(body_rows)}</tbody></table></div>"
            )
            continue

        # 无序列表
        if re.match(r"^-\s+", stripped):
            items = []
            while i < n and re.match(r"^-\s+", lines[i].strip()):
                item_txt = re.sub(r"^-\s+", "", lines[i].strip())
                items.append(f"<li>{render_inline(item_txt)}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue

        # 有序列表
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                item_txt = re.sub(r"^\d+\.\s+", "", lines[i].strip())
                items.append(f"<li>{render_inline(item_txt)}</li>")
                i += 1
            out.append("<ol>" + "".join(items) + "</ol>")
            continue

        # 分割线跳过
        if re.match(r"^---+$", stripped):
            i += 1
            continue

        # 普通段落
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("![")
                or nxt.startswith("|")
                or nxt.startswith("<details")
                or re.match(r"^-\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or re.match(r"^---+$", nxt)
                or nxt == "@@LIVE_QUEUE_PLACEHOLDER@@"
            ):
                break
            para_lines.append(nxt)
            i += 1
        out.append(f"<p>{render_inline(' '.join(para_lines))}</p>")

    return "\n".join(out), used_figs


def parse_chapters(chapter_relpaths: list[str]) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
    """解析全部进展章节 Markdown，提取 [node_id] 分节与整篇报告原文。"""
    sections: dict[str, dict[str, str]] = {}
    chapter_docs: list[dict[str, str]] = []

    for rel in chapter_relpaths:
        path = DOCS_DIR / rel
        if not path.exists():
            raise FileNotFoundError(f"缺少进展章节文件：{path}")
        raw = path.read_text(encoding="utf-8")
        chapter_docs.append({"path": rel, "raw": raw})

        # 提取章节总标题
        m_ch = re.match(r"^#\s+(.+)$", raw.splitlines()[0].strip()) if raw.splitlines() else None
        chapter_title = m_ch.group(1).strip() if m_ch else path.stem

        # 按 ## [ID] Title 切分
        matches = list(re.finditer(r"^##\s+\[([^\]]+)\]\s+(.+)$", raw, flags=re.M))
        for idx, m in enumerate(matches):
            nid = m.group(1).strip()
            ntitle = m.group(2).strip()
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
            body = raw[start:end].strip()
            if nid in sections:
                raise ValueError(f"重复的节点 ID：{nid}")
            sections[nid] = {
                "id": nid,
                "title": ntitle,
                "chapter": chapter_title,
                "markdown": body,
            }

    return sections, chapter_docs


def collect_tree_nodes(spine: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按深度优先遍历返回所有节点元数据。"""
    ordered: list[dict[str, Any]] = []
    def walk(node: dict[str, Any], parent_id: str | None, stage_id: str, depth: int) -> None:
        ordered.append({
            **{k: v for k, v in node.items() if k != "children"},
            "parentId": parent_id,
            "stageId": stage_id,
            "depth": depth,
            "childIds": [c["id"] for c in node.get("children", [])],
        })
        for child in node.get("children", []):
            walk(child, node["id"], stage_id, depth + 1)

    for st in spine:
        walk(st, None, st["id"], 0)
    return ordered


def audit_prose(sections: dict[str, dict[str, str]], ordered_nodes: list[dict[str, Any]], used_figs: set[str]) -> list[str]:
    """执行学者文风与完整性静态审计。"""
    errors: list[str] = []
    node_ids = [n["id"] for n in ordered_nodes]

    for nid in node_ids:
        if nid not in sections:
            errors.append(f"图谱节点 [{nid}] 在 Markdown 章节中缺失对应正文")
            continue
        md = sections[nid]["markdown"]
        if len(md.strip()) < 40:
            errors.append(f"节点 [{nid}] 正文过短（{len(md.strip())} 字）")
        for ref in re.findall(r"\]\(#node=([^)]+)\)", md):
            if ref not in node_ids:
                errors.append(f"节点 [{nid}] 指向不存在的步骤 [{ref}]")
        # 剔除 <details> 折叠索引后审计正文
        prose_only = re.sub(r"<details.*?</details>", "", md, flags=re.S)
        for pat, desc in FORBIDDEN_PROSE_PATTERNS:
            if pat.search(prose_only):
                errors.append(f"节点 [{nid}] 违反文风约束：{desc}")

    for name, digest in PREVIEWS.items():
        path = DOCS_DIR / "assets" / name
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            errors.append(f"网页三维预览文件缺失或版本未核实 {name}")
        elif name.endswith(".html") and (DOCS_DIR / "assets/view-mesh.js").is_file() and preview_size(name) > 1024:
            errors.append(f"三维预览首次打开超过 1 MiB {name}")
    for original, version in WEB_FIGURES.items():
        if original not in used_figs:
            continue
        for name, expected in [(original,version["source"]),(version["file"],version["sha256"])]:
            path=FIGURES_SRC / name
            if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                errors.append(f"原图与阅读图不匹配。请核对来源后重新打包 {name}")
    for fname in sorted(used_figs):
        if not (FIGURES_SRC / fname).exists():
            errors.append(f"缺失配图文件：{FIGURES_SRC / fname}")

    return errors


def load_cells(folder: Path, towers: list[dict]) -> dict:
    import base64
    import zlib

    raw = (folder / "atlas_cells.json").read_bytes()
    vdata = (folder / "atlas_vehicles.json").read_bytes()
    if (hashlib.sha256(raw).hexdigest() != "d69006798959257ac2e7ba6c7a0adb4c9b5c9d7c3b414c5fa50566aaa199b2cb"
            or hashlib.sha256(vdata).hexdigest() != "62718db8c69173ee8610f17b073730582776599f536cbe1858f438f1117665c6"):
        raise ValueError("unreviewed atlas export")
    data, vehicles = json.loads(raw), json.loads(vdata)["rows"]
    if (data["encoding"] != "u16le-zlib-v1" or data["step"] != .5
            or data["width"] != 1488 or data["height"] != 1860
            or data["core"] != [980,592,400,600] or len(data["objects"]) != 449
            or len(towers) != 53 or len(vehicles) != 396):
        raise ValueError("different top-down grid")
    cells = zlib.decompress(base64.b64decode(data["data"], validate=True))
    if len(cells) != 2 * data["width"] * data["height"]:
        raise ValueError("bad top-down raster")
    import array
    values = array.array("H")
    values.frombytes(cells)
    if sys.byteorder != "little":
        values.byteswap()
    # Count the unique codes only once. Each carries one optional candidate.
    from collections import Counter
    histogram = Counter(values)
    areas = [Counter(),Counter()]
    counts = [Counter(),Counter(),Counter()]
    for raw_code, num in histogram.items():
        if not raw_code:
            continue
        lab, ev, core, owner = (raw_code & 15)-1, (raw_code >> 4) & 3, (raw_code >> 6) & 1, raw_code >> 7
        if (not 0<=lab<=8 or ev>2 or (lab in (8,0))!=(ev==0)
                or (owner and lab not in (1,7)) or owner>(53 if lab==1 else 396)):
            raise ValueError("invalid grid code")
        areas[core][3 if lab==8 else ev] += num
        if owner:
            key = f"C{owner:02}" if lab==1 else f"V{owner:03}"
            counts[0][key] += num
            counts[1][key] += num*core
            counts[2][key] += num*(ev==1)
    if [[a[k]/4 for k in range(4)] for a in areas] != [
            [68279,240947.50,73393.25,49796.25], [5959.25,41077.25,12230.75,696.75]]:
        raise ValueError("area closure failed")
    for i, (item, peer) in enumerate(zip(data["objects"],towers+vehicles)):
        key = item["id"]
        if (key != peer["id"] or [c[key] for c in counts] != [item["cells"],item["core"],item["observed"]]
                or item["cells"] != (peer["n"] if i<53 else peer["visible"])):
            raise ValueError("group counts changed")
        if i>=53:
            if (peer["observed_faces"]!=item["observed_faces"] or peer["faces"]!=item["faces"]
                    or peer["solo"]!=sum(peer["cover"])+peer["ties"]+peer["visible"]+peer["outside"]
                    or bool(peer["visible"])!=(peer["reason"]=="visible")):
                raise ValueError("vehicle visibility drift")
            if not peer["visible"]:
                item.update({k:peer[k] for k in ("reason","cover","solo","outside")})
    return data


def load_development(path: Path) -> dict:
    """A-157 exports aggregate development records without locations or endpoints."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "9ed89d8b5fbc7fe0021b0480fdd619c9aa41a0afdcaffe0f77ece64a023a5ae4":
        raise ValueError("unreviewed development batch")
    report = json.loads(data)
    tests, routes = report["seeds"], report["links"]
    if ([a["seed"] for a in tests] != [42,43,44,60,61,62]
            or [a["samples"] for a in tests] != [10**6]*3+[3*10**6]*3
            or [a["band"] for a in routes] != [1.35]*12+[3.2]*12+[4.9]*12
            or [a["index"] for a in routes] != list(range(1,37))
            or len(routes)*len(tests) != report["trials"]
            or sum(a["outages"] for a in routes) != report["outages"]
            or sum(a["outages"]>0 for a in routes) != report["affected"]):
        raise ValueError("inconsistent RF batches")
    for a in routes:
        if (set(a) != {"index","band","counts","loss_db","los","outages"}
                or any(len(a[k])!=6 for k in ("counts","loss_db","los"))
                or a["counts"].count(0) != a["outages"]
                or any(count < 0 or (loss is None) != (count==0) or (direct and count==0)
                    for count,loss,direct in zip(a["counts"],a["loss_db"],a["los"]))):
            raise ValueError("inconsistent path evidence")
    for idx,t in enumerate(tests):
        if t["outages"] != sum(r["counts"][idx]==0 for r in routes):
            raise ValueError("missing development route")
    return {"seeds":[a["seed"] for a in tests], "links":routes}


def load_towers(path: Path, buildings: list[dict]) -> list[dict]:
    """Validate the public crop against the reviewed train-only tile receipt."""
    payload = path.read_bytes()
    spec = json.loads(payload)
    rows = spec["tiles"]
    if (set(spec) != {"rules", "step_m", "tiles"} or spec["step_m"] != 0.5
            or spec["rules"] != ["level1_4","level2_4","within_two","depth_three","same_face_three"]
            or [r["id"] for r in rows] != [b["id"] for b in buildings]):
        raise ValueError("unknown tower grid")
    for r in rows:
        grid = r["map"]
        if (set(r) != {"id", "map", "n", "core", "hits", "matches"}
                or not grid or not grid[0] or len({len(line) for line in grid}) != 1
                or any(not re.fullmatch(r"[0-9A-W]+", line) for line in grid)
                or not 0 <= r["core"] <= r["n"] or not 0 <= r["matches"] <= 4):
            raise ValueError(f"invalid local tile for {r['id']}")
        cells = [int(ch, 36) - 1 for line in grid for ch in line if ch != "0"]
        counts = [sum(bool(c & (1 << k)) for c in cells) for k in range(5)]
        if (not cells or len(cells) != r["n"] or counts != r["hits"]
                or any(c & 16 and not c & 8 for c in cells)):
            raise ValueError(f"inconsistent local support for {r['id']}")
    # A-155. Any change of outline requires a new checked export, even for equal counts.
    if (sum(r["n"] for r in rows) != 135556
            or [sum(r["hits"][k] for r in rows) for k in range(5)] != [53792,15855,120139,102804,102217]
            or hashlib.sha256(payload).hexdigest() != "11dd9c921f809d7faca81cc8e8d83ddb6bd7dcedfd6065d577bda069d13aa3ec"):
        raise ValueError("changed coarse support tiles")
    return rows


def build_html_document(
    config: dict[str, Any],
    ordered_nodes: list[dict[str, Any]],
    sections: dict[str, dict[str, str]],
    risk_summary_html: str,
    queue: dict[str, Any],
    fig_prefix: str,
    build_ts: str,
) -> str:
    """生成零外部依赖、手绘纵向主干 + 向右平滑支线 LangGraph 风格的交互式 HTML。"""
    node_payload: dict[str, Any] = {}
    for n in ordered_nodes:
        nid = n["id"]
        sec = sections[nid]
        body_html, _ = md_to_html(sec["markdown"], fig_prefix, queue)
        status_text = n["statusText"]
        if nid == "3B" and queue["percent"] is not None:
            status_text = f"深度 {queue['percent']:.1f}%"
        node_payload[nid] = {
            "id": nid,
            "code": n["code"],
            "label": n["label"],
            "title": sec["title"],
            "chapter": sec["chapter"],
            "status": n["status"],
            "statusText": status_text,
            "kind": n["kind"],
            "parentId": n["parentId"],
            "stageId": n["stageId"],
            "depth": n["depth"],
            "childIds": n["childIds"],
            "requires": n.get("requires",[]),
            "job": n.get("job"),
            "html": body_html,
        }

    # 只存一份正文。树图从报告相应小节按需读取，避免整份报告在 JSON 中重复传输。
    full_report_blocks = []
    for n in ordered_nodes:
        item = node_payload[n["id"]]
        tag_cls = f"pill-{item['status']}"
        h_tag = "h2" if item["depth"] == 0 else "h3"
        full_report_blocks.append(
            f"<section class='report-sec depth-{item['depth']}' id='rep-{item['id']}'>"
            f"<div class='sec-head'><span class='pill {tag_cls}'>{html.escape(item['statusText'])}</span>"
            f"<{h_tag}>{html.escape(item['title'])}</{h_tag}></div>"
            f"<div class='chapter-copy'>{item.pop('html')}</div></section>"
        )
    full_report_blocks.append(
        "<section class='report-sec depth-0' id='rep-register'>"
        "<div class='sec-head'><span class='pill pill-risk'>全局汇总</span>"
        "<h2>研究风险登记与工程经验总表</h2></div>"
        f"{risk_summary_html}</section>"
    )
    full_report_html = "\n".join(full_report_blocks)

    blocks = json.loads((DOCS_DIR / "atlas_periphery.json").read_text(encoding="utf-8"))
    positions = {(b["row"],b["col"]) for b in blocks}
    if (len(positions) != len(blocks) or not all(1<=x<=8 and 1<=y<=10 for y,x in positions)
        or [b["id"] for b in blocks] != [f"P{i+1:02d}" for i in range(66)]
        or any(b["area"]!=sum(b[k] for k in ("missing","observed","inferred","unknown"))
            or b["area"]<=0 or b["partial"]!=(b["area"]<2500)
            or not (0<=b["explained"]<=b["front"]<=b["multi"]<=b["sites"])
            or not (0<=b["match"]<=b["rays"]) for b in blocks)
        or [sum(b[k] for b in blocks) for k in ("area","observed","inferred","unknown","missing")] != [432416,240947.5,73393.25,68279,49796.25]):
        raise ValueError("inconsistent periphery review")
    buildings = json.loads((DOCS_DIR / "atlas_buildings.json").read_text(encoding="utf-8"))
    if ([b["id"] for b in buildings] != [f"C{i+1:02d}" for i in range(53)]
        or sorted(b["official"] for b in buildings if b["official"])!=list(range(1,40))
        or any(len(b["wall"])!=3 or not all(0<=w<=72 for w in b["wall"])
               or not 0<=b["direct"]<=b["upper"] or sum(b["top"])!=4*b["upper"]
               or len(b["top"])!=5 or len(b["face"])!=5 or not 0<=b["observed"]<=sum(b["face"])
               or any(type(n) is not int or n<0 for n in b["top"]+b["face"]+b["pairs"])
               or len(b["pairs"])!=4 or sum(b["pairs"])>b["points"] or bool(b["official"])!=(b["gate"]=="accepted")
               or b["trial"] not in ("unchanged","building_review","canopy_conflict") for b in buildings)
        or [sum(b["pairs"][i] for b in buildings) for i in range(4)]!=[110,72,5,5]
        or sum(b["points"] for b in buildings)!=434
        or [b["id"] for b in buildings if b["trial"]=="building_review"]!=["C37","C39","C44","C47","C49"]
        or [b["id"] for b in buildings if b["trial"]=="canopy_conflict"]!=["C18"]):
        raise ValueError("inconsistent building review")
    towers = load_towers(DOCS_DIR / "atlas_towers.json", buildings)
    topics = config.get("stepTopics", {})
    for parent, groups in topics.items():
        kids=[key for key in node_payload.get(parent,{}).get("childIds",[]) if node_payload[key]["kind"]=="step"]
        if not kids or not 2<=len(groups)<=4 or any(
            len(pair)!=2 or pair[0] not in kids or not isinstance(pair[1],str) or not pair[1].strip()
            or len(pair[1])>(6 - len(groups)) for pair in groups):
            raise ValueError("invalid branch topic")
        rank=[kids.index(k) for k,label in groups]
        if rank[0]!=0 or rank!=sorted(set(rank)):
            raise ValueError("unordered branch topics")
    recent = config.get("recentChecks", [])
    if (not isinstance(recent, list) or len(recent)>3 or
        any(not isinstance(k,str) or node_payload.get(k,{}).get("kind")!="step" for k in recent) or
        len(set(recent))!=len(recent)):
        raise ValueError("invalid recent check list")
    checks=config.get("reviewPaths", [])
    for row in checks:
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("title","finding","to","back","how")) or any(
            node_payload.get(row[k],{}).get('kind')!='step' for k in ("to","back")):
            raise ValueError("missing review path or destination")
    # On the public site only the two map nodes need the raster data.
    # Embed these data in the local copy so it still works without a server.
    maps = {"towers": towers, "surface": load_cells(DOCS_DIR, towers)}
    if not fig_prefix.startswith("assets/"):
        paths = {}
        for key, values in maps.items():
            raw = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
            payload = f"ATLAS.{key}={raw};\n".encode("utf-8")
            name = f"data-{key}-{hashlib.sha256(payload).hexdigest()[:16]}.js"
            (DIST_DIR / name).write_bytes(payload)
            paths[key] = name
        maps = {"mapFiles": paths}
    data_json = json.dumps(
        {
            "spine": config["spine"],
            "order": [n["id"] for n in ordered_nodes],
            "nodes": node_payload,
            "periphery": blocks,
            "buildings": buildings,
            **maps,
            "development": load_development(DOCS_DIR / "atlas_replay.json"),
            "reviewPaths": checks,
            "l1Viewer": ("assets/" if fig_prefix.startswith("assets/") else "") + "l1.html",
            "streetViewer": ("assets/" if fig_prefix.startswith("assets/") else "") + "street.html",
            "previewHashes": {name: value for name, value in PREVIEWS.items() if name.endswith(".html")},
            "previewKiB": [preview_size("l1.html"), preview_size("street.html")],
            "recentChecks": recent,
            "stepTopics": topics,
            "buildTs": build_ts,
            "queueTs": queue["timestamp"],
            "queueHeadline": queue["headline"],
            "queueDetail": queue["detail"],
            "current": queue["current"],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")

    risk_count = sum(1 for n in ordered_nodes if n["kind"] == "risk")
    bug_count = sum(1 for n in ordered_nodes if n["kind"] == "bug")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta name="robots" content="noindex, nofollow" />
<title>{html.escape(config['title'])}</title>
<style>
:root {{
  --bg: #f8fafc;
  --surface: #ffffff;
  --ink: #0f172a;
  --ink-2: #334155;
  --muted: #64748b;
  --line: #e2e8f0;
  --line-strong: #cbd5e1;
  --spine: #1e3a5f;
  --done: #0f766e;
  --done-bg: #f0fdfa;
  --done-bd: #99f6e4;
  --active: #1d4ed8;
  --active-bg: #eff6ff;
  --active-bd: #bfdbfe;
  --risk: #b91c1c;
  --risk-bg: #fef2f2;
  --risk-bd: #fecaca;
  --bug: #b45309;
  --bug-bg: #fffbeb;
  --bug-bd: #fde68a;
  --pending: #475569;
  --pending-bg: #f8fafc;
  --pending-bd: #cbd5e1;
  --font-sans: -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0;
  padding: 0;
  height: 100%;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  -webkit-font-smoothing: antialiased;
}}

/* Top Bar */
.topbar {{
  position: sticky;
  top: 0;
  z-index: 30;
  height: 56px;
  background: rgba(255, 255, 255, 0.94);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--line);
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 20px;
  gap: 12px;
}}
.brand {{
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}}
.brand-mark {{
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--active);
  box-shadow: 0 0 0 4px rgba(29, 78, 216, 0.14);
  flex: none;
}}
.brand h1 {{
  margin: 0;
  font-size: 15.5px;
  font-weight: 650;
  letter-spacing: -0.01em;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.stage-chip {{
  font-size: 12px;
  color: var(--active);
  background: var(--active-bg);
  border: 1px solid var(--active-bd);
  padding: 2px 9px;
  border-radius: 999px;
  white-space: nowrap;
}}
.toolbar {{
  display: flex;
  align-items: center;
  gap: 6px;
  flex: none;
}}
.seg-btn {{
  appearance: none;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--ink-2);
  font-family: inherit;
  font-size: 12.5px;
  font-weight: 500;
  padding: 6px 11px;
  border-radius: 8px;
  cursor: pointer;
  transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
  white-space: nowrap;
}}
.seg-btn:hover {{ background: #f1f5f9; border-color: var(--line-strong); }}
.seg-btn.active {{
  background: var(--spine);
  border-color: var(--spine);
  color: #ffffff;
}}
.seg-btn.risk-btn.active {{ background: var(--risk); border-color: var(--risk); }}
.seg-btn.bug-btn.active {{ background: var(--bug); border-color: var(--bug); }}

/* Mobile view switch */
.mobile-tabs {{
  display: none;
  border-bottom: 1px solid var(--line);
  background: var(--surface);
  padding: 8px 16px;
  gap: 8px;
}}
.mobile-tabs button {{
  flex: 1;
  padding: 7px 10px;
  border-radius: 8px;
  border: 1px solid var(--line);
  background: var(--bg);
  color: var(--ink-2);
  font-size: 13px;
  font-weight: 550;
}}
.mobile-tabs button.active {{
  background: var(--spine);
  border-color: var(--spine);
  color: #fff;
}}

/* Main Split Workspace */
.workspace {{
  display: grid;
  grid-template-columns: minmax(420px, 47%) minmax(460px, 53%);
  height: calc(100vh - 56px);
  overflow: hidden;
}}

/* Left Graph Pane */
.graph-pane {{
  position: relative;
  background:
    radial-gradient(circle, #cbd5e1 1px, transparent 1px);
  background-size: 22px 22px;
  background-color: #fafbfc;
  border-right: 1px solid var(--line);
  overflow: hidden;
  user-select: none;
}}
.graph-canvas-wrap {{
  width: 100%;
  height: 100%;
  cursor: grab;
  overflow: hidden;
}}
.graph-canvas-wrap.dragging {{ cursor: grabbing; }}
.graph-controls {{
  position: absolute;
  left: 14px;
  bottom: 14px;
  display: flex;
  align-items: center;
  gap: 6px;
  background: rgba(255,255,255,0.92);
  backdrop-filter: blur(6px);
  border: 1px solid var(--line);
  padding: 5px;
  border-radius: 10px;
  box-shadow: 0 2px 10px rgba(15,23,42,0.06);
}}
.graph-controls button {{
  border: 1px solid transparent;
  background: transparent;
  color: var(--ink-2);
  font-size: 12px;
  font-family: inherit;
  padding: 4px 8px;
  border-radius: 6px;
  cursor: pointer;
}}
.graph-controls button:hover {{ background: #f1f5f9; color: var(--ink); }}

.graph-legend {{
  position: absolute;
  right: 14px;
  bottom: 14px;
  display: flex;
  align-items: center;
  gap: 10px;
  background: rgba(255,255,255,0.92);
  backdrop-filter: blur(6px);
  border: 1px solid var(--line);
  padding: 6px 11px;
  border-radius: 10px;
  font-size: 11.5px;
  color: var(--muted);
}}
.graph-legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
.graph-legend i {{
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
}}

/* SVG Graph Styling */
svg#treeSvg {{
  width: 100%;
  height: 100%;
  display: block;
}}
.edge-spine {{
  fill: none;
  stroke: #94a3b8;
  stroke-width: 2.2;
}}
.edge-branch {{
  fill: none;
  stroke: #cbd5e1;
  stroke-width: 1.65;
  transition: stroke 0.18s ease, stroke-width 0.18s ease, opacity 0.18s ease;
}}
.edge-branch.highlighted {{
  stroke: var(--active);
  stroke-width: 2.4;
}}
.edge-branch.dimmed {{ opacity: 0.22; }}

.node-g {{ cursor: pointer; transition: opacity 0.18s ease; }}
.node-g.dimmed {{ opacity: 0.22; }}
.node-rect {{
  rx: 10;
  ry: 10;
  transition: stroke 0.16s ease, filter 0.16s ease, fill 0.16s ease;
}}
.node-g:hover .node-rect {{
  filter: drop-shadow(0 3px 10px rgba(15,23,42,0.09));
}}
.node-g.selected .node-rect {{
  stroke: #0f172a !important;
  stroke-width: 2.2 !important;
  filter: drop-shadow(0 4px 12px rgba(15,23,42,0.14));
}}
.node-code {{
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.01em;
}}
.node-label {{
  font-size: 12.8px;
  font-weight: 600;
  fill: var(--ink);
}}
.node-sub {{
  font-size: 10.5px;
  fill: var(--muted);
}}
.node-spine .node-label {{ fill: #ffffff; font-size: 13.2px; }}
.node-spine .node-sub {{ fill: rgba(255,255,255,0.78); }}
.node-spine .node-code {{ fill: rgba(255,255,255,0.88); }}
.toggle-btn {{ cursor: pointer; }}
.toggle-btn circle {{ fill: #ffffff; stroke: #94a3b8; stroke-width: 1.2; }}
.toggle-btn:hover circle {{ stroke: var(--spine); fill: #f1f5f9; }}
.toggle-btn text {{
  font-size: 12px;
  font-weight: 700;
  fill: var(--spine);
  text-anchor: middle;
  dominant-baseline: central;
}}

/* Right Article Pane */
.reader-pane {{
  background: var(--surface);
  overflow-y: auto;
  scroll-behavior: auto;
}}
.article-wrap {{
  max-width: 740px;
  margin: 0 auto;
  padding: 32px 36px 72px;
}}
.meta-row {{
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 10px;
  font-size: 12.5px;
  color: var(--muted);
}}
.pill {{
  display: inline-flex;
  align-items: center;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
  border: 1px solid transparent;
}}
.pill-done {{ color: var(--done); background: var(--done-bg); border-color: var(--done-bd); }}
.pill-active {{ color: var(--active); background: var(--active-bg); border-color: var(--active-bd); }}
.pill-risk {{ color: var(--risk); background: var(--risk-bg); border-color: var(--risk-bd); }}
.pill-bug {{ color: var(--bug); background: var(--bug-bg); border-color: var(--bug-bd); }}
.pill-pending {{ color: var(--pending); background: var(--pending-bg); border-color: var(--pending-bd); }}

.article-title {{
  margin: 0 0 22px;
  font-size: 24px;
  line-height: 1.32;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--ink);
  padding-bottom: 14px;
  border-bottom: 1px solid var(--line);
}}

/* Prose Typography */
.prose h3 {{
  margin: 26px 0 10px;
  font-size: 16px;
  font-weight: 680;
  color: var(--spine);
  display: flex;
  align-items: center;
  gap: 8px;
}}
.prose h3::before {{
  content: "";
  width: 3px;
  height: 15px;
  border-radius: 2px;
  background: var(--spine);
  display: inline-block;
  flex: none;
}}
.prose h4 {{
  margin: 18px 0 8px;
  font-size: 14.5px;
  font-weight: 650;
  color: var(--ink);
}}
.prose p {{
  margin: 0 0 13px;
  font-size: 14.8px;
  line-height: 1.82;
  color: var(--ink-2);
  text-align: justify;
}}
.prose ul, .prose ol {{
  margin: 0 0 15px;
  padding-left: 22px;
  font-size: 14.6px;
  line-height: 1.8;
  color: var(--ink-2);
}}
.prose li {{ margin-bottom: 7px; }}
.prose strong {{ color: var(--ink); font-weight: 650; }}
.prose code {{
  font-family: var(--font-mono);
  font-size: 12.6px;
  background: #f1f5f9;
  color: #0f172a;
  padding: 1.5px 5px;
  border-radius: 4px;
}}
.prose .math {{
  font-family: "Times New Roman", Georgia, serif;
  font-style: italic;
  padding: 0 2px;
}}

/* Tables */
.table-wrap {{
  margin: 16px 0 18px;
  overflow-x: auto;
  border: 1px solid var(--line);
  border-radius: 10px;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 13.4px;
  line-height: 1.58;
}}
thead th {{
  background: #f8fafc;
  color: var(--ink);
  font-weight: 650;
  text-align: left;
  padding: 10px 11px;
  border-bottom: 1.5px solid var(--line-strong);
  white-space: normal;
  word-break: keep-all;
}}
tbody td {{
  padding: 9px 12px;
  border-bottom: 1px solid var(--line);
  color: var(--ink-2);
  vertical-align: top;
}}
tbody tr:last-child td {{ border-bottom: none; }}
th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
th.ctr, td.ctr {{ text-align: center; }}

/* Figures & Semantic Legend */
.atlas-fig {{
  margin: 20px 0 22px;
  padding: 12px;
  background: #fafbfc;
  border: 1px solid var(--line);
  border-radius: 12px;
}}
.fig-zoom-btn {{
  position: relative;
  display: block;
  width: 100%;
  padding: 0;
  border: none;
  background: transparent;
  cursor: zoom-in;
  border-radius: 8px;
  overflow: hidden;
}}
.fig-zoom-btn img {{
  display: block;
  width: 100%;
  height: auto;
  max-height: 460px;
  object-fit: contain;
  background: #ffffff;
  border-radius: 8px;
}}
.zoom-hint {{
  position: absolute;
  right: 10px;
  bottom: 10px;
  background: rgba(15, 23, 42, 0.72);
  color: #ffffff;
  font-size: 11.5px;
  padding: 3px 9px;
  border-radius: 999px;
  opacity: 0;
  transition: opacity 0.16s ease;
}}
.fig-zoom-btn:hover .zoom-hint {{ opacity: 1; }}
.semantic-legend {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
  margin-top: 10px;
  padding: 8px 10px;
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 8px;
  font-size: 12px;
  color: var(--ink-2);
}}
.semantic-legend .leg-title {{ font-weight: 650; color: var(--ink); margin-right: 4px; }}
.semantic-legend .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
.semantic-legend i {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; }}
.atlas-fig figcaption {{
  margin-top: 10px;
  font-size: 13px;
  line-height: 1.68;
  color: var(--muted);
  text-align: justify;
}}

/* Live Queue Card */
.live-card {{
  margin: 14px 0 18px;
  padding: 14px 16px;
  background: var(--active-bg);
  border: 1px solid var(--active-bd);
  border-radius: 12px;
}}
.live-top {{
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 14px;
  color: var(--ink);
}}
.live-dot {{
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--active);
  box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.2);
}}
.live-ts {{
  margin-left: auto;
  font-size: 12px;
  color: var(--muted);
}}
.live-bar {{
  margin: 10px 0 8px;
  height: 7px;
  border-radius: 999px;
  background: #dbeafe;
  overflow: hidden;
}}
.live-bar-fill {{
  height: 100%;
  background: var(--active);
  border-radius: 999px;
}}
.live-desc {{
  margin: 0 !important;
  font-size: 13px !important;
  line-height: 1.6 !important;
  color: var(--ink-2) !important;
}}
.q-badge {{
  display: inline-block;
  padding: 1px 7px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
}}
.q-run {{ background: var(--active-bg); color: var(--active); }}
.q-done {{ background: var(--done-bg); color: var(--done); }}
.q-wait {{ background: #f1f5f9; color: var(--muted); }}

/* Collapsible Traceability Appendix */
.trace-box {{
  margin-top: 22px;
  border: 1px dashed var(--line-strong);
  border-radius: 10px;
  background: #fafbfc;
  padding: 10px 14px;
}}
.queue-drawer {{ margin-top: 12px; background: #ffffff; }}
.trace-box summary {{
  cursor: pointer;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--muted);
  list-style: none;
  display: flex;
  align-items: center;
  gap: 6px;
}}
.trace-box summary::before {{
  content: "▸";
  font-size: 11px;
  transition: transform 0.15s ease;
}}
.trace-box[open] summary::before {{ transform: rotate(90deg); }}
.trace-inner {{
  margin-top: 10px;
  padding-top: 8px;
  border-top: 1px solid var(--line);
  font-size: 12.5px;
}}
.trace-inner ul {{ margin: 0; font-size: 12.5px; }}

/* Bottom Prev / Next Bar */
.node-nav {{
  margin-top: 34px;
  padding-top: 18px;
  border-top: 1px solid var(--line);
  display: flex;
  justify-content: space-between;
  gap: 12px;
}}
.nav-btn {{
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--ink-2);
  padding: 8px 14px;
  border-radius: 9px;
  font-family: inherit;
  font-size: 13px;
  cursor: pointer;
  max-width: 48%;
  text-align: left;
}}
.nav-btn:hover {{ background: #f8fafc; border-color: var(--line-strong); color: var(--ink); }}
.nav-btn:disabled {{ opacity: 0.35; cursor: default; }}

/* Full Paper Report View */
.full-report-wrap {{
  display: none;
  max-width: 840px;
  margin: 0 auto;
  padding: 36px 32px 90px;
  background: var(--surface);
  min-height: calc(100vh - 56px);
  box-shadow: 0 0 0 1px var(--line);
}}
body.report-mode .workspace {{ display: none; }}
body.report-mode .mobile-tabs {{ display: none !important; }}
body.report-mode .full-report-wrap {{ display: block; }}
.report-banner {{
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  padding-bottom: 20px;
  margin-bottom: 28px;
  border-bottom: 2px solid var(--spine);
}}
.report-banner h1 {{ margin: 0 0 6px; font-size: 26px; }}
.report-banner p {{ margin: 0; color: var(--muted); font-size: 13.5px; }}
.print-btn {{
  border: 1px solid var(--spine);
  background: var(--spine);
  color: #ffffff;
  font-family: inherit;
  font-size: 13px;
  font-weight: 550;
  padding: 8px 14px;
  border-radius: 8px;
  cursor: pointer;
  white-space: nowrap;
}}
.report-sec {{
  margin-bottom: 40px;
  padding-bottom: 26px;
  border-bottom: 1px solid var(--line);
}}
.report-sec .sec-head {{
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 14px;
}}
.report-sec h2 {{ margin: 0; font-size: 21px; color: var(--spine); }}
.report-sec h3 {{ margin: 0; font-size: 18px; color: var(--ink); }}

/* Lightbox */
.lightbox {{
  position: fixed;
  inset: 0;
  z-index: 100;
  background: rgba(15, 23, 42, 0.88);
  display: none;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 24px;
}}
.lightbox.open {{ display: flex; }}
.lightbox img {{
  max-width: 94vw;
  max-height: 82vh;
  object-fit: contain;
  border-radius: 8px;
  background: #ffffff;
  box-shadow: 0 20px 50px rgba(0,0,0,0.45);
}}
.lightbox-cap {{
  margin-top: 12px;
  color: #e2e8f0;
  font-size: 13.5px;
  max-width: 780px;
  text-align: center;
}}
.lightbox-close {{
  position: absolute;
  top: 16px;
  right: 20px;
  border: 1px solid rgba(255,255,255,0.25);
  background: rgba(15,23,42,0.7);
  color: #ffffff;
  font-size: 14px;
  padding: 6px 12px;
  border-radius: 8px;
  cursor: pointer;
}}

/* Responsive Mobile Layout */
@media (max-width: 960px) {{
  .topbar {{ padding: 0 12px; height: auto; min-height: 52px; flex-wrap: wrap; padding-top: 8px; padding-bottom: 8px; }}
  .stage-chip {{ display: none; }}
  .mobile-tabs {{ display: flex; }}
  .workspace {{
    grid-template-columns: 1fr;
    height: calc(100vh - 102px);
  }}
  .graph-pane, .reader-pane {{ display: none; height: 100%; }}
  body.mob-graph .graph-pane {{ display: block; }}
  body.mob-reader .reader-pane {{ display: block; }}
  .article-wrap {{ padding: 20px 18px 56px; }}
  .graph-legend {{ display: none; }}
}}

/* Print / Export PDF */
@media print {{
  .topbar, .mobile-tabs, .print-btn, .trace-box {{ display: none !important; }}
  body {{ background: #ffffff; }}
  .full-report-wrap {{ display: block !important; box-shadow: none; padding: 0; max-width: 100%; }}
  .workspace {{ display: none !important; }}
  .atlas-fig {{ break-inside: avoid; }}
}}
{(DOCS_DIR / "atlas_ui.css").read_text(encoding="utf-8")}
</style>
</head>
<body class="mob-graph">
  <header class="topbar">
    <div class="brand">
      <span class="brand-mark"></span>
      <h1>{html.escape(config['title'])}</h1>
      <span class="stage-chip">当前主线：{html.escape(config['currentStage'])}</span>
    </div>
    <nav class="toolbar" aria-label="视图切换">
      <button type="button" class="seg-btn active" data-filter="all" title="回到完整主线和全部支线">进度树</button>
      <button type="button" class="seg-btn" id="switchTree">技术预研</button>
      <button type="button" class="seg-btn risk-btn" data-filter="risk">研究风险 ({risk_count})</button>
      <button type="button" class="seg-btn bug-btn" data-filter="bug">工程经验 ({bug_count})</button>
      <button type="button" class="seg-btn" id="reportToggleBtn">整篇报告</button>
    </nav>
  </header>

  <div class="mobile-tabs">
    <button type="button" class="active" data-mob="graph">查看树图</button>
    <button type="button" data-mob="reader">阅读正文</button>
  </div>

  <main class="workspace">
    <section class="graph-pane" aria-label="项目进展纵向主干与支线树">
      <div id="mobileIndex"></div>
      <div class="graph-canvas-wrap" id="canvasWrap">
        <svg id="treeSvg" xmlns="http://www.w3.org/2000/svg"></svg>
      </div>
      <div class="graph-controls">
        <button type="button" id="btnNow">定位当前</button>
        <button type="button" id="btnFit" title="自适应居中">居中</button>
        <button type="button" id="btnZoomIn" title="放大">＋</button>
        <button type="button" id="btnZoomOut" title="缩小">－</button>
        <button type="button" id="btnExpandAll" title="回到完整进度树">全展</button>
        <button type="button" id="btnCollapseOthers" title="只展开当前阶段">聚焦</button>
      </div>
      <div class="graph-legend">
        <span><i style="background:#0f766e"></i>已完成</span>
        <span><i style="background:#1d4ed8"></i>推进中</span>
        <span><i style="background:#b91c1c"></i>风险</span>
        <span><i style="background:#b45309"></i>经验</span>
        <span><i style="background:#64748b"></i>待办 / 暂停</span>
      </div>
    </section>

    <section class="reader-pane" id="readerPane" aria-label="节点学术正文阅读区">
      <article class="article-wrap" id="articleWrap"></article>
    </section>
  </main>

  <section class="full-report-wrap prose" id="fullReportWrap">
    <div class="report-banner">
      <div>
        <h1>丽水城市场景三维重建研究进展报告</h1>
        <p>{html.escape(config['subtitle'])} · 更新于 {html.escape(build_ts)}</p>
      </div>
      <button type="button" class="print-btn" onclick="window.print()">打印 / 导出 PDF</button>
    </div>
    {full_report_html}
  </section>

  <div class="lightbox" id="lightbox" role="dialog" aria-modal="true">
    <button type="button" class="lightbox-close" id="lightboxClose">关闭 (Esc)</button>
    <img id="lightboxImg" src="" alt="" />
    <div class="lightbox-cap" id="lightboxCap"></div>
  </div>

<script>
const ATLAS = {data_json};

const STATUS_STYLE = {{
  done:    {{ bg: "#f0fdfa", border: "#0f766e", dot: "#0f766e", code: "#0f766e" }},
  active:  {{ bg: "#eff6ff", border: "#2563eb", dot: "#2563eb", code: "#1d4ed8" }},
  risk:    {{ bg: "#fef2f2", border: "#dc2626", dot: "#dc2626", code: "#b91c1c" }},
  bug:     {{ bg: "#fffbeb", border: "#d97706", dot: "#d97706", code: "#b45309" }},
  pending: {{ bg: "#f8fafc", border: "#94a3b8", dot: "#64748b", code: "#475569" }},
}};

// Lightbox
const lb = document.getElementById("lightbox");
const lbImg = document.getElementById("lightboxImg");
const lbCap = document.getElementById("lightboxCap");
function openLightbox(src, cap) {{
  lbImg.src = src;
  lbCap.textContent = cap || "";
  lb.classList.add("open");
}}
function closeLightbox() {{ lb.classList.remove("open"); }}
document.getElementById("lightboxClose").onclick = closeLightbox;
lb.addEventListener("click", (e) => {{ if (e.target === lb) closeLightbox(); }});
function bindLightboxButtons(root) {{
  root.querySelectorAll(".fig-zoom-btn").forEach(btn => {{
    btn.onclick = () => openLightbox(btn.getAttribute("data-src"), btn.getAttribute("data-caption"));
  }});
}}

{(DOCS_DIR / "atlas_ui.js").read_text(encoding="utf-8")}
</script>
</body>
</html>
"""


def write_merged_report(chapter_docs: list[dict[str, str]], queue: dict[str, Any], build_ts: str) -> None:
    """生成单文件连续阅读 Markdown 报告（供离线通读或归档）。"""
    parts = [
        "# 丽水城市场景三维重建 · 研究进展报告（自动合编版）\n",
        f"> 生成时间：{build_ts} · 在线交互图谱：https://3d.mingqiguo.com  \n",
        f"> 实验室后台队列快照：{queue['headline']}（{queue['timestamp']}）\n\n---\n",
    ]
    for doc in chapter_docs:
        txt = doc["raw"].strip()
        txt = txt.replace(
            "<!-- LIVE_QUEUE_STATUS -->",
            f"**{queue['headline']}**（更新于 {queue['timestamp']}）。{queue['detail']}",
        )
        # 修正图片相对路径（从 进展章节/ 上移一层到 docs/）
        txt = txt.replace("](../assets/figures/", "](assets/figures/")
        txt = txt.replace("](#node=", "](丽水三维重建_进展图谱.html#node=")
        # 去掉 [ID] 机器锚点使报告标题更干净
        txt = re.sub(r"^(##\s+)\[[^\]]+\]\s+", r"\1", txt, flags=re.M)
        parts.append(txt + "\n\n---\n")
    MERGED_MD.write_text("\n".join(parts), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="构建并可选发布丽水三维重建研究进展图谱")
    parser.add_argument("--check", action="store_true", help="仅执行构建与严格质量核验，不部署")
    parser.add_argument("--deploy", action="store_true", help="构建通过后通过 cf deploy 发布至云端")
    args = parser.parse_args()

    config = json.loads(TREE_JSON.read_text(encoding="utf-8"))
    ordered_nodes = collect_tree_nodes(config["spine"])
    sections, chapter_docs = parse_chapters(config["chapters"])
    queue = parse_live_queue()

    link_snapshot(ordered_nodes, queue)
    points=queue.get("steps",{}).get("point_counts") or []
    if len(points)>7:raise ValueError("unexpected fusion point counts")
    for index in range(7):
        key=f"<!-- GP_{index+1} -->"
        v=points[index] if index<len(points) else None
        val=f"{v:,}" if v else "待核对"
        section=sections["3B-05"]
        section["markdown"]=section["markdown"].replace(key,val)
        for doc in chapter_docs:
            doc["raw"]=doc["raw"].replace(key,val)
    # 收集所有引用的图片
    used_figs: set[str] = set()
    unused=set(sections)-{n["id"] for n in ordered_nodes}
    if unused:
        raise ValueError(f'章节缺少对应的图谱节点 {unused}')
    for sec in sections.values():
        _, figs = md_to_html(sec["markdown"], "figures/", queue)
        used_figs.update(figs)

    # 静态质量审计
    errors = audit_prose(sections, ordered_nodes, used_figs)
    if errors:
        print("❌ 构建审计未通过：", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    # 渲染 05 汇总页
    risk_raw = (DOCS_DIR / "进展章节/05_研究风险与工程经验录.md").read_text(encoding="utf-8")
    risk_body = re.sub(r"^#\s+.+\n+", "", risk_raw, count=1)
    for ref in re.findall(r"\]\(#node=([^)]+)\)", risk_body):
        if ref not in sections:
            raise ValueError(f"研究风险表指向不存在的节点 {ref}")
    risk_summary_html, _ = md_to_html(risk_body, "figures/", queue)
    risk_summary_local, _ = md_to_html(risk_body, "assets/figures/", queue)

    build_ts = os.environ.get('ATLAS_STAMP') or dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")

    # 写出云端静态站点目录 docs/site/dist/
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    (DIST_DIR / "figures").mkdir(parents=True, exist_ok=True)

    for fname in sorted(used_figs):
        shutil.copy2(FIGURES_SRC / fname, DIST_DIR / "figures" / fname)

    for name in PREVIEWS:
        shutil.copy2(DOCS_DIR / "assets" / name, DIST_DIR / name)
    cloud_html = build_html_document(
        config, ordered_nodes, sections, risk_summary_html, queue, "figures/", build_ts
    )
    (DIST_DIR / "index.html").write_text(cloud_html, encoding="utf-8")

    # 防爬虫头与缓存策略
    (DIST_DIR / "_headers").write_text(
        "/*\n"
        "  X-Robots-Tag: noindex, nofollow\n"
        "  X-Content-Type-Options: nosniff\n"
        "  Referrer-Policy: no-referrer\n\n"
        "/index.html\n"
        "  Cache-Control: public, max-age=60\n\n"
        "/data-*\n"
        "  Cache-Control: public, max-age=31536000, immutable\n\n"
        "/view-mesh.js\n"
        "  Cache-Control: public, max-age=3600\n\n"
        "/figures/*\n"
        "  Cache-Control: public, max-age=3600\n",
        encoding="utf-8",
    )
    (DIST_DIR / "robots.txt").write_text("User-agent: *\nDisallow: /\n", encoding="utf-8")

    # 写出本地离线副本与合编 Markdown
    local_html = build_html_document(
        config, ordered_nodes, sections, risk_summary_local, queue, "assets/figures/", build_ts
    )
    LOCAL_HTML.write_text(local_html, encoding="utf-8")
    write_merged_report(chapter_docs, queue, build_ts)

    print(f"✅ 构建与审计通过：{len(ordered_nodes)} 个图谱节点，{len(used_figs - {v['file'] for v in WEB_FIGURES.values()})} 张精选配图。")
    print(f"   - 云端构建产物：{DIST_DIR}")
    print(f"   - 本地离线图谱：{LOCAL_HTML}")
    print(f"   - 连续阅读报告：{MERGED_MD}")
    print(f"   - 后台队列快照：{queue['headline']}（{queue['timestamp']}）")

    if args.deploy and not args.check:
        print("🚀 正在发布至 Cloudflare Workers Static Assets (https://3d.mingqiguo.com)...")
        cf_bin = shutil.which("cf") or "/opt/homebrew/bin/cf"
        cf_pkg = Path(os.path.realpath(cf_bin)).parent.parent
        nm_cf = SITE_DIR / "node_modules" / "cf"
        nm_cf.parent.mkdir(parents=True, exist_ok=True)
        if not nm_cf.exists() or os.path.realpath(nm_cf) != str(cf_pkg):
            if nm_cf.is_symlink() or nm_cf.exists():
                nm_cf.unlink()
            nm_cf.symlink_to(cf_pkg)
        env = os.environ.copy()
        # 若未显式设置代理环境变量，则在 macOS 上读取系统代理供 Node fetch 使用
        if not env.get("HTTPS_PROXY") and not env.get("https_proxy") and sys.platform == "darwin":
            try:
                sc = subprocess.check_output(["scutil", "--proxy"], text=True, timeout=3)
                m_en = re.search(r"HTTPSEnable\s*:\s*1", sc)
                m_host = re.search(r"HTTPSProxy\s*:\s*(\S+)", sc)
                m_port = re.search(r"HTTPSPort\s*:\s*(\d+)", sc)
                if m_en and m_host and m_port:
                    proxy_url = f"http://{m_host.group(1)}:{m_port.group(1)}"
                    env["HTTPS_PROXY"] = proxy_url
                    env["HTTP_PROXY"] = proxy_url
            except Exception:
                pass
        if env.get("HTTPS_PROXY") or env.get("https_proxy"):
            env.setdefault("NODE_USE_ENV_PROXY", "1")
        proc = subprocess.run([cf_bin, "deploy", "./dist"], cwd=str(SITE_DIR), env=env)
        if proc.returncode != 0:
            print("❌ Cloudflare 部署失败，请查看上方输出。", file=sys.stderr)
            return proc.returncode
        print("✅ 已成功发布至 https://3d.mingqiguo.com")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
