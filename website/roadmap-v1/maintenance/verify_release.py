#!/usr/bin/env python3
"""Compare public files with a local build. Never upload or trigger a build."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
from pathlib import Path
import subprocess
import time
from urllib.parse import quote

DOCS=Path(__file__).resolve().parents[1]
DIST=DOCS/"site/dist"
WEB="https://3d.mingqiguo.com/"
PRIVATE=DOCS.parent/"reports/M3_M4_接管_20261215/全A粗模"


def expected_public():
    if not DIST.is_dir():
        raise FileNotFoundError(DIST)
    offline=(DOCS/"丽水三维重建_进展图谱.html").read_text()
    def atlas(content):
        return json.JSONDecoder().raw_decode(content.split("const ATLAS = ",1)[1])[0]
    original=atlas(offline)
    maps=[]
    for key in ("surface","towers"):
        raw=json.dumps(original[key],ensure_ascii=False,separators=(",",":"))
        data=f"ATLAS.{key}={raw};\n".encode("utf-8")
        filename=f"data-{key}-{hashlib.sha256(data).hexdigest()[:16]}.js"
        target=DIST/filename
        if not target.is_file() or target.read_bytes()!=data:
            raise ValueError("lazy map does not match offline version "+key)
        if any(v in raw for v in ("/Users/", "/home/guo/", "file://", "data:image/jpeg;base64,")):
            raise ValueError("private content marker in "+key)
        maps.append(target)
    files=[]
    previews=["l1.html","street.html","view-mesh.js"]
    for path in sorted(DIST.rglob("*")):
        rel=path.relative_to(DIST)
        if path.is_symlink():
            raise ValueError("symlink in publish directory "+str(rel))
        if path.is_dir():
            if str(rel)!="figures":
                raise ValueError("extra directory "+str(rel))
            continue
        if str(rel) in {"index.html","_headers","robots.txt"}:
            continue
        if path in maps:
            continue
        if str(rel) in previews:
            if path.read_bytes()!=(DOCS/"assets"/rel).read_bytes() or path.stat().st_size>1024*1024:
                raise ValueError("stale or oversized preview "+str(rel))
            continue
        if len(rel.parts)!=2 or rel.parts[0]!="figures" or path.suffix.lower() not in {".jpg",".jpeg",".png",".svg",".webp"}:
            raise ValueError("unexpected public asset "+str(rel))
        if path.read_bytes()!=(DOCS/"assets"/rel).read_bytes():
            raise ValueError("stale local figure "+str(rel))
        files.append(path)
    for name in ("index.html","_headers","robots.txt"):
        if not (DIST/name).is_file():
            raise FileNotFoundError(name)
    text=(DIST/"index.html").read_text()
    web=atlas(text)
    if (set(web.get("mapFiles",{}).values())!={p.name for p in maps} or
            any(key in web for key in ("towers","surface"))):
        raise ValueError("missing lazy maps or bulk data on home page")
    if not files or any("figures/"+p.name not in text or "assets/figures/"+p.name not in offline for p in files):
        raise ValueError("unlinked figure")
    for bad in ["/Users/","/home/guo/","file://","data:image/jpeg;base64,"]:
        if bad in text:
            raise ValueError("private content marker in public page "+bad)
    thumbs=sum(f.name.startswith("web_fig_") for f in files)
    print("Public build",len(files)-thumbs,"figures,",thumbs,"compressed previews")
    script=DIST/"view-mesh.js"
    for name in previews[:2]:
        sample=DIST/name
        if not sample.is_file() or f'"{name}"' not in text or f'"assets/{name}"' not in offline:
            raise ValueError("missing preview "+name)
        if not script.is_file() or '<script src="view-mesh.js"></script>' not in sample.read_text():
            raise ValueError("viewer script missing")
        if sample.stat().st_size+script.stat().st_size>1024*1024 or any(
                v in sample.read_text() for v in ("/Users/", "file://", "https://", "http://")):
            raise ValueError("oversized or nonlocal preview "+name)
    return [DIST/"index.html",*maps,*(DIST/s for s in previews),*files]


def compare(path):
    remote="" if path.name=="index.html" else quote(path.relative_to(DIST).as_posix())
    cmd=["curl","--fail","--silent","--show-error","--location","--retry","2",
         "--max-time","30",WEB+remote+"?review="+str(time.time_ns())]
    body=subprocess.check_output(cmd)
    if hashlib.sha256(body).digest()!=hashlib.sha256(path.read_bytes()).digest():
        raise ValueError("deployed bytes differ for "+path.name)
    return path.name


def check_docs():
    import json
    ids=set()
    def walk(node):
        ids.add(node["id"])
        for kid in node.get("children",[]):walk(kid)
    for node in json.loads((DOCS/"progress_tree.json").read_text())["spine"]:walk(node)
    n=0
    for md in [PRIVATE/"先读我.md", PRIVATE/"原面数据/使用说明.md",DOCS/"项目总目标与务实推进路线图.md",DOCS/"maintenance/维护说明.md"]:
        for url in re.findall(r"\]\(([^\n)]*)\)",md.read_text()):
            if not url.startswith(("http:","https:","#")) and not (md.parent/url.split("#")[0]).exists():
                raise ValueError(md.name+" missing target "+url)
            if "#node=" in url and url.split("#node=")[1].split("&")[0] not in ids:
                raise ValueError(md.name+" missing node "+url)
            n+=1
    print("Local delivery references",n)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live",action="store_true",help="Fetch deployed index and figures with curl.")
    p.add_argument("--private",action="store_true",help="Check local guide references.")
    args=p.parse_args()
    paths=expected_public()
    if args.private:check_docs()
    if args.live:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            checked=list(pool.map(compare,paths))
        print("Live assets with identical SHA-256",len(checked))


if __name__=="__main__":
    main()
