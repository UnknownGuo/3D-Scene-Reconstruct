"""Read-only Blender inspection copy of the original building-class triangles.

Run in background factory Blender with --disable-autoexec and --python-exit-code 1.
The candidate key and the accepted building ID remain distinct. No new mesh
surface, semantic vote, material proxy, class promotion, texture or image.
"""

from pathlib import Path
import argparse
import tempfile
import json
import sys
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scratch.m3.qa import (
    class_blend as flat,
    instance_scene as io,
    instance_blend as native,
)

CORE = "01 核心 · 含跨界整组"
WATCH = "02 复核 · 待辨对象"
ALL = "03 全 A · 建筑类"
FOLDERS = (
    "已编号",
    "待复核 · 疑似漏收",
    "待复核 · 疑似树冠",
    "其他未编号",
    "未归属候选",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def index_cases(q, idx, catalog, boundary, trial):
    lab = q["label_id"]
    owner = q["building_instance_id"]
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or idx.shape != lab.shape
        or owner.shape != lab.shape
        or idx.min() < 0
        or idx.max() != len(catalog)
        or (idx[lab != 1] > 0).any()
        or (owner[idx == 0] != 0).any()
    ):
        raise ValueError("bad candidate source")
    counts = np.bincount(idx[lab == 1], minlength=len(catalog) + 1)
    assigned = np.zeros(len(catalog) + 1, int)
    cases = {}
    for k, (c, r, v) in enumerate(
        zip(catalog, boundary["profiles"], trial["rows"], strict=True), 1
    ):
        ident = c["building"] or 0
        if (
            c["core"] != k
            or r["candidate"] != k
            or v["core"] != k
            or c["building"] != r["official"]
            or r["official"] != v["official"]
            or counts[k] != c["faces"]
            or c["faces"] != sum(v["all_faces"])
            or not counts[k]
            or bool(ident) != (c["gate"] == "accepted")
            or r["top_m2"]["E"] != r["top_m2"]["EC"] + r["top_m2"]["outside"]
        ):
            raise ValueError("unbound candidate")
        assigned[k] = ident
        flag = v["trial"]
        if flag == "building_review" and not ident:
            folder = 1
        elif flag == "canopy_conflict" and ident:
            folder = 2
        elif flag in ("unchanged", "no_profile"):
            folder = 0 if ident else 3
        else:
            raise ValueError("invalid trial")
        title = (f"原编号 {ident:02}" if ident else "未编号") + [
            "",
            " · 漏收疑点",
            " · 树冠疑点",
            " · 原拒绝项",
        ][folder]
        cases[k] = dict(
            title=f"C{k:02} · {title}",
            folder=folder,
            original=ident,
            core_visible=r["top_m2"]["EC"] > 0,
            crosses=min(r["top_m2"]["EC"], r["top_m2"]["outside"]) > 0,
            watch=folder in (1, 2),
            faces=int(counts[k]),
            gate=c["gate"],
            height=float(c["height_p98_m"]),
        )
    if (
        not np.array_equal(owner, assigned[idx])
        or sorted(assigned[assigned > 0].tolist())
        != list(range(1, 1 + int(np.count_nonzero(assigned))))
        or int(counts[0]) != sum(trial["without_core"])
        or [i for i, c in cases.items() if c["folder"] == 1] != trial["review"]
        or [i for i, c in cases.items() if c["folder"] == 2] != trial["flagged"]
        or [i for i, c in cases.items() if c["crosses"]]
        != boundary["candidates"]["both"]
    ):
        raise ValueError("owner or review mismatch")
    if counts[0]:
        cases[0] = dict(
            title="未归属 · 建筑标签",
            folder=4,
            original=0,
            core_visible=False,
            crosses=False,
            watch=False,
            faces=int(counts[0]),
            gate="no_candidate",
            height=None,
        )
    return cases


def subsets(cases):
    return {
        CORE: [k for k, c in cases.items() if c["core_visible"]],
        WATCH: [k for k, c in cases.items() if c["watch"]],
        ALL: list(cases),
    }


def save(path, v, f, q, idx, cases, manifest, opt):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.context.preferences.filepaths.save_version = 0
    first = bpy.context.scene
    first.name = CORE
    home = {
        ALL: bpy.data.scenes.new(ALL),
        WATCH: bpy.data.scenes.new(WATCH),
        CORE: first,
    }
    grouping = io.grouping(q)
    subsets_ = subsets(cases)
    objects = {}
    mats = {}
    views = {}
    for title, scene in home.items():
        keys = subsets_[title]
        if not keys:
            raise ValueError("empty review scene")
        scene["manifest_sha256"] = manifest
        scene["usage"] = "原始建筑标签的检查子集。待复核项未改变原编号。"
        scene["origin"] = "source_face / source_vertex"
        groups = {
            i: native.collection(scene, title[:2] + " · " + name)
            for i, name in enumerate(FOLDERS)
            if any(cases[k]["folder"] == i for k in keys)
        }
        keep = (q["label_id"] == 1) & np.isin(idx, keys)
        frame = flat.frame(v[np.unique(f[keep])])
        frame[0] = title
        cameras = native.collection(scene, title[:2] + " · 顶视")
        native.cameras(scene, cameras, [frame])
        scene.camera.data.sensor_fit = "HORIZONTAL"
        scene.camera.hide_select = True
        native.style(scene, [frame], opt)
        for key in keys:
            c = cases[key]
            folder = groups[c["folder"]]
            if key in objects:
                folder.objects.link(objects[key])
                continue
            src = np.flatnonzero((idx == key) & (q["label_id"] == 1))
            if len(src) != c["faces"]:
                raise ValueError("candidate source changed")
            obj = native.write_object(
                "检查",
                int(grouping[src[0]]),
                src,
                v,
                f,
                q,
                dict.fromkeys("BCV", folder),
                mats,
                opt,
            )
            obj.name = obj.data.name = c["title"]
            obj["candidate_id"] = key
            obj["watch"] = c["watch"]
            obj["crosses_core"] = c["crosses"]
            obj["original_gate"] = c["gate"]
            if key:
                obj["height_p98_m"] = c["height"]
                obj["evidence_link"] = (
                    f"https://3d.mingqiguo.com/#node=3E-10&case=C{key:02}"
                )
            objects[key] = obj
        views[title] = dict(
            candidates=sum(k != 0 for k in keys),
            meshes=len(keys),
            original_ids=sum(bool(cases[k]["original"]) for k in keys),
            faces=int(keep.sum()),
        )
    for screen in bpy.data.screens:
        for ar in screen.areas:
            if ar.type == "VIEW_3D":
                panel = ar.spaces.active
                panel.region_3d.view_camera_zoom = -13
                panel.overlay.show_overlays = True
                panel.overlay.show_outline_selected = True
                panel.overlay.show_text = False
                panel.shading.show_xray = False
    guide = "\n".join(
        [
            "粗模核查 · 原始建筑面",
            "红色沿用建筑分类。",
            "其他类别未显示。",
            "白底不表示缺面。",
            "",
            "01 核心与跨界整组",
            "02 疑点，仅供复核",
            "03 全区建筑标签",
            "",
            "C 为候选编号。",
            "未编号项仍未通过。",
            "疑似树冠保留原色。",
            "",
            "点选右上列表，",
            "小键盘 . 聚焦。",
            "可在网站 3E-10",
            "用 C 编号查对应证据。",
        ]
    )
    flat.add_key(guide)
    bpy.context.view_layer.update()
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True):
        raise IOError(path)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=True, use_scripts=False)
    if (
        bpy.context.scene.name != CORE
        or bpy.data.texts[flat.TITLE].as_string() != guide
        or len(bpy.data.meshes) != len(cases)
        or set(bpy.data.scenes.keys()) != set(views)
        or len(bpy.data.materials) != 1
        or bpy.data.libraries
        or any(t.use_module for t in bpy.data.texts)
    ):
        raise ValueError("bad startup or extra data")
    for scene in bpy.data.scenes:
        keys = subsets_[scene.name]
        keep = (q["label_id"] == 1) & np.isin(idx, keys)
        result = native.verify_mesh(scene, v, f, q, grouping, keep, opt)
        found = set()
        for obj in scene.objects:
            if obj.type == "CAMERA":
                continue
            k = obj["candidate_id"]
            indices = np.empty(len(obj.data.polygons), "i4")
            obj.data.attributes["source_face"].data.foreach_get("value", indices)
            case = cases[k]
            if (
                k in found
                or len(indices) != case["faces"]
                or np.any(idx[indices] != k)
                or obj.name != case["title"]
                or bool(obj["watch"]) != case["watch"]
                or bool(obj["crosses_core"]) != case["crosses"]
                or obj["building_id"] != case["original"]
                or obj["original_gate"] != case["gate"]
                or obj["macro_id"] != 1
            ):
                raise ValueError("wrong candidate readback")
            found.add(k)
        if found != set(keys) or result["triangles"] != views[scene.name]["faces"]:
            raise ValueError("lost scene members")
    return views


def run(root, boundary, trial, out):
    if out.suffix != ".blend" or out.exists() or out.with_suffix(".json").exists():
        raise FileExistsError(out)
    v, f, q, manifest = io.load_product(root)
    flat.check_product(root, q, manifest)
    opt = io.options()
    footprint = read(boundary)
    source = read(trial)
    trial_data = source["trial"]
    folder = root / "bodies"
    cat = read(folder / "catalog.json")
    if (
        footprint["product"] != manifest
        or trial_data["product"] != manifest
        or footprint["catalog"] != io.sha(folder / "catalog.json")
        or cat["sha256"] != io.sha(folder / "cores.npz")
        or read(root / "product/manifest.json")["inputs"]["bodies/catalog.json"]
        != footprint["catalog"]
    ):
        raise ValueError("review input changed")
    with np.load(folder / "cores.npz") as c:
        idx = c["candidate"]
    cases = index_cases(q, idx, cat["candidates"], footprint, trial_data)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / out.name
        views = save(path, v, f, q, idx, cases, manifest, opt)
        report = dict(
            views=views,
            startup=CORE,
            manifest=manifest,
            boundary=io.sha(boundary),
            trial=io.sha(trial),
            sha256=io.sha(path),
            size_bytes=path.stat().st_size,
            color=opt["semantic"][1],
            code={
                x.name: io.sha(x)
                for x in map(
                    Path, [__file__, native.__file__, flat.__file__, io.__file__]
                )
            },
            note="Original building class only, shared objects. No automatic approval of review items. Blank background hides other classes and does not indicate missing geometry.",
        )
        path.with_suffix(".json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        path.rename(out)
        path.with_suffix(".json").rename(out.with_suffix(".json"))
    print(views, report["sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root boundary trial out".split():
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args(sys.argv[sys.argv.index("--") + 1 :])))
