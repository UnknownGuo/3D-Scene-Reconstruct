"""A separate flat-colour review of a bound, inference-only paving proposal.

Run in the same background Blender as class_blend. Reuse both original
geometries. The normal lightweight view and a candidate lightweight view
are directly comparable in the scene selector. Never write into a release.
"""

from pathlib import Path
import argparse
import json
import sys
import tempfile
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scratch.m3.qa import class_blend as flat, preview_boundary

io = flat.io
BASE = "03 轻量 · 原版对照"
FAST = "01 轻量 · 铺装候选"
FULL = "02 原始网格 · 铺装候选"


def read_delta(path, report, manifest, q):
    meta = json.loads(report.read_text())
    if (
        meta["split"] != "train"
        or meta["bound"]["product"] != manifest
        or meta["patch"] != io.sha(path)
        or meta["projection"]["outside"] != 0
        or meta["evidence"] != 2
    ):
        raise ValueError("unverified paving selection")
    with np.load(path, allow_pickle=False) as z:
        ids = z["source_face"]
        if (
            ids.ndim != 1
            or ids.dtype.kind != "i"
            or len(ids) == 0
            or len(ids) != meta["steps"]["anchored"]
            or ids[0] < 0
            or ids[-1] >= len(q["label_id"])
            or (ids[1:] <= ids[:-1]).any()
        ):
            raise ValueError("invalid face numbers")
        for name, value in (
            ("old", 5),
            ("label", 2),
            ("evidence", 2),
            ("old_evidence", q["evidence_type"][ids]),
        ):
            a = z[name]
            if a.dtype != np.uint8 or a.shape != ids.shape or not (a == value).all():
                raise ValueError("invalid face delta")
        if (q["label_id"][ids] != 5).any() or not np.isin(
            q["evidence_type"][ids], [1, 2]
        ).all():
            raise ValueError("not soil")
    return ids, meta["patch"]


def apply_copy(q, preview, parents, ids):
    if (
        parents.ndim != 1
        or parents.dtype.kind != "i"
        or not parents.size
        or parents[0] < 0
        or parents[-1] >= len(q["label_id"])
        or (parents[1:] <= parents[:-1]).any()
        or q.keys() != preview.keys()
        or any(not np.array_equal(a[parents], preview[k]) for k, a in q.items())
    ):
        raise ValueError("foreign preview")
    full = dict(q)
    for k in ("label_id", "evidence_type"):
        full[k] = q[k].copy()
        full[k][ids] = 2
    altered = np.flatnonzero(full["label_id"] != q["label_id"])
    if not np.array_equal(altered, ids):
        raise ValueError("inconsistent delta")
    light = {k: a[parents] for k, a in full.items()}
    count = int(np.count_nonzero(light["label_id"] != preview["label_id"]))
    if count != len(np.intersect1d(ids, parents, assume_unique=True)):
        raise ValueError("unexpected preview changes")
    return full, light, count


def verify_settings(bpy, note):
    areas = bpy.context.screen.areas
    panes = [area.spaces.active for area in areas if area.type == "VIEW_3D"]
    if (
        bpy.context.scene.name != FAST
        or set(bpy.data.scenes.keys()) != {FAST, FULL, BASE}
        or bpy.data.texts[flat.TITLE].as_string() != note
        or not any(
            a.type == "TEXT_EDITOR"
            and a.spaces.active.text == bpy.data.texts[flat.TITLE]
            for a in areas
        )
        or not panes
    ):
        raise ValueError("unmarked preview")
    for space in panes:
        s = space.shading
        if (
            s.type != "SOLID"
            or s.light != "FLAT"
            or s.color_type != "MATERIAL"
            or s.show_shadows
            or s.show_cavity
            or s.show_object_outline
            or s.show_xray
            or space.overlay.show_overlays
        ):
            raise ValueError("invalid preview shading")


def save(path, root, boundary, patch, report):
    import bpy

    v, f, q, manifest = io.load_product(root)
    flat.check_product(root, q, manifest)
    opts = io.options()
    active = flat.classes(q["label_id"], opts)
    (step, (x, y, old, parents)), guard = preview_boundary.restore(
        boundary, manifest, None, v, f, q, None, flat.LIMIT
    )
    ids, sha = read_delta(patch, report, manifest, q)
    full, light, count = apply_copy(q, old, parents, ids)
    if not count or any(
        flat.classes(p["label_id"], opts) != active for p in (full, light, old)
    ):
        raise ValueError("lost a class or no visible proposal")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.context.preferences.filepaths.save_version = 0
    view = flat.frame(v)
    mats = {}
    data = {
        FAST: ("简", x, y, light, parents),
        FULL: ("候", v, f, full, None),
        BASE: ("原", x, y, old, parents),
    }
    for name, (tag, vertices, faces, pack, source) in data.items():
        scene = bpy.context.scene if name == FAST else bpy.data.scenes.new(name)
        flat.build(
            scene,
            tag,
            vertices,
            faces,
            pack,
            opts,
            active,
            view,
            mats,
            manifest,
            source,
        )
        scene.name = name
        scene["usage"] = "原版轻量对照" if name == BASE else "铺装推断候选，仅供比较"
        scene["original_labels"] = name == BASE
        if name != BASE:
            scene["proposal_sha256"] = sha
        if source is not None:
            scene["cell_m"] = step
            scene["boundary_report"] = guard
    note = (
        f"铺装候选 · 未采用\n原网格 {len(ids):,} 面由棕改灰。\n改色均为推断，未补面。\n\n"
        "顶部场景菜单可切换\n01  候选 · 轻量浏览\n02  候选 · 全部原面\n03  原版 · 轻量对照\n\n"
        + flat.legend(active, opts, False)
        + "\n\n轻量视图沿用原版简化边界。\n以 02 的原面为准。"
    )
    flat.add_key(note)
    bpy.context.view_layer.update()
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True):
        raise IOError(path)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=True, use_scripts=False)
    verify_settings(bpy, note)
    checked = {}
    for name, (_, vertices, faces, pack, source) in data.items():
        scene = bpy.data.scenes[name]
        if (
            scene.get("manifest_sha256") != manifest
            or scene["original_mesh"] != (name == FULL)
            or scene["original_labels"] != (name == BASE)
            or scene.get("proposal_sha256") != (None if name == BASE else sha)
            or scene.get("boundary_report") != (None if name == FULL else guard)
            or scene.camera.data.sensor_fit != "HORIZONTAL"
            or scene.display.shading.color_type != "MATERIAL"
        ):
            raise ValueError("invalid saved provenance")
        checked[name] = flat.native.verify_mesh(
            scene,
            vertices,
            faces,
            pack,
            io.grouping(pack),
            np.ones(len(faces), bool),
            opts,
            source,
        )
        if checked[name]["class_materials"] != checked[FAST]["class_materials"]:
            raise ValueError("inconsistent palette across scenes")
    return dict(
        blender=bpy.app.version_string,
        sha256=io.sha(path),
        size_bytes=path.stat().st_size,
        manifest=manifest,
        boundary_report=guard,
        step_m=step,
        proposal=sha,
        verification=io.sha(report),
        startup=FAST,
        legend=note,
        palette=opts["semantic"],
        changed_faces=len(ids),
        light_changed=count,
        light=checked[FAST],
        full=checked[FULL],
        baseline_light=checked[BASE],
        code={
            p.name: io.sha(p)
            for p in map(
                Path,
                [
                    __file__,
                    flat.__file__,
                    flat.native.__file__,
                    io.__file__,
                    preview_boundary.__file__,
                    flat.preview_lod.__file__,
                ],
            )
        },
    )


def run(root, boundary, patch, report, out):
    if (
        out.name != "A_paving_review.blend"
        or out.exists()
        or out.with_suffix(".json").exists()
    ):
        raise ValueError("new review destination needed")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / out.name
        result = save(path, root, boundary, patch, report)
        path.with_suffix(".json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
        path.rename(out)
        path.with_suffix(".json").rename(out.with_suffix(".json"))
    print(
        "Verified full and light scenes",
        result["changed_faces"],
        result["light_changed"],
        result["sha256"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "boundary", "patch", "report", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])))
