"""Flat, texture-free Blender delivery for the completed full-region product.

Run in background Blender with --factory-startup --disable-autoexec
--python-exit-code 1 --python scratch/m3/qa/class_blend.py --
<parent of product/> <destination.blend>. No render or input edits.
"""

from pathlib import Path
import argparse
import sys
import json
import tempfile
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scratch.m3.qa import instance_scene as io, instance_blend as native, preview_lod

# RGB is taken only from the project's macro7 vocabulary. RF proxies and
# instance IDs are never used to select a colour.
STYLE = {
    "unknown": ("黑", "未判定"),
    "building": ("红", "建筑"),
    "hard_ground": ("灰", "道路与铺装"),
    "woody_vegetation": ("深绿", "树木灌丛"),
    "grass": ("浅绿", "草地"),
    "bare_soil": ("棕", "裸土"),
    "water": ("蓝", "水面"),
    "vehicle": ("黄", "车辆"),
}
FAST = "01 全 A · 轻量浏览"
FULL = "02 全 A · 原始三角面"
TITLE = "全 A · 类别图例"
LIMIT = 1_250_000


def check_product(root, q, manifest):
    path = root / "product/manifest.json"
    info = json.loads(path.read_text())
    if (
        io.sha(path) != manifest
        or info.get("phase") == "layout_draft_only"
        or info["unit"] != "m"
        or info["up"] != "z"
        or info["faces"] != len(q["label_id"])
    ):
        raise ValueError("not the bound metric product")
    name = "bound/mesh_manifest.json"
    if io.sha(root / name) != info["inputs"][name]:
        raise ValueError("stale mesh manifest")
    mesh = json.loads((root / name).read_text())["meshes"]["A"]
    if mesh["provenance"]["region"] != "A" or mesh["target_frame"] != info["frame"]:
        raise ValueError("wrong region or frame")


def classes(labels, opts):
    if (
        list(STYLE) != opts["class_names"]
        or len(opts["semantic"]) != len(STYLE)
        or len(set(opts["semantic"] + [opts["empty"]])) != len(STYLE) + 1
        or labels.ndim != 1
        or not labels.size
        or labels.dtype.kind not in "iu"
        or labels.min() < 0
        or labels.max() >= len(STYLE)
    ):
        raise ValueError("bad labels or palette")
    return {int(i): opts["class_names"][i] for i in np.unique(labels)}


def frame(v):
    lo, hi = v.min(0).astype(float), v.max(0).astype(float)
    if not np.isfinite([lo, hi]).all() or np.any(hi[:2] <= lo[:2]):
        raise ValueError("bad scene extent")
    w, h = (hi - lo)[:2] * 1.10
    return ["全 A", *((lo + hi) * 0.5), w, h, 0, 90, 1600]


def legend(active, opts, light):
    rows = [TITLE, ""]
    for cid in [1, 2, 3, 4, 5, 6, 7, 0]:
        key = opts["class_names"][cid]
        color, title = STYLE[key]
        suffix = "" if cid in active else "（未出现）"
        rows.append(f"{color}  {title}  #{opts['semantic'][cid]}{suffix}")
    rows += ["白  无网格  #" + opts["empty"]]
    if light:
        rows += [
            "",
            "01  轻量浏览，边界有简化",
            "02  原始网格，用于核对",
            "从顶部场景菜单切换。",
        ]
    return "\n".join(rows)


def build(
    scene,
    tag,
    v,
    f,
    q,
    opt,
    active,
    view,
    materials,
    manifest,
    source=None,
    selection=None,
):
    import bpy

    exact = source is None
    scene.name = FULL if exact else FAST
    scene["manifest_sha256"] = manifest
    scene["original_mesh"] = exact
    scene["evidence"] = "0 unknown, 1 observed, 2 inferred"
    scene["usage"] = (
        "原始三角面，坐标单位为米" if exact else "简化浏览，勿用于测量或仿真"
    )
    folders = {}
    for key, (color, title) in STYLE.items():
        if key in active.values():
            folders[key] = native.collection(scene, f"{tag} {color} · {title}")
    native.cameras(scene, native.collection(scene, tag + " 视角"), [view])
    scene.camera.data.sensor_fit = "HORIZONTAL"
    scene.camera.data.passepartout_alpha = 0
    native.style(scene, [view], opt)
    group = io.grouping(q)
    keep = np.ones(len(f), bool) if selection is None else selection
    for code, ids in io.parts(group, keep):
        cid = int(q["label_id"][ids[0]])
        key = active[cid]
        folders_by_kind = dict.fromkeys("BCV", folders[key])
        obj = native.write_object(
            tag, code, ids, v, f, q, folders_by_kind, materials, opt
        )
        mat = obj.active_material
        if "semantic_class" not in mat:
            color, title = STYLE[key]
            mat.name = f"{color} · {title}  #{opt['semantic'][cid]}"
            mat["semantic_class"] = key
        if not exact:
            # Preview vertices are cell means, never original vertex IDs.
            obj.data.attributes["source_face"].name = "preview_face"
            obj.data.attributes["source_vertex"].name = "preview_vertex"
            a = obj.data.attributes.new("parent_face", "INT", "FACE")
            a.data.foreach_set("value", np.ascontiguousarray(source[ids], "i4"))
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.overlay.show_overlays = False
                space.region_3d.view_camera_zoom = -12
                space.shading.show_xray = False


def add_key(body):
    import bpy

    page = bpy.data.texts.new(TITLE)
    page.write(body)
    page.cursor_set(0, character=0)
    page.use_fake_user = True
    for area in bpy.context.screen.areas:
        if area.type == "PROPERTIES":
            area.type = "TEXT_EDITOR"
            pane = area.spaces.active
            pane.text = page
            pane.show_line_numbers = False
            pane.show_syntax_highlight = False
            pane.show_word_wrap = True
            pane.show_region_ui = False
            pane.font_size = 13
            pane.top = 0
            break
    else:
        raise ValueError("missing legend area")


def simplified(v, f, q, limit=LIMIT):
    if len(f) <= limit:
        return None
    # The budget is soft: original vehicle triangles and tiny groups
    # always take priority. Choose the smallest tested cell that fits.
    for step in (0.85, 1.0, 1.2, 1.6, 2.0):
        lod = preview_lod.collapse(v, f, q, step)
        if len(lod[1]) <= limit:
            break
    return step, lod


def read_selection(folder, manifest, n):
    # A review subset is never interpreted as an updated production mesh.
    report = folder / "report.json"
    data = json.loads(report.read_text())
    archive = folder / "subset.npz"
    if (
        data["product"] != manifest
        or data["faces"] != n
        or data["sha256"] != io.sha(archive)
        or not data["limit_m"] > 0
        or not np.isfinite(data["limit_m"])
    ):
        raise ValueError("unbound review selection")
    with np.load(archive, allow_pickle=False) as z:
        keep = z["keep"]
    if (
        keep.shape != (n,)
        or keep.dtype != bool
        or not keep.any()
        or data["keep"] != int(keep.sum())
        or data["removed"] != int((~keep).sum())
    ):
        raise ValueError("invalid review selection")
    return keep, dict(
        report=io.sha(report),
        subset=data["sha256"],
        threshold_m=data["limit_m"],
        removed=data["removed"],
    )


def preview_selection(v, f, q, mask, limit):
    if mask is None:
        return simplified(v, f, q, limit)
    ids = np.flatnonzero(mask)
    # Compact before clustering. Removed faces and unused vertices must
    # not affect the geometry or origin indices of the light view.
    used, inv = np.unique(f[ids].reshape(-1), return_inverse=True)
    subset = {k: values[ids] for k, values in q.items()}
    item = simplified(v[used], inv.reshape(-1, 3).astype("i4"), subset, limit)
    if item is None:
        return None
    step, (x, y, a, source) = item
    return step, (x, y, a, ids[source])


def save_checked(
    path, v, f, q, digest, opts, active, limit=LIMIT, review=None, boundary=None
):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.context.preferences.filepaths.save_version = 0
    view = frame(v)
    selected, metadata = (
        read_selection(review, digest, len(f)) if review is not None else (None, None)
    )
    if boundary is None:
        preview = preview_selection(v, f, q, selected, limit)
        guard_digest = None
    else:
        from scratch.m3.qa import preview_boundary

        preview, guard_digest = preview_boundary.restore(
            boundary, digest, metadata, v, f, q, selected, limit
        )
    default = bpy.context.scene
    exact = bpy.data.scenes.new(FULL) if preview else default
    materials = {}
    build(
        exact, "原", v, f, q, opts, active, view, materials, digest, selection=selected
    )
    if preview:
        step, (x, y, a, ids) = preview
        build(default, "简", x, y, a, opts, active, view, materials, digest, ids)
        default["cell_m"] = step
    note = legend(active, opts, bool(preview))
    if metadata is not None:
        for sc in bpy.data.scenes:
            sc["subset_report"] = metadata["report"]
            sc["usage"] = "删面检查副本。保留面号，勿用于测量或仿真。"
            sc["original_mesh"] = False
        note = (
            "跨空面检查副本 · 仅供比较\n"
            + f"隐藏 {metadata['removed']:,} 面，未作填补。\n"
            + note.replace("原始网格，用于核对", "筛选后原尺寸三角面")
        )
    if guard_digest is not None:
        default["boundary_report"] = guard_digest
        note += "\n\n开口边缘保留原三角面。\n轻量层仅用于浏览，\n核查以原始层为准。"
    add_key(note)
    bpy.context.view_layer.update()
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True):
        raise IOError(path)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=True, use_scripts=False)
    if (
        bpy.context.scene.name != (FAST if preview else FULL)
        or bpy.data.texts[TITLE].as_string() != note
        or bpy.context.scene.get("boundary_report") != guard_digest
        or not any(
            area.type == "TEXT_EDITOR"
            and area.spaces.active.text == bpy.data.texts[TITLE]
            for area in bpy.context.screen.areas
        )
    ):
        raise ValueError("invalid startup scene or legend")
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            s = area.spaces.active.shading
            if (
                s.type != "SOLID"
                or s.light != "FLAT"
                or s.color_type != "MATERIAL"
                or s.show_shadows
                or s.show_cavity
                or s.show_object_outline
            ):
                raise ValueError("invalid startup display")
    seen = {}

    def verify(name, verts, faces, pack, parents=None):
        scene = bpy.data.scenes[name]
        if (
            scene["manifest_sha256"] != digest
            or scene["original_mesh"] != (parents is None and metadata is None)
            or (
                metadata is not None
                and scene.get("subset_report") != metadata["report"]
            )
            or scene.camera.data.sensor_fit != "HORIZONTAL"
            or scene.display.shading.color_type != "MATERIAL"
        ):
            raise ValueError("scene binding")
        for obj in scene.objects:
            if obj.type == "MESH":
                mat = obj.active_material
                key = active[obj["macro_id"]]
                if (
                    mat["semantic_class"] != key
                    or len(obj.data.materials) != 1
                    or seen.setdefault(key, mat.name) != mat.name
                ):
                    raise ValueError("incorrect class colour")
        return native.verify_mesh(
            scene,
            verts,
            faces,
            pack,
            io.grouping(pack),
            selected
            if parents is None and selected is not None
            else np.ones(len(faces), bool),
            opts,
            parents,
        )

    result = dict(
        original=verify(FULL, v, f, q),
        manifest=digest,
        legend=note,
        startup=bpy.context.scene.name,
        blender=bpy.app.version_string,
    )
    if preview:
        result.update(light=verify(FAST, x, y, a, ids), step_m=step)
    if guard_digest is not None:
        result["boundary_report"] = guard_digest
    if metadata is not None:
        result["subset"] = metadata
    if set(seen) != set(active.values()):
        raise ValueError("lost semantic class")
    result.update(
        class_colours=seen,
        palette=opts["semantic"],
        sha256=io.sha(path),
        size_bytes=path.stat().st_size,
    )
    return result


def run(root, out, review=None, boundary=None):
    if out.suffix != ".blend" or out.exists() or out.with_suffix(".json").exists():
        raise ValueError("need a fresh .blend destination")
    if review is not None and out.name == "A_macro7.blend":
        raise ValueError("use a separate filename for subset review")
    v, f, q, digest = io.load_product(root)
    check_product(root, q, digest)
    opts = io.options()
    active = classes(q["label_id"], opts)
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / out.name
        result = save_checked(
            path, v, f, q, digest, opts, active, review=review, boundary=boundary
        )
        result["code"] = {
            p.name: io.sha(p)
            for p in map(
                Path, [__file__, native.__file__, preview_lod.__file__, io.__file__]
            )
        }
        path.with_suffix(".json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
        path.rename(out)
        path.with_suffix(".json").rename(out.with_suffix(".json"))
    print(
        "Verified", out, result["original"]["triangles"], result["sha256"], flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument(
        "--boundary", type=Path, help="directory of verified opening constraints"
    )
    run(**vars(parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])))
