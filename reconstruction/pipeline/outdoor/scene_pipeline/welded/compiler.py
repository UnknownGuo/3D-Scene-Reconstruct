"""Compile the shared geometry once. Blender reads the same vertices and face ledger as RT."""

from pathlib import Path
import shutil

import json
from coreio import fingerprint, require, save as save_private, sha
from ..contact import vehicle_contact
from ..lod22.snapshot import Snapshot
from .exchange import EV, MAT, default
from .facets import PARTS
from .materials import palette
from .meshes import write_meshes
from .rtmodel import FACETS, emit_xml, validate_xml
from .tires import from_welded

SOURCE = Path(__file__).resolve().parent


def _attach_decisions(snapshot, manifest):
    if snapshot.decision_sha is None:
        return
    manifest["building_decision_sha256"] = snapshot.decision_sha
    if snapshot.terrain_replay is not None:
        manifest["decision_terrain_replay"] = snapshot.terrain_replay
    for key, decision in snapshot.decisions.items():
        record = dict(
            updated=decision["replace"],
            baseline_sha256=decision["base_sha"],
            reasons=decision["reasons"],
        )
        if decision["replace"]:
            record.update(method=decision["method"], mode=decision["mode"])
        manifest["entities"][key]["stage2"] = record


def _write_json(path, document):
    # These bytes, including field order and the final newline, define the legacy release ID.
    payload = json.dumps(document, ensure_ascii=False, allow_nan=False, indent=1, default=default)
    with path.open("x", encoding="utf8") as handle:
        handle.write(payload + "\n")


def compile_scene(snapshot: Snapshot, work: Path, *, trace_root: Path | None = None):
    """Write into a new staging directory, never edit a delivered scene."""
    if trace_root is not None:
        require(
            not trace_root.resolve().is_relative_to(work.resolve()),
            "private trace must be outside delivery",
        )
    trace = {} if trace_root is not None else None
    inputs = snapshot.inputs
    rt = work / "rt"
    rt.mkdir(parents=True, exist_ok=False)
    for name in ("geo.py", "scene_tools.py", "rtmodel.py"):
        shutil.copyfile(SOURCE / name, rt / name)
    (rt / "__init__.py").write_text('"""Welded scene in local XYZ metres."""\n', encoding="utf8")
    (rt / "README.md").write_text(
        "# 焊接场景\n\n"
        "网格采用局部 XYZ 米制坐标，Z 轴向上。地形按材质保留索引，闭合实体各用一份焊接网格。\n\n"
        "在独立的 Sionna RT 2.2 环境中运行 `python scene_tools.py` 检查加载。"
        "仿真参数见 `manifest.json` 的 `solver_options`。材质库使用工程等效参数，未经现场标定。"
        "同级交付目录的 `model.blend` 来源于这一版网格。手工编辑不会回写本目录。\n",
        encoding="utf8",
    )
    shutil.copyfile(inputs.geo_transform, rt / "geo_transform.json")
    require(sha(rt / "geo_transform.json") == snapshot.geo_sha, "coordinate frame changed")
    materials = palette()
    _write_json(rt / "materials.json", materials)
    geometry = write_meshes(snapshot, rt, trace=trace)
    emit_xml(rt, geometry["objects"], materials)
    validate_xml(rt, geometry["objects"])
    manifest = dict(
        schema="nuaa.scene.1",
        site=inputs.site,
        title=inputs.title,
        stage=inputs.stage,
        export_scope="scene",
        units="metres",
        axes="XYZ Z-up",
        scene="scene.xml",
        mode="welded",
        merge_shapes=False,
        solver_options=dict(diffraction=True, edge_diffraction=False),
        origin="geo_transform.json",
        material_library="materials.json",
        physical_baseline="engineering_proxy",
        acceptance="see delivery gate report",
        bbox_m=geometry["bbox_m"],
        entities=geometry["entities"],
        objects=geometry["objects"],
        object_count=geometry["object_count"],
        entity_count=geometry["entity_count"],
        solid_counts=geometry["solid_counts"],
        faces=geometry["faces"],
        building_updates=sorted(key for key, row in snapshot.decisions.items() if row["replace"]),
        source_labels=list(EV),
        material_names=MAT,
        roles=PARTS,
        terrain=geometry["terrain"],
        face_schema=FACETS.descr,
        face_labels="faces.bin",
        face_count=geometry["faces"],
        face_hash=sha(rt / "faces.bin"),
        terrain_index_sha256=sha(rt / "topology/surface.npz"),
        prototypes_sha256=sha(rt / "topology/prototypes.npz"),
        assembly_receipts={
            key: snapshot.receipts[key]
            for key in ("building", "objects", "terrain", "replacement")
            if key in snapshot.receipts
        },
    )
    _attach_decisions(snapshot, manifest)
    report = from_welded(rt, manifest)
    gate = vehicle_contact(report, snapshot.vehicle_contacts)
    manifest["a5_vehicle_contact"] = gate
    manifest["tire_result_sha256"] = fingerprint(report)
    _write_json(rt / "manifest.json", manifest)
    manifest_sha = sha(rt / "manifest.json")
    tires = work / "tire_clearance.json"
    _write_json(tires, dict(manifest_sha256=manifest_sha, result=report, a5_vehicle_contact=gate))
    _write_json(
        work / "load_options.json",
        dict(
            xml="rt/scene.xml",
            merge_shapes=False,
            path_solver=manifest["solver_options"],
            scene_sha256=sha(rt / "scene.xml"),
            manifest_sha256=manifest_sha,
            tire_clearance_sha256=sha(tires),
        ),
    )
    if trace_root is not None:
        path = trace_root / sha(rt / "manifest.json") / "links.json"
        private = dict(site=inputs.site, sources=trace, probe=False)
        if path.exists():
            require(json.loads(path.read_text(encoding="utf8")) == private, "trace conflict")
        else:
            save_private(path, private)
    return manifest
