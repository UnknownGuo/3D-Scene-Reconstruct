"""Checked publication of paired outputs. All execution takes place in a new staging directory."""

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess

from coreio import fingerprint, load, require, sha
from ..lod22.snapshot import Inputs, resolve
from .compiler import SOURCE, compile_scene
from .reopen import VERTEX_LIMIT_M
from .rtmodel import digest, readmesh


@dataclass(frozen=True)
class Tools:
    blender: str
    rt_python: str


def _check_payload(folder, manifest, report):
    expected = (
        "geo.py",
        "geo_transform.json",
        "materials.json",
        "manifest.json",
        "scene.xml",
        "scene_tools.py",
        "rtmodel.py",
    )
    require(report["file_sha256"] == {f: sha(folder / f) for f in expected}, "RT payload changed")
    for name, key in (
        ("faces.bin", "face_hash"),
        ("topology/surface.npz", "terrain_index_sha256"),
        ("topology/prototypes.npz", "prototypes_sha256"),
    ):
        require(sha(folder / name) == manifest[key], "changed " + name)
    for mesh in [manifest["terrain"], *manifest["objects"]]:
        path = mesh["mesh"] if "mesh" in mesh else mesh["file"]
        vertices, faces = readmesh(folder / path)
        require(
            digest(vertices) == mesh["xyz_sha256"] and digest(faces) == mesh["tri_sha256"],
            "changed geometry " + path,
        )


def check_pair(work: Path):
    """Bind both readbacks to the actual manifest, blend and stage in this directory."""
    manifest = load(work / "rt/manifest.json")
    rt = load(work / "rt_check.json")
    blend = load(work / "blend_check.json")
    options = load(work / "load_options.json")
    _check_payload(work / "rt", manifest, rt)
    require(
        options["xml"] == "rt/scene.xml"
        and manifest["scene"] == "scene.xml"
        and options["merge_shapes"] is False
        and options["path_solver"] == manifest["solver_options"],
        "changed load options",
    )
    require(
        rt["merge_shapes"] is False
        and rt.get("all_positions_bitwise") is True
        and rt.get("all_indices_bitwise") is True
        and blend.get("topology_match") is True
        and blend.get("colors_match") is True
        and blend.get("terrain_all_faces_once") is True,
        "unverified scene geometry",
    )
    worst = blend.get("max_vertex_m")
    require(
        blend.get("finite_geometry") is True
        and blend.get("all_layers_world") is True
        and type(worst) in (int, float) and 0 <= worst < VERTEX_LIMIT_M,
        "unverified Blender vertex distances, rerun reopen.py",
    )
    stamp = sha(work / "rt/manifest.json")
    tires = work / "tire_clearance.json"
    require(
        tires.is_file() and sha(tires) == options.get("tire_clearance_sha256"),
        "missing or changed tire clearance report",
    )
    clearance = load(tires)
    require(
        clearance["manifest_sha256"] == stamp
        and manifest.get("tire_result_sha256") == fingerprint(clearance["result"])
        and manifest.get("a5_vehicle_contact") is not None
        and manifest["a5_vehicle_contact"] == clearance.get("a5_vehicle_contact"),
        "unbound tire clearance or A5 vehicle contact",
    )
    require(
        stamp
        == rt["file_sha256"]["manifest.json"]
        == blend["manifest_sha256"]
        == options["manifest_sha256"],
        "different manifest",
    )
    require(options["scene_sha256"] == sha(work / "rt/scene.xml"), "scene changed")
    require(blend["model_sha256"] == sha(work / "model.blend"), "model changed")
    for report in (rt, blend):
        require(
            report["status"] == "pass"
            and report["scope"] == "scene"
            and report["stage"] == manifest["stage"]
            and report["site"] == manifest["site"],
            "invalid release report",
        )
    require(rt["faces"] == manifest["faces"] == blend["rt_faces"], "different face counts")
    require(
        rt["mesh_id_count"] == manifest["object_count"] == blend["full"], "different object counts"
    )
    require(
        manifest["mode"] == "welded"
        and not manifest["merge_shapes"]
        and manifest["solver_options"] == dict(diffraction=True, edge_diffraction=False),
        "unexpected scene options",
    )
    return manifest


def _run_checks(work, tools):
    env = os.environ.copy()
    env.pop("P12_BLENDER_AUDIT", None)
    rt = [tools.rt_python, "-I", SOURCE / "check_rt.py", work / "rt", work / "rt_check.json"]
    blender = [tools.blender, "-b", "--factory-startup", "-t", "3", "--disable-autoexec"]

    def script(name):
        return ["--python-exit-code", "4", "--python", SOURCE / name, "--", work]

    subprocess.run(rt, env=env, check=True)
    subprocess.run([*blender, *script("blend.py")], env=env, check=True)
    subprocess.run([*blender, work / "model.blend", *script("reopen.py")], env=env, check=True)


def publish(
    inputs: Inputs, destination: Path, tools: Tools, *, trace_root: Path | None = None
) -> Path:
    """Publish only when both processes passed. Preserve failed work for diagnosis."""
    output = destination.resolve() / inputs.site
    require(not output.exists() and not output.is_symlink(), "new destination required")
    if trace_root is not None:
        require(
            not trace_root.resolve().is_relative_to(destination.resolve()),
            "private trace must be outside destination",
        )
    snapshot = resolve(inputs)
    work = output.with_name("." + output.name + ".assembling")
    work.mkdir(parents=True, exist_ok=False)
    compile_scene(snapshot, work, trace_root=trace_root)
    _run_checks(work, tools)
    manifest = check_pair(work)
    gate = manifest["a5_vehicle_contact"]
    print("A5 vehicle contact", gate["status"], gate["reasons"], flush=True)
    tires = load(work / "tire_clearance.json")["result"]
    print("Tire clearance", tires["status"], "negative", tires["negative"],
          "fully covered", tires["fully_covered"], "expected", tires["expected"], flush=True)
    require(not output.exists() and not output.is_symlink(), "destination appeared during assembly")
    work.rename(output)
    return output
