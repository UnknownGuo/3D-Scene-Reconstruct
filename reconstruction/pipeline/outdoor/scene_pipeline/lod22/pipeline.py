"""Run the whole-scene stage from the current Outdoor structure revision."""

from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
import re
import shutil

from coreio import BL, load, log, require, save, sha

from ..bridge import build_exchange
from ..candidates import MODES
from ..welded.release import Tools, publish
from .policy import RULES
from .review import regularize


@dataclass(frozen=True)
class Run:
    site: str
    title: str
    work: Path
    destination: Path
    tools: Tools


def request(args, raw: Path, jobs: Path) -> Run:
    require(not args.building, "LoD2.2 reviews the whole scene, omit --building")
    require(
        re.fullmatch(r"[A-Za-z0-9_]+", args.id), "LoD2.2 ID requires letters, digits or underscores"
    )
    require(
        args.lod22_work and args.dest and args.rt_python,
        "--through lod22 needs --lod22-work, --dest and --rt-python",
    )
    title = args.title if args.title is not None else args.id
    require(title.strip(), "empty scene title")
    work, dest = args.lod22_work.resolve(), args.dest.resolve()
    require(
        not args.lod22_work.is_symlink() and not work.exists(),
        "new private LoD2.2 work directory required",
    )
    require(not dest.exists() or dest.is_dir(), "destination must be a directory")
    for path in (dest / args.id, dest / ("." + args.id + ".assembling")):
        require(not path.exists() and not path.is_symlink(), "new delivery directory required")
    paths = [jobs.resolve(), raw.resolve(), work, dest]
    for i, path in enumerate(paths):
        for other in paths[:i]:
            require(
                not path.is_relative_to(other) and not other.is_relative_to(path),
                "separate jobs, survey, private work and delivery directories",
            )
    require(
        shutil.which(str(BL)) and shutil.which(args.rt_python),
        "missing Blender or RT Python executable",
    )
    # Some libigl builds omit the self-intersection backend. Check before starting dense stereo.
    from igl.copyleft.cgal import remesh_self_intersections

    require(callable(remesh_self_intersections), "missing CGAL intersection backend")
    return Run(args.id, title, work, dest, Tools(str(BL), args.rt_python))


def finish(coarse: Path, run: Run) -> Path:
    """Preserve the LoD1 and reviewed snapshots on failure. Only publish verified endpoints."""
    run.work.mkdir(parents=True, exist_ok=False)
    meta = run.work / "run_meta.json"
    packages = ("libigl", "manifold3d", "numpy", "scipy", "shapely", "trimesh", "pycolmap")
    save(
        meta,
        dict(
            site=run.site,
            batch=coarse.name,
            revision=load(coarse / "instance.json")["revision"],
            packages={k: version(k) for k in packages},
            modes=MODES,
            admission=asdict(RULES),
            model_only=True,
            export_mode="welded",
        ),
    )
    base = build_exchange(coarse, run.work / "lod1", run.site, run.title)
    log("LoD1 exchange", base.base.parent / "exchange.json")
    assembled = regularize(coarse, base, run.work / "lod22")
    ledger = assembled.lod22 / run.site / "decisions.json"
    summary = load(ledger)
    log("LoD2.2 approved", summary["n_swap"], "of", summary["count"], "buildings", ledger)
    output = publish(assembled, run.destination, run.tools, trace_root=run.work / "trace")
    save(
        run.work / "complete.json",
        dict(
            site=run.site,
            run_meta_sha=sha(meta),
            n_source=summary["count"],
            n_swap=summary["n_swap"],
            structure_sha=sha(coarse / "timeline/structure.json"),
            exchange_sha=sha(run.work / "lod1/exchange.json"),
            decision_sha=sha(ledger),
            manifest_sha=sha(output / "rt/manifest.json"),
            model_sha=sha(output / "model.blend"),
            rt_check_sha=sha(output / "rt_check.json"),
            blend_check_sha=sha(output / "blend_check.json"),
            paired_export="PASS",
            a5_vehicle_contact=load(output / "tire_clearance.json")["a5_vehicle_contact"],
            tire_clearance_sha=sha(output / "tire_clearance.json"),
        ),
    )
    log("LoD2.2", output / "model.blend", output / "rt/scene.xml")
    return output
