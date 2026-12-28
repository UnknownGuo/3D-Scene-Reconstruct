"""Main survey entry. Keep component versions immutable. Retain the original, terrain and structure stages."""

import subprocess

import integrated
import product
import workflow
from coreio import P, V, X, env, exclusive, load, log, path_for, require, save, sha
from lock_scene import mutable, verify
from scene_pipeline.contracts import STRUCTURE_OUTPUTS
from scene_pipeline.rounds import check_handover


def revision():
    code = integrated.revision()
    names = [
        "run_outdoor.sh",
        "runner.py",
        "plateaus.py",
        "spans.py",
        "structure_pass.py",
        "structure.sh",
        "BROAD.md",
        "TILED.md",
        "tile_views.py",
        "adaptive.py",
        "tiled.py",
        "scene_view.py",
        "report/scene.js",
        "report/scene.template",
    ]
    code.update({str((X / f).relative_to(P)): sha(X / f) for f in names})
    return code


def setup(a):
    root, trial, pilot, raw = integrated.prepare(a)
    grade = path_for(a.id, a.batch + "_floor")
    require(len({pilot, root, grade}) == 3, "three distinct stage identifiers required")
    require(
        not any(raw.is_relative_to(f) or f.is_relative_to(raw) for f in [root, pilot, grade]),
        "input inside output",
    )
    return root, trial, pilot, raw, grade


def runstep(root, tag, cmd, files):
    if tag == "building_review":
        ix = cmd.index(X / "agent_loop.py")
        cmd = [*cmd[:ix], X / "tiled.py", *cmd[ix + 1 :]]
        files = ["agent/result.json", "tile-revision.json", "agent/input.json", "agent/trace.json"]
    if tag == "freeze":
        result = load(root / "agent/result.json")
        if result["status"] != "abstain":
            require(load(root / "agent/boundary.json")["passed"], "failed building guard")
        verify_round(root)
    return product.step(root, tag, cmd, files)


def verify_round(root):
    check_handover(root, revision, path_for)


def inspection_revision():
    code = workflow.inspection_dependency()
    names = (
        "run_outdoor.sh", "runner.py", "scene_pipeline/rounds.py", "outdoor.sh",
        "integrated.py", "reference_audit.py", "survey.sh", "product.py",
    )
    code.update({str((X / f).relative_to(P)): sha(X / f) for f in names})
    return code


def reserve(root, spec, *, through=None):
    path = root / "instance.json"
    previous = None
    if path.exists():
        previous = load(path)
        require(isinstance(previous, dict), "invalid instance record")
    if through is not None:
        spec = workflow.stage_spec(
            spec, previous, through, key="revision", inspect=inspection_revision, production=revision,
        )
    elif previous is not None:
        require(previous == spec, "inputs or revision changed, use a new batch")
    if previous == spec:
        return
    mutable(root)
    allowed = {".runner.lock", "instance.json"} if previous is not None else {".runner.lock"}
    require(all(p.name in allowed for p in root.iterdir()), "batch is in use")
    save(path, spec)


def independent_diagnostics(root, grade):
    d = root / "diagnostics"
    link = root / "parent-diagnostics"
    if d.is_symlink():
        require(d.resolve() == (grade / "diagnostics").resolve(), "foreign reports")
        d.rename(link)
    if link.is_symlink():
        require(
            link.resolve() == (grade / "diagnostics").resolve() and not d.is_symlink(),
            "unexpected handover",
        )
        d.mkdir(exist_ok=True)
        for p in link.iterdir():
            if p.name == "decisions.json":
                continue
            q = d / p.name
            if not q.is_symlink():
                require(not q.exists(), "existing diagnostic")
                q.symlink_to(p)
            require(q.resolve() == p.resolve(), "changed parent diagnostic")


def validate_request(a, root):
    if not a.building:
        return
    rows = load(root / "assembly/inventory.json")
    require(
        any(
            r["id"] == a.building and r["cls"] == "building" and r["status"] != "candidate"
            for r in rows
        ),
        "requested building absent from retained inventory",
    )
    if (root / "agent/result.json").exists():
        require(
            load(root / "agent/result.json").get("id") == a.building,
            "select a new batch to edit a different subject",
        )


def main():
    a = integrated.parser(whole_scene=True).parse_args()
    root, trial, pilot, raw, grade = setup(a)
    whole_scene = a.through == "lod22"
    if whole_scene:
        from scene_pipeline.lod22.pipeline import finish, request

        release = request(a, raw, root.parent.parent)
    else:
        require(
            all(v is None for v in (a.lod22_work, a.dest, a.rt_python, a.title)),
            "delivery options require --through lod22",
        )
    coarse = whole_scene or a.through in ["coarse", "refined", "audit"]
    with exclusive(root, "runner"):
        spec = dict(
            site=a.id,
            batch=root.name,
            images=str(raw),
            pilot=trial,
            floor=grade.name,
        )
        reserve(root, spec, through=a.through)
        signed = (root / "freeze.json").exists()
        phase = "coarse" if coarse else a.through
        if signed:
            require((root / "review_version.json").is_file(), "unexpected frozen output")
            verify(root)
            verify_round(root)
        else:
            mutable(root)
            if not (root / "timeline/structure.json").is_file():
                subprocess.run(
                    [
                        "bash",
                        X / "outdoor.sh",
                        "--id",
                        a.id,
                        "--images",
                        raw,
                        "--pilot-batch",
                        trial,
                        "--batch",
                        grade.name,
                        "--through",
                        phase,
                    ],
                    check=True,
                    env=env(),
                )
                if not coarse:
                    return
                product.step(
                    root,
                    "structure",
                    ["bash", X / "structure.sh", a.id, grade.name, root.name],
                    STRUCTURE_OUTPUTS,
                )
            independent_diagnostics(root, grade)
            verify_round(root)
            product.step(root, "browse", [V, X / "scene_view.py", a.id, root.name], ["Browse.html"])
        log("coarse", root / "assembly/Scene.blend", "viewer", root / "Browse.html")
        if whole_scene:
            finish(root, release)
            return
        if not coarse or a.through == "coarse":
            return
        validate_request(a, root)
        integrated.finish(
            root, a.id, raw, pilot, a.building, a.through, revision_fn=revision, step_fn=runstep
        )
        verify_round(root)


if __name__ == "__main__":
    main()
