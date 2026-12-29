"""Recheck the two fusion outputs before a mapped restart publishes a dense receipt."""

import re
import json
import sys
from pathlib import Path

from coreio import COL, X, exclusive, load, log, path_for, require, save, sha, stamp
from fusion_probe import binary, identity, invoke, verify_input, verify_run
from fusion_storage import ready, staging
from lock_scene import mutable
from scene_pipeline.calibration import dense_sources, publish_fusion
from scene_pipeline.sparse import verify_dense_inputs


def label(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", value), "trial label")
    return value


def trial_path(site, name):
    folder = X / "checks" / label(site) / label(name)
    require(folder.resolve() == folder, "unsafe trial path")
    return folder


def read_trial(folder):
    path = folder / "comparison.json"
    require(path.is_file() and path.resolve() == path, "missing or linked comparison")
    digest = sha(path)
    record = load(path)
    require(isinstance(record, dict) and digest == sha(path), "changed comparison")
    return record, digest


def check_control(root, record, *, whole=False, referenced=False):
    """Validate both drivers, commands, physical outputs and any native reference."""
    binding = record.get("binding")
    require(isinstance(binding, dict) and "limit" in binding, "unbound comparison")
    expected = identity(root, binding["limit"])
    require(all(record.get(k) == v for k, v in expected.items()), "different comparison inputs")
    require(not whole or binding["limit"] == 0, "full control required")
    require(record.get("identical") is True, "failed comparison")
    tests = record.get("tests")
    require(isinstance(tests, dict) and tests.keys() == {"original", "mapped"}, "missing test")
    folder = trial_path(root.parent.name, record.get("label"))
    count = len(binding["frames"])
    mode = label(record.get("mode"))
    repeated = "reference" in record or "reference_label" in record
    driver = sha(__file__) if repeated else expected["binding"]["driver"]
    require(record.get("code") == driver, "changed comparison code")
    model = (root if mode == "direct" else staging(root, mode)) / "mvs"
    if binding["limit"]:
        model = folder / "mvs"
    cfg = model / "stereo/fusion.cfg"
    require(cfg.resolve() == cfg and cfg.is_file() and sha(cfg) == record["config"],
            "changed control selection")
    if repeated:
        require(not referenced and not binding["limit"] and mode == "direct", "invalid reference")
        source = trial_path(root.parent.name, record.get("reference_label"))
        native, digest = read_trial(source)
        require(digest == record.get("reference") and native.get("label") == source.name,
                "changed native reference")
        original = check_control(root, native, whole=True, referenced=True)
        # Python compares True, 1 and 1.0 as equal. Preserve JSON types on both sides.
        require(json.dumps(tests["original"], sort_keys=True, allow_nan=False)
                == json.dumps(native["tests"]["original"], sort_keys=True, allow_nan=False),
                "changed native trial")
    else:
        original = verify_run(tests["original"], COL, model, folder / "original.ply", count)
    engine = binary(label(record.get("build")))
    mapped = verify_run(tests["mapped"], engine, model, folder / "mapped.ply", count)
    require(original == mapped, "different outputs")
    return mapped


def repeat(site, batch, control, build, name):
    """Compare a different memory profile with a verified whole-set native trial."""
    root = path_for(site, batch)
    engine = binary(build)
    source = trial_path(site, control)
    test, digest = read_trial(source)
    require(test.get("label") == control, "foreign reference")
    old = check_control(root, test, whole=True, referenced=True)
    model = verify_input(root, "direct")
    dest = trial_path(site, name)
    dest.mkdir(exist_ok=False)
    program = sha(engine)
    cmd, info = invoke(engine, model, dest / "mapped.ply", dest / "mapped.log")
    verify_input(root, "direct")
    test.update(identical=old == info, executed=stamp(), code=sha(__file__), build=build,
                label=name, mode="direct", reference=digest, reference_label=control)
    test["tests"]["mapped"] = dict(command=cmd, binary=program, output=info)
    check_control(root, test, whole=True)
    save(dest / "comparison.json", test)
    log("identical to native on full control", info["cameras"], info["points"])


def collect_controls(root, receipts, engine):
    result = {}
    for key in receipts:
        parts = key.split("/")
        require(len(parts) == 2 and key not in result, "duplicate or invalid receipt")
        site, name = parts
        folder = trial_path(site, name)
        proof, digest = read_trial(folder)
        require(proof.get("label") == name and proof.get("model") == site, "foreign comparison")
        require(isinstance(proof.get("binding"), dict), "unbound comparison")
        owner = root if site == root.parent.name else path_for(site, label(proof["binding"].get("batch")))
        info = check_control(owner, proof)
        require(proof["tests"]["mapped"]["binary"] == sha(engine), "different build")
        result[key] = dict(sha=digest, set=site, scope=proof["scope"], info=info)
    require(any(t["set"] == root.parent.name for t in result.values()),
            "verify a training subset on this input first")
    return result


def execute(site, batch, stage, build, attempt, *receipts):
    root = path_for(site, batch)
    with exclusive(root, "dense"):
        mutable(root)
        verify_dense_inputs(root)
        where = ready(root, stage)
        engine = binary(build)
        controls = collect_controls(root, receipts, engine)
        verify_input(root, "direct")
        final = root / "mvs/fused.ply"
        visibility = final.with_suffix(".ply.vis")
        targets = final, visibility, root / "fusion.json"
        require(not any(p.exists() or p.is_symlink() for p in targets), "do not replace previous output")
        out = root / "restart" / label(attempt)
        require(out.resolve() == out, "unsafe restart path")
        out.mkdir(parents=True, exist_ok=False)
        sources = dense_sources(root)
        selection = load(where / "inputs.json")["files"]["stereo/fusion.cfg"]
        proof = dict(time=stamp(), algorithm="COLMAP cached stereo_fusion, mapped geometric input",
                     control=controls, staging=sha(where / "ready.json"), inputs=sha(where / "inputs.json"),
                     program=sha(engine), built=sha(engine.parent / "verified.json"), driver=sha(__file__),
                     interface=sha(X / "fusion_probe.py"), plan=sha(root / "dense_plan.json"),
                     depth=sources["depth.json"])
        save(out / "start.json", proof)
        tmp = out / "output.part.ply"
        q, info = invoke(engine, where / "mvs", tmp, out / "fusion.log")
        run = dict(command=q, binary=proof["program"], output=info)
        verify_run(run, engine, where / "mvs", tmp, len(load(root / "depth.json")["frames"]))
        require(proof["inputs"] == sha(ready(root, stage) / "inputs.json")
                and proof["staging"] == sha(where / "ready.json"), "different inputs")
        require(proof["program"] == sha(binary(build)), "changed build")
        # Survey reads the original images and maps, even if the engine used NVMe.
        verify_input(root, "direct")
        require(controls == collect_controls(root, receipts, engine), "changed control")
        require(proof["plan"] == sha(root / "dense_plan.json") and sources == dense_sources(root),
                "changed geometry")
        verify_dense_inputs(root)
        save(out / "validated.json", dict(cloud=info, run=q, manifest=sha(out / "start.json")))
        mutable(root)
        require(not any(p.exists() or p.is_symlink() for p in targets), "parallel export")
        tmp.rename(final)
        Path(str(tmp) + ".vis").rename(visibility)
        publish_fusion(root, params=proof["plan"], inputs=sources, points=info["points"],
                       cloud=info["cloud"], visibility=info["visibility"], execution=q,
                       selection=selection, storage=proof, report=sha(out / "validated.json"))
        log("all calibrated views fused", info)


if __name__ == "__main__":
    {"repeat": repeat, "execute": execute}[sys.argv[1]](*sys.argv[2:])
