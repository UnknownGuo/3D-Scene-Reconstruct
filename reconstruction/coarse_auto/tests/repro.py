"""Compare semantic products independently of file timestamps, UUIDs, paths and human labels."""

from pathlib import Path
import argparse, json, hashlib, sys
import numpy as np


def load(p):
    return json.loads(p.read_text())


def check(b, msg):
    if not b:
        raise ValueError(str(msg))


def identical(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind in "fc":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


def normalize(p, base, case):
    d = load(base / p)
    expected = case["id"]
    if p == "complete.json":
        check(d["model"] == expected + "/model.blend", "wrong native path")
        d["model"] = Path(d["model"]).name
        if "rt" in d:
            check(d["rt"] == expected + "/rt/scene.xml", "wrong RT path")
            d["rt"] = "rt/scene.xml"
    if p in ["plan.json", "rt/manifest.json"]:
        check(d["site"] == expected and d["title"] == case["title"], "identity failed")
        check(d["lock"] == sha(base.parent / "input.lock.json"), "bad lock tag")
        for name in ("site", "title", "lock"):
            d.pop(name)
    if p == "rt/manifest.json":
        check(d.pop("blend_sha256") == sha(base / "model.blend"), "native link mismatch")
        for path, stamp in d.pop("files").items():
            check(sha(base / "rt" / path) == stamp, path)
    if p == "blender_check.json":
        check(d.pop("sha256") == sha(base / "model.blend"), "invalid model hash")
    if p == "complete.json":
        check(d["blender"].pop("sha256") == sha(base / "model.blend"), "invalid model hash")
    return d


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare(a, b):
    r = load(a / "COMPLETE.json")
    s = load(b / "COMPLETE.json")
    check(
        r["sources"] == s["sources"] and r["stages"] == s["stages"],
        "different source or stage versions",
    )
    ca, cb = load(a / "input.lock.json"), load(b / "input.lock.json")
    check(sorted(ca["files"].values()) == sorted(cb["files"].values()), "upstream mismatch")
    check(len(ca["scenes"]) == len(cb["scenes"]), "lost scene")
    results = {}
    for x, y in zip(ca["scenes"], cb["scenes"]):
        rooms = [a / x["id"], b / y["id"]]
        A, B = rooms
        cnt = 0
        binary = 0
        structured = 0

        def names(base):
            paths = [
                *base.glob("*.npz"),
                *base.glob("rt/*.npz"),
                *base.glob("*.json"),
                *base.glob("rt/*.json"),
                *base.glob("rt/meshes/*.ply"),
                *base.glob("rt/*.xml"),
            ]
            return {
                str(f.relative_to(base))
                for f in paths
                if f.name not in ("job.json", "timings.json", "comparison.json")
            }

        paths = names(A)
        check(paths == names(B), paths ^ names(B))
        for p in sorted(paths):
            u, v = A / p, B / p
            if p.endswith(".npz"):
                with np.load(u, allow_pickle=False) as c, np.load(v, allow_pickle=False) as d:
                    check(set(c.files) == set(d.files), p)
                    for k in c.files:
                        check(identical(c[k], d[k]), (x["id"], p, k))
                        cnt += 1
            elif p.endswith(".json"):
                check(normalize(p, A, x) == normalize(p, B, y), (x["id"], p))
                structured += 1
            else:
                check(sha(u) == sha(v), (x["id"], p))
                binary += 1
        for folder in rooms:
            check(
                sha(folder / "model.blend") == load(folder / "blender_check.json")["sha256"],
                "invalid native file",
            )
            if (folder / "rt/manifest.json").exists():
                m = load(folder / "rt/manifest.json")
                for k, h in m["files"].items():
                    check(sha(folder / "rt" / k) == h, "invalid RT sidecar")
                for row in m["objects"].values():
                    check(sha(folder / "rt" / row["file"]) == row["sha256"], "invalid RT shape")
        results[x["id"]] = dict(peer=y["id"], arrays=cnt, structured=structured, xml_ply=binary)
    print("Reproducible", results)
    return dict(
        source_code_equal=True,
        upstream_byte_set_equal=True,
        same_lock=r["lock_sha256"] == s["lock_sha256"],
        counts=results,
        compared="all stage arrays, native local vertices/faces/attributes, object transforms, sources, layer memberships, decisions, metrics, RT XML and PLY",
        ignored="timestamps, paths, human scene labels, Blender container hashes and receipt links (verified separately)",
    )


if __name__ == "__main__":
    a, b, o = map(Path, sys.argv[1:])
    result = compare(a, b)
    o.write_text(json.dumps(result, indent=1))
