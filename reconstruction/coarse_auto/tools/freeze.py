"""Construct a portable digest-locked manifest from registered modeling-only geometry."""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha(f):
    with open(f, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(f):
    return json.loads(Path(f).read_text())


def inside(root, k):
    path = (root / k).resolve()
    if not path.is_relative_to(root):
        raise ValueError("unsafe path " + str(k))
    return path


def build(root, data):
    scenes = []
    paths = set()
    ids = set()
    for t in data["scenes"]:
        name = t["id"]
        assert re.fullmatch("[a-zA-Z0-9_-]+", name) and name not in ids
        ids.add(name)

        def file(key, leaf=""):
            f = inside(root, Path(t[key]) / leaf)
            if not f.is_file():
                raise FileNotFoundError(f)
            paths.add(f)
            return f

        config = load(file("config"))
        rect = config["block_rect_xy_m_local"]
        assert config.get("resolution", {}).get("terrain_grid_m", 0.5) == 0.5
        # Only look at the split metadata. No image or backup path is resolved.
        split = inside(root, t.get("split") or config["freeze_path"])
        paths.add(split)
        freeze = load(split)
        area = freeze.get("rect_xy_m") or freeze.get("rect_xy_m_audit_frame")
        if area is not None:
            assert rect == area
        mdl = {
            x["rel_path"].replace("/", "__"): x
            for x in freeze["photos"]
            if x["group"] == "modeling"
        }
        names = (
            load(file("rename")) if t.get("rename") and inside(root, t["rename"]).is_file() else {}
        )
        frames = [x["name"] for x in load(file("geometry"))["frames"]]
        base = {
            k: str(file("assembly", k).relative_to(root))
            for k in [
                "land.npz",
                "domain.json",
                "inventory.json",
                "V5.blend",
                "grid.npz",
                "plane.npz",
                "material_views.npz",
                "built.npy",
                "evidence.npz",
                "water.npz",
                "car_masks.json",
                "proposal_index.json",
            ]
        }
        assert (
            frames == load(root / base["domain.json"])["views"]
            and len(set(frames)) == len(frames) > 0
        )
        assert len(set(names.get(n, n) for n in frames)) == len(frames)
        for n in frames:
            if names.get(n, n) not in mdl or n != Path(n).name:
                raise ValueError("unregistered frame")
        f = []
        for n in frames:
            dp = file("depth", n + ".geometric.bin")
            mask = file("masks", Path(n).stem + ".npz")
            f.append(
                dict(
                    name=n,
                    role="modeling",
                    depth=str(dp.relative_to(root)),
                    mask=str(mask.relative_to(root)),
                )
            )
        inventory = load(root / base["inventory.json"])
        assert len(set(q["id"] for q in inventory)) == len(inventory)
        assets = {}
        for x in inventory:
            if x["cls"] != "vehicle":
                continue
            key = x["template"]
            assert re.fullmatch("[A-Za-z0-9_-]+", key)
            raw = inside(root, Path(data["templates"]) / (key + ".npz"))
            assert sha(raw) == x["asset"], "unregistered template"
            paths.add(raw)
            assets[key] = str(raw.relative_to(root))
        scenes.append(
            dict(
                id=name,
                title=t.get("title", name),
                unit="m",
                cell_m=0.5,
                offset=[rect[0], rect[2], 0],
                base=base,
                cloud=str(file("cloud").relative_to(root)),
                geometry=t["geometry"],
                frames=f,
                assets=assets,
            )
        )
    with ThreadPoolExecutor(max_workers=3) as pool:
        files = {
            str(k.relative_to(root)): v for k, v in zip(sorted(paths), pool.map(sha, sorted(paths)))
        }
    print(
        "verified inventories, registered depth and masks",
        len(files),
        [len(s["frames"]) for s in scenes],
        flush=True,
    )
    return dict(format=2, recipe=data, scenes=scenes, files=files)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    res = build(args.root.resolve(), load(args.config))
    with args.output.open("x") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
