"""Shared input and publication rules for training-only registration diagnostics."""
from contextlib import closing
from pathlib import Path
import re
import sqlite3
import tempfile

import pycolmap as pc

from . import diagnostic_pose
from .diagnostic_pose import component
from coreio import exclusive, fingerprint, load, outputs_match, require, save, sha

METHODS = ("local", "guided", "global")
PARENT = {"guided": "local", "global": "guided"}


def registration_ledger(src, model):
    require(model["source"] == src["digest"] == fingerprint(src["files"]), "wrong model")
    frames = [row for row in src["files"] if row["role"] == "model"]
    allowed = {row["name"]: row for row in frames}
    missing, count, total = model.get("missing"), model.get("registered"), model.get("total")
    require(len(allowed) == len(frames) and all(isinstance(n, str) and Path(n).name == n
            and n not in ("", ".", "..") for n in allowed) and isinstance(missing, list)
            and all(isinstance(n, str) and n in allowed for n in missing)
            and len(set(missing)) == len(missing), "invalid registration frame IDs")
    require(type(count) is int and type(total) is int and count >= 0
            and count + len(missing) == total == len(allowed), "registration denominator")
    counts, index = model.get("model_counts"), model.get("index")
    require(type(index) is int and isinstance(counts, dict) and counts.get(str(index)) == count
            and all(type(v) is int and 0 <= v <= count for v in counts.values()), "model counts")
    return allowed


class Registration:
    """Retain the reconstruction while referring to its PyCOLMAP image handles."""
    def __init__(self, root, *, archive=False):
        self.root = root
        self.source = load(root / "source.json")
        self.model = load(root / "models.json")
        self.rows = registration_ledger(self.source, self.model)
        self.missing = self.model["missing"]
        self.main = sha(root / "models.json")
        self.aligned = sha(root / "alignment.json")
        alignment = load(root / "alignment.json")
        require(alignment.get("source") == self.source["digest"] and alignment.get("model_sha") == self.main
                and type(alignment.get("registered")) is int
                and alignment["registered"] == self.model["registered"], "alignment mismatch")
        self.hashes = alignment.get("hashes")
        self.metric = root / "metric"
        self.refs = None
        if archive and not self.metric.exists():
            return
        self.verify_files()
        self.rec = pc.Reconstruction(self.metric)
        ids = self.rec.reg_image_ids()
        self.refs = {self.rec.images[i].name: self.rec.images[i] for i in ids}
        require(len(ids) == len(self.refs) and set(self.refs) == set(self.rows) - set(self.missing),
                "model ledger")

    def verify_files(self):
        require(self.metric.is_dir() and self.hashes and outputs_match(
            self.metric, self.hashes, {p.name for p in self.metric.iterdir() if p.is_file()}),
            "metric files missing or changed")

    def unchanged(self):
        require(sha(self.root / "models.json") == self.main
                and sha(self.root / "alignment.json") == self.aligned
                and fingerprint(load(self.root / "source.json")) == fingerprint(self.source),
                "primary inputs changed")
        if self.refs is not None:
            self.verify_files()


def denominator(primary, clusters):
    planned = []
    for group in clusters:
        targets, refs = group["targets"], group["references"]
        require(isinstance(targets, list) and 0 < len(targets) <= 24
                and set(targets) <= set(primary.missing), "invalid diagnostic targets")
        require(isinstance(refs, list) and 8 <= len(refs) <= 24 and len(set(refs)) == len(refs)
                and set(refs) <= set(primary.rows) - set(primary.missing), "invalid diagnostic references")
        require(all(primary.rows[n]["camera"] == group["camera"] for n in targets + refs),
                "mixed camera group")
        planned.extend(targets)
    require(len(planned) == len(set(planned)), "overlapping local target groups")
    status = "complete" if clusters else ("no_eligible_reference_group" if primary.missing else "no_gaps")
    return dict(status=status, planned=sorted(planned), unplanned=sorted(set(primary.missing)-set(planned)))


def folder_for(primary, label):
    require(isinstance(label, str) and re.fullmatch(r"[A-Za-z0-9_-]+", label), "bad diagnostic name")
    folder = primary.root / "local_recovery" / label
    require(folder.resolve() == folder, "linked diagnostic directory")
    return folder


def config_file(folder, method):
    return folder / ("plan.json" if method == "local" else "input.json")


def tile_inventory(tile, method, group, rows):
    """Hash all outputs of one closed solver, including the database and sparse models."""
    require(tile.is_dir() and not tile.is_symlink(), "unverified diagnostic group")
    mandatory = {"features.db", "sparse"}
    mandatory.update({"local": {"features.json", "pairs.json", "local.json"},
                      "guided": {"priors.json", "pairs.txt", "verified.json", "models.json"},
                      "global": {"models.json"}}[method])
    require(mandatory <= {p.name for p in tile.iterdir()} and (tile / "sparse").is_dir(),
            "missing diagnostic artifacts")
    names = set(group["targets"] + group["references"])
    if method != "global":
        photos = tile / "photos"
        require(photos.is_dir() and names == {p.name for p in photos.iterdir()}
                and all((photos/n).is_file() and sha(photos/n) == rows[n]["sha256"] for n in names),
                "changed diagnostic images")
    db = tile / "features.db"
    require(db.is_file() and not db.is_symlink(), "missing diagnostic database")
    for suffix in ("-wal", "-journal"):
        journal = db.with_name(db.name + suffix)
        require(not journal.is_symlink() and (not journal.exists() or journal.stat().st_size == 0),
                "incomplete diagnostic database")
    try:
        with closing(sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1", uri=True)) as c:
            require(c.execute("PRAGMA quick_check").fetchall() == [("ok",)] and
                    sorted(n for n, in c.execute("SELECT name FROM images")) == sorted(names),
                    "diagnostic database membership")
    except sqlite3.DatabaseError as exc:
        raise ValueError("invalid diagnostic database") from exc
    result = load(tile / ("local.json" if method == "local" else "models.json"))
    require(set(result) == {p.name for p in (tile/"sparse").iterdir() if p.is_dir()},
            "sparse component ledger")
    files = {}
    for base in (tile, tile / "sparse"):
        paths = base.iterdir() if base == tile else base.rglob("*")
        for path in paths:
            if path in (tile / "photos", tile / "receipt.json"):
                continue
            require(not path.is_symlink(), "linked diagnostic output")
            if path.is_file():
                files[str(path.relative_to(tile))] = sha(path)
    return files


def check_components(tile, method, group):
    """Bind the solver's in-memory result to the models it wrote before publishing a receipt."""
    data = load(tile / ("local.json" if method == "local" else "models.json"))
    for key, record in data.items():
        require(key.isdecimal(), "invalid sparse model index")
        path = tile / "sparse" / key
        require(path.is_dir() and not path.is_symlink(), "missing diagnostic model")
        model = pc.Reconstruction(path)
        registered = sorted(model.images[i].name for i in model.reg_image_ids())
        expected = record["transform"]["anchor_ids"] + [
            r["name"] for r in record["observations"] if r["resolved"]]
        require(registered == sorted(expected) and record["points"] == model.num_points3D()
                and set(registered) <= set(group["references"] + group["targets"]),
                "sparse component identities")


def _tile_receipt(tile, method, group, primary, config):
    return dict(config=config, group=fingerprint(group),
                outputs=tile_inventory(tile, method, group, primary.rows))


def _summary(primary, folder, method, config, clusters):
    results, hashes, accepted, counts = [], [], set(), []
    require({p.name for p in folder.glob("g*")} == {f"g{i:03d}" for i in range(len(clusters))},
            "unexpected diagnostic groups")
    for i, group in enumerate(clusters):
        tile = folder / f"g{i:03d}"
        proof = tile / "receipt.json"
        require(proof.is_file() and not proof.is_symlink() and
                load(proof) == _tile_receipt(tile, method, group, primary, config),
                "unverified diagnostic products")
        hashes.append(sha(proof))
        data = load(tile / ("local.json" if method == "local" else "models.json"))
        counts.append(len(data))
        for model in data.values():
            resolved = component(model, primary.missing, group)
            for row in resolved:
                if row["supported"]:
                    require(row["name"] not in accepted, "ambiguous local component")
                    accepted.add(row["name"])
        if method == "local":
            data = dict(targets=group["targets"], results=data, pairs=load(tile / "pairs.json"))
        results.append(data)
    body = dict(usable=sorted(accepted), missing=primary.missing, registered=primary.model["registered"],
                main_hash=primary.main, input_hash=config, receipts=hashes, component_counts=counts,
                scope="Diagnostic poses only. No change to primary dense geometry.",
                **denominator(primary, clusters))
    body["episodes" if method == "local" else "results"] = results
    return body


def reopen(primary, label, method):
    folder = folder_for(primary, label)
    config = config_file(folder, method)
    require(primary.refs is not None and config.is_file() and not config.is_symlink(),
            "missing diagnostic inputs")
    spec = load(config)
    require(spec.get("method") == method and spec.get("main") == primary.main
            and spec.get("aligned") == primary.aligned, "unbound diagnostic inputs")
    if method == "local":
        require(spec["source"] == primary.source["digest"], "primary drift")
        plan = spec
    else:
        parent = folder_for(primary, spec["parent"])
        plan = reopen(primary, spec["parent"], PARENT[method])
        require(spec["parent_summary"] == sha(parent / "summary.json")
                and spec["source" if method == "guided" else "graph"] ==
                sha(config_file(parent, PARENT[method])), "different recovery inputs")
        if method == "global":
            require(spec["source"] == load(parent / "input.json")["source"], "different local plan")
    actual = folder / "summary.json"
    require(actual.is_file() and not actual.is_symlink() and
            fingerprint(load(actual)) == fingerprint(_summary(primary, folder, method,
                                                              sha(config), plan["clusters"])),
            "diagnostic summary changed")
    return plan


def execute(primary, label, method, spec, compute, *, parent=None):
    """Only publish a complete fresh tile. A retry can reuse committed tiles, never loose files."""
    folder = folder_for(primary, label)
    cfg = config_file(folder, method)
    spec = dict(spec, method=method, main=primary.main, aligned=primary.aligned,
                contract=sha(__file__), pose_contract=sha(diagnostic_pose.__file__), engine=pc.__version__)
    if method == "local":
        plan = spec
    else:
        require(parent != label, "independent version")
        plan = reopen(primary, parent, PARENT[method])
        parent_dir = folder_for(primary, parent)
        require(spec["source" if method == "guided" else "graph"] ==
                sha(config_file(parent_dir, PARENT[method])), "changed diagnostic parent")
        if method == "global":
            require(spec["source"] == load(parent_dir/"input.json")["source"], "changed local plan")
        spec.update(parent=parent, parent_summary=sha(parent_dir/"summary.json"))
    clusters = plan["clusters"]
    denominator(primary, clusters)
    with exclusive(folder.parent, label):
        folder.mkdir(exist_ok=True)
        if cfg.exists():
            require(not cfg.is_symlink() and fingerprint(load(cfg)) == fingerprint(spec), "changed context")
        else:
            require(not cfg.is_symlink() and not any(folder.iterdir()), "orphaned diagnostic files")
            save(cfg, spec)
        digest = sha(cfg)
        for i, group in enumerate(clusters):
            tile = folder / f"g{i:03d}"
            require(not tile.is_symlink(), "linked diagnostic tile")
            if tile.exists():
                continue  # all receipts and products checked below before any summary is published
            with tempfile.TemporaryDirectory(dir=folder, prefix=".building-") as tmp:
                stage = Path(tmp)
                compute(stage, group, i)
                check_components(stage, method, group)
                save(stage / "receipt.json", _tile_receipt(stage, method, group, primary, digest))
                stage.rename(tile)
        summary = _summary(primary, folder, method, digest, clusters)
        if parent is not None:
            reopen(primary, parent, PARENT[method])
            require(spec["parent_summary"] == sha(parent_dir/"summary.json"), "parent changed")
        primary.unchanged()
        require(sha(cfg) == digest, "local diagnostic inputs changed")
        out = folder / "summary.json"
        require(not out.is_symlink(), "linked diagnostic summary")
        if out.exists():
            require(fingerprint(load(out)) == fingerprint(summary), "diagnostic summary changed")
        else:
            save(out, summary)
