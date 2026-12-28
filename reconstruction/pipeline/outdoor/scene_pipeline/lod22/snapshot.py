"""Resolve frozen builder products before loading geometry. All paths are supplied by the caller."""

from dataclasses import dataclass
from pathlib import Path
import re

from coreio import load, require, sha
from .decisions import resolve_updates, unique_rows
from .support import current


@dataclass(frozen=True)
class Inputs:
    site: str
    title: str
    terrain: Path
    base: Path
    objects: Path
    geo_transform: Path
    lod22: Path | None = None

    def __post_init__(self):
        require(re.fullmatch(r"[A-Za-z0-9_]+", self.site), "invalid site")
        require(bool(self.title.strip()), "missing scene title")

    @property
    def stage(self):
        return 1 if self.lod22 is None else 2


@dataclass(frozen=True)
class Part:
    path: Path
    digest: str
    kind: str | None
    assembly: str


@dataclass(frozen=True)
class Snapshot:
    inputs: Inputs
    parts: tuple[Part, ...]
    decisions: dict
    receipts: dict
    decision_sha: str | None
    terrain_replay: dict | None
    geo_sha: str
    vehicle_contacts: dict | None = None


def _index(root, site, role, receipts):
    directory = root / site
    path = directory / "ready.json"
    before = sha(path)
    book = load(path)
    require(sha(path) == before, "builder receipt changed: " + role)
    require(book.get("site", site) == site, "builder site: " + role)
    receipts[role] = before
    files = {p.stem: p for p in sorted(directory.glob("*.npz"))}
    return book, files


def _parts(root, site, role, receipts, terrain_sha):
    book, files = _index(root, site, role, receipts)
    require(book["terrain_sha"] == terrain_sha, "different terrain: " + role)
    rows = unique_rows(book["objects"], role)
    # Older overlays omitted n. A terrain replay and the two source inventories require it.
    expected = (
        book.get("n", len(rows))
        if role == "replacement" and "original_terrain_sha" not in book
        else book["n"]
    )
    require(len(rows) == expected and files.keys() == rows.keys(), "builder count or IDs: " + role)
    return book, files, rows


def checked_exchange(inputs, receipts, geo_sha, expected):
    """Match the review's frozen LoD1 inputs, including the caller's --objects root."""
    path = inputs.base.parent / "exchange.json"
    require(path.is_file() and sha(path) == expected, "missing or changed LoD1 exchange")
    book = load(path)
    require(
        sha(path) == expected
        and (book["site"], book["receipts"], book["geo_sha"]) == (inputs.site, receipts, geo_sha),
        "different LoD1 exchange",
    )
    return book


def resolve(inputs: Inputs) -> Snapshot:
    """Keep the original order: terrain, base IDs with approved substitutions, then objects."""
    site = inputs.site
    receipts = {}
    ground_book, ground = _index(inputs.terrain, site, "terrain", receipts)
    require(list(ground) == ["Terrain"], "terrain missing")
    terrain = sha(ground["Terrain"])
    require(terrain == ground_book["sha256"], "terrain identity")
    base, buildings, rows = _parts(inputs.base, site, "building", receipts, terrain)
    object_book, objects, others = _parts(inputs.objects, site, "objects", receipts, terrain)
    require(
        len(set(ground) | set(buildings) | set(objects)) == 1 + len(buildings) + len(objects),
        "overlapping IDs",
    )

    geo_sha = sha(inputs.geo_transform)
    decisions, replacements, selected = {}, {}, {}
    decision_sha = replay = None
    contacts = None
    if inputs.lod22 is not None:
        source_receipts = receipts.copy()
        book, replacements, selected = _parts(inputs.lod22, site, "replacement", receipts, terrain)
        path = inputs.lod22 / site / "decisions.json"
        decision_sha = book["decision_sha"]
        require(sha(path) == decision_sha, "changed decision trace")
        proof = current(site, load(path), book, base, terrain)
        require(
            sha(path) == decision_sha and proof["site"] == site and proof["terrain_sha"] == terrain,
            "decision frame",
        )
        # Historical non-exchange overlays use the support witness above. Never
        # downgrade a review of inherited obstacles if its binding goes missing.
        if "exchange_sha" in proof or "inherited" in proof.get("post", {}):
            checked_exchange(inputs, source_receipts, geo_sha, proof.get("exchange_sha"))
            contacts = object_book.get("vehicle_contacts")
        decisions = resolve_updates(rows, selected, proof, book["n_source"])
        if "recheck_sha" in proof:
            replay = {k: proof[k] for k in ("source_terrain_sha", "terrain_sha", "recheck_sha")}

    elif "vehicle_contacts" in object_book:
        # A direct LoD1 export has no review to bind the object receipt. Missing
        # exchanges (legacy or still under construction) cannot prove contact.
        exchange = inputs.base.parent / "exchange.json"
        if exchange.is_file():
            checked_exchange(inputs, receipts, geo_sha, sha(exchange))
            contacts = object_book["vehicle_contacts"]

    parts = [Part(ground["Terrain"], terrain, "terrain", "inherited")]
    for key, path in buildings.items():
        if key in replacements:
            parts.append(
                Part(replacements[key], selected[key]["sha256"], "building", "regularized")
            )
        else:
            parts.append(Part(path, rows[key]["sha256"], rows[key].get("kind"), "base"))
    for key, path in objects.items():
        parts.append(Part(path, others[key]["sha256"], others[key].get("kind"), "inherited"))
    return Snapshot(inputs, tuple(parts), decisions, receipts, decision_sha, replay, geo_sha, contacts)
