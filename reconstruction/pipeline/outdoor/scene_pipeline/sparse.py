"""The mapper's immutable output inventory, shared by publication and all readers."""
import os

from coreio import fingerprint, load, require, sha
from .calibration import verify_metric
from .contracts import SPARSE_OUTPUTS
from .match_store import require_unpublished, verify_match_inputs
from .receipts import successful


# The pinned mapper emits the five-file binary COLMAP format, never a mixture
# of text and binary. Older, unsigned products cannot certify a fresh solve.
PENDING = ".sparse-pending.json"
BINARY_FILES = {"rigs.bin", "cameras.bin", "frames.bin", "images.bin", "points3D.bin"}


def regular_file(path):
    return path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1


def component_files(folder):
    require(folder.is_dir() and not folder.is_symlink(), "missing or linked sparse component")
    entries = sorted(folder.iterdir())
    require({f.name for f in entries} == BINARY_FILES and all(map(regular_file, entries)),
            "ambiguous, linked or incomplete sparse model")
    return {f.name: sha(f) for f in entries}


def inventory(folder, counts, *, published):
    require(folder.is_dir() and folder.resolve() == folder, "missing or linked sparse directory")
    require(isinstance(counts, dict) and counts and all(
        isinstance(key, str) and key.isascii() and key.isdecimal() and str(int(key)) == key
        and type(size) is int and size > 0 for key, size in counts.items()),
        "invalid sparse component counts")
    expected = set(counts)
    if published:
        expected.add("manifest.json")
    require({p.name for p in folder.iterdir()} == expected, "changed sparse component set")
    return {f"sparse/{key}/{name}": digest
            for key in sorted(counts) for name, digest in component_files(folder / key).items()}


def verify_sparse(root, source, *, recovering=False):
    """Verify the independent publication copy and the bytes the reader will actually use."""
    folder = root / "sparse"
    manifest = folder / "manifest.json"
    model = root / "models.json"
    require(folder.is_dir() and folder.resolve() == folder and regular_file(manifest),
            "missing or linked sparse manifest")
    digest = sha(manifest)
    if recovering:
        require_unpublished(root)
        pending = root / PENDING
        require(not os.path.lexists(model) and regular_file(pending)
                and load(pending) == {"manifest": digest}, "changed pending sparse publication")
    else:
        require(regular_file(model) and sha(model) == digest, "changed sparse model receipt")
    record = load(manifest)
    require(isinstance(record, dict) and record.get("source") == source, "bad model binding")
    counts, index = record.get("model_counts"), record.get("index")
    files = inventory(folder, counts, published=True)
    require(type(index) is int and index >= 0 and type(record.get("registered")) is int
            and counts.get(str(index)) == record["registered"] == max(counts.values()),
            "invalid sparse model index")
    require(record.get("files") == files, "changed sparse model files")
    verify_match_inputs(root, source, record.get("matches_sha"))
    bound = {"sparse/manifest.json": digest, **files}
    outer = root / "receipts/sparse.json"
    if os.path.lexists(outer):
        require(regular_file(outer), "invalid outer sparse receipt")
        receipt = load(outer)
        hashes = {name: sha(root / name) for name in SPARSE_OUTPUTS if name != "sparse"}
        require(isinstance(receipt, dict) and successful(receipt.get("step"))
                and receipt.get("outputs") == {**hashes, **bound}, "changed outer sparse receipt")
    return record, bound


def read_sparse(root, source):
    """Do not pass an unverified index to the native reader or accept drift during I/O."""
    import pycolmap as pc
    record, bound = verify_sparse(root, source)
    model = pc.Reconstruction(root / "sparse" / str(record["index"]))
    require(verify_sparse(root, source)[1] == bound, "sparse model changed during read")
    return model, bound["sparse/manifest.json"]


def verify_alignment(root, source):
    """Dense reuse and freeze must verify the very same source and handoff."""
    alignment = root / "alignment.json"
    record = load(alignment)
    require(isinstance(record, dict) and record.get("source") == source, "alignment mismatch")
    owner = root
    shared = ("alignment.json", "metric", "models.json", "features.json",
              "matches.db", "matches.json", "sparse")
    link = root / "link.json"
    if os.path.lexists(link) or any((root / name).is_symlink() for name in shared):
        # A resolution trial inherits a complete, read-only alignment from one owner.
        owner = alignment.resolve().parent
        receipt = load(link) if regular_file(link) else None
        require(isinstance(receipt, dict) and owner != root and receipt.get("child") == source
                and receipt.get("cameras") == sha(owner / "alignment.json")
                and all((root / name).is_symlink() and (root / name).resolve() == owner / name
                        for name in shared), "split sparse handoff")
    _, bound = verify_sparse(owner, source)
    require(record.get("model_sha") == bound["sparse/manifest.json"], "changed sparse alignment")
    return verify_metric(owner / "metric", record.get("hashes")), bound


def verify_dense_inputs(root):
    """Keep the survey, physical alignment and dense plan bound through publication."""
    source = load(root / "source.json")
    metric, sparse = verify_alignment(root, source["digest"])
    plan = load(root / "dense_plan.json")
    names = plan["images"]
    require(fingerprint(source["files"]) == source["digest"]
            and plan["source"] == source["digest"] and plan["alignment"] == sha(root / "alignment.json")
            and set(names) <= {t["name"] for t in source["files"] if t["role"] == "model"},
            "wrong dense inputs")
    return names, metric, sparse
