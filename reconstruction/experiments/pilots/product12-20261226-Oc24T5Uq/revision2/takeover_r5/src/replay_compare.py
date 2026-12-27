"""Track exact replay and the reservoir receipt-only change as distinct results."""
from pathlib import Path
import sys

from core import P, load, req, save, sha
from equivalent import compare


def compare_reservoir(frozen, replayed):
    def binary_tree(root):
        return {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts}

    frozen_files, replayed_files = (binary_tree(p / "rt") for p in (frozen, replayed))
    if frozen_files == replayed_files:
        return compare(frozen, replayed)
    differences = [k for k in frozen_files.keys() | replayed_files.keys()
                   if frozen_files.get(k) != replayed_files.get(k)]
    req(differences == ["manifest.json"], ("non-metadata replay differences", differences))
    original, regen = (load(p / "rt/manifest.json") for p in (frozen, replayed))
    old_receipt = original["assembly_receipts"].pop("objects")
    new_receipt = regen["assembly_receipts"].pop("objects")
    req(original == regen, "reservoir manifest changed beyond object witness receipt")
    latest = P / "revision2/assembly/objects/out/reservoir/ready.json"
    rebound = load(latest)
    req(sha(latest) == new_receipt, "replay witness receipt not bound")
    witness = Path(rebound["terrain_recheck"])
    req(sha(witness) == rebound["terrain_recheck_sha"], "replay witness content")
    original_parts = P / "objects/runs/final4h/out/reservoir"
    for obj in rebound["objects"]:
        name = obj["id"] + ".npz"
        req(sha(latest.parent / name) == sha(original_parts / name) == obj["sha256"],
            f"reservoir object bytes changed: {name}")
    a, b = (load(p / "blend_check.json") for p in (frozen, replayed))
    for folder, record, files in ((frozen, a, frozen_files), (replayed, b, replayed_files)):
        req(record.pop("manifest_sha256") == files["manifest.json"]
            and record.pop("model_sha256") == sha(folder / "model.blend"), "Blender receipt")
    req(a == b and a["status"] == "pass", "Blender scene evidence difference")
    left, right = (load(p / "rt_check.json") for p in (frozen, replayed))
    for record, files in ((left, frozen_files), (right, replayed_files)):
        req(record["file_sha256"].pop("manifest.json") == files["manifest.json"], "RT receipt")
    for k in ("status", "mesh_id_count", "faces", "solids", "vertices", "properties", "file_sha256",
              "all_positions_bitwise", "all_indices_bitwise"):
        req(left[k] == right[k], (k, "reservoir RT reload equivalence"))
    return dict(rt_files=len(frozen_files), rt_bundle_bytes_equal=False,
                physical_payload_bytes_equal=True, blender_semantic_check=True,
                prior_objects_receipt_sha256=old_receipt, current_objects_receipt_sha256=new_receipt,
                original_manifest=frozen_files["manifest.json"], replay_manifest=replayed_files["manifest.json"],
                difference="assembly_receipts.objects", ids=a["full"])


if __name__ == "__main__":
    frozen, regeneration, result = map(Path, sys.argv[1:])
    metric = (compare_reservoir(frozen, regeneration) if regeneration.name == "reservoir"
              else compare(frozen, regeneration))
    save(result, metric)
    print("EQUIVALENT", regeneration, metric["rt_files"], metric["rt_bundle_bytes_equal"], flush=True)
