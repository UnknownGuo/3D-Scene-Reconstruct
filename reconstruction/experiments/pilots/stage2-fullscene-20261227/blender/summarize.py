"""Consolidate the independently recorded measurements for the seven scenes."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
sites = [row.split()[1] for row in (root / "frozen.sha256").read_text().splitlines()]
rows = []
for site in sites:
    folder = root / "release" / site
    measure = json.loads((folder / "optimization.json").read_text())
    cold = json.loads((folder / "cold.json").read_text())
    rt = json.loads((folder / "rt_cold.json").read_text())
    if not cold["status"] == "pass" or not rt["passed"]:
        raise ValueError(site)
    if cold["model_sha256"] != measure["candidate_blender_sha256"] or rt["objects"] != cold["rt_count"]:
        raise ValueError((site, "validation version"))
    rows.append({
        **measure, "blender_cold_pass": True, "sionna_rt22_cold_pass": True,
        "full_object_count": cold["full"], "editable_object_count": cold["edit"],
        "rt_shape_count": rt["objects"], "max_vertex_m": cold["max_vertex_m"],
        "rt_roundtrip_m": rt["roundtrip_m"],
        "size_reduction_pct": (1 - measure["after"]["bytes"] / measure["before"]["bytes"]) * 100,
    })

before = sum(row["before"]["bytes"] for row in rows)
after = sum(row["after"]["bytes"] for row in rows)
summary = {
    "sites": len(rows),
    "before_bytes": before,
    "after_bytes": after,
    "size_reduction_pct": (1 - after / before) * 100,
    "before_unique_faces": sum(row["before"]["faces"] for row in rows),
    "after_unique_faces": sum(row["after"]["faces"] for row in rows),
    "terrain_faces_deduplicated": sum(row["terrain_faces_deduplicated"] for row in rows),
    "vehicle_faces_deduplicated": sum(row["vehicle_faces_deduplicated"] for row in rows),
    "vehicle_parts_reused": sum(row["vehicle_parts_reused"] for row in rows),
    "vehicle_assemblies_reused": sum(row["vehicle_assemblies_reused"] for row in rows),
    "worst_vertex_mm": max(row["max_vertex_m"] for row in rows) * 1000,
    "details": rows,
}
save = root / "summary.json"
save.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
