"""Apply reviewed building decisions by object identity; never infer admission from file presence."""

from coreio import require


def unique_rows(rows, label):
    result = {}
    for row in rows:
        key = row["id"]
        require(key not in result, f"duplicate {label} ID: {key}")
        result[key] = row
    return result


def resolve_updates(baseline, replacements, proof, n_source):
    """Join three complete ledgers. A rejected building retains the exact baseline object."""
    buildings = {key for key, row in baseline.items() if row["kind"] == "building"}
    decisions = unique_rows(proof["decisions"], "decision")
    require(
        decisions.keys() == buildings and len(buildings) == n_source, "different building roster"
    )
    approved = set()
    for key, row in decisions.items():
        require(type(row["replace"]) is bool, "invalid replacement flag")
        require(row["base_sha"] == baseline[key]["sha256"], "stale baseline decision: " + key)
        if row["replace"]:
            require(key in replacements, "missing replacement: " + key)
            require(row["sha256"] == replacements[key]["sha256"], "replacement changed: " + key)
            approved.add(key)
    require(approved == replacements.keys(), "representation mismatch")
    return decisions
