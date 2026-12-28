"""A5 vehicle contact only. A successful export cannot grant scene acceptance."""
import json
import math
from pathlib import Path


def contact_limit():
    # This module is also imported by the standalone Blender readback.
    config = Path(__file__).resolve().parents[2] / "configs/v5p/study.json"
    value = json.loads(config.read_text())["road"]["contact_m"]
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid road.contact_m")
    return value


def point_summary(qa):
    """Retain missing contacts, recompute every count and cross-check saved counters."""
    points = qa["contact"]
    limit = contact_limit()
    over = missing = 0
    valid = True
    for row in points.values():
        if not isinstance(row, list) or len(row) != 4:
            valid = False
        if not isinstance(row, list):
            row = []
        missing += max(0, 4 - len(row))
        for gap in row:
            if type(gap) not in (int, float) or not math.isfinite(gap):
                missing += 1
            elif abs(gap) > limit:
                over += 1
    for key, count in (("over", over), ("missing", missing)):
        saved = qa.get(key, count)
        valid &= type(saved) is int and saved == count
    return dict(vehicles=sorted(points), contact_m=limit, over=over, missing=missing, valid=valid)


def vehicle_contact(result, points):
    """Combine nominal contact points and actual tire surfaces without conflating their signs."""
    vehicles = result["vehicles"]
    limit = contact_limit()
    expected = 4 * len(vehicles)
    gaps = [row["min_clearance_m"] for parts in vehicles.values() for row in parts.values()
            if row["coverage"] == "full" and row["min_clearance_m"] is not None]
    reasons = []
    hanging = sum(gap > limit for gap in gaps)
    penetrating = result["negative"]
    if penetrating:
        reasons.append("negative_clearance")
    if hanging:
        reasons.append("above_contact_limit")
    ledger = points if isinstance(points, dict) else {}
    over, missing = ledger.get("over"), ledger.get("missing")
    if type(over) is int and over > 0:
        reasons.append("point_over_limit")
    failed = bool(reasons)
    if result["status"] == "UNVERIFIED" or len(gaps) != expected:
        reasons.append("incomplete_tire_coverage")
    if (vehicles or points is not None) and not (
        ledger.get("valid") is True and ledger.get("vehicles") == sorted(vehicles)
        and type(ledger.get("contact_m")) in (float, int) and ledger["contact_m"] == limit
        and type(over) is int and 0 <= over <= expected
        and type(missing) is int and missing == 0
    ):
        reasons.append("unverified_contacts")
    status = "PASS" if vehicles else "N/A"
    if reasons:
        status = "FAIL" if failed else "UNVERIFIED"
    return dict(status=status, review_required=bool(reasons), reasons=reasons,
                expected=expected, fully_covered=len(gaps), contact_m=limit,
                penetrating=penetrating, hanging=hanging,
                over=over if type(over) is int else None,
                missing=missing if type(missing) is int else None)
