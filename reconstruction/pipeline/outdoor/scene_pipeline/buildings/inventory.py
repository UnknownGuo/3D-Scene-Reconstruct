"""Reconcile broad sections with existing building, tree and vehicle records."""

import numpy as np

from coreio import require


def footprint(records):
    import shapely as sh

    return sh.union_all([sh.from_geojson(record["polygon"]) for record in records])


def combine(records, groups, p):
    """Keep uncovered records and assign accepted sections new sequential IDs.

    The caller owns the mutable records. Retained fragments are marked for review,
    and the same section dictionaries receive their IDs in proposal order.
    """
    import shapely as sh
    from plateaus import dilation
    from spans import cells

    new = [item for sections, _, _ in groups for item in sections]
    polygons = [sh.from_geojson(item["polygon"]) for item in new]
    envelope = sh.union_all(polygons)
    require(
        abs(sum(poly.area for poly in polygons) - envelope.area) < 1.0e-5, "overlapping envelopes"
    )

    previous, replaced, partial = [], [], []
    counter = max([int(item["id"][1:]) for item in records] + [0])
    for item in records:
        poly = sh.from_geojson(item["polygon"])
        cross = envelope.intersection(poly)
        if cross.area > 1.0e-5:
            require(
                cross.area / poly.area > 0.10 or poly.area < 120,
                "new section cuts across unrelated object",
            )
            replaced.append(dict(id=item["id"], ratio=cross.area / poly.area))
            continue

        mask = cells(poly, p["good"].shape)
        ring = dilation(mask, 6) & ~mask
        missing = float((~p["good"][ring]).mean()) if ring.any() else 1.0
        if missing > 0.28:
            partial.append(dict(id=item["id"], missing=missing))
            item.update(
                clipped=True,
                review="partial roof near missing depth",
                status="candidate" if item["status"] == "candidate" else "review",
            )
        previous.append(item)

    for index, item in enumerate(new):
        item["id"] = "B%03d" % (counter + index + 1)
    return previous + new, dict(
        replaced=replaced, clipped=partial, sections=[item["id"] for item in new]
    )


def objects_away_from_roofs(old, buildings, a, mask, details):
    """Demote conflicting objects in place, retaining the original measurements."""
    import shapely as sh

    conflicts = []
    full = footprint(record for record in buildings if record["id"] in details["sections"])
    for item in old:
        if item["status"] == "candidate":
            continue
        center = np.array(item["center"])
        x, y = np.floor(center * 2).astype(int)
        if full.covers(sh.Point(center)) or (
            mask[y, x] and abs(a["h"][y, x] - item["bottom"]) > 0.65
        ):
            conflicts.append(item["id"])
            item.update(
                status="candidate",
                review="upper level conflict, no demonstrated support from bare ground",
            )
    return conflicts
