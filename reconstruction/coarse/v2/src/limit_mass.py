"""Enforce the measured horizontal domain after facade and roof fitting.

The building may not occupy a missing cell. The domain is the same metric mask as
the terrain. Intersect entire polygons rather than testing only vertices. Keep
courtyards and supported upper parts, and never replace uncertain fragments by a box.
"""

from clockwork import V, get, dump, np
from common import Scene, base, decode, groupfile, tile_name, components
from buildings import solid
from terrain import interior
from geo import bird
from shapely.geometry import shape, mapping
import shapely as sh
import trimesh as tm


def excluded(grid, valid, poly):
    lo = grid.rc(poly.bounds[:2]) - 1
    hi = grid.rc(poly.bounds[2:]) + 2
    a, b = lo
    height, width = hi - lo
    # Outside this grid is unknown as well. Construct the local intersection only.
    region = np.zeros((height, width), bool)
    r0, c0 = np.maximum(lo, 0)
    r1, c1 = np.minimum(hi, grid.shape)
    if r1 > r0 and c1 > c0:
        region[r0 - a : r1 - a, c0 - b : c1 - b] = valid[r0:r1, c0:c1]
    r, c = np.nonzero(~region)
    if not len(r):
        return sh.GeometryCollection()
    xy = grid.xy(r + a, c + b)
    half = grid.s / 2
    cells = sh.box(*(xy - half).T, *(xy + half).T)
    knock = cells[sh.intersects(poly, cells)]
    if not len(knock):
        return sh.GeometryCollection()
    # Shared edges of adjacent cells must be bit-identical, also at a negative origin.
    return sh.union_all(knock, grid_size=min(1.0e-6, grid.s * 1.0e-5))


def cut(poly, mask, margin=0.0002):
    if mask.is_empty or poly.intersection(mask).area < 1.0e-8:
        return poly
    # A 0.2 mm inward guard only absorbs conversion of local coordinates to float32.
    cleaned = poly.difference(mask.buffer(margin, join_style="mitre")).simplify(1.0e-7)
    polys = components(cleaned)
    if not polys:
        raise ValueError("no supported building area remains")
    ans = sh.union_all(polys)
    if (
        not ans.is_valid
        or ans.difference(poly).area > 1.0e-6
        or ans.intersection(mask).area > 1.0e-8
    ):
        raise ValueError("invalid boundary result")
    return ans


def build(src, dest):
    s = Scene()
    g, d = base(s)
    s.work = src
    rows = get(src / "footprints.json")
    walls = get(src / "wall-review.json")
    out = []
    metrics = []
    for (obj, verts, faces, parts), b, record in zip(
        decode(s, "buildings"), rows, walls, strict=True
    ):
        assert b["id"] == obj["id"] == record["id"]
        m = {k: x for k, x in obj.items() if k not in ("v0", "f0", "nv", "nf")}
        p = shape(b["poly"])
        top = shape(b["mass"])
        missing = excluded(g, d["valid"], top)
        mass = cut(top, missing)
        piece = cut(p, missing)
        if piece is not p or mass is not top:
            if piece.difference(mass).area > 1.0e-5:
                raise ValueError("floating footprint")
            opening = b["opening"]
            solids = [
                solid(q, b["foot"], opening or b["top"]) for q in components(piece)
            ]
            if opening is not None:
                solids.extend(solid(q, opening, b["top"]) for q in components(mass))
            upper = []
            for cap in b["upper"]:
                for q in components(shape(cap["poly"]).intersection(mass)):
                    if q.area < 1.0e-6:
                        continue
                    solids.append(solid(q, b["top"], cap["z"]))
                    upper.append(dict(poly=mapping(q), z=cap["z"]))
            mesh = tm.util.concatenate(solids)
            verts = mesh.vertices
            faces = mesh.faces
            parts = None
            assert mesh.is_volume and mesh.area_faces.min() > 1.0e-9
            xy = np.array(piece.centroid.coords[0])
            m.update(
                xy=xy,
                tile=tile_name(xy, s.config["tile_m"]),
                in_core=bool(g.value(d["core"], xy, False)),
                area=piece.area,
                holes=sum(len(t.interiors) for t in components(piece)),
                caps=len(upper),
                cut=b["source_area"] - piece.area,
                overhang=mass.area - piece.area,
                uncertain=True,
                removed_without_support=p.area - piece.area,
            )
            b.update(m)
            b.update(poly=mapping(piece), mass=mapping(mass), upper=upper)
            record.update(
                area=m["area"],
                cut=m["cut"],
                overhang=m["overhang"],
                removed_without_support=m["removed_without_support"],
            )
            metrics.append(
                dict(
                    id=m["id"],
                    before=p.area,
                    after=piece.area,
                    removed=p.area - piece.area,
                    holes=m["holes"],
                    parts=len(components(piece)),
                    nf=len(faces),
                )
            )
        out.append((m, verts, faces, parts))
    s.work = dest
    dest.mkdir(exist_ok=True, parents=True)
    dump(dest / "wall-review.json", walls)
    dump(dest / "footprints.json", rows)
    dump(dest / "limit-review.json", metrics)
    groupfile(s, "buildings", out)
    projected = bird(s, ["buildings"], g)[0]
    base_area = interior(g, [shape(b["poly"]) for b in rows])
    assert not np.any((projected | base_area) & ~d["valid"])
    source = Scene()
    source.work = src
    prior = bird(source, ["buildings"], g)[0]
    assert (
        not (projected & ~prior).any() and not (prior & d["valid"] & ~projected).any()
    )
    print("supported mask unchanged, removed", int((prior & ~projected).sum()), "cells")
    print(metrics)


if __name__ == "__main__":
    build(V / "review/facadeC", V / "review/measured")
