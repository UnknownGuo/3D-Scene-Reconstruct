"""Export solely from the saved and reloaded Blender EM layer. No instantiation at import."""

import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np
from geomcheck import verify
from plyfile import PlyData, PlyElement
from scene import dump, home, job, load, sha, site, world
from surface import area, outer


def write_ply(p, v, f):
    pts = np.empty(len(v), dtype=[(k, "<f4") for k in "xyz"])
    for i, k in enumerate("xyz"):
        pts[k] = v[:, i]
    faces = np.empty(len(f), dtype=[("vertex_indices", "i4", (3,))])
    faces["vertex_indices"] = f
    PlyData(
        [PlyElement.describe(pts, "vertex"), PlyElement.describe(faces, "face")],
        text=False,
        byte_order="<",
    ).write(str(p))
    loaded = PlyData.read(str(p), known_list_len={"face": {"vertex_indices": 3}})
    v1 = np.column_stack([loaded["vertex"][t] for t in "xyz"])
    f1 = loaded["face"]["vertex_indices"]
    assert np.array_equal(v, v1) and np.array_equal(f, f1)
    return v1, f1


def proxy(role):
    if role in ("vehicle", "canopy", "column"):
        return "metal"
    if role in ("tree", "visible_veg"):
        return "wood"
    if role == "water":
        return "wet_ground"
    return "concrete"


def lower_wall_gaps(root, table):
    # Flag each sampled lower wall where the wall-band test supplies no decisive result
    # or competing evidence. These are diagnostics only. Do not load them as mesh objects.
    samples = load("lowrise_screen.json")
    result = {}
    if samples:
        F = np.load("wall_samples.npz")
        p = F["foot"]
        xyz = F["probes"]
        hits = F["hit"]
        through = F["through"]
        for k, label in samples.items():
            if k + ".core" not in table:
                continue
            codes = np.asarray(label["screen"])
            missing = np.flatnonzero(codes != 1)
            if not len(missing):
                continue
            j = label["start"] + missing
            mid = p[j, :2]
            vec = np.c_[-p[j, 4], p[j, 3]] * p[j, 7:] / 2.0
            result[k] = dict(
                uid=k + ".core",
                source="unknown",
                represented_as="inferred conservative wall",
                reference="original exterior before setback",
                length_m=p[j, 7].sum(),
                segments_xy=np.stack([mid - vec, mid + vec], axis=1),
                sample_heights_m=xyz[j, :, 2],
                flags=codes[missing],
                hit_counts=hits[j],
                behind_counts=through[j],
            )
    dump(
        root / "lower_walls.json",
        dict(
            codes={
                "0": "insufficient support",
                "2": "rays behind proposed facade",
                "3": "conflicting evidence",
            },
            note="A retained wall cannot certify a real obstruction or an open route. Geometry has not been replaced with gaps or new walls.",
            buildings=result,
        ),
    )
    return len(result)


def gaps(root, meta, A, table, seams):
    D = np.load("delivered_ground.npz")
    L = np.load("terrain_input.npz")
    H, W = L["src"].shape
    enabled = np.isin(D["source"], [1, 2])
    C = D["cell"]
    coverage = np.bincount(
        C[enabled], weights=4 * area(D["tri"][enabled].astype(float)), minlength=H * W
    ).reshape(H, W)
    assert coverage.max() <= 1.00005
    ws = L["w"]
    covered_water = ws == 2
    assert not np.any(covered_water & (coverage > 0))
    coverage += covered_water
    grid = np.zeros((H, W), "u1")
    grid.flat[C[~enabled]] |= 1
    grid[ws == 4] |= 2
    grid[(L["src"] == 0) & (ws == 0) & L["E"]] |= 4
    grid[(L["src"] == 4) & (coverage < 0.999999)] |= 1
    grid[(L["src"] == 3)] |= 8
    grid[~L["E"] & (L["src"] == 0) & (ws == 0)] |= 16
    grid[(coverage < 0.9999) & (grid == 0)] |= 32
    grid[(coverage < 0.9999) & (coverage > 0.0001)] |= 64
    loss = np.clip(1.0 - coverage, 0.0, 1.0)
    assert not np.any((grid == 0) & (loss > 0.0001))
    # The following XYZ segments are boundaries, not instructions to bridge them.
    # Compute physical boundary *after* source-based object splits are welded back.
    arrays = {}
    counts = {}
    unsupported = lower_wall_gaps(root, table)
    for kind, subsets in seams.items():
        if not subsets:
            continue
        X = np.vstack(subsets)
        edges, bad, orient = outer(X)
        if bad or orient:
            raise ValueError(f"{kind} topology conflict {bad} {orient}")
        arrays[kind + "_open_xyz"] = edges
        counts[kind] = dict(
            segments=len(edges), m=np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1).sum()
        )
    building_store = np.load("buildings.npz")
    for k, r in load("buildings.json").items():
        if "joint" in r:
            R = building_store["ring_" + k]
            z = R[:, 2] - r["base"]
            idx = z < -0.00002
            if idx.any():
                arrays[k + "_below_base_removed_xyz"] = R[idx]
    np.savez_compressed(
        root / "gaps.npz",
        flags=grid,
        uncovered_fraction=loss.astype("f"),
        eligible_domain=L["E"],
        ground_sample=L["src"],
        water_sample=ws,
        **arrays,
    )
    rules = {
        1: "terrain preview removed, including display fill below buildings",
        2: "water preview removed",
        4: "unobserved inside sampling domain",
        8: "vegetation top retained as proxy, bare earth unknown",
        16: "outside sampling domain, no represented face",
        32: "other uncovered ground or clipped boundary",
        64: "partial cell, see uncovered_fraction",
    }
    omitted = [
        dict(
            uid=k,
            parent_id=d["parent_id"],
            role=d["role"],
            source=d["source"],
            reason=d["variant"],
            triangles=d["triangles"],
        )
        for k, d in meta.items()
        if k not in table
    ]
    assert all(t["reason"] in ("display", "candidate", "join") for t in omitted)
    assert all(t["parent_id"] + ".core" in table for t in omitted if t["reason"] == "join")
    canopies = [r["parent_id"] for r in table.values() if r["role"] == "canopy"]
    detail = dict(
        mode="mark_only",
        source="unknown",
        closed_by_export=False,
        unit="m",
        local_origin=[0, 0, 0],
        semantics="No face is not proof of clearance. The grid counts ground/water coverage, not roofs. Do not decide LoS from an unrepresented cell.",
        file="gaps.npz",
        shape=[H, W],
        cell_m=0.5,
        xy="col*0.5 + 0.25, row*0.5 + 0.25",
        flags=rules,
        cells_per_bit={i: int(((grid & i) > 0).sum()) for i in rules},
        uncovered_m2_inside=float(loss[L["E"]].sum() * 0.25),
        openings=counts,
        exterior_and_crop="unresolved, no artificial vertical closure",
        nominal_bases="Pre-join base only. Vectors *_below_base_removed_xyz are diagnostic, never physical geometry.",
        lower_wall_flags="lower_walls.json",
        uncertain_wall_objects=unsupported,
        open_canopies=canopies,
        canopy_sides="unknown; automatic supports only",
        excluded=omitted,
    )
    dump(root / "gaps.json", detail)
    return dict(cells=detail["cells_per_bit"], edges=counts, excluded=len(omitted))


def run():
    root = home / "rt"
    meshdir = root / "meshes"
    meshdir.mkdir(parents=True, exist_ok=True)
    p = load("plan.json")
    meta = load("readback.json")
    A = dict(np.load("readback.npz"))
    layers = load("readlayers.json")
    assert set(layers[1]) == {k for k, u in meta.items() if u["variant"] in ("core", "common")}
    table = {}
    materials = set()
    attrs = {}
    seams = defaultdict(list)
    for n, k in enumerate(layers[1]):
        d = meta[k]
        assert d["source"] in ("observed", "inferred") and d["variant"] in ("common", "core")
        if d["role"] == "wall":
            assert not d["detail"]["skirt"] and d["variant"] == "core"
        if d["cls"] == "building" and d["role"] == "wall":
            assert d["parent_id"] + ".roof" in layers[1]
        v = world(A[k + "_v"], np.array(d["M"])).astype("<f4")
        f = A[k + "_f"]
        key = f"obj{n:04d}_" + d["role"] + "_" + d["source"] + "_" + re.sub("[^A-Za-z0-9_]", "_", k)
        rel = "meshes/" + key + ".ply"
        path = root / rel
        try:
            v1, f1 = write_ply(path, v, f)
            result = verify(v1, f1, d["role"] == "vehicle", A.get(k + "_part"))
        except Exception as exc:
            raise RuntimeError(f"geometry rejected: {k}") from exc
        if d["role"] == "wall":
            assert v[:, 2].min() >= d["detail"]["nominal_base_m"] - 0.00002
        if d["cls"] in ("terrain", "vegetation", "water"):
            seams["surface"].append(v[f])
        elif d["cls"] == "building":
            seams["building"].append(v[f])
        mat = proxy(d["role"])
        materials.add(mat)
        for a in d["attributes"]:
            attrs[key + "_" + a] = A[k + "_" + a]
        table[k] = dict(
            uid=k,
            xml_id="mesh-" + key,
            name=key,
            parent_id=d["parent_id"],
            category=d["cls"],
            role=d["role"],
            source=d["source"],
            status=d["status"],
            variant=d["variant"],
            frame_index=d["frame_index"],
            basis=d["detail"],
            file=rel,
            sha256=sha(path),
            material_proxy=mat,
            attributes=d["attributes"],
            check=result,
            bounds_m=[v.min(0), v.max(0)],
        )
    np.savez_compressed(root / "faces.npz", **attrs)
    info = gaps(root, meta, A, table, seams)
    xml = ET.Element("scene", version="2.1.0")
    for m in sorted(materials):
        mat = ET.SubElement(xml, "bsdf", type="itu-radio-material", id=m)
        ET.SubElement(mat, "string", name="type", value=m)
        ET.SubElement(mat, "float", name="thickness", value="0.10")
    for k, row in table.items():
        ob = ET.SubElement(xml, "shape", type="ply", id=row["xml_id"])
        ET.SubElement(ob, "string", name="filename", value=row["file"])
        ET.SubElement(ob, "boolean", name="face_normals", value="true")
        ET.SubElement(ob, "ref", name="bsdf", id=row["material_proxy"])
    ET.indent(xml)
    ET.ElementTree(xml).write(root / "scene.xml", encoding="utf-8", xml_declaration=True)
    paths = ["scene.xml", "faces.npz", "gaps.npz", "gaps.json", "lower_walls.json"]
    summary = dict(
        objects=len(table),
        faces=sum(r["check"]["triangles"] for r in table.values()),
        roles=Counter(r["role"] for r in table.values()),
        sources=Counter(r["source"] for r in table.values()),
        closed_vehicles=sum(r["check"].get("closed", False) for r in table.values()),
        gaps=info,
    )
    manifest = dict(
        format="sionna-coarse/1",
        site=site,
        title=job["title"],
        unit="m",
        axes="XYZ local, Z up, add offset to return to registered coordinates",
        offset=job["offset"],
        lock=p["lock"],
        blend_sha256=sha("model.blend"),
        from_layer=p["layers"][1],
        load='sionna.rt.load_scene("scene.xml", merge_shapes=False)',
        merge_shapes=False,
        usage="geometry only; uncalibrated proxies including wet_ground for water and wood for canopy vegetation. Check validity for the chosen frequency and replace before quantitative use.",
        thickness_proxy_m=0.10,
        face_data="faces.npz: {name}_{attribute} in PLY face order, part 0=closed body, 1..4=tyres. grid_code=3 indicates a vegetation proxy, not observed bare ground.",
        gap_policy="mark_only",
        summary=summary,
        objects=table,
        files={n: sha(root / n) for n in paths},
    )
    dump(root / "manifest.json", manifest)
    print("EXPORTED", summary)


if __name__ == "__main__":
    run()
