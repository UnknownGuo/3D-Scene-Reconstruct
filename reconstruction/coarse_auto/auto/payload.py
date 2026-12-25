"""Produce the common, explicitly sourced mesh list for Blender and radio geometry.
The visible and physical wall meshes are mutually exclusive. Only the physical variant
comes from the pre-join geometry. No render collection or material name drives export.
"""

import re
import warnings
from collections import Counter

import numpy as np
from scene import asf, data, dump, job, load, mesh, obj, oldmesh, site, terrain
from scipy.spatial import cKDTree

SOURCES = {0: "unknown", 1: "observed", 2: "inferred", 4: "placeholder"}
LAYER_NAMES = [
    "01 自动粗模",
    "02 电磁几何 · 关占位与裙边",
    "03 揭开屋盖",
    "04 仅原面观测",
    "05 仅推断",
    "06 仅浏览占位",
    "07 疑似对象",
]
PALETTE = {
    "ground": "b9b59f",
    "paving": "999e9f",
    "preview": "cbbb9d",
    "green": "97b67b",
    "water": "5f9db5",
    "wet": "83a1a0",
    "wall": "e6dbbf",
    "roof": "b56c53",
    "canopy": "6598a3",
    "column": "9c8571",
    "vehicle": "61829e",
    "tyre": "393d43",
    "crown": "63966a",
    "stem": "867154",
    "step": "898b86",
    "candidate": "ba87ac",
}


def visible(variant, role, source):
    if variant == "candidate":
        return [7]
    layers = []
    if variant in ("common", "join", "display"):
        layers.append(1)
        if role not in ("roof", "canopy"):
            layers.append(3)
    if variant in ("common", "core"):
        assert source in ("observed", "inferred")
        layers.extend([2, 4 if source == "observed" else 5])
    if source == "placeholder":
        layers.append(6)
    return layers


def indexed(t):
    v = np.ascontiguousarray(t, "<f4").reshape(-1, 3)
    v[v == 0] = 0.0
    _, j, ix = np.unique(v.view("V12").ravel(), return_index=True, return_inverse=True)
    return v[j], ix.reshape(-1, 3).astype("i")


def compact(v, f):
    idx, inv = np.unique(f, return_inverse=True)
    return v[idx], inv.reshape(-1, 3).astype("i")


def provenance(D, a):
    # Legacy value 3 describes a vegetation surface, not a ground evidence level.
    # Even a new triangle wholly supported by observed samples has a modelled shape.
    g = np.array(D["source"])
    g[g == 3] = 2
    c = D["cell"]
    tri = D["tri"]
    obs = np.flatnonzero(g == 1)
    raw = terrain(site)[c[obs]]
    assert (D["original"][obs] == 1).all() and not a["changed"].ravel()[c[obs]].any()
    same = np.any((tri[obs, None] == raw).all((2, 3)), 1)
    g[obs[~same]] = 2

    # Disallow speculative edge interpolation. Recover the support status of every
    # adaptive corner from the same four surrounding samples as the terrain solver.
    def fan(x, v):
        f = np.pad(x, 1, constant_values=v)
        return np.stack([f[:-1, :-1], f[:-1, 1:], f[1:, :-1], f[1:, 1:]], -1)

    hz = fan(a["h"], np.nan)
    ok = fan(np.isin(a["src"], [1, 2]), False)
    methods = fan(np.isin(a["method"], [1, 2, 4, 6]), False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        center = np.nanmedian(np.where(methods, hz, np.nan), axis=-1)
    unknown = D["guarded"] & ~(ok & (abs(hz - center[..., None]) < 0.115)).any(-1)
    affected = unknown[:-1, :-1] | unknown[:-1, 1:] | unknown[1:, :-1] | unknown[1:, 1:]
    untrusted = affected.ravel()[c] & (g != 4)
    g[untrusted] = 4
    assert not np.any((g == 1) & ((D["original"] != 1) | (D["side"] != 0) | (D["method"] != 0)))
    assert not np.any((D["source"] == 4) & (g != 4))
    trusted = D["allowed"] & np.isin(g, [1, 2])
    return (
        g,
        trusted,
        dict(
            exact_observed=int(np.sum(g == 1)),
            remeshed=int((~same).sum()),
            speculative_edges=int(untrusted.sum()),
            withheld_support=int((D["allowed"] & ~trusted).sum()),
            quarantine=int(a["quarantine"].sum()),
        ),
    )


def run():
    s = site
    I = data(s)[5]
    U = {}
    arrays = {}
    meshes = {}
    assert all(re.fullmatch("[A-Za-z0-9_-]{1,36}", k) for k in I)

    def add(
        uid,
        parent,
        cls,
        role,
        status,
        source,
        variant,
        v,
        f,
        color,
        attrs=None,
        info=None,
        M=None,
        meshkey=None,
    ):
        assert uid not in U and len(uid.encode()) <= 63 and source in SOURCES.values()
        group = meshkey or uid
        attrs = {} if attrs is None else attrs
        if M is None:
            M = np.eye(4)
        v = np.asarray(v, "f")
        f = np.asarray(f, "i")
        assert v.ndim == 2 and v.shape[1] == 3 and f.ndim == 2 and f.shape[1] == 3
        assert (
            len(f) > 0
            and np.isfinite(v).all()
            and np.isfinite(M).all()
            and f.min() >= 0
            and f.max() < len(v)
        )
        assert (
            np.linalg.norm(
                np.cross(
                    v[f[:, 1]].astype(float) - v[f[:, 0]], v[f[:, 2]].astype(float) - v[f[:, 0]]
                ),
                axis=1,
            )
            > 1.0e-11
        ).all(), uid
        attrs0 = {k: np.asarray(w, "i") for k, w in attrs.items()}
        mat = (
            np.array([list(PALETTE).index(color)] * len(f), "i")
            if isinstance(color, str)
            else np.asarray(color, "i")
        )
        assert mat.shape == (len(f),) and all(r.shape == (len(f),) for r in attrs0.values())
        for suffix, r in dict(v=v, f=f, mat=mat, **attrs0).items():
            key = group + "_" + suffix
            if key in arrays:
                assert np.array_equal(r, arrays[key])
            else:
                arrays[key] = r
        meshes[group] = dict(attributes=list(attrs0), vertices=len(v), triangles=len(f))
        meta = I.get(parent, {})
        frames = sorted(set(meta.get("mask_frames", []) + meta.get("frames", [])))
        assert set(frames) <= set(data(site)[3])
        U[uid] = dict(
            uid=uid,
            parent_id=parent,
            cls=cls,
            role=role,
            source=source,
            status=status,
            variant=variant,
            group=group,
            M=M,
            layers=visible(variant, role, source),
            frame_index=[list(data(s)[3]).index(c) for c in frames],
            detail=info or {},
        )

    a = dict(np.load("terrain_input.npz"))
    D = dict(np.load("joined.npz"))
    g, ok, ledger = provenance(D, a)
    H, W = a["src"].shape
    assert np.all(D["original"] == a["original"].ravel()[D["cell"]])
    # Keep the label of the underlying sample separate from the geometry provenance.
    np.savez_compressed(
        "delivered_ground.npz", **{**D, "source": g, "allowed": ok, "grid_code": D["source"]}
    )
    C = D["cell"]
    vegetation = D["source"] == 3
    for code in (1, 2, 4):
        for veg in (False, True):
            ids = np.where((g == code) & (vegetation == veg))[0]
            if not len(ids):
                continue
            role = "visible_veg" if veg else "ground"
            category = "vegetation" if veg else "terrain"
            uid = role + "_" + SOURCES[code]
            v, f = indexed(D["tri"][ids])
            attrs = {
                n: D[n][ids]
                for n in [
                    "cell",
                    "method",
                    "material",
                    "original",
                    "revision",
                    "side",
                    "parent_face",
                ]
            }
            attrs.update(surface_row=ids, grid_code=D["source"][ids], permitted=ok[ids])
            col = (
                "green"
                if veg
                else "preview"
                if code == 4
                else np.where(
                    D["material"][ids] == 2,
                    list(PALETTE).index("paving"),
                    list(PALETTE).index("ground"),
                )
            )
            add(
                uid,
                uid,
                category,
                role,
                "surface",
                SOURCES[code],
                "display" if code == 4 else "common",
                v,
                f,
                col,
                attrs,
                dict(
                    trace="terrain_input / joined / delivered_ground",
                    bare_ground="unknown" if veg else SOURCES[code],
                ),
            )
    if len(D["risers"]):
        # Reject any display-only riser disconnected from measured/derived ground.
        t = D["risers"]
        pts = D["tri"][np.isin(g, [1, 2])].reshape(-1, 3)
        live = (cKDTree(pts).query(t)[0] < 0.00001).all(1)
        for good in (True, False):
            ids = np.flatnonzero(live == good)
            if not len(ids):
                continue
            uid = "riser" if good else "preview_riser"
            add(
                uid,
                uid,
                "terrain",
                "riser",
                "surface",
                "inferred" if good else "placeholder",
                "common" if good else "display",
                *indexed(t[ids]),
                "step",
                dict(riser_row=ids),
                dict(trace="split_decisions"),
            )
    C = oldmesh(s)["wc"]
    ws = a["w"].ravel()[C]
    assert np.isin(ws, [2, 4]).all()
    for code in (2, 4):
        ix = np.flatnonzero(ws == code)
        if not len(ix):
            continue
        uid = "water_" + SOURCES[code]
        add(
            uid,
            uid,
            "water",
            "water",
            "surface",
            SOURCES[code],
            "display" if code == 4 else "common",
            *indexed(oldmesh(s)["water"][ix]),
            "wet" if code == 4 else "water",
            dict(cell=C[ix], water_row=ix),
            dict(trace="land.w / level", absolute_level="unknown"),
        )
    b = load("buildings.json")
    parts = dict(np.load("buildings.npz"))
    foliage = dict(np.load("trees.npz"))
    edits = load("crown_edits.json")
    shells = dict(np.load("shells.npz"))
    poses = load("placements.json")
    for k, q in I.items():
        cls = q["cls"]
        st = q["status"]
        q.get("frames", [])
        pivot = np.zeros(3)
        if cls in ("tree", "building") and st != "candidate":
            VV = asf(mesh(s, k)[0])
            pivot[:2] = np.rint(q["center"][:2])
            # Use an exactly representable local origin for editing, never introduce a seam.
            pivot[:2] = np.where(VV[:, :2].min(0) < 0.5 * pivot[:2] + 0.05, 0.0, pivot[:2])

        def objadd(uid, role, variant, v, f, color, **kw):
            if np.any(pivot):
                M = np.eye(4)
                M[:3, 3] = pivot
                local = asf(v - pivot)
                assert np.array_equal((local + pivot).astype("f"), np.asarray(v, "f")), uid
                kw["M"] = M
                v = local
            add(
                uid,
                k,
                cls,
                role,
                st,
                "unknown" if variant == "candidate" else "inferred",
                variant,
                v,
                f,
                color,
                **kw,
            )

        if st == "candidate":
            v, f, M = obj(s, k)
            objadd(
                k + ".candidate",
                "candidate",
                "candidate",
                v,
                f,
                "candidate",
                M=M,
                info=dict(trace="inventory; status candidate"),
            )
        elif cls == "vehicle":
            t = q["template"]
            v, f, part = [shells[t + "_" + z] for z in ("v", "f", "part")]
            color = np.where(part == 0, list(PALETTE).index("vehicle"), list(PALETTE).index("tyre"))
            pose = poses[k]
            objadd(
                k,
                "vehicle",
                "common",
                v,
                f,
                color,
                M=pose["M"],
                meshkey="template_" + t,
                attrs=dict(part=part),
                info=dict(
                    template=t,
                    grade_arm=pose["arm"],
                    joint_solution=pose.get("joint", False),
                    wheel_gaps_m=pose.get("final_gaps"),
                    review=pose.get("review"),
                    trace="shells / placements / platform",
                ),
            )
        elif cls == "tree":
            v, f = foliage[k + "_v"], foliage[k + "_f"]
            stem = q.get("vertex_groups", [[None, 0, 0]])[0]
            part = np.all((f >= stem[1]) & (f < stem[2]), 1)
            color = np.where(part, list(PALETTE).index("stem"), list(PALETTE).index("crown"))
            objadd(
                k,
                "tree",
                "common",
                v,
                f,
                color,
                attrs=dict(stem=part),
                info=dict(
                    trace="inventory / crown_edits",
                    crown=edits.get(k, {}).get("status", "original proxy"),
                ),
            )
        elif cls == "building":
            R = b[k]
            slab = k + ".roof" in R["parts"]
            info = dict(
                trace="buildings / profiles",
                profile=R["profile"],
                setback=R["street"].get("action"),
                contact=R["status"],
                nominal_base_m=R["base"],
            )

            def part(n, tag):
                return tuple(parts[tag + "_" + n + "_" + w] for w in ["v", "f"])

            for n in R["parts"]:
                role = n.split(".")[-1]
                v, f = part(n, "core")
                if role != "wall":
                    role = "column" if role.startswith("post") else role
                    objadd(
                        n,
                        role,
                        "common",
                        v,
                        f,
                        role,
                        info=dict(
                            **info, open_sides="unknown" if role in ("canopy", "column") else None
                        ),
                    )
                    continue

                def top(v, f):
                    t = v[f].astype(float)
                    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                    return normal[:, 2] > 0.035 * np.linalg.norm(normal, axis=1)

                roof = top(v, f)
                if not slab:
                    assert roof.any(), k
                    objadd(k + ".roof", "roof", "common", *compact(v, f[roof]), "roof", info=info)
                # A clean facade stops at the pre-join base. Discard any internal top cap below a separate slab.
                # Retain the nominal underside, labelled so that consumers can distinguish it from the vertical wall.
                physical = f[~roof]
                v0, f0 = compact(v, physical)
                floor = v0[f0, 2].max(1) < R["base"] + 0.00002
                objadd(
                    k + ".core",
                    "wall",
                    "core",
                    v0,
                    f0,
                    "wall",
                    attrs=dict(base_cap=floor),
                    info=dict(**info, skirt=False),
                )
                vv, ff = part(n, "view")
                if not slab:
                    # Identify the actual retained roof faces, since the wall tessellation can introduce
                    # short edges with slanted normals. The full original top must be present exactly once.
                    def triangle_ids(t):
                        return np.ascontiguousarray(t, "<f4").view("V36").ravel()

                    sky = np.isin(
                        triangle_ids(vv[ff].reshape(-1, 9)), triangle_ids(v[f[roof]].reshape(-1, 9))
                    )
                    assert np.array_equal(vv[ff[sky]].astype("f"), v[f[roof]].astype("f")), k
                    ff = ff[~sky]
                vv, ff = compact(vv, ff)
                sk = vv[ff, 2].min(1) < R["base"] - 0.00002
                objadd(
                    k + ".wall",
                    "wall",
                    "join",
                    vv,
                    ff,
                    "wall",
                    attrs=dict(touches_skirt=sk),
                    info=dict(
                        **info, skirt=bool(sk.any()), display_join=True, core_uid=k + ".core"
                    ),
                )
        else:
            raise ValueError("Unsupported inventory class " + cls)
    active = {k for k, q in I.items() if q["status"] != "candidate"}
    for layer in [1, 2, 7]:
        ids = {
            u["parent_id"]
            for u in U.values()
            if layer in u["layers"] and u["cls"] in ("vehicle", "tree", "building")
        }
        assert ids == (active if layer != 7 else set(I) - active)
    sources = Counter(u["source"] for u in U.values())
    numbers = dict(
        inventory=len(I),
        active=len(active),
        candidates=len(I) - len(active),
        objects=len(U),
        source=sources,
        levels={
            str(i + 1): sum(i + 1 in u["layers"] for u in U.values())
            for i in range(len(LAYER_NAMES))
        },
        provenance=ledger,
    )
    dump(
        "plan.json",
        dict(
            format="scene-bundle/1",
            unit="m",
            site=s,
            title=job["title"],
            grid_m=0.5,
            offset=job["offset"],
            palette=PALETTE,
            lock=job.get("lock_sha256", "dev"),
            sources=SOURCES,
            objects=U,
            meshes=meshes,
            layers=LAYER_NAMES,
            numbers=numbers,
        ),
    )
    np.savez_compressed("plan.npz", **arrays)
    print("canonical plan", numbers, flush=True)


if __name__ == "__main__":
    run()
