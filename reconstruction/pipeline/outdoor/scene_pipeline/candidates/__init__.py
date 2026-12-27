"""Evidence-driven LoD2.2 geometry proposals. No selection, archive I/O or publication here."""

from functools import cached_property

import numpy as np
import shapely as sh

from . import adjustments, caps, caps_local, lattice, planes, wings
from .joining import check, prepare
from .panels import attach, measured_eave, partition
from .passage import clearance
from .repeated import bay_shell, regular_bays
from .terrace import stepped
from .topology import need, normal, project_roof, regular_groups

MODES = (
    ("planes", "parallel", "cylinder", "terrace", "plates", "refit", "relief", "compound_hip")
    + lattice.MODES
    + caps_local.MODES
    + ("cylinder_rim",)
)


def _support(q, points, normals=None):
    x = np.asarray(points, dtype=float)
    need(x.ndim == 2 and x.shape[1] == 3 and np.isfinite(x).all(), "invalid XYZ samples")
    need(len(x) > 0, "no observed roof samples")
    heights, face = project_roof(q, x)
    need((face >= 0).all(), "point outside registered roof")
    if normals is not None:
        normals = np.asarray(normals, dtype=float)
        need(normals.shape == x.shape and np.isfinite(normals).all(), "invalid observed normals")
    mask = np.ones(len(x), bool)
    return {
        "q": q,
        "X": x,
        "N": normals,
        "h": heights,
        "face": face,
        "masks": {"roof": mask, "roof_with_cues": mask},
    }


def _roles(v, f):
    n = normal(v, f)
    z = n[:, 2] / np.linalg.norm(n, axis=1)
    return np.where(z > 0.12, "roof", np.where(z < -0.12, "base", "wall"))


def _source_planes(v, f, ids, names):
    order = np.argsort(ids)
    offsets = np.cumsum(np.bincount(ids))
    for group, name in names.items():
        if name.startswith("roof"):
            faces = f[order[offsets[group - 1] : offsets[group]]]
            coords = v[np.unique(faces)]
            centered = coords - coords.mean(0)
            axis = np.linalg.svd(centered, full_matrices=False)[2][-1]
            yield {"tag": group, "n": len(faces), "deviation_m": float(abs(centered @ axis).max())}


def _proposal(q, v, f, spec):
    quality = check(v, f)
    single = check(v.astype("f4").astype(float), f)
    # A replacement of the upper shell must never change the coordinates of the underside.
    old_role, role = _roles(q["v"], q["f"]), _roles(v, f)
    spec["clearance"] = clearance(q["v"], q["f"], old_role == "base", v, f, role == "base")
    ids, names, counts = regular_groups(v, f)
    spec["source_planes"] = list(_source_planes(v, f, ids, names))
    meta = dict(
        q["meta"],
        fit=spec,
        method=spec["kind"],
        quality=quality,
        quality_float32=single,
        group_names={str(g): n for g, n in names.items()},
        group_counts=counts,
    )
    # No material reassignment from geometry alone. A mixed-material surface needs
    # an explicit per-face mapping if the original topology cannot be reused.
    materials = np.asarray(q["mat"])
    prior = np.asarray(q["evidence"])
    evidence = np.full(len(f), "inferred", dtype="U11")
    if np.array_equal(f, q["f"]):
        mat = materials.copy()
        # Geometry changes may lower confidence, but never upgrade an unknown proxy.
        fixed = np.all(v[f] == q["v"][q["f"]], axis=(1, 2))
        keep = fixed | np.isin(prior, ["placeholder", "unknown"])
        evidence[keep] = prior[keep]
    else:
        mat = np.empty(len(f), dtype=materials.dtype)
        for label in np.unique(role):
            src = np.unique(materials[old_role == label])
            need(len(src) == 1, f"ambiguous material provenance on {label}")
            mat[role == label] = src[0]
            previous = prior[old_role == label]
            for weak in ("unknown", "placeholder"):
                if weak in previous:
                    evidence[role == label] = weak
                    break
    return dict(
        q,
        v=v,
        f=f,
        groups=ids,
        meta=meta,
        mat=mat,
        evidence=evidence,
        prototype=None,
    )


class _Building:
    def __init__(self, base, points, cues, normals, noise_m, foot):
        need(base["kind"] == "building", "expected a building")
        # Exchange v is already in scene XYZ. The object transform records its
        # editable pivot and must not be applied a second time.
        self.base = base
        base = prepare(base)
        v, f = base["v"], base["f"]
        ids, names, _ = regular_groups(v, f)
        self.q = dict(base, v=v, f=f, groups=ids, meta=dict(base["meta"], group_names=names))
        self.points = points
        self.cues = cues
        self.normals = normals
        self.noise_m = noise_m
        self.foot = foot
        self.field_cache = {}

    @cached_property
    def support(self):
        return _support(self.q, self.points)

    @cached_property
    def lid(self):
        return measured_eave(self.q)

    @cached_property
    def bays(self):
        return regular_bays(self.lid[0], self.support["X"])

    @cached_property
    def primary(self):
        return planes.learn(self.lid[0], self.support["X"])

    @cached_property
    def compound(self):
        return wings.supported(self.lid[0], self.support["X"], self.primary)

    @cached_property
    def training(self):
        need(self.normals is not None, "missing measured roof normals")
        normals = np.asarray(self.normals, dtype=float)
        need(
            normals.shape == self.support["X"].shape and np.isfinite(normals).all(),
            "invalid observed normals",
        )
        need(np.count_nonzero(abs(normals[:, 2]) > 0.65) >= 48, "no supported planar sample")
        return dict(
            self.support,
            N=normals,
            lid=self.lid,
            description={"noise_m": self.noise_m},
        )

    @cached_property
    def envelope(self):
        # All local routes share the same training fit, including its rejection.
        try:
            return lattice.learn(self.training), None
        except ValueError as exc:
            return None, str(exc)

    @cached_property
    def reference_precision(self):
        from ..assessment.precision import coherent

        # Restore actual planar groups on the *original* LoD1 mesh. Outdoor's
        # broad 'roof' label alone spans multiple pitched planes.
        q = self.base
        groups, names, _ = regular_groups(q["v"], q["f"])
        prior = dict(q, groups=groups, meta=dict(q["meta"], group_names=names))
        return coherent(prior)[0]["roof"]

    @cached_property
    def footprint(self):
        if self.foot is not None:
            shape = self.foot
        else:
            v, f = self.q["v"], self.q["f"]
            floor = f[_roles(v, f) == "base"]
            need(len(floor) > 0 and np.ptp(v[floor, 2]) == 0, "missing measured ground footprint")
            shape = sh.union_all(sh.polygons(v[floor, :2]))
        need(shape.is_valid and shape.area > 0, "invalid ground footprint")
        return shape

    def alternatives(self, mode):
        c = self.training
        if mode.startswith("compound"):
            v, f, spec = lattice.synthesize(c, mode, self.compound)
        else:
            envelope, reason = self.envelope
            need(envelope is not None, reason)
            c = dict(c, envelope=envelope.copy())
            if mode in caps_local.MODES:
                c.update(
                    foot=self.footprint if mode != "local" else self.foot,
                    field_cache=self.field_cache,
                )
                v, f, spec = caps_local.recover(c, mode)
            else:
                v, f, spec = lattice.synthesize(c, mode)
        # The archived more.alternative condition is evaluated on the complete
        # input. Never infer improvement merely because a trial was generated.
        prior = self.reference_precision
        if prior["violations"] and spec["panels"] < prior["groups"] / 3:
            spec.update(
                resolved_rough_surface=True,
                supported_analytic_plane_n=len(spec["planes"]),
                source_rough_violations=prior["violations"],
                source_groups=prior["groups"],
            )
        return v, f, spec

    def build(self, mode):
        if mode in lattice.MODES or mode in caps_local.MODES:
            return self.alternatives(mode)
        if mode == "relief":
            need(self.cues is not None and self.cues[1] is not None, "missing roof cue normals")
            return adjustments.relief(_support(self.q, *self.cues))
        if mode == "plates":
            return adjustments.plates(self.support)
        if mode == "refit":
            return adjustments.refit(self.support)
        x = self.support["X"]
        need(
            len(x) >= 10 and sh.convex_hull(sh.multipoints(x[:, :2])).area > 0,
            "insufficient roof support",
        )
        hull, ring, lower = self.lid
        if mode == "planes":
            spec = self.primary.copy()
            shell = partition(hull, planes.structure_lines(spec), lambda p: planes.predict(spec, p))
        elif mode == "compound_hip":
            shell, spec = wings.compound(hull, self.compound.copy())
        elif mode == "cylinder_rim":
            shell, spec = caps.cylinder_rim(hull, x, self.bays[0])
        elif mode == "terrace":
            shell, spec = stepped(hull, x)
        else:
            need(mode in ("parallel", "cylinder"), "unknown candidate mode")
            shell, spec = bay_shell(hull, x, *self.bays, cylinder=mode == "cylinder")
        v, f = attach(self.q, shell, hull, ring, lower)
        return v, f, spec


def generate(
    base: dict,
    points: np.ndarray,
    record: dict,
    *,
    cues=None,
    normals=None,
    noise_m=None,
    foot=None,
):
    """Yield one (mode, exchange object or None, rejection or None) for every mode.

    Points are the caller's fixed, observed training roof domain in world metres.
    Optional cues are the wider roof domain and measured normals for secondary relief.
    Lattice models require calibrated normals on the very same training rows.
    Local overlays also use measured noise and the registered ground footprint.
    Geometry comes from the registered LoD1 mesh, never inventory labels or scene IDs.
    """
    try:
        building = _Building(base, points, cues, normals, noise_m, foot)
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        for mode in MODES:
            yield mode, None, f"invalid reference: {exc}"
        return
    for mode in MODES:
        try:
            obj = _proposal(building.q, *building.build(mode))
        except (
            ValueError,
            KeyError,
            IndexError,
            RuntimeError,
            FloatingPointError,
            np.linalg.LinAlgError,
            sh.errors.GEOSException,
        ) as exc:
            yield mode, None, f"{type(exc).__name__}: {exc}"
        else:
            yield mode, obj, None
