"""Product stage-four admission and tie-breaking on one immutable observation domain."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Admission:
    """Constants inherited from product stage four, with units for the private run record."""

    max_deviation_m: float = 0.001
    area_change_m2: float = 0.25
    min_supported_samples: int = 12
    free_ray_count: int = 8


RULES = Admission()


def decision(q, c, res, before):
    blockers = []
    m = res["measured"]
    old = before
    spec = q["meta"]["fit"]
    prec = res["precision"]
    for name in ("roof", "wall"):
        if prec[name]["violations"]:
            blockers.append("not_planar_" + name)
    if (
        max([u["deviation_m"] for u in spec.get("source_planes", [])] + [0.0])
        > RULES.max_deviation_m
    ):
        blockers.append("unflattened_source_patch")
    if (
        q["meta"]["quality"]["duplicate_positions"]
        or q["meta"]["quality_float32"]["duplicate_positions"]
    ):
        blockers.append("duplicate_vertex")
    if spec.get("sagitta_limit", 0.0) > RULES.max_deviation_m:
        blockers.append("coarse_curved_span")
    if res["neighbors"]["intersections"]:
        blockers.append("neighbor_intrusion")
    if res["inherited_neighbors"]["intersections"]:
        blockers.append("inherited_object_intrusion")
    if res["foot"]["added_ground"]["road"] or res["foot"]["added_ground"]["wet"]:
        blockers.append("road_or_water_occupation")
    t = res["rays"]["totals"]["all"]
    if not t.get("valid"):
        blockers.append("no_calibrated_depth")
    if res["rays"]["new_blocks"]["serious"]:
        blockers.append("corroborated_free_space_block")
    if res["foot"]["retracted"] > RULES.area_change_m2 and not (
        res["foot"]["released"].get("proof", {}).get("observed", 0)
        or t.get("correctly_removed", 0) >= RULES.free_ray_count
    ):
        blockers.append("unsupported_retraction")
    if res["foot"]["added"] > RULES.area_change_m2 and m["wall"]["n"] < RULES.min_supported_samples:
        blockers.append("unsupported_expansion")
    noise = c["description"]["noise_m"]
    if noise is None or m["roof"]["n"] < RULES.min_supported_samples:
        blockers.append("insufficient_roof_grounding")
    good = []
    for key in ("roof", "wall"):
        if m[key]["n"] < RULES.min_supported_samples:
            continue
        delta = m[key]["mean_clipped_1m"] - old[key]["mean_clipped_1m"]
        if noise is not None and delta > noise:
            blockers.append(key + "_outside_noise")
    if m["overall"]["n"] and noise is not None:
        if m["overall"]["mean_clipped_1m"] < old["overall"]["mean_clipped_1m"]:
            good.append("lower_3d_residual")
        if spec.get("resolved_rough_surface") and spec.get("supported_analytic_plane_n", 0) > 0:
            good.append("measured_planes_replace_nonplanar_interpolation")
        if spec["kind"] == "terrace" and m["roof"]["n"] and m["roof"]["p90"] < old["roof"]["p90"]:
            good.append("measured_lower_terrace")
        if (
            t["released"] > t["added_in_free"] + RULES.free_ray_count
            and res["foot"]["retracted"] > RULES.area_change_m2
        ):
            good.append("false_wall_retracted")
    if not good:
        blockers.append("no_supported_improvement")
    return dict(
        eligible=not blockers,
        reasons=blockers,
        better=good,
        measured_noise_m=noise,
        material="unchanged proxy",
        gate4="requires integration reopening and independent RT load",
    )


def priority(t):
    d = t["measured"]
    r = t["rays"]["totals"]["all"]
    return (
        d["overall"]["mean_clipped_1m"],
        r["new_free"] - r["old_free"],
        -(r["new_near"] - r["old_near"]),
        t["n_f"],
        t["mode"],
    )
