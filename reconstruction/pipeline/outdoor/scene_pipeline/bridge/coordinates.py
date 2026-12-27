"""Reconstruct the survey chart using only registered modelling metadata."""

from math import cos, radians, sin

import numpy as np

from coreio import fingerprint, load, require, stats

from ..welded import geo


def _vertical(origin, tagged):
    altitude = origin["alt"]
    require(altitude in ("abs_alt", "rel_alt"), "unsupported elevation reference")
    shift = origin["z_offset"]
    require(np.isfinite(shift), "nonfinite Z offset")
    for row in tagged:
        require(row["z"] == row[altitude] - shift, "inconsistent modelling Z")
    dz = np.asarray([row["abs_alt"] - row["z"] for row in tagged if row.get("abs_alt") is not None])
    require(len(dz) and np.isfinite(dz).all(), "missing absolute elevation control")
    offset = float(np.median(dz)) if altitude == "rel_alt" else shift
    return {
        "reference": "photo AbsoluteAltitude (m)",
        "photo_absolute_at_metric_zero_m": offset,
        "method": "median_photo_abs_minus_relative" if altitude == "rel_alt" else "source_z_offset",
        "absolute_minus_metric_m": {
            "n": len(dz),
            "min": dz.min(),
            "p05": np.percentile(dz, 5),
            "p50": np.median(dz),
            "p95": np.percentile(dz, 95),
            "max": dz.max(),
            "mad": np.median(np.abs(dz - offset)),
        },
        "ellipsoidal_verified": False,
        "orthometric_or_normal_verified": False,
        "terrain_altitude_instrument_calibrated": False,
        "datum_warning": "Photo absolute height approximates ellipsoid height for ENU. Independent vertical control is required for survey use.",
    }


def chart(root, site, structure, shape):
    source = load(root / "source.json")
    require(
        source["key"] == site
        and fingerprint(source["files"]) == source["digest"] == structure["source"],
        "source mismatch",
    )
    alignment = load(root / "alignment.json")
    domain = load(root / "assembly/domain.json")
    extent = load(root / "geometry/extent.json")
    origin = source["origin"]
    require(
        alignment["source"] == source["digest"]
        and alignment["projection"] == origin == extent["metric"],
        "projection mismatch",
    )
    views = domain["views"]
    model = [row for row in source["files"] if row["role"] == "model"]
    by_name = {row["name"]: row for row in model}
    require(
        len(by_name) == len(model)
        and views == sorted(load(root / "undistorted.json")["images"])
        and set(views) <= by_name.keys(),
        "modelling view ledger",
    )
    tagged = [by_name[name] for name in views if "z" in by_name[name]]
    require(
        domain["extent"] == extent["bounds"] and extent["spacing"] == 0.5, "grid domain mismatch"
    )
    x0, x1, y0, y1 = domain["extent"]
    require(
        list(shape) == extent["shape"] == [2 * (y1 - y0), 2 * (x1 - x0)] and min(shape) > 0,
        "grid shape mismatch",
    )
    scale = np.asarray(origin["xy_per_degree"])
    require(
        scale.shape == (2,) and np.isfinite(scale).all() and (scale > 0).all(),
        "invalid chart scale",
    )
    g = {
        "version": 1,
        "site": site,
        "linear_unit": "m",
        "axes": "projected_east projected_north up",
        "angle_order": "latitude longitude",
        "rotation": "row-major",
        "geotag_source": origin["source"],
        "projection": {
            "type": "linear_degree",
            "latlon_zero_deg": origin["latlon"],
            "metres_per_lon_lat_degree": scale.tolist(),
        },
        "model_shift_m": [float(x0), float(y0), 0.0],
        "vertical": _vertical(origin, tagged),
    }
    ref = geo.from_local(0, 0, 0, source=g)
    a, b = map(radians, ref[:2])
    g.update(
        local_zero_lat_lon_h=list(ref),
        ecef_origin_m=list(geo._ecef(*ref)),
        ecef_to_enu_rotation=[
            [-sin(b), cos(b), 0.0],
            [-sin(a) * cos(b), -sin(a) * sin(b), cos(a)],
            [cos(a) * cos(b), cos(a) * sin(b), sin(a)],
        ],
    )
    xy = [
        np.linalg.norm(np.subtract(geo._raw(g, r["lat"], r["lon"]), [r["x"], r["y"]]))
        for r in tagged
    ]
    # Existing R5 acceptance limit for replaying the linear-degree chart.
    require(np.isfinite(xy).all() and max(xy) < 0.0072, "cannot reproduce modelling XY")
    g["training_support"] = {
        "poses": len(views),
        "tags": len(tagged),
        "source_xy_replay_m": stats(xy),
    }
    return g, set(views)
