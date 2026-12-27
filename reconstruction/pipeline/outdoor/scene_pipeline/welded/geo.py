"""Local metre coordinates for the supplied scene (standard library only).
geographic arguments and results use latitude, longitude, altitude, in degrees, degrees, m.
Default altitude is in the flight photo absolute-height convention, whose datum is not
survey-certified. If a reliable control fixes a datum offset, pass height_correction_m =
height in the photo reference - instrument reading. No silent geoid or GCJ-02 shifts.
"""

import json
from math import (
    asinh,
    atan2,
    atanh,
    cos,
    cosh,
    degrees,
    hypot,
    isfinite,
    radians,
    sin,
    sinh,
    sqrt,
    tan,
)
from pathlib import Path

_a = 6378137.0
_f = 1 / 298.257223563
_n = _f / (2 - _f)
_e = sqrt(_f * (2 - _f))


def _utm_north(lat, lon, zone):
    # WGS84 transverse Mercator, Krueger series. This adapter is for local northern zones.
    d = lon - (zone * 6 - 183)
    if not (0 <= lat < 84 and abs(d) < 4):
        raise ValueError("outside northern project grid")
    phi = radians(lat)
    lam = radians(d)
    n = _n
    A = _a / (1 + n) * (1 + n * n / 4 + n**4 / 64 + n**6 / 256)
    alpha = (
        n / 2 - 2 * n * n / 3 + 5 * n**3 / 16 + 41 * n**4 / 180 - 127 * n**5 / 288,
        13 * n * n / 48 - 3 * n**3 / 5 + 557 * n**4 / 1440 + 281 * n**5 / 630,
        61 * n**3 / 240 - 103 * n**4 / 140 + 15061 * n**5 / 26880,
        49561 * n**4 / 161280 - 179 * n**5 / 168,
        34729 * n**5 / 80640,
    )
    tau = sinh(asinh(tan(phi)) - _e * atanh(_e * sin(phi)))
    xi = atan2(tau, cos(lam))
    eta = asinh(sin(lam) / hypot(tau, cos(lam)))
    x = eta
    y = xi
    for j, q in enumerate(alpha, 1):
        x += q * cos(2 * j * xi) * sinh(2 * j * eta)
        y += q * sin(2 * j * xi) * cosh(2 * j * eta)
    return (500000.0 + 0.9996 * A * x, 0.9996 * A * y)


def _raw(g, lat, lon):
    pr = g["projection"]
    if pr["type"] == "utm_north":
        x, y = _utm_north(lat, lon, pr["zone"])
        return x - pr["grid_zero_m"][0], y - pr["grid_zero_m"][1]
    if pr["type"] != "linear_degree":
        raise ValueError("unknown projection")
    u, v = pr["metres_per_lon_lat_degree"]
    p, q = pr["latlon_zero_deg"]
    return (lon - q) * u, (lat - p) * v


def _back(g, x, y):
    projection = g["projection"]
    lat, lon = projection["latlon_zero_deg"]
    if projection["type"] == "linear_degree":
        u, v = projection["metres_per_lon_lat_degree"]
        return lat + y / v, lon + x / u
    eps = 1e-6
    for _ in range(6):
        u, v = _raw(g, lat, lon)
        if max(abs(u - x), abs(v - y)) < 2e-8:
            return lat, lon
        i, j = _raw(g, lat + eps, lon)
        k, l = _raw(g, lat, lon + eps)
        i -= u
        j -= v
        k -= u
        l -= v
        d = i * l - k * j
        lat += eps * ((x - u) * l - (y - v) * k) / d
        lon += eps * ((y - v) * i - (x - u) * j) / d
    raise ArithmeticError("inverse projection failed to converge")


def spec(source=None):
    if isinstance(source, dict):
        return source
    return json.loads(
        (Path(source) if source else Path(__file__).with_name("geo_transform.json")).read_text(
            encoding="utf8"
        )
    )


def _valid(g, lat, lon, h):
    lat0, lon0 = g["projection"]["latlon_zero_deg"]
    if not all(isfinite(w) for w in (lat, lon, h)) or max(abs(lat - lat0), abs(lon - lon0)) > 0.1:
        raise ValueError("expected latitude, longitude, height near this site")


def to_local(latitude, longitude, altitude, *, source=None, height_correction_m=0.0):
    """Map a position to Blender/Sionna XYZ metres in the supplied local scene."""
    g = spec(source)
    _valid(g, latitude, longitude, altitude + height_correction_m)
    x, y = _raw(g, latitude, longitude)
    u, v, w = g["model_shift_m"]
    return (
        x - u,
        y - v,
        altitude + height_correction_m - g["vertical"]["photo_absolute_at_metric_zero_m"] - w,
    )


def from_local(x, y, z, *, source=None, height_correction_m=0.0):
    g = spec(source)
    u, v, w = g["model_shift_m"]
    p, q = _back(g, x + u, y + v)
    h = z + w + g["vertical"]["photo_absolute_at_metric_zero_m"] - height_correction_m
    _valid(g, p, q, h)
    return p, q, h


def _ecef(lat, lon, h):
    b, l = map(radians, (lat, lon))
    N = _a / sqrt(1 - _e**2 * sin(b) ** 2)
    return (N + h) * cos(b) * cos(l), (N + h) * cos(b) * sin(l), (N * (1 - _e**2) + h) * sin(b)


def _geographic(x, y, z):
    r = hypot(x, y)
    b = atan2(z, r * (1 - _e**2))
    for _ in range(8):
        N = _a / sqrt(1 - _e**2 * sin(b) ** 2)
        b = atan2(z + _e**2 * N * sin(b), r)
    return degrees(b), degrees(atan2(y, x)), r / cos(b) - _a / sqrt(1 - _e**2 * sin(b) ** 2)


def to_enu(x, y, z, *, source=None):
    """Scene XYZ -> local WGS84 tangent frame at scene origin, under the recorded height assumption."""
    g = spec(source)
    a = _ecef(*from_local(x, y, z, source=g))
    d = [u - v for u, v in zip(a, g["ecef_origin_m"])]
    return tuple(sum(i * j for i, j in zip(row, d)) for row in g["ecef_to_enu_rotation"])


def enu_to_local(e, n, u, *, source=None):
    g = spec(source)
    p = g["ecef_origin_m"]
    xyz = [
        v + sum(i * j for i, j in zip(row, (e, n, u)))
        for v, row in zip(p, zip(*g["ecef_to_enu_rotation"]))
    ]
    return to_local(*_geographic(*xyz), source=g)


if __name__ == "__main__":
    import sys

    print(to_local(*map(float, sys.argv[1:])))
