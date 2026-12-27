"""Adjustable reference values for package testing. No local radio fitting is implied."""

import math

from .exchange import EV, MAT

# epsilon_r, sigma_S_per_m, effective_slab_m, scattering amplitude, Blender sRGB, label
SPEC = {
    "concrete": (5.3, 0.085, 0.24, 0.14, "c9c2b2", "建筑混凝土"),
    "brick": (3.9, 0.03, 0.22, 0.17, "ba8a6c", "砖混外墙"),
    "roof_metal": (1.0, 1e6, 0.0012, 0.07, "839eab", "金属屋盖"),
    "tile": (4.2, 0.026, 0.035, 0.15, "b96d4f", "瓦屋顶"),
    "asphalt": (4.2, 0.04, 0.14, 0.11, "949794", "沥青与硬地"),
    "plastic": (2.7, 0.021, 0.015, 0.16, "bb6958", "塑胶运动场"),
    "water": (75.0, 1.3, 1.0, 0.015, "477d9b", "淡水面"),
    "metal": (1.0, 1e6, 0.0015, 0.1, "708591", "金属车身"),
    "rubber": (3.2, 0.047, 0.034, 0.26, "35393c", "橡胶轮与履带"),
    "soil_dry": (4.0, 0.018, 0.35, 0.19, "bbaa83", "干土"),
    "soil_wet": (18.0, 0.19, 0.35, 0.17, "877960", "湿土"),
    "grass": (7.0, 0.054, 0.18, 0.28, "9ab37c", "草地与表土"),
    "crop": (11.0, 0.11, 0.35, 0.32, "a9ad6a", "农田与表土"),
    "canopy": (1.55, 0.009, 1.0, 0.45, "4a846b", "乔木树冠"),
    "wood": (2.0, 0.019, 0.18, 0.16, "795843", "树干与木材"),
    "shrub": (2.25, 0.02, 0.56, 0.42, "739552", "灌木"),
    "stone": (5.7, 0.035, 0.32, 0.11, "ab9b85", "石材"),
}
EVIDENCE = dict(zip(EV, ("148a9d", "6487d7", "e79d35", "8e8791")))


def palette():
    if set(SPEC) != set(MAT):
        raise ValueError("Incomplete material library")
    f = 3.5e9
    materials = {}
    for name, (er, sig, d, scatter, color, label) in SPEC.items():
        props = {
            "relative_permittivity": er,
            "conductivity": sig,
            "thickness": d,
            "scattering_coefficient": scatter,
            "xpd_coefficient": 0.0,
        }
        m = {
            "label_zh": label,
            "srgb": color,
            "model": "radio-material",
            "parameters": props,
            "frequency_overrides": {},
            "measurement": "engineering_proxy",
        }
        if name in ("canopy", "shrub"):
            # Bulk dielectric field decay only. Excludes interface and secondary scattering losses.
            omega = 2 * math.pi * f
            alpha = (
                omega
                / 299792458.0
                * math.sqrt(
                    er * 0.5 * (math.hypot(1.0, sig / (omega * 8.8541878128e-12 * er)) - 1.0)
                )
            )
            m.update(
                reference_normal_bulk_loss_db_per_slab=20 * math.log10(math.e) * alpha * d,
                loss_note="Normal-incidence bulk term at reference frequency, per equivalent slab. RT uses thickness, permittivity, conductivity and scattering. No separate dB multiplier.",
            )
        materials[name] = m
    return {
        "reference_frequency_hz": f,
        "units": {"conductivity": "S/m", "thickness": "m", "frequency": "Hz"},
        "note": "Uncalibrated, adjustable effective slab assumptions. No measured electromagnetic accuracy. Override values for a frequency with a decimal integer Hz key under frequency_overrides and use scene_tools.load().",
        "evidence_srgb": EVIDENCE,
        "materials": materials,
    }
