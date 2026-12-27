"""Preserve registered footing and overhang geometry in both exchange precisions."""

import numpy as np

from .topology import need, solid


def clearance(v0, f0, lower0, v, f, lower):
    """Generalize the passage experiment to any supported lower structure.

    The 15 horizontal sections span the exposed column height. Compare the occupied
    region itself, since matching only area or component count could hide a filled gap.
    A single flat bottom requires no cross-section sampling.
    """
    original = v0[np.unique(f0[lower0])]
    revised = v[np.unique(f[lower])]
    need(len(original) and set(map(tuple, original)) == set(map(tuple, revised)), "changed footing")
    lo, hi = original[:, 2].min(), original[:, 2].max()
    if lo + 0.15 >= hi - 0.08:
        return {"scope": "fixed underside", "sections": 0}
    z = np.linspace(lo + 0.15, hi - 0.08, 15)
    report = {"scope": "registered occupied cross sections", "heights_m": z, "sections": len(z)}
    for precision in ("float64", "float32"):
        a, b = solid(v0.astype(precision), f0), solid(v.astype(precision), f)
        counts = []
        differences = []
        for height in z:
            old, new = a.slice(float(height)), b.slice(float(height))
            before, after = len(old.decompose()), len(new.decompose())
            delta = (old - new).area() + (new - old).area()
            need(
                before == after and delta == 0.0, f"changed lower section at {height} ({precision})"
            )
            counts.append(before)
            differences.append(delta)
        report[precision] = {"components": counts, "max_delta_m2": max(differences)}
    return report
