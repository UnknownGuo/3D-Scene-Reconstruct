"""PathSolver regression for the generated check_lod22 scene only, never survey selection."""

import json
import sys
from pathlib import Path

import numpy as np


def check(folder, case):
    # Import the trusted sibling readers under -I, never Python supplied by a scene.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "scene_pipeline" / "welded"))
    from check_rt import _runtime, require
    import scene_tools as api

    _runtime()
    from sionna.rt import InteractionType, PathSolver, PlanarArray, Receiver, Transmitter

    meta = api.info(folder)
    building = case != "empty"
    require(case in ("empty", "retain", "promote") and meta["stage"] == 2, "unknown synthetic case")
    require(meta["solid_counts"].get("building", 0) == int(building), "unexpected building count")
    freq = 3.5e9
    scene = api.load(folder, frequency_hz=freq)
    scene.tx_array = scene.rx_array = PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V"
    )
    # Only this synthetic fixture has a rectangular building at the centre.
    tx = [0.5, 4.0, 2.0]
    receivers = {
        "corner": [5.0, 0.5, 2.0],
        "direct": [0.5, 7.0, 2.0],
        "perturbed": [5.00025, 0.5, 2.0],
    }
    scene.add(Transmitter(name="tx", position=tx))
    for name, position in receivers.items():
        scene.add(Receiver(name=name, position=position))
    params = dict(
        max_depth=2,
        max_num_paths_per_src=100000,
        samples_per_src=100000,
        synthetic_array=True,
        los=True,
        specular_reflection=True,
        diffuse_reflection=False,
        refraction=False,
        diffraction_lit_region=True,
        seed=42,
        **api.solver_options(folder),
    )
    require(params["diffraction"] and not params["edge_diffraction"], "unexpected solver options")
    result = PathSolver()(scene=scene, **params)
    valid = result.valid.numpy()
    types = result.interactions.numpy()
    delay = result.tau.numpy()
    require(
        valid.shape[:2] == (len(receivers), 1) and delay.shape == valid.shape, "receiver dimensions"
    )
    require(
        np.isfinite(delay[valid]).all() and (delay[valid] >= 0).all(), "nonfinite or negative delay"
    )
    require(
        all(np.isfinite(part.numpy()).all() for part in result.a), "nonfinite channel coefficient"
    )
    diffracted = (types == int(InteractionType.DIFFRACTION)).any(axis=0) & valid
    direct = (types == 0).all(axis=0) & valid
    rows = {}
    for i, name in enumerate(scene.receivers):
        require(name in receivers and valid[i].any(), "no valid path for " + name)
        if name == "direct" or not building:
            require(direct[i].any(), "missing line of sight for " + name)
        else:
            require(
                not direct[i].any() and diffracted[i].any(),
                "missing corner diffraction for " + name,
            )
        rows[name] = dict(
            position_m=receivers[name],
            valid=int(valid[i].sum()),
            los=int(direct[i].sum()),
            diffraction=int(diffracted[i].sum()),
            first_delay_s=float(delay[i][valid[i]].min()),
        )
    require(rows.keys() == receivers.keys(), "receiver roster")
    return dict(
        case=case,
        scope="synthetic",
        frequency_hz=freq,
        tx_m=tx,
        antenna="1x1 iso V",
        solver=params,
        receivers=rows,
        building_diffraction="pass" if building else "N/A",
    )


if __name__ == "__main__":
    report = check(Path(sys.argv[1]), sys.argv[2])
    print("PathSolver", json.dumps(report, allow_nan=False), flush=True)
