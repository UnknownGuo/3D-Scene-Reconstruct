import json
import time

import numpy as np
import sionna.rt as srt

BASE = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/proc_city"
sc = srt.load_scene(f"{BASE}/city_scene.xml")
print("objects", len(sc.objects), "materials", len(sc.radio_materials))
for n, m in sc.radio_materials.items():
    print("  ", n, type(m).__name__, getattr(m, "itu_type", None), getattr(m, "relative_permittivity", None))
bb = sc.mi_scene.bbox()
mn, mx = np.array(bb.min), np.array(bb.max)
print("bbox", np.round(mn, 1), np.round(mx, 1))

B = json.load(open(f"{BASE}/buildings.json"))["buildings"]
b = max(B, key=lambda x: x["height"])
poly = np.array(b["poly"])
c = poly.mean(0)
H = b["height"]
zg = float(b["base_z"])
print("tallest", b["id"], "center", np.round(c, 1), "H", H, "base", zg)

sc.frequency = 3.2e9
arr = srt.PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
                      pattern="iso", polarization="V")
sc.tx_array = arr
sc.rx_array = arr
sc.add(srt.Transmitter("tx_high", position=[float(c[0]), float(c[1] - 45), float(zg + H + 20)]))
sc.add(srt.Transmitter("tx_low", position=[float(c[0] + 40), float(c[1] - 30), float(zg + 12)]))
sc.add(srt.Receiver("rx_front", position=[float(c[0] + 8), float(c[1] - 18), float(zg + 1.5)]))
sc.add(srt.Receiver("rx_back", position=[float(c[0] - 5), float(c[1] + 30), float(zg + 1.5)]))

for diff in (False, True):
    t0 = time.time()
    p = srt.PathSolver(deterministic=True)(
        sc, max_depth=3, specular_reflection=True, diffraction=diff, edge_diffraction=False,
        refraction=False, los=True, seed=42, samples_per_src=200000, max_num_paths_per_src=200000)
    a = p.a
    ar = np.array(a[0]).reshape(2, 2, -1)
    ai = np.array(a[1]).reshape(2, 2, -1)
    pw = np.abs(ar + 1j * ai) ** 2
    valid = np.array(p.valid).reshape(2, 2, -1)
    inter = np.array(p.interactions).reshape(3, 2, 2, -1)
    print(f"diffraction={diff} {time.time()-t0:.1f}s")
    for i, rxn in enumerate(("rx_front", "rx_back")):
        for j, txn in enumerate(("tx_high", "tx_low")):
            m = valid[i, j] & (pw[i, j] > 0)
            tot = float(pw[i, j][m].sum())
            kinds = inter[:, i, j, :][:, m]
            nd = int((kinds == 3).any(0).sum())
            nr = int((kinds == 2).any(0).sum())
            print(f"   {rxn}<-{txn}: paths={int(m.sum())} reflection_paths={nr} diffraction_paths={nd} "
                  f"PL={-10*np.log10(tot) if tot > 0 else float('nan'):.1f} dB")
print("RAY_TEST_DONE")
