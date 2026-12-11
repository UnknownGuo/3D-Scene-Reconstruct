import time

import numpy as np
import sionna.rt as srt
from sionna.rt import PlanarArray, Transmitter, Receiver

ROOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/proc_city2"
t0 = time.time()
sc = srt.load_scene(f"{ROOT}/city_scene.xml")
print("load_scene", round(time.time() - t0, 2), "s")
print("objects", len(sc.objects))
for nm, ob in sc.objects.items():
    rm = getattr(ob, "radio_material", None)
    print(f"  {nm:28s} radio {rm.name if rm else '-'}")
print("bbox", np.round(sc.mi_scene.bbox().min, 1), np.round(sc.mi_scene.bbox().max, 1))

arr = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
                  pattern="iso", polarization="V")
sc.tx_array = arr
sc.rx_array = arr

freq = float(np.load(f"{ROOT}/freq.npy")) if False else 3.2e9
sc.frequency = freq

tx = Transmitter("tx", position=[262.0, -30.0, -40.0])
sc.add(tx)
rxs = {
    "los_1": [300.0, 40.0, -110.0],
    "los_2": [200.0, -150.0, -110.0],
    "nlos_1": [180.0, 120.0, -110.0],
    "low_1": [340.0, -200.0, -80.0],
}
for nm, p in rxs.items():
    sc.add(Receiver(nm, position=p))

for diff in (False, True):
    t1 = time.time()
    paths = srt.PathSolver()(sc, max_depth=3, specular_reflection=True,
                             diffuse_reflection=False, refraction=False,
                             diffraction=diff, edge_diffraction=diff, los=True,
                             seed=41)
    dt = time.time() - t1
    a = paths.a
    ar = np.array(a[0]).squeeze() if isinstance(a, tuple) else np.array(a).squeeze()
    aa = np.abs(ar)
    tau = np.array(paths.tau).squeeze()
    valid = np.array(paths.valid).squeeze()
    for i, nm in enumerate(rxs):
        v = aa[i] if aa.ndim else aa
        v = np.atleast_1d(v)
        pw = float((v ** 2).sum())
        pl = -10 * np.log10(max(pw, 1e-30))
        nz = int((v > 0).sum())
        print(f"diffraction={diff} {nm:8s} valid={int(np.atleast_1d(valid)[i].sum()) if np.atleast_1d(valid).ndim else '-'} "
              f"nonzero={nz} power={pw:.3e} PL={pl:.2f} dB")
    print(f"  ({dt:.1f}s)")
print("RAYTEST_OK")
