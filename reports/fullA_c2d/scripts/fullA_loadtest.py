import json
import os
import time

import numpy as np

SC = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/fullA_gate4/fullA_C2D_scene.xml"
import sionna.rt as srt

t0 = time.time()
sc = srt.load_scene(SC)
dt = time.time() - t0
print(f"load_scene OK in {dt:.1f}s")
print("objects:", len(sc.objects))
for n, o in sc.objects.items():
    print(f"  {n:26s} material={o.radio_material.name}")
print("radio materials:")
for n, m in sc.radio_materials.items():
    print(f"  {n:30s} {type(m).__name__:22s} itu={getattr(m,'itu_type',None)} "
          f"eps={getattr(m,'relative_permittivity',None)} sigma={getattr(m,'conductivity',None)}")
bb = sc.mi_scene.bbox()
print("bbox min", np.array(bb.min), "max", np.array(bb.max))
rss = 0
with open("/proc/self/status") as f:
    rss = [l for l in f if l.startswith("VmRSS")][0].split()[1]
print("rss MB", int(rss) // 1024)
sc.frequency = 3.2e9
arr = srt.PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
                      pattern="iso", polarization="V")
sc.tx_array = arr
sc.rx_array = arr
sc.add(srt.Transmitter("tx", position=[210.0, -4.0, -45.31]))
sc.add(srt.Receiver("rx", position=[195.0, -6.5, -108.73]))
t0 = time.time()
p = srt.PathSolver(deterministic=True)(sc, max_depth=2, specular_reflection=True,
                                       diffraction=True, edge_diffraction=False,
                                       refraction=False, los=True, seed=42,
                                       samples_per_src=50000, max_num_paths_per_src=50000)
a = p.a
ar = np.array(a[0]).reshape(-1); ai = np.array(a[1]).reshape(-1)
pw = np.abs(ar + 1j * ai) ** 2
print(f"solve 1 link OK in {time.time()-t0:.1f}s paths={int((pw>0).sum())} "
      f"PL={-10*np.log10(float(pw[pw>0].sum())):.2f} dB")
print("LOAD_TEST_PASS")
