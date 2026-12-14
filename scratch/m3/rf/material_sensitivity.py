#!/usr/bin/env python3
"""CPU-only three-band sensitivity on frozen M2 L1 geometry.
Runs material-layer ablations; report explicitly calls out proxy limitations.
"""
import json, os, time
import numpy as np
import mitsuba as mi
mi.set_variant("llvm_ad_mono_polarized")
import sionna.rt as srt

XML=os.environ.get("SCENE_XML", "/home/guo/data2/colmap_dense/m2/sionna_aug/A_L1_scene.xml")
OUT=os.environ.get("RF_OUT", "/home/guo/data2/colmap_dense/m3_20261215/rf")
FREQS=[1.35e9,3.2e9,4.9e9]
THICKNESS={"itu_concrete":.35,"itu_medium_dry_ground":.10,"itu_very_dry_ground":.10,"itu_wood":.20,"itu_metal":.02,"unknown_wall_or_high":.35,"unknown_low_flat":.10,"water_placeholder":.01}
LINKS={"Tx":[184.86,-78.13,-72.35],"Rx_los":[155.31,66.78,-67.58],"Rx_nlos":[152.3128850664499,81.47752707346005,-107.08]}
# Ablations are honest material proxies: M2 merges all vehicle faces into metal;
# wood is the available vegetation proxy. Never claim isolated cars/trees.
SCENARIOS={"baseline":[],"remove_wood_proxy":["itu_wood"],"remove_metal_proxy":["itu_metal"],"remove_unknown_conservative_proxy":["unknown_wall_or_high","unknown_low_flat"]}

def run():
 os.makedirs(OUT,exist_ok=True); report={"scene":XML,"coordinates":"frozen M2 synthetic L1 links; not measurement-co-located","frequencies_GHz":[f/1e9 for f in FREQS],"scenarios":{},"caveats":["M2 material submeshes aggregate semantic classes; metal removal also removes metal roofs, not only vehicles.","wood submesh is a vegetation proxy, not independently classified trees.","Unknown ablation removes exported proxy surfaces; it does not reconstruct hidden geometry." ]}
 arr=srt.PlanarArray(num_rows=1,num_cols=1,vertical_spacing=.5,horizontal_spacing=.5,pattern="iso",polarization="V")
 solver=srt.PathSolver(deterministic=True)
 for scen,drop in SCENARIOS.items():
  rows=[]
  for f in FREQS:
   sc=srt.load_scene(XML); sc.tx_array=arr; sc.rx_array=arr; sc.frequency=f
   unset=[]
   for n,d in THICKNESS.items():
    rm=sc.radio_materials.get(n)
    if rm is None: unset.append(n); continue
    rm.thickness=float(d)
    if abs(float(np.asarray(rm.thickness).item())-d)>1e-8: raise RuntimeError(f"thickness readback mismatch {n}")
   for obj in list(sc.objects.values()):
    if obj.radio_material and obj.radio_material.name in drop: sc.remove(obj.name)
   sc.add(srt.Transmitter("Tx",position=LINKS["Tx"]))
   for rname in ("Rx_los","Rx_nlos"):
    sc.add(srt.Receiver(rname,position=LINKS[rname]))
   paths=solver(sc,max_depth=3,specular_reflection=True,diffuse_reflection=False,refraction=False,diffraction=True,edge_diffraction=False,los=True,seed=42,samples_per_src=200000,max_num_paths_per_src=200000)
   # per-Rx power from paths receiver dimension
   re=np.asarray(paths.a[0]); im=np.asarray(paths.a[1]); rec=[]
   for i,rname in enumerate(("Rx_los","Rx_nlos")):
    amp=re[i]+1j*im[i]
    pw=float(np.sum(np.abs(amp)**2)); rec.append({"rx":rname,"paths_array_shape":list(re.shape),"power_W":pw,"pl_dB":float(-10*np.log10(pw)) if pw>0 else None})
   rows.append({"freq_GHz":f/1e9,"receivers":rec,"thickness_readback":{n:float(np.asarray(sc.radio_materials[n].thickness).item()) for n in THICKNESS if n in sc.radio_materials},"missing_materials":unset})
   del sc
  report["scenarios"][scen]={"removed_materials":drop,"rows":rows}
 with open(os.path.join(OUT,"rf_sensitivity.json"),"w") as f: json.dump(report,f,indent=2)
 print(json.dumps(report,indent=2))
if __name__=="__main__":run()
