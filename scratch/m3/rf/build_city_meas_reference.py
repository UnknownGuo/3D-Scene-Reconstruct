#!/usr/bin/env python3
"""Build long-form time/frequency keyed city RT-vs-measurement reference.
No image access. Never converts geometry LoS delay into an observation.
"""
import csv, glob, os
import numpy as np
BASE="/home/guo/data3/mea_0910_data/丽水"
SIM=os.path.join(BASE,"4_Sionna仿真/农村RT与实测/rt_vs_meas_rural_20261021/meas")
TAB="/home/guo/data3/mea_0910_data/results/uav_a2g_ml_lishui/table_1s.csv"
OUT="/home/guo/data2/colmap_dense/m3_20261215/rf/city_meas_reference_long.csv"
ORIGIN=(687571.32781253126,3510032.5405984805,132.20400000104019)
METRICS=[("pl_meas","dB_raw_level_uncertain"),("ds_ns","ns"),("mean_delay_ns","ns"),("k_pdp_db","dB"),("n_mpc","count")]
def main():
 with open(TAB,newline="") as f: source=list(csv.DictReader(f))
 source=[r for r in source if r["stem"].startswith("city_")]
 by={(r["stem"],int(r["second"])):r for r in source}
 out=[]
 for p in sorted(glob.glob(os.path.join(SIM,"sim_inputs_city_*.npz"))):
  z=np.load(p,allow_pickle=False); stem=str(z["stem"].item()); f=float(z["freq_hz"])/1e9
  tx=z["tx"]; rx=z["rx"]; seconds=z["second"].astype(int)
  # Flight-relative PL removes the unknown additive level correction. Raw absolute PL remains flagged.
  rows=[by.get((stem,int(sec))) for sec in seconds]
  rel_pool=[float(r["pl_meas"]) for r in rows if r is not None and bool(r["valid_sec"]=="True") and not bool(r["clipped"]=="True") and np.isfinite(float(r["pl_meas"])) ]
  med=float(np.median(rel_pool)) if rel_pool else float("nan")
  for i,sec in enumerate(seconds):
   r=by.get((stem,int(sec)))
   pos=tx[i]; status="levelfix_relative_only"
   if r is None: status += ";measurement_row_missing"
   else:
    if not bool(r["valid_sec"]=="True"): status += ";quality_invalid"
    if bool(r["clipped"]=="True"): status += ";clipped"
    if not np.isfinite(float(r["pl_meas"])) : status += ";measurement_missing"
   vals={"pl_meas":float(r["pl_meas"])-med if r is not None and np.isfinite(float(r["pl_meas"]))  and np.isfinite(med) else np.nan,
         "ds_ns":float(r["ds_ns"]) if r is not None else np.nan,
         "mean_delay_ns":float(r["mean_delay_ns"]) if r is not None else np.nan,
         "k_pdp_db":float(r["k_pdp_db"]) if r is not None else np.nan,
         "n_mpc":float(r["n_mpc"]) if r is not None else np.nan}
   for metric,unit in METRICS:
    # PL is median-centred; no absolute level claim. Delays are measured PDP-derived outputs.
    val=vals[metric]
    st=status
    if metric=="pl_meas": st += ";median_centered_within_flight"
    if not np.isfinite(val): st += ";missing"
    out.append(dict(second=int(sec),time_basis="relative_second_from_window_start",freq_GHz=f,stem=stem,
      tx_x_m=float(pos[0]),tx_y_m=float(pos[1]),tx_z_m=float(pos[2]),rx_x_m=float(rx[0]),rx_y_m=float(rx[1]),rx_z_m=float(rx[2]),
      tx_minus_rx_z_m=float(pos[2]-rx[2]),metric=metric,observed_value=(val if np.isfinite(val) else ""),unit=unit,status=st,
      n_frames=(int(r["n_frames"]) if r is not None else ""),
      geom_los_delay_ns="", geom_los_delay_status="not_an_observation"))
 os.makedirs(os.path.dirname(OUT),exist_ok=True)
 with open(OUT,"w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 print("wrote",OUT,"rows",len(out),"origin_utm_z",ORIGIN)
if __name__=="__main__":main()
