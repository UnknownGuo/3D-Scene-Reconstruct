import csv
import json
import os

BASE = "/home/guo/data/南航读博/19.code/3D-Scene-Construct/reports/pilot_miniA_3d/ablation_roofgate/gate4/rt_check"
PTS = json.load(open(f"{BASE}/points.json"))["points"]


def load(sub):
    rows = list(csv.DictReader(open(f"{BASE}/{sub}/rt_results.csv")))
    return rows


def fnum(s, fmt="{:.2f}"):
    return "—" if s == "" else fmt.format(float(s))


def table_default(rows, title):
    out = [f"**{title}**", "", "| Tx | Rx | 组 | n | PL dB | τ_rms ns | unknown 能量占比 |", "|---|---|---|---:|---:|---:|---:|"]
    order = ["Rx_LoS_1", "Rx_LoS_2", "Rx_LoS_3", "Rx_NLoS_1", "Rx_NLoS_2", "Rx_NLoS_3", "Rx_low_15", "Rx_low_30"]
    for freq in sorted({r["freq_GHz"] for r in rows}, key=float):
        out.append(f"| **{freq} GHz** | | | | | | |")
        for rx in order:
            for r in rows:
                if r["variant"] == "default" and r["freq_GHz"] == freq and r["rx"] == rx:
                    out.append(f"| {r['tx']} | {rx} | {r['group']} | {r['n_paths']} | "
                               f"{fnum(r['pl_dB'])} | {fnum(r['tau_rms_ns'], '{:.1f}')} | "
                               f"{fnum(r['unknown_share_pct'], '{:.2f}%')} |")
    return "\n".join(out)


def table_delta(summ, title):
    out = [f"**{title}**", "",
           "| 组 | 频点 | 组数 | ΔPL 均值 (dB) | ΔPL 范围 | Δτ 均值 (ns) | Δτ 范围 (ns) |",
           "|---|---|---:|---:|---|---:|---|"]
    for var in ("all_very_dry", "all_absorber"):
        out.append(f"| **{var}** | | | | | | |")
        for freq in ("1.35", "3.2", "4.9"):
            for g in ("LoS", "NLoS", "low"):
                s = summ[f"{var}|{freq}|{g}"]
                dpl, dt = s["dPL"], s["dtau"]
                if not dpl:
                    out.append(f"| {g} | {freq} GHz | 0 | — | — | — | — |")
                    continue
                out.append(f"| {g} | {freq} GHz | {dpl['n']} | {dpl['mean']:+.2f} | "
                           f"{dpl['min']:+.2f} … {dpl['max']:+.2f} | {dt['mean']:+.1f} | "
                           f"{dt['min']:+.1f} … {dt['max']:+.1f} |")
    return "\n".join(out)


def main():
    spec_rows = load("spec")
    spec_summ = json.load(open(f"{BASE}/spec/rt_summary.json"))["summary"]
    dif_rows = load("diffuse_S0.5")
    dif_summ = json.load(open(f"{BASE}/diffuse_S0.5/rt_summary.json"))["summary"]

    parts = []
    parts.append("# mini-A · Sionna 2.2.0 最小 RT 验证 + unknown 材质敏感性\n")
    parts.append("## 0. 布点\n")
    parts.append("| 点 | x | y | z | 相对地形 | 离面最小距离 | 离楼 |")
    parts.append("|---|---:|---:|---:|---:|---:|---:|")
    for p in PTS:
        parts.append(f"| {p['name']} | {p['x']:.2f} | {p['y']:.2f} | {p['z']:.2f} | "
                     f"{p['z_rel_terrain']:+.1f} m | {p['clearance_m']:.2f} m | {p['dist_to_building_m']:.1f} m |")
    parts.append("\n布点图：`layout.png`（左俯视/右斜视）。\n")
    parts.append("## 1. 主实验（按需求：镜面反射 + 绕射，max_depth=3）\n")
    parts.append(table_default(spec_rows, "1.1 default 材质下 16 条链路"))
    parts.append("\n" + table_delta(spec_summ, "1.2 all_very_dry / all_absorber 相对 default"))
    parts.append("""
**读数要点（spec）**

- LoS 6 条全部有效：1.35 GHz 下 PL 59.4–62.9 dB（Tx_mid）/ 71.0–71.3 dB（Tx_high），
  3.2 GHz 各 +7.5 dB，4.9 GHz 再 +3.6 dB——与 20log(f) 一致，说明链路预算没算错。
- τ_rms：Tx_mid 6–18 ns（有地面/立面多次反射），Tx_high 0.2–4.6 ns（近乎只有直射）。
- **unknown 能量占比几乎全为 0.00%**：镜面反射点落在 unknown 面上的概率极低，
  LoS/NLoS 的 ΔPL 都在 ±0.01 dB 内。唯一例外是 Tx_mid→Rx_low_15 的**单条路径**（unknown 占比 100%）：
  换 very_dry 后该路径强了 9.7–10.8 dB，换 absorber 直接把它抹掉（该链路变成 0 条路径）。
  这说明镜面模式下 unknown 的影响是"全有或全无"，不是连续可调的几 dB。
- **北侧 4 条链路无任何路径**（Rx_NLoS_1/2、Rx_low_15/30 的大部分）：这批点被楼体完全遮挡，
  镜面反射没有可用的反射面；屋顶是薄壳自由边，不构成 wedge，UTD 绕射不产生路径
  （`edge_diffraction=True` 也试过，仍为 0）。这是"面片网格 + 只开镜面"的固有限制，不是布点错误。
""")
    parts.append("## 2. 补充实验（开漫散射 S=0.5，其余参数不变）\n")
    parts.append("> 目的：镜面模式下 unknown 面几乎不参与，无法回答「unknown 当什么材质差几 dB」；"
                 "给所有材质加散射系数后才能让阴影区有能量、让 unknown 真正进入链路。\n")
    parts.append(table_default(dif_rows, "2.1 default 材质下 16 条链路（S=0.5）"))
    parts.append("\n" + table_delta(dif_summ, "2.2 all_very_dry / all_absorber 相对 default（S=0.5）"))
    parts.append("""
**读数要点（diffuse S=0.5）**

- 16 条链路全部有路径，阴影区 PL 109–139 dB，比 LoS 差 40–70 dB，符合"楼后深阴影"。
- LoS 的 unknown 能量占比 0.02–4.6%，ΔPL 仍 < 0.05 dB：直射主导，unknown 换成 absorber 也压不下去。
- 影响集中在阴影区：
  - NLoS：ΔPL −1.70 … +2.33 dB，Δτ −25.5 … +7.2 ns；
  - 低空 +15/+30 m：ΔPL −0.97 … +0.89 dB，Δτ −1.5 … +0.4 ns。
- 方向不稳定（very_dry 有正有负）且这些链路只有 3–131 条路径，**只能当量级参考，不能当定论**。
""")
    parts.append("""## 3. 结论

1. **镜面 RT（需求口径）下，unknown 材质对几乎所有链路无影响**：LoS/NLoS 的 ΔPL ≤ 0.01 dB、Δτ ≤ 0.9 ns。
   unknown 面占 17.7% 面积，但没转化成"命中率"——镜面反射点必须正好落在这些面片上。
   个别完全依赖 unknown 的孤立路径（Tx_mid→Rx_low_15，n=1）会突变 9.7–10.8 dB 甚至消失，
   属于"全有或全无"，不能当统计规律。
2. **只有在阴影区、且开启散射时，unknown 材质才显出量级**：NLoS 最大 ±2.3 dB、τ 最大 ±25 ns，
   低空 ±0.9 dB。也就是说"unknown 归混凝土还是归干地面"这件事，对 LoS 覆盖无感，对楼后覆盖有感。
3. **本场景的 NLoS 主要靠散射而非绕射**：薄壳网格没有 wedge，`diffraction=True` 实际不产生路径。
   若后续要按 3GPP/UTD 口径评估绕射，需要给楼体做封闭体（或专门的 wedge 提取），
   否则 Gate 4 的 NLoS 结论会系统性偏悲观。
4. **C2D + unknown 几何分流依然值得保留**：不是为了这 0.01 dB，而是为了进 Sionna 后能一键切换、
   把"unknown 材质假设"的不确定性显式量化出来（本轮已完成）。

## 4. 限制

- 收发天线为 1×1 各向同性、V 极化，未做方向图/阵列增益；PL 是窄带单频、无带宽平均。
- 散射系数统一取 0.5（非实测），只用于"材质相对比较"，绝对值不可外推。
- 阴影区路径数少（3–131 条），统计不稳定；n=3 的链路（Tx_high→Rx_NLoS_1）不应单独引用。
- Sionna 2.2.0 的 `AbsorberRadioMaterial` 没有 `frequency_update()`，不能在加入 absorber 后改
  `scene.frequency`；本轮改为每个 (variant, freq) 重新加载场景规避。

## 5. 产物

- `spec/rt_results.csv`、`spec/rt_delta_vs_default.csv`、`spec/rt_summary.json`
- `diffuse_S0.5/`：同上三件
- `points.json` / `points.csv` / `layout.png`
- 脚本：`scripts/place_txrx.py`、`scripts/rt_run2.py`（本轮新增，未改 `pipeline/`）
""")
    txt = "\n".join(parts)
    open(f"{BASE}/报告_RT验证与unknown敏感性.md", "w").write(txt)
    print(txt[:1500])
    print("\n...\nwrote", f"{BASE}/报告_RT验证与unknown敏感性.md", len(txt), "chars")


if __name__ == "__main__":
    main()
