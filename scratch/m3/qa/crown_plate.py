"""Plot the fixed core and a measured canopy section through the survey receivers."""

import argparse
from pathlib import Path

import numpy as np
from scratch.m3.refine.terrain_grid import xy_of
from scratch.m3.refine.geometry import grid_data
from scratch.m3.rf.solve import load_json
from scratch.m3.train_workspace import digest


def draw(root, coverage, out, title, font):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Rectangle
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D

    col = load_json(root / "columns/columns.json")
    tr = load_json(root / "trees/catalog.json")
    sup = load_json(root / "support.json")
    patch = load_json(root / "patch/vote.json")
    terrain = load_json(root / "terrain/survey.json")
    for name, sha in [
        ("columns/columns.json", tr["columns"]),
        ("patch/vote.json", col["patch"]),
        ("columns/columns.npz", col["sha256"]),
        ("terrain/survey.npz", terrain["sha256"]),
        ("patch/vote.npz", patch["sha256"]),
        ("trees/units.npz", tr["outputs"]["units.npz"]),
    ]:
        if digest(root / name) != sha:
            raise ValueError("wrong data for plate " + name)
    if (
        sup["inputs"]["mesh_manifest.json"] != col["binding"]["manifest"]
        or digest(coverage / "coverage_masks.npz") != terrain["coverage"]
    ):
        raise ValueError("map binding mismatch")
    g = col["grid"]
    step = g["step"]
    dom, ms = grid_data(coverage)
    iy, ix = np.where(ms["C"])
    x0 = dom["x0"] + ix.min() * dom["step"]
    x1 = dom["x0"] + (ix.max() + 1) * dom["step"]
    y0 = dom["y0"] + iy.min() * dom["step"]
    y1 = dom["y0"] + (iy.max() + 1) * dom["step"]
    with np.load(root / "columns/columns.npz") as f:
        z = dict(f)
    with np.load(root / "trees/units.npz") as f:
        core = f["in_core"]
    with np.load(root / "terrain/survey.npz") as f:
        face = f["face"]
        dtm = f["terrain"]
    with np.load(root / "patch/vote.npz") as f:
        labels = f["label_id"]
    rx = {q["band"]: q["rx"] for q in sup["links"]}
    anchor = rx[1.35][0]
    span = 1.0
    ymin = min(v[1] for v in rx.values()) - 16
    ymax = max(v[1] for v in rx.values()) + 16
    font_manager.fontManager.addfont(font)
    plt.rcParams.update(
        {
            "font.family": [
                "DejaVu Sans",
                font_manager.FontProperties(fname=font).get_name(),
            ],
            "axes.unicode_minus": False,
            "font.size": 10,
            "text.color": "#162f3b",
            "axes.labelcolor": "#455b67",
            "xtick.color": "#425f6e",
            "ytick.color": "#425f6e",
            "axes.titleweight": "normal",
        }
    )
    fig = plt.figure(figsize=(14.8, 8.6), dpi=130, facecolor="#f8faf9")
    fig.text(0.05, 0.935, title + "    /    树冠的范围与厚度", fontsize=19)
    fig.text(
        0.05,
        0.889,
        "半米网格只记录可见冠层。上下两面均有木本证据，才计算这一格的垂直厚度。",
        fontsize=11,
        color="#496573",
    )
    position = [0.044, 0.145, 0.29, 0.686]
    ax = fig.add_axes(position)
    palette = np.array(
        [
            [217, 219, 216],
            [174, 184, 189],
            [241, 238, 229],
            [214, 231, 213],
            [237, 241, 224],
            [235, 229, 217],
            [187, 218, 232],
            [192, 193, 188],
            [255, 255, 255],
        ],
        np.uint8,
    )
    backdrop = palette[np.where(face >= 0, labels[face.clip(min=0)], 8)]
    cmap = LinearSegmentedColormap.from_list(
        "trees", ["#c2cf64", "#62b55d", "#228965", "#075a56", "#12314b"]
    )
    norm = Normalize(2, 13, clip=True)
    color = (255 * cmap(norm(z["height"]))[:, :3]).astype(np.uint8)
    backdrop.reshape(-1, 3)[z["flat"][np.isfinite(z["height"])]] = color[
        np.isfinite(z["height"])
    ]
    ext = (g["x0"], g["x0"] + g["nx"] * step, g["y0"], g["y0"] + g["ny"] * step)
    ax.imshow(backdrop, origin="lower", extent=ext, interpolation="nearest")
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel="局部 X（m）", ylabel="局部 Y（m）")
    ax.set_title("A 区原始实线框", loc="left", fontsize=12, pad=11)
    ax.add_patch(
        Rectangle(
            (anchor - span, ymin),
            2 * span,
            ymax - ymin,
            ec="#ce5326",
            lw=1.9,
            fill=False,
        )
    )
    ax.scatter(
        [v[0] for v in rx.values()],
        [v[1] for v in rx.values()],
        s=24,
        color="#c23f21",
        edgecolors="white",
        lw=0.75,
    )
    for spine in ax.spines.values():
        spine.set_color("#ee8a39")
        spine.set_linewidth(1.7)
    ca = fig.add_axes([0.081, 0.041, 0.202, 0.012])
    fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap, norm=norm),
        cax=ca,
        orientation="horizontal",
        ticks=[2, 5, 8, 11, 13],
    )
    ca.tick_params(labelsize=8, pad=2)
    ca.set_title("冠顶离地高度（m）", fontsize=9, pad=4)
    ca.spines["outline"].set_visible(False)
    mask = core & np.isfinite(z["thickness"])
    vals = (
        ("框内树冠投影", f"{core.sum() * step**2:,.1f} m²"),
        ("上下沿均有木本证据", f"{mask.sum() * step**2:,.1f} m²"),
        (
            "可测位置的厚度中位数",
            f"{np.median(z['thickness'][mask]):.2f} m" if mask.any() else "未测得",
        ),
    )
    for i, (tag, val) in enumerate(vals):
        left = 0.38 + 0.199 * i
        fig.text(left, 0.806, tag, fontsize=10, color="#536d75")
        fig.text(left, 0.745, val, fontsize=18, color="#006a62")
    b = fig.add_axes([0.38, 0.329, 0.574, 0.30], facecolor="white")
    points = xy_of(z["flat"], g)
    x, y = points.T
    sel = (abs(x - anchor) < span) & (y >= ymin) & (y <= ymax)
    if not sel.any() or not np.isfinite(dtm[:, int((anchor - g["x0"]) / step)]).any():
        raise ValueError("no support around receiver")
    b.grid(axis="y", color="#e5e9eb", lw=0.65)
    b.set_axisbelow(True)
    b.spines[["top", "right", "left"]].set_visible(False)
    b.spines["bottom"].set_color("#aabcbf")
    j = int((anchor - g["x0"]) / step)
    yy = g["y0"] + (np.arange(g["ny"]) + 0.5) * step
    floor = np.where((yy >= ymin) & (yy <= ymax), dtm[:, j], np.nan)
    base = np.nanmedian(floor)
    b.plot(yy, floor, color="#5c4732", lw=1.4)
    for kind, colr in [([3], "#b29cbf"), ([1, 2], "#087b68")]:
        k = sel & np.isin(z["status"], kind)
        b.vlines(y[k], z["z"][k, 1], z["z"][k, 0], colors=colr, alpha=0.72, lw=1.7)
    b.scatter(y[sel], z["z"][sel, 0], s=9, color="#1f495b", lw=0, zorder=5)
    for i, k in enumerate([1.35, 4.9]):
        point = rx[k]
        if abs(point[0] - anchor) > span:
            continue
        b.scatter(
            point[1],
            point[2],
            s=37,
            color="#ce4525",
            edgecolors="white",
            lw=0.7,
            zorder=6,
        )
        b.annotate(
            str(k) + " GHz",
            xy=(point[1], point[2]),
            xytext=((-50 if i == 0 else 18), 16),
            textcoords="offset points",
            color="#9a2c19",
            fontsize=9,
            bbox=dict(fc="white", ec="none", alpha=0.87, pad=1.5),
            arrowprops=dict(arrowstyle="-", color="#a03522"),
        )
    b.set(
        xlim=(ymin, ymax),
        ylim=(base - 2.5, max(base + 14, np.max(z["z"][sel, 0]) + 1.5)),
        ylabel="局部 Z（m）",
        xlabel="局部 Y（m）",
    )
    b.set_title(
        f"接收点附近的南北剖面    X = {anchor:.1f} ± {span:.0f} m",
        loc="left",
        fontsize=12,
        pad=13,
    )
    b.legend(
        handles=[
            Line2D([0], [0], marker="o", ls="", color="#1f495b", label="冠顶"),
            Line2D([0], [0], lw=3, color="#087b68", label="上下沿均有木本证据"),
            Line2D([0], [0], lw=3, color="#b29cbf", label="下沿类别未定"),
            Line2D([0], [0], lw=2, color="#5c4732", label="估计地面"),
        ],
        loc="lower left",
        bbox_to_anchor=(-0.026, -0.455),
        frameon=False,
        ncol=4,
        fontsize=9.5,
        columnspacing=1.7,
    )
    fig.text(
        0.38,
        0.122,
        "只有深色点的位置，冠底尚未确定。紫线表示到下一层网格的间距，未计入厚度。",
        fontsize=10,
    )
    fig.text(
        0.38,
        0.075,
        "图中红点为接收机，3.2 GHz 接收机在剖面之外。树冠几何厚度和仿真材料的薄板厚度分开保存。",
        fontsize=9.3,
        color="#496573",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "coverage", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--title", required=True)
    p.add_argument("--font", required=True)
    draw(**vars(p.parse_args()))
