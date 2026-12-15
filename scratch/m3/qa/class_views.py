"""Flat orthographic views from first hits; no implicit completion or ID colouring."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scratch.m3.qa import instance_scene as io
from scratch.m3.refine import geometry
from scratch.m3.rf.solve import publish, load_json
from scratch.m4.holdout import cast


def orthographic(scene, frame):
    key, x, y, z, w, h, az, el, width = frame
    right, up, direction = io.basis(az, el)
    height = round(h * width / w)
    origin = np.array([x, y, z]) + direction * 1200
    hit = np.empty((height, width), "i4")
    cols = (np.arange(width) + 0.5 - width / 2) * (w / width)
    for i in range(0, height, 144):
        end = min(height, i + 144)
        rows = (height / 2 - np.arange(i, end) - 0.5) * (w / width)
        rays = np.empty((end - i, width, 6), "f")
        rays[:, :, :3] = origin + cols[:, None] * right + rows[:, None, None] * up
        rays[:, :, 3:] = -direction
        hit[i:end] = cast(scene, rays.reshape(-1, 6))[0].reshape(end - i, width)
    return hit


def colorize(labels, hit, opt):
    if (
        hit.dtype.kind != "i"
        or hit.min() < -1
        or hit.max() >= len(labels)
        or labels.dtype != np.uint8
        or labels.max() > 7
    ):
        raise ValueError("invalid first hits or labels")
    lut = np.array(
        [list(bytes.fromhex(c)) for c in opt["semantic"] + [opt["empty"]]], "u1"
    )
    code = np.where(hit < 0, 8, labels[hit])
    counts = np.bincount(code.ravel(), minlength=9)
    return lut[code], counts


def plate(im, counts, title, path, fonts, opt):
    w, h = im.size

    def font(size, bold=False):
        return ImageFont.truetype(
            str(fonts / ("NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc")),
            round(size * w / 1920),
            index=2,
        )

    pad = round(w * 0.027)
    dy = round(0.09 * w)
    canvas = Image.new("RGB", (w + 2 * pad, h + 2 * dy), "#F4F6F9")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, dy * 0.46), title, fill="#142135", font=font(52, True), anchor="lm")
    draw.text(
        (pad + w, dy * 0.49),
        "COLMAP   /   7 类粗分割",
        fill="#526479",
        font=font(31),
        anchor="rm",
    )
    canvas.paste(im, (pad, dy))
    draw.rectangle((pad - 1, dy - 1, pad + w, dy + h), outline="#CED5DE")
    ix = [1, 2, 3, 4, 5, 6, 7, 0, 8]
    names = [
        "建筑",
        "硬化地面",
        "树木灌丛",
        "草地",
        "裸土",
        "水面",
        "车辆",
        "未判定",
        "无网格",
    ]
    for n, (i, name) in enumerate(zip(ix, names, strict=True)):
        x = pad + round(n * w / 9)
        y = h + dy + round(dy * 0.31)
        unit = round(0.015 * w)
        draw.rectangle(
            (x, y - unit // 2, x + unit, y + unit // 2),
            fill="#" + (opt["semantic"] + [opt["empty"]])[i],
            outline="#AAB3BF" if i == 8 else None,
            width=2,
        )
        draw.text(
            (x + unit * 1.35, y - 2), name, fill="#142135", font=font(31), anchor="lm"
        )
    bottom = (
        "图中像素占比    "
        + f"已分类  {counts[1:8].sum() / counts.sum():.1%}     未判定  {counts[0] / counts.sum():.1%}     无网格  {counts[8] / counts.sum():.1%}"
    )
    draw.text((pad, h + dy * 1.71), bottom, font=font(28), fill="#526479", anchor="lm")
    draw.text(
        (pad + w, h + dy * 1.71),
        "按可见表面着色，含推断面",
        font=font(28),
        fill="#526479",
        anchor="rm",
    )
    canvas.save(path, compress_level=4)


def run(root, region, out, fonts):
    opt = io.options()
    v, f, q, source = io.load_product(root)
    draft = (
        load_json(root / "product/manifest.json").get("phase") == "layout_draft_only"
    )
    if draft != (region == "A_draft"):
        raise ValueError("draft scope mismatch")
    scene = geometry.scene(np.array(v, dtype="f", order="C", copy=True), f)
    title = {
        "A_draft": "全 A 区    早期粗模预览",
        "L1": "L1   街区样区",
        "L2": "L2   住宅区样区",
    }[region]
    out.mkdir(parents=True, exist_ok=False)
    views = []
    for frame in opt["frames"][region]:
        key = frame[0]
        hit = orthographic(scene, frame)
        rgb, n = colorize(q["label_id"], hit, opt)
        im = Image.fromarray(rgb)
        file = out / (key + ".png")
        im.save(file, compress_level=4)
        if not np.array_equal(np.asarray(Image.open(file)), rgb):
            raise ValueError("PNG changed colours")
        label = out / (key + "_legend.png")
        plate(
            im,
            n,
            title + ("   /   顶视" if frame[7] == 90 else "   /   斜视"),
            label,
            fonts,
            opt,
        )
        views.append(
            dict(
                frame=frame, counts=n.tolist(), image=io.sha(file), legend=io.sha(label)
            )
        )
        print(key, n.tolist())
    publish(
        out / "render.json",
        dict(
            source=source,
            region=region,
            views=views,
            colors=opt["semantic"] + [opt["empty"]],
            classes=opt["class_names"] + ["no_mesh"],
            code=io.sha(Path(__file__)),
            reader=io.sha(Path(io.__file__)),
            note="Counts refer to visible pixels in this view, not full-region ground coverage or accuracy.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("region", choices=["A_draft", "L1", "L2"])
    p.add_argument("out", type=Path)
    p.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/opentype/noto"))
    run(**vars(p.parse_args()))
