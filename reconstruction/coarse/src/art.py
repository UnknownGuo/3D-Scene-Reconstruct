"""Geometric evidence plates, north-up when orthographic."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import Scene, base

INK = "#163342"
SOFT = "#476270"
FILL = "#f6f8f8"
GREEN = "#00685b"
ORANGE = "#dd7325"


@lru_cache(None)
def font(n):
    return ImageFont.truetype(
        os.environ.get("SCENE_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        n,
        index=2,
    )


def text(im, x, y, msg, size=26, fg=INK, anchor="lm"):
    ImageDraw.Draw(im).text((x, y), str(msg), anchor=anchor, fill=fg, font=font(size))


def write(im, name, quality=88):
    dest = Path(os.environ.get("SCENE_PUBLIC", "public")) / ("fig_region_" + name + ".webp")
    im.save(dest, quality=quality, method=6)
    print(dest, dest.stat().st_size)


def base_art(s):
    g, a = base(s)
    info = s.evidence()
    extent = a["e"]
    m = a["valid"]
    core = a["core"]
    b = Image.new("RGB", (1336, 913), "white")
    d = ImageDraw.Draw(b)
    rgb = np.empty((*g.shape, 3), "u1")
    rgb[:] = [246, 248, 248]
    rgb[extent] = [201, 211, 215]
    rgb[m] = [51, 113, 116]
    ix = np.argwhere(core)
    r0, c0 = ix.min(0)
    r1, c1 = ix.max(0)
    x, y = 20, 22
    w, h = 736, 865
    sc = w / g.w
    b.paste(Image.fromarray(rgb[::-1]).resize((w, h), Image.Resampling.LANCZOS), (x, y))
    d.rectangle(
        (x + c0 * sc, y + (g.h - 1 - r1) * sc, x + c1 * sc, y + (g.h - 1 - r0) * sc),
        outline=ORANGE,
        width=5,
    )
    text(b, 65, 59, "北 ↑", 25)
    x0 = 57
    y0 = 842
    d.line((x0, y0, x0 + 100 / g.s * sc, y0), INK, 5)
    text(b, x0, y0 - 27, "100 m", 24)
    text(b, 818, 93, "全 A 区  /  观测范围", 39)
    text(b, 819, 166, "1,451 张照片  ·  北向俯视", 27, SOFT)
    text(b, 819, 265, "%s m²" % format(round(info["area_m2"]), ","), 51, GREEN)
    text(b, 819, 329, "有效观测区", 26, SOFT)
    for i, (color, name, amount) in enumerate(
        [
            ("#337174", "有表面", info["mesh_coverage"]),
            ("#c9d3d7", "无表面", info["area_m2"] - info["mesh_coverage"]),
            (ORANGE, "核心区", info["core_m2"]),
        ]
    ):
        yy = 449 + i * 77
        d.rectangle(
            (820, yy - 13, 847, yy + 13), fill=color if i != 2 else "white", outline=color, width=4
        )
        text(b, 868, yy, name, 27)
        text(b, 1275, yy, f"{amount:,.0f} m²", 29, INK, "rm")
    d.line((817, 685, 1274, 685), "#c6d3d4", 2)
    text(b, 819, 748, "橙框内的有效部分单独统计。", 26, SOFT)
    text(b, 819, 800, "灰色缺面区域保持空白。", 26, SOFT)
    write(b, "scope", 83)


if __name__ == "__main__":
    base_art(Scene())
