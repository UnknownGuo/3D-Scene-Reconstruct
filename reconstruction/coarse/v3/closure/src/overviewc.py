import numpy as np
from PIL import Image, ImageDraw

from art import INK, SOFT, font, text, write
from common import Scene, base, save
from view import Paint

categories = [
    (1, "建筑"),
    (7, "车辆"),
    (3, "树木"),
    (4, "草地"),
    (2, "硬质地面"),
    (5, "裸土"),
    (6, "水面"),
    (0, "未判表面"),
]


def band(im, obj, y):
    w = im.width
    size = round(w / 67)
    chunk = w / 8.27
    x0 = (w - 8 * chunk) * 0.5
    d = ImageDraw.Draw(im)
    d.line((x0, y - size * 1.39, w - x0, y - size * 1.39), fill="#cfdbde", width=2)
    for j, (k, name) in enumerate(categories):
        x = x0 + (j + 0.5) * chunk
        length = font(size).getlength(name) + size * 1.59
        x -= length / 2
        d.rounded_rectangle(
            (x, y - size * 0.44, x + size * 0.93, y + size * 0.47), size * 0.16, tuple(obj.pal[k])
        )
        text(im, x + size * 1.37, y, name, size, INK)


def hero(s, p):
    bg = (249, 250, 250)
    eye = s.config.get("eye", [0.65, -1.0, 1.0])
    w, h = 2520, 1792
    b, m = p.picture(eye, w, h, ss=2, margin=0.027, bg=bg)
    canvas = Image.new("RGB", (w, h + 280), bg)
    canvas.paste(b, (0, 108))
    text(canvas, 84, 82, "全 " + s.id + " 区   /   第三版 · 地形补齐", 62)
    text(canvas, w - 85, 82, "全域预览     ·     斜俯视", 35, SOFT, "rm")
    band(canvas, p, h + 195)
    canvas.save(s.out / "overview.png", optimize=False)
    write(canvas.resize((1650, round(canvas.height * 1650 / w)), Image.Resampling.LANCZOS), "view", 86)
    save(s.work / "view.json", m)


def plan(s, p):
    g, d = base(s)
    bg = (249, 250, 250)
    w = 2016
    h = 2280
    im, m = p.picture([0, 0, 1], w, h, ss=2, margin=0.037, bg=bg, plan=True)
    scale = m["scale"]
    core = np.argwhere(d["core"])
    if len(core):
        xy = g.xy(*core.T)
        pt = (xy * [1, -1] - np.asarray(m["centre"])) * scale + [w / 2, h / 2]
        ImageDraw.Draw(im).rectangle((*pt.min(0), *pt.max(0)), outline="#fc7e00", width=6)
    caption = Image.new("RGB", (w, h + 264), bg)
    caption.paste(im, (0, 106))
    text(caption, 66, 76, "全 " + s.id + " 区   /   第三版 · 地形补齐总平面", 52)
    if len(core):
        text(caption, w - 70, 76, "橙框为核心区", 36, "#ad550d", "rm")
    y = h + 15
    x = 64
    pen = ImageDraw.Draw(caption)
    target = w * 0.19 / scale
    base10 = 10 ** np.floor(np.log10(target))
    length = max(q * base10 for q in (1, 2, 5) if q * base10 <= target * 1.000001)
    pen.line((x, y, x + scale * length, y), INK, 6)
    for a in (x, x + scale * length):
        pen.line((a, y - 11, a, y + 5), INK, 5)
    text(caption, x, y - 40, f"{length:g} m", 29)
    text(caption, 70, 191, "北 ↑", 34)
    band(caption, p, h + 195)
    caption.save(s.out / "plan.png")
    write(caption.resize((1456, round(caption.height * 1456 / w)), Image.Resampling.LANCZOS), "plan", 88)


def alternate(s, p):
    bg = (249, 250, 250)
    w = 2240
    h = 1450
    im, m = p.picture([-0.82, -1.0, 0.89], w, h, ss=2, margin=0.024, bg=bg)
    canvas = Image.new("RGB", (w, h + 246), bg)
    canvas.paste(im, (0, 96))
    text(canvas, 74, 70, "全 " + s.id + " 区   /   第三版 · 地形补齐西南视图", 54)
    text(canvas, w - 74, 70, "同一场景   ·   第二视角", 32, SOFT, "rm")
    band(canvas, p, h + 176)
    canvas.save(s.out / "other.png")
    write(canvas.resize((1520, round(canvas.height * 1520 / w)), Image.Resampling.LANCZOS), "other", 86)


if __name__ == "__main__":
    s = Scene()
    p = Paint(s)
    hero(s, p)
    plan(s, p)
    alternate(s, p)
