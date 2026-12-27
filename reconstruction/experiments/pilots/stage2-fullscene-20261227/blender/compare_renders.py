from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parent / "img"
sans = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font = ImageFont.truetype(sans, 24, index=2)
small = ImageFont.truetype(sans, 19, index=2)
labels = (("reservoir", "水库岸坡"), ("vineyard", "葡萄园坡面"))
padding = 18
width, height = 700, 444
page = Image.new("RGB", (2 * width + 3 * padding, 2 * height + 153), "#edf0f2")
draw = ImageDraw.Draw(page)
for row, (site, title) in enumerate(labels):
    y = padding + row * (height + 53)
    for col, (variant, kind) in enumerate((("before", "封版平直着色"), ("after", "候选按角度平滑法向"))):
        x = padding + col * (width + padding)
        draw.text((x, y - 3), f"{title}  ·  {kind}", font=font, fill="#223947")
        image = Image.open(root / f"{site}-{variant}.png").convert("RGB")
        page.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, y + 36))
draw.text((padding, page.height - 36), "同一视角、光照与几何。陆地平滑法向以 30° 划分硬边，水面保持平直。", font=small, fill="#223947")
page.save(root / "shading_comparison.png", optimize=True)
