"""Compose same-camera display documentation from actual Blender renders."""
from pathlib import Path
import json

from PIL import Image, ImageDraw, ImageFont

folder = Path(__file__).resolve().parent / 'figures' / 'v4'
name = 'T006+T007+T006_S1+T007_S1'
before = folder / 'before'
after = folder / 'after'
if json.loads((before / (name + '.view.json')).read_text()) != json.loads((after / (name + '.view.json')).read_text()):
    raise ValueError('Before and after camera differs')
rgb = [Image.open(p / (name + '.png')).convert('RGB') for p in (before, after)]
font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
face = ImageFont.truetype(font, size=24, index=2)
title = ImageFont.truetype(font, size=34, index=2)
caption = ImageFont.truetype(font, size=19, index=2)
width = 1632
panel_w = 784
panel_h = 441
height = 595
canvas = Image.new('RGB', (width, height), (246, 247, 241))
draw = ImageDraw.Draw(canvas)
draw.text((24, 16), 'B 区乔木展示层对照', font=title, fill=(31, 44, 36))
for i, (pic, label) in enumerate(zip(rgb, ('冻结版粗模树冠', '共享自然树冠模具 · inferred'))):
    x = 24 + i * (panel_w + 16)
    draw.text((x, 69), label, font=face, fill=(57, 76, 63))
    canvas.paste(pic.resize((panel_w, panel_h), Image.Resampling.LANCZOS), (x, 110))
draw.text((24, 558),
          '同场景、同相机 · 图中 T006/T007 冠下净空下限 2.66 / 2.61 米 · 模具派生形状与树种均未实测',
          font=caption, fill=(64, 79, 66))
canvas.save(folder / 'b_block_tree_comparison.png', optimize=True)
