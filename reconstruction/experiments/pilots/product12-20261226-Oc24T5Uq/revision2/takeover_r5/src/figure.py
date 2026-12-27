"""Draw original triangles around the two envelopes with largest separation."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from core import P, load, req
from exchange import read

batch = Path(__file__).resolve().parents[1]
output = batch / "report"
output.mkdir(exist_ok=True)
image = Image.new("RGB", (1500, 724), "#eaf0f6")
draw = ImageDraw.Draw(image)
path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font = ImageFont.truetype(path, 29)
small = ImageFont.truetype(path, 23)
records = load(batch / "evidence/a_full_warnings.json")["rows"]
selected = sorted(records, key=lambda r: -r["min_aabb_gap_m"])[:2]
for i, row in enumerate(selected):
    data = read(P / "buildings/final4h/base/a_full" / (row["id"] + ".npz"), coded=True)
    v, f = data["v"], data["f"]
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    _, labels = connected_components(coo_matrix((np.ones(len(a), np.uint8), (a,b)),
        shape=(len(v),len(v))).tocsr(), directed=False)
    lo, hi = np.asarray(row["bbox"])
    verts = v[labels == row["component"]]
    req(np.array_equal(verts.min(0),lo) and np.array_equal(verts.max(0),hi), row["id"])
    shell = labels[f[:,0]] == row["component"]
    origin = (lo + hi) * .5
    q = v[f] - origin
    crop = ((q.max(axis=1) >= [-1.75,-1.75,-2.55]) &
            (q.min(axis=1) <= [1.75,1.75,1.1])).all(axis=1)
    # Orthographic camera and flat-lit triangles. Clip at the panel bounds.
    camera = np.array([1., -.9 if i == 0 else .85, .51])
    camera /= np.linalg.norm(camera)
    right = np.cross([0,0,1],camera); right /= np.linalg.norm(right)
    up = np.cross(camera,right)
    W, H = 714, 543
    panel = Image.new("RGB", (W, H), "#f6f9fc")
    tool = ImageDraw.Draw(panel)
    for k in np.where(crop)[0][np.argsort(q[crop].mean(axis=1) @ camera)]:
        tri = q[k]
        nx = np.cross(tri[1]-tri[0], tri[2]-tri[0]); nx /= max(np.linalg.norm(nx), 1e-12)
        shade = .84 + .16*max(0., float(nx @ np.array([.36,-.4,.84])))
        base = (255,174,47) if shell[k] else (158,180,201)
        xy = np.column_stack((W*.5 + 131*(tri@right), H*.46 - 131*(tri@up)))
        tool.polygon([tuple(t) for t in xy], fill=tuple(round(c*shade) for c in base),
                     outline="#9b5b0f" if shell[k] else "#71869a")
    x = 18 + i * 750
    image.paste(panel, (x,75))
    draw.text((x+14,23), f"{row['id']}  |  frozen geometry", "#24364b", font=font)
    draw.text((x+14,630), f"Nearest AABB gap {row['min_aabb_gap_m']:.2f} m  /  "
              f"Points in expanded box {row['nearby_cloud_points']}", "#344b60", font=small)
    draw.line((x+15,685,x+146,685), fill="#24364b", width=3)
    draw.text((x+155,670), "1 m", "#344b60", font=small)
image.save(output / "a_full_warning_components.png", optimize=True)
