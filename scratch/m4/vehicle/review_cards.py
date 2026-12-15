"""Prepare blind review cards for a vision agent. Only fit crops, no held-back views.

Columns share a rightward (+) axis in the *local* fitted basis. This does not
assert a vehicle's front. Neither class scores nor candidate fits are displayed.
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scratch.m3.photo_surface import project
from scratch.m3.rf.solve import publish, load_json
from scratch.m3.train_workspace import digest
from scratch.m4.vehicle import tracks, envelope


def normalize(img, uv, w, h):
    axis = uv[1] - uv[0]
    length = np.linalg.norm(axis)
    if not np.isfinite(uv).all() or length < 2:
        raise ValueError("invalid projected axis")
    cx, cy = uv[:2].mean(0)
    a = np.degrees(np.arctan2(axis[1], axis[0]))
    mat = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
    up = (mat[:, :2] @ (uv[2] - uv[3]))[1]
    if up > 0:
        mat[1, :2] *= -1.0
        mat[1, 2] = 2 * cy - mat[1, 2]
    rel = uv[4:] @ mat[:, :2].T + mat[:, 2]
    extent = np.max(np.abs(rel - [cx, cy]), axis=0) * 2
    scale = 0.90 * min(w / extent[0], h / extent[1])
    mat *= scale
    mat[:, 2] += [0.5 * w - cx * scale, 0.5 * h - cy * scale]
    check = uv[:2] @ mat[:, :2].T + mat[:, 2]
    if check[0, 0] >= check[1, 0] or abs(check[0, 1] - check[1, 1]) > 1.0e-4:
        raise ValueError("orientation mismatch")
    view = cv2.warpAffine(
        img, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=(239, 241, 244)
    )
    return view, mat


def card(folder, row, view, obj, cam, w, h):
    fp = folder / row["file"]
    if (
        row["task"] != "fit"
        or row["gi"] % 5 == 0
        or view["gi"] != row["gi"]
        or cam[0] != row["gi"]
        or row["index"] not in obj["fit"]
        or row["index"] in obj["check"]
        or not fp.resolve().is_relative_to(folder.resolve())
        or digest(fp) != row["sha256"]
    ):
        raise ValueError("unbound or check photo in agent review")
    im = cv2.imread(str(fp))[:, :, ::-1]
    x, y, u, t = row["crop"]
    if im.shape[:2] != (t - y, u - x):
        raise ValueError("bad crop")
    template = np.array([[-0.48, 0, 0.52], [0.48, 0, 0.52], [0, 0, 1], [0, 0, 0]])
    xyz = envelope.place(np.asarray(obj["p"]), obj["plane"], template)
    uv, ok = project(xyz, cam)
    if not ok.all():
        raise ValueError("cropped ray")
    patch, mat = normalize(im, np.vstack([uv, view["hull"]]) - [x, y], w, h)
    return Image.fromarray(patch), dict(
        gi=row["gi"], index=row["index"], affine=mat.tolist(), crop=row["crop"]
    )


def run(root, selection, out, rows=10):
    m = root / "vehicle"
    f = m / "dims/fits.json"
    a = m / "aligned/alternatives.json"
    c = m / "crops/plan.json"
    g = m / "tracks.json"
    cams, poses, seg = tracks.table_for(root, selection)
    obj, alts, crops, data = map(load_json, [f, a, c, g])
    if (
        digest(f) != alts["fits"]
        or obj["plan"] != digest(c)
        or obj["tracks"] != digest(g)
        or data["table"] != digest(selection)
        or data["poses"] != poses
        or data["binding"]["frame_index"] != digest(seg / "index.json")
        or data["split"] != "train"
        or obj["code"] != digest(Path(envelope.__file__))
    ):
        raise ValueError("source binding changed")
    eligible = [
        o["track"]
        for o in alts["objects"]
        if any(not v["reasons"] for v in o["matches"].values())
    ]
    out.mkdir(exist_ok=False, parents=True)
    w, h = 214, 128
    pages = {}
    objects = []
    for j in range(0, len(eligible), rows):
        ids = eligible[j : j + rows]
        width = 4 * (w + 3) + 61
        ht = (h + 5) * len(ids) + 30
        image = Image.new("RGB", (width, ht), (244, 246, 249))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, width, 26), fill="#1e3549")
        draw.text(
            (10, 7),
            "ID      FRONT TO LEFT = L      |      FRONT TO RIGHT = R      |      AMBIGUOUS = ?             TRAIN VIEWS ONLY",
            fill="white",
        )
        page = f"p{j // rows + 1:02d}.jpg"
        for i, k in enumerate(ids):
            y = 30 + (h + 5) * i
            q = obj["objects"][k - 1]
            group = crops["objects"][k - 1]
            if q["track"] != k or group["track"] != k or q["reasons"]:
                raise ValueError("mismatched instance")
            label = np.zeros((h, 53, 3), np.uint8)
            label[:] = [221, 232, 242]
            cv2.putText(
                label,
                str(k),
                (5, h // 2 + 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (23, 56, 91),
                2,
                cv2.LINE_AA,
            )
            image.paste(Image.fromarray(label), (0, y))
            shots = []
            for t, row in enumerate([r for r in group["images"] if r["task"] == "fit"]):
                if t >= 4:
                    raise ValueError("more photos than card allows")
                patch, record = card(
                    m / "crops",
                    row,
                    data["views"][row["index"]],
                    q,
                    cams[row["gi"]],
                    w,
                    h,
                )
                image.paste(patch, (57 + (w + 3) * t, y))
                shots.append(record)
            if len(shots) < 2:
                raise ValueError("not enough supporting views")
            objects.append(dict(track=k, page=page, views=shots))
        image.save(out / page, quality=93)
        pages[page] = digest(out / page)
    publish(
        out / "index.json",
        dict(
            split="train",
            code=digest(Path(__file__)),
            alternatives=digest(a),
            binding=data["binding"],
            pages=pages,
            objects=objects,
            note="Conservative agent reading only. +axis is screen right. Blank or conflicting decisions default to original mesh.",
        ),
    )
    print(len(objects), len(pages))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "selection", "out"]:
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
