#!/usr/bin/env python3
"""R5-A5: decode/identity check for the 1451 full-A photos (read-only)."""
import csv
import hashlib
import json
import os

from PIL import Image

ROOT = r"D:\colmap_fullA"
PHOTOS = os.path.join(ROOT, "photos")
PRE = os.path.join(ROOT, "preflight_photos.csv")
OUT = r"D:\colmap_fullA\T14\a5"
TRUNC = os.path.join(OUT, "truncated_sample.jpg")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(PRE, encoding="utf-8-sig")))
    out = []
    sizes = {}
    fail = 0
    for i, r in enumerate(rows):
        name = r["name"]; p = os.path.join(PHOTOS, name)
        rec = {"name": name, "bytes": None, "sha256": None,
               "width": None, "height": None, "decode": "FAIL", "error": ""}
        try:
            rec["bytes"] = os.path.getsize(p)
            rec["sha256"] = sha256(p)
            with Image.open(p) as im:
                rec["width"], rec["height"] = im.size
                im.load()  # actually decode pixels
            rec["decode"] = "PASS"
            sizes[f"{rec['width']}x{rec['height']}"] = sizes.get(f"{rec['width']}x{rec['height']}", 0) + 1
        except Exception as e:  # noqa: BLE001
            fail += 1; rec["error"] = str(e)
        out.append(rec)
        if (i + 1) % 200 == 0:
            print(i + 1, "fail", fail, flush=True)
    # truncated-JPEG negative test: PIL size may open, load() must fail
    src = os.path.join(PHOTOS, rows[0]["name"])
    raw = open(src, "rb").read()
    open(TRUNC, "wb").write(raw[:max(1024, len(raw) * 2 // 3)])
    neg = {}
    try:
        with Image.open(TRUNC) as im:
            neg["size_before_load"] = list(im.size)
            im.load()
            neg["load"] = "PASS (unexpected)"
    except Exception as e:  # noqa: BLE001
        neg["load"] = "FAIL"
        neg["error"] = str(e)
    with open(os.path.join(OUT, "photo_decode.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    summary = {"expected": len(rows), "checked": len(out), "decode_fail": fail,
               "sizes": sizes, "truncated_test": neg,
               "truncated_file": TRUNC}
    json.dump(summary, open(os.path.join(OUT, "photo_decode.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
