"""DJI photo metadata (XMP + EXIF header) parser.

Reads only the first 256 KiB of each JPG: enough for EXIF + full XMP packet.
Never decodes pixels. Sealed images must never be passed here (caller guards).
"""
from __future__ import annotations
import json, math, re, struct, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HEADER = 1 << 18  # 256 KiB

_XMP = {
    "rtk_flag":     rb'drone-dji:RtkFlag="([^"]*)"',
    "lat":          rb'drone-dji:GpsLatitude="([^"]*)"',
    "lon":          rb'drone-dji:GpsLongitude="([^"]*)"',
    "abs_alt":      rb'drone-dji:AbsoluteAltitude="([^"]*)"',
    "rel_alt":      rb'drone-dji:RelativeAltitude="([^"]*)"',
    "flight_yaw":   rb'drone-dji:FlightYawDegree="([^"]*)"',
    "gimbal_yaw":   rb'drone-dji:GimbalYawDegree="([^"]*)"',
    "gimbal_pitch": rb'drone-dji:GimbalPitchDegree="([^"]*)"',
    "gimbal_roll":  rb'drone-dji:GimbalRollDegree="([^"]*)"',
    "dji_dt":       rb'drone-dji:CreateDate="([^"]*)"',
}
_F = float


def _xmp_all(buf: bytes) -> dict:
    out = {}
    for k, pat in _XMP.items():
        m = re.search(pat, buf)
        out[k] = m.group(1).decode("ascii", "replace") if m else None
    return out


def _exif(buf: bytes) -> dict:
    """Minimal TIFF/EXIF walk: DateTimeOriginal, Make, Model, FocalLength(35mm)."""
    res = {"dt": None, "make": None, "model": None, "f35": None, "w": None, "h": None}
    if buf[:2] != b"\xff\xd8":
        return res
    i = 2
    while i + 4 <= len(buf):
        if buf[i] != 0xFF:
            i += 1
            continue
        marker, ln = buf[i + 1], struct.unpack(">H", buf[i + 2:i + 4])[0]
        if marker == 0xE1 and buf[i + 4:i + 10] == b"Exif\x00\x00":
            t = buf[i + 10:i + 2 + ln]
            if t[:2] in (b"II", b"MM"):
                res.update(_walk_tiff(t))
            break
        if marker == 0xDA:
            break
        i += 2 + ln
    return res


def _walk_tiff(t: bytes) -> dict:
    le = t[:2] == b"II"
    end = "<" if le else ">"
    base = struct.unpack_from(end + "I", t, 4)[0]
    out = {}
    ifd0 = struct.unpack_from(end + "I", t, 8)[0]
    ifds = []
    seen = set()
    cur = ifd0
    while cur and cur not in seen and cur + 2 <= len(t):
        seen.add(cur)
        n = struct.unpack_from(end + "H", t, cur)[0]
        sub = None
        for k in range(n):
            e = cur + 2 + k * 12
            if e + 12 > len(t):
                break
            tag, typ, cnt = struct.unpack_from(end + "HHI", t, e)
            if tag == 0x8769:
                sub = struct.unpack_from(end + "I", t, e + 4)[0]
        ifds.append((cur, n))
        nxt = struct.unpack_from(end + "I", t, cur + 2 + n * 12)[0] if cur + 2 + n * 12 + 4 <= len(t) else 0
        if sub:
            ifds.append((sub, None))
        cur = nxt
    for off, n in ifds:
        if n is None:
            n = struct.unpack_from(end + "H", t, off)[0]
        for k in range(n):
            e = off + 2 + k * 12
            if e + 12 > len(t):
                break
            tag, typ, cnt = struct.unpack_from(end + "HHI", t, e)
            valoff = e + 8
            if typ == 2:  # ASCII
                if valoff + 4 <= len(t):
                    vo = struct.unpack_from(end + "I", t, valoff)[0] if cnt > 4 else valoff
                    s = t[vo:vo + cnt]
                    txt = s.split(b"\x00")[0].decode("ascii", "replace")
                    if tag == 0x0132:
                        out["dt"] = txt
                    elif tag == 0x010F:
                        out["make"] = txt
                    elif tag == 0x0110:
                        out["model"] = txt
            elif typ == 3 and cnt == 1:  # SHORT
                v = struct.unpack_from(end + "H", t, valoff)[0]
                if tag == 0xA405:
                    out["f35"] = v
    return out


def parse_one(p: Path, root: Path) -> dict:
    with p.open("rb") as stream:
        buf = stream.read(HEADER)
    x = _xmp_all(buf)
    e = _exif(buf)
    rec = {
        "rel_path": str(p.relative_to(root)),
        "batch": p.parent.name,
        "filename": p.name,
        "dt": e.get("dt"),
        "make": e.get("make"),
        "model": e.get("model"),
        "f35": e.get("f35"),
    }
    for k in ("rtk_flag", "lat", "lon", "abs_alt", "rel_alt", "flight_yaw", "gimbal_yaw", "gimbal_pitch", "gimbal_roll"):
        v = x[k]
        try:
            rec[k] = _F(v) if v is not None else None
        except ValueError:
            rec[k] = v
    rec["ok"] = rec["lat"] is not None and rec["lon"] is not None
    return rec


def build_index(root: Path, out_csv: Path, workers: int = 12) -> list:
    root = Path(root)
    files = sorted([p for p in root.rglob("*.JPG")] + [p for p in root.rglob("*.jpg")])
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(parse_one, files, [root] * len(files), chunksize=64))
    import csv as _csv
    cols = ["rel_path", "batch", "filename", "dt", "make", "model", "f35",
            "rtk_flag", "lat", "lon", "abs_alt", "rel_alt",
            "flight_yaw", "gimbal_yaw", "gimbal_pitch", "gimbal_roll", "ok"]
    with open(out_csv, "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in recs:
            w.writerow({k: r.get(k) for k in cols})
    bad = sum(1 for r in recs if not r["ok"])
    print(f"indexed {len(recs)} photos, no-position={bad} -> {out_csv}")
    return recs


if __name__ == "__main__":
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    build_index(root, out)
