"""DJI photo metadata (XMP + EXIF header) parser.

Reads only the first 256 KiB of each JPG: enough for EXIF + full XMP packet.
Never decodes pixels. Sealed images must never be passed here (caller guards).
"""
from __future__ import annotations
import json, math, re, struct, sys, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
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
    """Minimal TIFF/EXIF walk: DateTime, Make, Model, FocalLength(35mm)."""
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
    """Read the primary IFD and its ExifIFD, never the thumbnail directory."""
    if len(t) < 8 or t[:2] not in (b"II", b"MM"):
        return {}
    end = "<" if t[:2] == b"II" else ">"
    magic, ifd0 = struct.unpack_from(end + "HI", t, 2)
    if magic != 42:
        return {}

    def entries(offset):
        if offset < 8 or offset + 2 > len(t):
            return
        n = struct.unpack_from(end + "H", t, offset)[0]
        start = offset + 2
        if start + n * 12 > len(t):
            return
        for i in range(n):
            pos = start + i * 12
            tag, typ, count = struct.unpack_from(end + "HHI", t, pos)
            yield tag, typ, count, pos + 8

    out = {}
    text_tags = {0x010F: "make", 0x0110: "model", 0x0132: "dt"}
    sub = None
    for tag, typ, count, field in entries(ifd0):
        if tag == 0x8769 and typ == 4 and count == 1:
            # The four-byte count precedes the actual ExifIFD pointer.
            sub = struct.unpack_from(end + "I", t, field)[0]
        elif tag in text_tags and typ == 2 and count:
            pos = field if count <= 4 else struct.unpack_from(end + "I", t, field)[0]
            if pos >= 8 and pos + count <= len(t):
                value = t[pos:pos + count].split(b"\x00", 1)[0]
                out[text_tags[tag]] = value.decode("ascii", "replace")
        elif tag == 0xA405 and typ == 3 and count == 1:
            out["f35"] = struct.unpack_from(end + "H", t, field)[0]
    sub_tags = {0x9003: "original_dt", 0x9010: "exif_offset", 0x9011: "original_offset",
                0x9290: "exif_subseconds", 0x9291: "original_subseconds"}
    if sub and sub != ifd0:
        for tag, typ, count, field in entries(sub):
            if tag in sub_tags and typ == 2 and count:
                pos = field if count <= 4 else struct.unpack_from(end + "I", t, field)[0]
                if pos >= 8 and pos + count <= len(t):
                    value = t[pos:pos + count].split(b"\0", 1)[0]
                    out[sub_tags[tag]] = value.decode("ascii", "replace")
            elif tag == 0xA405 and typ == 3 and count == 1:
                out["f35"] = struct.unpack_from(end + "H", t, field)[0]
    return out


def valid_position(lat, lon):
    """Use the ingest coordinate domain, including its missing-fix (0, 0) sentinel."""
    return (lat is not None and lon is not None
            and math.isfinite(lat) and math.isfinite(lon)
            and -90 <= lat <= 90 and -180 <= lon <= 180
            and (lat != 0 or lon != 0))


_STAMP = re.compile(r"[0-9]{4}([:-])[0-9]{2}\1[0-9]{2}[ T][0-9]{2}:[0-9]{2}:[0-9]{2}"
                    r"(?:\.[0-9]+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):?[0-5][0-9])?")


def _stamp(raw, fraction, offset):
    """EXIF stores three sibling tags. A malformed suffix must not change the time silently."""
    if not isinstance(raw, str):
        return None
    text = raw.strip(" \0")
    if fraction is not None:
        if not isinstance(fraction, str):
            return None
        digits = fraction.strip(" \0")
        if digits:
            if not re.fullmatch("[0-9]+", digits):
                return None
            text += "." + digits
    if offset is not None:
        if not isinstance(offset, str):
            return None
        zone = offset.strip(" \0")
        if zone not in ("", ":"):  # EXIF unknown offset uses spaces around ':'.
            if not re.fullmatch(r"[+-][0-9]{2}:[0-9]{2}", zone):
                return None
            text += zone
    return text if _STAMP.fullmatch(text) else None


def capture_time(original, modified, created, *, original_subseconds=None, original_offset=None,
                 exif_subseconds=None, exif_offset=None):
    """Keep source text, ordering value and clock basis separate. Never infer a zone."""
    candidates = (("EXIF:DateTimeOriginal", original, original_subseconds, original_offset),
                  ("EXIF:DateTime", modified, exif_subseconds, exif_offset),
                  ("drone-dji:CreateDate", created, None, None))
    for source, raw, fraction, offset in candidates:
        text = _stamp(raw, fraction, offset)
        if not text:
            continue
        try:
            value = datetime.fromisoformat(text[:10].replace(":", "-") + text[10:])
            aware = value.tzinfo is not None
            if aware:
                value = value.astimezone(timezone.utc).replace(tzinfo=None)
        except (ValueError, OverflowError):
            continue
        return dict(dt=text, dt_source=source, dt_sort=value.isoformat(timespec="microseconds"),
                    dt_basis="UTC" if aware else "camera")
    return dict(dt="", dt_source="missing", dt_sort="", dt_basis="unknown")


TIME_TAGS = {36881: "original_offset", 37521: "original_subseconds",
             36880: "exif_offset", 37520: "exif_subseconds"}


def frame_time(row):
    return capture_time(row.get("original_dt"), row.get("exif_dt"), row.get("dji_dt"),
                        **{k: row.get(k) for k in TIME_TAGS.values()})


def parse_one(p: Path, root: Path) -> dict:
    with p.open("rb") as stream:
        buf = stream.read(HEADER)
    x = _xmp_all(buf)
    e = _exif(buf)
    rec = {
        "rel_path": str(p.relative_to(root)),
        "batch": p.parent.name,
        "filename": p.name,
        "dji_dt": x["dji_dt"],
        "original_dt": e.get("original_dt"),
        "exif_dt": e.get("dt"),
        **{k: e.get(k) for k in TIME_TAGS.values()},
        "make": e.get("make"),
        "model": e.get("model"),
        "f35": e.get("f35"),
    }
    rec.update(frame_time(rec))
    for k in ("rtk_flag", "lat", "lon", "abs_alt", "rel_alt", "flight_yaw", "gimbal_yaw", "gimbal_pitch", "gimbal_roll"):
        v = x[k]
        try:
            rec[k] = _F(v) if v is not None else None
        except ValueError:
            rec[k] = None if k in ("lat", "lon") else v
    rec["ok"] = valid_position(rec["lat"], rec["lon"])
    if not rec["ok"]:
        rec["lat"] = rec["lon"] = None
    return rec


def build_index(root: Path, out_csv: Path, workers: int = 12) -> list:
    root = Path(root)
    files = sorted([p for p in root.rglob("*.JPG")] + [p for p in root.rglob("*.jpg")])
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(parse_one, files, [root] * len(files), chunksize=64))
    import csv as _csv
    cols = ["rel_path", "batch", "filename", "dt", "make", "model", "f35",
            "rtk_flag", "lat", "lon", "abs_alt", "rel_alt",
            "flight_yaw", "gimbal_yaw", "gimbal_pitch", "gimbal_roll", "ok",
            "dji_dt", "original_dt", "exif_dt", "dt_source", "dt_sort", "dt_basis", *TIME_TAGS.values()]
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
