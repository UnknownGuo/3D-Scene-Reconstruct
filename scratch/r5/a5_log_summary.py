#!/usr/bin/env python3
"""R5-A5: summarize the full-A PatchMatch and fusion logs by phase."""
import collections
import json
import re

PLOG = r"D:\colmap_fullA\logs\patchmatch_full.log"
FLOG = r"D:\colmap_fullA\logs\fusion.log"
OUT = r"D:\colmap_fullA\T14\a5\stage_logs.json"
TS = re.compile(r"^[IWE](\d{8}) (\d\d):(\d\d):(\d\d)\.")


def parse(path):
    vals = collections.Counter()
    filt = collections.Counter()
    hours = collections.defaultdict(collections.Counter)
    photo = geo = views = 0
    warns = errors = 0
    first = last = first_geo = last_geo = None
    geom_first_ts = None
    for line in open(path, encoding="utf-8", errors="ignore"):
        if line.startswith("W"):
            warns += 1
        if line.startswith("E"):
            errors += 1
        m = TS.match(line)
        ts = None
        if m:
            ts = f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}"
            first = first or ts; last = ts
        if "geom_consistency:" in line:
            v = line.rsplit(":", 1)[-1].strip()
            vals[v] += 1
            if ts:
                hours[ts[:11]][v] += 1
        if "filter_geom_consistency" in line:
            filt[line.rsplit(":", 1)[-1].strip()] += 1
        if "Writing photometric output" in line:
            photo += 1
        if "Writing geometric output" in line:
            geo += 1
            if first_geo is None:
                first_geo = ts
            last_geo = ts
        if "Processing view" in line:
            views += 1
    return {"path": path, "first_ts": first, "last_ts": last,
            "geom_consistency_values": dict(vals), "filter_values": dict(filt),
            "by_hour": {k: dict(v) for k, v in sorted(hours.items())},
            "writing_photometric": photo, "writing_geometric": geo,
            "processing_view_lines": views, "warnings": warns, "errors": errors,
            "first_geometric_write": first_geo, "last_geometric_write": last_geo}


def main():
    rec = {"patchmatch": parse(PLOG), "fusion": parse(FLOG)}
    json.dump(rec, open(OUT, "w"), ensure_ascii=False, indent=2)
    print(json.dumps(rec, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
