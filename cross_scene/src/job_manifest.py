#!/usr/bin/env python3
"""Cross-machine job binding manifest (review A3c)."""
import hashlib, json, sys, time
from pathlib import Path

PIPE = Path(__file__).resolve().parent.parent


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_sha() -> str:
    h = hashlib.sha256()
    for p in sorted((PIPE / "src").glob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]


def main(site: str):
    cfg = json.loads((PIPE / f"configs/site_{site}.json").read_text())
    frz_p = PIPE / cfg["freeze_path"]
    stage = PIPE / f"runs/{site}/t05_r1/stage"
    man = {"site": site,
           "generated_at": time.strftime("%FT%T%z"),
           "freeze_sha256": sha_file(frz_p),
           "config_sha256": sha_file(PIPE / f"configs/site_{site}.json"),
           "entry_code_sha": code_sha(),
           "n_images": len(list((stage / "images").glob("*.JPG"))),
           "stage_files": {}}
    for p in sorted((stage / "images").glob("*.JPG")):
        man["stage_files"][p.name] = sha_file(p)
    (stage / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"manifest -> {stage/'manifest.json'}  images={man['n_images']} freeze={man['freeze_sha256'][:12]}")


if __name__ == "__main__":
    main(sys.argv[1])
