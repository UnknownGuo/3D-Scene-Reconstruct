"""Materialize a dedicated CUDA environment using the already downloaded official wheels."""
from pathlib import Path
import re
import sys

dst=Path(sys.argv[1])
cache=Path.home()/"data/.cache_pool/uv/archive-v0"
pat=re.compile(r"^(torch-(2\.11\.0\+cu128)|torchvision-(0\.26\.0\+cu128)|triton-3\.6\.0|nvidia_[^-]+-.+|cuda_(bindings|pathfinder|toolkit)-.+)\.dist-info$")
for pkg in sorted(cache.glob("*/*.dist-info")):
    if not pat.fullmatch(pkg.name):
        continue
    for item in pkg.parent.iterdir():
        if item.name in {"nvidia","cuda"} and item.is_dir():
            (dst/item.name).mkdir(exist_ok=True)
            for sub in item.iterdir():
                target=dst/item.name/sub.name
                if not target.exists():
                    target.symlink_to(sub)
        elif item.name!="bin":
            target=dst/item.name
            if not target.exists():
                target.symlink_to(item)
