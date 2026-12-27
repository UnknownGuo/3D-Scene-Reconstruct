"""Verify the public archive offline. Never execute the archived jobs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
CONTENT = ROOT / "pilots"


def verify():
    ledger = ROOT / "source.sha256"
    if not ledger.is_file():
        raise ValueError("missing source inventory")
    records = [line.split("  ", 1) for line in ledger.read_text().splitlines()]
    if not records or len({s for _, s in records}) != len(records):
        raise ValueError("empty or duplicate source inventory")
    names = {str(x.relative_to(ROOT)) for x in CONTENT.rglob("*") if x.is_file()}
    if names != {s for _, s in records}:
        raise ValueError("missing or unregistered file in pilots")
    types = Counter()
    for digest, relative in records:
        path = ROOT / relative
        if path.is_symlink() or not path.resolve().is_relative_to(CONTENT):
            raise ValueError(relative)
        raw = path.read_bytes()
        if len(raw) > 240000 or b"\x00" in raw or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(relative)
        text = raw.decode("utf-8")
        kind = path.suffix if path.name != "agent" else ".sh"
        if kind not in {".py", ".cpp", ".c", ".hpp", ".h", ".sh", ".json", ".mjs", ".cjs", ".js", ".css", ".html", ".ts"}:
            raise ValueError(relative)
        if any(x in text for x in ("rm -rf ", "shutil.rmtree(", "-----BEGIN PRIVATE KEY", "data:image/jpeg;base64,/9j/")):
            raise ValueError("unsafe content: " + relative)
        if path.name == "raw_export.py" and "unsupported export mode" not in text:
            raise ValueError("unrestricted export mode")
        if kind == ".py":
            compile(text, relative, "exec")
        elif kind == ".json":
            json.loads(text)
        elif kind == ".sh":
            subprocess.run(["bash", "--noprofile", "--norc", "-n", str(path)], check=True)
        elif kind == ".ts":
            parser = ("process.stdout.write(require('node:module').stripTypeScriptTypes("
                      "require('node:fs').readFileSync(process.argv[1], 'utf8')))")
            js = subprocess.run(["node", "-e", parser, str(path)], check=True, stdout=subprocess.PIPE)
            subprocess.run(["node", "--input-type=module", "--check"], input=js.stdout, check=True)
        elif kind in {".mjs", ".cjs", ".js"}:
            subprocess.run(["node", "--check", str(path)], check=True)
        types[kind] += 1
    print("Archive files:", len(names), dict(sorted(types.items())))
    return types


if __name__ == "__main__":
    verify()
