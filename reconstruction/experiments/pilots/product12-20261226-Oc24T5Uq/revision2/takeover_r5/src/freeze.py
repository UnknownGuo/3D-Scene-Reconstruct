"""Stage byte-identical signed archives and verify every extracted file."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import shutil
import stat
import zipfile

batch = Path(__file__).resolve().parents[1]
project = batch.parents[1]
sites = "b_block village_farm reservoir a_full plymouth industrial vineyard".split()


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify(condition, message):
    if not condition:
        raise RuntimeError(message)


def binding(site):
    release = project / ("revision2/release" if site == "reservoir" else "outputs/release")
    record = release / ("packages.json" if site == "reservoir" else "packages/packages.json")
    return release, json.loads(record.read_text())[site]


def stage(site):
    release, receipt = binding(site)
    source = release / f"packages/{site}.zip"
    verify(receipt["verified"] and digest(source) == receipt["sha256"], f"sealed ZIP {site}")
    delivery = batch / "release"
    copies = delivery / "packages"
    copies.mkdir(exist_ok=True)
    package = copies / f"{site}.zip"
    if not package.exists():
        pending = copies / f".{site}.zip"
        shutil.copyfile(source, pending)
        verify(digest(pending) == receipt["sha256"], f"copy {site}")
        pending.replace(package)
    verify(digest(package) == receipt["sha256"], f"package checksum {site}")
    unpack = delivery / "extracted"
    unpack.mkdir(exist_ok=True)
    target = unpack / site
    temporary = unpack / f".extract-{site}"
    with zipfile.ZipFile(package) as archive:
        items = archive.infolist()
        names = set(archive.namelist())
        verify(len(items) == len(names), f"duplicate ZIP entries {site}")
        for item in items:
            path = PurePosixPath(item.filename)
            verify(path.parts[0] == site and ".." not in path.parts and "\\" not in item.filename
                   and not stat.S_ISLNK(item.external_attr >> 16), item.filename)
        checks_file = f"{site}/SHA256SUMS"
        checks = dict(row.split("  ", 1)[::-1] for row in archive.read(checks_file).decode().splitlines())
        verify(names == {f"{site}/{p}" for p in checks} | {checks_file}, f"archive members {site}")
        if not target.exists():
            temporary.mkdir(exist_ok=True)
            archive.extractall(temporary)
            (temporary / site).replace(target)
            temporary.rmdir()
        for file, expected in checks.items():
            verify(digest(target / file) == expected, f"extract {site}/{file}")
    metadata = {}
    for phase in ("stage1", "stage2"):
        metadata[phase] = {}
        for file in ("model.blend", "rt/manifest.json"):
            frozen = release / phase / site / file
            actual = target / phase / file
            code = digest(actual)
            verify(code == digest(frozen), f"release differs from frozen {site}/{phase}/{file}")
            metadata[phase][file] = code
    result = dict(site=site, files=len(checks), zip_sha256=receipt["sha256"],
                  source=str(source.relative_to(project)), identity=metadata)
    (batch / f"evidence/identity_{site}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(site, result["files"], result["zip_sha256"], flush=True)
    return result


if __name__ == "__main__":
    for item in sites:
        stage(item)
