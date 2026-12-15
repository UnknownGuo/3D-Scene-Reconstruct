"""Publish an immutable view of the frozen macro7 training predictions."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory


EXTENSIONS = (".npz", ".json", ".done.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def merge(table, sources, destination, vocab, expected_config):
    """Validate all candidates before publishing anything. Never delete a prior view."""
    with table.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["filename"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate selection")
    ids, links, receipts = set(), {}, {}
    for row in rows:
        gi = int(row["global_index"])
        if (gi in ids or gi % 5 == 0 or row["split"] != "train" or row["region"] != "A"
                or row["relative_path"] != row["flight"] + "/" + row["filename"]):
            raise ValueError(f"invalid train identity {gi}")
        ids.add(gi)
        name = f"seg_{gi}"
        hits = [src for src in sources if any((src / (name+ext)).exists() for ext in EXTENSIONS)]
        if len(hits) != 1:
            raise ValueError(f"{gi} expected one source, found {len(hits)}")
        parts = [hits[0]/(name+ext) for ext in EXTENSIONS]
        for part in parts:
            if not part.is_file():
                raise FileNotFoundError(part)
            links[part.name] = part.resolve(strict=True)
        pred, meta, done = parts
        receipt = json.loads(done.read_text())
        info = json.loads(meta.read_text())
        expected = dict(global_index=gi, image=row["relative_path"], vocab_sha256=vocab,
                        config_sha256=expected_config)
        if not all(info.get(k) == v == receipt.get(k) for k,v in expected.items()):
            raise ValueError(f"frame or model binding mismatch {gi}")
        if (receipt.get("status") != "complete" or not receipt.get("source_sha256")
                or receipt["source_sha256"] != info.get("source_sha256")
                or receipt.get("npz_sha256") != digest(pred)
                or receipt.get("json_sha256") != digest(meta)):
            raise ValueError(f"invalid receipt or bytes {gi}")
        receipts[name] = digest(done)
    record = dict(frames=len(ids), table_sha256=digest(table), vocab_sha256=vocab,
                  config_sha256=expected_config, receipts=receipts)
    if destination.exists():
        if (json.loads((destination/"index.json").read_text()) != record or
                {p.name:p.resolve(strict=True) for p in (destination/"A").iterdir()} != links):
            raise ValueError("existing view differs; choose a fresh directory")
        return record
    destination.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)/"staging"
        (stage/"A").mkdir(parents=True)
        for key, path in links.items():
            (stage/"A"/key).symlink_to(path)
        (stage/"index.json").write_text(json.dumps(record,sort_keys=True,indent=2)+"\n")
        stage.rename(destination)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("sources",type=Path,nargs="+")
    parser.add_argument("--vocab-sha",required=True)
    parser.add_argument("--config-sha",required=True)
    args = parser.parse_args()
    result = merge(args.table,args.sources,args.destination,args.vocab_sha,args.config_sha)
    print("verified predictions",result["frames"],result["table_sha256"])
