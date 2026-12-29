"""One database contract for direct matching and orchestrated stage reuse."""
import contextlib
import os
import sqlite3

from coreio import load, require, sha


def require_unpublished(root):
    require(not any(os.path.lexists(root / name) for name in
                    ("receipts/sparse.json", "alignment.json")),
            "missing model receipt for published sparse results")


def local_output(path):
    """Never let a native or text writer truncate a linked or shared file."""
    return not path.is_symlink() and (not path.exists() or
                                      (path.is_file() and path.stat().st_nlink == 1))


def database_files(db):
    return (db, *(db.with_name(db.name + suffix) for suffix in ("-wal", "-shm", "-journal")))


def require_unsigned(db):
    """Only an unshared, unpublished local store may be opened for writing."""
    root = db.parent
    require(root.resolve() == root and all(map(local_output, database_files(db))),
            "unsafe writable match database")
    require_unpublished(root)
    sparse = root / "sparse"
    require(not any(os.path.lexists(root / name) for name in ("matches.json", "models.json"))
            and not sparse.is_symlink() and (not sparse.exists()
                 or (sparse.is_dir() and not any(sparse.iterdir()))),
            "missing predecessor receipt for existing matches or sparse results")


def feature_digest(root):
    path = root / "features.json"
    require(path.is_file() and not path.is_symlink(), "missing or linked feature receipt")
    return sha(path)


def verify_match_inputs(root, source, digest):
    """Validate the on-disk receipt, including JSON number types, against the solver input."""
    path = root / "matches.json"
    require(path.is_file() and not path.is_symlink() and sha(path) == digest,
            "changed match receipt")
    receipt = load(path)
    verify_matches(root, source, receipt)
    verify_feature_binding(root, receipt)


def match_counts(db):
    """Check a *closed* COLMAP database under the survey lock.

    Never disregard an uncheckpointed WAL or create SQLite sidecars in archived inputs.
    Pair IDs and counts are SQLite values, not merely column declarations.
    """
    require(db.is_file() and db.resolve() == db, "missing match database")
    for suffix in ("-wal", "-journal"):
        journal = db.with_name(db.name + suffix)
        require(not journal.is_symlink() and (not journal.exists() or journal.stat().st_size == 0),
                "uncommitted matching database")
    try:
        uri = db.as_uri() + "?mode=ro&immutable=1"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as c:
            valid, total = c.execute(
                "SELECT (SELECT count(*) FROM two_view_geometries WHERE rows>=15),"
                " (SELECT count(*) FROM matches)"
            ).fetchone()
            if not valid or not total:
                return valid, total
            invalid = c.execute("""
                SELECT 1 FROM (
                    SELECT pair_id, rows FROM matches
                    UNION ALL SELECT pair_id, rows FROM two_view_geometries
                ) WHERE typeof(rows) != 'integer' OR rows < 0
                    OR typeof(pair_id) != 'integer' OR pair_id <= 0 LIMIT 1
            """).fetchone()
            require(not invalid, "invalid pair or match count")
            mismatch = c.execute("""
                SELECT 1 FROM two_view_geometries AS g LEFT JOIN matches AS m USING(pair_id)
                WHERE m.pair_id IS NULL OR g.rows > m.rows LIMIT 1
            """).fetchone()
            require(not mismatch, "geometries without corresponding matches")
            return valid, total
    except sqlite3.Error as exc:
        raise ValueError("unreadable match database") from exc


def verify_matches(root, source, receipt):
    require(isinstance(receipt, dict) and receipt.get("source") == source, "foreign match source")
    db = root / "matches.db"
    count = receipt.get("verified15")
    require(type(count) is int and count > 0, "no matches in cached receipt")
    tested = receipt.get("tested")
    require(type(tested) is int and tested >= count
            and (count, tested) == match_counts(db)
            and receipt.get("database") == sha(db), "match database changed")


def verify_feature_binding(root, receipt):
    """A whole-store digest only authorizes a match after the feature checks."""
    require(feature_digest(root) == receipt.get("features_sha"), "changed feature receipt")
    features = load(root / "features.json")
    evidence = receipt.get("feature_data")
    require(isinstance(features, dict) and isinstance(evidence, str) and evidence
            and features.get("feature_data") == evidence, "missing or different feature binding")
