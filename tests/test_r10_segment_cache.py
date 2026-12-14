#!/usr/bin/env python3
"""R10: segmentation resume must prove photo, vocabulary, config and shape."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
import gate3_segment as seg  # noqa: E402


def _cache(root, gi=7, rel="F/a.jpg", src=(100, 80), model=(100, 80), cfg="cfgsha"):
    p = Path(root) / f"seg_{gi}.npz"
    lm = np.ones((40, 50), np.uint8)
    cf = np.ones((40, 50), np.float32)
    np.savez_compressed(p, label_map=lm, conf_map=cf, score_map=cf,
                        classes=np.array(seg.CLASSES),
                        vocab_sha256=np.array([seg.TABLE.digest]))
    meta = {"global_index": gi, "image": rel, "source_wh": list(src),
            "model_wh": list(model), "vocab_sha256": seg.TABLE.digest,
            "config_sha256": cfg}
    j = Path(str(p).replace(".npz", ".json"))
    j.write_text(json.dumps(meta))
    d = Path(str(p).replace(".npz", ".done.json"))
    d.write_text(json.dumps({"status": "complete",
                             "npz_sha256": seg._sha256_file(p),
                             "json_sha256": seg._sha256_file(j)}))
    return p


def test_cache_accept_and_reject():
    with tempfile.TemporaryDirectory() as td:
        p = _cache(td)
        ok, why = seg.npz_is_current(str(p), 7, "F/a.jpg", (100, 80), (100, 80), "cfgsha")
        assert ok, why
        # missing JSON
        j = Path(str(p).replace(".npz", ".json")); j.rename(str(j) + ".bak")
        ok, why = seg.npz_is_current(str(p), 7, "F/a.jpg", (100, 80), (100, 80), "cfgsha")
        assert not ok and "incomplete" in why, why
        Path(str(j) + ".bak").rename(j)
        # changed config
        ok, why = seg.npz_is_current(str(p), 7, "F/a.jpg", (100, 80), (100, 80), "other")
        assert not ok and "config" in why, why
        # changed photo identity / size
        ok, why = seg.npz_is_current(str(p), 7, "F/b.jpg", (100, 80), (100, 80), "cfgsha")
        assert not ok and "identity" in why, why
        ok, why = seg.npz_is_current(str(p), 7, "F/a.jpg", (101, 80), (100, 80), "cfgsha")
        assert not ok and "source shape" in why, why
        # stale vocabulary in NPZ
        z = dict(np.load(p)); z["vocab_sha256"] = np.array(["0" * 64])
        tmp = Path(td) / "tmp.npz"
        np.savez_compressed(tmp, **z)
        tmp.replace(p)
        d = Path(str(p).replace(".npz", ".done.json"))
        d.write_text(json.dumps({"status": "complete",
                                 "npz_sha256": seg._sha256_file(p),
                                 "json_sha256": seg._sha256_file(str(p).replace(".npz", ".json"))}))
        ok, why = seg.npz_is_current(str(p), 7, "F/a.jpg", (100, 80), (100, 80), "cfgsha")
        assert not ok and "vocab sha" in why, why
        print("PASS resume_contract", why)


if __name__ == "__main__":
    test_cache_accept_and_reject()
    print("ALL_PASS")
