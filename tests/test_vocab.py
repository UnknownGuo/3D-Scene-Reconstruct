#!/usr/bin/env python3
"""T07 regression: strict macro-7 vocabulary validation and class tables."""
import copy
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import common  # noqa: E402
from vocab_validate import validate_vocab  # noqa: E402

MACRO = os.path.join(REPO, "configs", "scene_vocab_macro7.json")
OLD = os.path.join(REPO, "configs", "01_scene_vocab.json")


def _macro():
    return json.load(open(MACRO, encoding="utf-8"))


def _expected(v):
    return [c["label"] for c in v["classes"]], [int(c["class_id"]) for c in v["classes"]]


def test_macro7_valid_and_class_tables():
    v = _macro()
    labels, ids = _expected(v)
    errs = validate_vocab(v, labels, ids)
    assert errs == [], errs
    classes, cid, prompts, th, caps, prio = common.class_tables(v)
    assert classes == labels
    assert [cid[c] for c in classes] == ids
    print("PASS macro7_valid", ids)


def test_duplicate_and_reorder_rejected():
    v = _macro()
    labels, ids = _expected(v)
    bad = copy.deepcopy(v); bad["classes"][1]["class_id"] = bad["classes"][0]["class_id"]
    assert any("duplicate class_id" in e for e in validate_vocab(bad, labels, ids))
    bad = copy.deepcopy(v); bad["classes"][1]["label"] = bad["classes"][0]["label"]
    assert any("duplicate label" in e for e in validate_vocab(bad, labels, ids))
    bad = copy.deepcopy(v); bad["classes"][0], bad["classes"][1] = bad["classes"][1], bad["classes"][0]
    assert any("order" in e for e in validate_vocab(bad, labels, ids))
    print("PASS duplicate_reorder")


def test_field_and_value_errors():
    v = _macro()
    labels, ids = _expected(v)
    bad = copy.deepcopy(v); del bad["classes"][0]["prompt"]
    assert any("missing prompt" in e for e in validate_vocab(bad, labels, ids))
    bad = copy.deepcopy(v); bad["classes"][0]["threshold"] = 0
    assert any("threshold" in e for e in validate_vocab(bad, labels, ids))
    bad = copy.deepcopy(v); bad["classes"][0]["prompt"] = " building . house"
    assert any("whitespace" in e for e in validate_vocab(bad, labels, ids))
    bad = copy.deepcopy(v); bad["classes"][0]["role"] = "object"
    assert any("invalid role" in e for e in validate_vocab(bad, labels, ids))
    bad = copy.deepcopy(v); bad["classes"][0]["default_em_material"] = "nope"
    assert any("default_em_material" in e for e in validate_vocab(bad, labels, ids))
    print("PASS field_value_errors")


def test_no_water_vocab_and_old20_tables():
    v = _macro()
    v["classes"] = [c for c in v["classes"] if c["label"] != "water"]
    labels, ids = _expected(v)
    assert validate_vocab(v, labels, ids) == []
    print("PASS no_water", ids)
    old = json.load(open(OLD, encoding="utf-8"))
    classes, cid, *_ = common.class_tables(old)
    assert len(classes) == 20 and [cid[c] for c in classes] == list(range(1, 21))
    print("PASS old20_tables", len(classes))


if __name__ == "__main__":
    test_macro7_valid_and_class_tables()
    test_duplicate_and_reorder_rejected()
    test_field_and_value_errors()
    test_no_water_vocab_and_old20_tables()
    print("ALL_PASS")
