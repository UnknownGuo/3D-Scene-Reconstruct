"""Coarse changes are reversible, localized and cannot alter evaluation membership."""

import numpy as np
import pytest
from scratch.m3.qa import body_trial as trial, trial_validation as audit

OPTIONS = {"max_tree_height_m": 24}
TREE = [1, 1, 1, 5, 1]
BLDG = [1, 5, 1, 1, 1]
SPLIT = [5, 5, 0, 0, 0]


def row(number=21):
    return dict(
        sections=[dict(observed_wall=0) for _ in range(3)],
        official=number,
        height_p98_m=24,
        evidence=dict(area=True, walls=True),
        gate="accept" if number else "reject:roof_fraction<0.1",
        core=301,
    )


def test_requires_support_in_both_populations():
    assert trial.decision(row(), TREE, TREE, OPTIONS) == "canopy_conflict"
    for a, b in [(TREE, BLDG), (TREE, SPLIT), (BLDG, TREE), (SPLIT, TREE)]:
        assert trial.decision(row(), a, b, OPTIONS) == "unchanged"
    for p in ([1, 2], [1, 1, -1, 2, 1], [1, 1, 1, 2, 1.0]):
        with pytest.raises(ValueError):
            trial.majority(p, 1)
    assert not trial.majority([0] * 5, 1)
    assert not trial.majority(SPLIT, 1)


def test_no_evidence_is_not_a_tree():
    r = row()
    r["height_p98_m"] = 25
    assert trial.decision(r, TREE, TREE, OPTIONS) == "unchanged"
    r = row()
    r["sections"][0]["observed_wall"] = 1
    assert trial.decision(r, TREE, TREE, OPTIONS) == "unchanged"
    r["sections"].pop()
    assert trial.decision(r, TREE, TREE, OPTIONS) == "no_profile"


def test_gate_and_evidence_conditions_are_conjunctive():
    r = row(None)
    assert trial.decision(r, BLDG, BLDG, OPTIONS) == "building_review"
    assert trial.decision(r, BLDG, SPLIT, OPTIONS) == "unchanged"
    r["evidence"]["area"] = False
    assert trial.decision(r, BLDG, BLDG, OPTIONS) == "unchanged"
    r = row(None)
    r["gate"] = "reject:area<60"
    assert trial.decision(r, BLDG, BLDG, OPTIONS) == "unchanged"
    assert trial.decision(row(), BLDG, BLDG, OPTIONS) == "unchanged"


def test_changes_only_on_eligible_faces_preserve_observation_distinction():
    labels = np.array([0, 1, 1, 1, 3, 7])
    ev = np.array([0, 1, 2, 2, 1, 2])
    v = np.array([-1, 3, 3, 0, -1, -1])
    mask = np.array([False, False, True, True, False, False])
    alts = list(trial.variants(labels, ev, v, mask))
    assert [a for a, _, _ in alts] == list(trial.NAMES)
    assert alts[0][1].tolist() == [0, 3, 3, 1, 3, 7]
    assert alts[0][2].tolist() == [0, 2, 2, 2, 1, 2]
    assert alts[1][1].tolist() == [0, 1, 3, 1, 3, 7]
    assert alts[2][1].tolist() == [0, 1, 3, 0, 3, 7]
    assert alts[2][2].tolist() == [0, 1, 2, 0, 1, 2]
    assert labels.tolist() == [0, 1, 1, 1, 3, 7] and ev.tolist() == [0, 1, 2, 2, 1, 2]
    for bad in [mask[:-1], mask.astype(int), ~mask]:
        with pytest.raises(ValueError):
            list(trial.variants(labels, ev, v, bad))
    with pytest.raises(ValueError):
        list(trial.variants(labels, ev, np.zeros_like(v), mask))
    with pytest.raises(ValueError):
        list(trial.variants(labels, ev * 0, v, mask))


def test_transition_statistics_and_identical_baseline():
    def j(*vals):
        return audit.joint(*[np.array(x, dtype="u1") for x in vals])

    ec = j([0, 3, 1, 7], [1, 1, 1, 7], [3, 3, 0, 7])
    out = j([1, 1, 4, 1], [1, 1, 1, 1], [3, 3, 3, 1])
    tables = dict(EC=ec, outside=out, E=ec + out)
    prior = {
        k: dict(product=dict(confusion_ref_by_prediction=t.sum(2)))
        for k, t in tables.items()
    }
    r = audit.reconcile(tables, prior)
    assert r["EC"]["reference"] == 3 and r["EC"]["no_reference_changed"] == 1
    assert r["EC"]["changes_by_reference"][0] == [0, 1, 0]
    assert r["E"]["net_agreement"] == -2
    assert r["E"]["loss_to_unknown"] == 1 and r["E"]["loss_to_conflict"] == 2
    assert r["E"]["agreement_after"] == 3 and r["E"]["agreement_before"] == 5
    with pytest.raises(ValueError, match="regions"):
        audit.reconcile(dict(tables, E=ec), prior)
    prior["EC"]["product"]["confusion_ref_by_prediction"][0, 1] = 2
    with pytest.raises(ValueError, match="validation rays"):
        audit.reconcile(tables, prior)
    with pytest.raises(ValueError):
        j([8], [1], [1])
    with pytest.raises(ValueError):
        j([3], [1, 2], [3])


def test_paired_photo_keeps_ambiguity_and_excludes_unpaired():
    points = [dict(id=i, face=i, core=i + 1) for i in range(5)]
    records = [
        dict(id=i, reading=x, pair=bool(x))
        for i, x in enumerate(("tree", "roof", "wall", "unclear", None))
    ]
    args = [np.arange(1, 6), np.ones(5, dtype=int), dict(ft=np.array([3, 1, 3, 0, 1]))]
    r = audit.compare_pairs(points, records, *args)["ft"]
    assert r["tree"]["tree"] == 1 and r["building"]["building"] == 1
    assert r["building"]["tree"] == 1 and r["unclear"]["unknown"] == 1
    with pytest.raises(ValueError):
        audit.compare_pairs(points, records[::-1], *args)
    with pytest.raises(ValueError):
        audit.compare_pairs(points, records[:-1], *args)
    points[-1]["face"] = -1
    with pytest.raises(ValueError):
        audit.compare_pairs(points, records, *args)
