"""Optional development controller. Hold a supported outline fixed when all free fits fail."""
import argparse
import tiled
from ring_candidate import compete
from tiled import (X, clone, competition, RetryTool, boundary, expansion, save, load,
                   mutable, fork, path_for, sha, require, exclusive)


def guarded(ev, vision, journal, out):
    check = clone(competition, analyze=compete)
    return check.shape_review(ev, RetryTool(ev, vision, journal, out), journal, out)


def using_fixed(out):
    path = out / "alternatives.json"
    return path.is_file() and "free_boundary" in load(path)


def outline_check(ev, body):
    proof = boundary(ev, body)
    return proof["passed"] and proof["changed_area"] <= 1e-5


def trim(ev, vision, journal, out, body):
    proposal = tiled.edge(ev, vision, journal, out, body)
    if proposal is body or not using_fixed(out):
        return proposal
    if not outline_check(ev, proposal):
        journal.note("cornice", "revert", reason="fixed footprint", safety_gate=False)
        return body
    step = expansion(ev, proposal)
    save(out / "cornice-multiview.json", step)
    if step["passed"]:
        return proposal
    journal.note("cornice", "revert", reason="training views conflict", safety_gate=False)
    return body


def release(q, ev, out, final, actions, texture=None):
    if using_fixed(out):
        require(outline_check(ev, final), "footprint changed after fixed proposal")
    return tiled.release(q, ev, out, final, actions, texture)


def signature():
    files = ["ring_candidate.py", "ring_agent.py", "STABLE_RING.md"]
    return {**tiled.stamp_files(), **{name: sha(X/name) for name in files}}


def run(a):
    dest = path_for(a.site, a.batch)
    with exclusive(dest, "agent"):
        mutable(dest)
        if a.parent:
            fork(path_for(a.site, a.parent), dest)
        path = dest / "tile-revision.json"
        if path.exists():
            require(load(path) == signature(), "use a fresh controller batch")
        else:
            require(not (dest/"agent").exists(), "do not replace an earlier agent")
            save(path, signature())
        handler = clone(tiled, roof=guarded, edge=trim, release=release)
        return handler.run_tiles(dest, a.subject)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("site")
    parser.add_argument("batch")
    parser.add_argument("subject", nargs="?")
    parser.add_argument("--parent")
    run(parser.parse_args())
