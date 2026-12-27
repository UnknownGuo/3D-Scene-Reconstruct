"""Bind the frozen promotions and unchanged fallbacks to the delivered meshes."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from core import P, load, req, save, sha, sites

batch = Path(__file__).resolve().parents[1]
source = P / "buildings/final4h/lod22"


def run():
    rows = []
    groups = defaultdict(list)
    for site in sites:
        folder = batch / "release/extracted" / site
        base, final = (load(folder / tag / "rt/manifest.json") for tag in ("stage1", "stage2"))
        before = {q["id"]:q for q in base["objects"]}
        after = {q["id"]:q for q in final["objects"]}
        req(before.keys() == after.keys(), f"unexpected object membership {site}")
        promoted = set(final["building_updates"])
        decisions = load(source / site / "decisions.json")["decisions"]
        req({q["id"] for q in decisions if q["replace"]} == promoted, f"promotion membership {site}")
        for uid in set(before)-promoted:
            b, a = before[uid], after[uid]
            req(all(b[k] == a[k] for k in ("xyz_sha256", "tri_sha256", "face_labels_sha256",
                                           "kind", "mesh", "material")),
                (site, uid, "unchanged entity geometry or material"))
        for r in decisions:
            uid = r["id"]
            review = Path(r["review"])
            req(sha(review) == r["review_sha"], (site,uid,"source model assessment"))
            original = load(review)
            req(original["id"] == uid and original["site"] == site, (site,uid,"assessment identity"))
            entry = dict(site=site, id=uid, promoted=r["replace"], reasons=r["reasons"],
                         engineering_reference="frozen modeling evidence")
            if r["replace"]:
                req(sha(source/site/f"{uid}.npz") == r["sha256"], (site,uid,"decision asset"))
                eligible = [o for o in original["trials"] if o["mode"] == r["mode"]
                            and o["method"] == r["method"] and o.get("eligible")]
                req(len(eligible) == 1, (site,uid,"one accepted trial"))
                fit = eligible[0]
                entry.update(method=r["method"], noise_m=fit["measured_noise_m"], stats={})
                for k in ("overall","roof","wall"):
                    b, a = (v[k] for v in (original["base"], fit["measured"]))
                    req(b["n"] == a["n"], (site,uid,k,"sample denominator"))
                    entry["stats"][k] = dict(before=b, after=a)
                groups[(site,r["method"])].append(entry)
            rows.append(entry)
    accepted = [r for r in rows if r["promoted"]]
    summary = {}
    for (site,method), members in groups.items():
        result = {}
        for k in ("overall","roof","wall"):
            q = [m["stats"][k] for m in members if m["stats"][k]["before"]["n"] > 0]
            pairs = np.asarray([[d["before"]["mean_clipped_1m"],d["after"]["mean_clipped_1m"]]
                                for d in q], dtype=float)
            result[k] = dict(scored=len(q), unscored=len(members)-len(q), pooled_observations=sum(d["before"]["n"] for d in q),
                equal_building_median_m=np.median(pairs, axis=0) if len(q) else None,
                equal_building_p90_m=np.percentile(pairs, 90, axis=0) if len(q) else None)
        summary[f"{site}/{method}"] = result
    better = [r for r in accepted if r["stats"]["overall"]["after"]["mean_clipped_1m"] <
                                     r["stats"]["overall"]["before"]["mean_clipped_1m"]]
    save(batch / "evidence/stage2_decisions.json", dict(rows=rows, groups=summary,
         total=len(rows), promoted=len(accepted), lower_mean=len(better),
         source="development model-side fixed observations, no sealed or independent data"))
    print(len(rows), len(accepted), len(better), len(summary))


if __name__ == "__main__":
    run()
