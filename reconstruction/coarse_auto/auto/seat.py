"""Simultaneous grade-constrained seating on candidate parking surfaces.
All axes stay rigid. The 12–16 m evaluation annulus and withheld masks are never read here.
"""

import copy
import itertools
import multiprocessing as mp
from functools import lru_cache

import numpy as np
import shapely as sh
from contact import closed, collide, fast, groups, inspect, set_slope, slope0, tri_car
from grade import apply_parking, s, unmodified_faces, unmodified_terrain
from scene import cars, dump, housing, load, mesh, obj, oldmesh, world
from scipy.stats import qmc
from silhouettes import move, outline, propose_xy, split
from surface import Surface


def projection(n, g, budget):
    # For min clearance translated to zero, the maximum is at most B iff every pair satisfies (w_i - w_j) <= B.
    # The minimizer of ||delta|| on their intersection is origin, a normal projection or a corner.
    a, b = np.where(~np.eye(4, dtype=bool))
    U = n[a] - n[b]
    V = budget - (g[a] - g[b])
    Y = np.zeros((13, 2))
    Y[1:] = U * (V / (U * U).sum(1))[:, None]
    i, j = np.triu_indices(len(U), 1)
    det = U[i, 0] * U[j, 1] - U[i, 1] * U[j, 0]
    good = abs(det) > 1e-6
    i = i[good]
    j = j[good]
    det = det[good]
    Q = np.c_[V[i] * U[j, 1] - U[i, 1] * V[j], U[i, 0] * V[j] - U[j, 0] * V[i]] / det[:, None]
    Y = np.concatenate([Y, Q])
    Y = Y[(Y @ U.T <= V + 1e-7).all(1)]
    if not len(Y):
        return
    return Y[np.argmin((Y * Y).sum(1))]


def photo(k, M, fit):
    return np.array([outline(s, k, M, r) for r in fit])


def score(t, prior, w, M, arm):
    a = np.linalg.norm(slope0(t) - prior)
    delta = t[:3, 3] - M[:3, 3]
    yaw = abs(np.arctan2(t[1, 0], t[0, 0]) - np.arctan2(M[1, 0], M[0, 0]))
    yaw = abs((yaw + np.pi) % (2 * np.pi) - np.pi)
    return (
        2.95 * a
        + 1.32 * max(w)
        + 0.72 * w.mean()
        + 1.75 * max(0, max(w) - 0.025)
        + 0.06 * np.linalg.norm(delta[:2])
        + 0.045 * abs(delta[2])
        + 0.14 * yaw
        + 0.003 * (arm != "base")
        + 0.009 * (arm == "upper")
        + 28 * max(0, max(w) - 0.057)
    )


@lru_cache(None)
def fields():
    return load("platform.json"), dict(np.load("platform.npz"))


def validate(S, k, Q):
    x = inspect(S, s, k, Q)
    if any(t["cross"] for t in x["wheels"] + [x["body"]]):
        return
    if any(
        t["d"] is None or abs(t["d"]) > 0.145
        for a in x["wheels"]
        for t in [a["nominal"], *a["ends"]]
    ):
        return
    return x


def options(k):
    stats, fields0 = fields()
    ref = unmodified_terrain(s)
    S = copy.copy(ref)
    S.t = S.t.copy()
    r = stats[k]
    trend0 = r.get("trend")
    M = obj(s, k)[2]
    valid = trend0 and trend0["applicable"]
    prior = np.array(trend0["beta"][:2]) if valid else np.zeros(2)
    fit, _ = split(s, k)
    origin = photo(k, M, fit)
    proposal = propose_xy(s, k, M, xymax=0.14)
    arms = ["base"] + (
        ["full", "half", "apron", "screen", "firm", "level", "upper"]
        if k + "_idx" in fields0
        else []
    )
    ids = fields0.get(k + "_idx", np.empty(0, int))
    old = inspect(ref, s, k, M)
    ref_ok = sum(a["covered"] > 0.999999 for a in old["wheels"])

    def apply(arm):
        S.t.reshape(-1, 3)[ids, 2] = (
            ref.t.reshape(-1, 3)[ids, 2] if arm == "base" else fields0[k + "_" + arm]
        )

    def candidates(Q, arm):
        n = world(groups(s, k)[2], Q)[:, :2] - Q[:2, 3]
        A = np.linalg.pinv(np.c_[n, np.ones(4)])[:2]

        def offer(beta):
            if np.linalg.norm(beta) > 0.16:
                return
            t = set_slope(Q, beta)
            g, ok, _ = fast(S, s, k, t)
            if not np.isfinite(g).all():
                return
            lift = max(0.003 - min(g[:4]), 0.007 - g[-1])
            t[2, 3] += lift
            w = g[:4] + lift
            if abs(t[2, 3] - M[2, 3]) < 0.32 and max(w) < 0.15:
                cost = score(t, prior, w, M, arm)
                pool.append((cost, t, arm, w, ok[:4].sum()))
            return w

        w = offer(prior)
        if w is None:
            return
        b = prior.copy()
        for i in range(3):
            b = b - A @ w
            w = offer(b)
            if w is None:
                return
            if np.linalg.norm(A @ w) < 0.00035:
                break
        # Project the local trend into a continuum of feasible four-tyre tilt intervals.
        for lim in [0.0116, 0.023, 0.039, 0.0545]:
            a = projection(n, w - n @ (b - prior), lim)
            if a is not None:
                offer(prior + a)
        if max(w) > 0.053:
            for step in (0.012, 0.027):
                for off in np.eye(2):
                    offer(b + step * off)
                    offer(b - step * off)

    def pick():
        nonlocal tested
        chosen = None
        for cost, t, arm, g, ns in sorted(pool, key=lambda a: a[0] - 0.007 * a[-1]):
            if chosen and cost > chosen["score"] + 0.045:
                break
            if tested > 100 and chosen:
                break
            key0 = tuple(t.round(6).ravel()) + (arm,)
            if key0 in seen:
                continue
            seen.add(key0)
            tested += 1
            if max(g) > 0.0595 and chosen and max(chosen["gaps"]) < 0.0595:
                continue
            apply(arm)
            # Fast photo comparison for plausible poses only.
            gain = photo(k, t, fit) - origin if fit else np.empty(0)
            delta = float(np.mean(gain)) if fit else 0.0
            if fit and (min(gain) < -0.048 or delta < -0.02):
                continue
            if np.linalg.norm(t[:2, 3] - M[:2, 3]) > 0.11 and (
                delta < -0.005 or np.linalg.norm(t[:2, 3] - M[:2, 3]) > 0.235
            ):
                continue
            row = validate(S, k, t)
            if row is None:
                continue
            supported = sum(w["covered"] > 0.999999 for w in row["wheels"])
            off = sum(w["off"] is not None for w in row["wheels"])
            loss = (
                cost
                + 0.032 * max(0, ref_ok - supported)
                - 0.008 * supported
                - 0.006 * off
                - 0.5 * min(0.035, delta)
            )
            if chosen and loss >= chosen["score"]:
                continue
            if np.linalg.norm(t[:2, 3] - M[:2, 3]) > 0.001:
                V = tri_car(s, k, t)
                if any(
                    collide(V, tri_car(s, u, obj(s, u)[2]))
                    for u in cars(s, True)
                    if k != u and np.linalg.norm(t[:2, 3] - obj(s, u)[2][:2, 3]) < 9
                ):
                    continue
                if any(collide(V, v[f]) for h in housing(s) for v, f in [mesh(s, h)]):
                    continue
            chosen = dict(
                M=t,
                arm=arm,
                gaps=g,
                supported=supported,
                prior=prior,
                has_prior=bool(valid),
                score=loss,
                training_gain=delta,
            )
        return chosen

    pool = []
    tested = 0
    seen = set()
    for arm in arms:
        apply(arm)
        candidates(M, arm)
        if proposal is not None:
            candidates(move(M, proposal), arm)
    best = pick()
    if not best or max(best["gaps"]) > 0.045 or np.linalg.norm(slope0(best["M"]) - prior) > 0.018:
        count = 139 if not best or max(best["gaps"]) > 0.052 else 12
        draws = qmc.Halton(3, scramble=True, seed=178).random(count) * 2 - 1
        pool = []
        tested = 0
        if fit:
            for arm in arms:
                apply(arm)
                for a, b, c in draws:
                    candidates(move(M, [*(M[:2, :2] @ [0.215 * a, 0.17 * b]), 3.8 * c]), arm)
            other = pick()
            if other and (best is None or other["score"] < best["score"]):
                best = other
    if best and max(best["gaps"]) > 0.057:
        # Refine only the remaining difficult poses. No support height is a free parameter.
        from scipy.optimize import minimize

        origin0 = best["M"]
        b0 = slope0(origin0)
        pool = []
        tested = 0
        for arm in arms:
            apply(arm)

            def evaluate(u):
                t = set_slope(move(origin0, [u[0], u[1], u[2] * 15]), b0 + u[3:] * 0.25)
                xy = np.linalg.norm(t[:2, 3] - M[:2, 3])
                if xy > 0.235 or np.linalg.norm(slope0(t)) > 0.16:
                    return 2 + xy
                yaw = abs(
                    np.arctan2(
                        np.cross(np.r_[t[:2, 0], 0], np.r_[M[:2, 0], 0])[2], M[:2, 0] @ t[:2, 0]
                    )
                )
                if yaw > np.deg2rad(4.5):
                    return 3 + yaw
                g, ok, _ = fast(S, s, k, t)
                if not np.isfinite(g).all():
                    return 4.0
                lift = max(0.003 - min(g[:4]), 0.007 - g[-1])
                t[2, 3] += lift
                w = g[:4] + lift
                cost = score(t, prior, w, M, arm)
                if abs(t[2, 3] - M[2, 3]) < 0.32 and max(w) < 0.08:
                    pool.append((cost, t, arm, w, ok[:4].sum()))
                return cost

            simplex = np.r_[np.zeros((1, 5)), np.diag([0.025, 0.025, 0.035, 0.03, 0.03])]
            minimize(
                evaluate,
                np.zeros(5),
                method="Nelder-Mead",
                options={
                    "maxiter": 140,
                    "initial_simplex": simplex,
                    "fatol": 0.0001,
                    "xatol": 0.00025,
                },
            )
        other = pick()
        if other and other["score"] < best["score"]:
            best = other
    if not best:
        best = dict(
            M=M,
            arm="base",
            gaps=[x["all"]["minimum"] if x["all"] else None for x in old["wheels"]],
            review="no admissible rigid fit",
            prior=prior,
        )
    print(
        "pose",
        k,
        best["arm"],
        np.round(np.asarray(best["gaps"], float), 4),
        best.get("review", ""),
        flush=True,
    )
    return k, best


def resolve_pairs(poses, S):
    # A pair that intersects under the independently selected poses must be jointly re-evaluated.
    # Use fitting masks, not any held-out views, for both members. Preserve all other instances.
    pairlog = []

    def footprint(k, M):
        return sh.MultiPoint(world(obj(s, k)[0], M)[:, :2]).convex_hull

    def colliding(k, h):
        A = poses[k]["M"]
        B = poses[h]["M"]
        return np.linalg.norm(A[:2, 3] - B[:2, 3]) < 10 and collide(
            tri_car(s, k, A), tri_car(s, h, B)
        )

    for k, h in itertools.combinations(sorted(poses), 2):
        if not colliding(k, h):
            continue
        both = {}
        for u in (k, h):
            M = poses[u]["M"]
            fit = split(s, u)[0]
            p0 = photo(u, M, fit)
            dir = M[:2, 3] - poses[h if u == k else k]["M"][:2, 3]
            dir /= max(0.0001, np.linalg.norm(dir))
            prop = propose_xy(s, u, M)
            steps = [np.zeros(3)] + [np.r_[dir * v, 0] for v in [0.06, 0.105, 0.16]]
            if prop is not None:
                prop[:2] *= min(1, 0.24 / max(0.0001, np.linalg.norm(prop[:2])))
                steps.extend([v * prop for v in [0.25, 0.5, 0.75, 1.0]])
            choices = []
            for step in steps:
                t = move(M, step)
                w, _, _ = fast(S, s, u, t)
                if not np.isfinite(w).all():
                    continue
                x = world(groups(s, u)[2], t)[:, :2] - t[:2, 3]
                beta = slope0(t)
                for _ in range(3):
                    beta = beta - np.linalg.lstsq(np.c_[x, np.ones(4)], w[:4], rcond=None)[0][:2]
                    if np.linalg.norm(beta) > 0.16:
                        break
                    t = set_slope(t, beta)
                    w, _, _ = fast(S, s, u, t)
                    if not np.isfinite(w).all():
                        break
                    dz = max(0.003 - min(w[:4]), 0.007 - w[4])
                    z = t.copy()
                    z[2, 3] += dz
                    g = w[:4] + dz
                    if (
                        max(g) > 0.0595
                        or validate(S, u, z) is None
                        or abs(z[2, 3] - obj(s, u)[2][2, 3]) > 0.32
                    ):
                        continue
                    diff = photo(u, z, fit) - p0
                    if len(diff) and (np.mean(diff) < -0.012 or min(diff) < -0.05):
                        continue
                    if any(
                        collide(tri_car(s, u, z), tri_car(s, v, q["M"]))
                        for v, q in poses.items()
                        if v not in (k, h) and np.linalg.norm(z[:2, 3] - q["M"][:2, 3]) < 9
                    ):
                        continue
                    if any(
                        collide(tri_car(s, u, z), v[f]) for l in housing(s) for v, f in [mesh(s, l)]
                    ):
                        continue
                    score0 = (
                        (np.mean(diff) if len(diff) else 0)
                        - 0.2 * max(g)
                        - 0.07 * np.linalg.norm(slope0(z) - poses[u]["prior"])
                        - 0.018 * np.linalg.norm(step[:2])
                    )
                    choices.append((score0, footprint(u, z), z, g))
            both[u] = choices
        room = []
        for a, b in itertools.product(both[k], both[h]):
            gap = a[1].distance(b[1])
            if gap > 0.065:
                room.append((a[0] + b[0] + 0.055 * min(gap, 0.2), gap, a, b))
        log = dict(keys=[k, h], offers=len(room))
        if room:
            _, gap, a, b = max(room, key=lambda x: x[0])
            for who, r in [(k, a), (h, b)]:
                poses[who].update(M=r[2], final_gaps=r[3], joint=True)
            log.update(clearance=gap)
        else:
            log.update(review="no nonintersecting admissible poses")
        pairlog.append(log)
    dump("joint_poses.json", pairlog)


def run():
    if cars(s):
        # Materialize immutable inputs before workers fork. No shared zip reader or global RNG.
        oldmesh(s)
        unmodified_faces(s)
        unmodified_terrain(s)
        fields()
        closed()
        for k in cars(s):
            split(s, k)
            groups(s, k)
        with mp.get_context("fork").Pool(min(5, len(cars(s)))) as pool0:
            poses = dict(pool0.imap(options, cars(s)))
        D = apply_parking(s, {k: r["arm"] for k, r in poses.items()})
        S = Surface(s, F=D)
        for k, r in poses.items():
            M = np.array(r["M"])
            g, ok, _ = fast(S, s, k, M)
            if not np.isfinite(g).all():
                r["review"] = "no full ground reference"
                continue
            dz = max(0.003 - min(g[:4]), 0.007 - g[4])
            if abs(dz) > 0.00001:
                M[2, 3] += dz
                r["M"] = M
                r["final_vertical_correction"] = dz
            r["final_gaps"] = g[:4] + dz
            if validate(S, k, M) is None:
                r["review"] = "final adjacency"
        resolve_pairs(poses, S)
    else:
        poses = {}
        D = unmodified_faces(s)
        dump("joint_poses.json", [])
    dump("placements.json", poses)
    np.savez_compressed("seated.npz", **D)


if __name__ == "__main__":
    run()
