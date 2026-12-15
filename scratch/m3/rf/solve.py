"""Deterministic single-link Sionna RT controls with per-link provenance."""

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
from scratch.m3.train_workspace import digest


def load_json(p):
    return json.loads(p.read_text())


def publish(p, r):
    temp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(r, allow_nan=False, sort_keys=True) + "\n")
    temp.replace(p)


def power_metrics(real, imag, tau, valid, interactions):
    a, b, t, valid = [
        np.asarray(v, dtype=d).reshape(-1)
        for v, d in zip((real, imag, tau, valid), (float, float, float, bool))
    ]
    if not len(a) == len(b) == len(t) == len(valid) or interactions.shape[-1] != len(t):
        raise ValueError("inconsistent path shapes")
    if not (
        np.isfinite(a[valid]).all()
        and np.isfinite(b[valid]).all()
        and np.isfinite(t[valid]).all()
        and (t[valid] >= 0).all()
    ):
        raise ValueError("nonphysical valid path")
    power = np.where(valid, a * a + b * b, 0.0)
    ids = np.flatnonzero(power > 0)
    total = float(power.sum())
    if not np.isfinite(total):
        raise ValueError("invalid link power")
    los = False
    loss = mean = rms = None
    direct = 0.0
    if total:
        direct_paths = (interactions.reshape(-1, len(t))[:, ids] == 0).all(axis=0)
        los = bool(direct_paths.any())
        direct = float(power[ids[direct_paths]].sum())
        delay = t[ids] * 1e9
        weight = power[ids] / total
        mean = float(weight @ delay)
        rms = float(np.sqrt(weight @ ((delay - mean) ** 2)))
        loss = float(-10 * np.log10(total))
    return dict(
        valid=int(valid.sum()),
        positive=len(ids),
        gain=total,
        pl_db=loss,
        mean_delay_ns=mean,
        ds_ns=rms,
        los=los,
        direct_gain=direct,
        outage=not bool(total),
    ), power


def bound_files(root, scene, cases):
    files = {}

    def add(name, h):
        p = (root / name).resolve()
        if not p.is_relative_to(root.resolve()):
            raise ValueError("invalid layer path")
        if name in files:
            if h != files[name]:
                raise ValueError("conflicting assets")
        elif digest(p) != h:
            raise ValueError("changed layer " + name)
        files[name] = h

    for key in cases:
        spec = scene["scenarios"][key]
        add(spec["path"], spec["sha256"])
        for item in spec["objects"].values():
            a = scene["registry"][item["layer"]]
            add(a["file"], a["sha256"])
            if "indices" in a:
                add(a["indices"], a["indices_sha256"])
    return files


def verify_link(link, source, split):
    key = link["band"], link["second"]
    r = source[key]
    if (
        r["split"] != split
        or r["rt_eligible"] != "True"
        or r["clipped"] != "False"
        or r["valid_sec"] != "True"
        or r["tx_rx_segment_in_E_geometry"] != "True"
    ):
        raise ValueError("invalid or held-out selection")
    for kind in ("tx", "rx"):
        xyz = np.array([float(r[f"{kind}_{k}_m"]) for k in "xyz"])
        if not np.isfinite(xyz).all() or not np.array_equal(xyz, link[kind]):
            raise ValueError("changed survey position")
    return key


def queue(flights, support, scene):
    table = flights / "samples_all.csv"
    meta = load_json(flights / "metadata.json")["outputs"]
    observations = load_json(support)
    if (
        meta["samples_all.csv_sha256"] != digest(table)
        or observations["inputs"][table.name] != digest(table)
        or observations["mesh_digest"] != scene["mesh_digest"]
        or observations["inputs"]["mesh_manifest.json"] != scene["binding"]["manifest"]
    ):
        raise ValueError("wrong flight table or survey surface")
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    source = {(float(r["freq_GHz"]), int(r["second"])): r for r in rows}
    if len(source) != len(rows):
        raise ValueError("duplicate time key")
    links = observations["links"]
    keys = [verify_link(link, source, "development") for link in links]
    if (
        len(keys) != len(set(keys))
        or len(keys) != 36
        or any(sum(k[0] == band for k in keys) != 12 for band in [1.35, 3.2, 4.9])
    ):
        raise ValueError("expected all 36 development links")
    return links


def make_scene(root, info, key, srt, first):
    case = info["scenarios"][key]
    s = srt.load_scene(str((root / case["path"]).resolve()), merge_shapes=False)
    materials = case["materials"]
    if set(s.objects) != {"sm_" + k for k in case["objects"]} or set(
        s.radio_materials
    ) != set(materials):
        raise ValueError("Sionna scene structure mismatch")
    for name, mat in s.radio_materials.items():
        spec = materials[name]
        if not np.isclose(np.asarray(mat.thickness).item(), spec["thickness_m"]):
            raise ValueError("thickness changed")
        if "itu" in spec:
            if mat.itu_type != spec["itu"]:
                raise ValueError("wrong ITU material")
        else:
            for k in ("relative_permittivity", "conductivity"):
                if not np.isclose(np.asarray(getattr(mat, k)).item(), spec[k]):
                    raise ValueError("wrong dielectric")
    objects = {}
    for name, member in case["objects"].items():
        obj = s.objects["sm_" + name]
        layer = member["layer"]
        rec = info["registry"][layer]
        if (
            obj.radio_material.name != "slot_" + name
            or obj.mi_mesh.face_count() != rec["faces"]
            or obj.mi_mesh.vertex_count() != rec["vertices"]
        ):
            raise ValueError("object/material or geometry drift " + name)
        ids = (
            np.load(root / rec["indices"], mmap_mode="r") if "indices" in rec else None
        )
        objects[int(np.asarray(obj.object_id).item())] = (layer, rec["faces"], ids)
    if len(objects) != len(case["objects"]):
        raise ValueError("duplicate object IDs")
    arr = srt.PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V",
    )
    s.tx_array = s.rx_array = arr
    s.add(srt.Transmitter("Tx", position=first["tx"]))
    s.add(srt.Receiver("Rx", position=first["rx"]))
    return s, objects


def trace(world, objects, solver, link, parameters, seed, keep=8):
    freq = link["band"] * 1e9
    world.frequency = freq
    for name in ("Tx", "Rx"):
        loc = np.asarray(link[name.lower()], dtype=float)
        world.get(name).position = loc.tolist()
        if not np.allclose(
            np.asarray(world.get(name).position).ravel(), loc, rtol=0, atol=5e-5
        ):
            raise ValueError("solver endpoint mismatch")
    if not np.isclose(float(np.asarray(world.frequency).item()), freq, rtol=1e-7):
        raise ValueError("wrong frequency")
    result = solver(world, seed=seed, **parameters)
    tau = np.array(result.tau).reshape(-1)
    events = np.asarray(result.interactions)
    output, gain = power_metrics(result.a[0], result.a[1], tau, result.valid, events)
    result_paths = []
    if output["positive"] and keep:
        obj, tri, evt = [
            np.asarray(v).reshape(-1, len(gain))
            for v in (result.objects, result.primitives, events)
        ]
        loc = np.asarray(result.vertices).reshape(-1, len(gain), 3)
        for p in np.argsort(-gain, kind="stable")[: min(keep, output["positive"])]:
            paths = []
            for d, event in enumerate(evt[:, p]):
                if not event:
                    continue
                name, n, ids = objects[int(obj[d, p])]
                primitive = int(tri[d, p])
                if primitive >= n or primitive < 0:
                    raise ValueError("primitive out of range")
                paths.append(
                    dict(
                        event=int(event),
                        layer=name,
                        primitive=primitive,
                        face=None if ids is None else int(ids[primitive]),
                        xyz_m=loc[d, p].astype(float).round(4).tolist(),
                    )
                )
            result_paths.append(
                dict(gain=float(gain[p]), delay_ns=float(tau[p] * 1.0e9), hits=paths)
            )
    return dict(
        output,
        band=link["band"],
        second=link["second"],
        tx=link["tx"],
        rx=link["rx"],
        support=link.get("support"),
        paths=result_paths,
    )


def start():
    import mitsuba as mi

    mi.set_variant("llvm_ad_mono_polarized")
    import sionna.rt as srt

    return srt


def batch(root, info, cases, links, params, seeds, out, binding, keep=8):
    import fcntl

    srt = start()
    import drjit as dr

    out.mkdir(parents=True, exist_ok=True)
    fd = (out / "lock").open("a")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (
        not links
        or not cases
        or not seeds
        or len(set(cases)) != len(cases)
        or len(set(seeds)) != len(seeds)
        or min(seeds) < 0
    ):
        raise ValueError("bad queue")
    binding = dict(
        binding,
        scene=digest(root / "scene.json"),
        code=digest(Path(__file__)),
        files=bound_files(root, info, cases),
        parameters=params,
        cases=cases,
        seeds=seeds,
        sionna=srt.__version__,
        keep=keep,
        links=[
            {k: p[k] for k in ("band", "second", "tx", "rx", "support") if k in p}
            for p in links
        ],
    )
    plan = out / "binding.json"
    if plan.exists() and load_json(plan) != binding:
        raise ValueError("solver binding changed")
    if not plan.exists():
        publish(plan, binding)
    expected = digest(plan)
    completed = []
    for key in cases:
        if not key.isidentifier():
            raise ValueError("bad case name")
        world = None
        for seed in seeds:
            marker = out / f"{key}_{seed}.json"
            if marker.exists():
                prev = load_json(marker)
                rec = load_json(out / f"{key}_{seed}.receipt")
                if (
                    rec["sha256"] != digest(marker)
                    or rec["binding"] != expected
                    or prev["seed"] != seed
                    or prev["key"] != key
                    or len(prev["rows"]) != len(links)
                ):
                    raise ValueError("invalid previous run")
                completed.append(rec)
                continue
            t0 = time.perf_counter()
            if world is None:
                world, objects = make_scene(root, info, key, srt, links[0])
                solver = srt.PathSolver(deterministic=True)
            rows = []
            for i, link in enumerate(links):
                rows.append(trace(world, objects, solver, link, params, seed, keep))
                if (i + 1) % 100 == 0:
                    print(key, seed, i + 1, len(links), flush=True)
            seconds = time.perf_counter() - t0
            publish(
                marker,
                dict(binding=expected, key=key, seed=seed, rows=rows, seconds=seconds),
            )
            rec = dict(file=marker.name, binding=expected, sha256=digest(marker))
            publish(out / f"{key}_{seed}.receipt", rec)
            completed.append(rec)
            print(
                key,
                seed,
                len(rows),
                "positive",
                sum(not r["outage"] for r in rows),
                "LoS",
                sum(r["los"] for r in rows),
                "s",
                round(seconds, 2),
                flush=True,
            )
        del world
        gc.collect()
        dr.flush_malloc_cache()
    if (
        bound_files(root, info, cases) != binding["files"]
        or digest(root / "scene.json") != binding["scene"]
    ):
        raise ValueError("changed RF scene during calculation")
    publish(out / "complete.json", dict(binding=expected, receipts=completed))
    fd.close()


def run(root, flights, support, options, out, seeds, cases):
    info = load_json(root / "scene.json")
    links = queue(flights, support, info)
    if cases is None:
        cases = list(info["scenarios"])
    batch(
        root,
        info,
        cases,
        links,
        load_json(options),
        seeds,
        out,
        dict(
            phase="M3_development",
            flights=digest(flights / "samples_all.csv"),
            support=digest(support),
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "flights", "support", "options", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    ap.add_argument("--cases", nargs="+")
    run(**vars(ap.parse_args()))
