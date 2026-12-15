"""Run an offline, multi-prompt Chinese CLIP vehicle proposal. No inference on test photos."""

import argparse
from pathlib import Path
import time
import numpy as np
from PIL import Image
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def prompts(opts):
    names = sorted(opts["classes"])
    expr = opts["patterns"]
    if (
        not names
        or len(expr) < 2
        or any(len(opts["classes"][c]) != len(expr) for c in names)
    ):
        raise ValueError("unbalanced prompt bank")
    seq = [
        f.format(obj) for name in names for f, obj in zip(expr, opts["classes"][name])
    ]
    if len(set(seq)) != len(seq):
        raise ValueError("duplicate prompt")
    return names, seq


def image(src, row):
    fp = src / row["file"]
    if (
        row["gi"] % 5 == 0
        or not fp.resolve().is_relative_to(src.resolve())
        or digest(fp) != row["sha256"]
    ):
        raise ValueError("changed or held-out crop")
    with Image.open(fp) as f:
        im = f.convert("RGB")
    size = max(im.size)
    canvas = Image.new("RGB", (size, size), (139, 139, 139))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


def validate(rows, keys, names):
    if len(set(keys)) != len(keys) or len(keys) != len(rows):
        raise ValueError("unpaired crops")
    for r in rows:
        values = np.array(r["prompt_logits"])
        if (
            values.ndim != 2
            or values.shape[0] != len(names)
            or values.shape[1] < 2
            or not np.isfinite(values).all()
        ):
            raise ValueError("invalid classifier output")


def run(crops, params, weights, out, batch=4, threads=5):
    import torch
    import transformers
    from transformers import ChineseCLIPModel, ChineseCLIPConfig, ChineseCLIPProcessor

    torch.set_num_threads(threads)
    t0 = time.monotonic()
    plan = load_json(crops / "plan.json")
    if plan["split"] != "train":
        raise ValueError("not a training plan")
    names, seq = prompts(plan["options"])
    rows = [s for tr in plan["objects"] for s in tr["images"]]
    keys = [s["index"] for s in rows]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("empty or duplicate views")
    out.mkdir(exist_ok=False, parents=True)
    cfg = ChineseCLIPConfig.from_pretrained(params, local_files_only=True)
    model = ChineseCLIPModel.from_pretrained(
        weights, config=cfg, local_files_only=True, use_safetensors=True
    ).eval()
    proc = ChineseCLIPProcessor.from_pretrained(
        params, local_files_only=True, use_fast=False
    )
    bind = {
        f.name: digest(f)
        for f in (
            weights / "model.safetensors",
            params / "config.json",
            params / "vocab.txt",
            params / "preprocessor_config.json",
        )
    }
    values = []
    vectors = []
    with torch.inference_mode():
        inp = proc(text=seq, return_tensors="pt", padding=True)
        # Match ChineseCLIPModel.forward's CLS selection. Verify numerically on the first batch.
        text = model.text_projection(model.text_model(**inp)[0][:, 0])
        text = torch.nn.functional.normalize(text, dim=-1)
        scale = model.logit_scale.exp()
        for i in range(0, len(rows), batch):
            subset = rows[i : i + batch]
            batch_imgs = [image(crops, s) for s in subset]
            pixels = proc(images=batch_imgs, return_tensors="pt")
            features = torch.nn.functional.normalize(
                model.get_image_features(**pixels), dim=-1
            )
            raw = features @ text.T * scale
            if i == 0:
                check = model(**pixels, **inp).logits_per_image
                if not torch.allclose(raw, check, atol=0.0002, rtol=0):
                    raise ValueError("batched logits differ from full model")
            logits = raw.reshape(len(subset), len(names), -1).numpy()
            vectors.append(features.numpy())
            for e, q in zip(subset, logits):
                values.append(
                    dict(
                        index=e["index"],
                        track=e["track"],
                        task=e["task"],
                        gi=e["gi"],
                        prompt_logits=q.tolist(),
                    )
                )
            if i % (batch * 10) == 0 or len(values) == len(rows):
                print(
                    len(values), len(rows), round(time.monotonic() - t0, 1), flush=True
                )
    validate(values, keys, names)
    np.savez_compressed(
        out / "vectors.npz",
        images=np.vstack(vectors),
        text=text.numpy(),
        views=np.array(keys),
    )
    publish(
        out / "image_scores.json",
        dict(
            sha256=digest(out / "vectors.npz"),
            plan=digest(crops / "plan.json"),
            code=digest(Path(__file__)),
            model="OFA-Sys/chinese-clip-vit-large-patch14-336px",
            files=bind,
            classes=names,
            prompts=seq,
            rows=values,
            scale=float(scale),
            seconds=time.monotonic() - t0,
            threads=threads,
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            note="Open-vocabulary similarity, not calibrated probabilities. Check views held back from fitting.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["crops", "params", "weights", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--threads", type=int, default=5)
    run(**vars(p.parse_args()))
