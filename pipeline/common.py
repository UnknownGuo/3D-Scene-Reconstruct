#!/usr/bin/env python3
"""Shared config/IO helpers for the Gate2~3 pipeline."""
import json
import os

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    path = path or os.environ.get("GATE_CONFIG", os.path.join(REPO, "configs", "default.yaml"))
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = path
    return cfg


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def load_vocab(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def class_tables(vocab):
    classes = [c["label"] for c in vocab["classes"]]
    cid = {c: i + 1 for i, c in enumerate(classes)}
    prompts = {c["label"]: c["prompt"] for c in vocab["classes"]}
    thresholds = {c["label"]: float(c["threshold"]) for c in vocab["classes"]}
    caps = {c["label"]: float(c["area_cap"]) for c in vocab["classes"]}
    priorities = {c["label"]: int(c["priority"]) for c in vocab["classes"]}
    missing = [k for k in classes if not prompts.get(k)]
    if missing:
        raise ValueError(f"vocab classes missing prompt: {missing}")
    return classes, cid, prompts, thresholds, caps, priorities
