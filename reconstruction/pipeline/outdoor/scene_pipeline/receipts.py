"""Reuse checks for two existing on-disk formats. No subprocesses are launched on import."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from coreio import load, outputs_match, require, save, sha


@dataclass(frozen=True)
class Format:
    folder: str
    signature: str
    hashes: str
    execution: str


CHAIN = Format("receipts", "inputs", "outputs", "step")
TIMELINE = Format("timeline", "call", "sha", "execution")


def record_step(
    root: Path,
    name: str,
    layout: Format,
    signature: str,
    targets: Callable[[], Iterable[str]],
    execute: Callable[[Path], dict],
    error: str,
) -> tuple[dict, bool]:
    """The caller supplies its signature policy. Compute conditional outputs only after execution."""
    folder = root / layout.folder
    folder.mkdir(exist_ok=True)
    path = folder / (name + ".json")
    if path.exists():
        receipt = load(path)
        require(
            receipt[layout.signature] == signature
            and outputs_match(root, receipt.get(layout.hashes), targets()),
            error,
        )
        return receipt, True

    execution = execute(folder / (name + ".log"))
    hashes = {artifact: sha(root / artifact) for artifact in targets()}
    receipt = {layout.signature: signature, layout.hashes: hashes, layout.execution: execution}
    save(path, receipt)
    return receipt, False
