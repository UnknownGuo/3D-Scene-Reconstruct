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


def successful(execution, *, command=True):
    """Only an integer zero denotes command success. A non-command callback
    may instead return its own nonempty metadata without a process status.
    """
    if not isinstance(execution, dict) or not execution:
        return False
    if command or "cmd" in execution or "exit" in execution:
        return type(execution.get("exit")) is int and execution["exit"] == 0
    return True


def record_step(
    root: Path,
    name: str,
    layout: Format,
    signature: str,
    targets: Callable[[], Iterable[str]],
    execute: Callable[[Path], dict],
    error: str,
    *,
    command: bool = False,
) -> tuple[dict, bool]:
    """The caller supplies its signature policy. Compute conditional outputs only after execution."""
    folder = root / layout.folder
    folder.mkdir(exist_ok=True)
    path = folder / (name + ".json")
    if path.exists():
        receipt = load(path)
        require(
            isinstance(receipt, dict)
            and receipt.get(layout.signature) == signature
            and successful(receipt.get(layout.execution), command=command)
            and outputs_match(root, receipt.get(layout.hashes), targets()),
            error,
        )
        return receipt, True

    execution = execute(folder / (name + ".log"))
    require(successful(execution, command=command), error)
    hashes = {artifact: sha(root / artifact) for artifact in targets()}
    receipt = {layout.signature: signature, layout.hashes: hashes, layout.execution: execution}
    save(path, receipt)
    return receipt, False
