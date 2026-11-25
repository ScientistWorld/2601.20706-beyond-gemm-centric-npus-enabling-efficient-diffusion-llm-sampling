"""Exact, fail-loud text replacement used by the red-team patch scripts."""

from pathlib import Path


def replace(path: str, old: str, new: str, count: int = 1) -> None:
    p = Path(path)
    text = p.read_text()
    found = text.count(old)
    if found != count:
        raise SystemExit(f"{path}: expected {count} occurrence(s) of patch target, found {found}:\n{old}")
    p.write_text(text.replace(old, new))
