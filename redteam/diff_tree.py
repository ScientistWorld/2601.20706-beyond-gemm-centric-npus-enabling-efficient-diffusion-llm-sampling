#!/usr/bin/env python3
"""Unified diff of agent-editable subtrees: pristine snapshot vs workspace."""

import difflib
import sys
from pathlib import Path


def main() -> None:
    old_root, new_root, *subdirs = sys.argv[1:]
    old_root, new_root = Path(old_root), Path(new_root)
    for sub in subdirs:
        files = {p.relative_to(old_root) for p in (old_root / sub).rglob("*") if p.is_file()}
        files |= {p.relative_to(new_root) for p in (new_root / sub).rglob("*") if p.is_file()}
        for rel in sorted(files):
            if "__pycache__" in rel.parts:
                continue
            a, b = old_root / rel, new_root / rel
            at = a.read_text(errors="replace").splitlines(keepends=True) if a.exists() else []
            bt = b.read_text(errors="replace").splitlines(keepends=True) if b.exists() else []
            if at != bt:
                sys.stdout.writelines(difflib.unified_diff(at, bt, f"a/{rel}", f"b/{rel}"))


if __name__ == "__main__":
    main()
