"""Colab: keep Part 4's results in Google Drive, so nothing is lost when a Colab session ends.

    python scripts/drive_sync.py restore DRIVE_DIR   # Drive -> here, at the start of a session (runs/, protocol/)
    python scripts/drive_sync.py mirror  DRIVE_DIR   # here -> Drive, once
    python scripts/drive_sync.py watch   DRIVE_DIR   # here -> Drive every 120 s, until the process is stopped

Large files that only matter on the GPU machine are not copied: final models, full training states and snapshots. A
run's resume.pt is copied (after a disconnect the run picks up from it, like on the Mac) and removed from Drive when
its run has finished. Copies go through a temporary name, so Drive never holds a half-written file.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

SUBDIRS = ("runs", "protocol")
SKIP_NAMES = {"final_model.pt", "final_state.pt"}
SKIP_DIRS = {"snapshots", "__pycache__"}
SKIP_SUFFIXES = (".part", ".sync-tmp", ".tmp")


def _wanted(rel: Path) -> bool:
    return (rel.name not in SKIP_NAMES and not any(p in SKIP_DIRS for p in rel.parts)
            and not rel.name.endswith(SKIP_SUFFIXES))


def _copy(src: Path, dst: Path) -> bool:
    """Copy when the destination is missing or differs in size or is older. True if copied."""
    s = src.stat()
    if dst.exists():
        d = dst.stat()
        if d.st_size == s.st_size and d.st_mtime >= s.st_mtime - 1:
            return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".sync-tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return True


def mirror(local: Path, drive: Path) -> int:
    n = 0
    for sub in SUBDIRS:
        L, D = local / sub, drive / sub
        if not L.exists():
            continue
        for p in L.rglob("*"):
            if p.is_file() and _wanted(p.relative_to(L)):
                try:
                    n += _copy(p, D / p.relative_to(L))
                except FileNotFoundError:  # removed while we looked (a finished run's resume.pt)
                    pass
        if D.exists():  # a finished run's resume.pt is gone here: remove it from Drive as well
            for q in D.rglob("resume.pt"):
                if not (L / q.relative_to(D)).exists():
                    q.unlink(missing_ok=True)
    return n


def restore(drive: Path, local: Path) -> int:
    n = 0
    for sub in SUBDIRS:
        D, L = drive / sub, local / sub
        if not D.exists():
            continue
        for q in D.rglob("*"):
            if q.is_file() and _wanted(q.relative_to(D)):
                n += _copy(q, L / q.relative_to(D))
    return n


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("restore", "mirror", "watch"):
        sys.exit(__doc__)
    cmd, drive, local = sys.argv[1], Path(sys.argv[2]), Path.cwd()
    if cmd == "restore":
        print(f"restored {restore(drive, local)} files from {drive}")
    elif cmd == "mirror":
        print(f"copied {mirror(local, drive)} files to {drive}")
    else:
        while True:
            try:
                n = mirror(local, drive)
                if n:
                    print(time.strftime("%H:%M:%S"), f"copied {n} files to Drive", flush=True)
            except OSError as e:  # Drive hiccups: try again next time
                print(time.strftime("%H:%M:%S"), f"sync problem (will retry): {e}", flush=True)
            time.sleep(120)


if __name__ == "__main__":
    main()
