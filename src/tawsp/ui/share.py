"""Share results with the team through git.

``runs/`` is not in git (checkpoints are hundreds of MB). The small files the UI needs (reports, metrics,
summaries, round transcripts) are mirrored into ``plan/results/``, which is tracked:

  export: runs/ -> plan/results/  (the person who ran something; then commit + push, see scripts/share_results.sh)
  import: plan/results/ -> runs/  (everyone after a pull; never overwrites a local result)

Import records what it copied in ``runs/.shared_import.json``. A file that came from the team is updated when the
team's copy changes; a file produced on this machine is never touched.

    .venv/bin/python -m tawsp.ui.share export|import|status
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

STUDIES = ("wt2_main", "wt2_preview_v2", "wt2_preview")
ROUND_FILES = ("round.json", "workspace_log.json", "live.jsonl", "editor_transcript.json")
CHECK_FILES = ("summary.json", "config.json") + ROUND_FILES
MAX_BYTES = 4_000_000
MANIFEST = ".shared_import.json"


def patterns() -> list[str]:
    pats = ["wt2_main/pilot/*.json", "wt2_main__pilot_lr*/adamw/seed_*/metrics.jsonl", "wt2_main__pilot_lr*/adamw/seed_*/summary.json",
            "nino_replication/seed_*/summary.json", "nino_replication/seed_*/curve.jsonl"]
    for s in STUDIES:
        pats += [f"{s}/report.json", f"{s}/report.md", f"{s}/test_results.json", f"{s}/failures.jsonl",
                 f"{s}/*/seed_*/summary.json", f"{s}/*/seed_*/metrics.jsonl", f"{s}/shared/*/seed_*/summary.json"]
        pats += [f"{s}/*/seed_*/rounds/step_*/{f}" for f in ROUND_FILES]
        pats += [f"{s}/editor_check/seed_*/step_*/{f}" for f in CHECK_FILES]
    return pats


def _files(base: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not base.exists():
        return out
    for pat in patterns():
        for p in base.glob(pat):
            if p.is_file() and "_failed" not in p.parts:
                out[p.relative_to(base).as_posix()] = p
    return out


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pending(runs: Path, shared: Path) -> list[str]:
    """Result files that are new or changed here and not yet in plan/results (cheap: size and mtime)."""
    out = []
    for rel, src in _files(runs).items():
        dst = shared / rel
        try:
            st = src.stat()
            if st.st_size > MAX_BYTES:
                continue
            if not dst.exists():
                out.append(rel)
                continue
            dt = dst.stat()
            if dt.st_size != st.st_size or int(dt.st_mtime) != int(st.st_mtime):
                if _sha(dst) != _sha(src):
                    out.append(rel)
        except OSError:
            pass
    return sorted(out)


def export(runs: Path, shared: Path) -> list[str]:
    changed = pending(runs, shared)
    for rel in changed:
        dst = shared / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(runs / rel, dst)
    return changed


def import_(runs: Path, shared: Path) -> list[str]:
    man_path = runs / MANIFEST
    try:
        manifest = json.loads(man_path.read_text())
    except (OSError, ValueError):
        manifest = {}
    copied = []
    for rel, src in _files(shared).items():
        dst = runs / rel
        sha = _sha(src)
        if dst.exists():
            if rel not in manifest:  # produced on this machine: never overwrite
                continue
            if manifest[rel] == sha or _sha(dst) != manifest[rel]:  # unchanged team copy, or edited locally since
                continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        manifest[rel] = sha
        copied.append(rel)
    if copied:
        runs.mkdir(parents=True, exist_ok=True)
        man_path.write_text(json.dumps(manifest, indent=1))
    return copied


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    root = Path.cwd()
    runs, shared = root / "runs", root / "plan" / "results"
    cmd = args[0] if args else "status"
    if cmd == "export":
        changed = export(runs, shared)
        print(f"shared folder updated: {len(changed)} file(s) new or changed in plan/results/")
        for rel in changed[:40]:
            print("  +", rel)
        if len(changed) > 40:
            print(f"  … and {len(changed) - 40} more")
    elif cmd == "import":
        copied = import_(runs, shared)
        print(f"team results loaded: {len(copied)} file(s) copied into runs/ (local results are never overwritten)")
    else:
        print(f"{len(pending(runs, shared))} result file(s) not shared yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
