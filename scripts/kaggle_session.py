"""Part 4 on Kaggle: one session (runs ON Kaggle; scripts/kaggle_part4.py on the Mac sends it there).

    python scripts/kaggle_session.py '<plan as JSON>'

The plan: {"name": ..., "budget_hours": 11, "needs_claude": true, "lanes": [[cmd, ...], [cmd, ...]], "finally": [cmd, ...]}.
Each lane is a list of shell commands run one after another on its own GPU (lane 0 on GPU 0, lane 1 on GPU 1); the
lanes run side by side. Kaggle ends a session at 12 hours and keeps only what is in /kaggle/working when the script
ends by itself, so every run gets TAWSP_DEADLINE: at the budget it writes its checkpoint and stops (exit status 75),
and the lane stops there. Results (without the large model files) are copied to /kaggle/working/tawsp_out every ten
minutes and at the end; earlier sessions' results are taken from /kaggle/input/**/tawsp_out first.
"""

from __future__ import annotations

import glob
import json
import os
import resource
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import drive_sync  # noqa: E402 - the same copy rules as on Colab (no final models, resume.pt kept while its run is unfinished)

OUT = Path(os.environ.get("TAWSP_OUT", "/kaggle/working/tawsp_out"))
OUT_OF_TIME = 75
T0 = time.time()
# the editor's events printed in full for the app on the Mac (src/tawsp/ui/kaggle_live.py); progress counters left out
LIVE_KINDS = {"round_start", "tool", "message", "reasoning", "editor_error", "round_end"}
_OUT = threading.Lock()


def out(line: str) -> None:
    """One whole line on the session log (lanes and the live printer write from several threads)."""
    with _OUT:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def say(*a: object) -> None:
    out(" ".join([time.strftime("%H:%M:%S"), *map(str, a)]))


def print_new_live(seen: dict[str, int]) -> int:
    """Print what was added to any round's live.jsonl since the last call, one '[live] <path> <json>' line per event:
    the editor's thinking, messages and tool calls in full. Kaggle hands over a session's files only when it ends, but
    its log streams, so this is how the app on the Mac shows the rounds while the session runs. Returns how many."""
    n = 0
    for f in sorted(glob.glob("runs/**/live.jsonl", recursive=True)):
        try:
            size, pos = os.path.getsize(f), seen.get(f, 0)
            if size <= pos:
                continue
            with open(f, "rb") as fh:
                fh.seek(pos)
                chunk = fh.read(size - pos)
        except OSError:
            continue
        end = chunk.rfind(b"\n")
        if end < 0:
            continue  # a line still being written: next time
        seen[f] = pos + end + 1
        for raw in chunk[: end + 1].splitlines():
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            if isinstance(ev, dict) and ev.get("kind") in LIVE_KINDS:
                out(f"[live] {f} {json.dumps(ev, ensure_ascii=True, separators=(',', ':'), default=str)}")
                n += 1
    return n


def sh(cmd: str, env: dict[str, str] | None = None, check: bool = True) -> int:
    r = subprocess.run(cmd, shell=True, env={**os.environ, **(env or {})})
    if check and r.returncode != 0:
        raise SystemExit(f"setup step failed ({r.returncode}): {cmd}")
    return r.returncode


def setup_claude() -> None:
    """Claude Code with the token from Kaggle's Secrets (attached to this notebook as CLAUDE_CODE_OAUTH_TOKEN)."""
    # Kaggle drops a notebook's Secrets when a version is sent through the API (seen on Nov 26: attached in the editor,
    # gone in the next pushed run), so the token may instead come from the owner's own private dataset
    # (tawsp-part4-secret, one file claude_token.txt). It is read here and never printed.
    token = None
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("CLAUDE_CODE_OAUTH_TOKEN")
    except Exception:  # noqa: BLE001 - not attached to this run
        files = sorted(glob.glob("/kaggle/input/**/claude_token.txt", recursive=True))
        if files:
            token = Path(files[0]).read_text().strip()
    if not token:
        raise SystemExit("No Claude token for this run: Kaggle's Secrets are not passed to runs sent through the API, and "
                         "the private dataset tawsp-part4-secret (one file, claude_token.txt) is not attached.")
    os.environ["CLAUDE_CODE_OAUTH_TOKEN"] = token
    os.environ.pop("ANTHROPIC_API_KEY", None)
    os.environ["PATH"] = f"{Path.home()}/.local/bin:" + os.environ["PATH"]
    if shutil.which("claude") is None:
        if shutil.which("npm"):
            sh("npm install -g --silent @anthropic-ai/claude-code@2.1.287 || npm install -g --silent @anthropic-ai/claude-code")
        else:  # no Node on the image: the standalone installer (the Mac has 2.1.287)
            sh("curl -fsSL https://claude.ai/install.sh | bash -s 2.1.287 || curl -fsSL https://claude.ai/install.sh | bash")
    sh("claude --version")
    out = subprocess.run(["claude", "-p", "Reply with one word: ready", "--model", "claude-haiku-5-5"],
                         capture_output=True, text=True, timeout=300)
    if "ready" not in out.stdout.lower():
        raise SystemExit(f"Claude Code did not answer: {out.stdout[-300:]} {out.stderr[-300:]}")
    say("Claude Code answers: ready")


def lane(i: int, cmds: list[str], deadline: float, log: list[dict]) -> None:
    for cmd in cmds:
        if time.time() > deadline:
            log.append({"lane": i, "cmd": cmd, "status": "not started (out of time)"})
            continue
        t = time.time()
        say(f"[GPU {i}] start: {cmd}")
        logf = Path("runs/logs") / f"kaggle_lane{i}.log"
        with open(logf, "a") as f:
            # MALLOC_MMAP_THRESHOLD_: blocks of 1 MB and more get their own mapping, so freeing one hands it back to the
            # machine at once (a round's matrices are 2-10 MB each; glibc otherwise keeps them for reuse). Arithmetic
            # is unchanged.
            p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i), "TAWSP_DEADLINE": str(deadline),
                                      "MALLOC_MMAP_THRESHOLD_": "1048576"})
            assert p.stdout is not None
            for line in p.stdout:
                f.write(line)
                f.flush()
                if any(k in line for k in ("update ", "FINISHED", "push", "pass", "round", "Error", "error", "Traceback",
                                           "FAILED", "peak memory", "[memory]", "Killed", "out of time", "==")):
                    out(f"[GPU {i}] {line.rstrip()[:300]}")
            code = p.wait()
        status = "done" if code == 0 else "out of time (checkpoint written)" if code == OUT_OF_TIME else f"FAILED ({code})"
        log.append({"lane": i, "cmd": cmd, "status": status, "hours": round((time.time() - t) / 3600, 2)})
        say(f"[GPU {i}] {status} after {(time.time() - t) / 3600:.2f} h: {cmd}")
        if code != 0:
            break  # later commands of this lane wait for a later session


def main() -> None:
    plan = json.loads(sys.argv[1])
    budget = float(plan.get("budget_hours", 11))
    deadline = T0 + budget * 3600
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    say(f"session {plan.get('name')}: budget {budget:g} h, {ram:.0f} GB of memory")
    sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader", check=False)
    if not os.environ.get("TAWSP_SKIP_INSTALL"):  # (set for a dry run on the Mac)
        sh(f"{sys.executable} -m pip install -q -e . 2>&1 | tail -2")
    Path("runs/logs").mkdir(parents=True, exist_ok=True)
    for prev in sorted(set(glob.glob("/kaggle/input/**/tawsp_out", recursive=True))):  # earlier sessions' results
        say(f"restored {drive_sync.restore(Path(prev), Path.cwd())} files from {prev}")
    if plan.get("needs_claude"):
        setup_claude()
    for cmd in plan.get("first", []):
        sh(cmd)

    stop = threading.Event()

    def keep_copying() -> None:
        while not stop.wait(600):
            try:
                drive_sync.mirror(Path.cwd(), OUT)
            except OSError as e:
                say("copy problem (will retry):", e)

    threading.Thread(target=keep_copying, daemon=True).start()
    # rounds restored from earlier sessions are not printed again: only what this session adds
    seen = {f: os.path.getsize(f) for f in glob.glob("runs/**/live.jsonl", recursive=True)}

    def keep_printing_live() -> None:
        while not stop.wait(5):
            try:
                print_new_live(seen)
            except Exception as e:  # noqa: BLE001 - the app's live view must never stop a session
                say("live print problem (will retry):", e)

    threading.Thread(target=keep_printing_live, daemon=True).start()
    log: list[dict] = []
    threads = [threading.Thread(target=lane, args=(i, cmds, deadline, log)) for i, cmds in enumerate(plan.get("lanes", [])) if cmds]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop.set()
    print_new_live(seen)
    for cmd in plan.get("finally", []):
        sh(cmd, check=False)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    OUT.mkdir(parents=True, exist_ok=True)
    n = drive_sync.mirror(Path.cwd(), OUT)
    (OUT / "SESSION.json").write_text(json.dumps({"plan": plan, "log": log, "hours": round((time.time() - T0) / 3600, 2),
                                                  "peak_memory_gb_of_a_run": round(peak, 1), "memory_gb": round(ram, 1)}, indent=1))
    say(f"session over after {(time.time() - T0) / 3600:.2f} h; largest run used {peak:.1f} GB of {ram:.0f} GB; {n} files in {OUT}")
    for row in log:
        say(" ", row["status"], "|", row["cmd"])


if __name__ == "__main__":
    main()
