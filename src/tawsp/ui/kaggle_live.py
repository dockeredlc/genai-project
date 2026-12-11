"""Part 4 on Kaggle, live in the app (step 13).

Kaggle hands over a session's files only when the session ends, but its log streams while it runs
(``kaggle kernels logs -f``). A background thread on the Mac keeps that stream open while a session runs and saves it
under runs/logs/kaggle_live/. ``view()`` turns the lines into what the page draws: each run's held-out perplexity every
50 updates (the progress line every run prints), its pushes and passes, the watcher's checks and the editor's rounds,
and it compares each steered run with plain AdamW on the same seed. Read-only: nothing here touches the session or the
runs.

How much of Claude's rounds the log carries depends on the session's script: sessions sent before the evening of
Nov 26 print only the console lines (thinking cut at 300 characters, and only lines with certain words in them); later
ones also print every live.jsonl event in full (``[live] <path> <json>``, scripts/kaggle_session.py).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from ..editor.live import COND_NAMES

KERNEL = os.environ.get("TAWSP_KAGGLE_KERNEL", "huggingface12/tawsp-part4")
# uv's own install folder too, in case the app was started with a short PATH
KAGGLE = [shutil.which("uvx") or str(Path.home() / ".local" / "bin" / "uvx"), "--with", "six", "kaggle"]
POLL_S = 90.0  # how often to ask Kaggle whether a session runs, while none is being streamed
SAVE_S = 20.0
NAME_TO_COND = {v: k for k, v in COND_NAMES.items()}
COND_LABEL = {"claude_steer": "Claude", "rule_steer": "Jump rule", "adamw": "Plain AdamW", "adamw_x1.5": "Plain AdamW, 1.5× length",
              "adamw_x2": "Plain AdamW, 2× length", "adamw_x0.5": "Plain AdamW, half length"}

RE_GPU = re.compile(r"^\[GPU (\d+)\] (\d\d):(\d\d):(\d\d) \[([^\]]+)\] (.*)$")  # a run's own line, passed on by the session
RE_SES = re.compile(r"^(\d\d):(\d\d):(\d\d) (.*)$")  # the session script's own line
RE_LIVE = re.compile(r"^\[live\] (\S+) (\{.*\})\s*$")
RE_PROG = re.compile(r"^update ([\d,]+) of ([\d,]+) · perplexity ([\d.]+) on held-out text")
RE_TAG = re.compile(r"^(.*) · seed (\d+)$")
RE_ROUND = re.compile(r"^(?:push round (\d+) of (\d+)|extra round \(watcher\)) at update ([\d,]+)")
RE_FIN = re.compile(r"^FINISHED in (\S+) · final perplexity ([\d.]+) on the audit text")
RE_PUSH = re.compile(r"^update ([\d,]+): (\S+) pushed (\d+) matri(?:x|ces), the largest change ([\d.]+)%")
RE_PASS = re.compile(r"^update ([\d,]+): (\S+) passed")
RE_WATCH = re.compile(r"^update ([\d,]+): training loss ([\d.]+), ([+-][\d.]+) since the push at update ([\d,]+)(.*)$")
RE_MEM = re.compile(r"^([\d.]+) GB now, ([\d.]+) GB at most so far \(the machine has ([\d.]+) GB\)")
RE_ED = re.compile(r"^(Claude|GPT|editor) (\d+h\d\dm|\d+m\d\ds)$")
RE_ED_DONE = re.compile(r"^editor finished \((\w+)\) after (\S+?):")
RE_ED_FAIL = re.compile(r"^editor round FAILED after (\S+?): (.*)$")
RE_START = re.compile(r"^\[GPU (\d+)\] start: (.*)$")
RE_END = re.compile(r"^\[GPU (\d+)\] (done|out of time \(checkpoint written\)|FAILED \(-?\d+\)) after ([\d.]+) h: (.*)$")
RE_SESSION = re.compile(r"^session (\S+): budget ([\d.]+) h")
RE_OVER = re.compile(r"^session over after ([\d.]+) h")
RE_LIVE_PATH = re.compile(r"(?:^|/)([^/]+)/seed_(\d+)/rounds/step_(\d+)/live\.jsonl$")


def fix_text(s: str) -> str:
    """Undo the Kaggle CLI's double encoding ('Â·' for '·', 'â\\x86\\x92' for '→'); other text is returned as it is."""
    if all(ord(c) < 128 for c in s):
        return s
    for enc in ("latin-1", "cp1252"):
        try:
            return s.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return s


def _num(s: str) -> int:
    return int(s.replace(",", ""))


def _local_hm(h: str, m: str, s: str) -> str:
    """A Kaggle clock time (UTC) as this Mac's local time, HH:MM."""
    off = time.localtime().tm_gmtoff
    t = (int(h) * 3600 + int(m) * 60 + int(s) + off) % 86400
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}"


def _session_id(lines: list[str]) -> str | None:
    for ln in lines[:40]:
        m = RE_SES.match(ln)
        if m and RE_SESSION.match(m.group(4)):
            return f"{RE_SESSION.match(m.group(4)).group(1)}_{m.group(1)}{m.group(2)}{m.group(3)}"
    return None


# ----------------------------------------------------------------------------------------------- reading the log

def parse(lines: list[str]) -> dict[str, Any]:
    """The session log as runs (curves, pushes, watcher checks, editor rounds) and the session's own state."""
    runs: dict[str, dict[str, Any]] = {}
    on_gpu: dict[int, str] = {}
    live_rounds: dict[tuple[str, int], list[dict[str, Any]]] = {}
    live_end: dict[tuple[str, int], dict[str, Any]] = {}
    out: dict[str, Any] = {"session": None, "started": None, "over": None, "last": None}

    def run(cond: str, seed: int, gpu: int | None) -> dict[str, Any]:
        key = f"{cond}|{seed}"
        if key not in runs:
            runs[key] = {"key": key, "cond": cond, "label": COND_LABEL.get(cond, cond), "seed": seed, "gpu": gpu,
                         "total": None, "points": [], "pushes": [], "watch": [], "rounds": [], "finished": None, "ended": None,
                         "mem": None, "left": None, "last_t": None}
        if gpu is not None:
            runs[key]["gpu"] = gpu
            on_gpu[gpu] = key
        return runs[key]

    def current_round(r: dict[str, Any], u: int | None = None) -> dict[str, Any]:
        if r["rounds"] and (u is None or r["rounds"][-1]["u"] == u):
            return r["rounds"][-1]
        rnd = {"k": len(r["rounds"]) + 1, "of": None, "u": u, "kind": "scheduled", "t": None, "events": [], "wall": None,
               "status": "running", "result": None, "full": False}
        r["rounds"].append(rnd)
        return rnd

    for ln in lines:
        m = RE_LIVE.match(ln)
        if m:  # a live.jsonl event, printed in full by the session (scripts/kaggle_session.py, from Nov 26 evening)
            pm = RE_LIVE_PATH.search(m.group(1))
            try:
                ev = json.loads(m.group(2))
            except ValueError:
                continue
            if not pm or not isinstance(ev, dict):
                continue
            k = (f"{pm.group(1)}|{int(pm.group(2))}", int(pm.group(3)))
            item = _live_item(ev)
            if item is not None:
                live_rounds.setdefault(k, []).append(item)
            if ev.get("kind") == "round_end":
                live_end[k] = ev
            continue
        m = RE_GPU.match(ln)
        if m:
            gpu, hh, mm, ss, tag, msg = int(m.group(1)), m.group(2), m.group(3), m.group(4), m.group(5), m.group(6)
            t = _local_hm(hh, mm, ss)
            out["last"] = t
            tm = RE_TAG.match(tag)
            if tm:  # "<run name> · seed N": progress, rounds, the end of the run
                cond = NAME_TO_COND.get(tm.group(1), tm.group(1))
                r = run(cond, int(tm.group(2)), gpu)
                pm = RE_PROG.match(msg)
                if pm:
                    r["points"].append([_num(pm.group(1)), float(pm.group(3))])
                    r["total"] = _num(pm.group(2))
                    lm = re.search(r"about (\S+) left", msg)
                    r["left"], r["last_t"] = (lm.group(1) if lm else None), t
                    continue
                rm = RE_ROUND.match(msg)
                if rm:
                    rnd = current_round(r, -1)  # always a new round
                    rnd.update(u=_num(rm.group(3)), t=t, kind="scheduled" if rm.group(1) else "watcher",
                               of=int(rm.group(2)) if rm.group(2) else None)
                    if rm.group(1):
                        rnd["k"] = int(rm.group(1))
                    continue
                fm = RE_FIN.match(msg)
                if fm:
                    r["finished"] = {"wall": fm.group(1), "audit_ppl": float(fm.group(2)), "t": t}
                continue
            r = runs.get(on_gpu.get(gpu, ""))
            if r is None:
                continue
            if tag == "push":
                um = RE_PUSH.match(msg)
                pa = RE_PASS.match(msg)
                if um:
                    item = {"u": _num(um.group(1)), "kind": "push", "n": int(um.group(3)), "largest": float(um.group(4)), "t": t}
                elif pa:
                    item = {"u": _num(pa.group(1)), "kind": "pass", "t": t}
                else:
                    item = {"u": None, "kind": "not applied", "text": msg, "t": t}
                r["pushes"].append(item)
                if r["rounds"] and r["rounds"][-1]["result"] is None:
                    r["rounds"][-1]["result"] = item
                continue
            if tag == "memory":  # printed by the run after each round (from Nov 26 evening)
                mm = RE_MEM.match(msg)
                if mm:
                    r["mem"] = {"now": float(mm.group(1)), "peak": float(mm.group(2)), "total": float(mm.group(3)), "t": t,
                                "u": r["points"][-1][0] if r["points"] else None}
                continue
            if tag == "watcher":
                wm = RE_WATCH.match(msg)
                if wm:
                    r["watch"].append({"u": _num(wm.group(1)), "loss": float(wm.group(2)), "rise": float(wm.group(3)),
                                       "push_u": _num(wm.group(4)), "fine": "fine" in wm.group(5), "t": t})
                continue
            em = RE_ED.match(tag)
            if em:  # the editor's own lines during a round
                rnd = current_round(r)
                if msg.startswith("push round at update") or msg.startswith("extra round (watcher) at update"):
                    rnd["t"] = rnd["t"] or t
                    continue
                dm, fl = RE_ED_DONE.match(msg), RE_ED_FAIL.match(msg)
                if dm:
                    rnd.update(wall=dm.group(2), status="done")
                    continue
                if fl:
                    rnd.update(wall=fl.group(1), status="failed")
                    rnd["events"].append({"t": t, "kind": "error", "text": fl.group(2), "at": em.group(2)})
                    continue
                if msg.startswith("still working") or msg.startswith("tokens:") or msg.startswith("plan usage reported"):
                    continue
                cut = len(ln) >= 300  # the session passes on at most 300 characters of a run's line
                for pre, kind in ((f"{em.group(1)} is thinking: ", "think"), (f"{em.group(1)} says: ", "says"),
                                  (f"ERROR from {em.group(1)}: ", "error")):
                    if msg.startswith(pre):
                        rnd["events"].append({"t": t, "kind": kind, "text": msg[len(pre):], "at": em.group(2), "cut": cut})
                        break
                else:
                    rnd["events"].append({"t": t, "kind": "tool", "text": msg, "at": em.group(2), "cut": cut})
            continue
        m = RE_SES.match(ln)
        if m:
            t, msg = _local_hm(m.group(1), m.group(2), m.group(3)), m.group(4)
            out["last"] = t
            sm, om = RE_SESSION.match(msg), RE_OVER.match(msg)
            if sm:
                out.update(session=sm.group(1), started=t, budget_h=float(sm.group(2)))
            elif om:
                out["over"] = {"hours": float(om.group(1)), "t": t}
            else:
                st, en = RE_START.match(msg), RE_END.match(msg)
                if st:
                    cm, sd = re.search(r"--conditions? (\S+)", st.group(2)), re.search(r"--seeds? (\d+)", st.group(2))
                    if cm and sd and "," not in cm.group(1):
                        run(cm.group(1), int(sd.group(1)), int(st.group(1)))
                elif en:
                    r = runs.get(on_gpu.get(int(en.group(1)), ""))
                    if r is not None:
                        r["ended"] = {"status": en.group(2), "hours": float(en.group(3)), "t": t}

    for (key, u), events in live_rounds.items():  # the full text wherever the session printed it
        r = runs.get(key)
        if r is None:
            continue
        rnd = next((x for x in r["rounds"] if x["u"] == u), None)
        if rnd is None:
            rnd = current_round(r, u)
        rnd["events"], rnd["full"] = events, True
        end = live_end.get((key, u))
        if end is not None:
            rnd["status"] = "failed" if end.get("stop") == "error" else "done"
    out["runs"] = list(runs.values())
    return out


def _live_item(ev: dict[str, Any]) -> dict[str, Any] | None:
    kind = ev.get("kind")
    t = time.strftime("%H:%M", time.localtime(float(ev["t"]))) if isinstance(ev.get("t"), (int, float)) else None
    at = None
    if isinstance(ev.get("dt"), (int, float)):
        s = int(ev["dt"])
        at = f"{s // 60}m{s % 60:02d}s"
    if kind == "reasoning":
        return {"t": t, "kind": "think", "text": str(ev.get("text") or ""), "at": at}
    if kind == "message":
        return {"t": t, "kind": "says", "text": str(ev.get("text") or ""), "at": at}
    if kind == "tool":
        return {"t": t, "kind": "tool", "text": str(ev.get("line") or f"tool {ev.get('tool')}"), "at": at}
    if kind == "editor_error":
        return {"t": t, "kind": "error", "text": str(ev.get("text") or ""), "at": at}
    return None


# --------------------------------------------------------------------------------------- comparing with plain AdamW

def _one_per_update(points: list[list[float]]) -> list[list[float]]:
    """One value per update (the first: at an update with a push, plain AdamW has only the one)."""
    seen: dict[int, float] = {}
    for u, p in points:
        seen.setdefault(int(u), float(p))
    return [[u, seen[u]] for u in sorted(seen)]


def at_update(plain: list[list[float]], u: float) -> float | None:
    """Plain AdamW's perplexity at update u (log-linear between its evaluations); None outside its range."""
    for (u0, p0), (u1, p1) in zip(plain, plain[1:]):
        if u0 <= u <= u1:
            f = 0.0 if u1 == u0 else (u - u0) / (u1 - u0)
            return math.exp(math.log(p0) + f * (math.log(p1) - math.log(p0)))
    if plain and plain[-1][0] == u:
        return plain[-1][1]
    return None


def reach(plain: list[list[float]], c: float) -> float | None:
    """The first update at which plain AdamW's perplexity is at or below c (log-linear); None: not (yet) that low."""
    for i, (u, p) in enumerate(plain):
        if p <= c:
            if i == 0:
                return float(u)
            u0, p0 = plain[i - 1]
            f = (math.log(p0) - math.log(c)) / ((math.log(p0) - math.log(p)) or 1.0)
            return u0 + f * (u - u0)
    return None


def compare(r: dict[str, Any], plain: list[list[float]], plain_done: bool) -> dict[str, Any] | None:
    """How a steered run stands against plain AdamW on the same seed, now and along the way."""
    pl = _one_per_update(plain)
    pts = [p for p in r["points"] if p[0] > 0]
    if not pl or not pts:
        return None
    gap = []
    for u, c in pts:
        p = at_update(pl, u)
        if p is not None and u >= 100:
            gap.append([u, round((p - c) / p * 100, 2)])
    u, c = pts[-1]
    p = at_update(pl, u)
    lead: dict[str, Any] = {"u": u, "ppl": c, "plain_ppl": p}
    if p is not None:
        lead["pct_lower"] = round((p - c) / p * 100, 2)
        hit = reach(pl, c)
        lead["ahead"] = None if hit is None else round(hit - u)
        lead["plain_never"] = hit is None and plain_done  # plain AdamW finished without getting this low
        lead["plain_last_u"] = pl[-1][0]
    first = next((x["u"] for x in r["pushes"] if x.get("kind") == "push" and x.get("u") is not None), None)
    if first is not None:  # the two runs' own difference before anything was pushed (run-to-run noise)
        before = next((c0 for u0, c0 in r["points"] if u0 == first), None)
        hit0 = reach(pl, before) if before is not None else None
        if hit0 is not None:
            lead["before_first_push"] = {"u": first, "ahead": round(hit0 - first)}
    return {"gap": gap, "lead": lead}


# -------------------------------------------------------------------------------------------- the background stream

class KaggleLive:
    """Keeps the running session's log on the Mac (and on disk), and serves it as view() for the page."""

    def __init__(self, root: Path, kernel: str = KERNEL):
        self.dir = Path(root) / "runs" / "logs" / "kaggle_live"
        self.kernel = kernel
        self.lock = threading.Lock()
        self.lines: list[str] = []
        self.file: Path | None = None
        self.status: str | None = None
        self.streaming = False
        self.error: str | None = None
        self._thread: threading.Thread | None = None
        self._parsed: tuple[Any, dict[str, Any] | None] = (None, None)
        self._load_saved()

    def _load_saved(self) -> None:
        files = sorted(self.dir.glob("session_*.log"), key=lambda p: p.stat().st_mtime) if self.dir.exists() else []
        if files:
            self.file = files[-1]
            self.lines = self.file.read_text(encoding="utf-8", errors="replace").splitlines()

    def start(self) -> None:
        # not in tests, and not where the app runs without the Kaggle CLI's login (a teammate's computer)
        if (self._thread is None and not os.environ.get("TAWSP_NO_KAGGLE_LIVE") and "PYTEST_CURRENT_TEST" not in os.environ
                and any((Path.home() / p).exists() for p in (".kaggle/access_token", ".kaggle/kaggle.json", ".config/kaggle"))):
            self._thread = threading.Thread(target=self._loop, daemon=True, name="kaggle-live")
            self._thread.start()

    # the Kaggle CLI, with the owner's saved login (~/.kaggle); never prints or reads the login itself
    def _poll(self) -> str | None:
        try:
            r = subprocess.run(KAGGLE + ["kernels", "status", self.kernel], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=120)
            out = (r.stdout or "") + (r.stderr or "")
        except (OSError, subprocess.SubprocessError) as e:
            with self.lock:
                self.error = f"could not ask Kaggle: {e}"
            return None
        m = re.search(r'status "(?:KernelWorkerStatus\.)?(\w+)"', out)
        with self.lock:
            if m:
                self.status, self.error = m.group(1).lower(), None
            else:
                self.error = (out.strip().splitlines() or ["no answer from Kaggle"])[-1][:300]
        return self.status if m else None

    def _loop(self) -> None:
        while True:
            st = self._poll()
            if st in ("running", "queued"):
                if st == "running":
                    self._stream()
                time.sleep(15)
                continue
            time.sleep(POLL_S)

    def _save(self, lines: list[str]) -> None:
        if self.file is None:
            return
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix(".part")
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            tmp.replace(self.file)
        except OSError:
            pass

    def _stream(self) -> None:
        try:
            p = subprocess.Popen(KAGGLE + ["kernels", "logs", "-f", self.kernel], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        except OSError as e:
            with self.lock:
                self.error = f"could not stream the log: {e}"
            return
        new: list[str] = []
        adopted, saved_at = False, 0.0
        with self.lock:
            self.streaming = True
        try:
            assert p.stdout is not None
            for raw in p.stdout:
                line = fix_text(raw.rstrip("\r\n"))
                if not line.strip() or "%|" in line:
                    continue
                with self.lock:
                    new.append(line)
                    if not adopted:
                        sid = _session_id(new)
                        if sid is not None and (sid != _session_id(self.lines) or len(new) >= len(self.lines)):
                            # a new session, or this connection has caught up with what was already here
                            self.lines, adopted = new, True
                            self.file = self.dir / f"session_{sid}.log"
                if adopted and time.time() - saved_at >= SAVE_S:
                    saved_at = time.time()
                    self._save(list(new))
        finally:
            try:
                p.kill()
            except OSError:
                pass
            with self.lock:
                self.streaming = False
            if adopted:
                self._save(list(new))

    def view(self, plain_for_seed: Callable[[int], dict[str, Any] | None]) -> dict[str, Any] | None:
        """What the page shows: the session, its runs, and each steered run against plain AdamW on its seed."""
        with self.lock:
            n, lines = len(self.lines), self.lines
            key = (id(lines), n)
            if self._parsed[0] != key:
                self._parsed = (key, parse(list(lines)) if lines else None)
            parsed = self._parsed[1]
            status, streaming, error = self.status, self.streaming, self.error
        if parsed is None:
            return {"status": status, "streaming": streaming, "error": error, "runs": [], "compare": {}} if (status or error) else None
        v = {**parsed, "status": status, "streaming": streaming, "error": error, "kernel": self.kernel,
             "file": str(self.file) if self.file else None, "compare": {}, "plain": {}}
        stream_plain = {r["seed"]: r for r in parsed["runs"] if r["cond"] == "adamw"}
        for r in parsed["runs"]:
            if r["cond"].startswith("adamw"):
                continue
            ref = plain_for_seed(r["seed"])
            if ref is None and r["seed"] in stream_plain:
                sp = stream_plain[r["seed"]]
                ref = {"points": sp["points"], "source": "this session's plain AdamW run", "finished": bool(sp["finished"])}
            if ref is None:
                continue
            v["plain"][str(r["seed"])] = ref
            cmp_ = compare(r, ref["points"], bool(ref.get("finished")))
            if cmp_ is not None:
                v["compare"][r["key"]] = cmp_
        v["cut_thinking"] = any(not rnd["full"] and rnd["events"] for r in parsed["runs"] for rnd in r["rounds"])
        return v
