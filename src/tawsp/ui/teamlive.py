"""Live view for the team.

The Mac that runs the jobs publishes a small status snapshot (what is running, its progress, the results so far and
the last lines of the log) to its own branch on GitHub, ``live/<name>``, every couple of minutes while a job runs.
Teammates' apps fetch those branches and show them in their console.

Publishing uses only git plumbing (hash-object, mktree, commit-tree, push): the working tree, the index and main
are never touched. Each snapshot is one parentless commit, force-pushed, so the branch never grows a history.
Nothing is opened to the network: everything goes through the private repository the team already shares.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

PUBLISH_EVERY_S = 120  # while a job runs
FETCH_EVERY_S = 60  # how often a teammate's app looks for news
TICK_S = 20
LOG_LINES = 40


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "me"


class TeamLive:
    def __init__(self, plan: Any, start: bool = True):
        self.plan = plan
        self.root: Path = plan.root
        self.settings = plan.root / "runs" / "logs" / "ui_jobs" / "team_live.json"
        self.who = plan.who()
        self.branch = f"live/{_slug(self.who)}"
        self.pushed_at: float | None = None
        self.push_error: str | None = None
        self._last_key: Any = "never"
        self._fetched_at = 0.0
        self._fetching = False
        self.fetch_error: str | None = None
        self.others: list[dict[str, Any]] = []
        if start:
            threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------------ settings
    def sharing(self) -> bool:
        try:
            return bool(json.loads(self.settings.read_text()).get("share", True))
        except (OSError, ValueError):
            return True

    def set_sharing(self, on: bool) -> dict[str, Any]:
        self.settings.parent.mkdir(parents=True, exist_ok=True)
        self.settings.write_text(json.dumps({"share": bool(on)}))
        self._last_key = "never"  # publish the new state at the next tick
        return self.status()

    # ------------------------------------------------------------------ git
    def _git(self, *args: str, data: str | None = None, timeout: float = 60) -> str:
        # Bytes in and out: in text mode, Windows turns "\n" into "\r\n", which made mktree name the file "status.json\r".
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        r = subprocess.run(["git", *args], cwd=self.root, input=data.encode() if data is not None else None,
                           capture_output=True, timeout=timeout, env=env)
        out, err = r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")
        if r.returncode != 0:
            raise RuntimeError(((err or out).strip().splitlines() or [f"git {args[0]} failed"])[-1][:300])
        return out.strip()

    # ------------------------------------------------------------------ publishing
    def _loop(self) -> None:
        while True:
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001 - never let the publisher stop the app
                self.push_error = str(e)[:300]
            time.sleep(TICK_S)

    def _tick(self) -> None:
        if not self.sharing():
            return
        running = [j for j in self.plan.jobs.running() if not self.plan.spec.get(j["key"], {}).get("light")]
        key = running[0]["id"] if running else None
        due = key is not None and (self.pushed_at is None or time.time() - self.pushed_at >= PUBLISH_EVERY_S)
        if key != self._last_key or due:
            self.publish()
            self._last_key = key

    def payload(self) -> dict[str, Any]:
        snap = self.plan.snapshot()
        job = (snap["running"] or snap["jobs"] or [None])[0]
        log: list[str] = []
        if job:
            text = self.plan.jobs.get(job["id"], tail_bytes=20_000).get("log") or ""
            log = [ln.rsplit("\r", 1)[-1][:220] for ln in text.splitlines() if ln.strip()][-LOG_LINES:]
        pick = lambda d, keys: {k: d.get(k) for k in keys} if isinstance(d, dict) else None  # noqa: E731
        ed = (snap.get("config") or {}).get("editor") or {}
        return {
            "v": 1, "who": self.who, "at": time.time(), "running": bool(snap["running"]),
            "job": pick(job, ("id", "key", "title", "status", "started", "ended")),
            "live": snap.get("live"), "log": log, "frozen": snap.get("frozen"),
            "editor": pick(ed, ("backend", "model", "effort")),
            "steps": {k: pick(v, ("status", "headline", "progress")) for k, v in (snap.get("steps") or {}).items()},
            "core": pick(snap.get("core") or {}, ("grid", "pools", "seeds")),
            "full": pick(snap.get("full") or {}, ("grid", "pools", "seeds")),
        }

    def publish(self) -> None:
        data = json.dumps(self.payload(), separators=(",", ":"))
        for home in {json.dumps(str(Path.home()))[1:-1], str(Path.home()), Path.home().as_posix()}:  # no local paths (Windows too)
            data = data.replace(home, "~")
        blob = self._git("hash-object", "-w", "--stdin", data=data)
        tree = self._git("mktree", data=f"100644 blob {blob}\tstatus.json\n")
        commit = self._git("commit-tree", tree, "-m", f"Live status from {self.who}")
        self._git("push", "-q", "-f", "origin", f"{commit}:refs/heads/{self.branch}", timeout=90)
        self.pushed_at, self.push_error = time.time(), None

    # ------------------------------------------------------------------ reading teammates' branches
    def _fetch(self) -> None:
        try:
            self._git("fetch", "-q", "--no-tags", "--prune", "origin", "+refs/heads/live/*:refs/remotes/origin/live/*", timeout=90)
            refs = [r for r in self._git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin/live/").splitlines() if r]
            others = []
            for ref in refs:
                if ref.endswith("/" + self.branch.split("/", 1)[1]):
                    continue  # our own
                try:  # tolerate snapshots from the first Windows version, whose file was named "status.json\r"
                    name = next((n for n in self._git("ls-tree", "--name-only", ref).split("\n") if n.strip().strip('"').startswith("status.json")), "")
                    name = name.strip().strip('"').replace("\\r", "\r")
                    st = json.loads(self._git("show", f"{ref}:{name}"))
                except (RuntimeError, ValueError):
                    continue
                if isinstance(st, dict) and st.get("v") == 1:
                    others.append(st)
            self.others = sorted(others, key=lambda s: -(s.get("at") or 0))
            self.fetch_error = None
        except Exception as e:  # noqa: BLE001
            self.fetch_error = str(e)[:300]
        finally:
            self._fetched_at = time.time()
            self._fetching = False

    def status(self) -> dict[str, Any]:
        if not self._fetching and time.time() - self._fetched_at >= FETCH_EVERY_S:
            self._fetching = True
            threading.Thread(target=self._fetch, daemon=True).start()
        return {"me": self.who, "branch": self.branch, "sharing": self.sharing(), "pushed_at": self.pushed_at,
                "push_error": self.push_error, "others": self.others, "fetched_at": self._fetched_at or None,
                "fetch_error": self.fetch_error, "now": time.time()}
