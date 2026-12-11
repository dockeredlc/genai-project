"""The post-midway plan in the editor UI (`tawsp ui`).

Everything here is read from files on disk, so any teammate's clone shows the same plan:
  * step status (done / running / ready / blocked) from the run folders, the frozen protocol and git;
  * the data behind each step's charts (learning-rate pilot, replication curves, preview and core reports);
  * the pre-freeze decisions and manual check-offs, kept in plan/progress.json (tracked in git);
  * a small runner for a fixed list of commands (the stages of scripts/prepare_freeze.sh and a few `tawsp`
    commands). Nothing else can be started from the page. Jobs run in their own session, so a long stage keeps
    running when the UI stops, and each job's output goes to runs/logs/ui_jobs/.
"""
from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

FULL_STUDY, FULL_CFG, FULL_PROTOCOL = "wt103_full", "configs/wt103_full.json", "protocol/frozen_protocol_wt103.json"  # core runs, part 2
FULL_POOLS = ["llm", "jump"]
# Part 3: can Claude reach plain training's final quality sooner? One push or a pass every few hundred updates, always
# kept: no judge, no copies, no undo (a follow-up with its own lock and fresh seeds). Step 1: the rule alone at several
# caps and rhythms; step 2: Claude on practice seeds; step 3: the test on seeds 6-10.
P3_STUDY, P3_CEIL, P3_CFG, P3_PROTOCOL = "wt2_part3", "wt2_part3_ceiling", "configs/wt2_part3.json", "protocol/frozen_protocol_part3.json"
P3_PRACTICE = "wt2_part3_practice"  # the first practice study; later ones are wt2_part3_practice_<name>
P3_CONDS, P3_SEEDS, P3_PRACTICE_SEEDS = ["adamw", "rule_steer", "claude_steer"], [6, 7, 8, 9, 10], [201, 202, 203, 204]
P3_CAPS, P3_EVERY = [0.1, 0.2, 0.4, 1.0], [500, 250, 100]
P3_RUN_S = 375.0  # one 2,000-update run on this Mac, without Claude
# Part 4: GPT-3 Small on FineWeb, run on a Colab GPU (notebooks/part4_colab_A100.ipynb). The page shows what has been copied
# back into runs/ from MyDrive/tawsp_part4/runs.
P4_STUDY, P4_CFG, P4_PROTOCOL = "gpt3s_part4", "configs/gpt3s_part4.json", "protocol/frozen_protocol_part4.json"
P4_LR, P4_PRACTICE, P4_PRACTICE_SEED = "gpt3s_part4_lr", "gpt3s_part4_practice", 301
P4_CONDS, P4_SEEDS = ["adamw", "rule_steer", "claude_steer", "adamw_x0.5", "adamw_x1.5", "adamw_x2"], [11, 12, 13]
P4_CODE = ("src", "scripts/part4.sh", "scripts/drive_sync.py", "configs/gpt3s_part4.json", "configs/gpt3s_part4_t4.json",
           "notebooks/part4_colab_A100.ipynb", "notebooks/part4_colab_T4.ipynb")
# the T4 version (one seed, smaller batch): its own study folders and lock, shown instead once any of them exists
P4_T4_STUDY, P4_T4_CFG, P4_T4_PROTOCOL = "gpt3s_part4_t4", "configs/gpt3s_part4_t4.json", "protocol/frozen_protocol_part4_t4.json"
# what each Kaggle session runs (scripts/kaggle_part4.py), for "still to come in this session" on the front page
P4_SESSION_RUNS = {"lr": ["adamw"], "smoke": ["claude_steer"], "practice": ["claude_steer", "rule_steer"],
                   "test_a": ["claude_steer", "adamw", "adamw_x1.5"], "test_b": ["claude_steer", "rule_steer", "adamw_x2"]}
EVAL_A = ["adamw", "adamw_matched_tawsp_seconds", "immediate_wsp", "tawsp", "random_lookahead", "gradient_lookahead",
          "jump_lookahead", "jump_immediate"]
NON_LLM = ["adamw", "random_lookahead", "gradient_lookahead", "jump_lookahead", "jump_immediate"]
GPT_CONDS = ["immediate_wsp", "tawsp"]
ED_NAME = {"codex": "GPT", "claude_code": "Claude", "claude": "Claude", "scripted": "scripted"}
MATCHED = "adamw_matched_tawsp_seconds"
POOLS = ["llm", "gradient", "jump", "random"]
PREVIEW_CONDS = ["adamw", "jump_lookahead", "jump_immediate", "gradient_lookahead", "random_lookahead"]
PREVIEW_SEEDS = [201, 202]
PREVIEW_LLM_CONDS = ["tawsp", "immediate_wsp"]  # the editor part of the preview (button "Run with <editor>")
CODE_PATHS = ["src", "scripts", "configs", "tests", "docker", "pyproject.toml", "uv.lock"]
LR_CURRENT, LR_CANDIDATE = 1.6e-3, 3.2e-3
MOVEMENT_OPTIONS = ("continue", "both", "none")
COND_LABEL = {"adamw": "AdamW", "jump_lookahead": "Jump + lookahead", "jump_immediate": "Jump + immediate",
              "gradient_lookahead": "Gradient + lookahead", "random_lookahead": "Random + lookahead", "immediate_wsp": "Immediate WSP",
              "tawsp": "TA-WSP", "adamw_matched_tawsp_seconds": "AdamW, equal compute", "tawsp_fb": "TA-WSP + track record",
              "adamw_matched_tawsp_fb_seconds": "AdamW, equal compute", "rule_steer": "Jump rule, pushes kept",
              "claude_steer": "Claude, pushes kept"}
MANUAL_STEPS = ("analysis", "poster", "final")
EXIT_MARK = "[ui] exit code "


def _rj(p: Path) -> Any:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _jsonl(p: Path) -> list[dict[str, Any]]:
    out = []
    try:
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    return out


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def _newest(d: Path) -> float:
    best = _mtime(d)
    try:
        for f in d.iterdir():
            best = max(best, _mtime(f))
    except OSError:
        pass
    return best


def prompt_tokens(cost: dict[str, Any], backend: str | None) -> int:
    """All input tokens of a round. Claude reports cache writes and reads apart from input_tokens; OpenAI (Codex)
    counts cached input inside input_tokens already."""
    n = int(cost.get("input_tokens") or 0) + int(cost.get("cache_write_tokens") or 0)
    return n if backend == "codex" else n + int(cost.get("cache_read_tokens") or 0)


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


# ---------------------------------------------------------------------------------------------------- jobs
class Jobs:
    """Starts whitelisted commands in their own session and tracks them across UI restarts."""

    def __init__(self, root: Path, spec: dict[str, dict[str, Any]]):
        self.root = root
        self.spec = spec
        self.dir = root / "runs" / "logs" / "ui_jobs"
        self.index = self.dir / "jobs.json"
        self.lock = threading.Lock()
        self.procs: dict[str, subprocess.Popen] = {}
        loaded = _rj(self.index)
        self.jobs: list[dict[str, Any]] = loaded if isinstance(loaded, list) else []

    def _save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.index.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.jobs[-200:], indent=1))
        tmp.replace(self.index)

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    @staticmethod
    def _reap(pid: int) -> int | None:
        """Exit code of a finished child started before this server re-executed itself (Popen no longer knows it,
        so it would stay a zombie and look alive). None if it still runs or is not our child."""
        try:
            done, status = os.waitpid(pid, os.WNOHANG)
        except OSError:
            return None
        return os.waitstatus_to_exitcode(status) if done else None

    def _exit_from_log(self, job: dict[str, Any]) -> int | None:
        try:
            with open(job["log"], "rb") as f:
                f.seek(max(0, os.path.getsize(job["log"]) - 4096))
                tail = f.read().decode(errors="replace")
        except OSError:
            return None
        m = re.findall(re.escape(EXIT_MARK) + r"(-?\d+)", tail)
        return int(m[-1]) if m else None

    def refresh(self) -> None:
        changed = False
        for job in self.jobs:
            if job["status"] != "running":
                continue
            proc = self.procs.get(job["id"])
            if proc is not None:
                rc = proc.poll()
            else:
                rc = self._reap(job["pid"])
                if rc is None and not self._alive(job["pid"]):
                    rc = self._exit_from_log(job)
            if proc is None and rc is None and not self._alive(job["pid"]):
                job.update(status="ended", ended=time.time())  # finished while the UI was down, no exit code
                changed = True
            elif rc is not None:
                job.update(status="done" if rc == 0 else ("cancelled" if job.get("cancel_requested") else "failed"),
                           returncode=rc, ended=time.time())
                self.procs.pop(job["id"], None)
                changed = True
        if changed:
            self._save()

    def running(self) -> list[dict[str, Any]]:
        return [j for j in self.jobs if j["status"] == "running"]

    def start(self, key: str, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
        if key not in self.spec:
            raise ValueError(f"unknown step command {key!r}")
        with self.lock:
            self.refresh()
            sp = self.spec[key]
            light = bool(sp.get("light"))
            busy = [j for j in self.running() if bool(self.spec.get(j["key"], {}).get("light")) == light]
            if busy:
                raise RuntimeError(f"“{busy[0]['title']}” is still running. " + ("Wait for it to finish." if light else
                                   "Wait for it, or stop it first: the steps share the laptop's GPU."))
            env_add = {**sp.get("env", {}), **(extra_env or {})}
            argv = sp["argv"]
            shown = " ".join(f"{k}={shlex.quote(v)}" for k, v in sp.get("env", {}).items())
            shown = (shown + " " if shown else "") + " ".join(shlex.quote(a) for a in argv)
            jid = time.strftime("%Y%m%d-%H%M%S") + "-" + key
            self.dir.mkdir(parents=True, exist_ok=True)
            log = self.dir / f"{jid}.log"
            script = " ".join(shlex.quote(a) for a in argv) + f'; code=$?; echo; echo "{EXIT_MARK}$code"; exit $code'
            env = {**os.environ, **env_add, "PYTHONUNBUFFERED": "1", "TAWSP_UI": "1"}
            with open(log, "wb") as f:
                f.write(f"[ui] {sp['title']}\n[ui] $ {shown}\n[ui] started {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n".encode())
                f.flush()
                proc = subprocess.Popen(["bash", "-c", script], cwd=self.root, stdout=f, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, env=env, start_new_session=True)
            job = {"id": jid, "key": key, "title": sp["title"], "command": shown, "pid": proc.pid, "status": "running",
                   "started": time.time(), "ended": None, "returncode": None, "log": str(log)}
            self.jobs.append(job)
            self.procs[jid] = proc
            self._save()
            return job

    def cancel(self, jid: str) -> dict[str, Any]:
        with self.lock:
            self.refresh()
            job = next((j for j in self.jobs if j["id"] == jid), None)
            if job is None:
                raise ValueError("no such job")
            if job["status"] != "running":
                return job
            job["cancel_requested"] = True
            try:
                os.killpg(job["pid"], signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            proc = self.procs.get(jid)
            if proc is not None:
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(job["pid"], signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
            job.update(status="cancelled", ended=time.time())
            self.procs.pop(jid, None)
            self._save()
            return job

    def get(self, jid: str, tail_bytes: int = 96_000) -> dict[str, Any]:
        self.refresh()
        job = next((j for j in self.jobs if j["id"] == jid), None)
        if job is None:
            raise ValueError("no such job")
        text = ""
        try:
            size = os.path.getsize(job["log"])
            with open(job["log"], "rb") as f:
                f.seek(max(0, size - tail_bytes))
                text = f.read().decode(errors="replace")
            if size > tail_bytes:
                text = "[ui] … earlier output is in " + job["log"] + "\n" + text.split("\n", 1)[-1]
        except OSError:
            pass
        text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)
        text = "\n".join(line.rsplit("\r", 1)[-1] for line in text.split("\n"))  # progress bars: keep the last state
        return {"job": job, "log": text}


# ---------------------------------------------------------------------------------------------------- plan
class Plan:
    def __init__(self, root: Path, runs: Path, config_path: Path, protocol_path: Path,
                 spec: dict[str, dict[str, Any]] | None = None, docker_checks: bool = True):
        self.root = root.resolve()
        self.runs = runs.resolve()
        self.config_path = config_path.resolve()
        self.protocol_path = protocol_path if protocol_path.is_absolute() else (self.root / protocol_path)
        self.progress_path = self.root / "plan" / "progress.json"
        rel_cfg = os.path.relpath(self.config_path, self.root)
        rel_prot = os.path.relpath(self.protocol_path, self.root)
        self.spec = spec if spec is not None else self.default_spec(rel_cfg, rel_prot)
        self.jobs = Jobs(self.root, self.spec)
        self.lock = threading.Lock()
        self._docker: dict[str, Any] = {"checked_at": None, "pending": docker_checks}
        self._wake = threading.Event()
        if docker_checks:
            threading.Thread(target=self._docker_loop, daemon=True).start()

    @staticmethod
    def default_spec(cfg: str, prot: str) -> dict[str, dict[str, Any]]:
        stage = lambda s: ["bash", "scripts/prepare_freeze.sh"]  # noqa: E731 - the stage is chosen by STAGES
        env = lambda s: {"STAGES": s, "CFG": cfg}  # noqa: E731
        tawsp = ".venv/bin/tawsp"
        return {
            "tests": {"title": "Test suite", "argv": stage("tests"), "env": env("tests")},
            "lr": {"title": "Learning-rate check (3.2e-3)", "argv": stage("lr"), "env": env("lr")},
            "image": {"title": "Build the GPT editor image", "argv": stage("image"), "env": env("image")},
            "check": {"title": "First live editor round", "argv": stage("check"), "env": env("check")},
            "preview": {"title": "Preview without the LLM", "argv": stage("preview"), "env": env("preview")},
            "preview_llm": {"title": "Preview with the LLM editor", "argv": stage("preview_llm"), "env": env("preview_llm")},
            "replicate": {"title": "Replication, seeds 1 and 2", "argv": stage("replicate"), "env": env("replicate")},
            "freeze": {"title": "Freeze the protocol", "argv": stage("freeze"), "env": env("freeze")},
            "core": {"title": "Core experiments (steps 7–10)", "argv": stage("core"), "env": env("core")},
            # later parts run from their own script, so a running part 1 never has its script edited underneath it
            "full": {"title": "Core runs, part 2: full scale", "argv": ["bash", "scripts/more_runs.sh"], "env": {"STAGES": "full"}},
            "full_report": {"title": "Rebuild the part 2 report", "argv": [tawsp, "report", "--config", FULL_CFG]},
            "part3_ceiling": {"title": "Part 3, step 1: how much room? (the rule alone)", "argv": ["bash", "scripts/more_runs.sh"],
                              "env": {"STAGES": "part3_ceiling"}},
            "part3_practice": {"title": "Part 3, step 2: Claude on practice seeds", "argv": ["bash", "scripts/more_runs.sh"],
                               "env": {"STAGES": "part3_practice"}},
            "part3_test": {"title": "Part 3, step 3: lock it and test on seeds 6–10", "argv": ["bash", "scripts/more_runs.sh"],
                           "env": {"STAGES": "part3_test"}},
            "part3_report": {"title": "Rebuild the Part 3 report", "argv": [tawsp, "steer-report", "--config", P3_CFG]},
            "part4_bundle": {"title": "Part 4: pack the code for Colab", "argv": ["bash", "scripts/bundle_part4.sh"], "light": True},
            "part4_report": {"title": "Rebuild the Part 4 report", "argv": [tawsp, "steer-report", "--config", P4_CFG]},
            "report": {"title": "Rebuild the main report", "argv": [tawsp, "report", "--config", cfg]},
            "preview_report": {"title": "Rebuild the preview report",
                               "argv": [tawsp, "report", "--config", cfg, "--set", "study.name=wt2_preview_v2"]},
            "test_eval": {"title": "Test-set evaluation (once)",
                          "argv": [tawsp, "test-eval", "--config", cfg, "--protocol", prot, "--confirm-frozen"]},
            "share": {"title": "Share results with the team", "argv": ["bash", "scripts/share_results.sh"], "light": True},
            "update": {"title": "Get the team's latest", "argv": ["bash", "scripts/update_from_team.sh"], "light": True},
        }

    # ------------------------------------------------------------------------------------------ helpers
    def cfg_json(self) -> dict[str, Any]:
        return _rj(self.config_path) or {}

    @property
    def study(self) -> str:
        return (self.cfg_json().get("study") or {}).get("name", "wt2_main")

    def preview_study(self) -> str:
        return "wt2_preview_v2"

    def progress(self) -> dict[str, Any]:
        p = _rj(self.progress_path)
        return p if isinstance(p, dict) else {}

    def _write_progress(self, p: dict[str, Any]) -> None:
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(p, indent=2) + "\n")
        tmp.replace(self.progress_path)

    def _git(self, *args: str) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=self.root, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout if r.returncode == 0 else None

    def who(self) -> str:
        return (self._git("config", "user.name") or "").strip() or os.environ.get("USER", "someone")

    # ------------------------------------------------------------------------------------------ docker
    def _docker_loop(self) -> None:
        while True:
            self._docker = {**self._docker, "pending": True}
            self._docker = {**self.docker_check(), "pending": False}
            self._wake.wait(timeout=300)
            self._wake.clear()

    def docker_refresh(self) -> None:
        self._docker = {**self._docker, "pending": True}
        self._wake.set()

    def docker_check(self) -> dict[str, Any]:
        """What the selected editor needs before a live round: the Docker image and ChatGPT login for GPT,
        the Claude Code login for Claude through the user's account, an API key for the Claude API."""
        out: dict[str, Any] = {"checked_at": time.time(), "backend": None, "docker": False, "image_state": None,
                               "login": None, "login_text": None, "error": None}
        try:
            from ..config import Config
            from ..editor import codex as cx

            cfg = Config.load(str(self.config_path), [])
            out["backend"] = cfg.editor.backend
            if cfg.editor.backend == "claude_code":
                return {**out, **self._claude_code_check(cfg.editor.claude_code_bin)}
            if cfg.editor.backend == "claude":
                has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
                return {**out, "login": has_key or None,
                        "login_text": "ANTHROPIC_API_KEY is set" if has_key else "No ANTHROPIC_API_KEY in the shell that started the UI"}
            if cfg.editor.backend != "codex":
                return {**out, "login": True, "login_text": "No login needed"}
            out["image"] = cfg.editor.codex_image
            r = subprocess.run([cfg.editor.docker_bin, "version", "--format", "{{.Server.Version}}"],
                               capture_output=True, text=True, timeout=20)
            out["docker"] = r.returncode == 0
            if not out["docker"]:
                out["error"] = "Docker is not running. Start Docker Desktop, then check again."
                return out
            labels = cx.image_labels(cfg)
            if labels is None:
                out["image_state"] = "missing"
                return out
            out["image_state"] = "ok" if labels.get("tawsp.build_sha256") == cx.build_sha256() else "stale"
            if out["image_state"] == "ok":
                ok, text = cx.login_status(cfg)
                out["login"], out["login_text"] = bool(ok), text
        except FileNotFoundError:
            out["error"] = "Docker is not installed or not on PATH."
        except Exception as e:  # noqa: BLE001 - a status check must never break the page
            out["error"] = f"{type(e).__name__}: {e}"[:300]
        return out

    @staticmethod
    def _claude_code_check(binary: str) -> dict[str, Any]:
        """Is the Claude Code CLI installed and logged in to a Claude account? Same environment as the rounds
        (no API key), so this reports the account the rounds will use. The email is never read out."""
        from ..editor.claude_code import ClaudeCodeEditor

        path = shutil.which(binary) or (binary if Path(binary).exists() else None)
        if path is None:
            return {"cli": None, "login": False, "error": f"The Claude Code CLI ('{binary}') is not installed or not on PATH."}
        env = ClaudeCodeEditor._env()
        ver = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=30, env=env)
        out: dict[str, Any] = {"cli": ver.stdout.strip() or None}
        if "CLAUDE_CODE_OAUTH_TOKEN" in os.environ:
            return {**out, "login": True, "login_text": "long-lived token (CLAUDE_CODE_OAUTH_TOKEN)"}
        st = subprocess.run([path, "auth", "status"], capture_output=True, text=True, timeout=30, env=env)
        try:
            d = json.loads(st.stdout)
        except ValueError:
            return {**out, "login": None, "login_text": "login state unknown: the first round will report any problem"}
        if not d.get("loggedIn"):
            return {**out, "login": False}
        plan = str(d.get("subscriptionType") or "").strip()
        how = "Claude account" if d.get("authMethod") == "claude.ai" else str(d.get("authMethod") or "logged in")
        return {**out, "login": True, "login_text": f"{how}, {plan.capitalize()} plan" if plan else how}

    # ------------------------------------------------------------------------------------------ data per step
    def git_info(self) -> dict[str, Any]:
        head = (self._git("log", "-1", "--format=%h%x1f%s%x1f%an%x1f%cr") or "").strip().split("\x1f")
        porcelain = self._git("status", "--porcelain", "--", *CODE_PATHS)
        branch = (self._git("status", "-sb") or "").splitlines()[:1]
        files = [line[3:] for line in (porcelain or "").splitlines() if line.strip()]
        return {"available": porcelain is not None, "head": dict(zip(("hash", "subject", "author", "when"), head)) if len(head) == 4 else None,
                "uncommitted": files[:40], "n_uncommitted": len(files), "branch": branch[0][3:] if branch else None}

    def lr_data(self) -> dict[str, Any]:
        pilot = self.runs / self.study / "pilot"
        rows: dict[tuple[float, int], dict[str, Any]] = {}
        for p in sorted(pilot.glob("lr_report*.json")):
            for r in (_rj(p) or {}).get("rows", []):
                try:
                    rows[(float(r["lr"]), int(r["seed"]))] = r
                except (KeyError, TypeError, ValueError):
                    pass
        table = []
        for lr in sorted({k[0] for k in rows}):
            per = [{"seed": s, "sel_ppl": math.exp(r["sel_nll"]) if _finite(r.get("sel_nll")) else None}
                   for (l, s), r in sorted(rows.items()) if l == lr]
            vals = [rows[(lr, p["seed"])]["sel_nll"] for p in per if p["sel_ppl"] is not None]
            table.append({"lr": lr, "seeds": per, "mean_sel_ppl": math.exp(sum(vals) / len(vals)) if vals and len(vals) == len(per) else None,
                          "n": len(per), "diverged": len(per) - len(vals)})
        curves = []
        for d in sorted(self.runs.glob(f"{self.study}__pilot_lr*")):
            try:
                lr = float(d.name.split("__pilot_lr", 1)[1])
            except ValueError:
                continue
            by_step: dict[int, list[float]] = {}
            for m in d.glob("adamw/seed_*/metrics.jsonl"):
                for rec in _jsonl(m):
                    if _finite(rec.get("sel_nll")) and rec.get("step") is not None:
                        by_step.setdefault(int(rec["step"]), []).append(rec["sel_nll"])
            pts = [[s, math.exp(sum(v) / len(v))] for s, v in sorted(by_step.items()) if s > 0]
            if pts:
                curves.append({"lr": lr, "points": pts})
        curves.sort(key=lambda c: c["lr"])
        tested = any(abs(r["lr"] - LR_CANDIDATE) < 1e-12 for r in table)
        running = any(abs(c["lr"] - LR_CANDIDATE) < 1e-12 for c in curves) and not tested
        return {"table": table, "curves": curves, "decision": _rj(pilot / "lr_decision.json"), "tested": tested,
                "running_dirs": running, "current": (self.cfg_json().get("optim") or {}).get("lr"),
                "candidate": LR_CANDIDATE, "baseline": LR_CURRENT}

    def _check_round(self, d: Path) -> dict[str, Any]:
        """One live editor round, in the terms step 3 explains: what the editor did and how each suggestion did."""
        s = _rj(d / "summary.json") or {}
        w = _rj(d / "workspace_log.json") or {}
        rnd = s.get("round") or {}
        cost = s.get("proposal_cost") or {}
        cands = rnd.get("candidates") or []
        noop = next((c for c in cands if c.get("patch_id") == "noop"), None)
        attempts = w.get("attempts") or []
        why = {a.get("candidate_index"): a.get("rationale") for a in attempts if a.get("valid")}

        def gap(c: dict[str, Any], key: str) -> float | None:
            a, b = (noop or {}).get(key), c.get(key)
            return a - b if _finite(a) and _finite(b) else None  # positive = lower loss than making no edit

        sugg = []
        for c in cands:
            if c is noop:
                continue
            m = re.search(r"-c(\d+)$", str(c.get("patch_id") or ""))
            sugg.append({"n": len(sugg) + 1, "why": why.get(int(m.group(1))) if m else None, "matrices": len(c.get("matrices") or []),
                         "now": gap(c, "sel_nll_u0"), "after": gap(c, "sel_nll_uh"), "kept": bool(c.get("selected")),
                         "excluded": bool(c.get("excluded"))})
        drop = (noop["sel_nll_u0"] - noop["sel_nll_uh"]) if noop and _finite(noop.get("sel_nll_u0")) and _finite(noop.get("sel_nll_uh")) else None
        return {"finished": bool(s), "round_id": os.path.relpath(d, self.runs), "when": d.stat().st_mtime,
                "backend": s.get("backend"), "model": s.get("model"), "effort": s.get("effort"), "stop": s.get("editor_stop"),
                "accepted": s.get("accepted_edit"), "wall_seconds": s.get("wall_seconds"),
                "editor_seconds": cost.get("editor_wall_seconds"), "horizon": rnd.get("horizon"),
                "looks": cost.get("inspection_calls_used"), "tests": cost.get("probe_batches_used"),
                "tries": cost.get("attempts_used"), "suggestions": sugg,
                "broken": [str(a.get("error") or "")[:300] for a in attempts if not a.get("valid")],
                "noop_drop": drop, "finish_note": w.get("finish_note"),
                "submissions_mode": (((_rj(d / "config.json") or {}).get("config") or {}).get("editor") or {}).get("submissions", "optional"),
                "input_tokens": prompt_tokens(cost, s.get("backend")) if cost else None, "output_tokens": cost.get("output_tokens"),
                "cached_tokens": int(cost.get("cache_read_tokens") or 0) + int(cost.get("cache_write_tokens") or 0),
                "calls": s.get("workspace_calls"), "candidates": rnd.get("n_candidates")}

    def check_data(self) -> dict[str, Any]:
        base = self.runs / self.preview_study() / "editor_check"
        dirs = sorted((d for d in base.glob("seed_*/step_*") if d.is_dir()), key=_newest)
        if not dirs:
            return {"found": False}
        rounds = [self._check_round(d) for d in dirs[-12:]]
        return {"found": True, **rounds[-1], "n_checks": len(dirs), "history": rounds[::-1]}

    def grid(self, study: str, conds: list[str], seeds: list[int]) -> dict[str, Any]:
        root = self.runs / study
        fails = {(f.get("condition"), f.get("seed")) for f in _jsonl(root / "failures.jsonl")}
        now, cells = time.time(), {}
        for c in conds:
            for s in seeds:
                d = root / c / f"seed_{s}"
                if (d / "summary.json").exists():
                    st = "done"
                elif d.exists():
                    st = "running" if now - _newest(d) < 900 or now - _newest(d / "rounds") < 900 else "partial"
                else:
                    st = "failed" if (c, s) in fails else "todo"
                if st != "done" and (c, s) in fails and st != "running":
                    st = "failed"
                n_rounds = len(list((d / "rounds").glob("step_*/round.json"))) if (d / "rounds").exists() else 0
                cells[f"{c}|{s}"] = {"status": st, "rounds": n_rounds}
                if st == "done":  # the final score, so the page can show results as runs finish (the settings are frozen)
                    fin = (_rj(d / "summary.json") or {}).get("final") or {}
                    if _finite(fin.get("audit_nll")):
                        cells[f"{c}|{s}"]["nll"] = fin["audit_nll"]
        return cells

    def pools(self, study: str, seeds: list[int], names: list[str] | None = None) -> dict[str, Any]:
        root = self.runs / study / "shared"
        cells = {}
        for p in names or POOLS:
            for s in seeds:
                d = root / p / f"seed_{s}"
                st = "done" if (d / "summary.json").exists() else ("running" if d.exists() and time.time() - _newest(d) < 900
                                                                     else "partial" if d.exists() else "todo")
                cells[f"{p}|{s}"] = {"status": st}
        return cells

    # ------------------------------------------------------------------ Part 3 (steering)
    @staticmethod
    def _steer_compact(rep: Any) -> dict[str, Any] | None:
        """The parts of a steer report (tawsp steer-report) the page shows."""
        if not isinstance(rep, dict):
            return None
        stat = lambda st: {k: (st or {}).get(k) for k in ("mean", "ci95", "n", "n_positive", "values")}  # noqa: E731
        methods = {}
        for c, m in (rep.get("methods") or {}).items():
            methods[c] = {k: m.get(k) for k in ("seeds", "diverged_seeds", "ends_better", "pushes", "passes", "extra_rounds",
                                                "alarms", "extra_compute_updates_mean", "editor_wall_seconds_mean")}
            for k in ("updates_sooner", "net_updates_sooner", "final_rel_ppl", "updates_sooner_selection_text"):
                methods[c][k] = stat(m.get(k))
            pn = m.get("plain_needs")  # Part 4: how many updates plain AdamW needs to match
            if pn:
                methods[c]["plain_needs"] = {"speedup_minus_1": stat(pn.get("speedup_minus_1")), "bounds": pn.get("bounds"),
                                             "updates": pn.get("updates")}
        return {"methods": methods, "claude_vs_rule": stat(rep.get("claude_vs_rule_updates_sooner")) if rep.get("claude_vs_rule_updates_sooner") else None,
                "watcher": rep.get("watcher_calibration"), "rule": rep.get("rule")}

    def _p3_cell(self, d: Path) -> str:
        if (d / "summary.json").exists():
            return "done"
        if (d / "diverged.json").exists():
            return "diverged"
        if d.exists():
            return "running" if time.time() - _newest(d) < 900 or time.time() - _newest(d / "rounds") < 900 else "partial"
        return "todo"

    def _steer_facts(self, run_dir: Path) -> tuple[list[dict[str, str]], str | None]:
        """For a running Part 3 Claude run: what is happening now, its last decision, and (for us only) its held-out lead
        over plain AdamW on the same seed; plus the round to open in Editor rounds."""
        rdirs = sorted((q for q in run_dir.glob("rounds/step_*") if q.name.split("_", 1)[1].isdigit()), key=lambda q: int(q.name.split("_", 1)[1]))
        facts: list[dict[str, str]] = []
        live = next((q for q in reversed(rdirs) if not (q / "round.json").exists()), None)
        rows = _jsonl(run_dir / "metrics.jsonl")
        step = int(rows[-1]["step"]) if rows else 0
        if live is not None:
            evs = _jsonl(live / "live.jsonl")
            t0 = next((e.get("t") for e in evs if e.get("kind") == "round_start"), None)
            secs = (time.time() - t0) if t0 else None
            looks = sum(1 for e in evs if e.get("kind") == "tool" and e.get("charged_inspection"))
            facts.append({"label": "Now", "text": f"update {int(live.name.split('_', 1)[1]):,}: Claude is deciding, push or pass"
                          + (f" ({int(secs // 60)}:{int(secs % 60):02d}, {looks} look{'s' if looks != 1 else ''})" if secs is not None else "")})
        else:
            facts.append({"label": "Now", "text": f"training, update {step:,}"})
        done = [q for q in rdirs if (q / "round.json").exists()]
        if done:
            r = _rj(done[-1] / "round.json") or {}
            extra = " (extra round, watcher)" if r.get("kind") == "alarm" else ""
            mx = r.get("max_share_of_cap")
            facts.append({"label": "Last decision", "text": f"update {int(r.get('step', 0)):,}{extra}: " + (
                f"pushed {len(r.get('matrices') or [])} matrices" + (f", the largest {mx * 100:.0f}% of its cap" if mx is not None else "") if r.get("pushed") else "passed")})
        aud = {int(x["step"]): float(x["audit_nll"]) for x in rows if _finite(x.get("audit_nll"))}
        for ref in (run_dir.parent.parent / "adamw" / run_dir.name, self.runs / P3_CEIL / "adamw" / run_dir.name):
            a = {int(x["step"]): float(x["audit_nll"]) for x in _jsonl(ref / "metrics.jsonl") if _finite(x.get("audit_nll")) and x.get("phase") != "post_round"}
            common = [k for k in aud if k in a]
            if common:
                k = max(common)
                lead = (1 - math.exp(aud[k] - a[k])) * 100
                facts.append({"label": "Ahead of plain training" if lead >= 0 else "Behind plain training",
                              "text": f"{lead:+.2f}% at update {k:,} (held-out; Claude never sees this)"})
                break
        rid = os.path.relpath(live if live is not None else done[-1], self.runs) if (live is not None or done) else None
        return facts, rid

    def part3_data(self) -> dict[str, Any]:
        from ..experiments import ceiling_combo_name

        cfg3 = _rj(self.root / P3_CFG) or {}
        settings = {"rho": (cfg3.get("edit") or {}).get("rho"), "every": (cfg3.get("steer") or {}).get("every"),
                    "alarm_margin": (cfg3.get("steer") or {}).get("alarm_margin")}
        # step 1: the rule alone
        ceil = self.runs / P3_CEIL
        cells: dict[str, Any] = {}
        current = None
        for s in P3_PRACTICE_SEEDS:
            st = self._p3_cell(ceil / "adamw" / f"seed_{s}")
            cells[f"adamw|{s}"] = {"status": st}
            if st == "running" and current is None:
                current = {"dir": str(ceil / "adamw" / f"seed_{s}"), "seed": s, "label": "Plain AdamW"}
        by_every = {}
        for ev in P3_EVERY:
            n = 0
            for cap in P3_CAPS:
                name = ceiling_combo_name(cap, ev)
                for s in P3_PRACTICE_SEEDS:
                    d = ceil / "combos" / name / "rule_steer" / f"seed_{s}"
                    st = self._p3_cell(d)
                    cells[f"{name}|{s}"] = {"status": st}
                    n += st in ("done", "diverged")
                    if st == "running" and current is None:
                        current = {"dir": str(d), "seed": s, "label": f"The rule, cap {cap * 100:g}%, a push every {ev} updates"}
            by_every[str(ev)] = n
        adamw_done = sum(cells[f"adamw|{s}"]["status"] == "done" for s in P3_PRACTICE_SEEDS)
        crep = _rj(ceil / "ceiling_report.json")
        ceiling_rows = None
        if isinstance(crep, dict):
            stat = lambda st: {k: (st or {}).get(k) for k in ("mean", "ci95", "n", "n_positive")}  # noqa: E731
            ceiling_rows = [{"combo": r.get("combo"), "rho": r.get("rho"), "every": r.get("every"), "seeds": r.get("seeds"),
                             "diverged": len(r.get("diverged_seeds") or []), "ends_better": r.get("ends_better"),
                             "updates_sooner": stat(r.get("updates_sooner")), "net": stat(r.get("net_updates_sooner")),
                             "final_rel_ppl": stat(r.get("final_rel_ppl")),
                             "before": stat(r.get("updates_sooner_before_push")) if r.get("updates_sooner_before_push") else None,
                             "ends_better_before": r.get("ends_better_before_push")} for r in crep.get("rows") or []]
        # step 2: Claude on practice seeds (the newest practice study)
        studies = sorted((d for d in self.runs.glob(P3_PRACTICE + "*") if d.is_dir()), key=_newest)
        pstudy = studies[-1].name if studies else P3_PRACTICE
        # step 3: the test
        grid = self.grid(P3_STUDY, P3_CONDS, P3_SEEDS)
        return {
            "settings": settings,
            "ceiling": {"cells": cells, "adamw_done": adamw_done, "by_every": by_every, "current": current,
                        "done": adamw_done + sum(by_every.values()), "total": 4 + 16 * len(P3_EVERY),
                        "report": ceiling_rows, "best": (crep or {}).get("best") if isinstance(crep, dict) else None,
                        "best_before": (crep or {}).get("best_before_push") if isinstance(crep, dict) else None,
                        "watcher": (crep or {}).get("watcher_calibration") if isinstance(crep, dict) else None,
                        "caps": P3_CAPS, "every": P3_EVERY, "seeds": P3_PRACTICE_SEEDS},
            "practice": {"study": pstudy, "studies": [d.name for d in studies], "seeds": P3_PRACTICE_SEEDS,
                         "grid": self.grid(pstudy, ["claude_steer"], P3_PRACTICE_SEEDS),
                         "report": self._steer_compact(_rj(self.runs / pstudy / "steer_report.json"))},
            "test": {"grid": grid, "conds": P3_CONDS, "seeds": P3_SEEDS,
                     "report": self._steer_compact(_rj(self.runs / P3_STUDY / "steer_report.json"))},
            "frozen": (self.root / P3_PROTOCOL).exists(),
        }

    def part4_data(self) -> dict[str, Any]:
        """Part 4 runs on Colab: what has been copied back into runs/ (from MyDrive/tawsp_part4/runs), and the code bundle."""
        t4 = any((self.runs / (P4_T4_STUDY + suf)).exists() for suf in ("", "_lr", "_practice"))
        study, cfg_path, prot = (P4_T4_STUDY, P4_T4_CFG, P4_T4_PROTOCOL) if t4 else (P4_STUDY, P4_CFG, P4_PROTOCOL)
        lr_study, practice = study + "_lr", study + "_practice"
        cfg4 = _rj(self.root / cfg_path) or {}
        seeds = list(((cfg4.get("study") or {}).get("eval_seeds")) or P4_SEEDS)
        conds = [c for c in P4_CONDS if not (t4 and c == "adamw_x0.5")]
        grid_lrs = list(((cfg4.get("study") or {}).get("lr_grid")) or [])
        lr_rows = []
        for lr in grid_lrs:
            d = self.runs / lr_study / f"lr_{lr!r}" / "adamw" / f"seed_{P4_PRACTICE_SEED}"
            fin = ((_rj(d / "summary.json") or {}).get("final")) or {}
            lr_rows.append({"lr": lr, "status": self._p3_cell(d), "sel_ppl": fin.get("sel_ppl"), "audit_ppl": fin.get("audit_ppl")})
        bundle = self.root / "dist" / "part4_code.zip"
        newest = 0.0
        for rel in P4_CODE:
            q = self.root / rel
            if q.is_dir():
                newest = max([newest] + [f.stat().st_mtime for f in q.rglob("*") if f.is_file() and "__pycache__" not in f.parts])
            elif q.exists():
                newest = max(newest, q.stat().st_mtime)
        b_mtime = bundle.stat().st_mtime if bundle.exists() else None
        lr_now = (cfg4.get("optim") or {}).get("lr")
        live = self._p4_live().view(lambda s: self._p4_plain(study, lr_now, s)) if t4 else None
        return {
            "live": live,
            "settings": {"lr": (cfg4.get("optim") or {}).get("lr"), "lr_grid": grid_lrs,
                         "every": (cfg4.get("steer") or {}).get("every"), "total_steps": (cfg4.get("train") or {}).get("total_steps")},
            "variant": "t4" if t4 else "a100", "study": study,
            "lr": {"rows": lr_rows, "choice": _rj(self.runs / lr_study / "choice.json"), "seed": P4_PRACTICE_SEED},
            "practice": {"grid": self.grid(practice, ["rule_steer", "claude_steer"], [P4_PRACTICE_SEED]),
                         "seeds": [P4_PRACTICE_SEED],
                         "report": self._steer_compact(_rj(self.runs / practice / "steer_report.json"))},
            "test": {"grid": self.grid(study, conds, seeds), "conds": conds, "seeds": seeds,
                     "report": self._steer_compact(_rj(self.runs / study / "steer_report.json"))},
            "frozen": (self.root / prot).exists(),
            "bundle": {"exists": bundle.exists(), "mtime": b_mtime, "stale": bool(b_mtime is None or newest > b_mtime)},
        }

    def simple(self) -> dict[str, Any]:
        """The app's front page (simple.html): what runs now, what we found so far, what comes next. Short on purpose:
        the detailed page (/full) keeps everything else."""
        p4 = self.part4_data()
        found: list[dict[str, str]] = []
        core = (_rj(self.runs / self.study / "report.json") or {}).get("experiment_a") or {}
        vs = {r.get("condition"): (r.get("vs_baseline") or {}) for r in core.get("rows") or []}
        if _finite((vs.get("tawsp") or {}).get("rel_ppl_improvement_mean")):
            cl, jp = vs["tawsp"], vs.get("jump_lookahead") or {}
            jtxt = (f" The simple jump rule did a little better: {jp['rel_ppl_improvement_mean'] * 100:.2f}% lower, on "
                    f"{jp.get('n_positive')} of {jp.get('n')} seeds." if _finite(jp.get("rel_ppl_improvement_mean")) else "")
            found.append({"part": "Part 1", "what": "Tiny model. Claude suggests weight edits; a judge keeps the best one.",
                          "result": f"Claude ended level with plain AdamW: {cl['rel_ppl_improvement_mean'] * 100:.2f}% lower "
                                    f"perplexity, better on {cl.get('n_positive')} of {cl.get('n')} seeds.{jtxt}"})
        m3 = (_rj(self.runs / P3_STUDY / "steer_report.json") or {}).get("methods") or {}
        us, fr = (m3.get("claude_steer") or {}).get("updates_sooner") or {}, (m3.get("claude_steer") or {}).get("final_rel_ppl") or {}
        if _finite(us.get("mean")):
            rus = ((m3.get("rule_steer") or {}).get("updates_sooner") or {}).get("mean")
            found.append({"part": "Part 3", "what": "Same tiny model. Claude steers training: one edit every 250 updates, always kept.",
                          "result": f"Claude got to plain AdamW's final quality {us['mean']:,.0f} updates sooner (out of 2,000)"
                                    + (f" and ended {fr['mean'] * 100:.1f}% lower in perplexity" if _finite(fr.get("mean")) else "")
                                    + f", on {us.get('n_positive')} of {us.get('n')} seeds."
                                    + (f" The jump rule: {rus:,.0f} updates sooner." if _finite(rus) else "")})
        L = p4.get("live") or {}
        running = L.get("status") in ("running", "queued") and not L.get("over")
        t_rep, p_rep = (p4.get("test") or {}).get("report"), (p4.get("practice") or {}).get("report")
        pn = (((t_rep or {}).get("methods") or {}).get("claude_steer") or {}).get("plain_needs") or {}
        sp = (pn.get("speedup_minus_1") or {}).get("mean")
        pm = (p_rep or {}).get("methods") or {}
        p_us = lambda c: ((pm.get(c) or {}).get("updates_sooner") or {}).get("mean")  # noqa: E731
        lr = (p4.get("settings") or {}).get("lr")
        if _finite(sp):
            r4 = f"On the test seed, plain AdamW needs {1 + sp:.2f} times the updates to match Claude."
        elif _finite(p_us("claude_steer")):
            r4 = (f"Practice (seed 301): Claude got to plain AdamW's final quality {p_us('claude_steer'):,.0f} updates sooner"
                  + (f"; the jump rule {p_us('rule_steer'):,.0f}." if _finite(p_us("rule_steer")) else "."))
        else:
            r4 = (f"Learning rate picked ({lr}). " if lr else "") + ("Practice is running now." if running and L.get("session") == "practice"
                                                                     else "Practice comes next.")
        found.append({"part": "Part 4", "what": "GPT-3 Small (125 million weights) on web text, the GPT-3 recipe, on Kaggle. Same steering as Part 3.",
                      "result": r4})
        if _finite(sp):
            nxt = "Write it up: the analysis, the poster (due Dec 2) and the final report (due Dec 10)."
        elif p4.get("frozen"):
            nxt = "The test on Kaggle (two sessions, about 11 hours), then the report."
        elif running and L.get("session") == "practice":
            nxt = "When practice ends, we look at it together. Then we lock the settings and run the test seed on Kaggle (two sessions, about 11 hours)."
        elif p_rep:
            nxt = "Look at practice together, then lock the settings and run the test seed."
        else:
            nxt = "Practice on Kaggle: Claude, then the jump rule, on seed 301."
        return {"now": time.time(), "live": L or None, "found": found, "next": nxt, "session_runs": P4_SESSION_RUNS}

    def _p4_live(self) -> Any:
        """The running Kaggle session's log, streamed to this Mac (src/tawsp/ui/kaggle_live.py); started on first use."""
        if getattr(self, "_klive", None) is None:
            from .kaggle_live import KaggleLive

            self._klive = KaggleLive(self.root)
            self._klive.start()
        return self._klive

    def _p4_plain(self, study: str, lr: Any, seed: int) -> dict[str, Any] | None:
        """Plain AdamW's held-out curve on a seed from runs/ (the test's own run, else the learning-rate check's run at the
        chosen rate): perplexity on the selection text every 50 updates, the number every run prints as it goes."""
        cands = [(self.runs / study / "adamw" / f"seed_{seed}", "the test's plain AdamW run")]
        if lr is not None:
            cands.append((self.runs / f"{study}_lr" / f"lr_{lr!r}" / "adamw" / f"seed_{seed}",
                          f"plain AdamW from the learning-rate check (peak rate {lr})"))
        for d, src in cands:
            pts = [[int(r["step"]), math.exp(min(float(r["sel_nll"]), 50.0))] for r in _jsonl(d / "metrics.jsonl")
                   if _finite(r.get("sel_nll")) and isinstance(r.get("step"), int)]
            if pts:
                return {"points": pts, "source": src, "finished": (d / "summary.json").exists()}
        return None

    def report(self, study: str) -> dict[str, Any] | None:
        path = self.runs / study / "report.json"
        rep = _rj(path)
        if not isinstance(rep, dict):
            return None
        keep = ("mean", "ci95", "diffs", "seeds", "n", "p_signflip", "n_positive", "sd", "rel_ppl_improvement_mean")
        a = rep.get("experiment_a") or {}
        rows = []
        for r in a.get("rows", []):
            vs = r.get("vs_baseline")
            rows.append({"condition": r.get("condition"), "n": r.get("n"), "mean": r.get("mean"), "ppl": r.get("ppl_of_mean_nll"),
                         "acceptance": r.get("acceptance"), "vs": {k: vs.get(k) for k in keep} if vs else None})
        pick = lambda d: {k: d.get(k) for k in keep} if isinstance(d, dict) else None  # noqa: E731
        traj = {}
        for c, t in (rep.get("trajectories") or {}).items():
            g = t.get("G_vs_adamw")
            if g and g.get("steps"):
                traj[c] = {"steps": g["steps"], "mean": g["mean"]}
        expb = {}
        for pool, v in (rep.get("experiment_b") or {}).items():
            gp = v.get("G_pool_patches") or {}
            expb[pool] = {"u": v.get("u"), "G": {str(u): (gp.get(str(u)) or {}) for u in (v.get("u") or [])},
                          "agreement": v.get("selector_agreement_rate"), "H2": pick(v.get("H2_immediate_minus_lookahead")),
                          "twin": pick(v.get("patch_minus_svd_twin_G_final")), "look_acc": v.get("lookahead_accepts_rate"),
                          "imm_acc": v.get("immediate_accepts_rate"), "seeds": v.get("seeds")}
        rounds = {c: {"acceptance_by_step": v.get("acceptance_by_step"), "disagreement": v.get("lookahead_vs_immediate_disagreement_rate"),
                      "rounds": v.get("rounds")} for c, v in (rep.get("rounds") or {}).items()}
        return {"mtime": _mtime(path), "metric": a.get("metric"), "rows": rows,
                "pairwise": {k: pick(v) for k, v in (a.get("pairwise") or {}).items()},
                "matched": {k: pick(v) for k, v in (a.get("tawsp_vs_compute_matched") or {}).items()},
                "trajectories": traj, "experiment_b": expb, "rounds": rounds, "notes": rep.get("notes")}

    def replication_data(self) -> dict[str, Any]:
        base = self.runs / "nino_replication"
        seeds = []
        for d in sorted(base.glob("seed_*"), key=lambda p: int(p.name.split("_")[1]) if p.name.split("_")[1].isdigit() else 0):
            s = _rj(d / "summary.json")
            curve = (s or {}).get("curve") or _jsonl(d / "curve.jsonl")
            pts = [[c.get("nino_label_step") or (c.get("completed_steps", 0) + 1), c.get("val_ppl")] for c in curve if _finite(c.get("val_ppl"))]
            seeds.append({"seed": int(d.name.split("_")[1]), "done": s is not None, "points": pts,
                          "reached": (s or {}).get("reached_target_nino_label"), "best": (s or {}).get("best_val_ppl"),
                          "running": s is None and time.time() - _newest(d) < 1800})
        return {"seeds": seeds, "target": 147.0, "nino_steps": 13500}

    def freeze_data(self) -> dict[str, Any] | None:
        p = _rj(self.protocol_path)
        if not isinstance(p, dict):
            return None
        ed = p.get("editor") or {}
        return {"frozen_at": p.get("frozen_at_utc"), "protocol_hash": p.get("protocol_hash"), "config_hash": p.get("config_hash"),
                "prompt_version": p.get("prompt_version"), "notes": p.get("notes"),
                "editor": {k: ed.get(k) for k in ("backend", "model", "effort", "image", "image_id", "codex_version") if k in ed},
                "lr": ((p.get("config") or {}).get("optim") or {}).get("lr"),
                "movement_example": ((p.get("config") or {}).get("editor") or {}).get("movement_example", "continue"),
                "submissions": ((p.get("config") or {}).get("editor") or {}).get("submissions", "optional")}

    def test_data(self) -> dict[str, Any] | None:
        t = _rj(self.runs / self.study / "test_results.json")
        if not isinstance(t, dict):
            return None
        by: dict[str, list[float]] = {}
        for r in t.get("runs", []):
            if _finite(r.get("test_ppl")):
                by.setdefault(r["condition"], []).append(r["test_ppl"])
        return {"evaluated_at": t.get("evaluated_at_utc"),
                "rows": [{"condition": c, "n": len(v), "mean_ppl": sum(v) / len(v), "values": v} for c, v in by.items()]}

    # ------------------------------------------------------------------------------------------ decisions
    def save_decisions(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.protocol_path.exists():
            raise PermissionError("the protocol is frozen; decisions can no longer change")
        lr = body.get("lr")
        mov = body.get("movement_example")
        if lr not in ("1.6e-3", "3.2e-3"):
            raise ValueError("learning rate must be 1.6e-3 or 3.2e-3")
        if mov not in MOVEMENT_OPTIONS:
            raise ValueError(f"movement example must be one of {MOVEMENT_OPTIONS}")
        from ..editor.prompts import SUBMISSION_MODES

        sub = body.get("submissions") or (self.cfg_json().get("editor") or {}).get("submissions") or "optional"
        if sub not in SUBMISSION_MODES:
            raise ValueError(f"suggestions per round must be one of {SUBMISSION_MODES}")
        from .server import _patch_block

        text = self.config_path.read_text()
        text = _patch_block(text, "optim", {"lr": float(lr)})
        text = _patch_block(text, "editor", {"movement_example": mov, "submissions": sub})
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(text)
        tmp.replace(self.config_path)
        ed = self.cfg_json().get("editor") or {}
        who, at = self.who(), time.strftime("%Y-%m-%d %H:%M")
        p = self.progress()
        p["decisions"] = {"lr": lr, "movement_example": mov, "submissions": sub,
                          "editor": {k: ed.get(k) for k in ("backend", "model", "effort")},
                          "note": str(body.get("note") or "")[:2000], "by": who, "at": at}
        p.setdefault("log", []).append({"at": at, "by": who, "what": f"decisions: lr {lr}, movement example {mov}, "
                                        f"suggestions {'always all' if sub == 'all' else 'optional'}, editor "
                                        f"{ed.get('backend')} {ed.get('model')} ({ed.get('effort')})"})
        self._write_progress(p)
        return p

    def set_manual(self, step: str, done: bool) -> dict[str, Any]:
        if step not in MANUAL_STEPS:
            raise ValueError("this step is checked automatically")
        who, at = self.who(), time.strftime("%Y-%m-%d %H:%M")
        p = self.progress()
        p.setdefault("manual", {})[step] = {"done": bool(done), "by": who, "at": at}
        p.setdefault("log", []).append({"at": at, "by": who, "what": f"{step} marked {'done' if done else 'not done'}"})
        self._write_progress(p)
        return p

    def freeze_notes(self) -> str:
        d = self.progress().get("decisions") or {}
        if not d:
            return "Frozen from the editor UI."
        ed = d.get("editor") or {}
        return (f"Decisions ({d.get('by')}, {d.get('at')}): lr {d.get('lr')}; editor {ed.get('backend')} {ed.get('model')} "
                f"at {ed.get('effort')} effort; movement example '{d.get('movement_example')}'; suggestions per round "
                f"'{d.get('submissions', 'optional')}'. {d.get('note') or ''}").strip()


    # ------------------------------------------------------------------------------------------ live progress
    def _run_prog(self, d: Path, total: int) -> dict[str, Any]:
        rows = _jsonl(d / "metrics.jsonl")
        last = rows[-1] if rows else {}
        done = (d / "summary.json").exists()
        step = total if done else int(last.get("step") or 0)
        wall = float(last.get("wall_seconds") or 0.0)
        summ = _rj(d / "summary.json") if done else None
        ppl = math.exp(min(last["sel_nll"], 50)) if _finite(last.get("sel_nll")) else None
        return {"exists": d.exists(), "done": done, "step": step, "total": total, "ppl": ppl,
                "wall": float((summ or {}).get("wall_seconds") or wall), "updated": _newest(d) if d.exists() else None,
                "rate": wall / step if step > 0 and wall > 0 and not done else None}

    @staticmethod
    def _item(label: str, r: dict[str, Any], unit: str = "update") -> dict[str, Any]:
        if r["done"]:
            return {"label": label, "state": "done", "frac": 1.0,
                    "text": "done" + (f" · perplexity {r['ppl']:.0f}" if r.get("ppl") else "") + (f" · {r['wall'] / 60:.0f} min" if r.get("wall") else "")}
        if r["exists"] and r["step"] == 0:
            return {"label": label, "state": "running", "frac": 0.0, "text": "starting"}
        if r["exists"]:
            return {"label": label, "state": "running", "frac": r["step"] / r["total"] if r["total"] else 0,
                    "text": f"{unit} {r['step']:,} of {r['total']:,}" + (f" · perplexity {r['ppl']:.0f}" if r.get("ppl") else "")}
        return {"label": label, "state": "waiting", "frac": 0.0, "text": "waiting"}

    def _log_tail(self, job: dict[str, Any] | None, n: int = 4000) -> tuple[str, float | None]:
        if not job:
            return "", None
        try:
            path = Path(job["log"])
            with open(path, "rb") as f:
                f.seek(max(0, path.stat().st_size - n))
                text = f.read().decode(errors="replace")
            return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text), path.stat().st_mtime
        except OSError:
            return "", None

    def live(self, job: dict[str, Any] | None) -> dict[str, Any] | None:
        """What a running stage is doing now, read from its files: progress, items, time left."""
        if job is None:
            return None
        key, now = job["key"], time.time()
        tail, log_mtime = self._log_tail(job)
        lines = [ln.rsplit("\r", 1)[-1].strip() for ln in tail.splitlines()]
        last_line = next((ln for ln in reversed(lines) if ln and not ln.startswith("[ui]")), "")
        out: dict[str, Any] = {"job": job["id"], "key": key, "title": job["title"], "fraction": None, "eta_s": None,
                               "now": None, "items": [], "cadence": None, "last_line": last_line[:240],
                               "log_age": now - log_mtime if log_mtime else None}
        newest = log_mtime or 0.0
        if key == "lr":
            pc = _rj(self.root / "configs" / "pilot_v1.json") or {}
            seeds = (pc.get("study") or {}).get("pilot_seeds") or [101, 102, 103]
            total = (pc.get("train") or {}).get("total_steps") or 2000
            base = self.runs / f"{self.study}__pilot_lr{LR_CANDIDATE}" / "adamw"
            progs = [self._run_prog(base / f"seed_{s}", total) for s in seeds]
            ref = [self._run_prog(d, total) for d in sorted((self.runs / f"{self.study}__pilot_lr{LR_CURRENT}" / "adamw").glob("seed_*"))]
            ref_rate = next((r["wall"] / total for r in ref if r["done"] and r["wall"]), 0.3)
            done_rates = [r["wall"] / total for r in progs if r["done"] and r["wall"]]
            rate = next((r["rate"] for r in progs if r["rate"]), None) or (sum(done_rates) / len(done_rates) if done_rates else ref_rate)
            done_steps = sum(r["step"] for r in progs)
            out["fraction"] = done_steps / (total * len(progs))
            out["eta_s"] = (total * len(progs) - done_steps) * rate + 10 * sum(not r["done"] for r in progs)
            out["items"] = [self._item(f"Seed {s}", r) for s, r in zip(seeds, progs)]
            cur = next(((s, r) for s, r in zip(seeds, progs) if r["exists"] and not r["done"]), None)
            out["now"] = ((f"Training seed {cur[0]} ({seeds.index(cur[0]) + 1} of {len(seeds)}): just started" if cur[1]["step"] == 0 else
                           f"Training seed {cur[0]} ({seeds.index(cur[0]) + 1} of {len(seeds)}): update {cur[1]['step']:,} of {total:,}"
                           + (f", selection perplexity {cur[1]['ppl']:.0f}" if cur[1].get("ppl") else ""))) if cur else \
                         ("All seeds finished; comparing with the earlier rates" if all(r["done"] for r in progs) else "Starting the next seed")
            out["cadence"] = "a progress point every 250 updates (about every 35–75 s)"
            newest = max([newest] + [r["updated"] or 0 for r in progs])
        elif key in ("preview", "preview_report"):
            pv = self.preview_study()
            runs = [(s, c) for s in PREVIEW_SEEDS for c in PREVIEW_CONDS]
            progs = [self._run_prog(self.runs / pv / c / f"seed_{s}", 2000) for s, c in runs]
            pool = self.pools(pv, [201]).get("jump|201", {"status": "todo"})
            rep = (self.runs / pv / "report.json").exists()
            units = sum((r["step"] / r["total"]) for r in progs) + (pool["status"] == "done") + rep * 0.2
            out["fraction"] = min(1.0, units / (len(progs) + 1.2))
            done_walls = [r["wall"] for r in progs if r["done"] and r["wall"]]
            per_run = sum(done_walls) / len(done_walls) if done_walls else next((r["rate"] * 2000 for r in progs if r["rate"]), 420.0)
            remaining = sum(1 - r["step"] / r["total"] for r in progs) + (pool["status"] != "done") * 1.5
            out["eta_s"] = remaining * per_run
            out["items"] = [self._item(f"{COND_LABEL.get(c, c)}, seed {s}", r) for (s, c), r in zip(runs, progs)]
            out["items"].append({"label": "Exp. B jump pool, seed 201", "state": "done" if pool["status"] == "done" else "running" if pool["status"] in ("running", "partial") else "waiting",
                                 "frac": 1.0 if pool["status"] == "done" else 0.0, "text": pool["status"]})
            cur = next(((s, c, r) for (s, c), r in zip(runs, progs) if r["exists"] and not r["done"]), None)
            out["now"] = (f"{COND_LABEL.get(cur[1], cur[1])}, seed {cur[0]}: update {cur[2]['step']:,} of 2,000") if cur else \
                         ("Experiment B: training the jump pool's candidates to the end" if all(r["done"] for r in progs) and pool["status"] != "done"
                          else "Building the preview report" if all(r["done"] for r in progs) else "Starting the next run")
            out["cadence"] = "a progress point every 50 updates"
            newest = max([newest] + [r["updated"] or 0 for r in progs])
        elif key == "preview_llm":
            pv = self.preview_study()
            runs = [(s, c) for s in PREVIEW_SEEDS for c in PREVIEW_LLM_CONDS]
            progs = [self._run_prog(self.runs / pv / c / f"seed_{s}", 2000) for s, c in runs]
            pool = self.pools(pv, [201]).get("llm|201", {"status": "todo"})
            pool_done = pool["status"] == "done"
            # Experiment B writes nothing per branch until it ends, so count the branches the log says are trained to
            # the end: no edit, each suggestion, and a same-size random edit for each.
            props = _rj(self.runs / pv / "shared" / "llm" / "seed_201" / "pool" / "proposals.json")
            n_branch = 1 + 2 * len(props) if isinstance(props, list) and props else 0
            n_end = min(n_branch, len(re.findall(r"\[Exp\. B · llm pool · seed 201\] candidate \d+ .*?final perplexity", tail)))
            pool_frac = 1.0 if pool_done else (0.05 + 0.95 * n_end / n_branch if n_branch else 0.0)
            out["fraction"] = min(1.0, (2 * pool_frac + sum(r["step"] / r["total"] for r in progs)) / (2 + len(progs)))
            done_walls = [r["wall"] for r in progs if r["done"] and r["wall"]]
            per_run = sum(done_walls) / len(done_walls) if done_walls else 660.0  # ~7 min of training + 3 editor rounds
            out["eta_s"] = (1 - pool_frac) * 1500.0 + sum(1 - r["step"] / r["total"] for r in progs) * per_run
            out["items"] = [{"label": "Exp. B: the editor's edits followed to the end, seed 201",
                             "state": "done" if pool_done else "running" if pool["status"] in ("running", "partial") else "waiting",
                             "frac": pool_frac, "text": "done" if pool_done else f"{n_end} of {n_branch} trained to the end" if n_branch
                             else "the editor is suggesting edits"}]
            out["items"] += [self._item(f"{COND_LABEL.get(c, c)}, seed {s}", r) for (s, c), r in zip(runs, progs)]
            cur = next(((s, c, r) for (s, c), r in zip(runs, progs) if r["exists"] and not r["done"]), None)
            out["now"] = (f"Experiment B, seed 201: the editor's {n_branch // 2} suggestions, a same-size random edit for each, and no edit, "
                          f"each trained from update 1,000 to the end: {n_end} of {n_branch} done" if not pool_done and n_branch
                          else "Experiment B: the editor suggests edits at update 1,000 on seed 201, then each one is trained to the end" if not pool_done
                          else f"{COND_LABEL.get(cur[1], cur[1])}, seed {cur[0]}: update {cur[2]['step']:,} of 2,000" if cur
                          else "Building the preview report" if all(r["done"] for r in progs) else "Starting the next run")
            out["cadence"] = ("the bar moves each time Experiment B finishes training one edit (every 3–4 minutes)" if not pool_done
                              else "a progress point every 50 updates; the editor's rounds show in the console")
            newest = max([newest] + [r["updated"] or 0 for r in progs])
        elif key == "replicate":
            items, fr, eta = [], [], 0.0
            for s in (1, 2):
                d = self.runs / "nino_replication" / f"seed_{s}"
                summ = _rj(d / "summary.json")
                curve = (summ or {}).get("curve") or _jsonl(d / "curve.jsonl")
                last = curve[-1] if curve else {}
                total = 14000
                step = total if summ else int(last.get("completed_steps") or 0)
                wall = float(last.get("wall_seconds") or 0.0)
                rate = wall / step if step else 13000 / 14000
                fr.append(step / total)
                eta += (total - step) * rate
                items.append({"label": f"Seed {s}", "state": "done" if summ else "running" if d.exists() else "waiting", "frac": step / total,
                              "text": ("done" if summ else f"update {step:,} of {total:,}" if d.exists() else "waiting")
                              + (f" · perplexity {last['val_ppl']:.0f}" if _finite(last.get("val_ppl")) else "")})
                newest = max(newest, _newest(d) if d.exists() else 0)
            out.update(fraction=sum(fr) / 2, eta_s=eta, items=items, cadence="a progress point every 500 updates (about every 8 min)")
            cur = next((it for it in items if it["state"] == "running"), None)
            out["now"] = f"{cur['label']}: {cur['text']}" if cur else "Starting"
        elif key in ("core", "report", "full", "full_report"):
            part2 = key in ("full", "full_report")
            cj = (_rj(self.root / FULL_CFG) or {}) if part2 else self.cfg_json()
            study = FULL_STUDY if part2 else self.study
            T = int((cj.get("train") or {}).get("total_steps") or 2000)
            seeds = ((cj.get("study") or {}).get("eval_seeds")) or [1, 2, 3, 4, 5]
            ed = ED_NAME.get((cj.get("editor") or {}).get("backend") or "codex", "LLM")
            grid, pools = self.grid(study, EVAL_A, seeds), self.pools(study, seeds)
            if part2:
                pools = {k: v for k, v in pools.items() if k.split("|")[0] in FULL_POOLS}
            def cnt(conds):
                v = [grid[f"{c}|{s}"]["status"] for c in conds for s in seeds]
                return sum(x == "done" for x in v), len(v)
            a, g, m = cnt(NON_LLM), cnt(GPT_CONDS), cnt([MATCHED])
            b = (sum(v["status"] == "done" for v in pools.values()), len(pools))
            rounds = sum(grid[f"{c}|{s}"]["rounds"] for c in GPT_CONDS for s in seeds)
            parts = [("Exp. A without LLM", a, f"{a[0]} of {a[1]} runs"), (f"Exp. A with {ed}", g, f"{g[0]} of {g[1]} runs · {rounds} of {g[1] * 3} editor rounds"),
                     ("Exp. B pools", b, f"{b[0]} of {b[1]} pools"), ("Equal-compute AdamW", m, f"{m[0]} of {m[1]} runs")]
            out["items"] = [{"label": lab, "state": "done" if d == t else "running" if d or lab == "Exp. A without LLM" else "waiting",
                             "frac": d / t if t else 0, "text": txt} for lab, (d, t), txt in parts]
            out["fraction"] = (a[0] + g[0] * 3 + b[0] + m[0]) / (a[1] + g[1] * 3 + b[1] + m[1])
            cur = None
            for c in NON_LLM + GPT_CONDS + [MATCHED]:
                for s in seeds:
                    if grid[f"{c}|{s}"]["status"] == "running":
                        cur = (c, s, self._run_prog(self.runs / study / c / f"seed_{s}", T))
            out["now"] = (f"{COND_LABEL.get(cur[0], cur[0])}, seed {cur[1]}: update {cur[2]['step']:,} of {T:,}") if cur else "Working (see the console)"
            # a pool writes nothing for ~20 min while it trains its branches, so a "partial" one is usually the one running
            bp = None if cur is not None else (next((k for k, v in pools.items() if v["status"] == "running"), None)
                                               or next((k for k, v in pools.items() if v["status"] == "partial"), None))
            if bp:  # Experiment B writes nothing per edit until a pool ends: count the edits the log says are trained to the end
                pool, bs = bp.split("|")
                props = _rj(self.runs / study / "shared" / pool / f"seed_{bs}" / "pool" / "proposals.json")
                n_tot = 1 + 2 * len(props) if isinstance(props, list) and props else 7
                n_end = min(n_tot, len(re.findall(rf"\[Exp\. B · {pool} pool · seed {bs}\] candidate \d+ ", tail)))
                pname = ed if pool == "llm" else pool
                out["now"] = (f"Experiment B, {pname} pool, seed {bs}: {n_end} of {n_tot} edits trained to the end"
                              if props or pool != "llm" else f"Experiment B, {pname} pool, seed {bs}: {ed} is suggesting edits")
                out["fraction"] = (a[0] + g[0] * 3 + b[0] + n_end / n_tot + m[0]) / (a[1] + g[1] * 3 + b[1] + m[1])
                out["items"][2]["text"] += f" · now seed {bs}: {n_end} of {n_tot} edits done"
            if cur and cur[2]["rate"]:
                out["eta_current_s"] = (T - cur[2]["step"]) * cur[2]["rate"]
            out["cadence"] = f"a progress point every 50 updates; {ed} rounds take a minute or two each"
            newest = max(newest, _newest(self.runs / study))
        elif key == "part3_ceiling":
            d3 = self.part3_data()
            c = d3["ceiling"]
            items = [{"label": "Plain AdamW", "state": "done" if c["adamw_done"] == 4 else "running" if c["adamw_done"] else "waiting",
                      "frac": c["adamw_done"] / 4, "text": f"{c['adamw_done']} of 4 seeds"}]
            for ev in P3_EVERY:
                dn = c["by_every"][str(ev)]
                items.append({"label": f"A push every {ev} updates", "state": "done" if dn == 16 else "running" if dn else "waiting",
                              "frac": dn / 16, "text": f"{dn} of 16 runs (4 caps × 4 seeds)"})
            cur, part = c.get("current"), 0.0
            if cur:
                prog = self._run_prog(Path(cur["dir"]), 2000)
                part = prog["step"] / 2000
                out["now"] = f"{cur['label']}, seed {cur['seed']}: update {prog['step']:,} of 2,000"
                if prog["rate"]:
                    out["eta_current_s"] = (2000 - prog["step"]) * prog["rate"]
            else:
                out["now"] = "Writing the report" if c["done"] == c["total"] else "Getting ready"
            out.update(items=items, fraction=(c["done"] + part) / c["total"], eta_s=(c["total"] - c["done"] - part) * P3_RUN_S,
                       cadence="each run takes about 6 minutes; a progress point every 50 updates")
            if (self.runs / P3_CEIL).exists():
                newest = max(newest, _newest(self.runs / P3_CEIL))
        elif key == "part3_practice":
            d3 = self.part3_data()
            pr = d3["practice"]
            items, cur = [], None
            for s in P3_PRACTICE_SEEDS:
                d = self.runs / pr["study"] / "claude_steer" / f"seed_{s}"
                r = self._run_prog(d, 2000)
                it = self._item(f"Practice seed {s}", r)
                n_r = len(list((d / "rounds").glob("step_*/round.json"))) if (d / "rounds").exists() else 0
                if r["exists"] and not r["done"]:
                    it["text"] += f" · {n_r} Claude round{'' if n_r == 1 else 's'} done"
                    cur = cur or (s, r, n_r)
                items.append(it)
            out.update(items=items, fraction=sum(i["frac"] for i in items) / len(items),
                       eta_s=sum(1 - i["frac"] for i in items) * (P3_RUN_S + 7 * 90),
                       cadence="a progress point every 50 updates; each Claude round takes a minute or two")
            out["now"] = (f"Claude, practice seed {cur[0]}: update {cur[1]['step']:,} of 2,000 · {cur[2]} rounds done" if cur
                          else "Writing the practice report" if all(i["state"] == "done" for i in items) else "Getting ready")
            if cur:
                out["facts"], rid = self._steer_facts(self.runs / pr["study"] / "claude_steer" / f"seed_{cur[0]}")
                if rid:
                    out["round_id"] = rid
            if (self.runs / pr["study"]).exists():
                newest = max(newest, _newest(self.runs / pr["study"]))
        elif key in ("part3_test", "part3_report"):
            grid = self.grid(P3_STUDY, P3_CONDS, P3_SEEDS)
            items = []
            for c in P3_CONDS:
                dn = sum(grid[f"{c}|{s}"]["status"] == "done" for s in P3_SEEDS)
                extra = f" · {sum(grid[f'{c}|{s}']['rounds'] for s in P3_SEEDS)} Claude rounds" if c == "claude_steer" else ""
                items.append({"label": COND_LABEL.get(c, c), "state": "done" if dn == 5 else "running" if dn else "waiting",
                              "frac": dn / 5, "text": f"{dn} of 5 seeds{extra}"})
            cur = next(((c, s) for s in P3_SEEDS for c in P3_CONDS if grid[f"{c}|{s}"]["status"] == "running"), None)
            part = 0.0
            if cur:
                prog = self._run_prog(self.runs / P3_STUDY / cur[0] / f"seed_{cur[1]}", 2000)
                part = prog["step"] / 2000
                out["now"] = f"{COND_LABEL.get(cur[0], cur[0])}, seed {cur[1]}: update {prog['step']:,} of 2,000"
                if prog["rate"]:
                    out["eta_current_s"] = (2000 - prog["step"]) * prog["rate"]
                if cur[0] == "claude_steer":
                    out["facts"], rid = self._steer_facts(self.runs / P3_STUDY / "claude_steer" / f"seed_{cur[1]}")
                    if rid:
                        out["round_id"] = rid
            else:
                out["now"] = ("Locking the settings, then the runs" if not (self.root / P3_PROTOCOL).exists()
                              else "Writing the report" if all(i["state"] == "done" for i in items) else "Working (see the console)")
            done = sum(v["status"] == "done" for v in grid.values())
            out.update(items=items, fraction=(done + part) / len(grid), cadence="a progress point every 50 updates; Claude rounds take a minute or two each")
            if (self.runs / P3_STUDY).exists():
                newest = max(newest, _newest(self.runs / P3_STUDY))
        elif key == "check":
            base = self.runs / self.preview_study() / "editor_check"
            dirs = sorted((d for d in base.glob("seed_*/step_*") if d.is_dir() and _mtime(d) >= job["started"] - 5), key=_newest)
            if not dirs:
                out.update(now="Getting ready: checking the editor and its login, preparing the checkpoint", fraction=0.03)
            else:
                d = dirs[-1]
                evs = []
                for line in (d / "live.jsonl").read_text().splitlines() if (d / "live.jsonl").exists() else []:
                    try:
                        evs.append(json.loads(line))
                    except ValueError:
                        pass
                tools = [e for e in evs if e.get("kind") == "tool"]
                subs = sum(1 for e in tools if e.get("tool") == "submit_candidate" and not e.get("is_error"))
                start = next((e for e in evs if e.get("kind") == "round_start"), {})
                total_insp = (start.get("budgets") or {}).get("inspection_calls_left") or 20
                left = next((e.get("budget_after", {}).get("inspection_calls_left") for e in reversed(tools) if e.get("budget_after")), total_insp)
                ended = any(e.get("kind") == "round_end" for e in evs)
                if (d / "summary.json").exists():
                    out.update(fraction=1.0, now="Finished")
                elif ended:
                    out.update(fraction=0.8, now=f"The editor finished with {subs} candidate{'s' if subs != 1 else ''}; judging them (each trains 50 updates)")
                else:
                    prog = max((total_insp - (left or 0)) / total_insp, subs / 3)
                    out.update(fraction=0.08 + 0.7 * prog, now=f"GPT is working: {len(tools)} tool calls, {total_insp - (left or 0)} of {total_insp} inspections used, {subs} of 3 candidates submitted")
                out["round_id"] = os.path.relpath(d, self.runs)
                out["items"] = [{"label": "Editor round", "state": "done" if ended else "running" if evs else "waiting", "frac": 1.0 if ended else min(1.0, len(tools) / 25),
                                 "text": f"{len(tools)} tool calls · {subs} candidates"},
                                {"label": "Selection", "state": "done" if (d / "summary.json").exists() else "running" if ended else "waiting",
                                 "frac": 1.0 if (d / "summary.json").exists() else 0.0, "text": "judging the candidates" if ended else "after the editor"}]
                newest = max(newest, _newest(d))
            out["cadence"] = "live: every tool call and message shows up as it happens (Editor rounds tab)"
        elif key == "tests":
            pcts = re.findall(r"\[\s*(\d+)%\]", tail)
            if pcts:
                out["fraction"] = int(pcts[-1]) / 100
            out["now"] = "Running the test suite"
        elif key == "image":
            steps = re.findall(r"\[\s*(\d+)/(\d+)\]", tail)
            if steps:
                x, y = map(int, steps[-1])
                out["fraction"] = x / y
                out["now"] = f"Building the image: step {x} of {y}"
            else:
                out["now"] = "Building the image"
        else:
            out["now"] = {"share": "Sharing results with the team: copying, committing plan/ and pushing",
                          "update": "Getting the team's latest: pulling and loading shared results",
                          "freeze": "Freezing the protocol: fingerprinting config, prompt, tools, code, data and image",
                          "test_eval": "Evaluating every finished run on the test split"}.get(key, job["title"])
        out["updated"] = newest or None
        if newest and job["status"] == "running" and now - newest > 900 and key not in ("tests", "image", "freeze"):
            out["stale"] = now - newest
        return out

    # ------------------------------------------------------------------------------------------ everything
    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            self.jobs.refresh()
            cfg = self.cfg_json()
            seeds = (cfg.get("study") or {}).get("eval_seeds") or [1, 2, 3, 4, 5]
            frozen = self.protocol_path.exists()
            prog = self.progress()
            running_all = self.jobs.running()
            running = [j for j in running_all if not self.spec.get(j["key"], {}).get("light")]
            light_running = [j for j in running_all if self.spec.get(j["key"], {}).get("light")]
            run_key = running[0]["key"] if running else None
            git = self.git_info()
            lr = self.lr_data()
            check = self.check_data()
            docker = dict(self._docker)
            if docker.get("checked_at") and not docker.get("pending") and docker.get("backend") != ((cfg.get("editor") or {}).get("backend") or "codex"):
                self.docker_refresh()  # the editor was switched since the last check: check the new one now
                docker = {"pending": True}
            prev_grid = self.grid(self.preview_study(), PREVIEW_CONDS, PREVIEW_SEEDS)
            prev_pool = self.pools(self.preview_study(), [201]).get("jump|201", {"status": "todo"})
            prev_rep = self.report(self.preview_study())
            llm_grid = self.grid(self.preview_study(), PREVIEW_LLM_CONDS, PREVIEW_SEEDS)
            llm_pool = self.pools(self.preview_study(), [201]).get("llm|201", {"status": "todo"})
            old_rep = None if prev_rep else self.report("wt2_preview")
            repl = self.replication_data()
            core = self.grid(self.study, EVAL_A, seeds)
            pools = self.pools(self.study, seeds)
            core_rep = self.report(self.study)
            full_seeds = ((_rj(self.root / FULL_CFG) or {}).get("study") or {}).get("eval_seeds") or [1, 2, 3]
            full_grid, full_rep = self.grid(FULL_STUDY, EVAL_A, full_seeds), self.report(FULL_STUDY)
            full_pools = {k: v for k, v in self.pools(FULL_STUDY, full_seeds).items() if k.split("|")[0] in FULL_POOLS}
            full_frozen = (self.root / FULL_PROTOCOL).exists()
            p3 = self.part3_data()
            p4 = self.part4_data()
            freeze = self.freeze_data()
            test = self.test_data()

            def count(cells: dict[str, Any], conds: list[str] | None = None) -> tuple[int, int]:
                items = [v for k, v in cells.items() if conds is None or k.split("|")[0] in conds]
                return sum(v["status"] == "done" for v in items), len(items)

            st: dict[str, dict[str, Any]] = {}

            def put(key: str, status: str, headline: str, **extra: Any) -> None:
                st[key] = {"status": status, "headline": headline, **extra}

            n_unc = git["n_uncommitted"]
            put("commit", "done" if git["available"] and n_unc == 0 else "attention" if git["available"] else "todo",
                "All code is committed" if n_unc == 0 else f"{n_unc} code file{'s' if n_unc != 1 else ''} not committed yet")
            put("lr", "running" if run_key == "lr" else "done" if lr["tested"] else "ready",
                ("3.2e-3 tested: a tie with 1.6e-3 within noise, so keeping 1.6e-3 is the safer choice"
                 if ((lr.get("decision") or {}).get("noise_check") or {}).get("tie_within_noise")
                 else "3.2e-3 tested: " + ((lr.get("decision") or {}).get("recommendation") or "see the chart")) if lr["tested"]
                else "Not run yet: 1.6e-3 is still the largest rate tested")
            img, login = docker.get("image_state"), docker.get("login")
            backend = (cfg.get("editor") or {}).get("backend") or "codex"
            gpt_done = check.get("found") and check.get("finished") and check.get("stop") == "done"
            login_txt = ("logged in" if login else "not logged in" if login is False else "login not checked")
            if gpt_done:
                gpt_head = "Live round finished: " + ("an edit was kept" if check.get("accepted") else "no edit kept")
            elif backend == "codex":
                gpt_head = "Image " + ({"ok": "ready", "stale": "out of date", "missing": "not built"}.get(img or "", "not checked")) + " · " + login_txt
            elif backend == "claude_code":
                gpt_head = "Claude through your account · " + (f"logged in ({docker.get('login_text')})" if login else login_txt)
            elif backend == "claude":
                gpt_head = "Claude API · " + ("API key found" if login else "no API key in this shell")
            else:
                gpt_head = "Scripted editor: no login needed"
            put("gpt", "running" if run_key in ("image", "check") else "done" if gpt_done else "ready", gpt_head)
            pdone, ptot = count(prev_grid)
            ldone, ltot = count(llm_grid)
            no_llm_done = bool(prev_rep) and pdone == ptot and prev_pool["status"] == "done"
            llm_done = ldone == ltot and llm_pool["status"] == "done"
            put("preview", "running" if run_key in ("preview", "preview_report", "preview_llm") else "done" if no_llm_done and (llm_done or frozen) else "ready",
                (f"without the editor: done; with the editor: " + ("done" if llm_done else "not started" if llm_pool["status"] == "todo" and all(c["status"] == "todo" for c in llm_grid.values())
                                                                     else f"{ldone} of {ltot} runs, extra test {'done' if llm_pool['status'] == 'done' else 'not done'}")
                 if no_llm_done else
                 f"{pdone} of {ptot} runs, jump pool {'done' if prev_pool['status'] == 'done' else 'not done'}" + (", report ready" if prev_rep else "")),
                progress=[pdone + (prev_pool["status"] == "done") + ldone + (llm_pool["status"] == "done"), ptot + 1 + ltot + 1])
            r12 = [s for s in repl["seeds"] if s["seed"] in (1, 2)]
            put("replicate", "running" if run_key == "replicate" or any(s["running"] for s in r12) else
                "done" if len(r12) == 2 and all(s["done"] for s in r12) else "ready",
                f"{sum(s['done'] for s in r12)} of 2 seeds finished", progress=[sum(s["done"] for s in r12), 2])
            dec = prog.get("decisions")
            put("decide", "running" if run_key == "freeze" else "done" if frozen else "ready" if dec else "todo",
                "Protocol frozen " + str((freeze or {}).get("frozen_at") or "") if frozen else "Decisions saved, ready to freeze" if dec
                else "Decisions not taken yet")
            core_running = run_key in ("core", "report")
            blocked = not frozen
            a_done, a_tot = count(core, NON_LLM)
            g_done, g_tot = count(core, GPT_CONDS)
            b_done, b_tot = count(pools)
            m_done, m_tot = count(core, [MATCHED])
            gpt_rounds = sum(v["rounds"] for k, v in core.items() if k.split("|")[0] in GPT_CONDS)

            def core_status(done: int, tot: int) -> str:
                return "done" if done == tot else "blocked" if blocked else "running" if core_running else "ready"

            put("core_a", core_status(a_done, a_tot), f"{a_done} of {a_tot} runs finished", progress=[a_done, a_tot])
            put("core_gpt", core_status(g_done, g_tot), f"{g_done} of {g_tot} runs, {gpt_rounds} of {g_tot * 3} editor rounds",
                progress=[gpt_rounds, g_tot * 3])
            put("core_b", core_status(b_done, b_tot), f"{b_done} of {b_tot} pools finished", progress=[b_done, b_tot])
            rep_fresh = bool(core_rep) and m_done == m_tot
            put("core_report", "done" if rep_fresh else "blocked" if blocked else "running" if core_running else "ready",
                f"{m_done} of {m_tot} compute-matched runs" + (", report ready" if core_rep else ""), progress=[m_done, m_tot])
            f_done, f_tot = count(full_grid)
            fb_done, fb_tot = count(full_pools)
            put("full", "running" if run_key in ("full", "full_report") else "done" if full_rep and f_done == f_tot and fb_done == fb_tot
                else "blocked" if blocked else "ready",
                (f"{f_done} of {f_tot} runs and {fb_done} of {fb_tot} pools finished" if full_frozen or f_done else "Not started; its settings are locked when it starts"),
                progress=[f_done + fb_done, f_tot + fb_tot])
            c3, pr3 = p3["ceiling"], p3["practice"]
            t_done, t_tot = count(p3["test"]["grid"])
            pr_done = sum(v["status"] == "done" for v in pr3["grid"].values())
            put("part3", "running" if run_key in ("part3_ceiling", "part3_practice", "part3_test", "part3_report")
                else "done" if p3["test"]["report"] and t_done == t_tot else "blocked" if blocked or not frozen else "ready",
                (f"Test: {t_done} of {t_tot} runs finished" if p3["frozen"]
                 else f"Step 2 (Claude, practice): {pr_done} of {len(pr3['grid'])} seeds" if pr_done or pr3["report"]
                 else f"Step 1 (the rule alone): {c3['done']} of {c3['total']} runs" if c3["done"] else "Not started"),
                progress=[c3["done"] + pr_done + t_done, c3["total"] + len(pr3["grid"]) + t_tot])
            l_done = sum(r["status"] == "done" for r in p4["lr"]["rows"])
            pr4_done = sum(v["status"] == "done" for v in p4["practice"]["grid"].values())
            t4_done, t4_tot = count(p4["test"]["grid"])
            put("part4", "running" if run_key == "part4_report" else "done" if p4["test"]["report"] and t4_done == t4_tot else "ready",
                (f"Test: {t4_done} of {t4_tot} runs copied back from Colab" if p4["frozen"] or t4_done
                 else f"Step 2 (practice): {pr4_done} of 2 runs" if pr4_done
                 else f"Step 1 (learning rate): {l_done} of {len(p4['lr']['rows'])} runs" if l_done
                 else "Runs on Colab; nothing copied back yet"),
                progress=[l_done + pr4_done + t4_done, len(p4["lr"]["rows"]) + 2 + t4_tot])
            man = prog.get("manual") or {}
            put("analysis", "done" if (man.get("analysis") or {}).get("done") else "ready" if core_rep else "blocked",
                "Report ready to analyse" if core_rep else "Waits for the core report")
            put("poster", "done" if (man.get("poster") or {}).get("done") else "ready", "PDF due Dec 2, session Dec 4")
            put("test_eval", "running" if run_key == "test_eval" else "done" if test else "ready" if frozen and core_rep else "blocked",
                "Evaluated " + str(test.get("evaluated_at") or "") if test else "Runs once, after the analysis is written down")
            put("final", "done" if (man.get("final") or {}).get("done") else "ready", "Due Dec 10")

            return {"now": time.time(), "root": str(self.root), "study": self.study, "preview_study": self.preview_study(),
                    "frozen": frozen, "steps": st, "progress": prog, "git": git, "docker": docker, "lr": lr, "check": check,
                    "preview": {"grid": prev_grid, "pool": prev_pool, "report": prev_rep, "old_report": old_rep, "conds": PREVIEW_CONDS, "seeds": PREVIEW_SEEDS,
                                "llm_grid": llm_grid, "llm_pool": llm_pool, "llm_conds": PREVIEW_LLM_CONDS},
                    "replication": repl,
                    "core": {"grid": core, "pools": pools, "report": core_rep, "conds": EVAL_A, "seeds": seeds, "pool_names": POOLS},
                    "full": {"grid": full_grid, "pools": full_pools, "report": full_rep, "conds": EVAL_A, "seeds": full_seeds, "pool_names": FULL_POOLS,
                             "frozen": full_frozen, "total_steps": 14000},
                    "part3": p3,
                    "part4": p4,
                    "freeze": freeze, "test": test, "config": {"lr": (cfg.get("optim") or {}).get("lr"), "editor": cfg.get("editor") or {}},
                    "recipe": self.recipe(),
                    "jobs": list(reversed(self.jobs.jobs[-30:])), "running": running, "light_running": light_running,
                    "live": self.live(running[0]) if running else None, "sync": self.sync_info(),
                    "commands": {k: {"title": v["title"], "command": " ".join(f'{a}="{b}"' for a, b in v.get("env", {}).items() if a == "STAGES")
                                     + (" " if v.get("env") else "") + " ".join(v["argv"])} for k, v in self.spec.items()},
                    "terminal": sys.platform == "darwin"}

    def recipe(self) -> dict[str, Any]:
        """The settings the runs use (defaults filled in), for the plain-words summary on the Start here page."""
        from ..config import Config

        try:
            key = self.config_path.stat().st_mtime
            if getattr(self, "_recipe_cache", (None,))[0] == key:
                return self._recipe_cache[1]
            c = Config.load(str(self.config_path), [])
        except Exception:  # noqa: BLE001 - the page simply leaves the summary out
            return {}
        e, t, ed = c.edit, c.train, c.editor
        out = {"lr": c.optim.lr, "total_steps": t.total_steps, "rounds": [r for r in e.rounds if 0 < r < t.total_steps],
               "horizon": e.horizon, "rho": e.rho, "max_rank": e.max_rank, "max_matrices": e.max_matrices,
               "max_candidates": e.max_candidates, "inspection_budget": e.inspection_budget, "probe_budget": e.probe_budget,
               "tie_z": e.tie_z, "d_model": c.model.d_model, "eval_seeds": list(c.study.eval_seeds),
               "editor": {"backend": ed.backend, "model": ed.model, "effort": ed.effort,
                          "submissions": getattr(ed, "submissions", "optional"), "movement_example": getattr(ed, "movement_example", "continue")}}
        self._recipe_cache = (key, out)
        return out

    def config_view(self) -> dict[str, Any]:
        """The study recipe as it stands: effective values (with defaults), fingerprint, freeze match, git state."""
        from ..config import Config

        text = self.config_path.read_text()
        try:
            cfg = Config.load(str(self.config_path), [])
            eff, chash, err = cfg.to_dict(), cfg.hash(), None
        except Exception as e:  # noqa: BLE001 - show the problem instead of failing the page
            eff, chash, err = {}, None, f"{type(e).__name__}: {e}"
        prot = _rj(self.protocol_path) if self.protocol_path.exists() else None
        porcelain = self._git("status", "--porcelain", "--", os.path.relpath(self.config_path, self.root))
        raw = _rj(self.config_path) or {}
        return {"path": os.path.relpath(self.config_path, self.root), "text": text, "effective": eff, "hash": chash, "error": err,
                "note": raw.get("_note"), "editor_note": raw.get("_editor_note"), "frozen": prot is not None,
                "frozen_hash": (prot or {}).get("config_hash"), "matches": None if prot is None or chash is None else prot.get("config_hash") == chash,
                "frozen_at": (prot or {}).get("frozen_at_utc"), "uncommitted": bool((porcelain or "").strip()),
                "decisions": self.progress().get("decisions")}

    def open_config(self) -> str:
        """Open the config file in VS Code (or the default text editor) on macOS."""

        if sys.platform != "darwin":
            raise RuntimeError(f"open {self.config_path} in your editor")
        path = str(self.config_path)
        if shutil.which("code"):
            subprocess.run(["code", path], check=False, timeout=20)
            return "VS Code"
        r = subprocess.run(["open", "-a", "Visual Studio Code", path], check=False, timeout=20, capture_output=True)
        if r.returncode == 0:
            return "VS Code"
        subprocess.run(["open", "-t", path], check=False, timeout=20)
        return "your text editor"

    def sync_info(self) -> dict[str, Any]:
        from .share import pending

        shared = self.root / "plan" / "results"
        last = (self._git("log", "-1", "--format=%h%x1f%an%x1f%cr%x1f%ct", "--", "plan/results") or "").strip().split("\x1f")
        return {"pending": len(pending(self.runs, shared)), "has_shared": shared.exists(),
                "last": dict(zip(("hash", "author", "when", "ts"), last)) if len(last) == 4 else None}

    def open_terminal(self, action: str) -> None:
        cmds = {"login": 'STAGES="login" bash scripts/prepare_freeze.sh', "commit": "git status"}
        if action not in cmds:
            raise ValueError("unknown terminal action")
        if sys.platform != "darwin":
            raise RuntimeError("opening a terminal works on macOS only; run the command shown instead")
        line = f"cd {shlex.quote(str(self.root))} && {cmds[action]}"
        apple = line.replace("\\", "\\\\").replace('"', '\\"')
        subprocess.run(["osascript", "-e", 'tell application "Terminal" to activate',
                        "-e", f'tell application "Terminal" to do script "{apple}"'], check=False, timeout=15)
