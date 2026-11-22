"""Editor backend: an OpenAI GPT model through the Codex CLI, one fresh container per round.

Same editor contract as the Claude backends (system prompt, round brief, the workspace tools
with the same budgets), but the session is ``codex exec`` inside the ``tawsp-codex-editor``
Docker image, billed to the team's ChatGPT plan. No OpenAI API key is used or needed.

Isolation (checked, not assumed):

* The container holds only the Codex CLI and :mod:`tawsp.editor.mcp_proxy`. Nothing from the
  repository, the data, the runs or the host's home is mounted. The root filesystem is
  read-only; the working directory ``/work`` is an empty tmpfs. The only volume is the Codex
  login (``editor.codex_volume`` at ``/codex-home``), which this code never reads.
* ``--ignore-user-config``, ``--ignore-rules``, ``--ephemeral``, no AGENTS.md, and every
  capability feature (shell, apps, plugins, browser, computer use, images, hooks, subagents,
  skills, web search) is disabled. The workspace MCP server ``wsp`` is the only tool source;
  it forwards every call over TCP to this process, which enforces budgets and checks.
* The JSONL event stream is inspected while the session runs: any item that is not a message,
  reasoning, a plan or a ``wsp`` tool call (a shell command, file change, web search, another
  MCP server...) stops the container and the round fails closed, as does a session that never
  lists the workspace tools or reports another model.
* The image is checked against the repo's build files (label ``tawsp.build_sha256``) before
  the first round, so a stale image cannot be used silently.

Token usage is archived per round (``usd`` is 0: plan-billed; no API-equivalent price is
claimed because the plan's model has no list price in our records).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..utils import write_json
from .bridge import WorkspaceBridge
from .claude import EditorAPIError
from .prompts import prompt_fingerprint, render_round_brief, render_system_prompt

if TYPE_CHECKING:
    from ..config import Config
    from .workspace import EditorWorkspace

SERVER = "wsp"
PROXY_IN_IMAGE = "/opt/tawsp/mcp_proxy.py"
DOCKER_DIR = Path(__file__).resolve().parents[3] / "docker" / "codex-editor"
PROXY_SRC = Path(__file__).with_name("mcp_proxy.py")
DONE_GRACE_S = 120.0  # after finish_round, time allowed for the final message before stopping

# Codex 0.171 capability features, all off for the editor (names from `codex features list`).
DISABLED_FEATURES = (
    "shell_tool", "unified_exec", "unified_exec_tty", "apps", "plugins", "remote_plugin",
    "browser_use", "browser_use_external", "browser_use_full_cdp_access", "in_app_browser",
    "computer_use", "image_generation", "view_image", "hooks", "multi_agent", "multi_agent_v2",
    "goals", "memories", "skill_search", "skill_mcp_dependency_install", "tool_suggest",
    "sleep_tool", "web_search_request", "web_search_cached",
)
# Event items an isolated editor session may produce. Anything else fails the round closed; if a
# new Codex version adds a harmless item type, review a transcript and extend this set.
ALLOWED_ITEM_TYPES = {"agent_message", "assistant_message", "reasoning", "mcp_tool_call", "todo_list", "error"}
DROP_ENV = ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "TAWSP_WS_TOKEN", "TAWSP_WS_ADDR")

HARNESS_NOTE = (
    "\n\n(Harness note: this session has no shell, file, web or subagent access. Your only tools are the "
    "workspace tools of the MCP server \"wsp\": {names}. They are exactly the tools described in your "
    "instructions. Call finish_round when you are done.)"
)


# ----------------------------------------------------------------------------- image build files


def build_files() -> dict[str, bytes]:
    """The files the editor image is built from (its whole build context)."""
    files = {"Dockerfile": DOCKER_DIR / "Dockerfile", "entrypoint.sh": DOCKER_DIR / "entrypoint.sh", "mcp_proxy.py": PROXY_SRC}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise EditorAPIError(f"editor image build files not found: {missing} (run from a checkout of the repository)")
    return {name: p.read_bytes() for name, p in files.items()}


def build_sha256() -> str:
    h = hashlib.sha256()
    for name, data in sorted(build_files().items()):
        h.update(name.encode() + b"\0" + data.replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def dockerfile_codex_version() -> str:
    m = re.search(rb"^ARG CODEX_VERSION=(\S+)\s*$", build_files()["Dockerfile"], re.MULTILINE)
    if not m:
        raise EditorAPIError("docker/codex-editor/Dockerfile has no 'ARG CODEX_VERSION=...' line")
    return m.group(1).decode()


def _docker(cfg: "Config") -> str:
    path = shutil.which(cfg.editor.docker_bin) or (cfg.editor.docker_bin if Path(cfg.editor.docker_bin).exists() else None)
    if path is None:
        raise EditorAPIError(f"Docker CLI not found: '{cfg.editor.docker_bin}' (install Docker Desktop or set editor.docker_bin)")
    return path


def _volume_args(cfg: "Config") -> list[str]:
    return ["--mount", f"type=volume,src={cfg.editor.codex_volume},dst=/codex-home"]


def _env_for_docker(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
    env.update(extra or {})
    return env


def image_labels(cfg: "Config") -> dict[str, str] | None:
    out = subprocess.run([_docker(cfg), "image", "inspect", "--format", "{{json .Config.Labels}}", cfg.editor.codex_image],
                         capture_output=True, text=True, timeout=60, env=_env_for_docker())
    if out.returncode != 0:
        return None
    try:
        return json.loads(out.stdout) or {}
    except json.JSONDecodeError:
        return {}


def image_id(cfg: "Config") -> str | None:
    out = subprocess.run([_docker(cfg), "image", "inspect", "--format", "{{.Id}}", cfg.editor.codex_image],
                         capture_output=True, text=True, timeout=60, env=_env_for_docker())
    return out.stdout.strip() if out.returncode == 0 else None


def build_image(cfg: "Config", pull: bool = True) -> str:
    """Build the editor image from docker/codex-editor/ (prints Docker's progress). Returns the image id."""
    version = dockerfile_codex_version()
    tag = cfg.editor.codex_image
    if not tag.endswith(f":{version}"):
        raise EditorAPIError(f"editor.codex_image '{tag}' must end with ':{version}' (ARG CODEX_VERSION in the Dockerfile)")
    ctx = Path(tempfile.mkdtemp(prefix="tawsp-codex-build-"))
    try:
        for name, data in build_files().items():
            (ctx / name).write_bytes(data.replace(b"\r\n", b"\n"))
        cmd = [_docker(cfg), "build", "--tag", tag, "--build-arg", f"CODEX_VERSION={version}",
               "--label", f"tawsp.build_sha256={build_sha256()}"] + (["--pull"] if pull else []) + [str(ctx)]
        subprocess.run(cmd, check=True, env=_env_for_docker())
    finally:
        shutil.rmtree(ctx, ignore_errors=True)
    iid = image_id(cfg)
    if iid is None:
        raise EditorAPIError(f"docker build finished but image {tag} is not present")
    return iid


def _run_in_image(cfg: "Config", args: list[str], interactive: bool = False, timeout: float | None = 180) -> subprocess.CompletedProcess:
    cmd = [_docker(cfg), "run", "--rm", "--pull", "never", *(["-it"] if interactive else []), *_volume_args(cfg),
           cfg.editor.codex_image, *args]
    if interactive:  # the user's terminal talks to the CLI directly (device login)
        return subprocess.run(cmd, env=_env_for_docker())
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=_env_for_docker())


def login(cfg: "Config") -> int:
    """Interactive ChatGPT device login inside the container; the tokens stay in the volume."""
    return _run_in_image(cfg, ["login", "--device-auth"], interactive=True).returncode


def logout(cfg: "Config") -> int:
    return _run_in_image(cfg, ["logout"]).returncode


def login_status(cfg: "Config") -> tuple[bool, str]:
    """(logged in with ChatGPT, status text). The text is the CLI's one-line status, never a token."""
    out = _run_in_image(cfg, ["login", "status"])
    text = ((out.stdout or "") + (out.stderr or "")).strip()
    text = text.splitlines()[-1] if text else ""
    ok = out.returncode == 0 and "api key" not in text.lower()
    return ok, text[:200]


def codex_version(cfg: "Config") -> str:
    out = _run_in_image(cfg, ["--version"])
    return (out.stdout or out.stderr or "").strip()[:100]


def image_provenance(cfg: "Config") -> dict[str, Any]:
    """What the frozen protocol records about the editor image (best effort if Docker is unavailable)."""
    info: dict[str, Any] = {"codex_image": cfg.editor.codex_image, "codex_extra_args": list(cfg.editor.codex_extra_args),
                            "disabled_features": list(DISABLED_FEATURES)}
    try:
        info["build_sha256"] = build_sha256()
        info["codex_version_pinned"] = dockerfile_codex_version()
        labels = image_labels(cfg)
        info["image_id"] = image_id(cfg)
        info["image_matches_build_files"] = bool(labels) and labels.get("tawsp.build_sha256") == info["build_sha256"]
    except (EditorAPIError, OSError, subprocess.SubprocessError) as e:
        info["docker_error"] = str(e)
    return info


# ----------------------------------------------------------------------------- the editor


def check_event(ev: dict[str, Any], model: str) -> str | None:
    """None if the event is allowed for an isolated editor session, else the reason it is not."""
    item = ev.get("item")
    if isinstance(item, dict) and str(ev.get("type", "")).startswith("item."):
        kind = item.get("type") or item.get("item_type")
        if kind not in ALLOWED_ITEM_TYPES:
            return f"isolation check failed: the session produced a '{kind}' item"
        if kind == "mcp_tool_call" and item.get("server") not in (None, SERVER):
            return f"isolation check failed: tool call to MCP server '{item.get('server')}'"
    for holder in (ev, item if isinstance(item, dict) else {}):
        m = holder.get("model")
        if isinstance(m, str) and m and not m.startswith(model):
            return f"session model {m!r} != configured {model!r}"
    return None


def compose_prompt(system_text: str, brief: str, tool_names: list[str]) -> str:
    return (f"<editor_instructions>\n{system_text}\n</editor_instructions>\n\n{brief}"
            + HARNESS_NOTE.format(names=", ".join(tool_names)))


class CodexEditor:
    backend = "codex"

    def __init__(self, cfg: "Config"):
        self.cfg = cfg
        self.ecfg = cfg.editor
        self.version: str | None = None
        self.image_id: str | None = None

    # ------------------------------------------------------------------ setup
    def preflight(self) -> None:
        docker = _docker(self.cfg)
        out = subprocess.run([docker, "version", "--format", "{{.Server.Version}}"], capture_output=True, text=True,
                             timeout=60, env=_env_for_docker())
        if out.returncode != 0:
            raise EditorAPIError(f"Docker is not running: {out.stderr.strip()[:300]}")
        labels = image_labels(self.cfg)
        if labels is None:
            raise EditorAPIError(f"editor image {self.ecfg.codex_image} not found: run `tawsp codex build`")
        if labels.get("tawsp.build_sha256") != build_sha256():
            raise EditorAPIError(f"editor image {self.ecfg.codex_image} was built from other files than docker/codex-editor/ "
                                 "and mcp_proxy.py in this checkout: run `tawsp codex build`")
        ok, status = login_status(self.cfg)
        if not ok:
            raise EditorAPIError(f"Codex in the editor container is not logged in with ChatGPT ({status!r}): run `tawsp codex login`")
        self.login_status = status
        self.version = codex_version(self.cfg)
        self.image_id = image_id(self.cfg)

    def docker_command(self, name: str) -> list[str]:
        cmd = [
            _docker(self.cfg), "run", "--rm", "-i", "--name", name, "--pull", "never",
            "--read-only",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m,mode=1777",
            "--tmpfs", "/work:rw,nosuid,nodev,size=16m,mode=1777",
            "--tmpfs", "/home/editor:rw,nosuid,nodev,size=64m,mode=1777",
            *_volume_args(self.cfg),
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", "512", "--memory", "2g", "--cpus", "2",
            "-e", "TAWSP_WS_TOKEN", "-e", "TAWSP_WS_ADDR",
        ]
        if sys.platform.startswith("linux"):  # Docker Desktop provides host.docker.internal itself
            cmd += ["--add-host", f"{self.ecfg.codex_bridge_host}:host-gateway"]
        return cmd + [self.ecfg.codex_image, "round", *self.codex_args()]

    def codex_args(self) -> list[str]:
        e = self.ecfg
        args = [
            "--json", "--color", "never", "--ephemeral", "--skip-git-repo-check",
            "--ignore-user-config", "--ignore-rules",
            "-C", "/work", "-s", "read-only",
            "-m", e.model,
            "-c", f"model_reasoning_effort={json.dumps(e.effort)}",
            "-c", 'approval_policy="never"',
            "-c", 'web_search="disabled"',
            "-c", "project_doc_max_bytes=0",
            "-c", f'mcp_servers.{SERVER}.command="python3"',
            "-c", f'mcp_servers.{SERVER}.args=["{PROXY_IN_IMAGE}"]',
            "-c", f"mcp_servers.{SERVER}.startup_timeout_sec=60",
            "-c", f"mcp_servers.{SERVER}.tool_timeout_sec=600",
        ]
        for f in DISABLED_FEATURES:
            args += ["--disable", f]
        return args + [str(a) for a in e.codex_extra_args]

    def _stop(self, name: str, proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            subprocess.run([_docker(self.cfg), "stop", "--time", "10", name], capture_output=True, timeout=90, env=_env_for_docker())
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        subprocess.run([_docker(self.cfg), "rm", "-f", name], capture_output=True, timeout=60, env=_env_for_docker())

    # ------------------------------------------------------------------ one round
    def run_round(self, ws: "EditorWorkspace", archive_dir: Path | None) -> dict[str, Any]:
        system_text = render_system_prompt(ws)
        brief = render_round_brief(ws)
        names = [s["name"] for s in ws.specs]
        prompt = compose_prompt(system_text, brief, names)
        fingerprint = prompt_fingerprint(system_text, ws.specs)
        token = secrets.token_hex(16)
        name = f"tawsp-editor-{token[:12]}"
        bridge = WorkspaceBridge(ws, token, bind=self.ecfg.codex_bridge_bind)
        env = _env_for_docker({"TAWSP_WS_TOKEN": token, "TAWSP_WS_ADDR": f"tcp://{self.ecfg.codex_bridge_host}:{bridge.port}"})
        cmd = self.docker_command(name)

        tmp = Path(tempfile.mkdtemp(prefix="tawsp-codex-"))
        out_path, err_path = tmp / "stdout.jsonl", tmp / "stderr.txt"
        stop, error = "ended_without_finish", None
        events: list[dict[str, Any]] = []
        usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "reasoning_output_tokens": 0}
        turns_completed, turn_failed, thread_id = 0, None, None
        t0 = time.perf_counter()
        deadline = time.monotonic() + float(self.ecfg.codex_timeout_s)
        done_at: float | None = None
        offset, pending = 0, b""

        def consume(line: bytes) -> None:
            nonlocal error, stop, turns_completed, turn_failed, thread_id
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                return
            if not isinstance(ev, dict):
                return
            events.append(ev)
            if ws.live is not None:
                ws.live.editor_event(ev, self.backend)
            if error is None:
                bad = check_event(ev, self.ecfg.model)
                if bad:
                    error, stop = bad, "isolation_error"
            t = ev.get("type")
            if t == "thread.started":
                thread_id = ev.get("thread_id")
            elif t == "turn.completed":
                turns_completed += 1
                for k in usage:
                    usage[k] += int((ev.get("usage") or {}).get(k, 0) or 0)
            elif t == "turn.failed":
                turn_failed = str((ev.get("error") or {}).get("message") or ev.get("error") or "turn failed")

        try:
            with open(out_path, "wb") as fout, open(err_path, "wb") as ferr:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=fout, stderr=ferr, env=env)
                try:
                    assert proc.stdin is not None
                    try:
                        proc.stdin.write(prompt.encode())
                        proc.stdin.close()
                    except BrokenPipeError:  # the container exited at once (e.g. no image); reported below
                        pass
                    while True:
                        bridge.poll(0.2)  # serve tool calls (executed here, on the training thread)
                        with open(out_path, "rb") as fr:
                            fr.seek(offset)
                            data = fr.read()
                        offset += len(data)
                        pending += data
                        while b"\n" in pending:
                            line, pending = pending.split(b"\n", 1)
                            consume(line)
                        if error:
                            break
                        if proc.poll() is not None:
                            break
                        now = time.monotonic()
                        if ws.done and done_at is None:
                            done_at = now
                        if done_at is not None and now - done_at > DONE_GRACE_S:
                            break
                        if now > deadline:
                            error, stop = f"round exceeded {self.ecfg.codex_timeout_s:.0f} s", "timeout"
                            break
                finally:
                    self._stop(name, proc)
            for line in (pending + out_path.read_bytes()[offset:]).split(b"\n"):
                consume(line)
            stderr_tail = err_path.read_text(errors="replace")[-4000:]
        finally:
            bridge.close()
            shutil.rmtree(tmp, ignore_errors=True)
        wall = time.perf_counter() - t0

        if error is None:
            if ws.done:
                stop = "done"
            elif turn_failed or proc.returncode not in (0, None):  # e.g. the plan's usage limit: resume later
                msg = turn_failed or stderr_tail.strip()[-600:] or f"exit code {proc.returncode}"
                error, stop = f"Codex session failed: {msg}", "api_error"
            elif bridge.stats["list"] == 0:
                error, stop = ("Codex never listed the workspace tools (MCP server did not start or could not reach "
                               f"the training process; stderr: {stderr_tail.strip()[-400:]!r})"), "isolation_error"

        totals = {
            "input_tokens": usage["input_tokens"],  # OpenAI counts cached input inside input_tokens
            "output_tokens": usage["output_tokens"],
            "cache_read_tokens": usage["cached_input_tokens"],
            "cache_write_tokens": 0,
            "reasoning_output_tokens": usage["reasoning_output_tokens"],
            "usd": 0.0,  # billed to the ChatGPT plan, not an API key
            "api_latency_seconds": 0.0,
            "turns": turns_completed,
            "fallback_turns": 0,
            "usd_exact": False,
        }
        meta = {
            "backend": self.backend,
            "model": self.ecfg.model,
            "effort": self.ecfg.effort,
            "codex_version": self.version,
            "image": self.ecfg.codex_image,
            "image_id": self.image_id,
            "login_status": getattr(self, "login_status", None),
            "thread_id": thread_id,
            "disabled_features": list(DISABLED_FEATURES),
            "codex_extra_args": list(self.ecfg.codex_extra_args),
            "bridge": dict(bridge.stats),
            "auth": "ChatGPT plan via Codex device login in the container volume (no API key)",
            **fingerprint,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "stop": stop,
            "error": error,
            "returncode": proc.returncode,
            "wall_seconds": round(wall, 2),
            "totals": totals,
        }
        if archive_dir is not None:
            write_json(Path(archive_dir) / "editor_transcript.json",
                       {"meta": meta, "prompt": prompt, "system": system_text, "brief": brief, "tools": bridge.specs,
                        "docker_command": [c for c in cmd], "events": events, "stderr_tail": stderr_tail})
        if error is not None:
            raise EditorAPIError(error)  # the run stops; it resumes from the pre-round checkpoint
        return {"stop": stop, "cost": totals, "meta": meta}
