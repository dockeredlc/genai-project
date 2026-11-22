"""Editor backends that act through :class:`tawsp.editor.workspace.EditorWorkspace`."""

from __future__ import annotations

from typing import Any


def make_editor(backend: str, cfg: Any, client: Any | None = None) -> Any:
    if backend == "claude":
        from .claude import ClaudeEditor

        return ClaudeEditor(cfg, client=client)
    if backend == "claude_code":
        from .claude_code import ClaudeCodeEditor

        return ClaudeCodeEditor(cfg)
    if backend == "codex":
        from .codex import CodexEditor

        return CodexEditor(cfg)
    if backend == "scripted":
        from .scripted import ScriptedEditor

        return ScriptedEditor()
    raise ValueError(f"unknown editor backend '{backend}'")
