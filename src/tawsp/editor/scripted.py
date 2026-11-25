"""Deterministic, offline stand-in editor (NOT an LLM, NOT a study condition).

It drives the exact same restricted tool interface, budgets and patch language as
the Claude editor, using simple spectral/activation heuristics. It exists to
validate the full LLM pipeline end-to-end (tool dispatch, budget accounting,
expression evaluation, probes, submissions, archival) without API calls, and as a
cheap "structured, non-gradient" reference point.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..utils import write_json

if TYPE_CHECKING:
    from .workspace import EditorWorkspace


class ScriptedEditor:
    backend = "scripted"

    def run_round(self, ws: "EditorWorkspace", archive_dir: Path | None) -> dict[str, Any]:
        log: list[dict[str, Any]] = []

        def call(name: str, **args: Any) -> tuple[dict[str, Any], bool]:
            res, err = ws.call(name, args)
            log.append({"tool": name, "args": args, "is_error": err})
            return res, err

        if getattr(ws, "steer", False):  # Part 3: one push or a pass, kept
            return self._steer_round(ws, archive_dir, log, call)
        lm, _ = call("list_matrices")
        call("get_training_diagnostics")
        rows = lm["matrices"]
        by_grad = sorted(rows, key=lambda r: -(r["recent_grad_norm"] or 0.0) / max(r["frobenius"] or 1e-9, 1e-9))
        by_srank = sorted(rows, key=lambda r: r["stable_rank"] or 1e9)
        hot = by_grad[0]["name"]
        aniso = next(r["name"] for r in by_srank if r["name"] != hot)
        call("matrix_stats", matrix=hot)
        act, act_err = call("activation_stats", batch_index=0)

        # 1) shrink (or, if the probe says so, grow) the dominant direction of the most anisotropic matrix
        spec1 = [{"matrix": aniso, "B": "-S[0] * U[:, 0:1]", "A": "Vt[0:1, :]", "scale_to_cap": 1.0}]
        pr, err = call("probe_patch", edits=spec1, num_batches=2)
        if not err and (pr.get("mean_delta") or 0.0) > 0:
            spec1 = [{"matrix": aniso, "B": "S[0] * U[:, 0:1]", "A": "Vt[0:1, :]", "scale_to_cap": 1.0}]
        call("submit_candidate", edits=spec1, rationale=f"Probe-guided rescaling of the dominant direction of {aniso}.")

        # 2) boost the second direction of the matrix with the largest relative gradient
        spec2 = [{"matrix": hot, "B": "S[1] * U[:, 1:2]", "A": "Vt[1:2, :]", "scale_to_cap": 0.5}]
        call("submit_candidate", edits=spec2, rationale=f"Amplify a secondary direction of the fastest-moving matrix {hot}.")

        # 3) revive a dead MLP neuron if one exists, else flatten the top-2 spectrum of `hot`
        spec3 = None
        if not act_err:
            layers = sorted(act["layers"], key=lambda l: -l["mlp"]["n_dead"])
            if layers and layers[0]["mlp"]["n_dead"] > 0:
                L = layers[0]["layer"]
                j = layers[0]["mlp"]["dead_neurons_(<1%_active)"][0]
                spec3 = [{"matrix": f"L{L}.mlp.fc", "B": f"basis(d_mlp, {j})", "A": "Vt[0:1, :]", "scale_to_cap": 1.0}]
                why = f"Give dead neuron {j} of layer {L} input weight along the dominant input direction."
        if spec3 is None:
            spec3 = [
                {
                    "matrix": hot,
                    "B": "stack_cols(U[:, 0] * S[0], U[:, 1] * S[1])",
                    "A": "stack_rows(-Vt[0], -Vt[1])",
                    "scale_to_cap": 0.5,
                }
            ]
            why = f"Flatten the top-2 spectrum of {hot}."
        call("submit_candidate", edits=spec3, rationale=why)
        if not ws.done:
            call("finish_round", note="scripted editor done")
        if archive_dir is not None:
            write_json(Path(archive_dir) / "editor_transcript.json", {"meta": {"backend": "scripted"}, "calls": log})
        return {"stop": "done", "cost": {}, "meta": {"backend": "scripted", "tool_calls": len(log)}}

    @staticmethod
    def _steer_round(ws: "EditorWorkspace", archive_dir: Path | None, log: list[dict[str, Any]], call: Any) -> dict[str, Any]:
        """Push the two steadiest matrices along the top of their latest stretch (rank 2 of R) at a quarter of the cap;
        pass on alarms and whenever the path is not available yet."""
        path, err = call("get_path")
        if not err and ws.alarm is None:
            rows = [r for r in path["matrices"] if r["direction_kept_between_stretches"]]
            steady = sorted(rows, key=lambda r: -r["direction_kept_between_stretches"][-1])[:2]
            call("get_path", matrix=steady[0]["name"]) if steady else None
            spec = [{"matrix": r["name"], "B": "RU[:, 0:2] * RS[0:2]", "A": "RVt[0:2, :]", "scale_to_cap": 0.25}
                    for r in steady]
            if spec:
                call("submit_candidate", edits=spec, rationale="Continue the steadiest attention matrices along their latest stretch.")
        if not ws.done:
            call("finish_round", note="scripted editor: pass")
        if archive_dir is not None:
            write_json(Path(archive_dir) / "editor_transcript.json", {"meta": {"backend": "scripted"}, "calls": log})
        return {"stop": "done", "cost": {}, "meta": {"backend": "scripted", "tool_calls": len(log)}}
