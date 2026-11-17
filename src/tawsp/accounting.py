"""Compute/cost ledger.

Every unit of student compute is recorded with three measures:
* ``seconds`` - device-synchronized wall time (the proposal's "student GPU time");
* ``token_passes`` - deterministic FLOP proxy: a forward over one token = 1, a
  forward+backward = 3 (insensitive to machine load, used for exact matching);
* ``count`` - number of steps / batches / evaluations.

Categories are split into *method* compute (what the algorithm needs: training,
branches, selection evals, editor probes, the gradient control's extra backward
pass) and *diagnostic* compute (trajectory / audit evaluations that exist only for
reporting). Only method compute is used for the compute-matched AdamW baseline.
Editor (LLM) latency, tokens and USD cost are recorded separately.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

METHOD_CATEGORIES = (
    "main_step",  # updates on the retained trajectory (count toward T)
    "rejected_branch_step",  # lookahead updates on branches that lost selection
    "selection_eval",  # forward passes on the selection set to gate patches
    "probe_forward",  # editor training-probe forwards (incl. baselines)
    "proposal_backward",  # gradient control's extra backward pass
    "proposal_forward",  # any other proposer forward
)
DIAGNOSTIC_CATEGORIES = (
    "trajectory_eval",  # periodic selection/audit evaluation of the main run
    "candidate_audit_eval",  # audit evals of candidate branches
    "branch_trajectory_eval",
)


@dataclass
class Bucket:
    count: int = 0
    tokens: int = 0
    token_passes: int = 0
    seconds: float = 0.0

    def add(self, count: int = 0, tokens: int = 0, passes: int = 0, seconds: float = 0.0) -> None:
        self.count += count
        self.tokens += tokens
        self.token_passes += passes
        self.seconds += seconds


@dataclass
class Ledger:
    buckets: dict[str, Bucket] = field(default_factory=lambda: defaultdict(Bucket))
    editor: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    def add(self, category: str, *, count: int = 1, tokens: int = 0, passes: int = 0, seconds: float = 0.0) -> None:
        self.buckets[category].add(count, tokens, passes, seconds)

    def move(self, src: str, dst: str, *, count: int, tokens: int, passes: int, seconds: float) -> None:
        self.buckets[src].add(-count, -tokens, -passes, -seconds)
        self.buckets[dst].add(count, tokens, passes, seconds)

    def add_editor(self, **kv: float) -> None:
        for k, v in kv.items():
            self.editor[k] += float(v)

    def total(self, categories: tuple[str, ...], attr: str) -> float:
        return float(sum(getattr(self.buckets[c], attr) for c in categories if c in self.buckets))

    @property
    def method_seconds(self) -> float:
        return self.total(METHOD_CATEGORIES, "seconds")

    @property
    def method_token_passes(self) -> int:
        return int(self.total(METHOD_CATEGORIES, "token_passes"))

    def snapshot(self) -> dict[str, Any]:
        return {
            "method_seconds": self.method_seconds,
            "method_token_passes": self.method_token_passes,
            "diagnostic_seconds": self.total(DIAGNOSTIC_CATEGORIES, "seconds"),
            "updates_total": self.buckets["main_step"].count + self.buckets["rejected_branch_step"].count
            if "main_step" in self.buckets
            else 0,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "buckets": {k: vars(v).copy() for k, v in sorted(self.buckets.items())},
            "editor": dict(self.editor),
            "method_seconds": self.method_seconds,
            "method_token_passes": self.method_token_passes,
            "diagnostic_seconds": self.total(DIAGNOSTIC_CATEGORIES, "seconds"),
            "student_updates": {
                "main": self.buckets["main_step"].count if "main_step" in self.buckets else 0,
                "rejected_branches": self.buckets["rejected_branch_step"].count
                if "rejected_branch_step" in self.buckets
                else 0,
            },
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Ledger":
        led = Ledger()
        for k, v in d.get("buckets", {}).items():
            led.buckets[k] = Bucket(**v)
        for k, v in d.get("editor", {}).items():
            led.editor[k] = v
        return led
