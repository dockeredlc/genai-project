"""Command-line interface: ``tawsp <command> [--config FILE] [--set key=value ...]``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .config import CONDITIONS, CORE_CONDITIONS, Config
from .utils import parse_seed_list, read_json, write_json


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="JSON config file (see configs/)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. --set edit.rho=0.03")
    p.add_argument("--out-root", default=None, help="results root (default: study.out_dir)")
    p.add_argument("--device", default=None, help="cpu | mps | cuda | auto")


def _cfg(args: argparse.Namespace) -> Config:
    cfg = Config.load(args.config, args.set)
    if args.device:
        cfg.train.device = args.device
    return cfg


def _print(obj: Any) -> None:
    if os.environ.get("TAWSP_UI"):  # started from the app: its pages explain the saved results; no raw dump here
        print("(detailed results saved; the app's page for this step shows and explains them)", flush=True)
        return
    print(json.dumps(obj, indent=2, default=str))


def _guard_eval_seeds(cfg: Config, seeds: list[int], args: argparse.Namespace) -> None:
    """Evaluation seeds stay sealed until the protocol is frozen (and then every run must check it)."""
    sealed = sorted(set(seeds) & set(cfg.study.eval_seeds))
    if sealed and not getattr(args, "protocol", None) and not getattr(args, "allow_unfrozen", False):
        raise SystemExit(
            f"seeds {sealed} are evaluation seeds: pass --protocol protocol/frozen_protocol.json "
            "(freeze first with `tawsp freeze`), or --allow-unfrozen for a deliberate exception."
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tawsp", description="Training-Aware Weight-Space Programming")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare-data", help="download (pinned), tokenize and split WikiText")
    _common(p)

    p = sub.add_parser("selftest", help="on-device protocol checks (no-op continuation, branching, constraints)")
    _common(p)
    p.add_argument("--warm", type=int, default=30)
    p.add_argument("--h", type=int, default=20)

    p = sub.add_parser("pilot-lr", help="pilot: choose the learning rate on pilot seeds")
    _common(p)
    p.add_argument("--seeds", default=None)
    p.add_argument("--lrs", default=None, help="comma-separated, e.g. 1e-4,2e-4,4e-4")
    p.add_argument("--report-name", default="lr_report", help="output file stem under <study>/pilot/ (e.g. lr_report_3.2e-3)")

    p = sub.add_parser("pilot-rho", help="pilot: calibrate the edit-size cap rho with random/gradient patches")
    _common(p)
    p.add_argument("--seeds", default=None)
    p.add_argument("--rhos", default=None)
    p.add_argument("--lr", type=float, default=None, help="use the AdamW pilot runs at this lr (default: config lr)")
    p.add_argument("--harm-tolerance", type=float, default=0.0)
    p.add_argument("--report-name", default="rho_report", help="output file stem under <study>/pilot/ (for ablations)")
    p.add_argument("--families", default="random,gradient", help="edit families: random, gradient, trajectory")
    p.add_argument("--horizons", default=None, help="comma-separated steps after the edit, e.g. 0,10,25,50,100,250")
    p.add_argument("--prev-step", type=int, default=None, help="trajectory edits: earlier snapshot step (default calib_step - 500)")

    p = sub.add_parser("freeze", help="freeze the protocol (config, prompts, tools, code, data) before evaluation seeds")
    _common(p)
    p.add_argument("--out", default="protocol/frozen_protocol.json")
    p.add_argument("--notes", default="")
    p.add_argument("--force", action="store_true", help="re-freeze: archive the existing protocol file first")

    p = sub.add_parser("codex", help="GPT editor container: build the image, ChatGPT login, status, logout")
    _common(p)
    p.add_argument("action", choices=["build", "login", "status", "logout"])
    p.add_argument("--no-pull", action="store_true", help="build: do not refresh the base image")

    p = sub.add_parser("ui", help="editor UI: watch editor rounds live, switch the editor, see usage (local web page)")
    p.add_argument("--config", default="configs/wt2_main.json", help="study config whose editor the UI shows and switches")
    p.add_argument("--runs", default="runs", help="runs folder to watch")
    p.add_argument("--protocol", default="protocol/frozen_protocol.json", help="frozen protocol (if present, switching is locked)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab")

    p = sub.add_parser("editor-check", help="one live editor round on a non-evaluation seed (before freezing)")
    _common(p)
    p.add_argument("--seed", type=int, required=True, help="pilot/preview seed (evaluation seeds are refused)")
    p.add_argument("--step", type=int, default=None, help="round step (default: study.shared_step)")
    p.add_argument("--select", action="store_true", help="also branch candidates + no-op for h updates and select")

    p = sub.add_parser("run", help="Experiment A: one condition x seed")
    _common(p)
    p.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--protocol", default=None)
    p.add_argument("--allow-unfrozen", action="store_true", help="run an evaluation seed without a frozen protocol")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("study", help="Experiment A: several conditions x seeds (seed-major order)")
    _common(p)
    p.add_argument("--conditions", default=",".join(CORE_CONDITIONS))
    p.add_argument("--seeds", default=None)
    p.add_argument("--protocol", default=None)
    p.add_argument("--allow-unfrozen", action="store_true", help="run evaluation seeds without a frozen protocol")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("shared", help="Experiment B: shared-checkpoint immediate vs lookahead selection")
    _common(p)
    p.add_argument("--pool", default="llm", choices=["llm", "llm_fb", "random", "gradient", "jump", "scripted"])
    p.add_argument("--seeds", default=None)
    p.add_argument("--protocol", default=None)
    p.add_argument("--allow-unfrozen", action="store_true", help="run evaluation seeds without a frozen protocol")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("matched", help="AdamW continued to a reference condition's measured student compute")
    _common(p)
    p.add_argument("--reference", default="tawsp")
    p.add_argument("--match", default="seconds", choices=["seconds", "passes"])
    p.add_argument("--seeds", default=None)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("replicate", help="NiNo Wiki/3-64 AdamW replication on WikiText-103")
    _common(p)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--no-stop", action="store_true", help="keep training after reaching the target")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("steer-ceiling", help="Part 3, step 1: the jump rule alone at several caps and rhythms (practice seeds)")
    _common(p)
    p.add_argument("--seeds", default="201-204")
    p.add_argument("--caps", default="0.1,0.2,0.4,1.0", help="edit caps rho (fractions of each matrix's norm)")
    p.add_argument("--every", default="500,250,100", help="updates between pushes")
    p.add_argument("--force", action="store_true")
    p.add_argument("--report-only", action="store_true", help="run nothing; rebuild the report from finished runs")

    p = sub.add_parser("steer-report", help="Part 3: updates sooner than plain AdamW, final scores, compute, pushes and alarms")
    _common(p)
    p.add_argument("--runs", default=None, help="study folder (default: the config's)")
    p.add_argument("--adamw-root", default=None, help="study folder holding the plain AdamW runs, if not the same one")
    p.add_argument("--rule-root", default=None, help="study folder holding the jump-rule runs, if not the same one")

    p = sub.add_parser("report", help="aggregate a study directory into report.json / report.md")
    _common(p)

    p = sub.add_parser("notebook", help="Part 3: write the editor's track record from finished Experiment B pools")
    _common(p)
    p.add_argument("--pools", nargs="+", required=True, help="pool directories holding seed_*/summary.json, e.g. runs/wt2_main/shared/llm")
    p.add_argument("--runs", nargs="*", default=[], help="study directories whose tawsp and adamw runs give the full-run line")
    p.add_argument("--lab", default=None, help="a finished study directory whose results go in as 'what the lab has measured'")
    p.add_argument("--out", required=True, help="where to write the notebook (a text file)")

    p = sub.add_parser("generations", help="secondary diagnostics: fixed-prompt generations and repetition rates")
    _common(p)
    p.add_argument("--max-new-tokens", type=int, default=64)

    p = sub.add_parser("test-eval", help="evaluate all finished runs on the test split (after freezing!)")
    _common(p)
    p.add_argument("--protocol", required=True)
    p.add_argument("--confirm-frozen", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "ui":  # reads the config file itself (and may switch its editor); no Config object needed
        from .ui.server import serve

        serve(args.runs, args.config, args.protocol, port=args.port, open_browser=not args.no_browser)
        return 0
    cfg = _cfg(args)

    if args.cmd == "prepare-data":
        from .data import prepare_corpus

        c = prepare_corpus(cfg.data)
        m = c.manifest
        if m.get("pipeline") == "shards":  # Part 4: FineWeb token shards
            _print({k: m[k] for k in ("shard_repo", "dataset_revision", "train_files", "train_tokens", "eval_tokens", "fingerprint")})
        else:
            _print({"splits": m["splits"], "validation_split": {k: v for k, v in m.get("validation_split", {}).items() if k != "articles"}, "fingerprint": m["fingerprint"]})
    elif args.cmd == "selftest":
        from .experiments import study_root
        from .selftest import run_selftest

        rep = run_selftest(cfg, warm=args.warm, h=args.h)
        write_json(study_root(cfg, args.out_root) / "selftest.json", rep)
        _print(rep)
        return 0 if rep["all_protocol_checks_pass"] else 1
    elif args.cmd == "pilot-lr":
        from .pilot import pilot_lr

        rep = pilot_lr(
            cfg,
            parse_seed_list(args.seeds) if args.seeds else None,
            [float(x) for x in args.lrs.split(",")] if args.lrs else None,
            out_root=args.out_root,
            report_name=args.report_name,
        )
        _print({k: v for k, v in rep.items() if k != "rows"})
    elif args.cmd == "pilot-rho":
        from .pilot import pilot_rho

        rep = pilot_rho(
            cfg,
            parse_seed_list(args.seeds) if args.seeds else None,
            [float(x) for x in args.rhos.split(",")] if args.rhos else None,
            lr=args.lr,
            out_root=args.out_root,
            harm_tolerance=args.harm_tolerance,
            horizons=[int(x) for x in args.horizons.split(",")] if args.horizons else None,
            report_name=args.report_name,
            families=tuple(args.families.split(",")),
            prev_step=args.prev_step,
        )
        _print({k: v for k, v in rep.items() if k != "records"})
    elif args.cmd == "freeze":
        from .experiments import freeze_protocol

        prot = freeze_protocol(cfg, args.out, args.notes, force=args.force)
        print(f"frozen protocol {prot['protocol_hash'][:16]} -> {args.out}")
        ed = prot["editor"]
        if ed.get("backend") == "codex" and not ed.get("image_matches_build_files"):
            print("WARNING: the editor image is missing or stale (run `tawsp codex build`, then freeze again with --force)")
    elif args.cmd == "codex":
        from .editor import codex as cx

        if args.action == "build":
            print(f"built {cfg.editor.codex_image}: {cx.build_image(cfg, pull=not args.no_pull)}")
        elif args.action == "login":
            rc = cx.login(cfg)
            ok, status = cx.login_status(cfg)
            print(f"login status: {status}")
            return 0 if (rc == 0 and ok) else 1
        elif args.action == "logout":
            return cx.logout(cfg)
        labels = cx.image_labels(cfg)
        info = {
            "image": cfg.editor.codex_image,
            "image_present": labels is not None,
            "image_matches_build_files": bool(labels) and labels.get("tawsp.build_sha256") == cx.build_sha256(),
            "codex_version": cx.codex_version(cfg) if labels is not None else None,
            "login": cx.login_status(cfg)[1] if labels is not None else None,
            "volume": cfg.editor.codex_volume,
            "backend_in_config": cfg.editor.backend,
            "model": cfg.editor.model,
            "effort": cfg.editor.effort,
        }
        _print(info)
        return 0 if info["image_matches_build_files"] else 1
    elif args.cmd == "editor-check":
        from .experiments import run_editor_check

        s = run_editor_check(cfg, args.seed, args.step, select=args.select, out_root=args.out_root)
        _print(s)
    elif args.cmd == "run":
        from .experiments import run_policy

        _guard_eval_seeds(cfg, [args.seed], args)
        prot = read_json(args.protocol) if args.protocol else None
        s = run_policy(cfg, args.condition, args.seed, out_root=args.out_root, force=args.force, protocol=prot)
        _print({"final": s["final"], "acceptance": s["acceptance"]})
    elif args.cmd == "study":
        from .experiments import run_study

        prot = read_json(args.protocol) if args.protocol else None
        seeds = parse_seed_list(args.seeds) if args.seeds else cfg.study.eval_seeds
        _guard_eval_seeds(cfg, seeds, args)
        conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
        unknown = [c for c in conds if c not in CONDITIONS]
        if unknown:
            raise SystemExit(f"unknown condition(s) {unknown}; choose from {sorted(CONDITIONS)}")
        run_study(cfg, conds, seeds, out_root=args.out_root, force=args.force, protocol=prot)
    elif args.cmd == "shared":
        from .experiments import run_shared

        prot = read_json(args.protocol) if args.protocol else None
        seeds = parse_seed_list(args.seeds) if args.seeds else cfg.study.eval_seeds
        _guard_eval_seeds(cfg, seeds, args)
        for s in seeds:
            r = run_shared(cfg, s, args.pool, out_root=args.out_root, force=args.force, protocol=prot)
            print(f"seed {s}: immediate winner {r['immediate_winner']}, lookahead winner {r['lookahead_winner']}, H2 diff {r['H2_immediate_minus_lookahead']}")
    elif args.cmd == "matched":
        from .experiments import run_compute_matched

        seeds = parse_seed_list(args.seeds) if args.seeds else cfg.study.eval_seeds
        for s in seeds:
            r = run_compute_matched(cfg, s, args.reference, args.match, out_root=args.out_root, force=args.force)
            print(f"seed {s}: +{r['extra_updates']} updates -> audit NLL {r['final']['audit_nll']:.4f}")
    elif args.cmd == "replicate":
        from .replication import replication_config, run_replication, summarize_replication

        rcfg = replication_config(cfg) if not args.config else cfg
        seeds = parse_seed_list(args.seeds)
        for s in seeds:
            run_replication(rcfg, s, out_root=args.out_root, max_steps=args.max_steps, stop_at_target=not args.no_stop, force=args.force)
        _print(summarize_replication(rcfg, seeds, args.out_root))
    elif args.cmd == "steer-ceiling":
        from .experiments import run_steer_ceiling
        from .steer_report import ceiling_markdown

        rep = run_steer_ceiling(cfg, parse_seed_list(args.seeds), [float(x) for x in args.caps.split(",")],
                                [int(x) for x in args.every.split(",")], out_root=args.out_root, force=args.force,
                                report_only=args.report_only)
        print(ceiling_markdown(rep))
    elif args.cmd == "steer-report":
        from .experiments import study_root
        from .steer_report import steer_report, to_markdown

        root = Path(args.runs) if args.runs else study_root(cfg, args.out_root)
        rep = steer_report(root, args.adamw_root, args.rule_root)
        write_json(root / "steer_report.json", rep)
        (root / "steer_report.md").write_text(to_markdown(rep))
        print(to_markdown(rep))
    elif args.cmd == "report":
        from .analysis import build_report
        from .experiments import study_root

        rep = build_report(study_root(cfg, args.out_root))
        print((Path(study_root(cfg, args.out_root)) / "report.md").read_text())
        del rep
    elif args.cmd == "notebook":
        from .notebook import build_notebook

        text = build_notebook(args.pools, args.runs, rho=cfg.edit.rho, horizon=cfg.edit.horizon, lab_dir=args.lab)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        print(text)
    elif args.cmd == "generations":
        from .experiments import study_root
        from .generation import run_generations

        g = run_generations(cfg, study_root(cfg, args.out_root), max_new_tokens=args.max_new_tokens)
        _print(g["summary"])
    elif args.cmd == "test-eval":
        from .experiments import run_test_eval

        r = run_test_eval(cfg, args.protocol, out_root=args.out_root, confirm_frozen=args.confirm_frozen)
        _print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
