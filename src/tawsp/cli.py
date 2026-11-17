"""Command-line interface: ``tawsp <command> [--config FILE] [--set key=value ...]``."""

from __future__ import annotations

import argparse
import json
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
    print(json.dumps(obj, indent=2, default=str))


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

    p = sub.add_parser("run", help="Experiment A: one condition x seed")
    _common(p)
    p.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--protocol", default=None)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("study", help="Experiment A: several conditions x seeds (seed-major order)")
    _common(p)
    p.add_argument("--conditions", default=",".join(CORE_CONDITIONS))
    p.add_argument("--seeds", default=None)
    p.add_argument("--protocol", default=None)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("shared", help="Experiment B: shared-checkpoint immediate vs lookahead selection")
    _common(p)
    p.add_argument("--pool", default="llm", choices=["llm", "random", "gradient", "scripted"])
    p.add_argument("--seeds", default=None)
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

    p = sub.add_parser("report", help="aggregate a study directory into report.json / report.md")
    _common(p)

    p = sub.add_parser("generations", help="secondary diagnostics: fixed-prompt generations and repetition rates")
    _common(p)
    p.add_argument("--max-new-tokens", type=int, default=64)

    p = sub.add_parser("test-eval", help="evaluate all finished runs on the test split (after freezing!)")
    _common(p)
    p.add_argument("--protocol", required=True)
    p.add_argument("--confirm-frozen", action="store_true")

    args = ap.parse_args(argv)
    cfg = _cfg(args)

    if args.cmd == "prepare-data":
        from .data import prepare_corpus

        c = prepare_corpus(cfg.data)
        m = c.manifest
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

        prot = freeze_protocol(cfg, args.out, args.notes)
        print(f"frozen protocol {prot['protocol_hash'][:16]} -> {args.out}")
    elif args.cmd == "run":
        from .experiments import run_policy

        prot = read_json(args.protocol) if args.protocol else None
        s = run_policy(cfg, args.condition, args.seed, out_root=args.out_root, force=args.force, protocol=prot)
        _print({"final": s["final"], "acceptance": s["acceptance"]})
    elif args.cmd == "study":
        from .experiments import run_study

        prot = read_json(args.protocol) if args.protocol else None
        seeds = parse_seed_list(args.seeds) if args.seeds else cfg.study.eval_seeds
        conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
        run_study(cfg, conds, seeds, out_root=args.out_root, force=args.force, protocol=prot)
    elif args.cmd == "shared":
        from .experiments import run_shared

        seeds = parse_seed_list(args.seeds) if args.seeds else cfg.study.eval_seeds
        for s in seeds:
            r = run_shared(cfg, s, args.pool, out_root=args.out_root, force=args.force)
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
    elif args.cmd == "report":
        from .analysis import build_report
        from .experiments import study_root

        rep = build_report(study_root(cfg, args.out_root))
        print((Path(study_root(cfg, args.out_root)) / "report.md").read_text())
        del rep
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
