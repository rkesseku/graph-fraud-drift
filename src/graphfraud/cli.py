"""Command-line entry point: ``graphfraud describe``, ``run-all``, ``tune``, ``replay-bank``
and ``replay``."""

from __future__ import annotations

import argparse
import json

from .data import load_elliptic
from .gnn import GNNConfig
from .pipeline import MODELS, RunConfig, run_all
from .split import TemporalSplit


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="graphfraud", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("describe", help="print dataset statistics")
    d.add_argument("--raw-dir", default="data/raw")

    r = sub.add_parser("run-all", help="train every model and write metrics + figures")
    r.add_argument("--raw-dir", default="data/raw")
    r.add_argument("--out-dir", default="docs/results")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    r.add_argument("--val-start", type=int, default=30)
    r.add_argument("--train-end", type=int, default=34)
    r.add_argument("--dark-market-step", type=int, default=43)
    r.add_argument("--cost-missed", type=float, default=10.0)
    r.add_argument("--cost-false-alert", type=float, default=1.0)
    r.add_argument("--max-epochs", type=int, default=200)
    r.add_argument("--n-boot", type=int, default=2000)
    r.add_argument("--n-jobs", type=int, default=2, help="threads (results depend on it)")
    r.add_argument(
        "--no-rolling-threshold", action="store_true",
        help="skip the rolling-origin refits used to pick a threshold for the deployed model",
    )

    t = sub.add_parser(
        "tune",
        help="Optuna search for XGBoost on validation, then tuned vs default on test",
    )
    t.add_argument("--raw-dir", default="data/raw")
    t.add_argument("--out-dir", default="docs/results")
    t.add_argument("--models", nargs="+", default=["xgb_all"],
                   choices=[m for m in MODELS if m.startswith("xgb")])
    t.add_argument("--n-trials", type=int, default=60)
    t.add_argument("--timeout", type=float, default=None, help="seconds per model search")
    t.add_argument("--sampler-seed", type=int, default=0)
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    t.add_argument("--val-start", type=int, default=30)
    t.add_argument("--train-end", type=int, default=34)
    t.add_argument("--dark-market-step", type=int, default=43)
    t.add_argument("--cost-missed", type=float, default=10.0)
    t.add_argument("--cost-false-alert", type=float, default=1.0)
    t.add_argument("--xgb-rounds", type=int, default=1000)
    t.add_argument("--n-boot", type=int, default=2000)
    t.add_argument("--n-jobs", type=int, default=2, help="threads (results depend on it)")
    t.add_argument("--no-rolling-threshold", action="store_true")
    t.add_argument("--extra-n-jobs", type=int, nargs="*", default=[],
                   help="also evaluate both recipes at these thread counts")

    for name, help_ in (("replay-bank", "fit (a shard of) the model bank used by the replay"),
                        ("replay", "drift detectors and retraining policies over the test steps")):
        q = sub.add_parser(name, help=help_)
        q.add_argument("--raw-dir", default="data/raw")
        q.add_argument("--cache-dir", default="data/cache/replay")
        q.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
        q.add_argument("--delays", type=int, nargs="+", default=[1, 2, 3])
        q.add_argument("--n-jobs", type=int, default=2, help="threads (results depend on it)")
        if name == "replay-bank":
            q.add_argument("--shard", type=int, default=0)
            q.add_argument("--n-shards", type=int, default=1)
        else:
            q.add_argument("--out-dir", default="docs/results")
            q.add_argument("--n-boot", type=int, default=2000)

    args = parser.parse_args(argv)
    if args.cmd in ("replay-bank", "replay"):
        _replay(args)
        return
    if args.cmd == "describe":
        print(json.dumps(load_elliptic(args.raw_dir).summary(), indent=2))
        return
    if args.cmd == "tune":
        from .tuning import TuneConfig, run_tuning

        rc = RunConfig(
            seeds=tuple(args.seeds),
            c_fn=args.cost_missed,
            c_fp=args.cost_false_alert,
            split=TemporalSplit(args.val_start, args.train_end, args.dark_market_step),
            xgb_rounds=args.xgb_rounds,
            n_boot=args.n_boot,
            rolling_threshold=not args.no_rolling_threshold,
            n_jobs=args.n_jobs,
        )
        res = run_tuning(
            args.raw_dir, args.out_dir,
            TuneConfig(run=rc, models=tuple(args.models), n_trials=args.n_trials,
                       sampler_seed=args.sampler_seed, timeout=args.timeout,
                       extra_n_jobs=tuple(args.extra_n_jobs)),
        )
        for name, m in res["models"].items():
            for arm, a in m["arms"].items():
                s = a["summary"]
                print(f"{name:14s} {arm:11s} F1 {s['f1']['mean']:.3f}  "
                      f"AUPRC {s['auprc']['mean']:.3f}  cost@0.5 {s['cost_at_0.5']['mean']:.4f}")
        return
    cfg = RunConfig(
        seeds=tuple(args.seeds),
        c_fn=args.cost_missed,
        c_fp=args.cost_false_alert,
        split=TemporalSplit(args.val_start, args.train_end, args.dark_market_step),
        gnn=GNNConfig(max_epochs=args.max_epochs),
        n_boot=args.n_boot,
        models=tuple(args.models),
        rolling_threshold=not args.no_rolling_threshold,
        n_jobs=args.n_jobs,
    )
    result = run_all(args.raw_dir, args.out_dir, cfg)
    for name, m in result["models"].items():
        s = m["summary"]
        print(
            f"{name:14s} F1 {s['f1']['mean']:.3f} +/- {s['f1']['sd']:.3f}  "
            f"AUPRC {s['auprc']['mean']:.3f}  "
            f"post-shutdown F1 {s['f1_post_shutdown']['mean']:.3f}  "
            f"cost@0.5 {s['cost_at_0.5']['mean']:.4f}  "
            + "  ".join(
                f"{k} {v['cost']['mean']:.4f}"
                for k, v in s["threshold_variants"].items()
                if "cost" in v
            )
        )


def _replay(args: argparse.Namespace) -> None:
    from pathlib import Path

    from .replay import ModelBank, ReplayConfig, fill_bank, report_markdown, run_replay

    g = load_elliptic(args.raw_dir)
    bank = ModelBank(g.x, g.y, g.step, args.cache_dir, n_jobs=args.n_jobs)
    cfg = ReplayConfig(seeds=tuple(args.seeds), delays=tuple(args.delays), n_jobs=args.n_jobs)
    last = int(g.step.max())
    if args.cmd == "replay-bank":
        for seed in cfg.seeds:
            bank.rounds_for(seed, cfg)
        fill_bank(bank, cfg, last, args.shard, args.n_shards)
        return
    cfg.n_boot = args.n_boot
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    fill_bank(bank, cfg, last, log=log)
    res = run_replay(bank, cfg, log=log)
    (out / "replay.json").write_text(json.dumps(res, indent=1))
    (out / "replay.md").write_text(report_markdown(res))
    (out / "replay_log.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
