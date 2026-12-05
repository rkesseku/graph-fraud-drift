"""Step-by-step replay of the test period: drift detectors and retraining policies.

The deployed model at the start of the test period is the headline XGBoost recipe on the 165
features, trained on labelled steps 1-34. The replay then walks forward one time step at a time.
Before step ``t`` is scored, a policy may retrain on the labels it would really have: with a label
delay of ``d`` steps, labels are known for steps ``<= t - d`` (and never fewer than the original
training window, steps 1-34). Unlabelled features of step ``t`` itself are known when it is
scored, so feature and score drift can be checked on step ``t`` before alerts go out.

Every model is fitted with the deployed recipe (same hyperparameters, seed and tree count), so a
model is fully defined by ``(seed, first step, last step)`` of its training window. All policies
draw from one bank of such models, which is what makes a replay of many policies affordable.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from .boosting import DEFAULT_PARAMS
from .drift import (
    alert_rate_shift,
    domain_classifier_auc,
    mean_feature_psi,
    score_psi,
)
from .metrics import confusion, cost_optimal_threshold, prf

EXPANDING = 0  # window width 0 = expanding window from step 1

DETECTORS = {
    # name: (description, uses labels, higher value means drift)
    "feature_psi": ("mean PSI over the 165 features, step t vs training window", False, True),
    "domain_auc": ("domain-classifier AUC, step t vs training window", False, True),
    "score_psi": ("PSI of model scores (logit), step t vs training window", False, True),
    "alert_rate": ("|log ratio| of alert rate at 0.5, step t vs training window", False, True),
    "perf_f1": ("F1 at 0.5 on the newest labelled step not used in training", True, False),
}


@dataclass
class ReplayConfig:
    seeds: tuple[int, ...] = (0, 1, 2)
    train_end: int = 34  # end of the original training window
    val_start: int = 30  # validation block used once, to pick the tree count
    shutdown: int = 43
    delays: tuple[int, ...] = (1, 2, 3)
    main_delay: int = 2
    windows: tuple[int, ...] = (EXPANDING, 10, 5)  # 0 = expanding, else sliding width in steps
    every_k: tuple[int, ...] = (1, 3, 5)
    calib_first: int = 25  # detector thresholds: one-step-ahead values on steps 25..train_end
    recal_steps: int = 5  # threshold recalibration uses the newest 5 out-of-sample labelled steps
    c_fn: float = 10.0
    c_fp: float = 1.0
    n_boot: int = 2000
    n_jobs: int = 2
    max_rounds: int = 1000
    early_stopping: int = 50
    rounds: dict[int, int] = field(default_factory=dict)  # tree count per seed (filled if empty)


def window_start(end: int, width: int) -> int:
    return 1 if width == EXPANDING else max(1, end - width + 1)


def window_name(width: int) -> str:
    return "expanding" if width == EXPANDING else f"sliding{width}"


class ModelBank:
    """Scores for every node from models fitted on ``[start, end]`` with the deployed recipe.

    Score vectors are cached as ``.npy`` files in ``cache_dir`` so that several processes can fill
    the bank in parallel and reruns of the analysis cost nothing.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        step: np.ndarray,
        cache_dir: str | Path,
        params: dict | None = None,
        n_jobs: int = 2,
    ) -> None:
        self.x, self.y, self.step = x, y, step
        self.y01 = np.clip(y, 0, 1).astype(np.int64)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.n_jobs = n_jobs
        self._mem: dict[tuple[int, int, int], np.ndarray] = {}

    def path(self, seed: int, start: int, end: int) -> Path:
        return self.cache / f"s{seed}_{start}_{end}.npy"

    def rounds_for(self, seed: int, cfg: ReplayConfig) -> int:
        """Tree count chosen once by early stopping on the validation block (fit 1-29)."""
        if seed in cfg.rounds:
            return int(cfg.rounds[seed])
        f = self.cache / f"rounds_s{seed}.json"
        if f.exists():
            return int(json.loads(f.read_text())["rounds"])
        lab = self.y >= 0
        fit = lab & (self.step < cfg.val_start)
        val = lab & (self.step >= cfg.val_start) & (self.step <= cfg.train_end)
        clf = XGBClassifier(
            n_estimators=cfg.max_rounds, early_stopping_rounds=cfg.early_stopping,
            random_state=seed, n_jobs=self.n_jobs, **self.params,
        )
        clf.fit(self.x[fit], self.y01[fit], eval_set=[(self.x[val], self.y01[val])],
                verbose=False)
        rounds = int(clf.best_iteration) + 1
        f.write_text(json.dumps({"seed": seed, "rounds": rounds}))
        return rounds

    def scores(self, seed: int, start: int, end: int, rounds: int) -> np.ndarray:
        key = (seed, start, end)
        if key in self._mem:
            return self._mem[key]
        f = self.path(*key)
        if f.exists():
            p = np.load(f)
        else:
            m = (self.y >= 0) & (self.step >= start) & (self.step <= end)
            clf = XGBClassifier(
                n_estimators=rounds, random_state=seed, n_jobs=self.n_jobs, **self.params
            )
            clf.fit(self.x[m], self.y01[m], verbose=False)
            p = clf.predict_proba(self.x)[:, 1].astype(np.float32)
            tmp = f.with_suffix(".tmp.npy")
            np.save(tmp, p)
            tmp.replace(f)
        self._mem[key] = p
        return p


def required_windows(cfg: ReplayConfig, last_step: int) -> list[tuple[int, int]]:
    """Every (start, end) a policy or a calibration step can ask for."""
    out = {(1, e) for e in range(cfg.calib_first - 1, cfg.train_end)}  # calibration, end s-1
    for w in cfg.windows:
        for e in range(cfg.train_end, last_step):
            out.add((window_start(e, w), e))
    return sorted(out, key=lambda k: (k[1], k[0]))


def fill_bank(
    bank: ModelBank, cfg: ReplayConfig, last_step: int, shard: int = 0, n_shards: int = 1,
    log: Callable[[str], None] = print,
) -> None:
    """Fit the share ``shard`` of all (seed, window) models that are not cached yet."""
    jobs = [(s, a, b) for s in cfg.seeds for a, b in required_windows(cfg, last_step)]
    mine = jobs[shard::n_shards]
    for i, (seed, a, b) in enumerate(mine):
        if bank.path(seed, a, b).exists():
            continue
        t0 = time.perf_counter()
        bank.scores(seed, a, b, bank.rounds_for(seed, cfg))
        bank._mem.clear()
        log(f"[bank {shard}/{n_shards}] {i + 1}/{len(mine)} seed={seed} steps {a}-{b} "
            f"({time.perf_counter() - t0:.1f}s)")


class Replay:
    """Runs detectors and policies over the test steps for one seed."""

    def __init__(self, bank: ModelBank, cfg: ReplayConfig, seed: int, feat_cache: dict) -> None:
        self.bank, self.cfg, self.seed = bank, cfg, seed
        self.rounds = bank.rounds_for(seed, cfg)
        self.step = bank.step
        self.lab = bank.y >= 0
        self.y01 = bank.y01
        self.first_test = cfg.train_end + 1
        self.last = int(self.step.max())
        self.test_steps = list(range(self.first_test, self.last + 1))
        self.feat_cache = feat_cache  # shared across seeds: feature stats do not depend on seed
        self._rows = {int(s): np.flatnonzero(self.step == s) for s in np.unique(self.step)}
        self._lab_rows = {s: r[self.lab[r]] for s, r in self._rows.items()}

    # ---- helpers -------------------------------------------------------------
    def p(self, start: int, end: int) -> np.ndarray:
        return self.bank.scores(self.seed, start, end, self.rounds)

    def window_rows(self, start: int, end: int) -> np.ndarray:
        return np.concatenate([self._rows[s] for s in range(start, end + 1) if s in self._rows])

    def stat(self, name: str, live: tuple[int, int], t: int, delay: int) -> float | None:
        a, b = live
        if name in ("feature_psi", "domain_auc"):
            key = (name, a, b, t)
            if key not in self.feat_cache:
                ref = self.bank.x[self.window_rows(a, b)]
                cur = self.bank.x[self._rows[t]]
                self.feat_cache[key] = (
                    mean_feature_psi(ref, cur) if name == "feature_psi"
                    else domain_classifier_auc(ref, cur, n_jobs=self.bank.n_jobs)
                )
            return self.feat_cache[key]
        p = self.p(a, b)
        if name == "score_psi":
            return score_psi(p[self.window_rows(a, b)], p[self._rows[t]])
        if name == "alert_rate":
            return alert_rate_shift(p[self.window_rows(a, b)], p[self._rows[t]], 0.5)
        if name == "perf_f1":
            s = t - delay  # newest labelled step
            if s <= b or s not in self._lab_rows:
                return None  # no out-of-sample labels yet
            r = self._lab_rows[s]
            if self.y01[r].sum() == 0:
                return None  # F1 undefined without illicit labels
            tp, fp, fn, _ = confusion(self.y01[r], p[r] >= 0.5)
            return prf(tp, fp, fn)[2]
        raise KeyError(name)

    def calibrate(self) -> dict[str, dict]:
        """One-step-ahead statistic on steps calib_first..train_end (model trained on 1..s-1)."""
        out = {}
        for name, (_, _, higher) in DETECTORS.items():
            vals = {}
            for s in range(self.cfg.calib_first, self.cfg.train_end + 1):
                # perf_f1 with delay 1 on step s means the model trained on 1..s-2 scored s-1;
                # use the direct one-step-ahead F1 on step s instead (delay does not matter here)
                v = (self.stat(name, (1, s - 1), s + 1, 1) if name == "perf_f1"
                     else self.stat(name, (1, s - 1), s, 1))
                if v is not None:
                    vals[s] = v
            arr = np.array(list(vals.values()))
            out[name] = {
                "values": vals,
                "threshold": float(arr.max() if higher else arr.min()),
                "higher_is_drift": higher,
            }
        return out

    def fires(self, name: str, value: float | None, calib: dict) -> bool:
        if value is None:
            return False
        c = calib[name]
        return value > c["threshold"] if c["higher_is_drift"] else value < c["threshold"]

    def available_end(self, t: int, delay: int) -> int:
        return max(self.cfg.train_end, t - delay)

    # ---- policies ------------------------------------------------------------
    def run_policy(self, kind: str, delay: int, width: int, calib: dict, arg=None) -> dict:
        """Return per-step live window, threshold, detector value and retrain flag."""
        live = (1, self.cfg.train_end)
        rows = []
        for t in self.test_steps:
            e = self.available_end(t, delay)
            want = (window_start(e, width), e)
            retrain, value, thr = False, None, 0.5
            if kind == "every":
                if (t - self.first_test) % arg == 0 and want != live:
                    live, retrain = want, True
            elif kind == "detector":
                value = self.stat(arg, live, t, delay)
                if self.fires(arg, value, calib) and e > live[1]:
                    live, retrain = want, True
            elif kind == "recal":
                thr = self.recal_threshold_frozen(t, delay)
            elif kind == "every_recal":
                if want != live:
                    live, retrain = want, True
                thr = self.recal_threshold_rolling(live[1])
            elif kind != "frozen":
                raise KeyError(kind)
            rows.append({"step": t, "live": list(live), "retrain": retrain,
                         "threshold": float(thr),
                         "detector_value": None if value is None else float(value)})
        return {"steps": rows}

    def recal_threshold_frozen(self, t: int, delay: int) -> float:
        """Frozen model, threshold re-chosen on its newest out-of-sample labelled steps."""
        e = t - delay
        steps = [s for s in range(self.cfg.train_end + 1, e + 1)][-self.cfg.recal_steps:]
        if not steps:
            return 0.5
        r = np.concatenate([self._lab_rows[s] for s in steps])
        p = self.p(1, self.cfg.train_end)
        return cost_optimal_threshold(self.y01[r], p[r], self.cfg.c_fn, self.cfg.c_fp)

    def recal_threshold_rolling(self, end: int) -> float:
        """Threshold on one-step-ahead scores: step s scored by the model trained on 1..s-1."""
        steps = list(range(end - self.cfg.recal_steps + 1, end + 1))
        ys, ps = [], []
        for s in steps:
            r = self._lab_rows[s]
            ys.append(self.y01[r])
            ps.append(self.p(1, s - 1)[r])
        return cost_optimal_threshold(np.concatenate(ys), np.concatenate(ps),
                                      self.cfg.c_fn, self.cfg.c_fp)

    def evaluate(self, run: dict) -> dict:
        """Per-step labelled rows: counts, AUPRC and cost of the live model at its threshold."""
        per = []
        for r in run["steps"]:
            t = r["step"]
            rows = self._lab_rows[t]
            y = self.y01[rows]
            p = self.p(*r["live"])[rows]
            tp, fp, fn, tn = confusion(y, p >= r["threshold"])
            per.append({
                "step": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "f1": prf(tp, fp, fn)[2],
                "auprc": float(average_precision_score(y, p)) if 0 < y.sum() < len(y)
                else float("nan"),
                "cost": (self.cfg.c_fn * fn + self.cfg.c_fp * fp) / max(len(y), 1),
            })
        return {"per_step": per}

    def scores_for(self, run: dict) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
        out = {}
        for r in run["steps"]:
            rows = self._lab_rows[r["step"]]
            out[r["step"]] = (self.y01[rows], self.p(*r["live"])[rows], r["threshold"])
        return out


def policy_specs(cfg: ReplayConfig) -> dict[str, tuple[str, int, object]]:
    """name -> (kind, window width, argument)."""
    specs: dict[str, tuple[str, int, object]] = {
        "frozen": ("frozen", EXPANDING, None),
        "recal_only": ("recal", EXPANDING, None),
        "every1_expanding_recal": ("every_recal", EXPANDING, None),
    }
    for w in cfg.windows:
        for k in cfg.every_k:
            specs[f"every{k}_{window_name(w)}"] = ("every", w, k)
        for d in DETECTORS:
            specs[f"on_{d}_{window_name(w)}"] = ("detector", w, d)
    return specs


# ---- block bootstrap over time steps and seeds -------------------------------------------------
def _pooled(arm: list[dict[int, tuple]], steps: list[int], seeds_idx: np.ndarray,
            steps_idx: np.ndarray, cfg: ReplayConfig, need_auprc: bool) -> dict[str, float]:
    f1s, costs, aps = [], [], []
    sel_steps = [steps[i] for i in steps_idx]
    for si in seeds_idx:
        data = arm[si]
        tp = fp = fn = n = 0
        for s in sel_steps:
            y, p, thr = data[s]
            a, b, c, _ = confusion(y, p >= thr)
            tp, fp, fn, n = tp + a, fp + b, fn + c, n + len(y)
        f1s.append(prf(tp, fp, fn)[2])
        costs.append((cfg.c_fn * fn + cfg.c_fp * fp) / max(n, 1))
        if need_auprc:
            y = np.concatenate([data[s][0] for s in sel_steps])
            p = np.concatenate([data[s][1] for s in sel_steps])
            aps.append(float(average_precision_score(y, p)) if 0 < y.sum() < len(y)
                       else float("nan"))
    out = {"f1": float(np.mean(f1s)), "cost": float(np.mean(costs))}
    if need_auprc:
        out["auprc"] = float(np.nanmean(aps))
    return out


def _ratio(num: float, den: float) -> float:
    """num / den, or NaN when the denominator is zero (no loss to win back)."""
    return num / den if den != 0 else float("nan")


def bootstrap_policies(
    arms: dict[str, list[dict[int, tuple]]],
    post_steps: list[int],
    pre_steps: list[int],
    cfg: ReplayConfig,
    reference: str = "frozen",
    seed: int = 0,
) -> dict[str, dict]:
    """Paired bootstrap that resamples post-shutdown steps, pre-shutdown steps and seeds.

    Each replicate draws post steps, pre steps and seeds with replacement (one draw shared by
    every policy, so differences are paired). For each policy it reports the pooled post-shutdown
    F1, AUPRC and cost, the difference from the frozen model, and the share of the frozen model's
    pre-to-post loss that the policy wins back:
    ``(policy_post - frozen_post) / (frozen_pre - frozen_post)`` for F1 and AUPRC.
    """
    rng = np.random.default_rng(seed)
    n_seeds = len(arms[reference])
    names = list(arms)
    point = {n: _pooled(arms[n], post_steps, np.arange(n_seeds), np.arange(len(post_steps)),
                        cfg, True) for n in names}
    pre_point = _pooled(arms[reference], pre_steps, np.arange(n_seeds),
                        np.arange(len(pre_steps)), cfg, True)
    reps: dict[str, list[dict]] = {n: [] for n in names}
    pre_reps = []
    for _ in range(cfg.n_boot):
        sidx = rng.integers(0, n_seeds, n_seeds)
        pidx = rng.integers(0, len(post_steps), len(post_steps))
        qidx = rng.integers(0, len(pre_steps), len(pre_steps))
        pre_reps.append(_pooled(arms[reference], pre_steps, sidx, qidx, cfg, True))
        for n in names:
            reps[n].append(_pooled(arms[n], post_steps, sidx, pidx, cfg, True))

    def ci(a: np.ndarray) -> list[float]:
        a = a[np.isfinite(a)]
        if a.size == 0:
            return [float("nan"), float("nan")]
        return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]

    out = {}
    for n in names:
        res: dict[str, dict] = {}
        for m in ("f1", "auprc", "cost"):
            v = np.array([r[m] for r in reps[n]])
            ref = np.array([r[m] for r in reps[reference]])
            block = {
                "estimate": point[n][m],
                "ci95": ci(v),
                "diff_vs_frozen": point[n][m] - point[reference][m],
                "diff_ci95": ci(v - ref),
            }
            if m in ("f1", "auprc"):
                pre = np.array([r[m] for r in pre_reps])
                loss = pre - ref
                with np.errstate(divide="ignore", invalid="ignore"):
                    frac = (v - ref) / loss
                point_loss = pre_point[m] - point[reference][m]
                block["recovered_share"] = _ratio(point[n][m] - point[reference][m], point_loss)
                block["recovered_share_ci95"] = ci(frac)
            else:
                block["pct_change_vs_frozen"] = 100 * _ratio(
                    point[n][m] - point[reference][m], point[reference][m]
                )
            res[m] = block
        out[n] = res
    out["_frozen_pre_shutdown"] = pre_point
    return out


# ---- driver -----------------------------------------------------------------------------------
def run_replay(bank: ModelBank, cfg: ReplayConfig, log: Callable[[str], None] = print) -> dict:
    t_start = time.perf_counter()
    last = int(bank.step.max())
    feat_cache: dict = {}
    specs = policy_specs(cfg)
    seeds_out = {}
    arms: dict[int, dict[str, list]] = {d: {n: [] for n in specs} for d in cfg.delays}
    monitoring: dict[str, dict] = {}
    for seed in cfg.seeds:
        rp = Replay(bank, cfg, seed, feat_cache)
        calib = rp.calibrate()
        log(f"seed {seed}: rounds {rp.rounds}; thresholds " + ", ".join(
            f"{k}={v['threshold']:.4f}" for k, v in calib.items()))
        # monitoring the frozen model: value of every detector on every test step
        mon = {}
        for d in cfg.delays:
            for name in DETECTORS:
                if name != "perf_f1" and d != cfg.delays[0]:
                    continue  # unlabelled detectors do not depend on the delay
                vals = {t: rp.stat(name, (1, cfg.train_end), t, d) for t in rp.test_steps}
                fired = [t for t, v in vals.items() if rp.fires(name, v, calib)]
                key = name if name != "perf_f1" else f"perf_f1_delay{d}"
                # the step whose data the value is computed from: the step itself for unlabelled
                # detectors, the newest labelled step (t - d) for performance drift. A fire only
                # counts as a detection when its evidence comes from on or after the shutdown.
                lag = d if name == "perf_f1" else 0
                post = [t for t in fired if t - lag >= cfg.shutdown]
                pre_eval = [t for t, v in vals.items() if v is not None and t - lag < cfg.shutdown]
                mon[key] = {
                    "values": vals,
                    "evidence_lag": lag,
                    "fired_steps": fired,
                    "false_alarms_before_shutdown": sum(t - lag < cfg.shutdown for t in fired),
                    "pre_shutdown_steps": len(pre_eval),
                    "first_fire_after_shutdown": post[0] if post else None,
                    "steps_to_detect": (post[0] - cfg.shutdown) if post else None,
                }
        per_policy = {}
        for d in cfg.delays:
            for name, (kind, width, arg) in specs.items():
                run = rp.run_policy(kind, d, width, calib, arg)
                ev = rp.evaluate(run)
                per_policy.setdefault(f"delay{d}", {})[name] = {
                    "retrain_steps": [r["step"] for r in run["steps"] if r["retrain"]],
                    "live": [r["live"] for r in run["steps"]],
                    "thresholds": [r["threshold"] for r in run["steps"]],
                    "per_step": ev["per_step"],
                }
                arms[d][name].append(rp.scores_for(run))
        seeds_out[seed] = {
            "rounds": rp.rounds,
            "calibration": calib,
            "monitoring": mon,
            "policies": per_policy,
        }
        monitoring[seed] = mon
        log(f"seed {seed} done ({time.perf_counter() - t_start:.0f}s)")

    first_test = cfg.train_end + 1
    post_steps = list(range(cfg.shutdown, last + 1))
    pre_steps = list(range(first_test, cfg.shutdown))
    all_steps = list(range(first_test, last + 1))
    totals = {}
    for d in cfg.delays:
        log(f"bootstrap delay {d}")
        totals[f"delay{d}"] = {
            "post_shutdown": bootstrap_policies(arms[d], post_steps, pre_steps, cfg),
            "post_shutdown_counts": {
                n: {
                    k: float(np.mean([
                        sum(r[k] for r in seeds_out[sd]["policies"][f"delay{d}"][n]["per_step"]
                            if r["step"] >= cfg.shutdown)
                        for sd in cfg.seeds
                    ]))
                    for k in ("tp", "fp", "fn")
                }
                for n in specs
            },
            "all_test": {
                n: _pooled(arms[d][n], all_steps, np.arange(len(cfg.seeds)),
                           np.arange(len(all_steps)), cfg, True)
                for n in specs
            },
        }
    rows = {int(s): {"illicit": int(((bank.step == s) & (bank.y == 1)).sum()),
                     "licit": int(((bank.step == s) & (bank.y == 0)).sum()),
                     "all": int((bank.step == s).sum())}
            for s in all_steps}
    return {
        "config": {k: v for k, v in asdict(cfg).items()},
        "detectors": {k: v[0] for k, v in DETECTORS.items()},
        "policies": {n: {"kind": k, "window": window_name(w), "arg": a}
                     for n, (k, w, a) in specs.items()},
        "label_counts_by_step": rows,
        "seeds": {str(k): v for k, v in seeds_out.items()},
        "totals": totals,
        "seconds": time.perf_counter() - t_start,
    }


def report_markdown(res: dict) -> str:
    """Plain tables of the replay: detector timing and post-shutdown totals per delay."""
    cfg = res["config"]
    seeds = list(res["seeds"])
    lines = ["# Drift detection and retraining replay", ""]
    lines += [f"Seeds {', '.join(seeds)}; shutdown step {cfg['shutdown']}; "
              f"costs missed = {cfg['c_fn']:g}, false alert = {cfg['c_fp']:g}; "
              f"{cfg['n_boot']} bootstrap draws over post-shutdown steps, pre-shutdown steps "
              "and seeds.", ""]
    lines += ["## Detectors on the frozen model", "",
              "| Detector | Threshold (per seed) | False alarms, steps 35-42 (per seed) | "
              "First fire after shutdown (per seed) |", "|---|---|---|---|"]
    mon0 = res["seeds"][seeds[0]]["monitoring"]
    for key in mon0:
        base = key.split("_delay")[0]
        thr = [res["seeds"][s]["calibration"][base]["threshold"] for s in seeds]
        fa = [res["seeds"][s]["monitoring"][key]["false_alarms_before_shutdown"] for s in seeds]
        ff = [res["seeds"][s]["monitoring"][key]["first_fire_after_shutdown"] for s in seeds]
        n_pre = mon0[key]["pre_shutdown_steps"]
        lines.append(f"| {key} | {', '.join(f'{t:.3f}' for t in thr)} | "
                     f"{', '.join(f'{a}/{n_pre}' for a in fa)} | "
                     f"{', '.join('never' if f is None else str(f) for f in ff)} |")
    for dkey, tot in res["totals"].items():
        post = tot["post_shutdown"]
        pre = post["_frozen_pre_shutdown"]
        lines += ["", f"## Post-shutdown steps 43-49, label {dkey.replace('delay', 'delay ')}",
                  "", f"Frozen model before the shutdown (steps 35-42): F1 {pre['f1']:.3f}, "
                  f"AUPRC {pre['auprc']:.3f}, cost {pre['cost']:.4f}.", "",
                  "| Policy | Retrains (seed 0) | F1 [95% CI] | F1 share of loss won back | "
                  "AUPRC [95% CI] | AUPRC share won back | Cost [95% CI] | Cost vs frozen | "
                  "F1 all test steps | Caught / missed / false alerts (seed mean) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name, b in post.items():
            if name.startswith("_"):
                continue
            rt = res["seeds"][seeds[0]]["policies"][dkey][name]["retrain_steps"]
            f, a, c = b["f1"], b["auprc"], b["cost"]
            lines.append(
                f"| {name} | {len(rt)} | {f['estimate']:.3f} [{f['ci95'][0]:.3f}, "
                f"{f['ci95'][1]:.3f}] | {f['recovered_share']:.1%} "
                f"[{f['recovered_share_ci95'][0]:.1%}, {f['recovered_share_ci95'][1]:.1%}] | "
                f"{a['estimate']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] | "
                f"{a['recovered_share']:.1%} | {c['estimate']:.4f} [{c['ci95'][0]:.4f}, "
                f"{c['ci95'][1]:.4f}] | {c['pct_change_vs_frozen']:+.1f}% "
                f"[{c['diff_ci95'][0]:+.4f}, {c['diff_ci95'][1]:+.4f}] | "
                f"{tot['all_test'][name]['f1']:.3f} | "
                f"{tot['post_shutdown_counts'][name]['tp']:.1f} / "
                f"{tot['post_shutdown_counts'][name]['fn']:.1f} / "
                f"{tot['post_shutdown_counts'][name]['fp']:.1f} |")
    return "\n".join(lines) + "\n"
