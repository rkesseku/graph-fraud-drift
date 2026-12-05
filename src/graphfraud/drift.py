"""Drift statistics that need no labels (features, scores) or only delayed labels (F1).

Every statistic compares one *current* time step with a *reference* set of transactions (the live
model's training window). Detectors fire when a statistic crosses a threshold calibrated on
one-step-ahead values from steps inside the original training period, so the test period is
never used to set them.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

EPS = 1e-4


def psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """Population stability index of one variable, bins at reference quantiles.

    Tied quantiles are merged, so a variable that is constant in the reference gives one bin and
    PSI 0 unless the current values move off that constant.
    """
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)[1:-1]))
    r = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=len(edges) + 1)
    c = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=len(edges) + 1)
    r = np.clip(r / r.sum(), EPS, None)
    c = np.clip(c / c.sum(), EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def mean_feature_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """Mean PSI over the columns of ``ref`` and ``cur``."""
    return float(np.mean([psi(ref[:, j], cur[:, j], n_bins) for j in range(ref.shape[1])]))


def domain_classifier_auc(
    ref: np.ndarray, cur: np.ndarray, max_rows: int = 4000, seed: int = 0, n_jobs: int = 2
) -> float:
    """Cross-validated AUC of a small classifier telling ``cur`` rows from ``ref`` rows.

    0.5 means the two samples are indistinguishable. Both sides are subsampled to at most
    ``max_rows`` rows so the statistic does not depend on window length.
    """
    rng = np.random.default_rng(seed)
    a = ref[rng.choice(len(ref), min(max_rows, len(ref)), replace=False)]
    b = cur[rng.choice(len(cur), min(max_rows, len(cur)), replace=False)]
    x = np.vstack([a, b])
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    oof = np.empty(len(y))
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y):
        clf = XGBClassifier(
            n_estimators=60, max_depth=3, learning_rate=0.2, subsample=0.8,
            tree_method="hist", random_state=seed, n_jobs=n_jobs,
        )
        clf.fit(x[tr], y[tr])
        oof[te] = clf.predict_proba(x[te])[:, 1]
    return float(roc_auc_score(y, oof))


def alert_rate_shift(ref_scores: np.ndarray, cur_scores: np.ndarray, threshold: float) -> float:
    """Absolute log ratio of the alert rate on the current step to the reference alert rate."""
    r = max(float(np.mean(ref_scores >= threshold)), EPS)
    c = max(float(np.mean(cur_scores >= threshold)), EPS)
    return float(abs(np.log(c / r)))


def score_psi(ref_scores: np.ndarray, cur_scores: np.ndarray, n_bins: int = 10) -> float:
    """PSI of model scores on the logit scale (scores pile up near 0, so raw deciles tie)."""
    def logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    return psi(logit(ref_scores), logit(cur_scores), n_bins)
