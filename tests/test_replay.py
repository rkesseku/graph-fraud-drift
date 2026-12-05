import numpy as np
import pytest

from graphfraud.data import load_elliptic
from graphfraud.drift import (
    alert_rate_shift,
    domain_classifier_auc,
    mean_feature_psi,
    psi,
    score_psi,
)
from graphfraud.replay import (
    ModelBank,
    Replay,
    ReplayConfig,
    fill_bank,
    policy_specs,
    required_windows,
    run_replay,
    window_start,
)
from graphfraud.testing import write_synthetic_elliptic


def small_cfg(**kw) -> ReplayConfig:
    base = dict(seeds=(0, 1), train_end=8, val_start=6, shutdown=11, delays=(1, 2), main_delay=1,
                windows=(0, 3), every_k=(1, 2), calib_first=5, recal_steps=2, n_boot=30,
                n_jobs=1, max_rounds=30, early_stopping=5)
    base.update(kw)
    return ReplayConfig(**base)


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    raw = write_synthetic_elliptic(tmp_path_factory.mktemp("raw"), shift_step=11, seed=3)
    g = load_elliptic(raw, n_local=6)
    return ModelBank(g.x, g.y, g.step, tmp_path_factory.mktemp("cache"), n_jobs=1)


def test_psi_zero_for_same_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, a) == pytest.approx(0.0, abs=1e-9)
    assert psi(a, a + 2) > 1.0
    assert psi(np.zeros(100), np.zeros(50)) == pytest.approx(0.0, abs=1e-9)
    x = rng.normal(size=(2000, 3))
    assert mean_feature_psi(x, x[:1000]) < 0.05


def test_domain_classifier_detects_shift_only_when_present():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(800, 4))
    b = rng.normal(size=(800, 4))
    assert abs(domain_classifier_auc(a, b, n_jobs=1) - 0.5) < 0.12
    assert domain_classifier_auc(a, b + 1.5, n_jobs=1) > 0.85


def test_score_drift_statistics():
    rng = np.random.default_rng(2)
    p = rng.uniform(size=4000)
    assert alert_rate_shift(p, p, 0.5) == pytest.approx(0.0)
    assert alert_rate_shift(p, p * 0.5, 0.5) > 3  # no alerts left: clipped log ratio is large
    assert score_psi(p, p) == pytest.approx(0.0, abs=1e-9)
    assert score_psi(p, p**3) > 0.2


def test_window_start_and_required_windows():
    assert window_start(20, 0) == 1 and window_start(20, 10) == 11 and window_start(3, 10) == 1
    cfg = small_cfg()
    w = required_windows(cfg, 12)
    assert (1, 4) in w and (1, 11) in w and (9, 11) in w and (6, 8) in w
    assert all(b < 12 for _, b in w)  # never trains on the last step


def test_bank_caches_and_never_trains_on_future(bank):
    cfg = small_cfg()
    r = bank.rounds_for(0, cfg)
    assert 1 <= r <= cfg.max_rounds and bank.rounds_for(0, cfg) == r
    p = bank.scores(0, 1, 8, r)
    assert bank.path(0, 1, 8).exists()
    bank._mem.clear()
    assert np.array_equal(bank.scores(0, 1, 8, r), p)
    # a model trained on steps 1-8 must not change when labels of later steps change
    y2 = bank.y.copy()
    y2[bank.step > 8] = 1 - np.clip(y2[bank.step > 8], 0, 1)
    other = ModelBank(bank.x, y2, bank.step, bank.cache / "other", n_jobs=1)
    assert np.allclose(other.scores(0, 1, 8, r), p)


def test_label_delay_limits_training_window(bank):
    cfg = small_cfg()
    fill_bank(bank, cfg, 12, log=lambda m: None)
    rp = Replay(bank, cfg, 0, {})
    calib = rp.calibrate()
    for d in cfg.delays:
        run = rp.run_policy("every", d, 0, calib, 1)
        for row in run["steps"]:
            assert row["live"][1] <= max(cfg.train_end, row["step"] - d)
            assert row["live"][1] < row["step"]
    frozen = rp.run_policy("frozen", 1, 0, calib)
    assert all(r["live"] == [1, 8] for r in frozen["steps"])
    slide = rp.run_policy("every", 1, 3, calib, 1)
    assert slide["steps"][-1]["live"] == [9, 11]


def test_detector_policy_only_retrains_when_it_fires(bank):
    cfg = small_cfg()
    rp = Replay(bank, cfg, 0, {})
    calib = rp.calibrate()
    # an impossible threshold never fires, so the policy equals the frozen model
    calib["feature_psi"]["threshold"] = np.inf
    run = rp.run_policy("detector", 1, 0, calib, "feature_psi")
    assert not any(r["retrain"] for r in run["steps"])
    calib["feature_psi"]["threshold"] = -np.inf
    run = rp.run_policy("detector", 1, 0, calib, "feature_psi")
    assert run["steps"][1]["retrain"] and run["steps"][1]["live"] == [1, 9]


def test_recalibrated_threshold_uses_only_known_labels(bank):
    cfg = small_cfg()
    rp = Replay(bank, cfg, 0, {})
    assert rp.recal_threshold_frozen(9, 1) == 0.5  # only in-sample steps known yet
    y_before = bank.y01.copy()
    t = rp.recal_threshold_frozen(11, 2)  # may use step 9 only
    bank.y01[bank.step >= 10] = 1 - bank.y01[bank.step >= 10]
    assert rp.recal_threshold_frozen(11, 2) == t
    bank.y01[:] = y_before


def test_run_replay_end_to_end(bank):
    cfg = small_cfg()
    res = run_replay(bank, cfg, log=lambda m: None)
    specs = policy_specs(cfg)
    tot = res["totals"]["delay1"]["post_shutdown"]
    assert set(specs) <= set(tot)
    fz = tot["frozen"]["f1"]
    assert fz["diff_vs_frozen"] == 0 and fz["diff_ci95"] == [0.0, 0.0]
    assert fz["recovered_share"] == 0 or np.isnan(fz["recovered_share"])
    for name, b in tot.items():
        if not name.startswith("_"):
            lo, hi = b["f1"]["ci95"]
            assert 0 <= lo <= hi <= 1
    mon = res["seeds"]["0"]["monitoring"]
    assert {"feature_psi", "domain_auc", "perf_f1_delay1", "perf_f1_delay2"} <= set(mon)
    for m in mon.values():
        assert 0 <= m["false_alarms_before_shutdown"] <= m["pre_shutdown_steps"]
    # performance drift cannot fire before labels of a post-shutdown step arrive
    for d in cfg.delays:
        m = mon[f"perf_f1_delay{d}"]
        if m["steps_to_detect"] is not None:
            assert m["steps_to_detect"] >= d


def test_bootstrap_handles_zero_loss():
    from graphfraud.replay import bootstrap_policies

    y = np.array([1, 0, 0, 1])
    p = np.array([0.9, 0.1, 0.2, 0.8], dtype=np.float32)
    arm = [{s: (y, p, 0.5) for s in (1, 2, 3, 4)}]
    out = bootstrap_policies({"frozen": arm, "other": arm}, [3, 4], [1, 2], small_cfg(n_boot=20))
    # identical performance before and after: nothing was lost, so the share is undefined
    assert np.isnan(out["other"]["f1"]["recovered_share"])
    assert out["other"]["f1"]["diff_vs_frozen"] == 0


def test_report_and_cli(tmp_path):
    from graphfraud.cli import main
    from graphfraud.replay import report_markdown

    raw = write_synthetic_elliptic(tmp_path / "raw", n_steps=12, shift_step=11, seed=4)
    g = load_elliptic(raw, n_local=6)
    bank = ModelBank(g.x, g.y, g.step, tmp_path / "cache", n_jobs=1)
    res = run_replay(bank, small_cfg(seeds=(0,), delays=(1,)), log=lambda m: None)
    md = report_markdown(res)
    assert "frozen" in md and "label delay 1" in md
    with pytest.raises(SystemExit):
        main(["replay", "--help"])
