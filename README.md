# graph-fraud-drift

[![CI](https://github.com/rkesseku/graph-fraud-drift/actions/workflows/ci.yml/badge.svg)](https://github.com/rkesseku/graph-fraud-drift/actions/workflows/ci.yml)

**A fraud model that works today can quietly stop working when criminals change tactics, and the labels that would reveal it arrive weeks late.**
On the public Elliptic Bitcoin graph, the best model was catching most illicit transactions until a dark-market shutdown at time step 43. Over the next seven steps it caught 3 of 169. This repo measures how quickly that failure can be detected and how much of the loss retraining wins back when investigation labels arrive one to three steps (two to six weeks) late.

Two-page brief: [docs/brief/brief.pdf](docs/brief/brief.pdf). Full technical report: [docs/brief/technical_report.pdf](docs/brief/technical_report.pdf).

## Headline

**With labels arriving two steps (about four weeks) late, retraining after every step and re-choosing the alert threshold each time caught 87 of the 169 illicit transactions after the shutdown, against 3 for the frozen model.** It raised 73 false alerts where the frozen model raised 34, and expected cost per transaction (a miss costs 10 times a false alert) fell by 47%. That wins back 57% of the F1 the frozen model lost (95% interval 22% to 81%). It is still well short of the pre-shutdown level: F1 0.530 after the shutdown against 0.911 before it.

Neither half of that fix works alone. Re-choosing the threshold on the frozen model won back nothing, and retraining at the fixed 0.5 threshold won back only 11%, even though the retrained models ranked the new illicit transactions much better (AUPRC 0.430 against 0.043). The label delay decides how much can be won back. The same policy recovered 71% of the lost F1 with a one-step delay and 45% with a three-step delay.

Detecting the break without labels did not work. Feature drift (PSI) crossed its threshold once, three steps after the shutdown. Score drift and alert-rate shift never fired, because the frozen model did not score the new illicit transactions differently. It simply missed them. A domain classifier separated every step from the training window with an AUC of about 1.000, before and after the shutdown, so it carried no signal. The useful alarm was delayed F1 on the newest labels. With a two-step delay it fired two steps after the shutdown, but it also fired on 2 or 3 of the 8 steps before the shutdown.

## Compared with the published bar

Weber et al. (2019), who released the data set, used the same split (train on steps 1–34, test on 35–49). Their best illicit F1 was 0.788 for a random forest on all features, against 0.705 for Skip-GCN and 0.720 for EvolveGCN (Pareja et al., 2020). XGBoost on the same 165 features reaches 0.817 here. They also reported that even a random forest retrained after every test step, with labels available immediately, could not reliably catch the new illicit transactions after the shutdown. The replay agrees for retraining at a fixed threshold. With a one-step label delay, XGBoost retrained every step reached post-shutdown F1 0.448 at the 0.5 threshold. Re-choosing the threshold on recent out-of-time scores, a step their paper does not describe, lifted that to 0.657.

## Drift replay

`graphfraud replay` walks through test steps 35–49 one at a time (`replay.py`, `drift.py`). The deployed model at step 35 is the headline XGBoost recipe on the 165 features, trained on labelled steps 1–34. Before step *t* is scored, a policy may retrain on labels for steps up to *t* − *d*, where *d* is the label delay. The main setting is *d* = 2, chosen before any results were seen, and *d* = 1 and 3 are reported too. Every retrained model reuses the deployed recipe (hyperparameters, seed and the tree count picked once on validation steps 30–34), so a model is fully defined by its training window. All 55 training windows for each of the 3 seeds (165 models) were fitted once into a cached bank.

| Piece | What it does |
|---|---|
| Unlabelled detectors | Mean PSI over the 165 features and a cross-validated domain-classifier AUC, each comparing step *t* with the live model's training window. Score PSI and alert-rate shift (absolute log ratio of the share of transactions scored at 0.5 or above) on the live model's scores. All can be computed on step *t* before alerts go out. |
| Labelled detector | F1 at 0.5 of the live model on the newest labelled step it was not trained on (step *t* − *d*). |
| Firing thresholds | Set from one-step-ahead values on steps 25–34, each step compared with a model or window ending one step earlier. The threshold is the maximum of the calibration values (the minimum for F1). The test steps never set a threshold. |
| Policies | Frozen. Threshold recalibration only (frozen model, cost-optimal threshold on its newest 5 out-of-sample labelled steps). Retrain every 1, 3 or 5 steps. Retrain when a detector fires. Retrain every step and re-choose the threshold on one-step-ahead scores of the newest 5 labelled steps. Retraining uses an expanding window from step 1 or a sliding window of the last 10 or 5 labelled steps. |
| Metrics | Illicit F1, AUPRC and cost per labelled transaction (miss = 10, false alert = 1), pooled over steps 43–49. 95% intervals come from 2,000 paired bootstrap draws that resample post-shutdown steps, pre-shutdown steps and the three seeds. "Share won back" is (policy − frozen) / (frozen before the shutdown − frozen after it). |

Post-shutdown results (steps 43–49, 169 illicit and 6,518 licit labelled transactions), label delay 2 steps, means over 3 seeds. Full tables for every policy and delay are in `docs/results/replay.md`, and every number is in `docs/results/replay.json`.

| Policy | Caught / missed / false alerts | F1 [95% CI] | F1 share won back | AUPRC | Cost per tx | Cost vs frozen |
|---|---|---|---|---|---|---|
| Frozen (trained on 1–34) | 3.0 / 166.0 / 34.0 | 0.029 [0.008, 0.058] | 0% | 0.043 | 0.2533 | |
| Frozen, threshold recalibrated | 4.0 / 165.0 / 76.7 | 0.032 [0.008, 0.057] | 0.3% [−1.3%, 1.8%] | 0.043 | 0.2582 | +1.9% |
| Retrain every 5 steps | 6.0 / 163.0 / 8.3 | 0.065 [0.025, 0.121] | 4.1% | 0.217 | 0.2450 | −3.3% |
| Retrain every 3 steps | 6.7 / 162.3 / 9.0 | 0.072 [0.020, 0.157] | 4.9% | 0.245 | 0.2441 | −3.6% |
| Retrain every step, threshold 0.5 | 11.7 / 157.3 / 7.0 | 0.124 [0.031, 0.201] | 10.8% [1.9%, 17.9%] | 0.430 | 0.2363 | −6.7% |
| Retrain every step, last 10 steps only | 11.7 / 157.3 / 11.0 | 0.122 [0.028, 0.244] | 10.5% | 0.346 | 0.2369 | −6.5% |
| Retrain every step, last 5 steps only | 11.7 / 157.3 / 6.3 | 0.125 [0.030, 0.203] | 10.8% | 0.378 | 0.2362 | −6.7% |
| Retrain when feature PSI fires | 5.7 / 163.3 / 23.7 | 0.057 [0.019, 0.134] | 3.2% | 0.153 | 0.2478 | −2.2% |
| Retrain when delayed F1 drops | 11.0 / 158.0 / 9.0 | 0.116 [0.039, 0.184] | 9.9% | 0.322 | 0.2376 | −6.2% |
| **Retrain every step + re-choose threshold** | **87.3 / 81.7 / 73.0** | **0.530 [0.225, 0.743]** | **56.8% [21.5%, 81.0%]** | 0.430 | **0.1330** | **−47.5%** |

Before the shutdown (steps 35–42), the frozen model had F1 0.911, AUPRC 0.921 and cost 0.1317. Retraining on score drift or alert rate never triggered, so those policies equal the frozen model. Over the whole test period (35–49), the best policy did not cost accuracy before the shutdown. Its F1 was 0.824 against 0.817 for the frozen model, and its cost was 0.1268 against 0.1805.

How much the label delay matters (retrain every step, post-shutdown steps 43–49):

| Label delay | Threshold 0.5: F1 (share won back) | Re-chosen threshold: F1 (share won back) | Re-chosen threshold: caught / false alerts | Cost vs frozen |
|---|---|---|---|---|
| 1 step | 0.448 (47.5%) | 0.657 (71.2%) | 126.7 / 89.7 | −69.7% |
| 2 steps | 0.124 (10.8%) | 0.530 (56.8%) | 87.3 / 73.0 | −47.5% |
| 3 steps | 0.076 (5.3%) | 0.429 (45.3%) | 68.7 / 83.7 | −35.8% |

Detectors on the frozen model (thresholds from steps 25–34, test steps 35–49):

| Detector | False alarms, steps 35–42 | First alarm after the shutdown at step 43 |
|---|---|---|
| Feature PSI | 0 of 8 | step 46 (3 steps late) |
| Domain-classifier AUC | saturated: AUC ≈ 1.000 on every step | none |
| Score PSI | 0 of 8 | none |
| Alert-rate shift | 0 of 8 | none |
| Delayed F1, delay 1 / 2 / 3 | 2–3 of 8 | step 44 / 45 / 46 |

![Detector statistics on the frozen model](docs/brief/figures/drift_detectors.png)
![Post-shutdown F1 by policy and label delay](docs/brief/figures/recovery.png)
![Per-step F1 by policy, label delay 2](docs/brief/figures/replay_per_step.png)

### The hard truth

The post-shutdown illicit class is small and new. Steps 43–49 hold only 169 illicit transactions, and steps 45 and 46 hold 5 and 2. Most of the recovery comes late. At delay 2 the best policy's per-step F1 climbs from 0.06 at step 43 to 0.89 at step 49, once a few post-shutdown labels are in the training window. The intervals are wide (F1 0.225 to 0.743) because seven steps of very different sizes carry the estimate. No policy got back to the pre-shutdown level, and the share won back falls quickly as labels get slower. The re-chosen threshold also raises more false alerts (73 against 34 for the frozen model) to catch 29 times as many illicit transactions. Under the assumed 10:1 cost ratio that trade pays, but an operations team would need the analyst capacity for it.

## Technical details

The rest of this README covers the static model comparison that the replay builds on.

### Why this exists

Fraud and anti-money-laundering models are usually reported with a random train/test split and a single F1 score. Both hide the two things that matter in production:

1. **Time.** Models are trained on the past and scored on the future, and criminal behaviour changes. A random split leaks future patterns into training.
2. **Decisions.** An alert threshold is a business choice: a missed illicit transaction costs far more than a false alert an analyst has to clear. F1 at 0.5 does not reflect that choice.

The project is also a direct test of a popular claim: that graph neural networks (GNNs) are the natural model for transaction graphs. Here they are compared like-for-like against XGBoost, which is run both with and without hand-built graph features.

### Data

[Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (Weber et al., 2019): 203,769 Bitcoin transactions, 234,355 directed payment flows and 49 time steps about two weeks apart. Each transaction has 93 local features and 72 features aggregated over its one-hop neighbourhood, and the meaning of each feature is anonymised. Of the transactions, 46,564 are labelled (4,545 illicit and 42,019 licit, an illicit share of 9.8%). The remaining 157,205 have no label but still take part in the graph. Edges connect only transactions within the same time step.

The data is not redistributed here. Download the three CSV files (`elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`) from Kaggle or the PyTorch Geometric mirror into `data/raw/`.

### Method

| Step | What happens |
|---|---|
| Split | Fit on steps 1–29, validate on 30–34, test on 35–49 (16,670 labelled test transactions, 1,083 illicit). After model selection, every model is **refit on 1–34** with the chosen tree or epoch count. The time step itself is never a feature. |
| XGBoost ×3 | Local features only (93); local + aggregated (165); 165 + engineered graph features. Early stopping on validation AUPRC. |
| Graph features | Label-free, so no target leakage: log in/out/total degree, PageRank, mean neighbour degree, and one- and two-hop neighbourhood means of the local features (`graph_features.py`). |
| GNNs | GraphSAGE (mean aggregator) and GAT (4 heads), two layers, written in plain PyTorch (`gnn.py`, no torch_geometric needed), trained full-batch on the whole graph with a class-weighted loss; unlabelled nodes pass messages but never enter the loss. Epochs chosen by early stopping on validation AUPRC. |
| Seeds | 3 seeds per model; tables report mean ± standard deviation. |
| Thresholds | F1 at the conventional 0.5, plus a **cost-optimal threshold** chosen on validation steps 30–34 only, assuming a missed illicit transaction costs 10× a false alert. The threshold is chosen on **rolling-origin** scores from the deployed model's recipe: each validation step is scored by a model refit with the same tree count and seed on all earlier steps, so the threshold lives on the refit model's score scale. The original procedure (threshold from the 1–29 model applied to the refit model) is reported alongside. |
| Uncertainty | 95% intervals from 2000 bootstrap resamples of the 15 test *time steps* (a time step is the natural unit of dependence), pooled over seeds. |
| Drift | Per-step F1 across the test period, and F1 before vs. after the dark-market shutdown at step 43. |

### Results

XGBoost numbers come from `graphfraud run-all --models xgb_local xgb_all xgb_all_graph --n-jobs 2` on the full dataset (2026-11-19, with the threshold fix below). The GNN numbers come from the previous full run and were **not re-run** (the GAT alone took most of the earlier 115-minute run). Everything is in `docs/results/metrics.json` (each entry records its provenance, and the log is in `docs/results/run_log.txt`). Illicit is the positive class.

| Model | F1 at 0.5 | Precision | Recall | AUPRC | F1 steps 35–42 | F1 steps 43–49 |
|---|---|---|---|---|---|---|
| XGBoost, local features (93) | 0.775 ± 0.004 | 0.860 | 0.706 | 0.787 ± 0.001 | 0.876 | 0.029 |
| XGBoost, local + aggregated (165) | 0.817 ± 0.002 | 0.931 | 0.728 | 0.800 ± 0.001 | 0.911 | 0.029 |
| XGBoost, 165 + engineered graph features | 0.810 ± 0.017 | 0.932 | 0.716 | 0.803 ± 0.014 | 0.904 | 0.023 |
| GraphSAGE (165 features), previous run | 0.687 ± 0.016 | 0.856 | 0.575 | 0.671 ± 0.010 | 0.769 | 0.017 |
| GAT (165 features), previous run | 0.533 ± 0.015 | 0.509 | 0.563 | 0.539 ± 0.022 | 0.602 | 0.029 |

Difference in F1 from XGBoost with local + aggregated features, with 95% time-step bootstrap intervals. The GNN rows are compared with the previous run's XGBoost (165), which had F1 0.816:

| Model | ΔF1 vs. XGBoost (165) | 95% interval |
|---|---|---|
| XGBoost, local features (93) | -0.041 | [-0.055, -0.030] |
| XGBoost, 165 + engineered graph features | -0.007 | [-0.017, 0.001] |
| GraphSAGE (165 features), previous run | -0.130 | [-0.187, -0.083] |
| GAT (165 features), previous run | -0.285 | [-0.389, -0.189] |

Cost-sensitive alerting (cost per test transaction with missed illicit = 10 and false alert = 1, as a mean over 3 seeds). Both thresholds are chosen on validation steps 30–34 only. *Original*: chosen on the 1–29 model's scores but applied to the model refit on 1–34 (a score-scale mismatch). *Rolling-origin*: chosen on one-step-ahead scores of models refit with the deployed recipe, so it matches the evaluated model. Recall and precision are measured at the corresponding threshold.

| Model | Cost at 0.5 | Original: cost | recall | precision | Rolling-origin: cost | recall | precision |
|---|---|---|---|---|---|---|---|
| XGBoost, local features (93) | 0.1986 | 0.2148 | 0.766 | 0.444 | 0.2101 | 0.765 | 0.465 |
| XGBoost, local + aggregated (165) | 0.1805 | 0.1966 | 0.755 | 0.569 | 0.1878 | 0.748 | 0.675 |
| XGBoost, 165 + engineered graph features | 0.1878 | 0.1962 | 0.753 | 0.585 | 0.1864 | 0.739 | 0.751 |
| GraphSAGE (165 features), previous run | 0.2826 | 0.2422 | 0.649 | 0.756 | not run | | |
| GAT (165 features), previous run | 0.3199 | 0.3108 | 0.588 | 0.470 | not run | | |

A third variant keeps the 1–29 model itself as the deployed model with its own (self-consistent) threshold. For XGBoost (165) it costs 0.1887 at 0.5 and 0.2165 at its threshold. That is worse than refitting, and its own validation threshold still does not transfer.

![F1 by model](docs/results/f1_comparison.png)
![Per-step F1](docs/results/per_step_f1.png)

#### What the numbers say

1. **Gradient boosting wins clearly.** XGBoost on the 165 provided features is the best model by F1 (0.817, AUPRC 0.800). GraphSAGE scores 0.130 F1 lower (interval excludes zero) and GAT 0.285 lower. In this setup, message passing over the transaction graph does not beat a tree model that already sees the dataset's one-hop aggregate features.
2. **Neighbourhood information still matters, in tabular form.** Adding the 72 aggregated (one-hop) features to the 93 local ones raises XGBoost F1 by 0.041 (interval [0.030, 0.055]). Graph structure is useful, but the gain comes from summarising it as features rather than from a GNN.
3. **More engineered graph features did not help.** Adding degree, PageRank and two-hop means changed F1 by -0.007 (interval [-0.017, 0.001], which includes zero) and AUPRC by +0.003, so 191 extra columns bought no measurable gain. Their effect is also unstable: one seed early-stopped at 53 trees (F1 0.791) while the other two used 365-376 trees (F1 0.819-0.820). In an earlier 8-thread run, all three seeds stopped at 45-127 trees and the loss was a significant 0.021, so that earlier, stronger "it hurts" reading did not survive a re-run.
4. **Every model collapses after the dark-market shutdown.** F1 on test steps 35-42 is 0.60-0.91 depending on the model, but on steps 43-49 it is 0.02-0.03 for all five. None of them catches the new illicit behaviour. That is a problem for monitoring and retraining rather than for modelling, and a random train/test split would never reveal it. The drift replay above measures how much of it monitoring and retraining win back.
5. **A cost threshold chosen on the past still does not pay off on the future, but the original setup overstated the loss.** The original procedure picked the threshold on the 1–29 model and applied it to the refit model. For XGBoost (165) that raised test cost from 0.1805 (at 0.5) to 0.1966. Choosing the threshold on the deployed recipe's own out-of-time scores (rolling origin) cut that excess by more than half, to 0.1878, with similar recall (0.748) and much higher precision (0.675 vs. 0.569). It was cheaper than the original threshold in 8 of 9 XGBoost model-seed runs. But it beat the 0.5 threshold in only 2 of 9 runs (both for the graph-feature model, mean 0.1864 vs. 0.1878) and never for XGBoost (165). Even with the score scale fixed, the expected cost saving from a 10:1 threshold is still not realised, because the post-shutdown steps break the conditions it was tuned on. For GraphSAGE (previous run, original procedure) the threshold did lower cost (from 0.283 to 0.242). Alert thresholds need to be recalibrated on recent data, and tuning them on a model other than the deployed one adds avoidable error.

#### Does tuning help?

No. The fixed XGBoost recipe remains the headline result. `graphfraud tune` runs an Optuna (Akiba et al., 2019) TPE search with sampler seed 0 and 100 trials per feature set, with no pruning (`tuning.py`). Each trial trains on steps 1–29, early-stops on steps 30–34 and is scored by validation AUPRC. Test steps are never read during the search, and a unit test checks this. The search covers max_depth, learning_rate, min_child_weight, subsample, colsample_bytree, reg_lambda, gamma and scale_pos_weight. Trial 0 is the fixed recipe, so the tuned recipe is at least as good as the default on validation.

The tuned recipe then went through the standard protocol: 3 seeds, refit on steps 1–34 with the early-stopped tree count, and the same thresholds. Test steps 35–49 were scored once. The search ran with **12 threads**. Because XGBoost results depend on the thread count, both recipes were evaluated at 12 threads and at the 2 threads used for the headline numbers. At 2 threads the default reproduces the published numbers exactly.

Total compute was about 57 minutes, of which the search took 26 minutes (about 5 s per trial). The wall-clock time was longer because the process was paused. Full output is in `docs/results/tuning.json` and `tuning.md`.

| Feature set | Recipe | Threads | Trees (3 seeds) | F1 at 0.5 | AUPRC | Cost at 0.5 | Cost, rolling-origin | Cost, original threshold |
|---|---|---|---|---|---|---|---|---|
| 165 | default (headline) | 2 | 452, 780, 565 | **0.817 ± 0.002** | 0.800 | **0.1805** | 0.1878 | 0.1966 |
| 165 | default | 12 | 50, 5, 52 | 0.526 ± 0.455 | 0.777 | 0.3444 | 0.2029 | 0.2213 |
| 165 | tuned | 12 | 203, 161, 285 | 0.813 ± 0.001 | **0.804** | 0.1827 | **0.1855** | **0.1840** |
| 165 | tuned | 2 | 255, 198, 223 | 0.809 ± 0.004 | 0.802 | 0.1833 | 0.1885 | 0.1868 |
| 165 + graph | default (headline) | 2 | 365, 53, 376 | **0.810 ± 0.017** | 0.803 | 0.1878 | **0.1864** | 0.1962 |
| 165 + graph | default | 12 | 163, 249, 105 | 0.808 ± 0.009 | **0.810** | **0.1852** | 0.1874 | 0.1952 |
| 165 + graph | tuned | 12 | 84, 26, 16 | 0.799 ± 0.012 | 0.798 | 0.1858 | 0.1955 | 0.1989 |
| 165 + graph | tuned | 2 | 20, 41, 27 | 0.797 ± 0.012 | 0.798 | 0.1873 | 0.2002 | **0.1909** |
| local (93) | default (headline) | 2 | 374, 280, 185 | **0.775 ± 0.004** | 0.787 | 0.1986 | 0.2101 | 0.2148 |
| local (93) | default | 12 | 298, 217, 104 | 0.774 ± 0.007 | 0.785 | 0.2017 | 0.2018 | 0.2110 |
| local (93) | tuned | 12 | 180, 291, 230 | 0.740 ± 0.011 | 0.789 | 0.1893 | **0.2002** | **0.2016** |
| local (93) | tuned | 2 | 237, 198, 281 | 0.738 ± 0.006 | **0.790** | **0.1890** | 0.2009 | 0.2037 |

Bold marks the best value within each feature set: highest for F1 and AUPRC, lowest for cost. Means are over 3 seeds.

Tuned (12 threads) minus the headline default (2 threads), with 95% paired time-step bootstrap intervals (negative cost is better):

| Feature set | F1 at 0.5 | AUPRC | Cost at 0.5 | Cost, rolling-origin | Cost, original threshold |
|---|---|---|---|---|---|
| 165 | -0.004 [-0.009, 0.002] | +0.004 [-0.001, 0.010] | +0.0023 [0.0001, 0.0051] | -0.0023 [-0.0072, 0.0024] | -0.0127 [-0.0199, -0.0053] |
| 165 + graph | -0.011 [-0.020, -0.003] | -0.005 [-0.011, -0.003] | -0.0020 [-0.0054, 0.0014] | +0.0091 [0.0045, 0.0143] | +0.0027 [-0.0018, 0.0071] |
| local (93) | -0.035 [-0.056, -0.019] | +0.002 [0.001, 0.005] | -0.0093 [-0.0194, 0.0006] | -0.0099 [-0.0168, -0.0034] | -0.0132 [-0.0195, -0.0070] |

1. **Validation gains did not transfer to test.** For the 165-feature model the search raised validation AUPRC from 0.931 to 0.993 (best trial 93: max_depth 10, learning_rate 0.043, min_child_weight 3.36, subsample 0.67, colsample_bytree 0.30, reg_lambda 0.88, gamma 1.05, scale_pos_weight 1.26). On the test steps it matched the headline default rather than beating it (F1 -0.004, with an interval that includes zero). Cost at 0.5 was slightly worse (+0.0023, with an interval just above zero). For 165 + graph features the tuned recipe was worse on F1, AUPRC and rolling-origin cost. Five validation steps are a small target for 100 trials, and the test period drifts.
2. **What tuning did buy is stability.** At 12 threads the default recipe early-stopped after 5 trees on seed 1. With 5 trees at learning rate 0.05, no score reaches 0.5, so F1 at 0.5 was 0.000. The tuned recipe gave F1 0.812–0.814 at 12 threads and 0.805–0.813 at 2 threads. It also made the original (stage-1) threshold transfer better (cost 0.1840 vs. 0.1966, with an interval that excludes zero).
3. **For local features, tuning moved the operating point rather than the ranking.** The search chose scale_pos_weight 4.6. That raised recall at 0.5 (0.733 vs. 0.706) at the expense of precision (0.748 vs. 0.860). F1 fell by 0.035 while cost fell by about 0.01 at the rolling-origin and original thresholds, and AUPRC barely moved (+0.002).

### Limitations

- One dataset, anonymised features, and labels only for about 23% of transactions. The illicit labels come from heuristics described in the Elliptic paper rather than from a full audit.
- The GNNs use one reasonable configuration (two layers, hidden size 64 for GraphSAGE, 4×16 for GAT) without a hyperparameter search. A tuned or temporal GNN might narrow the gap. XGBoost was tuned with Optuna on validation steps 30–34, but the tuned recipe did not beat the fixed one on the test steps (see above). With only five validation steps and a drifting test period, the search can overfit the validation block.
- The cost ratio of 10:1 is an assumption chosen to show the method. Real ratios depend on the institution.
- The rolling-origin threshold is computed on validation steps whose tree count was also selected on those steps, so it is mildly optimistic. It never touches the test period.
- XGBoost results depend on the number of threads (`hist` reduces histograms in a thread-dependent order, which changes the early-stopped tree count). The headline XGBoost numbers come from a 2-thread run, while an earlier 8-thread run gave F1 0.816 for the 165-feature model. At 12 threads the default recipe early-stopped after 5 trees on one seed (F1 0.000 at 0.5). The tuned recipe was stable at both 2 and 12 threads.
- The replay's post-shutdown estimates rest on 7 time steps and 169 illicit transactions, so its intervals are wide. The label delay is simulated as a fixed number of steps. Real investigation labels arrive at uneven times, and many are never resolved.
- Detector thresholds are the most extreme one-step-ahead value on steps 25–34, a simple rule with no tuning. The sliding-window policies reuse thresholds calibrated on the expanding window. The domain classifier saturates on this data because every Elliptic time step is easy to tell apart from the others, with or without a regime change.
- The re-chosen threshold for retrained models comes from one-step-ahead scores of models trained on all labels before each recent step, a close stand-in for the live model's score scale rather than the live model itself.
- The bootstrap treats time steps as exchangeable, which understates uncertainty if drift is systematic. With 15 test steps the intervals are wide.

## How to run

```bash
pip install -e ".[dev]"          # CPU-only PyTorch is enough
graphfraud describe --raw-dir data/raw
graphfraud run-all --raw-dir data/raw --out-dir docs/results   # writes metrics.json and figures
graphfraud tune --models xgb_all xgb_all_graph xgb_local --n-trials 100 --n-jobs 12 --extra-n-jobs 2
                                                                  # writes tuning.json and tuning.md
Rscript docs/brief/make_figures.R                                 # figures for the brief (R, ggplot2)
graphfraud replay-bank --shard 0 --n-shards 2                     # model bank for the replay; run the two
graphfraud replay-bank --shard 1 --n-shards 2                     #   shards in parallel terminals
graphfraud replay                                                 # writes replay.json, replay.md, replay_log.txt
pytest && ruff check src tests                                    # synthetic-graph tests, no download needed
```

The earlier full run took about 115 minutes on a shared 14-core laptop CPU, most of it spent on the GAT. The rolling-origin threshold refits the final recipe once per validation step (5 extra fits per model and seed), and `--no-rolling-threshold` skips this step. `--n-jobs` caps the number of threads. The XGBoost-only re-run with 2 threads took about 70 minutes. The Optuna run (`graphfraud tune`, three feature sets, 100 trials each, 12 threads, plus both recipes re-run at 2 threads) needed about 57 minutes of compute. The replay bank (165 XGBoost fits, two 2-thread shards in parallel) took about 85 minutes on the shared machine, and `graphfraud replay` then took about 20 minutes, most of it the bootstrap.

## Repository layout

```
src/graphfraud/
  data.py            Elliptic CSV loader
  split.py           temporal split (fit / val / train / test, pre/post shutdown)
  graph_features.py  label-free degree, PageRank, multi-hop means
  boosting.py        XGBoost with validation early stopping and refit
  tuning.py          Optuna search on validation, tuned vs default on test
  gnn.py             GraphSAGE and GAT in plain PyTorch
  metrics.py         illicit metrics, cost-optimal threshold, time-step bootstrap
  drift.py           PSI, domain classifier, score and alert-rate drift
  replay.py          model bank, step-by-step replay, retraining policies, bootstrap
  pipeline.py        end-to-end experiment
  plots.py, cli.py, testing.py (synthetic Elliptic-format data)
docs/results/        metrics.json, tuning.json/.md, replay.json/.md, figures, run logs
docs/brief/          2-page brief (brief.pdf) and full technical report (technical_report.pdf)
```

## References

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework.* Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, 2623–2631.

Pareja, A., Domeniconi, G., Chen, J., Ma, T., Suzumura, T., Kanezashi, H., Kaler, T., Schardl, T. B., & Leiserson, C. E. (2020). *EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs.* Proceedings of the AAAI Conference on Artificial Intelligence, 34(4), 5363–5370.

Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.* KDD Workshop on Anomaly Detection in Finance. arXiv:1908.02591.

## License

MIT (see [LICENSE](LICENSE)). The Elliptic data is subject to its own terms.
