"""Build the brief's figures: an architecture diagram plus copies of the result figures.

Run from the repo root after ``graphfraud run-all``:  python docs/brief/make_figures.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
FIG = HERE / "figures"
DPI = 300
# serif text so figure labels sit well next to the Libertinus body text of the brief
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})


def box(ax, x, y, w, h, text, color):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                       fc=color, ec="#1f4e9e", lw=1.2)
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.6)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.1})


def architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 2.95))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    light, mid, warm = "#eef3fb", "#dbe7f7", "#fdebe3"
    data_txt = "Elliptic CSVs\n203k transactions\n234k payment edges\n49 time steps"
    box(ax, 0.1, 1.6, 1.8, 1.1, data_txt, light)
    feat_txt = "Label-free graph features\ndegree, PageRank,\n1- and 2-hop means"
    box(ax, 2.4, 2.75, 2.2, 1.0, feat_txt, mid)
    box(ax, 2.4, 0.45, 2.2, 1.0, "Temporal split\nfit 1-29 | val 30-34\ntest 35-49", mid)
    box(ax, 5.1, 2.75, 2.1, 1.0, "XGBoost x3\nlocal / +aggregated /\n+graph features", light)
    box(ax, 5.1, 1.55, 2.1, 0.95, "GraphSAGE, GAT\n(plain PyTorch,\nfull-batch)", warm)
    # the split and the validation block apply to all five models, so their arrows end on a
    # dashed frame around both model boxes; only XGBoost uses the engineered graph features
    ax.add_patch(FancyBboxPatch((4.95, 1.42), 2.4, 2.46, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="none", ec="#777777", lw=0.9, ls="--"))
    ax.text(6.15, 3.95, "all five models", ha="center", fontsize=8, color="#555555")
    box(ax, 5.1, 0.1, 2.1, 0.9, "Validation block\nearly stopping +\ncost threshold", mid)
    box(ax, 7.7, 1.6, 2.2, 1.3, "Test 35-49\nF1, AUPRC, cost,\nper-step drift,\nstep bootstrap CIs",
        light)
    arrow(ax, 1.9, 2.35, 2.4, 3.2)
    arrow(ax, 1.9, 1.9, 2.4, 1.0)
    arrow(ax, 4.6, 3.25, 5.1, 3.25)
    arrow(ax, 4.6, 1.15, 4.95, 1.8)
    arrow(ax, 4.6, 0.8, 5.1, 0.55)
    arrow(ax, 6.15, 1.0, 6.15, 1.42)
    arrow(ax, 7.2, 3.25, 7.7, 2.6)
    arrow(ax, 7.2, 2.0, 7.7, 2.2)
    note = "Refit on steps 1-34 with the\nselected trees / epochs, then\nscore the test steps"
    ax.text(8.8, 1.45, note, ha="center", va="top", fontsize=8, color="#555555")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


COLORS = {
    "xgb_local": "#9aa5b1",
    "xgb_all": "#1f4e9e",
    "xgb_all_graph": "#2a9d8f",
    "sage": "#e76f51",
    "gat": "#c9184a",
}
LABELS = {
    "xgb_local": "XGBoost, local (93)",
    "xgb_all": "XGBoost, local + aggregated (165)",
    "xgb_all_graph": "XGBoost, 165 + graph features",
    "sage": "GraphSAGE (165)†",
    "gat": "GAT (165)†",
}


def f1_comparison(path: Path, models: dict) -> None:
    """Brief version of the F1 bar chart, sized so its text stays readable in print."""
    names = [n for n in LABELS if n in models]
    fig, ax = plt.subplots(figsize=(5.2, 2.2))
    ys = list(range(len(names)))[::-1]
    for yi, n in zip(ys, names, strict=True):
        mean = models[n]["summary"]["f1"]["mean"]
        lo, hi = models[n]["bootstrap"]["f1_ci95"]
        ax.barh(yi, mean, color=COLORS[n], height=0.62)
        ax.errorbar(mean, yi, xerr=[[mean - lo], [hi - mean]], fmt="none", ecolor="black",
                    elinewidth=1.1, capsize=2.5)
        ax.text(hi + 0.015, yi, f"{mean:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(ys, [LABELS[n] for n in names], fontsize=8.5)
    ax.set_xlim(0, 1.05)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("Illicit F1 at threshold 0.5, test steps 35-49", fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def per_step(path: Path, result: dict) -> None:
    """Brief version of the per-step F1 chart with larger text."""
    models = result["models"]
    dark = result["protocol"]["dark_market_step"]
    counts = {int(k): v["illicit"] for k, v in result["label_counts_by_step"].items()}
    first = next(iter(models.values()))
    steps = sorted(int(k) for k in first["summary"]["per_step_f1_mean"])
    fig, ax = plt.subplots(figsize=(5.9, 2.65))
    ax2 = ax.twinx()
    ax2.bar(steps, [counts[t] for t in steps], color="#dcdcdc", width=0.7, zorder=0)
    ax2.set_ylabel("Illicit transactions (bars)", color="#666666", fontsize=8.5)
    ax2.tick_params(labelsize=8, colors="#666666")
    ax2.spines[["top"]].set_visible(False)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    for n in LABELS:
        if n not in models:
            continue
        f1 = {int(k): v for k, v in models[n]["summary"]["per_step_f1_mean"].items()}
        ax.plot(steps, [f1[t] for t in steps], marker="o", ms=3, lw=1.5, color=COLORS[n],
                label=LABELS[n])
    ax.axvline(dark - 0.5, color="black", ls="--", lw=1)
    ax.text(dark - 0.3, 1.03, "dark-market shutdown", fontsize=8, va="bottom")
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Test time step", fontsize=8.5)
    ax.set_ylabel("Illicit F1 (threshold 0.5)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.9), frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    architecture(FIG / "architecture.png")
    result = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    f1_comparison(FIG / "f1_comparison.png", result["models"])
    per_step(FIG / "per_step_f1.png", result)
    for name in ("pr_curves.png",):
        shutil.copy(RESULTS / name, FIG / name)


if __name__ == "__main__":
    main()
