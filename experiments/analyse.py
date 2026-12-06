"""Statistics and figures for the experiments.

    python -m experiments.analyse
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

RESULTS = Path(__file__).resolve().parent.parent / "results"
FIG = RESULTS / "figures"
COLORS = {"bayesian": "#F2A33A", "expanding_square": "#38BDF8", "lawnmower": "#94A3B8"}
LABELS = {"bayesian": "Bayesian agent", "expanding_square": "Expanding square", "lawnmower": "Lawnmower sweep"}
T_MAX = 480


def detection_curve(df, strategy, grid):
    times = df[(df.strategy == strategy) & df.found].time_min.values
    n = (df.strategy == strategy).sum()
    return np.array([(times <= t).sum() / n for t in grid])


def compare(df, a="bayesian", b="lawnmower"):
    pa = df[df.strategy == a].sort_values("scenario")
    pb = df[df.strategy == b].sort_values("scenario")
    fa, fb = pa.found.values, pb.found.values
    only_a, only_b = int((fa & ~fb).sum()), int((~fa & fb).sum())
    mcnemar_p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    diff = pa.time_min.values - pb.time_min.values
    wil_p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    return {"vs": b, "only_bayesian_found": only_a, f"only_{b}_found": only_b,
            "mcnemar_p": float(mcnemar_p), "wilcoxon_p": float(wil_p),
            "median_time_diff_min": float(np.median(diff))}


def summarise(df):
    grid = np.linspace(0, T_MAX, 241)
    out = {}
    for s in LABELS:
        d = df[df.strategy == s]
        curve = detection_curve(df, s, grid)
        out[s] = {"success_rate": float(d.found.mean()),
                  "mean_time_min": float(d.time_min.mean()),
                  "median_time_min": float(d.time_min.median()),
                  "mean_time_if_found": float(d[d.found].time_min.mean()) if d.found.any() else None,
                  "auc": float(np.trapezoid(curve, grid) / T_MAX),
                  "mean_distance_km": float(d.distance_km.mean()),
                  "mean_revisits": float(d.revisits.mean())}
    out["tests"] = [compare(df, "bayesian", b) for b in ("lawnmower", "expanding_square")]
    out["by_profile"] = df.groupby(["profile", "strategy"]).found.mean().unstack().round(3).to_dict()
    return out


def plot(df_a, df_b):
    plt.style.use("dark_background")
    FIG.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0, T_MAX, 241)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, df, title in ((axes[0], df_a, "A: agent model correct"), (axes[1], df_b, "B: model mismatch (+30 %)")):
        for s in LABELS:
            ax.step(grid / 60, detection_curve(df, s, grid) * 100, where="post", color=COLORS[s],
                    lw=2.2 if s == "bayesian" else 1.6, label=LABELS[s])
        ax.set_title(title)
        ax.set_xlabel("Mission time (hours)")
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Missing person found (%)")
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle(f"Detection curves over {df_a.scenario.nunique()} paired scenarios", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "detection_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = [df_a[df_a.strategy == s].time_min / 60 for s in LABELS]
    bp = ax.boxplot(data, patch_artist=True, tick_labels=[LABELS[s] for s in LABELS], widths=0.5)
    for patch, s in zip(bp["boxes"], LABELS):
        patch.set_facecolor(COLORS[s])
        patch.set_alpha(0.6)
    ax.set_ylabel("Time to find (hours; not found = 8 h)")
    ax.set_title("Experiment A: time to find")
    ax.grid(alpha=0.15, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "time_boxplot.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    profs = ["child", "hiker", "elderly"]
    x = np.arange(len(profs))
    for i, s in enumerate(LABELS):
        rates = [df_a[(df_a.strategy == s) & (df_a.profile == p)].found.mean() * 100 for p in profs]
        ax.bar(x + (i - 1) * 0.27, rates, 0.27, color=COLORS[s], label=LABELS[s])
    ax.set_xticks(x, [p.title() for p in profs])
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Experiment A: success rate by lost-person profile")
    ax.legend(frameon=False)
    ax.grid(alpha=0.15, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "success_by_profile.png", dpi=150)
    plt.close(fig)


def main():
    df_a = pd.read_csv(RESULTS / "experiment_A.csv")
    df_b = pd.read_csv(RESULTS / "experiment_B.csv")
    summary = {"A": summarise(df_a), "B": summarise(df_b)}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(df_a, df_b)
    lines = ["| Experiment | Strategy | Success | Mean time (min) | AUC | Distance (km) |", "|---|---|---|---|---|---|"]
    for e in ("A", "B"):
        for s in LABELS:
            r = summary[e][s]
            lines.append(f"| {e} | {LABELS[s]} | {r['success_rate']:.0%} | {r['mean_time_min']:.0f} | "
                         f"{r['auc']:.3f} | {r['mean_distance_km']:.1f} |")
    lines.append("")
    for e in ("A", "B"):
        for t in summary[e]["tests"]:
            lines.append(f"- {e}: Bayesian vs {LABELS[t['vs']]} - McNemar p = {t['mcnemar_p']:.2g}, "
                         f"Wilcoxon p = {t['wilcoxon_p']:.2g}")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
