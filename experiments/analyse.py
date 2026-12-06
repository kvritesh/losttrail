"""Statistics and figures for all experiment suites.

    python -m experiments.analyse

Per-episode score used for the detection AUC: (1 - t_found / T_max) if found else 0.
Its mean equals the normalised area under the detection curve.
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
ABL_LABELS = {"full": "Full agent", "no_travel_cost": "No travel cost (greedy max P·pd)",
              "naive_detection": "Naive detection (assume pd = 1)", "distance_only_prior": "Distance-only prior",
              "prob_only_shortlist": "Shortlist by P·pd only", "exclusive_coordination": "Exclusive coordination"}
FACTOR_LABELS = {"teams": "Number of search teams", "budget_h": "Time budget (hours)",
                 "mismatch": "Model mismatch level"}
T_MAX = 480
N_BOOT = 5000


def add_score(df, t_max=T_MAX):
    df = df.copy()
    tm = df["t_max"] if "t_max" in df else t_max
    df["auc"] = np.where(df.found, 1 - df.time_min / tm, 0.0)
    return df


def paired(df, a, b, key="variant"):
    """Align two strategies by scenario. Returns arrays of found and auc for a and b."""
    pa = df[df[key] == a].sort_values("scenario")
    pb = df[df[key] == b].sort_values("scenario")
    assert (pa.scenario.values == pb.scenario.values).all()
    return pa, pb


def boot_ci(x, rng):
    """Paired bootstrap 95 % CI of the mean of per-scenario differences x."""
    idx = rng.integers(0, len(x), (N_BOOT, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(df, a, b, rng, key="variant"):
    pa, pb = paired(df, a, b, key)
    fa, fb = pa.found.values.astype(bool), pb.found.values.astype(bool)
    only_a, only_b = int((fa & ~fb).sum()), int((~fa & fb).sum())
    d_found = fa.astype(float) - fb.astype(float)
    d_auc = pa.auc.values - pb.auc.values
    t_diff = pa.time_min.values - pb.time_min.values
    return {"a": a, "b": b, "n": len(pa),
            "success_diff": float(d_found.mean()), "success_diff_ci": boot_ci(d_found, rng),
            "auc_diff": float(d_auc.mean()), "auc_diff_ci": boot_ci(d_auc, rng),
            "only_a_found": only_a, "only_b_found": only_b,
            "mcnemar_p": float(binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0,
            "wilcoxon_p": float(wilcoxon(t_diff).pvalue) if np.any(t_diff != 0) else 1.0}


def describe(df, key="variant"):
    out = {}
    for v, d in df.groupby(key):
        out[v] = {"n": len(d), "success_rate": float(d.found.mean()), "auc": float(d.auc.mean()),
                  "mean_time_min": float(d.time_min.mean()),
                  "mean_time_if_found": float(d[d.found].time_min.mean()) if d.found.any() else None,
                  "mean_distance_km": float(d.distance_km.mean()), "mean_revisits": float(d.revisits.mean())}
    return out


def detection_curve(df, strategy, grid):
    d = df[df.variant == strategy]
    times = d[d.found].time_min.values
    return np.array([(times <= t).sum() / len(d) for t in grid])


def _style():
    plt.style.use("dark_background")
    plt.rcParams.update({"axes.facecolor": "#0E1117", "figure.facecolor": "#0E1117", "savefig.facecolor": "#0E1117",
                         "axes.edgecolor": "#30363D", "font.size": 10})
    FIG.mkdir(parents=True, exist_ok=True)


def plot_main(df_a, df_b):
    grid = np.linspace(0, T_MAX, 241)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, df, title in ((axes[0], df_a, "A: agent model correct"), (axes[1], df_b, "B: model mismatch (+30 %)")):
        for s in LABELS:
            ax.step(grid / 60, detection_curve(df, s, grid) * 100, where="post", color=COLORS[s],
                    lw=2.4 if s == "bayesian" else 1.6, label=LABELS[s])
        ax.set_title(title)
        ax.set_xlabel("Mission time (hours)")
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Missing person found (%)")
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle(f"Detection curves over {df_a.scenario.nunique()} paired scenarios", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "detection_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    profs = ["child", "hiker", "elderly"]
    x = np.arange(len(profs))
    for i, s in enumerate(LABELS):
        rates = [df_a[(df_a.variant == s) & (df_a.profile == p)].found.mean() * 100 for p in profs]
        ax.bar(x + (i - 1) * 0.27, rates, 0.27, color=COLORS[s], label=LABELS[s])
    ax.set_xticks(x, [p.title() for p in profs])
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Experiment A: success rate by lost-person profile")
    ax.legend(frameon=False)
    ax.grid(alpha=0.15, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "success_by_profile.png", dpi=150)
    plt.close(fig)


def plot_ablation(abl, tests):
    order = [t["b"] for t in sorted(tests, key=lambda t: t["success_diff"])]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(order))
    diffs = np.array([next(t for t in tests if t["b"] == v)["success_diff"] for v in order]) * 100
    cis = np.array([next(t for t in tests if t["b"] == v)["success_diff_ci"] for v in order]) * 100
    ax.barh(y, diffs, color="#F2A33A", alpha=0.85)
    ax.errorbar(diffs, y, xerr=[diffs - cis[:, 0], cis[:, 1] - diffs], fmt="none", ecolor="white", capsize=4)
    ax.axvline(0, color="#94A3B8", lw=1)
    ax.set_yticks(y, [ABL_LABELS[v] for v in order])
    ax.set_xlabel("Success-rate drop when the component is removed (percentage points, 95 % CI)")
    ax.set_title("Ablation study: contribution of each agent component", fontweight="bold")
    ax.grid(alpha=0.15, axis="x")
    fig.tight_layout()
    fig.savefig(FIG / "ablation.png", dpi=150)
    plt.close(fig)


def plot_sensitivity(sens):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, factor in zip(axes, FACTOR_LABELS):
        d = sens[sens.factor == factor]
        for s in LABELS:
            g = d[d.variant == s].groupby("level").found.mean() * 100
            ax.plot(g.index, g.values, marker="o", color=COLORS[s], lw=2.4 if s == "bayesian" else 1.6,
                    label=LABELS[s])
        ax.set_xlabel(FACTOR_LABELS[factor])
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Success rate (%)")
    axes[0].legend(frameon=False)
    fig.suptitle("Sensitivity analysis", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "sensitivity.png", dpi=150)
    plt.close(fig)


HIST_LABELS = {"history_10": "10 relevant records", "history_50": "50 relevant records",
               "history_200": "200 relevant records", "misleading_50": "50 records, wrong population"}


def plot_history(hist, tests):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    y = np.arange(len(tests))
    gains = np.array([-t["success_diff"] for t in tests]) * 100
    cis = np.array([[-t["success_diff_ci"][1], -t["success_diff_ci"][0]] for t in tests]) * 100
    ax.barh(y, gains, color=["#F2A33A" if lo > 0 or hi < 0 else "#64748B" for lo, hi in cis])
    ax.errorbar(gains, y, xerr=[gains - cis[:, 0], cis[:, 1] - gains], fmt="none", ecolor="white", capsize=4)
    ax.axvline(0, color="#94A3B8", lw=1)
    ax.set_yticks(y, [HIST_LABELS[t["b"]] for t in tests])
    ax.invert_yaxis()
    ax.set_xlabel("Change in success rate vs model-only prior (percentage points, 95 % CI)")
    ax.set_title("Historical-records prior under model mismatch (simulation study)", fontweight="bold")
    ax.grid(alpha=0.15, axis="x")
    fig.tight_layout()
    fig.savefig(FIG / "history.png", dpi=150)
    plt.close(fig)


def main():
    rng = np.random.default_rng(0)
    _style()
    summary, lines = {}, []
    for e in ("A", "B"):
        df = add_score(pd.read_csv(RESULTS / f"experiment_{e}.csv"))
        summary[e] = {"strategies": describe(df),
                      "tests": [compare(df, "bayesian", b, rng) for b in ("expanding_square", "lawnmower")],
                      "by_profile": df.groupby(["profile", "variant"]).found.mean().unstack().round(3).to_dict()}
    plot_main(add_score(pd.read_csv(RESULTS / "experiment_A.csv")),
              add_score(pd.read_csv(RESULTS / "experiment_B.csv")))

    lines += ["| Experiment | Strategy | Found | Detection AUC | Mean time if found (min) | Distance (km) |",
              "|---|---|---|---|---|---|"]
    for e in ("A", "B"):
        for s in LABELS:
            r = summary[e]["strategies"][s]
            lines.append(f"| {e} | {LABELS[s]} | {r['success_rate']:.1%} | {r['auc']:.3f} | "
                         f"{r['mean_time_if_found']:.0f} | {r['mean_distance_km']:.1f} |")
    lines += ["", "| Experiment | Bayesian vs | Success diff (95 % CI) | AUC diff (95 % CI) | McNemar p | Wilcoxon p |",
              "|---|---|---|---|---|---|"]
    for e in ("A", "B"):
        for t in summary[e]["tests"]:
            lo, hi = t["success_diff_ci"]
            alo, ahi = t["auc_diff_ci"]
            lines.append(f"| {e} | {LABELS[t['b']]} | {t['success_diff']:+.1%} ({lo:+.1%}, {hi:+.1%}) | "
                         f"{t['auc_diff']:+.3f} ({alo:+.3f}, {ahi:+.3f}) | {t['mcnemar_p']:.2g} | {t['wilcoxon_p']:.2g} |")

    if (RESULTS / "ablation.csv").exists():
        abl = add_score(pd.read_csv(RESULTS / "ablation.csv"))
        tests = [compare(abl, "full", v, rng) for v in ABL_LABELS if v != "full"]
        summary["ablation"] = {"variants": describe(abl), "tests": tests}
        plot_ablation(abl, tests)
        lines += ["", "| Ablation variant | Found | AUC | Drop vs full (95 % CI) | McNemar p |", "|---|---|---|---|---|"]
        d = summary["ablation"]["variants"]
        lines.append(f"| {ABL_LABELS['full']} | {d['full']['success_rate']:.1%} | {d['full']['auc']:.3f} | — | — |")
        for t in tests:
            lo, hi = t["success_diff_ci"]
            lines.append(f"| {ABL_LABELS[t['b']]} | {d[t['b']]['success_rate']:.1%} | {d[t['b']]['auc']:.3f} | "
                         f"{t['success_diff']:+.1%} ({lo:+.1%}, {hi:+.1%}) | {t['mcnemar_p']:.2g} |")

    if (RESULTS / "sensitivity.csv").exists():
        sens = pd.read_csv(RESULTS / "sensitivity.csv")
        plot_sensitivity(sens)
        tab = sens.groupby(["factor", "level", "variant"]).found.mean().unstack().round(3)
        summary["sensitivity"] = {f"{f}={lv}": row.to_dict() for (f, lv), row in tab.iterrows()}
        lines += ["", "| Factor | Level | Bayesian | Expanding square | Lawnmower |", "|---|---|---|---|---|"]
        for (f, lv), row in tab.iterrows():
            lines.append(f"| {FACTOR_LABELS[f]} | {lv:g} | {row['bayesian']:.0%} | {row['expanding_square']:.0%} | "
                         f"{row['lawnmower']:.0%} |")

    if (RESULTS / "history.csv").exists():
        hist = add_score(pd.read_csv(RESULTS / "history.csv"))
        variants = ["history_10", "history_50", "history_200", "misleading_50"]
        tests = [compare(hist, "model_only", v, rng) for v in variants]
        weights = hist.groupby("variant").history_weight.mean().round(4).to_dict()
        summary["history"] = {"variants": describe(hist), "tests": tests, "mean_weight": weights,
                              "n": int(hist.scenario.nunique()), "mismatch": float(hist.mismatch.iloc[0])}
        plot_history(hist, tests)
        lines += ["", "| Historical-prior variant (mismatch +30 %) | Found | AUC | Gain vs model only (95 % CI) | weight w |",
                  "|---|---|---|---|---|"]
        d = summary["history"]["variants"]
        lines.append(f"| Model only | {d['model_only']['success_rate']:.1%} | {d['model_only']['auc']:.3f} | — | 0 |")
        for t in tests:
            lo, hi = t["success_diff_ci"]
            lines.append(f"| {HIST_LABELS[t['b']]} | {d[t['b']]['success_rate']:.1%} | {d[t['b']]['auc']:.3f} | "
                         f"{-t['success_diff']:+.1%} ({-hi:+.1%}, {-lo:+.1%}) | {weights[t['b']]:.2f} |")

    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
