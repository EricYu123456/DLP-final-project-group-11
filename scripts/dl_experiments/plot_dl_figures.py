"""Four 300 DPI figures from the frozen experiment tables."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from coldstart.dl_router.data_bridge import Protocol, REPORT, ROOT

CPU, EMB, CORE, STAND, HYBRID = (
    "CPU-18D",
    "EmbedLLM-k",
    "VSet-MPNet",
    "VSet+LoRA-Distilled",
    "CPU-18D + DL Residual Gate",
)
NAMES = {CPU: "CPU 18D", EMB: "EmbedLLM", CORE: "VSet", STAND: "VSet + LoRA", HYBRID: "Hybrid gate"}
COLORS = dict(zip(NAMES, ("#25394d", "#9b6745", "#438b90", "#784e98", "#c84440")))
ROSTERS = {"audited_13": "Audited · 13 models", "expanded_37": "Expanded · 37 models"}


def axis(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(REPORT / (name + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def errors(rows, metric="micro"):
    return 100 * np.maximum(
        0, np.stack((rows[metric] - rows[metric + "_low"], rows[metric + "_high"] - rows[metric]))
    )


def main():
    p = Protocol()
    p.bank("study")
    p.bank("release")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )
    budget = pd.read_csv(REPORT / "budget_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), sharex=True, layout="constrained")
    for ax, (dataset, title) in zip(axes, ROSTERS.items()):
        for j, (name, short) in enumerate(NAMES.items()):
            rows = budget[(budget.dataset == dataset) & (budget.method == name)].sort_values("k")
            ax.errorbar(
                rows.k + (j - 2) * 1.2,
                100 * rows.micro,
                yerr=errors(rows),
                color=COLORS[name],
                label=short,
                marker="o",
                ms=3.5,
                lw=1.5,
                elinewidth=0.75,
                capsize=2,
            )
        axis(ax)
        ax.set(
            title=title,
            xlabel="Graded probes per candidate",
            ylabel="Micro accuracy (%)",
            xticks=[20, 40, 60, 100, 120, 200],
        )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    fig.suptitle("Cold-start accuracy across probe budgets", weight="bold", fontsize=16)
    save(fig, "fig1_budget_curve")

    latency = pd.read_csv(REPORT / "latency_vram.csv")
    summary = pd.read_csv(REPORT / "summary_table.csv")
    test = summary.query("dataset=='audited_13' and split=='confirmation'").set_index("method")
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    points = []
    offsets = {CPU: (-8, 9), CORE: (8, -11), STAND: (-6, -14), HYBRID: (8, 9)}
    for name in offsets:
        row = (
            latency[(latency.kind == "online") & (latency.method == name)].sort_values("batch").iloc[-1]
        )
        val = test.loc[name]
        x, y = row.infer_ms_per_query, 100 * val.micro
        ax.errorbar(x, y, yerr=errors(val).reshape(2, 1), fmt="o", color=COLORS[name], capsize=3)
        ax.annotate(
            NAMES[name],
            (x, y),
            xytext=offsets[name],
            textcoords="offset points",
            ha="right" if offsets[name][0] < 0 else "left",
        )
        points.append((x, y))
    measured = latency.query("method=='nominal-ensemble-cautious-full'").iloc[0]
    old = pd.read_csv(ROOT / "reports/routing/capability/confirmation/full_ensemble_nominal_results.csv")
    val = old.query(
        "roster=='audited_13' and split=='confirmation' and method=='nominal-ensemble-cautious'"
    ).iloc[0]
    x, y = measured.infer_ms_per_query, 100 * val.micro
    ax.scatter(x, y, marker="D", color="#58644c")
    ax.annotate(
        "Heavy nominal ensemble¹", (x, y), xytext=(-4, 12), ha="right", textcoords="offset points"
    )
    points.append((x, y))
    front = []
    for pt in sorted(points):
        if not front or pt[1] > front[-1][1]:
            front.append(pt)
    ax.plot(*np.array(front).T, ls="--", color="#a9b3bd", zorder=0, label="Observed nondominated points")
    ax.set_xscale("log")
    ax.margins(x=0.18, y=0.21)
    axis(ax)
    ax.set(
        title="Accuracy and raw-text inference time · audited roster",
        xlabel="Milliseconds per query (log scale)",
        ylabel="Micro accuracy (%)",
    )
    ax.legend(loc="lower right")
    fig.supxlabel(
        "¹ Historical cold batch of 48, 75 reference models. Other points use loaded weights and 4,985 queries.",
        fontsize=9,
    )
    save(fig, "fig2_accuracy_latency_pareto")

    a = pd.read_csv(REPORT / "ablation_table.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.8), layout="constrained")
    pairs = pd.read_csv(REPORT / "paired_comparisons.csv")
    block = pairs.query(
        "dataset=='audited_13' and split=='confirmation' and reference=='CPU-18D' and k==200"
    ).set_index("method")
    labels = [
        "DeepSets",
        CORE,
        "BCE-only",
        "VSet+frozen-MPNet student",
        STAND,
        "CPU-18D + fixed alpha",
        HYBRID,
    ]
    rows = block.loc[labels]
    change = rows.micro_gain
    ci = 100 * np.stack((change - rows.micro_ci_low, rows.micro_ci_high - change))
    axes[0].barh(np.arange(len(rows)), 100 * change, xerr=ci, color="#618b98", capsize=2)
    axes[0].axvline(0, lw=1, color="#25394d")
    axes[0].set_yticks(
        np.arange(len(rows)),
        [
            "DeepSets",
            "Set Transformer",
            "No PairRank",
            "Frozen student",
            "LoRA student",
            "Fixed residual",
            "Learned gate",
        ],
    )
    axes[0].set(xlabel="Micro accuracy gain vs CPU (pp)", title="A   Ablations at 200 probes")
    curves = a[
        (a.kind == "method") & (a.dataset == "audited_13") & a.method.str.startswith("VSet beta=")
    ].copy()
    curves["b"] = curves.method.str.split("=").str[-1].astype(float)
    for k, color in ((20, "#c84440"), (60, "#438b90"), (200, "#25394d")):
        rows = curves[curves.k == k].sort_values("b")
        axes[1].plot(rows.b, 100 * rows.micro, ".-", color=color, label=f"k = {k}")
        axes[1].fill_between(
            rows.b, 100 * rows.micro_low, 100 * rows.micro_high, color=color, alpha=0.08
        )
    axes[1].set(title="B   Conservatism sweep", xlabel="LCB coefficient β", ylabel="Micro accuracy (%)")
    axes[1].legend()
    rows = a.query("dataset=='audited_13' and kind=='uncertainty' and k==20 and seed==11").sort_values(
        "tertile"
    )
    bounds = [
        binomtest(round(r.micro * r.questions), int(r.questions)).proportion_ci(method="wilson")
        for r in rows.itertuples()
    ]
    axes[2].errorbar(
        rows.score_sd,
        100 * (1 - rows.micro),
        yerr=100
        * np.array(
            [
                [u.high - r.micro for u, (_, r) in zip(bounds, rows.iterrows())],
                [r.micro - u.low for u, (_, r) in zip(bounds, rows.iterrows())],
            ]
        ),
        fmt="o-",
        color="#784e98",
        capsize=3,
    )
    axes[2].set(
        title="C   Uncertainty at 20 probes",
        xlabel="Mean selected-model score SD by tertile",
        ylabel="Observed error rate (%)",
    )
    for ax in axes:
        axis(ax)
    fig.supxlabel(
        "Audited roster. A/B: stratified 95% bootstrap intervals. C: seed 11, empirical error with 95% Wilson intervals.",
        fontsize=9,
    )
    save(fig, "fig3_uncertainty_and_ablation")

    rl = pd.read_csv(REPORT / "rl_probing_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), layout="constrained")
    costs = sorted(rl.cost.unique())
    colors = ["#428a8b", "#ae5d43", "#705a91"]
    for ax, (dataset, title) in zip(axes[:2], ROSTERS.items()):
        for method, marker, color in (
            ("DQN", "o", "#c84440"),
            ("Balanced Random", "s", "#438b90"),
            ("EVPI", "D", "#9b6745"),
            ("Fixed-200", "^", "#25394d"),
        ):
            rows = rl[
                (rl.kind == "summary")
                & (rl.dataset == dataset)
                & (rl["mode"] == "pool")
                & (rl.method == method)
            ].sort_values("mean_probes")
            ax.errorbar(
                rows.mean_probes,
                100 * rows.micro,
                yerr=errors(rows),
                fmt=marker + "-",
                mfc="none",
                color=color,
                capsize=2,
                lw=1,
                label=method,
            )
            if method == "DQN":
                for point in rows.itertuples():
                    ax.annotate(
                        f"{point.cost:g}",
                        (point.mean_probes, 100 * point.micro),
                        xytext=(4, 6),
                        textcoords="offset points",
                        fontsize=8,
                        color=color,
                    )
        ax.set(title=title, xlabel="Mean probes per candidate", ylabel="Micro accuracy (%)")
        axis(ax)
    sub = rl.query("kind=='run' and method=='DQN' and mode=='add_one'")
    for cost, color in zip(costs, colors):
        values = np.sort(sub[sub.cost == cost].mean_probes)
        axes[2].step(
            np.r_[0, values],
            np.r_[0, np.arange(1, len(values) + 1) / len(values)],
            where="post",
            color=color,
            label=f"c = {cost:g}",
        )
    axes[2].set(
        title="Add-one stop distribution",
        xlabel="Probes before stopping",
        ylabel="Fraction of arrivals",
        xlim=(0, 205),
        ylim=(0, 1.03),
    )
    axes[2].legend()
    axis(axes[2])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    save(fig, "fig4_rl_probing_efficiency")


if __name__ == "__main__":
    main()
