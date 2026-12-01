"""Four poster figures generated only from the frozen measurement tables."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/dl_extensions_v2"
OLD = ROOT / "reports/dl_extensions"
CPU, EMB, CORE, STAND, GATE, ALPHA = (
    "CPU-18D",
    "EmbedLLM-k",
    "v2_mpnet",
    "v2_lora",
    "BudgetAwareGateMLP",
    "CPU-18D + per-budget alpha",
)
LABELS = {
    CPU: "CPU-18D",
    EMB: "EmbedLLM-k",
    CORE: "v2 MPNet",
    STAND: "v2 LoRA",
    GATE: "v2 learned gate",
}
COLORS = {
    CPU: "#263949",
    EMB: "#ab7741",
    CORE: "#177d83",
    STAND: "#6c5495",
    GATE: "#ba4437",
}
ROSTERS = {
    "audited_13": "Audited · 13 candidates",
    "expanded_37": "Expanded · 37 candidates",
}
BUDGETS = [20, 40, 60, 100, 120, 200]
COSTS = [0.001, 0.004, 0.012, 0.03]
COST_COLORS = ["#314d79", "#208786", "#bd8140", "#9c3f52"]


def read(name):
    return pd.read_csv(OUT / f"{name}.csv")


def style(ax, title, x=None, y=None):
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    ax.set(title=title, xlabel=x, ylabel=y)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def budget():
    data = read("budget_curve_v2")
    weights = read("gate_weights_by_budget").query("scope=='all'")
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 5.7), layout="constrained")
    for ax, (ds, title) in zip(axes, ROSTERS.items()):
        rows = data[data.dataset == ds]
        for name, label in LABELS.items():
            block = rows[rows.method == name].sort_values("k")
            ax.plot(
                block.k,
                100 * block.micro,
                "o-",
                ms=4.5,
                lw=2.2 if name == GATE else 1.5,
                color=COLORS[name],
                label=label,
            )
            ax.fill_between(
                block.k,
                100 * block.micro_low,
                100 * block.micro_high,
                color=COLORS[name],
                alpha=0.075,
            )
        style(ax, title, "Graded probes per candidate", "Micro accuracy (%)")
        ax.set_xticks(BUDGETS)
        # Reserve vertical space so the inset does not obscure the budget curves.
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.53 * (hi - lo))
        sub = ax.inset_axes([0.43, 0.73, 0.52, 0.22])
        w = weights[weights.dataset == ds].sort_values("k")
        sub.fill_between(w.k, w.q25, w.q75, alpha=0.18, color=COLORS[GATE])
        sub.plot(w.k, w["mean"], ".-", color=COLORS[GATE])
        sub.set(ylim=(0, 1.02), xticks=[20, 100, 200], yticks=[0, 0.5, 1])
        sub.tick_params(labelsize=8)
        sub.set_title("DL weight · mean and IQR", fontsize=9, pad=1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    fig.suptitle(
        "Cold-start routing across six probe budgets", fontsize=18, weight="bold"
    )
    save(fig, "fig1_budget_curve_v2")


def pareto():
    lat = read("latency_vram_v2")
    summ = (
        read("summary_table_v2")
        .query("dataset=='audited_13' and split=='confirmation'")
        .set_index("method")
    )
    fig, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
    points = []
    for name, label, sym, color in (
        (CPU, "CPU-18D", "s", COLORS[CPU]),
        ("VSet+LoRA-Distilled", "v1 LoRA", "D", "#926b9e"),
        ("VSet-MPNet", "v1 MPNet", "^", "#92a9a2"),
        (CORE, "v2 MPNet", "v", COLORS[CORE]),
        (STAND, "v2 LoRA", "o", COLORS[STAND]),
        (GATE, "v2 learned gate", "P", COLORS[GATE]),
        ("nominal-ensemble-cautious-full", "Heavy nominal ensemble", "X", "#547443"),
    ):
        row = (
            lat[(lat.method == name) & lat.kind.isin(["online", "published"])]
            .sort_values("batch")
            .iloc[-1]
        )
        if name in summ.index:
            v = summ.loc[name]
            y, lo, hi = 100 * v.micro, 100 * v.micro_low, 100 * v.micro_high
        else:
            old = pd.read_csv(
                ROOT
                / "reports/routing/capability/confirmation/full_ensemble_nominal_results.csv"
            )
            v = old.query(
                "roster=='audited_13' and split=='confirmation' and method=='nominal-ensemble-cautious'"
            ).iloc[0]
            y = 100 * v.micro
            lo = hi = y
        x = row.infer_ms_per_query
        ax.errorbar(
            x,
            y,
            yerr=[[y - lo], [hi - y]],
            fmt=sym,
            ms=8,
            capsize=3,
            color=color,
            label=label,
        )
        points.append((x, y))
    front = []
    for point in sorted(points):
        if not front or point[1] > front[-1][1]:
            front.append(point)
    ax.plot(
        *np.asarray(front).T,
        "--",
        lw=1.3,
        color="#80919a",
        zorder=0,
        label="Observed Pareto frontier",
    )
    ax.set_xscale("log")
    ax.margins(x=0.08, y=0.20)
    style(
        ax,
        "Audited roster · 200 probes per candidate",
        "Raw-text inference time per query (ms, log scale)",
        "Micro accuracy (%)",
    )
    ax.legend(loc="center left", bbox_to_anchor=(1.015, 0.5))
    fig.suptitle("Accuracy and measured inference latency", fontsize=18, weight="bold")
    fig.supxlabel(
        "Loaded models, batch 4,985. Heavy ensemble uses its published cold batch of 48.",
        fontsize=10,
    )
    save(fig, "fig2_accuracy_latency_pareto_v2")


def uncertainty():
    old = pd.read_csv(OLD / "paired_comparisons.csv")
    new = read("paired_comparisons_v2")
    cal = read("uncertainty_calibration_v2").query("dataset=='audited_13'")
    fig = plt.figure(figsize=(16.1, 6.4), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=(1.10, 1, 1.05))
    a, b1, b2, c1, c2 = [
        fig.add_subplot(v)
        for v in (grid[:, 0], grid[0, 1], grid[1, 1], grid[0, 2], grid[1, 2])
    ]
    names = [
        "VSet-MPNet",
        "DeepSets",
        "v2_no_cross",
        "v2_no_mc",
        CORE,
        STAND,
        ALPHA,
        GATE,
    ]
    labels = [
        "v1 Set Transformer",
        "v1 DeepSets",
        "v2 without cross-attention",
        "v2 with one MC draw",
        "v2 MPNet · MC-8",
        "v2 LoRA · 800D",
        "v2 per-budget weight",
        "v2 learned gate",
    ]
    for j, name in enumerate(names):
        f = old if j < 2 else new
        r = f.query(
            "dataset=='audited_13' and split=='confirmation' and k==200 and method==@name and reference==@CPU"
        ).iloc[0]
        a.barh(j, 100 * r.micro_gain, color="#81949a" if j < 2 else "#36797c")
        a.errorbar(
            100 * r.micro_gain,
            j,
            xerr=[
                [100 * (r.micro_gain - r.micro_ci_low)],
                [100 * (r.micro_ci_high - r.micro_gain)],
            ],
            fmt="none",
            ecolor="#233a47",
            capsize=3,
        )
    a.set_yticks(range(len(labels)), labels)
    a.invert_yaxis()
    a.axvline(0, color="#333d44", lw=1)
    style(a, "A   Component ablations", "Micro gain vs CPU (pp)")
    sigma = (
        cal.query("kind=='posterior'")
        .groupby("k")
        .posterior_sigma.agg(["mean", "min", "max"])
    )
    b1.fill_between(
        sigma.index, sigma["min"], sigma["max"], color="#236b70", alpha=0.14
    )
    b1.plot(sigma.index, sigma["mean"], "o-", color="#236b70")
    b1.set_xticks(BUDGETS)
    style(b1, "B   Posterior scale", "Graded probes", "Mean latent SD")
    for k, color in ((20, "#246c74"), (60, "#bd6d43"), (200, "#61518a")):
        rows = cal.query("kind=='beta_sweep' and k==@k").groupby("beta").accuracy.mean()
        b2.plot(rows.index, 100 * rows, ".-", label=f"k = {k}", color=color)
    style(b2, "LCB sensitivity", "Conservatism β", "Micro accuracy (%)")
    b2.legend(ncol=3, fontsize=8)
    for k, color in ((20, "#246c74"), (60, "#bd6d43")):
        rows = cal.query(
            "kind=='tertile' and k==@k and risk=='flip' and seed==11"
        ).sort_values("tertile")
        c1.errorbar(
            rows.tertile + (k == 60) * 0.04,
            100 * rows.regret,
            yerr=100
            * np.array([rows.regret - rows.regret_low, rows.regret_high - rows.regret]),
            fmt="o-",
            capsize=3,
            label=f"k = {k}",
            color=color,
        )
        rows = (
            cal.query("kind=='coverage' and k==@k and risk=='flip'")
            .groupby("coverage")
            .accuracy.mean()
        )
        c2.plot(100 * rows.index, 100 * rows, ".-", label=f"k = {k}", color=color)
    c1.set_xticks([1, 2, 3], ["Low", "Middle", "High"])
    style(
        c1,
        "C   Flip risk and observed regret",
        "Posterior risk tertile",
        "Avoidable errors (%)",
    )
    c1.legend(fontsize=9)
    style(c2, "Selective routing", "Queries retained (%)", "Micro accuracy (%)")
    c2.legend(fontsize=9)
    fig.suptitle(
        "Architecture, uncertainty and selective routing", fontsize=18, weight="bold"
    )
    fig.supxlabel(
        "Audited confirmation set. A: paired 95% bootstrap intervals. B: three seeds. C: seed 11 Wilson intervals (top), three-seed mean (bottom).",
        fontsize=10,
    )
    save(fig, "fig3_uncertainty_and_ablation_v2")


def probing():
    data = read("rl_probing_summary_v2")
    fig = plt.figure(figsize=(15.7, 6.1), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    axes = [fig.add_subplot(grid[:, i]) for i in (0, 1)]
    for ax, (ds, title), letter in zip(axes, ROSTERS.items(), ("A", "B")):
        for method, color, marker in (
            ("DQN", "#b44137", "o"),
            ("Balanced Random", "#257c82", "s"),
            ("EVPI", "#90633d", "D"),
            ("Fixed-200", "#293d50", "^"),
        ):
            b = data.query(
                "kind=='summary' and mode=='pool' and dataset==@ds and method==@method"
            ).sort_values("mean_probes")
            ax.errorbar(
                b.mean_probes,
                100 * b.micro,
                yerr=100 * np.array([b.micro - b.micro_low, b.micro_high - b.micro]),
                color=color,
                marker=marker,
                mfc="white",
                capsize=2,
                lw=1.25,
                label=method,
            )
            if method == "DQN":
                for cost, cc in zip(COSTS, COST_COLORS):
                    r = b[b.cost == cost].iloc[0]
                    ax.scatter(r.mean_probes, 100 * r.micro, s=25, color=cc, zorder=4)
        style(
            ax, f"{letter}   {title}", "Mean probes per candidate", "Micro accuracy (%)"
        )
    for guard, ax in (
        ("q100", fig.add_subplot(grid[0, 2])),
        ("q90", fig.add_subplot(grid[1, 2])),
    ):
        b = data.query("kind=='run' and method=='DQN' and incumbent==@guard")
        for cost, color in zip(COSTS, COST_COLORS):
            values = np.sort(b[b.cost == cost].mean_probes)
            ax.step(
                np.r_[0, values, 205],
                np.r_[0, np.arange(1, len(values) + 1) / len(values), 1.0],
                where="post",
                color=color,
                lw=1.6,
                label=f"c = {cost:g}",
            )
        ax.set(xlim=(0, 205), ylim=(-0.03, 1.04))
        style(
            ax,
            ("C   Add-one stops · " if guard == "q100" else "Add-one stops · ") + guard,
            "Probes before stopping",
            "Cumulative fraction",
        )
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([0], [0], color=c, marker="o", lw=1.3) for c in COST_COLORS]
    fig.legend(
        handles,
        labels + [f"c = {c:g}" for c in COSTS],
        loc="outside lower center",
        ncol=8,
        fontsize=10,
    )
    fig.suptitle(
        "Active probing under four per-batch costs", fontsize=18, weight="bold"
    )
    save(fig, "fig4_rl_probing_efficiency_v2")


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "legend.frameon": False,
            "font.family": "DejaVu Sans",
        }
    )
    budget()
    pareto()
    uncertainty()
    probing()
