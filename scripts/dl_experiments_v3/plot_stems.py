"""Visualize paired comparisons on stems, keeping the reference explicit."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from plot_results import REPORT


def plot():
    mixed = (
        pd.read_csv(REPORT / "mixed_text.csv")
        .query("view=='stem' and model=='mixed'")
        .iloc[0]
    )
    replica = (
        pd.read_csv(REPORT / "replicate.csv")
        .query("schedule=='development'")
        .set_index("pool")
    )
    font_names = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(
        f
        for f in (
            "Microsoft JhengHei",
            "Noto Sans CJK TC",
            "PingFang TC",
            "Noto Sans CJK JP",
            "DejaVu Sans",
        )
        if f in font_names
    )
    plt.rcParams["axes.unicode_minus"] = False
    ink, slate = "#122E43", "#486375"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    fig.subplots_adjust(left=0.16, right=0.962, top=0.66, bottom=0.25, wspace=0.6)
    fig.text(
        0.035,
        0.885,
        "只給題幹時，哪一種改進能讓模型多答對幾題？",
        weight="bold",
        fontsize=19,
        color=ink,
    )
    fig.text(
        0.036,
        0.8,
        "準確率差異（百分點）    ｜    正值代表優於對照，線段為配對 95% 信賴區間",
        fontsize=11,
        color=slate,
    )
    panels = [
        (
            "混合訓練網路與三種對照",
            "#006E85",
            ["只用原文訓練", "混合訓練線性層", "決賽單選"],
            [
                (mixed["vs_" + k], mixed["low_" + k], mixed["high_" + k])
                for k in ("raw", "linear", "single")
            ],
            (-1, 5.3),
            [-1, 0, 1, 2, 3, 4],
        ),
        (
            "網路破平與機率改派合用，相對決賽單選",
            "#B04B27",
            ["37 人池", "原 13 人池", "驗證用 13 人池"],
            [
                replica.loc[k, ["single_gain", "single_low", "single_high"]].to_list()
                for k in ("expanded_37", "audited_13", "validation_13")
            ],
            (-2.15, 2.18),
            [-2, -1, 0, 1],
        ),
    ]
    for ax, (title, color, labels, rows, limits, ticks) in zip(axes, panels):
        ax.set_title(
            title, fontsize=12.5, weight="bold", color=color, pad=12, loc="left"
        )
        ax.set(xlim=limits, ylim=(-0.55, 2.55), xticks=ticks)
        ax.set_yticks([2, 1, 0], labels)
        ax.tick_params(length=0, labelsize=11, colors=ink, pad=8)
        ax.grid(axis="x", color="#DFE7EC")
        ax.spines[:].set_visible(False)
        ax.axvline(0, color="#7D95A3")
        for y, (v, lo, hi) in zip([2, 1, 0], rows):
            ax.plot(
                [100 * lo, 100 * hi], [y, y], lw=3, color=color, solid_capstyle="round"
            )
            ax.plot(100 * v, y, "o", color=color, ms=10, mec="white")
            ax.text(
                limits[1],
                y,
                f"{100 * v:+.2f}",
                ha="right",
                va="center",
                weight="bold",
                color=ink,
                fontsize=11,
            )
    fig.text(
        0.036,
        0.05,
        "左圖使用 37 人池和 4,985 題確認集。右圖另抽 15 份探題，改用 3,370 道查詢，並固定各池的決賽名單。",
        color=slate,
        fontsize=11,
    )
    fig.savefig(REPORT / "stem_effects.png", dpi=150)


if __name__ == "__main__":
    plot()
