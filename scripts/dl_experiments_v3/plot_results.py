"""Plot paired estimates from the two 15-panel studies."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

REPORT = Path(__file__).resolve().parents[2] / "reports/dl_extensions_v3"


def plot():
    data = pd.concat(
        [pd.read_csv(REPORT / f"{name}.csv") for name in ("transfer", "external_15")]
    )
    data = data[data.split.isin(["confirmation", "external"])].set_index(
        ["dataset", "reference"]
    )
    pools = {
        "expanded_37": "EmbedLLM · 37",
        "audited_13": "EmbedLLM · 13",
        "LLMRouterBench": "LLMRouterBench",
        "xRouteBench": "xRouteBench",
    }
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(
        f
        for f in [
            "Microsoft JhengHei",
            "Noto Sans CJK TC",
            "PingFang TC",
            "Noto Sans CJK JP",
            "DejaVu Sans",
        ]
        if f in fonts
    )
    plt.rcParams["axes.unicode_minus"] = False
    ink, grey = "#122E43", "#486375"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.15))
    fig.subplots_adjust(left=0.174, right=0.97, bottom=0.24, top=0.71, wspace=0.16)
    fig.text(
        0.035,
        0.9,
        "同樣的評分預算，分階段淘汰後再分工能多答對多少？",
        fontsize=19,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.036,
        0.83,
        "整體準確率差異（百分點）    ｜    點為平均值，線段為配對 95% 信賴區間",
        fontsize=11,
        color=grey,
    )
    for ax, ref, title, color in zip(
        axes,
        ["single_60", "single"],
        ["與全員各考 60 題後選一人相比", "與從相同決賽者中選一人相比"],
        ["#006E85", "#B04B27"],
    ):
        ax.set_title(title, loc="left", pad=12, fontsize=13, weight="bold", color=color)
        ax.set(xlim=(-1, 2.84), ylim=(-0.55, 3.55), xticks=[-1, 0, 1, 2])
        ax.set_yticks(
            [3, 2, 1, 0], list(pools.values()) if ref == "single_60" else [""] * 4
        )
        ax.grid(axis="x", color="#DFE7EC")
        ax.axvline(0, color="#7D95A3", lw=1.2)
        ax.tick_params(length=0, labelsize=11, pad=9, colors=ink)
        ax.spines[:].set_visible(False)
        for i, dataset in enumerate(pools):
            row = data.loc[(dataset, ref)]
            y = 3 - i
            ax.plot(
                [100 * row.low, 100 * row.high],
                [y, y],
                color=color,
                lw=3,
                solid_capstyle="round",
            )
            ax.plot(100 * row.gain, y, "o", color=color, ms=10, mec="white", mew=1.2)
            ax.text(
                2.83,
                y,
                f"{100 * row.gain:+.2f}",
                color=ink,
                ha="right",
                va="center",
                fontsize=11,
                weight="bold",
            )
    fig.text(
        0.036,
        0.07,
        "每池 15 份題單，正值代表分階段分工較準。右圖固定淘汰流程，只改變最後是否按領域分工。",
        color=grey,
        fontsize=11,
    )
    fig.savefig(REPORT / "paired_effects.png", dpi=165)


if __name__ == "__main__":
    plot()
