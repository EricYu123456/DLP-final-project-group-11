"""Separate within-domain neural tie resolution from cross-domain overrides."""

import argparse

import numpy as np
import pandas as pd
from mixed_text import load_mixed, predict
from replay_stem_cpu import run
from threadpoolctl import threadpool_limits
from transfer_tie import (
    LATE,
    REPORT,
    STUDY_PLANS,
    bootstrap,
    records,
    setup,
)


def summarize(data, plan, p, name):
    *_, ids, split = data
    labels = data[2][ids]
    hits, stats = zip(*run(data, plan, p))
    hits = np.stack(hits, 1)
    stats = np.mean(stats, 0)
    rows = []
    for s in np.unique(split):
        mask = split == s
        part = hits[:, :, mask]
        _, draws = bootstrap(part, labels[mask], np.arange(mask.sum()))
        row = dict(schedule=name, split=s, questions=mask.sum(), hybrid=part[3].mean())
        for key, z in zip(
            ("override", "tied_gain", "unique_gain", "saved", "lost"), stats
        ):
            row[key] = z[mask].mean()
        for i, method in enumerate(
            (
                "hard",
                "net",
                "override_only",
                "hybrid",
                "adjusted",
                "single",
                "shuffle_both",
            )
        ):
            if i == 3:
                continue
            lo, hi = np.quantile(draws[3] - draws[i], [0.025, 0.975])
            row.update(
                {
                    method: part[i].mean(),
                    method + "_gain": (part[3] - part[i]).mean(),
                    method + "_low": lo,
                    method + "_high": hi,
                }
            )
        assert np.isclose(row["net_gain"], row["tied_gain"] + row["unique_gain"])
        row["wrong_gain"] = ((part[3] - part[1]) * (p.argmax(1) != labels)[mask]).mean()
        rows.append(row)
    return rows


def main(export_only=False):
    data = records()
    p = predict(load_mixed(), data[4]["mpnet"][-len(data[6]) :]).astype(float)
    p /= p.sum(1, keepdims=True)
    if export_only:
        probes, features, ids, split = data[3], data[4]["neural"], data[6], data[7]
        mask = split == "confirmation"
        for role, items, z in (
            ("probes", probes, features[: len(probes)]),
            ("queries", ids[mask], features[len(probes) :][mask]),
        ):
            frame = pd.DataFrame(z, index=items, columns=["z0", "z1", "z2", "z3"])
            if role == "queries":
                frame[["p0", "p1", "p2", "p3", "p4"]] = p[mask]
            frame.to_csv(REPORT / f"stem_{role}.csv", index_label="prompt_id")
        return
    rows = []
    for name, plan in (("original", STUDY_PLANS[37]), ("late", LATE)):
        rows.extend(summarize(data, plan, p, name))
        print(name, [(r["split"], r["hybrid"]) for r in rows[-4:]], flush=True)
    pd.DataFrame(rows).to_csv(REPORT / "hybrid.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-only", action="store_true")
    setup("cuda")
    with threadpool_limits(limits=2):
        main(parser.parse_args().export_only)
