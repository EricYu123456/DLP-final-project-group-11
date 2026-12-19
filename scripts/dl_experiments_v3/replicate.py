"""Replay the frozen hybrid rule on the previous test and development partitions."""

import numpy as np
import pandas as pd
from hybrid import REPORT, STUDY_PLANS, load_mixed, predict, setup, summarize
from local_fit import ART, learn
from threadpoolctl import threadpool_limits
from transfer_tie import Protocol, load_data, stems


def new_panels(p, seeds):
    dev = p.parts["development"]
    panels = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        panel = np.concatenate(
            [rng.choice(dev[p.dom[dev] == d], 40, replace=False) for d in range(5)]
        )
        panels.append(p.ids[panel])
    return np.stack(panels)


def prepare():
    p = Protocol()
    study, grades, dom, _ = load_data()
    bank = study["bank"]
    q = p.parts["previous_test"]
    dev = p.parts["development"]
    p.check(
        q,
        dev,
        p.study["train"],
        p.study["panels"].ravel(),
        *(p.study[k] for k in ("confirmation", "active", "novel", "coverage")),
    )
    p.check(
        dev,
        p.study["train"],
        p.study["panels"].ravel(),
        *(p.study[k] for k in ("confirmation", "active", "novel", "coverage")),
    )
    ids = p.ids[q]
    seeds = list(range(36001, 36016))
    val = p.models["val"]
    pools = {**study["models"], "validation_13": val}
    assert not np.intersect1d(val, study["models"]["expanded_37"]).size
    assert np.isfinite(
        grades[np.ix_(np.r_[val, study["models"]["expanded_37"]], p.ids[np.r_[dev, q]])]
    ).all()
    panels = new_panels(p, seeds)
    probes = np.unique(np.r_[panels.ravel(), np.ravel(study["panels"])])
    assert not np.intersect1d(bank, np.r_[probes, ids]).size
    x = stems(np.r_[probes, ids], "development_previous.npz")
    prob = predict(load_mixed(), x[-len(ids) :]).astype(float)
    prob /= prob.sum(1, keepdims=True)
    training = np.load(ART / "text_stem.npy")[: len(bank)]
    feats = learn(
        np.vstack([training, x]),
        grades[np.ix_(study["training_models"], bank)],
        dom[bank],
    )
    return (
        (
            study,
            grades,
            dom,
            probes,
            feats,
            None,
            ids,
            np.repeat("previous_test", len(ids)),
        ),
        prob,
        pools,
        panels,
        seeds,
    )


def main():
    data, prob, pools, panels, seeds = prepare()
    base = data[0]
    rows = []
    for pool, roster in pools.items():
        plan = STUDY_PLANS[len(roster)]
        for source in (
            ("development", "original") if len(roster) == 37 else ("development",)
        ):
            study = dict(
                base,
                models={"expanded_37" if len(roster) == 37 else "audited_13": roster},
            )
            if source == "development":
                study.update(panels=panels, seeds=seeds)
            unique = np.unique(study["panels"])
            row = summarize((study, *data[1:]), plan, prob, source)[0]
            row.update(
                pool=pool,
                unique_probes=len(unique),
                by_domain=" ".join(map(str, np.bincount(data[2][unique]))),
                classification=(prob.argmax(1) == data[2][data[6]]).mean(),
            )
            rows.append(row)
            print(pool, source, row["hybrid"], row["single_gain"], flush=True)
    pd.DataFrame(rows).to_csv(
        REPORT / "replicate.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        main()
