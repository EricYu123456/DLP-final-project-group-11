"""Question group boundaries and cell-level access to the prepared strict grades."""

import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
BASE = ROOT / "artifacts/capability_routing"
CONF = BASE / "confirmation"
RELEASE = BASE / "release_confirmation/coverage"
ARCHIVE = ROOT / "data/processed/embedllm.npz"
OUT = ROOT / "artifacts/dl_extensions"
REPORT = ROOT / "reports/dl_extensions"
SEEDS = (11, 23, 37)
BUDGETS = (20, 40, 60, 100, 120, 200)


def setup(device):
    if device != "cuda" or "5070 Ti" not in torch.cuda.get_device_name():
        raise RuntimeError("These experiments require the RTX 5070 Ti.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.mha.set_fastpath_enabled(False)
    OUT.mkdir(parents=True, exist_ok=True)


class Protocol:
    """Reconstruct the exact audited order from saved source IDs, without loading labels."""

    def __init__(self):
        split = json.loads((ROOT / "artifacts/main_v2/split.json").read_text())
        self.models = {p: np.array(split[p + "_model_ids"]) for p in ("train", "val", "test")}
        tr, va, te = self.models.values()
        assert [len(tr), len(va), len(te)] == [62, 13, 13]
        assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)
        with (ROOT / "data/metadata/model_families.csv").open(encoding="utf-8-sig", newline="") as f:
            excluded = {
                int(row["model_id"]) for row in csv.DictReader(f) if row["inclusion"] == "exclude"
            }
        assert len(excluded) == 24 and excluded.isdisjoint(np.r_[tr, va, te])
        self.ids = np.empty(sum(len(split[p + "_items"]) for p in self.models), int)
        for part in self.models:
            self.ids[split[part + "_items"]] = split[part + "_prompt_ids"]
        with np.load(ARCHIVE) as f:
            assert np.array_equal(f["prompt_ids"], np.arange(len(f["prompt_ids"])))
            assert np.array_equal(f["model_ids"], np.arange(112))
            groups = f["group_ids"]
            self.group = groups[self.ids]
            self.dom = np.unique(f["benchmark_ids"][self.ids], return_inverse=True)[1]
            self.x = f["embeddings"][self.ids]
        with np.load(CONF / "questions.npz") as f:
            self.parts = dict(f)
        with np.load(CONF / "nominal-replication/study.npz") as f:
            self.study = dict(f)
        with (
            np.load(RELEASE / "panels.npz") as p,
            np.load(RELEASE / "reserve.npz") as r,
            np.load(BASE / "release112/original.npz") as official,
        ):
            self.release_held = np.unique(
                np.concatenate(
                    [
                        groups[p["coverage"]].ravel(),
                        groups[p["control"]].ravel(),
                        r["groups"],
                        groups[r["prompt_ids"]],
                        groups[official["prompt_ids"]],
                    ]
                )
            )
        assert len(np.unique(self.group)) == len(self.ids)
        self.check(
            self.parts["training"],
            self.parts["development"],
            self.parts["confirmation"],
            self.parts["previous_test"],
        )
        self.check(self.parts["development"], self.parts["confirmation"], self.parts["previous_test"])

    def check(self, train, *held):
        assert set(self.group[train]).isdisjoint(self.group[np.concatenate(held).ravel()])

    def bank(self, track):
        train = self.parts["training"]
        if track == "study":
            bank = self.study["train"]
            panels = self.study["panels"].ravel()
            train = bank[~np.isin(self.group[bank], self.group[panels])]
            self.check(
                train, panels, *(self.study[k] for k in ("confirmation", "novel", "active", "coverage"))
            )
        elif track == "release":
            train = train[~np.isin(self.group[train], self.release_held)]
            assert set(self.group[train]).isdisjoint(self.release_held)
        elif track != "main":
            raise ValueError(track)
        return train

    def development(self, track):
        dev = self.parts["development"]
        return dev[~np.isin(self.group[dev], self.release_held)] if track == "release" else dev

    def support(self, track, seed):
        if track == "main":
            return self.parts[f"balanced_{seed}"]
        bank = self.bank(track)
        rng = np.random.default_rng(seed)
        by_domain = [rng.permutation(bank[self.dom[bank] == d]) for d in range(5)]
        # Cycle through nonempty strata without repeating a rare question.
        return np.array([rows[i] for i in range(200) for rows in by_domain if i < len(rows)])[:200]

    def training_grades(self, track):
        return strict_cells(self.models["train"], self.ids[self.bank(track)])

    def validation_grades(self, track, seed):
        pos = np.r_[self.support(track, seed), self.development(track)]
        grades = strict_cells(self.models["val"], self.ids[pos])
        return grades[:, :200], grades[:, 200:]


def npy_cells(path, key, rows, ids):
    """Read only requested NPY cell ranges. The NPZ member is never materialized."""
    unique, inverse = np.unique(ids, return_inverse=True)
    runs = np.split(np.arange(len(unique)), np.flatnonzero(np.diff(unique) != 1) + 1)
    with ZipFile(path) as z, z.open(key + ".npy") as member:
        assert np.lib.format.read_magic(member) == (1, 0)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
        assert not fortran
        values = np.empty((len(rows), len(unique)), dtype)
        offset = member.tell()
        for i in np.argsort(rows):
            for run in runs:
                member.seek(offset + (int(rows[i]) * shape[-1] + int(unique[run[0]])) * dtype.itemsize)
                values[i, run[0] : run[-1] + 1] = np.frombuffer(
                    member.read(len(run) * dtype.itemsize), dtype
                )
    return values[:, inverse]


def strict_cells(models, ids):
    result = npy_cells(ARCHIVE, "strict_labels", models, ids)
    assert np.isfinite(result).all()
    return result


def balanced_accuracy(scores, labels, domains):
    correct = labels.gather(0, scores.argmax(0, keepdim=True)).flatten()
    return torch.stack([correct[domains == i].mean() for i in domains.unique()]).mean()


def comparison(hit, base, dom, group):
    from evaluate_capability_router import benchmark_means, paired_gain
    from replicate_release_panels import two_way_interval

    if len(hit) != 15:
        return paired_gain(hit, base, dom)
    diff = hit - base
    macro = benchmark_means(diff, dom).mean(1)
    ci = two_way_interval(diff, dom, group)
    return dict(
        macro_gain=macro.mean(),
        micro_gain=diff.mean(),
        positive_seed_count=int((macro > 0).sum()),
        **{f"{m}_ci_{s}": ci[f"{m}_{s}"] for m in ("macro", "micro") for s in ("low", "high")},
    )


def interval(hit, dom, group):
    stats = comparison(hit, np.zeros_like(hit), dom, group)
    return {f"{m}_{s}": stats[f"{m}_ci_{s}"] for m in ("macro", "micro") for s in ("low", "high")}
