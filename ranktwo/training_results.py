"""Check the development search and evaluate the selected adapters."""

import csv
import json
from collections import defaultdict

import numpy as np

from .metrics import decisions, gallery_metrics
from .statistics import clustered, exact

ARMS = ("base", "B", "R12", "P8", "P12", "MP8", "MP12")
SEEDS = (69011, 69012, 69013)
RATES = (6e-5, 2.2e-4, 6.5e-4)


def audit_grid(path):
    """Verify the training budget and reproduce all choices from development scores."""
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            name = ("M" if r["head"] == "mlp" else "") + r["arm"]
            if int(r["steps"]) != 64 or float(r["lr"]) != RATES[int(r["h"])]:
                raise ValueError(f"Unexpected training setting for {name}")
            np.testing.assert_allclose(np.mean(json.loads(r["dev"])), float(r["avg"]), atol=1e-6)
            groups[r["e"], name].append(r)
    choices = {}
    for key, rows in groups.items():
        first = [r for r in rows if int(r["seed"]) == SEEDS[0]]
        if sorted(int(r["h"]) for r in first) != [0, 1, 2]:
            raise ValueError(f"Incomplete search for {key}")
        best = max(first, key=lambda r: (float(r["avg"]), -int(r["h"])))["h"]
        selected = [r for r in rows if r["h"] == best]
        if len(rows) != 5 or sorted(int(r["seed"]) for r in selected) != list(SEEDS):
            raise ValueError(f"Seed mismatch for {key}")
        if any((r["chosen"] == "True") != (r["h"] == best) for r in rows):
            raise ValueError(f"Development choice mismatch for {key}")
        choices[key] = int(best)
    return choices


def retention(baseline, current):
    orig, both = baseline
    eligible, kept = current
    return dict(
        eligible=eligible.sum(), merge=100 * (eligible & ~kept).sum() / eligible.sum(),
        fixed=100 * (orig & ~kept).sum() / orig.sum(),
        retention=100 * (both & kept).sum() / both.sum(),
        repaired=(orig & ~both & kept).sum(), dropped=(both & ~kept).sum(),
    )


def evaluate(data, matrix, meta):
    """Return per-seed rows, means with sample SDs and the 5 planned contrasts."""
    frozen_sep, frozen_joint, _ = decisions(matrix)
    scores, runs, summary, tests = {}, [], [], []
    outside = meta["outside"]
    for arm in ARMS:
        observations = []
        joint_flags = []
        for seed in ([0] if arm == "base" else SEEDS):
            tag = arm if seed == 0 else arm + str(seed)
            s, j, _ = decisions(matrix if seed == 0 else data[tag + "_mat"])
            joint_flags.append(j.astype(int))
            row = dict(
                joint=100 * j.mean(), sep=100 * s.mean(),
                outside=100 * j[outside].mean(), inside=100 * j[~outside].mean(),
                repair=(frozen_sep & ~frozen_joint & j).sum(), lost=(frozen_joint & ~j).sum(),
                other=(~frozen_sep & j).sum(),
            )
            for k in ("C5K", "F1K", "natural"):
                stem = f"{tag}_{k}"
                m = gallery_metrics(data[stem + "_r"], data[k + "_counts"])
                for metric in ("I1", "P2", "MAP", "NDCG", "Both2"):
                    row[k + metric] = 100 * m[metric].mean()
                if k != "natural":
                    changes = retention(data[f"base_{k}_state"], data[stem + "_state"])
                    row.update({k + key: v for key, v in changes.items()})
            row["scITT"] = 100 * data[tag + "_sc"].all(axis=1).mean()
            observations.append(row)
            runs.append(dict(m=arm, seed=seed, **row))
        scores[arm] = np.stack(joint_flags)
        avg = {"m": arm}
        for key in observations[0]:
            values = [record[key] for record in observations]
            avg[key] = np.mean(values)
            avg[key + "_sd"] = np.std(values, ddof=1) if len(values) > 1 else 0
        summary.append(avg)

    for method, references in (("P12", ("base", "B", "R12", "P8")), ("MP12", ("MP8",))):
        for ref in references:
            delta = (scores[method] - scores[ref]).sum(axis=0)
            prob = exact(clustered(delta, meta["component"]))
            tests.append(dict(m=method, ref=ref, delta=100 * delta.mean() / len(SEEDS),
                              p=prob, adj=min(1, 20 * prob)))
    return runs, summary, tests
