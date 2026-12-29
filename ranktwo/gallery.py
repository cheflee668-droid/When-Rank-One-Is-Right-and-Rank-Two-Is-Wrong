"""Pairwise calibration and full-gallery metrics from frozen rankings."""

import numpy as np

from .metrics import gallery_metrics
from .statistics import paired


def fit_bank(folds, columns=5, include_first=False, bank="", penalty=0.01):
    """Fit a regularized logistic model on comparisons within a query.

    Out-of-fold calibration features and judgments are disjoint from test
    lists. The locked policy fits only positions 2 through 20.
    """
    start = 0 if include_first else 1
    contrasts = []
    for fold in ("0", "1"):
        x = folds[bank + "f" + fold][:, start:, :columns].astype(float)
        relevant = folds[bank + "v" + fold][:, start:].astype(bool)
        row, pos, neg = np.where(relevant[:, :, None] & ~relevant[:, None, :])
        contrasts.append(x[row, pos] - x[row, neg])
    d = np.concatenate(contrasts)
    if not len(d) or not np.isfinite(d).all():
        raise ValueError("Calibration needs finite contrasts between positives and negatives.")
    scale = np.sqrt(np.mean(d * d, axis=0))
    if (scale == 0).any():
        raise ValueError("Remove constant columns before fitting.")
    d /= scale
    w = np.zeros(columns)
    for _ in range(40):
        prob = np.exp(-np.logaddexp(0, d @ w))
        grad = -d.T @ prob / len(d) + penalty * w
        hess = d.T @ ((prob * (1 - prob))[:, None] * d) / len(d) + penalty * np.eye(columns)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-9:
            return w / scale
    raise RuntimeError("Calibration did not converge.")


def fit_variants(folds):
    return {
        "Bank": fit_bank(folds),
        "Refit": fit_bank(folds, include_first=True),
        "Context": fit_bank(folds, columns=8),
        "skew": fit_bank(folds, bank="skew"),
        "bal": fit_bank(folds, bank="bal"),
    }


def rerank(ranks, counts, scores, lock=True):
    """Update positive ranks after sorting the shortlist. Preserve the tail."""
    scores = np.asarray(scores)
    counts = np.asarray(counts)
    r = np.array(ranks, copy=True)
    if scores.ndim != 2 or len(scores) != len(counts) or not np.isfinite(scores).all():
        raise ValueError("Supply one finite shortlist per query.")
    if counts.sum() != len(r) or np.any(r < 1):
        raise ValueError("Positive ranks start at one and must match the counts.")
    first = int(lock)
    order = np.argsort(-scores[:, first:], axis=1, kind="stable") + first
    if lock:
        order = np.column_stack([np.zeros(len(counts), dtype=int), order])
    inverse = np.argsort(order, axis=1)
    query = np.repeat(np.arange(len(counts)), counts)
    inside = r <= scores.shape[1]
    r[inside] = 1 + inverse[query[inside], r[inside].astype(int) - 1]
    return r


def methods(data, weights):
    counts, raw = data["counts"], data["raw_r"]
    owner = np.repeat(np.arange(len(counts)), counts)
    yield "Raw", raw
    yield "IS", data["is_r"]
    yield "Lock", data["lock_r"]
    yield "DIS", np.where(data["dynamic"][owner], data["is_r"], raw)
    yield "CSLS", data["csls_r"]
    features = data["features"].astype(float)
    for label in ("Bank", "Free", "Refit", "Context", "skew", "bal"):
        w = weights["Bank" if label == "Free" else label]
        x = data[label].astype(float) if label in ("skew", "bal") else features
        yield label, rerank(raw, counts, x[:, :, :len(w)] @ w, label not in ("Free", "Refit"))
    for name, locked in (("BLIP", False), ("BLIP-lock", True)):
        yield name, rerank(raw, counts, data["blip"], locked)


def gallery(data, weights):
    base = gallery_metrics(data["raw_r"], data["counts"])
    for name, ranks in methods(data, weights):
        scores = gallery_metrics(ranks, data["counts"])
        change = scores["I1"] - base["I1"]
        if name in ("Bank", "Context", "skew", "bal", "BLIP-lock"):
            np.testing.assert_array_equal(scores["I1"], base["I1"])
        delta = 2 * (scores["P2"] - base["P2"])
        yield dict(m=name, **{key: 100 * val.mean() for key, val in scores.items()},
                   up=(change > 0).sum(), down=(change < 0).sum(),
                   adj=min(1, 8 * paired(delta)) if name == "Bank" else "")


def fresh(data, w):
    counts, raw = data["counts"], data["raw_r"]
    bank = rerank(raw, counts, data["features"].astype(float) @ w)
    rows = {k: gallery_metrics(r, counts) for k, r in (("raw", raw), ("bank", bank))}
    np.testing.assert_array_equal(rows["raw"]["I1"], rows["bank"]["I1"])
    delta = 2 * (rows["bank"]["P2"] - rows["raw"]["P2"])
    prob = paired(delta)
    return dict(
        **{m + "_" + k: 100 * v[k].mean() for m, v in rows.items() for k in ("I1", "P2", "MAP", "NDCG")},
        gain=50 * delta.mean(), wins=(delta > 0).sum(), lost=(delta < 0).sum(),
        p=prob, adj=min(1, 4 * prob),
    )
