"""Metrics shared by the paired and full-gallery experiments."""

from itertools import combinations

import numpy as np


def _check(scores):
    x = np.asarray(scores)
    if x.shape[-3:] != (2, 2, 2) or not np.isfinite(x).all():
        raise ValueError("Expected finite scores [..., image, caption owner, wording] with trailing 2x2x2.")
    return x


def positive_negative(scores):
    """Index rows A/B against their own and the other image's caption."""
    x = _check(scores)
    rows = np.arange(2)
    return x[..., rows, rows, :], x[..., rows, 1 - rows, :]


def decisions(scores, reverse=None):
    """Return Separate, Joint and the eight original binary decisions.

    A second score array can supply the reverse direction for methods
    such as dynamic inverted softmax. The axis order stays the same.
    Ties fail all strict comparisons.
    """
    p, n = positive_negative(scores)
    if reverse is None:
        rp, rn = p, n
    else:
        rp, rn = positive_negative(reverse)
        if rp.shape != p.shape:
            raise ValueError("Both score arrays must have identical shapes.")
    row = p > n
    column = rp > rn[..., ::-1, :]
    separate = (row & column).all(axis=(-1, -2))
    joint = separate & (p > n[..., ::-1]).all(axis=(-1, -2))
    original = np.concatenate([row, column], axis=-1).reshape(*separate.shape, 8)
    return separate, joint, original


def midpoint(scores):
    """Halfway between the middle two of four scores, for each wording."""
    x = _check(scores)
    ordered = np.sort(x.reshape(*x.shape[:-3], 4, 2), axis=-2)
    return ordered[..., 1:3, :].mean(axis=-2)


def shift_interval(scores):
    """Open interval for adding one shared offset to the second block.

    For a separately solved pair any interior point gives joint success.
    A shift cannot repair a failed within-wording comparison.
    """
    p, n = positive_negative(scores)
    low = (n[..., 0] - p[..., 1]).max(axis=-1)
    high = (p[..., 0] - n[..., 1]).min(axis=-1)
    return low, high


def survivor_mask(own, rival, reverse_rival):
    """Eligibility and joint retention over all two-slot human-caption merges."""
    own, rival, reverse_rival = map(np.asarray, (own, rival, reverse_rival))
    if own.ndim != 2 or own.shape != rival.shape or own.shape != reverse_rival.shape:
        raise ValueError("Expected three aligned [photo, slot] score arrays.")
    if own.shape[1] < 2:
        raise ValueError("A merge needs at least two slots.")
    ok = (own > rival) & (own > reverse_rival)
    i, j = np.array(list(combinations(range(own.shape[1]), 2))).T
    eligible = ok[:, i] & ok[:, j]
    # A winner must also beat the strongest rival in the other list.
    retained = np.minimum(own[:, i], own[:, j]) > np.maximum(rival[:, i], rival[:, j])
    return eligible, eligible & retained


def gallery_metrics(ranks, counts):
    """Per-query metrics from all 1-based positive ranks, grouped by image.

    Variable numbers of references are supported. Each caption position
    contributes once, even if two captions have identical text.
    """
    ranks, counts = np.asarray(ranks), np.asarray(counts)
    if any(a.ndim != 1 or a.dtype.kind not in 'iu' for a in (ranks, counts)):
        raise ValueError("Ranks and counts must be integer vectors.")
    if not len(counts) or counts.min() < 1 or counts.sum() != len(ranks):
        raise ValueError("Positive counts must partition the ranks.")
    if ranks.min() < 1 or ranks.max() > len(ranks):
        raise ValueError("Rank outside the gallery.")
    counts = counts.astype(np.int64)
    owner = np.arange(len(counts)).repeat(counts)
    r = ranks[np.lexsort((ranks, owner))].astype(np.int64)
    j = np.arange(1, len(r) + 1) - np.repeat(counts.cumsum() - counts, counts)
    if ((j[1:] > 1) & (np.diff(r) == 0)).any():
        raise ValueError("Repeated rank within a query.")

    def by_query(values):
        return np.bincount(owner, weights=values)

    precision = by_query(r <= 2) / 2
    ideal = by_query((j <= 5) / np.log2(j + 1))
    return {
        "I1": by_query(r == 1),
        "P2": precision,
        "MAP": by_query(j / r) / counts,
        "NDCG": by_query((r <= 5) / np.log2(r + 1)) / ideal,
        "RPrec": by_query(r <= counts[owner]) / counts,
        "Both2": (precision == 1).astype(float),
        "hit2": by_query(r == 2),
        "depth35": by_query((r >= 3) & (r <= 5)) / 3,
    }
