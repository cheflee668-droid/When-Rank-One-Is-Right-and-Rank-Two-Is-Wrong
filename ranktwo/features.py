"""Small reference implementations for applying the protocol to new embeddings."""

import numpy as np


def paired_scores(images, captions):
    """Dot products for [pair, 2, D] and [pair, 2, 2, D] unit vectors."""
    x, t = np.asarray(images), np.asarray(captions)
    if x.ndim != 3 or x.shape[1] != 2 or t.shape != (len(x), 2, 2, x.shape[-1]):
        raise ValueError("Use two images and two caption wordings per image.")
    return np.einsum("bid,bjkd->bijk", x, t)


def is_bias(bank_scores, beta):
    """Log-mean-exp offset over background images in the first dimension."""
    x = np.asarray(bank_scores, dtype=float)
    if beta <= 0 or not np.isfinite(beta) or len(x) == 0:
        raise ValueError("Provide a positive scale and at least one background image.")
    return (np.logaddexp.reduce(beta * x, axis=0) - np.log(len(x))) / beta


def tied_is(scores, bias):
    """Tie the offsets for two opposing captions from the same wording."""
    x, b = np.asarray(scores), np.asarray(bias)
    if x.shape[-3:] != (2, 2, 2) or b.shape != x.shape[:-3] + (2, 2):
        raise ValueError("Use one bias per caption owner and wording.")
    return x - b.mean(axis=-2, keepdims=True)[..., None, :, :]


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def shortlist(queries, texts, bank, counts, depth=20, chunk=80):
    """Build Bank and Context features on a new gallery.

    All inputs are unit vectors. Texts are grouped in image order. The bank
    contains background image vectors. Return features, relevance, ranks and
    caption indices. Stable sorting resolves ties in input order.
    """
    x, y, bank, counts = map(np.asarray, (queries, texts, bank, counts))
    if any(z.ndim != 2 or z.shape[-1] != x.shape[-1] for z in (x, y, bank)):
        raise ValueError("Use matrices with a shared embedding dimension.")
    if (len(counts) != len(x) or counts.sum() != len(y) or counts.dtype.kind not in "iu"
            or np.any(counts < 1)):
        raise ValueError("Counts must group all texts by query.")
    if len(bank) < 10 or not 5 <= depth <= len(y) or chunk < 1:
        raise ValueError("Use 10+ background images, 5+ candidates and a positive chunk size.")
    owner = np.repeat(np.arange(len(x)), counts)
    profile = bank @ y.T
    mean = profile.mean(axis=0)
    top = np.partition(profile, -10, axis=0)[-10:]
    stats = np.stack([mean, profile.std(axis=0), top.mean(axis=0), top.max(axis=0)], axis=-1)
    norm = _unit((profile - mean).T)
    ranks = np.empty(len(y), dtype=int)
    ids, features = [], []
    for start in range(0, len(x), chunk):
        scores = x[start:start + chunk] @ y.T
        order = np.argsort(-scores, axis=1, kind="stable")
        rows, cols = np.where(owner[order] == np.arange(start, start + len(scores))[:, None])
        ranks[order[rows, cols]] = cols + 1
        idx = order[:, :depth]
        ids.append(idx)
        candidates = y[idx]
        gram = candidates @ candidates[:, :5].transpose(0, 2, 1)
        association = (norm[idx] * norm[idx[:, :1]]).sum(axis=-1)
        support = gram.sum(axis=-1)
        support[:, :5] -= np.diagonal(gram[:, :5], axis1=1, axis2=2)
        support[:, :5] /= 4
        support[:, 5:] /= 5
        context = np.stack([gram[:, :, 0], association, support], axis=-1)
        raw = np.take_along_axis(scores, idx, axis=1)
        features.append(np.concatenate([raw[..., None], stats[idx], context], axis=2))
    idx = np.concatenate(ids)
    return np.concatenate(features), owner[idx] == np.arange(len(x))[:, None], ranks, idx
