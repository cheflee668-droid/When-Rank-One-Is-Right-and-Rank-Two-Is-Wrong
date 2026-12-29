"""Paired-image diagnostics and controlled score interventions."""

from itertools import combinations, permutations, product
from math import lcm

import numpy as np

from .metrics import decisions, midpoint, positive_negative, shift_interval
from .statistics import clustered, exact, paired


def exchangeable():
    """Enumerate the complete strict-order reference for eight scores."""
    scores = np.array(list(permutations(range(8)))).reshape(-1, 2, 2, 2)
    sep, joint, _ = decisions(scores)
    return len(scores), sep.sum(), joint.sum(), (sep & ~joint).sum()


def margin_null(scores, bins=3, draws=30_000, seed=69011):
    """Reassign signed block gaps within joint margin strata.

    Each recipient keeps both centered score blocks. Only their relative
    level changes. The exact conditional expectation uses all donors.
    The sampled interval uses one permutation per stratum and draw.
    """
    separate, joint, _ = decisions(scores)
    x = np.asarray(scores, dtype=float)[separate]
    if len(x) == 0 or bins < 1 or draws < 1:
        raise ValueError("The null needs eligible pairs, positive bins and draws.")
    fail = ~joint[separate]
    lo, hi = shift_interval(x)
    centers = midpoint(x)
    gap = centers[:, 0] - centers[:, 1]
    p, n = positive_negative(x)
    margins = p.min(axis=1) - n.max(axis=1)
    strata = np.zeros(len(x), dtype=int)
    for margin in margins.T:
        cuts = np.quantile(margin, np.arange(1, bins) / bins)
        strata = bins * strata + np.searchsorted(cuts, margin, side="right")

    rng = np.random.default_rng(seed)
    expected = np.empty(len(x))
    totals = np.zeros(draws, dtype=int)
    for group in np.unique(strata):
        ids = np.flatnonzero(strata == group)
        delta = gap[ids, None] - gap[ids]
        errors = (delta <= lo[ids, None]) | (delta >= hi[ids, None])
        np.testing.assert_array_equal(errors.diagonal(), fail[ids])
        expected[ids] = errors.mean(axis=1)
        # Work in batches for strata with many donors.
        index = np.arange(len(ids))
        for start in range(0, draws, 2048):
            target = totals[start:start + 2048]
            donors = rng.permuted(np.tile(index, (len(target), 1)), axis=1)
            target += errors[index, donors].sum(axis=1)

    swapped = (2 * gap <= lo) | (2 * gap >= hi)
    low, high = np.quantile(totals, [0.025, 0.975]) * 100 / len(x)
    return dict(
        bins=bins, nonempty_strata=len(np.unique(strata)), eligible=len(x),
        fail=fail.sum(), observed_pct=100 * fail.mean(), expected_pct=100 * expected.mean(),
        obs_minus_null_pp=100 * (fail.mean() - expected.mean()),
        ref_low_pct=low, ref_high_pct=high,
        tail_high=(1 + (totals >= fail.sum()).sum()) / (draws + 1),
        tail_low=(1 + (totals <= fail.sum()).sum()) / (draws + 1),
        swap_expectation_pct=50 * (swapped.mean() + fail.mean()),
        original_pass_swap_fail=(~fail & swapped).sum(),
        original_fail_swap_pass=(fail & ~swapped).sum(),
    )


def _designs():
    yield "carrier", [(0, 3)]
    yield "order", [(i, i + 4) for i in range(2, 6)]
    yield "length", [(1, i) for i in range(2, 6)]
    yield "lexicon", [pair for i in (2, 6) for pair in combinations(range(i, i + 4), 2)]
    yield "frequency", [tuple(range(i, i + 4)) for i in (2, 6)]


def _balanced(forms):
    if len(forms) == 2:
        i, j = forms
        return [(i, i), (j, j)], [(i, j), (j, i)]
    high, low = forms[:2], forms[2:]
    matched = list(permutations(high)) + list(permutations(low))
    crossed = list(product(high, low)) + list(product(low, high))
    return matched, crossed


def wording_effects(scores, meta):
    """Match the marginal distributions of both blocks under every contrast."""
    positive, negative = positive_negative(scores)
    valid = positive.min(axis=2) > negative.max(axis=2)
    loss = ((positive[:, None, :, :, 0] <= negative[None, :, :, :, 1]) |
            (positive[None, :, :, :, 1] <= negative[:, None, :, :, 0])).any(axis=-1)
    for name, trials in _designs():
        sums = np.zeros((2, len(meta["group"])))
        count = np.zeros(sums.shape[1], dtype=int)
        for forms in trials:
            support = meta["eligible"] & valid[list(forms)].all(axis=(0, 2))
            for row, cells in enumerate(_balanced(forms)):
                a, b = zip(*cells)
                sums[row, support] += loss[a, b][:, support].mean(axis=0)
            count += support
        used = count > 0
        left, right = sums[:, used] / count[used]
        # Every cell is a multiple of 1/8. Pairs can have different numbers of trials.
        scale = 8 * lcm(*map(int, np.unique(count[used])))
        delta = np.rint((right - left) * scale).astype(np.int64)
        groups = clustered(delta, meta["group"][used])
        prob = exact(groups)
        panels = meta["panel"][used]
        yield dict(
            contrast=name, n_pairs=len(delta), sets=len(groups), nonzero_sets=np.count_nonzero(groups),
            matched_pct=100 * left.mean(), crossed_pct=100 * right.mean(),
            delta_pp=100 * delta.mean() / scale, higher=(delta > 0).sum(),
            lower=(delta < 0).sum(), same=(delta == 0).sum(),
            p=prob, adjusted_p=min(1, prob * (4 if name == "carrier" else 16)),
            **{"panel_" + k: 100 * delta[panels == k].mean() / scale for k in "ABCD"},
        )


def human_captions(data, components):
    """Compare pooling on the same photos with five human references per photo."""
    separate, joint, _ = decisions(data["matrix"])
    for source in ("original", "random"):
        parts = [decisions(data[source][..., [i, j]])[:2] for i, j in combinations(range(5), 2)]
        sep, success = (np.stack(a) for a in zip(*parts))
        fail = sep & ~success
        eligible = sep.any(axis=0)
        rates = fail.sum(axis=0) / np.maximum(1, sep.sum(axis=0))
        result = dict(source=source, n=sep.size, separate=sep.sum(), fail=fail.sum(),
                      pct=100 * fail.sum() / sep.sum(), eligible=eligible.sum(),
                      equal=100 * rates[eligible].mean())
        if source == "original":
            common = separate & eligible
            changes = np.where(common, (~joint).astype(float) - rates, 0)
            prob = paired(clustered(2520 * changes, components))
            result.update(common=common.sum(), controlled=100 * (~joint[common]).mean(),
                          human=100 * rates[common].mean(), p=prob, adj=min(1, 4 * prob))
        yield result


def normalization(data, components):
    """Apply precomputed bank statistics to all four encoders."""
    x = data["matrix"].astype(float)
    sep, joint, correct = decisions(x)
    sd = float(data["sd"])

    def text(key):
        return data["T_" + key][:, None].astype(float)

    def image(key):
        return data["I_" + key][:, :, None, None].astype(float)

    flat = x.reshape(-1, 2, 4)
    apply_text = np.take_along_axis(data["T_act"].reshape(-1, 4), flat.argmax(2), 1)
    apply_image = np.take_along_axis(data["I_act"], flat.argmax(1), 1)
    settings = {"s1": 1 / sd, "b20": 20, "s025": .25 / sd, "s05": .5 / sd,
                "s2": 2 / sd, "s4": 4 / sd}
    for setting, beta in settings.items():
        bias = text(setting)
        methods = {
            "Raw": (x, None),
            "Mean": (x - text("mean"), None),
            "IS": (x - bias, None),
            "DIS": (x - apply_text[:, :, None, None] * bias,
                    x - apply_image.reshape(-1, 1, 2, 2) * image(setting)),
            "CSLS": (2 * x - text("knn") - image("knn"), None),
            "Tied mean": (x - text("mean").mean(axis=2, keepdims=True), None),
            "Tied IS": (x - bias.mean(axis=2, keepdims=True), None),
        }
        for name, args in methods.items():
            if setting not in ("s1", "b20") and name not in ("IS", "Tied IS", "DIS"):
                continue
            s, j, after = decisions(*args)
            if name.startswith("Tied"):
                np.testing.assert_array_equal(correct, after)
            delta = j.astype(int) - joint
            prob = exact(clustered(delta, components))
            adjust = setting == "s1" and name == "Tied IS"
            yield dict(
                method=name, setting=setting, sd=sd, beta=beta, sep=s.sum(), joint=j.sum(),
                net=delta.sum(), repair=(sep & ~joint & j).sum(), other=(~sep & j).sum(),
                lost=(joint & ~j).sum(), broken_sep=(sep & ~s).sum(),
                broken_decisions=(correct & ~after).sum(), p142=prob,
                adj=min(1, prob * 4) if adjust else "",
            )
