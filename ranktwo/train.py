"""Optional PyTorch adapter training from normalized image and text embeddings."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .training_results import RATES, SEEDS


def schedule(seed, n_images=16384, n_pairs=281, steps=64, batch=1024, pairs_per_step=48):
    """One shared stream for all losses, including the paired example order."""
    generator = torch.Generator().manual_seed(seed)

    def shuffled(size, take):
        cycles = math.ceil(steps * take / size)
        values = torch.cat([torch.randperm(size, generator=generator) for _ in range(cycles)])
        return values[:steps * take].reshape(steps, take)

    images = shuffled(n_images, batch)
    pairs = shuffled(n_pairs, pairs_per_step)
    forms = torch.rand(steps, pairs_per_step, 4, generator=generator).argsort(-1)[..., :2]
    return images, pairs, forms.contiguous()


def fingerprint(plan):
    return hashlib.sha256(b"".join(x.cpu().numpy().tobytes() for x in plan)).hexdigest()


def adapt(z, weights):
    """An additive, identity-initialized map for one modality."""
    if weights.ndim == 2:
        delta = z @ weights
    else:
        hidden = F.gelu((z @ weights[0]) * math.sqrt(z.shape[-1]))
        delta = (hidden @ weights[1].T) / math.sqrt(weights.shape[-1])
    return F.normalize(z + delta, dim=-1)


def initialize(dim, head, seed, device):
    if head == "lin":
        w = torch.zeros(2, dim, dim)
    elif head == "mlp":
        w = torch.zeros(2, 2, dim, 128)
        g = torch.Generator().manual_seed(seed)
        w[:, 0] = torch.randn((2, dim, 128), generator=g) / math.sqrt(dim)
    else:
        raise ValueError(head)
    return w.to(device).requires_grad_(True)


def reference_loss(images, texts, temperature=.035):
    """Five positives per image. Other positives never serve as negatives."""
    n = len(images)
    index = torch.arange(n, device=images.device)
    owner = index.repeat_interleave(5)
    logits = (images @ texts.flatten(0, 1).T) / temperature
    good = logits.unflatten(1, (n, 5))[index, index]
    negative = logits.masked_fill(index[:, None] == owner, -torch.inf).logsumexp(-1)
    return .5 * (F.softplus(negative[:, None] - good).mean() + F.cross_entropy(logits.T, owner))


def margins(images, texts, count):
    """Eight within-wording decisions and optionally four cross-wording decisions."""
    if count not in (8, 12):
        raise ValueError("Expected 8 or 12 pairwise comparisons.")
    scores = (images @ texts.flatten(1, 2).transpose(-1, -2)).unflatten(-1, (2, 2))
    i = torch.arange(2, device=scores.device)
    p, n = scores[:, i, i], scores[:, i, 1 - i]
    parts = [p - n, p - n.flip(1)]
    if count == 12:
        parts.append(p - n.flip(2))
    return torch.cat(parts, dim=2)


def fit(data, head, arm, seed, lr, plan=None):
    """Run a single trial. The final update defines the checkpoint."""
    if arm not in ("B", "R12", "P8", "P12"):
        raise ValueError(arm)
    x, y, ids, caption = data
    dim = x.shape[-1]
    w = initialize(dim, head, seed, x.device)
    optimizer = torch.optim.AdamW([w], lr=lr, weight_decay=.01, fused=x.is_cuda)
    if plan is None:
        plan = schedule(seed)
    steps = len(plan[0])
    for j, (b, c, form) in enumerate(zip(*(a.to(x.device) for a in plan)), 1):
        factor = min(1, j / 8) * (.1 + .9 * math.cos(.5 * math.pi * j / steps) ** 2)
        optimizer.param_groups[0]["lr"] = lr * factor
        optimizer.zero_grad(set_to_none=True)
        common = reference_loss(adapt(x[b], w[0]), adapt(y[b].flatten(0, 1), w[1]).view(len(b), 5, dim))
        pair_ids = ids[c]
        image = adapt(x[pair_ids], w[0])
        available = y[pair_ids] if arm == "R12" else caption[c]
        selected = available.gather(2, form[:, None, :, None].expand(-1, 2, -1, dim))
        text = adapt(selected, w[1])
        auxiliary = F.softplus(-margins(image, text, 8 if arm == "P8" else 12) / .035).mean()
        loss = common + (0. if arm == "B" else .125) * auxiliary
        loss.backward()
        optimizer.step()
    if not torch.isfinite(w).all():
        raise FloatingPointError("Non-finite adapter")
    return w.detach()


@torch.no_grad()
def measure(weights, development):
    x, y, dx, dy = development
    scores = adapt(x, weights[0]) @ adapt(y.flatten(0, 1), weights[1]).T
    i = torch.arange(len(x), device=x.device)
    p2 = (scores.topk(2, dim=1).indices // 5 == i[:, None]).float().mean()
    t1 = (scores.argmax(0) == i.repeat_interleave(5)).float().mean()
    comparisons = margins(adapt(dx, weights[0]), adapt(dy, weights[1]), 12)
    joint = (comparisons > 0).flatten(1).all(1).float().mean()
    return [round(100 * float(v), 7) for v in (p2, t1, joint)]


def load_inputs(path, device):
    with np.load(path, allow_pickle=False) as archive:
        dim = archive["images"].shape[-1]
        required = {
            "images": (16384, dim), "texts": (16384, 5, dim),
            "pairs": (281, 2), "parallel": (281, 2, 4, dim),
            "dev_images": (1536, dim), "dev_texts": (1536, 5, dim),
            "dev_pair_images": (114, 2, dim), "dev_pair_texts": (114, 2, 2, dim),
        }
        arrays = []
        for name, expected in required.items():
            x = archive[name]
            if x.shape != expected or not np.isfinite(x).all():
                raise ValueError(f"{name} must be finite with shape {expected}")
            if name == "pairs":
                if x.dtype.kind not in "iu" or x.min() < 0 or x.max() >= 16384 or (x[:, 0] == x[:, 1]).any():
                    raise ValueError("Pairs require two distinct zero-based training image indices.")
                x = x.astype(np.int64)
            else:
                x = x.astype(np.float32, copy=False)
                if not np.allclose(np.linalg.norm(x, axis=-1), 1., atol=.01):
                    raise ValueError(f"Expected unit vectors in {name}")
            arrays.append(torch.from_numpy(x).to(device))
    return arrays[:4], arrays[4:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--head", choices=["lin", "mlp"], default="lin")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    train, dev = load_inputs(args.features, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    arms = ("B", "R12", "P8", "P12") if args.head == "lin" else ("P8", "P12")
    trials, choices = [], {}

    def trial(arm, seed, h):
        plan = schedule(seed)
        weights = fit(train, args.head, arm, seed, RATES[h], plan)
        metrics = measure(weights, dev)
        row = dict(arm=arm, seed=seed, h=h, lr=RATES[h], head=args.head, dev=metrics,
                   avg=sum(metrics) / 3, schedule=fingerprint(plan), steps=len(plan[0]))
        trials.append(row)
        print(json.dumps(row), flush=True)
        return row["avg"], weights.cpu()

    for arm in arms:
        scores = [trial(arm, SEEDS[0], h) for h in range(len(RATES))]
        h = max(range(len(scores)), key=lambda j: (scores[j][0], -j))
        choices[arm] = h
        torch.save(scores[h][1], args.out / f"{arm}_{SEEDS[0]}.pt")
        del scores
        for seed in SEEDS[1:]:
            _, weights = trial(arm, seed, h)
            torch.save(weights, args.out / f"{arm}_{seed}.pt")
    log = json.dumps(dict(choices=choices, trials=trials), indent=2)
    (args.out / "trials.json").write_text(log + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
