"""Regenerate the paper's main numerical tables from the released arrays."""

import argparse
import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from ranktwo import gallery, merge, paired, training_results

ROOT = Path(__file__).resolve().parent
NAMES = {"q": "Qwen", "c": "CLIP", "google": "SigLIP 2", "timm": "PE-Core"}
KEYS = {
    "banks": "encoder method setting", "native_null": "encoder bins",
    "wording_effects": "encoder contrast", "paired_human": "e source",
    "gallery": "e k m", "fresh": "e", "source": "e k mode", "expectation": "e k",
    "runs": "e m seed", "training": "e m", "training_tests": "e m ref",
}


def load(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def calculate(folder):
    """Read only the inputs under data/. Reference tables are checked separately."""
    meta = load(folder / "metadata.npz")
    choices = training_results.audit_grid(folder / "trials.csv")
    expected = {(e, arm) for e in NAMES for arm in training_results.ARMS[1:]}
    if set(choices) != expected:
        raise ValueError("The development search does not cover the specified arms.")
    tables = defaultdict(list)
    if paired.exchangeable() != (40320, 1120, 720, 400):
        raise ArithmeticError("Exchangeability check failed")
    print("Model          Separate  Joint     P@2 change on held-out lists")
    print("                                    one match     random split")
    for e, label in NAMES.items():
        path = folder / e
        x = load(path / "pairs.npz")
        for bins in (3, 1, 2, 4):
            tables["native_null"].append(dict(encoder=label, **paired.margin_null(x["matrix"], bins)))
        for row in paired.wording_effects(x["variants"], meta):
            tables["wording_effects"].append(dict(encoder=label, **row))
        for row in paired.normalization(x, meta["component"]):
            tables["banks"].append(dict(encoder=e, **row))
        for row in paired.human_captions(x, meta["component"]):
            tables["paired_human"].append(dict(e=e, **row))

        weights = gallery.fit_variants(load(path / "folds.npz"))
        for k in ("C5K", "F1K", "hold"):
            lists = load(path / f"{k}_lists.npz")
            changes = merge.compare(lists, k == "hold")
            tables["source"].extend(dict(e=e, k=k, **r) for r in changes)
            ranking = load(path / f"{k}.npz")
            if k == "hold":
                tables["fresh"].append(dict(e=e, **gallery.fresh(ranking, weights["Bank"])))
                sep, joint, _ = paired.decisions(x["matrix"])
                print(f"{label:<15} {sep.sum():>5}  {joint.sum():>5} "
                      f"          {changes[0]['gain']:+6.2f} pp     {changes[1]['gain']:+6.2f} pp")
            else:
                tables["expectation"].append(dict(e=e, k=k, **merge.expectation(lists, changes)))
                tables["gallery"].extend(dict(e=e, k=k, **r) for r in gallery.gallery(ranking, weights))

        trained = training_results.evaluate(load(path / "training.npz"), x["matrix"], meta)
        for name, records in zip(("runs", "training", "training_tests"), trained):
            tables[name].extend(dict(e=e, **r) for r in records)
    return tables


def verify_manifest():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {name}")


def compare(name, rows):
    """Match rows by key and check every reported field, including missing values."""
    with (ROOT / "reference" / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        archived = list(csv.DictReader(f))
    keys = KEYS[name].split()

    def index(records):
        result = {tuple(str(r[k]) for k in keys): r for r in records}
        if len(result) != len(records):
            raise ValueError(f"Duplicate key in {name}")
        return result

    actual, reference = index(rows), index(archived)
    if actual.keys() != reference.keys():
        raise ValueError(f"Key mismatch in {name}: {actual.keys() ^ reference.keys()}")
    for key, expected in reference.items():
        for field in expected.keys() | actual[key].keys():
            got, want = actual[key].get(field, ""), expected.get(field, "")
            if str(got) == want:
                continue
            if not (want and str(got) and math.isclose(float(got), float(want), abs_tol=1e-8, rel_tol=1e-9)):
                raise ValueError(f"{name} {key} {field}: {got} vs {want}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--check", action="store_true", help="Verify digests and compare every field.")
    args = parser.parse_args()
    if args.out.resolve() in ((ROOT / "data").resolve(), (ROOT / "reference").resolve()):
        parser.error("Choose a separate output directory.")
    if args.check:
        verify_manifest()
    results = calculate(ROOT / "data")
    args.out.mkdir(exist_ok=True, parents=True)
    for name in KEYS:
        rows = results[name]
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with (args.out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        if args.check:
            compare(name, rows)
    mode = "Recomputed and verified" if args.check else "Recomputed"
    print(f"{mode} {len(results)} tables ({sum(map(len, results.values()))} rows) in {args.out}")


if __name__ == "__main__":
    main()
