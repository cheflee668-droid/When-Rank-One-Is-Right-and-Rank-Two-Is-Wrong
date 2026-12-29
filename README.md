# When Rank One Is Right and Rank Two Is Wrong

**Preserving Relevant Results in Image–Text Retrieval**

A retriever prefers *one sink* over *two sinks*. It also prefers *a single basin* over *two basins*. Merge the two lists and *two sinks* can displace *a single basin* at rank two. This repository measures how often that happens and tests when keeping one result per list helps.

## Reproduce the main results

Use Python 3.10+ and NumPy. The release includes numerical inputs for four encoders. Once the dependency is installed, all table calculations run offline on CPU.

```bash
git clone https://github.com/cheflee668-droid/When-Rank-One-Is-Right-and-Rank-Two-Is-Wrong.git
cd When-Rank-One-Is-Right-and-Rank-Two-Is-Wrong
python -m pip install -r requirements.txt
python reproduce.py --check
python -m unittest discover -s tests -v
```

The command writes 11 CSV tables with 412 rows under `artifacts/`. The `--check` flag verifies the input digests and compares every output field with the archived tables in [reference](reference). Calculations read the numerical inputs in [data](data). The three adapter tests run when PyTorch is installed.

## When should a system keep one winner per list?

We keep the query, captions and scores fixed. Only the assignment of captions to the two lists changes. Each of 1,024 held-out images contributes all ten pairings of its five human references. The table reports the change in precision at two (percentage points) when we replace the pooled top two with the two list winners.

| Encoder | Pooled P@2 | One match per list | Random equal split |
| --- | ---: | ---: | ---: |
| Qwen3-VL-Embedding-2B | 79.39 | +2.35 | −15.19 |
| CLIP ViT-B/32 | 61.60 | +2.27 | −9.61 |
| SigLIP 2 giant-opt | 80.85 | +2.31 | −16.02 |
| PE-Core bigG | 81.59 | +2.10 | −15.97 |

With one match per list, a correct first result already accounts for all the relevance in its list. The other list is the only place to find the second match. A random partition can put both matches in the same list. All eight changes pass the paired test after correction (adjusted *p* < 0.001). See the [counts and tests](reference/source.csv) and the [random-split expectation on public galleries](reference/expectation.csv).

The full-gallery experiment has a different candidate pool. It scores all reference captions and uses a calibration bank to reorder ranks 2–20 while retaining rank one. Its [held-out results](reference/fresh.csv) are reported separately.

## Inspect a ranking

Each score tensor ends in `[image, caption owner, wording]` with two entries on each axis. The diagonal contains the positive captions. **Separate** requires all eight comparisons within the two wordings to pass in both retrieval directions. **Joint** also requires each positive to beat the opposite image's caption in the other wording. Ties fail strict comparisons.

```python
import numpy as np
from ranktwo import decisions, shift_interval

x = np.array([[[.90, .50], [.80, .20]],
              [[.30, .10], [.95, .60]]])
separate, joint, comparisons = decisions(x)
print(bool(separate), bool(joint))  # True False
lo, hi = shift_interval(x)
shifted = x + [0, (lo + hi) / 2]
assert decisions(shifted)[1]
assert np.array_equal(comparisons, decisions(shifted)[2])
```

The interval uses known relevance to diagnose a failure. For a new open gallery, [shortlist](ranktwo/features.py) extracts score features from unit vectors and [fit_bank and rerank](ranktwo/gallery.py) learn and apply the rank-one constraint.

## Code and evidence

| Question | Implementation | Recomputed tables |
| --- | --- | --- |
| How often does a separately solved pair fail after pooling? | [Metrics](ranktwo/metrics.py), [diagnostics](ranktwo/paired.py) | [Margin-matched null](reference/native_null.csv), [wording contrasts](reference/wording_effects.csv), [human captions](reference/paired_human.csv) |
| Which decisions survive score correction? | [Background features](ranktwo/features.py), [normalization](ranktwo/paired.py) | [Four encoders and temperature sweeps](reference/banks.csv) |
| What changes with list membership? | [List merging](ranktwo/merge.py) | [Paired changes](reference/source.csv), [expectations](reference/expectation.csv) |
| What happens in an open gallery? | [Calibration and ranking](ranktwo/gallery.py) | [COCO 5K and Flickr30k 1K](reference/gallery.csv), [held-out gallery](reference/fresh.csv) |
| What transfers after adaptation? | [Training](ranktwo/train.py), [analysis](ranktwo/training_results.py) | [Seed runs](reference/runs.csv), [means and sample SDs](reference/training.csv), [paired contrasts](reference/training_tests.csv) |

[Data conventions](docs/data.md) describe the arrays, cohorts and statistical units. [Training instructions](docs/training.md) cover optional fitting on user-supplied frozen embeddings. The release begins at the score, feature and rank level for the archived experiments. It excludes source photographs, caption text, individual reviews, encoder weights and the original training embeddings.
