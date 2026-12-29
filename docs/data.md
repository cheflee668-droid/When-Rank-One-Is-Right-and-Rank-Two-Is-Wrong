# Numerical inputs and conventions

The archive stores numeric scores, candidate features, relevance flags and ranks. All NPZ files load with `allow_pickle=False`. [SHA256SUMS](../SHA256SUMS) covers every input and reference table. The script computes fresh results before it opens reference tables for comparison.

## Encoders

| Directory | Checkpoint | Image input |
| --- | --- | --- |
| `q` | Qwen3-VL-Embedding-2B | 672-pixel long edge, general instruction |
| `c` | CLIP ViT-B/32 | 224 pixels |
| `google` | SigLIP 2 giant-opt | 384 pixels |
| `timm` | PE-Core bigG | 448 pixels |

Raw scores are dot products of unit vectors. Both retrieval directions use the same matrix. Dynamic IS can use separate forward and reverse adjustments.

## Paired ranking

[metadata.npz](../data/metadata.npz) uses a common order for all 481 photograph pairs. `panel` identifies panels A–D. `axis` identifies the visual contrast. `outside` marks the 111 pairs on the six axes outside paired training. `group` assigns 162 sets of parallel captions. `component` joins sets sharing a normalized sentence into 142 connected components. `eligible` marks 465 cases for the wording experiment after excluding two-sentence imperatives.

In each `pairs.npz` file, `matrix` has shape `[481, 2, 2, 2]`. A score `x[i,a,b,k]` compares image `a` in pair `i` with wording `k` of a caption for image `b`. For each image and wording, let $p_{ak}=x_{aak}$ and $n_{ak}=x_{a,1-a,k}$. Separate requires $p_{ak}>n_{ak}$ and $p_{ak}>n_{1-a,k}$. Joint adds $p_{ak}>n_{a,1-k}$. Pooling loss divides the number passing Separate and failing Joint by the number passing Separate.

| Field | Interpretation |
| --- | --- |
| `original`, `random` | Five human captions per image on the original photograph pairs and on re-paired images within each source |
| `variants` | Ten forms in order, starting with the re-encoded original and short forms, followed by prefix and suffix variants with *picture*, *photo*, *image* and *photograph* |
| `T_*`, `I_*` | Caption and image offsets against the calibration gallery. `mean` is the average, `knn` the top-ten mean and `act` the dynamic activation mask |
| `sd` | Population standard deviation of bank similarities. `s025` through `s4` use inverse temperature from 0.25 to 4 times the reciprocal SD. `b20` uses a fixed 20 |

The [review summary](../data/review.json) gives aggregate agreement from two author reviews per pair and the counts for the 453 verified pairs. The analysis uses all 481 pairs. Individual judgments and identities are excluded.

## Gallery rankings

`C5K` covers 5,000 COCO images and 25,010 reference positions. `F1K` covers 1,000 Flickr30k images and 5,000 positions. `hold` combines 512 additional images from each source. The background and development gallery has 1,536 images. Only `hold` is the prospective check of the list and Bank policies.

- `counts` partitions flattened positive ranks by query. All `*_r` arrays use one-based ranks, including positives below the shortlist. Raw ties use original candidate order. `is_r`, `lock_r` and `csls_r` store full-ranking baselines. `dynamic` selects image queries receiving IS.
- `features` contains the original top 20 in rank order. Columns 1–5 are the similarity, mean, population SD, top-ten mean and maximum against the bank. Columns 6–8 are cosine to the winning caption, centered profile correlation and average cosine to the other top-five captions. The additional gallery uses the first five columns.
- `folds.npz` stores `f0` and `f1` with binary relevance `v0` and `v1`. Each fold retrieves captions within its own half and uses the opposite half as the background. The `skew` and `bal` variants use 512 bank images with COCO/Flickr30k counts of 427/85 and 256/256. `blip` stores the image–text matching scores of the original shortlist.
- `native` and `shuffled` store three arrays of shape `[images, 5]`. They give each reference score, its strongest rival caption and its strongest rival image. [survivor_mask](../ranktwo/metrics.py) derives eligibility and retention.

Each `*_lists.npz` records ten merges in lexicographic order over pairs of the first five reference slots. `one_source` indicates which list a candidate came from. `mix_source` uses an equal random split with seed 69011. `one_relevant` marks hits in pooled score order. Public galleries retain the sorted union of the two top-20 lists. This contains both original winners and the exact pooled top 20. The random split also has both winners in this union. The additional gallery stores the two leaders of each list for each allocation, so `mix_relevant` accompanies `mix_source` there.

## Training outcomes and tests

`training.npz` uses method and seed prefixes, such as `P1269011`. `_mat` stores adapted pair scores. `_state` stores the two merge masks, `_sc` stores both SugarCrepe++ ITT comparisons for each of 4,757 items, and `_r` stores ranks. The base pair scores come from `pairs.npz`. [Training](training.md) explains the arms and development search.

The matched null uses 30,000 permutations of signed gaps within joint margin strata. The matched wording contrasts aggregate by caption set and use exact two-sided sign flips. Normalization and adapter contrasts use the connected components. Repeated seeds contribute a paired sum per item. Gallery tests aggregate all merges of an image before 100,000 sampled sign flips. The human-caption contrast aggregates by component. The scripts use seed 69011 and report Bonferroni adjustments by experiment family. The `_sd` fields use the sample standard deviation across three seeds. A frozen row has one observation and uses zero as a placeholder.

The release supports the calculations listed in the [README](../README.md). Re-encoding photographs, rebuilding the language interventions, external CxC/ECCV judgments and per-review adjudication require the respective source materials.
