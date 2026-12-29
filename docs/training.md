# Adaptation on frozen embeddings

[The training code](../ranktwo/train.py) takes unit vectors for one encoder. It fits two residual maps, one per modality. For a direct check of the published numbers, run `python reproduce.py --check`. That command reads saved ranks and outcomes and independently verifies model selection using the 120 trials in [trials.csv](../data/trials.csv).

## Inputs for a new run

Install PyTorch with `python -m pip install -e ".[train]"` or use an existing PyTorch environment. Put the following arrays into one NPZ with `numpy.savez`. All embeddings have a common dimension `D`. Pair indices are zero-based integers.

| Array | Shape | Contents |
| --- | --- | --- |
| `images` | `16384 × D` | Training images |
| `texts` | `16384 × 5 × D` | Five human references in source order |
| `pairs` | `281 × 2` | Indices into the training images |
| `parallel` | `281 × 2 × 4 × D` | Parallel captions by pair, image and aligned wording |
| `dev_images` | `1536 × D` | Development gallery |
| `dev_texts` | `1536 × 5 × D` | Development references |
| `dev_pair_images` | `114 × 2 × D` | Development image pairs |
| `dev_pair_texts` | `114 × 2 × 2 × D` | Two wordings per development image |

The paper used 12,896 COCO and 3,488 Flickr30k training images. After shuffling 313 training pairs, the first 32 contributed only to the five-reference objective. The remaining 281 contrast state (135), count (54), orientation (48) and color (44). Each step draws the same two wording indices for the two members of a pair. Use disjoint development and evaluation images and check for caption overlap before training. The original frozen training vectors and captions are outside this release.

```bash
python -m ranktwo.train local/features.npz --head lin --out checkpoints/linear
python -m ranktwo.train local/features.npz --head mlp --out checkpoints/nonlinear
```

Use a fresh output path for each run. The default device is CUDA when available. Each run saves the selected final-step adapters and a JSON trial log. `--device cpu` is available for environments without CUDA.

## Matched comparisons

| Arm | Input for auxiliary loss | Comparisons | Head |
| --- | --- | ---: | --- |
| B | Five-reference objective alone | 0 | Linear |
| R12 | First four ordinary reference slots | 12 | Linear |
| P8 | Parallel captions | 8 | Linear |
| P12 | Parallel captions | 12 | Linear |
| MP8, MP12 | Parallel captions | 8, 12 | 128-unit GELU |

The MLP run uses names `P8` and `P12` within its output directory. The combined results add the `M` prefix. The outputs start at the frozen representation. The linear branch starts with zero weights. The nonlinear branch has a random input projection and a zero output projection.

Every reference competes with the other images' captions. The bidirectional loss averages that term with caption-to-image cross entropy. The auxiliary loss averages `softplus(-margin / 0.035)` over the selected comparisons and has weight 0.125. The common loss also uses temperature 0.035.

Each seed fixes 64 steps of 1,024 images and 48 pairs. AdamW uses weight decay 0.01, eight warmup steps and cosine decay to one tenth of the peak rate. On seed 69011 the three rates are 0.00006, 0.00022 and 0.00065. The development criterion averages image P@2, text R@1 and paired Joint accuracy. Ties favor the smaller rate. Seeds 69012 and 69013 repeat the selected setting. [The optional tests](../tests/test_training.py) compare the three schedules with their original digests and run short synthetic fits on CPU.
