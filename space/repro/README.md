# Reproducing FonBench

Every number on the leaderboard can be recomputed from this folder. Nothing
here talks to our servers, reads our keys, or depends on our infrastructure.

```
pip install torch transformers "datasets>=3" av jiwer huggingface_hub
python evaluate.py --model chrisjay/fonxlsr --dataset alaleye/fon --split test
```

| File | What it is |
|---|---|
| `fonbench_eval.py` | The scoring code. Normalisation, WER/CER/MER/WIL, tone stripping, WER_ton, T-WER. This is the whole definition of every metric. |
| `evaluate.py` | Standalone evaluation. Loads a model from the Hub, transcribes a corpus, prints the metrics as JSON. |
| `train_ctc.py` | The fine-tuning script that produced the `fonbench/*` models. |

`fonbench_eval.py` runs its own self-tests: `python fonbench_eval.py`.

## Checking a leaderboard row

The main test set `JMLdata/fon-test-v1` is private — a test set that
circulates stops being a test set. It is not secret, though: request access
to the repository and you can recompute any row yourself.

```
export HF_TOKEN=hf_...        # a token with read access to JMLdata
python evaluate.py \
  --model chrisjay/fonxlsr \
  --dataset JMLdata/fon-test-v1 --split test \
  --revision b1c2db22604e76763cd850c2b473e80bd84b4059 \
  --batch 16
```

### Reference values

Run on an NVIDIA L4, `batch=16`, corpus revision `b1c2db22`, model revision
`e3f3e1398f34`. What the leaderboard shows for `chrisjay/fonxlsr`, and what
this script returns:

| Metric | Leaderboard | `evaluate.py` |
|---|---|---|
| WER_seg | 0.6932 | **0.6932** |
| WER_ton | 0.4568 | **0.4568** |
| T-WER | 1.6068 | **1.6068** |
| CER_seg | 0.3102 | **0.3102** |
| WIL | 0.9640 | **0.9640** |
| WER | 0.8730 | 0.8729 |
| CER | 0.4214 | 0.4215 |
| MER | 0.8240 | 0.8239 |

### Why three numbers differ in the fourth decimal

CTC inference pads every utterance in a batch to the longest one, and that
padding shifts a handful of output tokens. Change the batch size and the
score moves slightly. Measured on `chrisjay/fonxlsr`, same corpus revision:

| `--batch` | WER | WER_seg | CER | T-WER |
|---|---|---|---|---|
| 4 | 0.8728 | 0.6930 | 0.4215 | 1.6066 |
| 16 | 0.8729 | 0.6932 | 0.4215 | 1.6068 |
| 32 | 0.8729 | 0.6932 | 0.4215 | 1.6068 |

Our worker batches continuously across the corpus, this script batches inside
50-utterance slices, so the groupings differ near slice boundaries.

**Expect agreement within ±0.0002, not bit-identity.** A larger gap means
something real is different — check the corpus revision, the model revision,
and the batch size before anything else. We chose to document this rather
than quietly round the published figures to three decimals.

## Reproducing the fine-tuning

```
python train_ctc.py --base facebook/wav2vec2-large-xlsr-53 \
                    --hours 30 --epochs 3 --batch 8 --grad-accum 2 --lr 3e-4
```

Expects `JMLdata/fon-split-v1.0` materialised as local parquet in
`$TRAIN_DIR` and `$DEV_DIR`. The sample is drawn by taking turns across
speakers rather than at random — for generalisation, the diversity of voices
matters more than raw volume. The exact settings for all four runs, their
wall times and final losses, are in the Space's **Fine-tuning** tab.

## What cannot be reproduced

- **RTFx**, unless you use the same GPU. It is a hardware measurement; the
  hardware is recorded with every score.
- **Bit-identical error rates**, for the batching reason above.

Everything else — the normalisation, the metrics, the model revisions, the
corpus revision — is pinned and public. If you get a materially different
number, we want to hear about it: that is the point of publishing this.
