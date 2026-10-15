---
title: FonBench
emoji: 🗣️
colorFrom: indigo
colorTo: yellow
sdk: static
pinned: true
license: apache-2.0
short_description: The public speech-recognition leaderboard for Fon
---

# FonBench 🇧🇯

The public speech-recognition leaderboard for **Fon**, a tonal language
spoken by over two million people in Benin.

This page carries the leaderboard itself: rankings, queue and submission
form. It reads its data live from the same database as the evaluation
service, so nothing here is a stale copy.

Evaluation runs elsewhere — a static Space cannot execute Python. Models
submitted here are picked up by the evaluator at
[Kimyayd/FonBench](https://huggingface.co/spaces/Kimyayd/FonBench), which
holds the GPU and the read access to the private test set.

## Metrics

The current benchmark, **JML Fon v2.1**, reports four numbers per model.
Fon is written with tones (á, ɔ́, ě…) that change the meaning of words, so
each error rate is given with and without tones:

- **WER** — word errors, **tones included**: a wrong tone makes the word wrong.
  This is the ranking metric.
- **WER (no tones)** — the same word errors after stripping tone marks.
  Phonetic accuracy.
- **CER** — character errors, tones included. A tone mark counts as a character.
- **CER (no tones)** — the same character errors after stripping tone marks.

Errors are summed over the whole corpus, after both texts are normalised the
same way (lower case, punctuation and digits removed). The scoring code is the
JML reference code, published unchanged in `jml_v21/` of the evaluator Space.

## Test set

The test set of the current benchmark (**6,382 utterances, 13.97 hours, 60
speakers**) is **not published** — a test set that circulates stops being a
test set. Its clips, speakers and sentences are disjoint from the v2.1 training
data. It is not secret: the group that owns it can grant access to
`JMLdata/fon-test-v2-1`.

## Verify any number

The scoring code is the JML reference code, published unchanged in `jml_v21/`
of the evaluator Space
([Kimyayd/FonBench](https://huggingface.co/spaces/Kimyayd/FonBench)), with the
commit and the SHA-256 of each file. Applied to the published outputs of four
models, it returns exactly the scores that JML imported.
