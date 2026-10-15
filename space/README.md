---
title: FonBench
emoji: 🗣️
colorFrom: indigo
colorTo: yellow
sdk: gradio
sdk_version: 6.24.0
app_file: app.py
pinned: true
license: apache-2.0
short_description: The public speech-recognition leaderboard for Fon
---

# FonBench 🇧🇯

The public speech-recognition leaderboard for **Fon**, a tonal language
spoken by over two million people in Benin.

Anyone can submit a model from the Hub: it is evaluated automatically on
this Space's shared GPU (ZeroGPU) and added to the leaderboard. No account
required.

Evaluation runs in slices, each fitting inside one GPU allocation. When the
daily quota runs out the run pauses and resumes on its own at the next
slice — and a Space restart loses nothing either.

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

## Model types

- 🌍 **Base** — generic or multilingual systems evaluated as-is. A high
  error rate here measures an absence, not a weakness: they have never
  seen Fon.
- 🔧 **FonBench** — fine-tuned by this project on 30 hours of the JML
  corpus, under a documented protocol (see the *Fine-tuning* tab).
- 👥 **Community** — fine-tuned on Fon by third parties.

## Test set

The test set of the current benchmark (**6,382 utterances, 13.97 hours, 60
speakers**) is **not published**. Public Fon corpora have been circulating
since 2016 and several models were trained on them, which inflates their scores
artificially. Its clips, speakers and sentences are disjoint from the v2.1
training data, checked on the published identifier lists. Only aggregate scores
are made public — neither the audio nor the transcriptions are reachable from
this Space. A model whose training predates v2.1 may have heard some of its
voices: such rows carry a **⚠ contamination** mark.

## Protocol

- Pinned model revision: every score is tied to the repository's commit hash.
- One scorer for every row: the JML reference code, applied to the rows
  imported from JML and to the rows evaluated here.
- `trust_remote_code=False` — no arbitrary code is executed, with two
  documented exceptions, each pinned to a reviewed revision:
  `asrDIL/fonglab-asr-w2vbert` (its own decoding package runs) and two private
  `Fongbe-ASR` repositories in standard format (read with a token, no
  repository code runs).
- Each row states where it comes from: evaluated on this Space, imported from
  JML, or outputs supplied by the authors and scored here.
- A (model, revision, corpus) triple is never re-evaluated.

## Submitting a model

The repository must be **public** on the Hub. CTC models are supported
(wav2vec2, wav2vec2-BERT, HuBERT, MMS); a run takes about 3 to 10 minutes of
GPU. Whisper and other encoder-decoder models cannot be evaluated on this Space
at the moment (a GPU-allocation error, fix pending).
