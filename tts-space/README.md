---
title: fon-tts-bench
emoji: 🔊
colorFrom: indigo
colorTo: yellow
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
short_description: Classement privé des TTS fon (intelligibilité)
---

# fon-tts-bench

Classement privé des synthèses vocales (TTS) fon : piste A (Bible, 1 Rois 1, 104 phrases) et piste B (parole courante JML,
166 phrases, 10 locuteurs). L'audio produit est retranscrit par deux juges ASR figés (`jml-w2vbert`, `fonasr`), en glouton
sans modèle de langue ; on mesure WER, WER sans tons et CER.

- Résultats : jeu de données privé `asrDIL/fonglab-tts-bench`, dossier `results/` (format de `bench/score.py`).
- `score_ref.py` : copie **inchangée** de `bench/score.py` (sha256 c20adf39…), dont viennent la normalisation et les métriques.
- `juges.py` : même chargement des juges que `score_ref.load_judges`, adapté à ZeroGPU (modèles déplacés sur GPU dans le créneau).
- Secret requis : `HF_TOKEN` (lecture des juges, lecture/écriture de `asrDIL/fonglab-tts-bench`).
