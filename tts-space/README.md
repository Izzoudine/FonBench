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

Classement privé des synthèses vocales (TTS) fon : test v2 de 304 phrases en 3 parties (parole courante, conversation,
Bible), plus un bonus marché. L'audio produit est retranscrit par le juge figé `jml-w2vbert`, en glouton
sans modèle de langue ; on mesure WER, WER sans tons et CER.

- Résultats : jeu de données privé `asrDIL/fonglab-tts-bench`, dossier `results/` (format de `bench/score.py`).
- `score_ref.py` : copie **inchangée** de `bench/score.py` (commit b4845b2b), dont viennent la normalisation et les métriques.
- `juges.py` : même chargement des juges que `score_ref.load_judges`, adapté à ZeroGPU (modèles déplacés sur GPU dans le créneau).
- Secret requis : `HF_TOKEN` (lecture des juges, lecture/écriture de `asrDIL/fonglab-tts-bench`).
