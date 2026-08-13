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
short_description: Classement public des modèles ASR pour le fongbe
---

# FonBench

Classement public des modèles de reconnaissance vocale pour le **fongbe**,
langue tonale parlée par environ 2,3 millions de personnes au Bénin.

N'importe qui peut proposer un modèle du Hub : il est évalué
automatiquement sur le GPU partagé de ce Space (ZeroGPU), puis ajouté au
classement. Aucun compte n'est nécessaire.

L'évaluation avance par tranches, chacune tenant dans un créneau GPU. Quand
le quota quotidien s'épuise, elle se met en pause et reprend d'elle-même à
la tranche suivante — un redémarrage du Space ne fait rien perdre non plus.

## Métriques

Le fongbe s'écrit avec des tons (á, ɔ́, ě…) qui changent le sens des mots,
mais les corpus ne suivent pas tous la même convention — certains n'en
notent aucun. Un WER brut n'est donc pas comparable d'un corpus à l'autre.
D'où :

- **WER_seg** — erreurs sur les mots, tons retirés. Justesse phonétique,
  comparable partout. C'est le classement par défaut.
- **WER_ton** — erreurs sur les seules marques tonales. Non calculé quand
  le corpus n'annote pas les tons, pour ne pas fausser la mesure.
- **T-WER** = `WER_seg + 2 × WER_ton` — métrique phare, double pénalité
  tonale.
- **RTFx** — durée d'audio traitée par seconde de calcul. Plus haut = plus
  rapide. Dépend du matériel : ne comparez qu'à matériel égal.

Le calcul est ouvert et reproductible : `fonbench_eval.py`.

## Corpus de test

Le jeu de test principal (2 555 énoncés, 4,98 h, 45 locuteurs) **n'est pas
publié**. Les corpus fongbe publics circulent depuis 2016 et plusieurs
modèles s'y sont entraînés, ce qui gonfle artificiellement leurs scores.
Ses locuteurs sont disjoints de ceux de l'entraînement. Seuls les scores
agrégés sont rendus publics — ni l'audio ni les transcriptions ne sont
accessibles depuis ce Space.

## Protocole

- Révision de modèle figée : chaque score est rattaché au hash du dépôt.
- Normalisation de texte identique pour tous les modèles.
- `trust_remote_code=False` : aucun code arbitraire n'est exécuté. Les
  poids `.bin` sont lus en mode `weights_only`.
- Un couple (modèle, révision, corpus) n'est jamais réévalué.

## Soumettre un modèle

Dépôt **public** sur le Hub. Architectures reconnues : wav2vec2,
wav2vec2-BERT, HuBERT, MMS, Whisper.
