# Benchmark ASR du fon sur le test v2.1 de JML (10/10/2026)

> **Aucun chiffre de ce document n'est saisi à la main** : les tableaux sont produits par `bench_tableau.py` depuis les
> transcriptions brutes de chaque système (106 systèmes, identifiants du test contrôlés) et recopiés tels quels en annexe.
> Décisions de référence : `DECISIONS.md` (D-BENCH-1, D-BENCH-2, D-BENCH-3, D-VIT-3, D-VIT-4).

## 1. Question
Quel est le meilleur système de reconnaissance du fon disponible, sur des données de JML jamais vues à l'entraînement ?
Deux vues, comme dans la littérature :
- **Tableau A — systèmes disponibles** : nos systèmes finaux face à tous les modèles publiés qui couvrent le fon, pris tels quels.
- **Tableau B — architectures à données égales** : une trentaine d'architectures entraînées 5 000 pas sur le même train v2.1.

## 2. Données
- **Test v2.1** (`split-v2.1/test.jsonl`, SHA-256 consigné dans `tableaux.json`) : 6 382 énoncés, 60 locuteurs, 13,97 h ;
  transcriptions validées par les linguistes (statut COMPLETED, export du 01/10) ; locuteurs et textes absents du train
  (contrôles d'étanchéité bloquants du split, reproductible à l'octet près).
- Données privées de JML : le test n'est pas publié ; la reproduction est ouverte aux collaborateurs qui y ont accès.

## 3. Protocole d'évaluation (celui du chantier, inchangé depuis le début)
- Normalisation identique pour la référence et l'hypothèse (`pipeline/texte.py`) : NFD, minuscules, graphies fautives
  corrigées, ponctuation et chiffres retirés ; **WER tonal** (tons conservés) et **WER** (tons retirés).
- `pipeline/metriques.py` : WER et CER sur le corpus entier ; IC95 par **bootstrap des 60 locuteurs** ; écarts appariés.
  Validé par `tests/test_metriques.py` (11 chiffres publiés retrouvés au millième).
- WER tonal non rapporté pour un système qui n'écrit aucune marque tonale (« n'écrit pas les tons »).
- **Piste 1 — acoustique seule** (aucun modèle de langue) ; **piste 2 — système complet** (KenLM tonal appris sur le seul
  texte du train, réglé sur le dev).
- Aucun réglage sur le test ; chaque modèle externe est décodé une seule fois sur le test.

## 4. Systèmes
### Tableau A
- **JML** : vote mot à mot w2v-BERT-cpt + XLS-R-1B-cpt + LLM-1B v2 (système retenu pour l'API, avec le LLM en glouton — D-VIT-4) ;
  CTC complets w2v-BERT-cpt, MMS-1B-cpt, XLS-R-1B-cpt, AfriHuBERT-cpt ; omniASR LLM-1B v2.
- **Externes** : inventaire systématique du 09/10 (`inventaire-modeles-fon-20261009.md` : Hugging Face, GitHub, littérature).
  **44 dépôts soumis au test d'exécution** (`journal-test.jsonl` et journaux d'essai sur le dev) : **29 évalués sur le test**,
  **11 non évaluables** (dépôts vides ou sans poids : FarmerlineML/w2v-bert-2.0_fongbe, ghananlpcommunity/…_farmerline,
  Kazeo57/w2v-bert-2.0_fon_colab, GbBerenger/whisper-fon et whisper-fon-fr, jemima1999/whisper_fongbe_mode, johnaoga/fongbe-asr ;
  code propre au dépôt : asrDIL/fonglab-asr, asrDIL/fonglab-asr-w2vbert, kaith/fon_awr_asr ; inesassia/fonbench-mms-1b-fon-lora :
  la recette de la fiche ne s'applique pas aux fichiers publiés, sortie incohérente), **4 exclus pour la langue**
  (Qlerqly/griot-nano-1, Qlerqly/griot-edge, arnauld-a/griot-lora-ewe-turbo et -dual). Règles de chargement : D-BENCH-3. Griot-ASR-W (bivariant) est
  évalué selon sa fiche, avec son adaptateur fon.
### Tableau B
Pilotes de 5 000 pas sur le train v2.1 : CTC sur encodeurs (MMS, omniASR CTC, XLS-R, w2v-BERT, HuBERT, WavLM, Simba,
SSA-HuBERT…), têtes transducteur et hybride, omniASR LLM 300M / 1B (v1, v2), Qwen3-ASR, SeamlessM4T v2, Simba-S.

### Dépôts inventoriés mais NON TESTÉS à ce jour (test d'exécution à faire)
`speechbrain/asr-wav2vec2-dvoice-fongbe`, `aioxlabs/dvoice-fongbe`, `whettenr/asr-fon-streaming-conformer-without-diacritics`
et `asr-fon-french-streaming-…`, `toutestnwaar/asr_fongbe`, `fortunedavis/afrihubert_fongbe_asr`, `bonadossou/multitask_model_fon_*`
(OkwuGbé) ; anciens modèles JML (`JMLDataTicket/…`, `dataJML/…`, ancien découpage) ; dépôts GitHub `bococharbel/…`,
`Appolinairee/fongbe-asr`, `ToutEstNwaar/fongbe_unsupervised`, `rudigerroger/FON-GPT`. Non évaluables par nature :
`espnet/xeus` (encodeur sans tête ASR), recette Kaldi de Laleye et al. 2016 (aucun modèle publié). Exports ONNX de modèles
déjà évalués (`OpenVoiceOS/…-onnx`, `Inebranlable/…-onnx`, `Qlerqly/…-onnx`) : non comptés séparément.

## 5. Réserves à lire avec les résultats
1. **Contamination possible des encodeurs CPT** : leur pré-entraînement continu a utilisé de l'audio brut de JML dont la
   liste n'est pas disponible ; il a pu contenir des audios du test. Le LLM-1B v2 n'est pas concerné (modèle de base audité).
2. **Nos systèmes sont entraînés sur des données du même type que le test** ; les modèles externes non. Le tableau A
   montre le meilleur système disponible pour les données de JML, pas la meilleure architecture (tableau B).
3. **Consultations du test par nos systèmes** : les choix ont été faits sur le dev ; le test a été décodé une fois par
   système final (CPT : 1 chacun ; LLM-1B v2 : 2 décodages ; votes : 1 chacun). Le chiffre de nos systèmes peut être
   légèrement optimiste par rapport à un modèle externe évalué une seule fois.
4. Pilotes du tableau B : **budget égal de 5 000 pas**, entraînement non terminé ; certaines architectures apprennent plus vite.
5. **Lignes à ne pas lire comme une qualité de modèle** : `OctaSpace/wav2vec2-bert-fongbe` et
   `asrDIL/fon-asr-lab-xlsr300m-ctc-v1` produisent 6 382 sorties vides tels que publiés (WER 100) ; `arnauld-a/griot-full-ewe-turbo`
   (nom « ewe », 103 sorties vides, WER 101) couvre probablement mal le fon — gardé faute de preuve d'exclusion ; un WER supérieur
   à 100 (amaniopia, Paulalex) traduit des insertions massives. La remarque « adaptateur fon indisponible » est technique :
   le script tente l'adaptateur MMS `fon` sur tout modèle CTC ; l'échec signifie que le modèle n'en a pas, et sa tête affinée
   publiée est alors utilisée telle quelle.
6. Vitesse (D-VIT-3 / D-VIT-4) : le vote avec LLM glouton tourne à RTF 0,91–0,93 sur EPYC 16 vCPU (p90 1,12–1,18).

## 6. Contenu de ce dossier et reproduction (collaborateurs internes ayant accès aux données)
- `code/` : normalisation (`texte.py`), métriques (`metriques.py`, `tests/test_metriques.py`), production des hypothèses
  (`bench_pilotes.py`, `bench_decoder.sh`, `decoder.py`, `bench_complets.py`, `bench_externes.py`, `bench_griot.py`), tableaux
  (`bench_systemes.py`, `bench_tableau.py`). Entraînement et données : dépôt privé du chantier (JML-ASR-FON).
- `resultats/` : `tableaux.md` / `tableaux.json` (agrégats, SHA-256 du manifeste et de chaque fichier d'hypothèses),
  `systemes.json` (106 systèmes, chemins relatifs), `journal-test.jsonl` (révision figée de chaque modèle externe),
  `modeles-test.txt`. **Les hypothèses brutes contiennent les références (texte privé) : elles sont sur Hugging Face, dépôt
  privé `JaimeMaLangue/fon-meilleur-asr`, dossier `benchmark-v2.1/hypotheses/` — jamais ici.**
- `inventaire/` : inventaire des modèles couvrant le fon (09/10/2026).
```bash
python pipeline/bench_pilotes.py ...        # logits des pilotes CTC (pas 5 000)
bash pipeline/lots/bench_decoder.sh         # pistes 1 et 2 des pilotes CTC
python pipeline/bench_externes.py --modeles modeles-test.txt --manifeste split-v2.1/test.jsonl ...
python pipeline/bench_griot.py --manifeste split-v2.1/test.jsonl ...
python pipeline/bench_tableau.py --systemes systemes.json --manifeste split-v2.1/test.jsonl --sortie tableaux/
```

## Annexe — tableaux générés (`resultats/tableaux.md`, recopié tel quel)

Test v2.1 : 6382 énoncés · manifeste SHA-256 `7d72bc7c2397be42…` · IC95 = bootstrap des locuteurs


## Tableau A · piste 1 (acoustique seule)

| rang | système | WER [IC95] | WER tonal [IC95] | CER | CER tonal | décodage | remarque |
|---:|---|---|---|---:|---:|---|---|
| 1 | JML omniASR LLM-1B v2 | 11.57 [10.30 ; 13.07] | 16.30 [14.95 ; 17.84] | 5.04 | 6.29 | glouton |  |
| 2 | JML w2v-BERT 2.0-cpt (complet) | 11.37 [10.09 ; 12.87] | 16.33 [14.93 ; 17.92] | 4.58 | 5.79 | glouton | réserve CPT |
| 3 | JML MMS-1B-cpt (complet) | 11.77 [10.49 ; 13.25] | 16.76 [15.31 ; 18.37] | 4.71 | 5.96 | glouton | réserve CPT |
| 4 | JML XLS-R-1B-cpt (complet) | 11.90 [10.60 ; 13.41] | 17.01 [15.58 ; 18.62] | 4.77 | 6.06 | glouton | réserve CPT |
| 5 | JML AfriHuBERT-cpt (complet) | 15.41 [13.78 ; 17.32] | 21.02 [19.28 ; 22.98] | 6.14 | 7.56 | glouton | réserve CPT |
| 6 | asrDIL/mms-fongbe-finetuned-v4 | 39.47 [36.73 ; 42.35] | 50.87 [48.19 ; 53.66] | 13.86 | 17.56 | tel que publié | adaptateur fon indisponible (OSError) |
| 7 | facebook/mms-1b-l1107 | 46.40 [43.21 ; 49.75] | 54.98 [52.04 ; 58.08] | 16.25 | 19.33 | tel que publié | adaptateur MMS fon |
| 8 | bivariant/Griot-ASR-W-0.8-ALL | 46.98 [44.18 ; 50.12] | 55.45 [52.86 ; 58.38] | 19.67 | 23.20 | tel que publié | adaptateur fon selon la fiche (code du dépôt reproduit, non exécuté); génération {'num_beams': 4, 'repetition_penalty': 1.0, 'no_repeat_ngram_size': 14, 'max_new_tokens': 440, 'length_penalty': 1.2}; Whisper : audio tronqué à 30 s par le extracteur |
| 9 | facebook/mms-1b-all | 53.10 [49.64 ; 56.66] | 61.37 [58.31 ; 64.53] | 18.54 | 21.75 | tel que publié | adaptateur MMS fon |
| 10 | whettenr/asr-fon-with-diacritics-bpe-256 | 48.84 [44.75 ; 53.12] | 69.54 [67.01 ; 72.18] | 23.60 | 30.65 | tel que publié | SpeechBrain EncoderASR |
| 11 | whettenr/asr-fon-with-diacritics | 48.21 [44.12 ; 52.50] | 70.27 [67.75 ; 72.93] | 20.36 | 28.06 | tel que publié | SpeechBrain EncoderASR |
| 12 | asrDIL/fon-asr-lab-xlsr300m-ctc-v2 | 72.13 [69.94 ; 74.35] | 79.24 [77.35 ; 81.25] | 27.88 | 31.82 | tel que publié | tokeniseur publié dans le sous-dossier ctc-assets/ (assemblé sans exécuter de code); adaptateur fon indisponible (ValueError) |
| 13 | Professor/mms-300m-fongbe | 54.61 [51.61 ; 57.60] | 83.01 [81.59 ; 84.38] | 20.74 | 30.94 | tel que publié | adaptateur fon indisponible (ValueError) |
| 14 | JunxWinx/fon-asr-fongbe-v2 | 56.12 [53.13 ; 59.10] | 83.59 [82.14 ; 85.03] | 21.66 | 31.63 | tel que publié | adaptateur fon indisponible (ValueError) |
| 15 | Zelyanoth/wav2vec2-bert-fon-colab | 56.79 [53.46 ; 60.02] | 84.55 [83.01 ; 85.97] | 21.74 | 31.83 | tel que publié | adaptateur fon indisponible (OSError) |
| 16 | billfass/fongbe_asr_model | 64.34 [60.94 ; 67.61] | 84.78 [83.42 ; 86.05] | 26.68 | 36.48 | tel que publié | adaptateur fon indisponible (ValueError) |
| 17 | chrisjay/fonxlsr | 64.48 [61.77 ; 67.11] | 86.59 [85.36 ; 87.84] | 26.82 | 35.97 | tel que publié | adaptateur fon indisponible (ValueError) |
| 18 | misterkissi/whisper-small-fongbe | 58.77 [55.81 ; 61.70] | 88.04 [86.45 ; 89.72] | 25.60 | 35.33 | tel que publié |  |
| 19 | asrDIL/fongbe-asr-v1.1.0 | 72.48 [70.12 ; 74.80] | 90.68 [89.76 ; 91.51] | 32.11 | 41.13 | tel que publié | poids renommés model-001.safetensors → model.safetensors (réparation FonBench) |
| 20 | UBC-NLP/Simba-M | 78.10 [74.40 ; 81.70] | 90.78 [89.38 ; 92.13] | 34.31 | 42.91 | tel que publié | adaptateur fon indisponible (OSError) |
| 21 | jemima1999/whisper_fongbe_model | 62.49 [59.59 ; 65.47] | 91.41 [89.70 ; 93.20] | 24.79 | 34.00 | tel que publié | tokeniseur publié dans le sous-dossier checkpoint-30/ (assemblé sans exécuter de code) |
| 22 | UBC-NLP/Simba-H | 84.54 [82.41 ; 86.54] | 93.88 [93.08 ; 94.62] | 38.19 | 46.02 | tel que publié | adaptateur fon indisponible (OSError) |
| 23 | UBC-NLP/Simba-W | 84.12 [81.88 ; 86.31] | 94.17 [93.20 ; 95.18] | 51.40 | 57.62 | tel que publié |  |
| 24 | UBC-NLP/Simba-S | 78.67 [74.47 ; 83.08] | 96.12 [93.61 ; 99.03] | 38.29 | 45.99 | tel que publié |  |
| 25 | Ben50000/whisper-small-fon | 71.15 [65.68 ; 76.54] | 97.17 [92.81 ; 101.40] | 35.46 | 43.28 | tel que publié |  |
| 26 | UBC-NLP/Simba-X | 95.24 [93.83 ; 96.37] | 97.98 [97.38 ; 98.47] | 51.83 | 58.29 | tel que publié | adaptateur fon indisponible (ValueError) |
| 27 | arnauld-a/griot-full-ewe-turbo | 101.12 [98.44 ; 104.32] | 105.00 [102.41 ; 108.09] | 61.24 | 65.79 | tel que publié |  |
| 28 | Paulalex/WhisperSmallFontranscript | 87.06 [81.52 ; 92.77] | 108.31 [103.75 ; 113.07] | 50.40 | 57.25 | tel que publié |  |
| 29 | amaniopia/whisper-small-fon-v1 | 138.84 [128.69 ; 152.18] | 138.99 [128.83 ; 152.32] | 147.03 | 136.15 | tel que publié |  |
| 30 | whettenr/asr-fon-without-diacritics | 47.00 [42.87 ; 51.31] | n'écrit pas les tons | 19.75 | — | tel que publié | SpeechBrain EncoderASR |
| 31 | Zelyanoth/wav2vec2-bert-fon | 52.71 [49.20 ; 56.27] | n'écrit pas les tons | 18.63 | — | tel que publié | adaptateur fon indisponible (OSError) |
| 32 | inesassia/fonbench-mms-1b-fon-ft | 55.24 [51.92 ; 58.60] | n'écrit pas les tons | 22.13 | — | tel que publié | adaptateur fon indisponible (OSError) |
| 33 | OctaSpace/wav2vec2-bert-fongbe | 100.00 [100.00 ; 100.00] | n'écrit pas les tons | 100.00 | — | tel que publié | adaptateur fon indisponible (OSError) |
| 34 | asrDIL/fon-asr-lab-xlsr300m-ctc-v1 | 100.00 [100.00 ; 100.00] | n'écrit pas les tons | 100.00 | — | tel que publié | tokeniseur publié dans le sous-dossier ctc-assets/ (assemblé sans exécuter de code); adaptateur fon indisponible (ValueError) |

## Tableau A · piste 2 (système complet)

| rang | système | WER [IC95] | WER tonal [IC95] | CER | CER tonal | décodage | remarque |
|---:|---|---|---|---:|---:|---|---|
| 1 | JML vote w2v-BERT-cpt + XLS-R-cpt + LLM-1B v2 faisceau 5 + KenLM | 9.67 [8.61 ; 10.88] | 14.19 [13.00 ; 15.47] | 4.21 | 5.37 | vote mot à mot ; CTC faisceau 100 + KenLM ; LLM faisceau 5 + KenLM | réserve CPT |
| 2 | JML vote w2v-BERT-cpt + XLS-R-cpt + LLM-1B v2 glouton (API) | 9.69 [8.62 ; 10.92] | 14.22 [13.03 ; 15.52] | 4.20 | 5.37 | vote mot à mot ; CTC faisceau 100 + KenLM ; LLM glouton | réserve CPT ; système de l'API (D-VIT-4) |
| 3 | JML w2v-BERT 2.0-cpt (complet) + KenLM | 10.28 [9.15 ; 11.57] | 15.00 [13.81 ; 16.33] | 4.46 | 5.65 | faisceau 100 + KenLM | réserve CPT |
| 4 | JML MMS-1B-cpt (complet) + KenLM | 10.42 [9.28 ; 11.74] | 15.10 [13.83 ; 16.52] | 4.47 | 5.68 | faisceau 100 + KenLM | réserve CPT |
| 5 | JML XLS-R-1B-cpt (complet) + KenLM | 10.56 [9.43 ; 11.88] | 15.35 [14.08 ; 16.76] | 4.53 | 5.77 | faisceau 100 + KenLM | réserve CPT |
| 6 | JML omniASR LLM-1B v2 + KenLM | 11.40 [10.13 ; 12.91] | 16.08 [14.72 ; 17.63] | 5.01 | 6.25 | faisceau 5 + fusion KenLM |  |
| 7 | JML AfriHuBERT-cpt (complet) + KenLM | 12.64 [11.28 ; 14.21] | 17.61 [16.18 ; 19.20] | 5.59 | 6.89 | faisceau 100 + KenLM | réserve CPT |

## Tableau B · piste 1 (acoustique seule)

| rang | système | WER [IC95] | WER tonal [IC95] | CER | CER tonal | décodage | remarque |
|---:|---|---|---|---:|---:|---|---|
| 1 | omniasr-llm1b-v2 | 11.57 [10.30 ; 13.07] | 16.30 [14.95 ; 17.84] | 5.04 | 6.29 | glouton |  |
| 2 | omni-llm1b-v21-e | 11.76 [10.45 ; 13.35] | 16.49 [15.10 ; 18.12] | 5.10 | 6.36 | glouton (omni_inferer) |  |
| 3 | omni-llm300m-v2-v21 | 12.41 [11.01 ; 14.03] | 17.10 [15.63 ; 18.75] | 5.42 | 6.68 | glouton (omni_inferer) |  |
| 4 | omni-llm300m-v21-g7 | 12.72 [11.29 ; 14.41] | 17.45 [15.94 ; 19.19] | 5.67 | 6.94 | glouton (omni_inferer) | base EXCLUE par l'audit de contamination |
| 5 | omni-llm300m-v21 | 12.68 [11.22 ; 14.38] | 17.45 [15.93 ; 19.18] | 5.56 | 6.83 | glouton (omni_inferer) | base EXCLUE par l'audit de contamination |
| 6 | qwen3asr-17b | 12.57 [11.19 ; 14.17] | 17.48 [16.02 ; 19.13] | 5.58 | 6.91 | faisceau 5 (modèle complet) |  |
| 7 | qwen3asr-06b | 13.18 [11.70 ; 14.89] | 18.08 [16.53 ; 19.83] | 6.00 | 7.34 | faisceau 5 (modèle complet) |  |
| 8 | tetes-transducteur-w2vbert-cpt | 13.08 [11.74 ; 14.63] | 18.44 [16.94 ; 20.09] | 5.65 | 7.09 | faisceau (tête) |  |
| 9 | w2vbert-cpt-car | 15.18 [13.64 ; 16.98] | 20.92 [19.23 ; 22.82] | 5.94 | 7.41 | glouton (CTC) |  |
| 10 | tetes-transducteur | 15.69 [14.19 ; 17.41] | 21.23 [19.63 ; 23.06] | 6.88 | 8.42 | faisceau (tête) |  |
| 11 | simba-s | 17.28 [15.65 ; 18.99] | 22.81 [21.16 ; 24.53] | 7.14 | 8.79 | faisceau 5 (modèle complet) |  |
| 12 | tetes-hybride | 17.23 [15.56 ; 19.12] | 22.90 [21.07 ; 24.93] | 7.02 | 8.46 | faisceau (tête) |  |
| 13 | w2vbert-cpt-syllabes5 | 17.28 [15.68 ; 19.09] | 23.14 [21.39 ; 25.10] | 7.27 | 8.85 | glouton (CTC) |  |
| 14 | mms1b | 17.59 [15.88 ; 19.49] | 23.43 [21.60 ; 25.46] | 7.01 | 8.46 | glouton (CTC) |  |
| 15 | w2vbert-cpt-bpe256 | 18.59 [17.03 ; 20.36] | 23.85 [22.23 ; 25.67] | 7.80 | 9.41 | glouton (CTC) |  |
| 16 | seamless-m4t-v2 | 18.45 [16.81 ; 20.21] | 23.99 [22.31 ; 25.75] | 7.53 | 9.16 | faisceau 5 (modèle complet) |  |
| 17 | omniasr-w2v1b | 18.67 [16.78 ; 20.73] | 24.39 [22.44 ; 26.53] | 7.24 | 8.67 | glouton (CTC) |  |
| 18 | xlsr1b | 18.76 [16.97 ; 20.70] | 24.69 [22.82 ; 26.70] | 7.39 | 8.86 | glouton (CTC) |  |
| 19 | xlsr2b | 19.76 [17.96 ; 21.79] | 25.30 [23.42 ; 27.41] | 7.74 | 9.13 | glouton (CTC) |  |
| 20 | omniasr-ctc1b-v2 | 20.14 [18.15 ; 22.25] | 26.04 [23.98 ; 28.20] | 7.72 | 9.23 | glouton (CTC) |  |
| 21 | w2vbert-ewe-farmerline | 19.95 [17.69 ; 22.37] | 26.10 [23.78 ; 28.55] | 7.67 | 9.22 | glouton (CTC) |  |
| 22 | simba-m | 20.02 [18.23 ; 22.07] | 26.11 [24.19 ; 28.25] | 7.60 | 9.13 | glouton (CTC) |  |
| 23 | omniasr1b | 20.26 [18.29 ; 22.41] | 26.51 [24.40 ; 28.80] | 7.92 | 9.49 | glouton (CTC) |  |
| 24 | khaya | 20.29 [17.95 ; 22.74] | 26.56 [24.19 ; 29.08] | 7.99 | 9.57 | glouton (CTC) |  |
| 25 | mms1ball-fon | 20.54 [18.63 ; 22.57] | 26.86 [24.81 ; 29.01] | 8.01 | 9.57 | glouton (CTC) |  |
| 26 | xlsr300m | 21.41 [19.50 ; 23.57] | 27.52 [25.48 ; 29.78] | 8.16 | 9.71 | glouton (CTC) |  |
| 27 | w2vbert | 21.30 [19.21 ; 23.52] | 27.56 [25.39 ; 29.85] | 7.95 | 9.58 | glouton (CTC) |  |
| 28 | omniasr3b-degel05 | 21.98 [19.86 ; 24.28] | 27.96 [25.80 ; 30.29] | 7.91 | 9.41 | glouton (CTC) |  |
| 29 | w2vbert-yoruba-clear | 22.46 [20.03 ; 24.98] | 28.56 [26.11 ; 31.13] | 8.54 | 10.10 | glouton (CTC) |  |
| 30 | omniasr300m | 22.32 [20.36 ; 24.52] | 28.76 [26.67 ; 31.07] | 8.54 | 10.20 | glouton (CTC) |  |
| 31 | omniasr-ctc300m-v2 | 23.27 [21.13 ; 25.59] | 29.29 [27.08 ; 31.68] | 8.94 | 10.49 | glouton (CTC) |  |
| 32 | afrihubert | 24.42 [22.22 ; 26.78] | 31.29 [29.04 ; 33.69] | 9.30 | 11.06 | glouton (CTC) |  |
| 33 | mhubert147 | 26.07 [23.86 ; 28.50] | 32.85 [30.58 ; 35.32] | 9.94 | 11.71 | glouton (CTC) |  |
| 34 | omni-ctc300m-v21 | 26.21 [24.06 ; 28.55] | 32.88 [30.65 ; 35.27] | 9.24 | 10.99 | glouton (omni_inferer) |  |
| 35 | wavlm | 26.19 [23.89 ; 28.64] | 33.11 [30.72 ; 35.65] | 9.82 | 11.62 | glouton (CTC) |  |
| 36 | simba-x | 28.50 [26.04 ; 31.13] | 35.24 [32.66 ; 37.96] | 10.99 | 12.70 | glouton (CTC) |  |
| 37 | simba-h | 30.39 [27.85 ; 33.04] | 37.40 [34.90 ; 40.04] | 11.70 | 13.62 | glouton (CTC) |  |
| 38 | ssa-hubert-xl | 51.79 [49.54 ; 54.12] | 60.44 [58.26 ; 62.67] | 17.93 | 20.86 | glouton (CTC) |  |
| 39 | mms1ball-sans-tons | 21.45 [19.44 ; 23.59] | n'écrit pas les tons | 8.17 | — | glouton (CTC) |  |

## Tableau B · piste 2 (système complet)

| rang | système | WER [IC95] | WER tonal [IC95] | CER | CER tonal | décodage | remarque |
|---:|---|---|---|---:|---:|---|---|
| 1 | w2vbert-cpt-car + KenLM | 12.35 [11.10 ; 13.80] | 17.38 [16.00 ; 18.90] | 5.69 | 6.98 | faisceau 100 + KenLM |  |
| 2 | mms1b + KenLM | 13.45 [12.11 ; 14.94] | 18.27 [16.86 ; 19.80] | 6.25 | 7.52 | faisceau 100 + KenLM |  |
| 3 | w2vbert-cpt-bpe256 + KenLM | 13.81 [12.44 ; 15.41] | 18.76 [17.30 ; 20.42] | 6.71 | 8.05 | faisceau 100 + KenLM |  |
| 4 | xlsr1b + KenLM | 13.85 [12.47 ; 15.38] | 18.90 [17.44 ; 20.46] | 6.41 | 7.70 | faisceau 100 + KenLM |  |
| 5 | omniasr3b-degel05 + KenLM | 13.72 [12.32 ; 15.33] | 18.96 [17.51 ; 20.56] | 6.12 | 7.48 | faisceau 100 + KenLM |  |
| 6 | omniasr-w2v1b + KenLM | 14.05 [12.59 ; 15.76] | 19.06 [17.50 ; 20.80] | 6.55 | 7.83 | faisceau 100 + KenLM |  |
| 7 | simba-m + KenLM | 14.15 [12.78 ; 15.69] | 19.19 [17.73 ; 20.80] | 6.48 | 7.81 | faisceau 100 + KenLM |  |
| 8 | xlsr2b + KenLM | 14.24 [12.80 ; 15.88] | 19.28 [17.75 ; 20.96] | 6.55 | 7.86 | faisceau 100 + KenLM |  |
| 9 | w2vbert-cpt-syllabes5 + KenLM | 14.31 [12.90 ; 15.93] | 19.37 [17.86 ; 21.06] | 7.04 | 8.38 | faisceau 100 + KenLM |  |
| 10 | xlsr300m + KenLM | 14.47 [12.99 ; 16.18] | 19.44 [17.91 ; 21.15] | 6.54 | 7.83 | faisceau 100 + KenLM |  |
| 11 | omniasr1b + KenLM | 14.43 [12.92 ; 16.11] | 19.51 [17.90 ; 21.25] | 6.81 | 8.13 | faisceau 100 + KenLM |  |
| 12 | omniasr-ctc1b-v2 + KenLM | 14.44 [12.89 ; 16.07] | 19.54 [17.92 ; 21.21] | 6.66 | 7.99 | faisceau 100 + KenLM |  |
| 13 | mms1ball-fon + KenLM | 14.65 [13.09 ; 16.31] | 19.75 [18.13 ; 21.42] | 6.86 | 8.19 | faisceau 100 + KenLM |  |
| 14 | w2vbert + KenLM | 14.75 [13.17 ; 16.47] | 20.06 [18.40 ; 21.81] | 6.71 | 8.11 | faisceau 100 + KenLM |  |
| 15 | omniasr-ctc300m-v2 + KenLM | 15.19 [13.66 ; 16.90] | 20.31 [18.70 ; 22.05] | 7.19 | 8.52 | faisceau 100 + KenLM |  |
| 16 | omniasr300m + KenLM | 15.22 [13.67 ; 17.01] | 20.44 [18.81 ; 22.27] | 7.11 | 8.49 | faisceau 100 + KenLM |  |
| 17 | w2vbert-ewe-farmerline + KenLM | 15.12 [13.41 ; 16.96] | 20.62 [18.91 ; 22.41] | 7.14 | 8.51 | faisceau 100 + KenLM |  |
| 18 | khaya + KenLM | 15.30 [13.50 ; 17.20] | 20.63 [18.80 ; 22.48] | 7.25 | 8.60 | faisceau 100 + KenLM |  |
| 19 | w2vbert-yoruba-clear + KenLM | 15.57 [13.79 ; 17.44] | 20.80 [18.92 ; 22.69] | 7.40 | 8.74 | faisceau 100 + KenLM |  |
| 20 | afrihubert + KenLM | 16.28 [14.68 ; 18.03] | 21.61 [19.94 ; 23.39] | 7.61 | 8.97 | faisceau 100 + KenLM |  |
| 21 | wavlm + KenLM | 16.44 [14.79 ; 18.30] | 21.70 [19.98 ; 23.57] | 7.60 | 8.98 | faisceau 100 + KenLM |  |
| 22 | mhubert147 + KenLM | 16.75 [15.04 ; 18.64] | 22.11 [20.39 ; 23.96] | 7.95 | 9.34 | faisceau 100 + KenLM |  |
| 23 | simba-x + KenLM | 18.26 [16.38 ; 20.33] | 23.63 [21.70 ; 25.69] | 9.05 | 10.47 | faisceau 100 + KenLM |  |
| 24 | simba-h + KenLM | 18.91 [17.00 ; 20.95] | 24.84 [22.92 ; 26.78] | 9.53 | 11.04 | faisceau 100 + KenLM |  |
| 25 | ssa-hubert-xl + KenLM | 25.56 [23.28 ; 28.04] | 31.84 [29.57 ; 34.29] | 11.58 | 13.43 | faisceau 100 + KenLM |  |
| 26 | mms1ball-sans-tons + KenLM | 15.60 [14.17 ; 17.16] | n'écrit pas les tons | 7.10 | — | faisceau 100 + KenLM |  |
