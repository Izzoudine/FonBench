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

## Annexe — tableaux générés (`resultats/tableaux.md`, recopié tel quel ; nom du modèle lié à son dépôt, à la révision évaluée)

Test v2.1 : 6382 énoncés · manifeste SHA-256 `7d72bc7c2397be42…` · IC95 = bootstrap des locuteurs


## Tableau A · piste 1 (acoustique seule)

| rang | système | WER [IC95] | WER tonal [IC95] | CER [IC95] | CER tonal [IC95] | décodage | remarque |
|---:|---|---|---|---|---|---|---|
| 1 | [JML omniASR LLM-1B v2](https://huggingface.co/JaimeMaLangue/fon-meilleur-asr/tree/main/modele-final-vote-v1) | 11.57 [10.30 ; 13.07] | 16.30 [14.95 ; 17.84] | 5.04 [4.22 ; 6.03] | 6.29 [5.49 ; 7.27] | glouton |  |
| 2 | [JML w2v-BERT 2.0-cpt (complet)](https://huggingface.co/JaimeMaLangue/fon-meilleur-asr/tree/main/modele-final-vote-v1) | 11.37 [10.09 ; 12.87] | 16.33 [14.93 ; 17.92] | 4.58 [3.88 ; 5.44] | 5.79 [5.08 ; 6.67] | glouton | réserve CPT |
| 3 | [JML MMS-1B-cpt (complet)](https://huggingface.co/JaimeMaLangue/fon-meilleur-asr/tree/main/modele-final-vote-v1) | 11.77 [10.49 ; 13.25] | 16.76 [15.31 ; 18.37] | 4.71 [3.98 ; 5.59] | 5.96 [5.22 ; 6.86] | glouton | réserve CPT |
| 4 | [JML XLS-R-1B-cpt (complet)](https://huggingface.co/JaimeMaLangue/fon-meilleur-asr/tree/main/modele-final-vote-v1) | 11.90 [10.60 ; 13.41] | 17.01 [15.58 ; 18.62] | 4.77 [4.06 ; 5.63] | 6.06 [5.34 ; 6.93] | glouton | réserve CPT |
| 5 | [JML AfriHuBERT-cpt (complet)](https://huggingface.co/JaimeMaLangue/fon-meilleur-asr/tree/main/modele-final-vote-v1) | 15.41 [13.78 ; 17.32] | 21.02 [19.28 ; 22.98] | 6.14 [5.22 ; 7.22] | 7.56 [6.62 ; 8.65] | glouton | réserve CPT |
| 6 | [asrDIL/mms-fongbe-finetuned-v4](https://huggingface.co/asrDIL/mms-fongbe-finetuned-v4/tree/0dd95228ac8d8fc95fde77169e9994d9b6a374dd) | 39.47 [36.73 ; 42.35] | 50.87 [48.19 ; 53.66] | 13.86 [12.23 ; 15.59] | 17.56 [15.89 ; 19.34] | tel que publié | adaptateur fon indisponible (OSError) |
| 7 | [facebook/mms-1b-l1107](https://huggingface.co/facebook/mms-1b-l1107/tree/1fdc004dff8c399df6b15f136abfe8e83e073d51) | 46.40 [43.21 ; 49.75] | 54.98 [52.04 ; 58.08] | 16.25 [14.44 ; 18.22] | 19.33 [17.46 ; 21.36] | tel que publié | adaptateur MMS fon |
| 8 | [bivariant/Griot-ASR-W-0.8-ALL](https://huggingface.co/bivariant/Griot-ASR-W-0.8-ALL/tree/314a5d8434718bbfe6b08d83d18f850561a4e9fc) | 46.98 [44.18 ; 50.12] | 55.45 [52.86 ; 58.38] | 19.67 [17.80 ; 21.78] | 23.20 [21.29 ; 25.36] | tel que publié | adaptateur fon selon la fiche (code du dépôt reproduit, non exécuté); génération {'num_beams': 4, 'repetition_penalty': 1.0, 'no_repeat_ngram_size': 14, 'max_new_tokens': 440, 'length_penalty': 1.2}; Whisper : audio tronqué à 30 s par le extracteur |
| 9 | [facebook/mms-1b-all](https://huggingface.co/facebook/mms-1b-all/tree/3d33597edbdaaba14a8e858e2c8caa76e3cec0cd) | 53.10 [49.64 ; 56.66] | 61.37 [58.31 ; 64.53] | 18.54 [16.53 ; 20.63] | 21.75 [19.71 ; 23.88] | tel que publié | adaptateur MMS fon |
| 10 | [whettenr/asr-fon-with-diacritics-bpe-256](https://huggingface.co/whettenr/asr-fon-with-diacritics-bpe-256/tree/a24313e26309e8f53fb21b288c5319d9a648cac8) | 48.84 [44.75 ; 53.12] | 69.54 [67.01 ; 72.18] | 23.60 [20.11 ; 27.32] | 30.65 [27.48 ; 34.05] | tel que publié | SpeechBrain EncoderASR |
| 11 | [whettenr/asr-fon-with-diacritics](https://huggingface.co/whettenr/asr-fon-with-diacritics/tree/68aa773be727df2514de0965e23d504144aebec2) | 48.21 [44.12 ; 52.50] | 70.27 [67.75 ; 72.93] | 20.36 [17.41 ; 23.50] | 28.06 [25.41 ; 30.89] | tel que publié | SpeechBrain EncoderASR |
| 12 | [asrDIL/fon-asr-lab-xlsr300m-ctc-v2](https://huggingface.co/asrDIL/fon-asr-lab-xlsr300m-ctc-v2/tree/6c231f0ebdd901400ee027a6d2d383e99eacfc17) | 72.13 [69.94 ; 74.35] | 79.24 [77.35 ; 81.25] | 27.88 [25.98 ; 29.88] | 31.82 [30.04 ; 33.71] | tel que publié | tokeniseur publié dans le sous-dossier ctc-assets/ (assemblé sans exécuter de code); adaptateur fon indisponible (ValueError) |
| 13 | [Professor/mms-300m-fongbe](https://huggingface.co/Professor/mms-300m-fongbe/tree/88839ed38ab62555b82a0912043cd96f5a4f7820) | 54.61 [51.61 ; 57.60] | 83.01 [81.59 ; 84.38] | 20.74 [18.76 ; 22.79] | 30.94 [29.39 ; 32.56] | tel que publié | adaptateur fon indisponible (ValueError) |
| 14 | [JunxWinx/fon-asr-fongbe-v2](https://huggingface.co/JunxWinx/fon-asr-fongbe-v2/tree/493e73b2ed08b21ade42f78f5d30595e265c4542) | 56.12 [53.13 ; 59.10] | 83.59 [82.14 ; 85.03] | 21.66 [19.64 ; 23.76] | 31.63 [30.07 ; 33.28] | tel que publié | adaptateur fon indisponible (ValueError) |
| 15 | [Zelyanoth/wav2vec2-bert-fon-colab](https://huggingface.co/Zelyanoth/wav2vec2-bert-fon-colab/tree/8b4160f3aff839e1aa8bf375ef6f2cd0c0d6a4ff) | 56.79 [53.46 ; 60.02] | 84.55 [83.01 ; 85.97] | 21.74 [19.56 ; 24.00] | 31.83 [30.06 ; 33.66] | tel que publié | adaptateur fon indisponible (OSError) |
| 16 | [billfass/fongbe_asr_model](https://huggingface.co/billfass/fongbe_asr_model/tree/e6b3e13048ba9cce377cad222832132fca2f2329) | 64.34 [60.94 ; 67.61] | 84.78 [83.42 ; 86.05] | 26.68 [23.79 ; 29.61] | 36.48 [34.07 ; 38.94] | tel que publié | adaptateur fon indisponible (ValueError) |
| 17 | [chrisjay/fonxlsr](https://huggingface.co/chrisjay/fonxlsr/tree/e3f3e1398f34c6d5ff2549593ba138aa4a339fa9) | 64.48 [61.77 ; 67.11] | 86.59 [85.36 ; 87.84] | 26.82 [24.56 ; 29.11] | 35.97 [34.13 ; 37.82] | tel que publié | adaptateur fon indisponible (ValueError) |
| 18 | [misterkissi/whisper-small-fongbe](https://huggingface.co/misterkissi/whisper-small-fongbe/tree/faaa42a0f0331f23897f2723ade07456d866f63b) | 58.77 [55.81 ; 61.70] | 88.04 [86.45 ; 89.72] | 25.60 [23.12 ; 28.18] | 35.33 [33.30 ; 37.48] | tel que publié |  |
| 19 | [asrDIL/fongbe-asr-v1.1.0](https://huggingface.co/asrDIL/fongbe-asr-v1.1.0/tree/c6ed0d13f703c83871a26b2e236f6b52396e7123) | 72.48 [70.12 ; 74.80] | 90.68 [89.76 ; 91.51] | 32.11 [29.55 ; 34.81] | 41.13 [39.02 ; 43.36] | tel que publié | poids renommés model-001.safetensors → model.safetensors (réparation FonBench) |
| 20 | [UBC-NLP/Simba-M](https://huggingface.co/UBC-NLP/Simba-M/tree/f4010586dcdac8a2cf7cbde62bed512156843d7a) | 78.10 [74.40 ; 81.70] | 90.78 [89.38 ; 92.13] | 34.31 [30.92 ; 37.76] | 42.91 [40.10 ; 45.79] | tel que publié | adaptateur fon indisponible (OSError) |
| 21 | [jemima1999/whisper_fongbe_model](https://huggingface.co/jemima1999/whisper_fongbe_model/tree/104c852a7f630935f03e2e0f4338156c966d909f) | 62.49 [59.59 ; 65.47] | 91.41 [89.70 ; 93.20] | 24.79 [22.57 ; 27.17] | 34.00 [32.22 ; 35.90] | tel que publié | tokeniseur publié dans le sous-dossier checkpoint-30/ (assemblé sans exécuter de code) |
| 22 | [UBC-NLP/Simba-H](https://huggingface.co/UBC-NLP/Simba-H/tree/1a4231724b6510c6c8fdb367c839040df152a45a) | 84.54 [82.41 ; 86.54] | 93.88 [93.08 ; 94.62] | 38.19 [35.42 ; 40.87] | 46.02 [43.71 ; 48.25] | tel que publié | adaptateur fon indisponible (OSError) |
| 23 | [UBC-NLP/Simba-W](https://huggingface.co/UBC-NLP/Simba-W/tree/2c9c6f54f9e362e5d8a7521575a64ef36df9b9b8) | 84.12 [81.88 ; 86.31] | 94.17 [93.20 ; 95.18] | 51.40 [48.14 ; 55.02] | 57.62 [54.81 ; 60.77] | tel que publié |  |
| 24 | [UBC-NLP/Simba-S](https://huggingface.co/UBC-NLP/Simba-S/tree/a87c8bf9f24edefe9df2d39fe3cb4163fa241b0f) | 78.67 [74.47 ; 83.08] | 96.12 [93.61 ; 99.03] | 38.29 [33.94 ; 42.93] | 45.99 [42.44 ; 49.80] | tel que publié |  |
| 25 | [Ben50000/whisper-small-fon](https://huggingface.co/Ben50000/whisper-small-fon/tree/970c1e9f2494f292b4f9abe6dae8bd19601fb61b) | 71.15 [65.68 ; 76.54] | 97.17 [92.81 ; 101.40] | 35.46 [30.67 ; 40.27] | 43.28 [39.32 ; 47.28] | tel que publié |  |
| 26 | [UBC-NLP/Simba-X](https://huggingface.co/UBC-NLP/Simba-X/tree/44d070e1cbfaf1ff4072b1ee015e5ce4636c16b2) | 95.24 [93.83 ; 96.37] | 97.98 [97.38 ; 98.47] | 51.83 [49.18 ; 54.18] | 58.29 [56.05 ; 60.31] | tel que publié | adaptateur fon indisponible (ValueError) |
| 27 | [arnauld-a/griot-full-ewe-turbo](https://huggingface.co/arnauld-a/griot-full-ewe-turbo/tree/a5aea76d63da53c4a70a656a4693fa29fa0a051b) | 101.12 [98.44 ; 104.32] | 105.00 [102.41 ; 108.09] | 61.24 [58.33 ; 64.74] | 65.79 [63.44 ; 68.62] | tel que publié |  |
| 28 | [Paulalex/WhisperSmallFontranscript](https://huggingface.co/Paulalex/WhisperSmallFontranscript/tree/ebf8d84966f157b6134a389f75735e9a327b3be3) | 87.06 [81.52 ; 92.77] | 108.31 [103.75 ; 113.07] | 50.40 [44.95 ; 55.94] | 57.25 [52.48 ; 62.12] | tel que publié |  |
| 29 | [amaniopia/whisper-small-fon-v1](https://huggingface.co/amaniopia/whisper-small-fon-v1/tree/6265c8934781bcc595a583ab2cec8653f0d17151) | 138.84 [128.69 ; 152.18] | 138.99 [128.83 ; 152.32] | 147.03 [131.16 ; 168.21] | 136.15 [122.31 ; 154.70] | tel que publié |  |
| 30 | [whettenr/asr-fon-without-diacritics](https://huggingface.co/whettenr/asr-fon-without-diacritics/tree/0270f9a86e91af03f2a920db911c30060994eca9) | 47.00 [42.87 ; 51.31] | n'écrit pas les tons | 19.75 [16.88 ; 22.78] | — | tel que publié | SpeechBrain EncoderASR |
| 31 | [Zelyanoth/wav2vec2-bert-fon](https://huggingface.co/Zelyanoth/wav2vec2-bert-fon/tree/07d2f5a3e944ebd9390541d3b19b310e362c8fd5) | 52.71 [49.20 ; 56.27] | n'écrit pas les tons | 18.63 [16.59 ; 20.74] | — | tel que publié | adaptateur fon indisponible (OSError) |
| 32 | [inesassia/fonbench-mms-1b-fon-ft](https://huggingface.co/inesassia/fonbench-mms-1b-fon-ft/tree/018b00189e60232b3af3161e9295476816a8b660) | 55.24 [51.92 ; 58.60] | n'écrit pas les tons | 22.13 [19.43 ; 24.92] | — | tel que publié | adaptateur fon indisponible (OSError) |
| 33 | [OctaSpace/wav2vec2-bert-fongbe](https://huggingface.co/OctaSpace/wav2vec2-bert-fongbe/tree/66504505695fbe9494051da03f20de33d39ae426) | 100.00 [100.00 ; 100.00] | n'écrit pas les tons | 100.00 [100.00 ; 100.00] | — | tel que publié | adaptateur fon indisponible (OSError) |
| 34 | [asrDIL/fon-asr-lab-xlsr300m-ctc-v1](https://huggingface.co/asrDIL/fon-asr-lab-xlsr300m-ctc-v1/tree/23466ccd75efc6fbf5ac1571f80fd422e9dd36df) | 100.00 [100.00 ; 100.00] | n'écrit pas les tons | 100.00 [100.00 ; 100.00] | — | tel que publié | tokeniseur publié dans le sous-dossier ctc-assets/ (assemblé sans exécuter de code); adaptateur fon indisponible (ValueError) |

## Tableau A · piste 2 (système complet)

| rang | système | WER [IC95] | WER tonal [IC95] | CER [IC95] | CER tonal [IC95] | décodage | remarque |
|---:|---|---|---|---|---|---|---|
| 1 | [JML vote w2v-BERT-cpt + XLS-R-cpt + LLM-1B v2 faisceau 5 + KenLM](https://huggingface.co/JaimeMaLangue/fon-meilleur-asr/tree/main/modele-final-vote-v1) | 9.67 [8.61 ; 10.88] | 14.19 [13.00 ; 15.47] | 4.21 [3.57 ; 4.98] | 5.37 [4.72 ; 6.15] | vote mot à mot ; CTC faisceau 100 + KenLM ; LLM faisceau 5 + KenLM | réserve CPT |
| 2 | [JML vote w2v-BERT-cpt + XLS-R-cpt + LLM-1B v2 glouton (API)](https://huggingface.co/JaimeMaLangue/fon-meilleur-asr/tree/main/modele-final-vote-v1) | 9.69 [8.62 ; 10.92] | 14.22 [13.03 ; 15.52] | 4.20 [3.56 ; 4.98] | 5.37 [4.72 ; 6.15] | vote mot à mot ; CTC faisceau 100 + KenLM ; LLM glouton | réserve CPT ; système de l'API (D-VIT-4) |
| 3 | [JML w2v-BERT 2.0-cpt (complet) + KenLM](https://huggingface.co/JaimeMaLangue/fon-meilleur-asr/tree/main/modele-final-vote-v1) | 10.28 [9.15 ; 11.57] | 15.00 [13.81 ; 16.33] | 4.46 [3.77 ; 5.30] | 5.65 [4.96 ; 6.48] | faisceau 100 + KenLM | réserve CPT |
| 4 | [JML MMS-1B-cpt (complet) + KenLM](https://huggingface.co/JaimeMaLangue/fon-meilleur-asr/tree/main/modele-final-vote-v1) | 10.42 [9.28 ; 11.74] | 15.10 [13.83 ; 16.52] | 4.47 [3.78 ; 5.32] | 5.68 [4.98 ; 6.53] | faisceau 100 + KenLM | réserve CPT |
| 5 | [JML XLS-R-1B-cpt (complet) + KenLM](https://huggingface.co/JaimeMaLangue/fon-meilleur-asr/tree/main/modele-final-vote-v1) | 10.56 [9.43 ; 11.88] | 15.35 [14.08 ; 16.76] | 4.53 [3.85 ; 5.35] | 5.77 [5.08 ; 6.61] | faisceau 100 + KenLM | réserve CPT |
| 6 | [JML omniASR LLM-1B v2 + KenLM](https://huggingface.co/JaimeMaLangue/fon-meilleur-asr/tree/main/modele-final-vote-v1) | 11.40 [10.13 ; 12.91] | 16.08 [14.72 ; 17.63] | 5.01 [4.19 ; 6.01] | 6.25 [5.44 ; 7.24] | faisceau 5 + fusion KenLM |  |
| 7 | [JML AfriHuBERT-cpt (complet) + KenLM](https://huggingface.co/JaimeMaLangue/fon-meilleur-asr/tree/main/modele-final-vote-v1) | 12.64 [11.28 ; 14.21] | 17.61 [16.18 ; 19.20] | 5.59 [4.71 ; 6.61] | 6.89 [6.00 ; 7.90] | faisceau 100 + KenLM | réserve CPT |

## Tableau B · piste 1 (acoustique seule)

| rang | système | WER [IC95] | WER tonal [IC95] | CER [IC95] | CER tonal [IC95] | décodage | remarque |
|---:|---|---|---|---|---|---|---|
| 1 | omniasr-llm1b-v2 | 11.57 [10.30 ; 13.07] | 16.30 [14.95 ; 17.84] | 5.04 [4.22 ; 6.03] | 6.29 [5.49 ; 7.27] | glouton |  |
| 2 | omni-llm1b-v21-e | 11.76 [10.45 ; 13.35] | 16.49 [15.10 ; 18.12] | 5.10 [4.26 ; 6.15] | 6.36 [5.52 ; 7.41] | glouton (omni_inferer) |  |
| 3 | omni-llm300m-v2-v21 | 12.41 [11.01 ; 14.03] | 17.10 [15.63 ; 18.75] | 5.42 [4.53 ; 6.47] | 6.68 [5.79 ; 7.73] | glouton (omni_inferer) |  |
| 4 | omni-llm300m-v21-g7 | 12.72 [11.29 ; 14.41] | 17.45 [15.94 ; 19.19] | 5.67 [4.71 ; 6.79] | 6.94 [5.97 ; 8.08] | glouton (omni_inferer) | base EXCLUE par l'audit de contamination |
| 5 | omni-llm300m-v21 | 12.68 [11.22 ; 14.38] | 17.45 [15.93 ; 19.18] | 5.56 [4.62 ; 6.69] | 6.83 [5.90 ; 7.93] | glouton (omni_inferer) | base EXCLUE par l'audit de contamination |
| 6 | qwen3asr-17b | 12.57 [11.19 ; 14.17] | 17.48 [16.02 ; 19.13] | 5.58 [4.67 ; 6.63] | 6.91 [6.00 ; 7.97] | faisceau 5 (modèle complet) |  |
| 7 | qwen3asr-06b | 13.18 [11.70 ; 14.89] | 18.08 [16.53 ; 19.83] | 6.00 [5.02 ; 7.13] | 7.34 [6.35 ; 8.49] | faisceau 5 (modèle complet) |  |
| 8 | tetes-transducteur-w2vbert-cpt | 13.08 [11.74 ; 14.63] | 18.44 [16.94 ; 20.09] | 5.65 [4.85 ; 6.64] | 7.09 [6.27 ; 8.08] | faisceau (tête) |  |
| 9 | w2vbert-cpt-car | 15.18 [13.64 ; 16.98] | 20.92 [19.23 ; 22.82] | 5.94 [5.11 ; 6.96] | 7.41 [6.55 ; 8.43] | glouton (CTC) |  |
| 10 | tetes-transducteur | 15.69 [14.19 ; 17.41] | 21.23 [19.63 ; 23.06] | 6.88 [5.88 ; 8.04] | 8.42 [7.40 ; 9.59] | faisceau (tête) |  |
| 11 | simba-s | 17.28 [15.65 ; 18.99] | 22.81 [21.16 ; 24.53] | 7.14 [6.13 ; 8.24] | 8.79 [7.76 ; 9.90] | faisceau 5 (modèle complet) |  |
| 12 | tetes-hybride | 17.23 [15.56 ; 19.12] | 22.90 [21.07 ; 24.93] | 7.02 [6.03 ; 8.14] | 8.46 [7.46 ; 9.62] | faisceau (tête) |  |
| 13 | w2vbert-cpt-syllabes5 | 17.28 [15.68 ; 19.09] | 23.14 [21.39 ; 25.10] | 7.27 [6.36 ; 8.36] | 8.85 [7.93 ; 9.96] | glouton (CTC) |  |
| 14 | mms1b | 17.59 [15.88 ; 19.49] | 23.43 [21.60 ; 25.46] | 7.01 [6.01 ; 8.13] | 8.46 [7.45 ; 9.60] | glouton (CTC) |  |
| 15 | w2vbert-cpt-bpe256 | 18.59 [17.03 ; 20.36] | 23.85 [22.23 ; 25.67] | 7.80 [6.87 ; 8.90] | 9.41 [8.46 ; 10.51] | glouton (CTC) |  |
| 16 | seamless-m4t-v2 | 18.45 [16.81 ; 20.21] | 23.99 [22.31 ; 25.75] | 7.53 [6.48 ; 8.67] | 9.16 [8.10 ; 10.31] | faisceau 5 (modèle complet) |  |
| 17 | omniasr-w2v1b | 18.67 [16.78 ; 20.73] | 24.39 [22.44 ; 26.53] | 7.24 [6.21 ; 8.42] | 8.67 [7.63 ; 9.87] | glouton (CTC) |  |
| 18 | xlsr1b | 18.76 [16.97 ; 20.70] | 24.69 [22.82 ; 26.70] | 7.39 [6.39 ; 8.50] | 8.86 [7.86 ; 9.98] | glouton (CTC) |  |
| 19 | xlsr2b | 19.76 [17.96 ; 21.79] | 25.30 [23.42 ; 27.41] | 7.74 [6.70 ; 8.91] | 9.13 [8.08 ; 10.32] | glouton (CTC) |  |
| 20 | omniasr-ctc1b-v2 | 20.14 [18.15 ; 22.25] | 26.04 [23.98 ; 28.20] | 7.72 [6.63 ; 8.90] | 9.23 [8.12 ; 10.44] | glouton (CTC) |  |
| 21 | w2vbert-ewe-farmerline | 19.95 [17.69 ; 22.37] | 26.10 [23.78 ; 28.55] | 7.67 [6.51 ; 8.94] | 9.22 [8.05 ; 10.49] | glouton (CTC) |  |
| 22 | simba-m | 20.02 [18.23 ; 22.07] | 26.11 [24.19 ; 28.25] | 7.60 [6.58 ; 8.76] | 9.13 [8.10 ; 10.30] | glouton (CTC) |  |
| 23 | omniasr1b | 20.26 [18.29 ; 22.41] | 26.51 [24.40 ; 28.80] | 7.92 [6.78 ; 9.17] | 9.49 [8.34 ; 10.77] | glouton (CTC) |  |
| 24 | khaya | 20.29 [17.95 ; 22.74] | 26.56 [24.19 ; 29.08] | 7.99 [6.72 ; 9.34] | 9.57 [8.31 ; 10.94] | glouton (CTC) |  |
| 25 | mms1ball-fon | 20.54 [18.63 ; 22.57] | 26.86 [24.81 ; 29.01] | 8.01 [6.90 ; 9.23] | 9.57 [8.45 ; 10.80] | glouton (CTC) |  |
| 26 | xlsr300m | 21.41 [19.50 ; 23.57] | 27.52 [25.48 ; 29.78] | 8.16 [7.09 ; 9.38] | 9.71 [8.65 ; 10.93] | glouton (CTC) |  |
| 27 | w2vbert | 21.30 [19.21 ; 23.52] | 27.56 [25.39 ; 29.85] | 7.95 [6.84 ; 9.17] | 9.58 [8.47 ; 10.81] | glouton (CTC) |  |
| 28 | omniasr3b-degel05 | 21.98 [19.86 ; 24.28] | 27.96 [25.80 ; 30.29] | 7.91 [6.83 ; 9.12] | 9.41 [8.33 ; 10.63] | glouton (CTC) |  |
| 29 | w2vbert-yoruba-clear | 22.46 [20.03 ; 24.98] | 28.56 [26.11 ; 31.13] | 8.54 [7.30 ; 9.85] | 10.10 [8.84 ; 11.45] | glouton (CTC) |  |
| 30 | omniasr300m | 22.32 [20.36 ; 24.52] | 28.76 [26.67 ; 31.07] | 8.54 [7.43 ; 9.80] | 10.20 [9.06 ; 11.50] | glouton (CTC) |  |
| 31 | omniasr-ctc300m-v2 | 23.27 [21.13 ; 25.59] | 29.29 [27.08 ; 31.68] | 8.94 [7.78 ; 10.23] | 10.49 [9.30 ; 11.81] | glouton (CTC) |  |
| 32 | afrihubert | 24.42 [22.22 ; 26.78] | 31.29 [29.04 ; 33.69] | 9.30 [8.07 ; 10.63] | 11.06 [9.84 ; 12.40] | glouton (CTC) |  |
| 33 | mhubert147 | 26.07 [23.86 ; 28.50] | 32.85 [30.58 ; 35.32] | 9.94 [8.71 ; 11.29] | 11.71 [10.47 ; 13.09] | glouton (CTC) |  |
| 34 | omni-ctc300m-v21 | 26.21 [24.06 ; 28.55] | 32.88 [30.65 ; 35.27] | 9.24 [8.07 ; 10.54] | 10.99 [9.81 ; 12.29] | glouton (omni_inferer) |  |
| 35 | wavlm | 26.19 [23.89 ; 28.64] | 33.11 [30.72 ; 35.65] | 9.82 [8.57 ; 11.21] | 11.62 [10.37 ; 13.01] | glouton (CTC) |  |
| 36 | simba-x | 28.50 [26.04 ; 31.13] | 35.24 [32.66 ; 37.96] | 10.99 [9.60 ; 12.50] | 12.70 [11.28 ; 14.24] | glouton (CTC) |  |
| 37 | simba-h | 30.39 [27.85 ; 33.04] | 37.40 [34.90 ; 40.04] | 11.70 [10.24 ; 13.22] | 13.62 [12.19 ; 15.15] | glouton (CTC) |  |
| 38 | ssa-hubert-xl | 51.79 [49.54 ; 54.12] | 60.44 [58.26 ; 62.67] | 17.93 [16.42 ; 19.53] | 20.86 [19.37 ; 22.44] | glouton (CTC) |  |
| 39 | mms1ball-sans-tons | 21.45 [19.44 ; 23.59] | n'écrit pas les tons | 8.17 [7.08 ; 9.37] | — | glouton (CTC) |  |

## Tableau B · piste 2 (système complet)

| rang | système | WER [IC95] | WER tonal [IC95] | CER [IC95] | CER tonal [IC95] | décodage | remarque |
|---:|---|---|---|---|---|---|---|
| 1 | w2vbert-cpt-car + KenLM | 12.35 [11.10 ; 13.80] | 17.38 [16.00 ; 18.90] | 5.69 [4.85 ; 6.69] | 6.98 [6.14 ; 7.99] | faisceau 100 + KenLM |  |
| 2 | mms1b + KenLM | 13.45 [12.11 ; 14.94] | 18.27 [16.86 ; 19.80] | 6.25 [5.31 ; 7.30] | 7.52 [6.59 ; 8.55] | faisceau 100 + KenLM |  |
| 3 | w2vbert-cpt-bpe256 + KenLM | 13.81 [12.44 ; 15.41] | 18.76 [17.30 ; 20.42] | 6.71 [5.77 ; 7.84] | 8.05 [7.11 ; 9.18] | faisceau 100 + KenLM |  |
| 4 | xlsr1b + KenLM | 13.85 [12.47 ; 15.38] | 18.90 [17.44 ; 20.46] | 6.41 [5.44 ; 7.47] | 7.70 [6.75 ; 8.74] | faisceau 100 + KenLM |  |
| 5 | omniasr3b-degel05 + KenLM | 13.72 [12.32 ; 15.33] | 18.96 [17.51 ; 20.56] | 6.12 [5.19 ; 7.18] | 7.48 [6.56 ; 8.52] | faisceau 100 + KenLM |  |
| 6 | omniasr-w2v1b + KenLM | 14.05 [12.59 ; 15.76] | 19.06 [17.50 ; 20.80] | 6.55 [5.52 ; 7.74] | 7.83 [6.81 ; 9.01] | faisceau 100 + KenLM |  |
| 7 | simba-m + KenLM | 14.15 [12.78 ; 15.69] | 19.19 [17.73 ; 20.80] | 6.48 [5.54 ; 7.54] | 7.81 [6.86 ; 8.87] | faisceau 100 + KenLM |  |
| 8 | xlsr2b + KenLM | 14.24 [12.80 ; 15.88] | 19.28 [17.75 ; 20.96] | 6.55 [5.58 ; 7.62] | 7.86 [6.90 ; 8.94] | faisceau 100 + KenLM |  |
| 9 | w2vbert-cpt-syllabes5 + KenLM | 14.31 [12.90 ; 15.93] | 19.37 [17.86 ; 21.06] | 7.04 [6.06 ; 8.23] | 8.38 [7.40 ; 9.54] | faisceau 100 + KenLM |  |
| 10 | xlsr300m + KenLM | 14.47 [12.99 ; 16.18] | 19.44 [17.91 ; 21.15] | 6.54 [5.56 ; 7.64] | 7.83 [6.87 ; 8.91] | faisceau 100 + KenLM |  |
| 11 | omniasr1b + KenLM | 14.43 [12.92 ; 16.11] | 19.51 [17.90 ; 21.25] | 6.81 [5.74 ; 7.99] | 8.13 [7.07 ; 9.32] | faisceau 100 + KenLM |  |
| 12 | omniasr-ctc1b-v2 + KenLM | 14.44 [12.89 ; 16.07] | 19.54 [17.92 ; 21.21] | 6.66 [5.59 ; 7.80] | 7.99 [6.93 ; 9.12] | faisceau 100 + KenLM |  |
| 13 | mms1ball-fon + KenLM | 14.65 [13.09 ; 16.31] | 19.75 [18.13 ; 21.42] | 6.86 [5.75 ; 8.06] | 8.19 [7.08 ; 9.37] | faisceau 100 + KenLM |  |
| 14 | w2vbert + KenLM | 14.75 [13.17 ; 16.47] | 20.06 [18.40 ; 21.81] | 6.71 [5.66 ; 7.83] | 8.11 [7.07 ; 9.23] | faisceau 100 + KenLM |  |
| 15 | omniasr-ctc300m-v2 + KenLM | 15.19 [13.66 ; 16.90] | 20.31 [18.70 ; 22.05] | 7.19 [6.14 ; 8.37] | 8.52 [7.47 ; 9.69] | faisceau 100 + KenLM |  |
| 16 | omniasr300m + KenLM | 15.22 [13.67 ; 17.01] | 20.44 [18.81 ; 22.27] | 7.11 [6.05 ; 8.31] | 8.49 [7.41 ; 9.69] | faisceau 100 + KenLM |  |
| 17 | w2vbert-ewe-farmerline + KenLM | 15.12 [13.41 ; 16.96] | 20.62 [18.91 ; 22.41] | 7.14 [5.86 ; 8.51] | 8.51 [7.27 ; 9.85] | faisceau 100 + KenLM |  |
| 18 | khaya + KenLM | 15.30 [13.50 ; 17.20] | 20.63 [18.80 ; 22.48] | 7.25 [5.94 ; 8.67] | 8.60 [7.32 ; 9.98] | faisceau 100 + KenLM |  |
| 19 | w2vbert-yoruba-clear + KenLM | 15.57 [13.79 ; 17.44] | 20.80 [18.92 ; 22.69] | 7.40 [6.11 ; 8.77] | 8.74 [7.46 ; 10.10] | faisceau 100 + KenLM |  |
| 20 | afrihubert + KenLM | 16.28 [14.68 ; 18.03] | 21.61 [19.94 ; 23.39] | 7.61 [6.48 ; 8.81] | 8.97 [7.86 ; 10.17] | faisceau 100 + KenLM |  |
| 21 | wavlm + KenLM | 16.44 [14.79 ; 18.30] | 21.70 [19.98 ; 23.57] | 7.60 [6.48 ; 8.84] | 8.98 [7.86 ; 10.21] | faisceau 100 + KenLM |  |
| 22 | mhubert147 + KenLM | 16.75 [15.04 ; 18.64] | 22.11 [20.39 ; 23.96] | 7.95 [6.77 ; 9.25] | 9.34 [8.17 ; 10.64] | faisceau 100 + KenLM |  |
| 23 | simba-x + KenLM | 18.26 [16.38 ; 20.33] | 23.63 [21.70 ; 25.69] | 9.05 [7.68 ; 10.55] | 10.47 [9.10 ; 11.97] | faisceau 100 + KenLM |  |
| 24 | simba-h + KenLM | 18.91 [17.00 ; 20.95] | 24.84 [22.92 ; 26.78] | 9.53 [8.10 ; 11.04] | 11.04 [9.65 ; 12.50] | faisceau 100 + KenLM |  |
| 25 | ssa-hubert-xl + KenLM | 25.56 [23.28 ; 28.04] | 31.84 [29.57 ; 34.29] | 11.58 [10.10 ; 13.16] | 13.43 [11.99 ; 14.99] | faisceau 100 + KenLM |  |
| 26 | mms1ball-sans-tons + KenLM | 15.60 [14.17 ; 17.16] | n'écrit pas les tons | 7.10 [6.13 ; 8.17] | — | faisceau 100 + KenLM |  |
