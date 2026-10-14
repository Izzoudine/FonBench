# Inventaire des modèles ASR couvrant le fon — 09/10/2026 (D-BENCH-2)

**Règle (Pricile, 09/10)** : TOUT modèle de reconnaissance vocale entraîné sur le fon ou annonçant le fon (spécialisé ou
multilingue), trouvé sur Hugging Face, GitHub ou dans la littérature, figure dans le benchmark. Un modèle qui ne peut pas
être exécuté (poids absents, code introuvable, format non chargeable) **figure quand même**, avec le motif.

**Méthode (reproductible)** :
- Hugging Face : `analyse/inventaire_hf_fon.py` (API REST authentifiée) → `$SORTIES/inventaire-hf-fon-20261009.json`
  (73 115 dépôts parcourus). Sélection : étiquette de langue `fon`/`fon_Latn` déclarée **ou** nom contenant fon, fongbe,
  fongbé, fongbè, griot. Le filtre `language=` de l'API étant ignoré (constaté le 09/10), le filtrage se fait sur les
  étiquettes réelles de chaque dépôt : 82 étiquetés fon, 165 par le nom, 182 au total, 161 de parole au sens large.
- GitHub : `gh search repos` (fongbe asr, fongbe speech recognition, fongbe wav2vec, fongbe whisper, griot asr, fongbe…).
- Littérature : recherche web (OkwuGbé 2021, Laleye et al. 2016, MMS 2023, Omnilingual ASR 2025, Simba / SimbaBench 2025).
- Inventaire précédent : `docs/inventaire-modeles-fon-20260922.md`.
Statut « à vérifier » = le test d'exécution (chargement + 5 énoncés du dev) n'est pas encore fait.

## A. Modèles ASR spécialisés fon (Hugging Face)

| Dépôt | Type annoncé | Remarque |
|---|---|---|
| `Professor/mms-300m-fongbe` | MMS-300M CTC | |
| `bivariant/Griot-ASR-W-0.8-ALL` | Whisper + adaptateur par langue (Griot) | |
| `Qlerqly/griot-nano-1` (+ `-onnx`, `-kenlm`) | Griot nano | export ONNX et KenLM publiés |
| `Qlerqly/griot-edge` (+ `-onnx`) | Griot edge | |
| `arnauld-a/griot-lora-ewe-*`, `griot-full-ewe-turbo` | Griot (Whisper LoRA) | nom « ewe » : couverture du fon à vérifier |
| `Ben50000/whisper-small-fon` | Whisper-small | |
| `speechbrain/asr-wav2vec2-dvoice-fongbe` | wav2vec2 + CTC (SpeechBrain) | |
| `aioxlabs/dvoice-fongbe` | SpeechBrain (DVoice) | |
| `chrisjay/fonxlsr` | XLSR-53 CTC | |
| `OpenVoiceOS/misterkissi-whisper-small-fongbe-onnx` | export ONNX de misterkissi | même modèle que la ligne suivante |
| `misterkissi/whisper-small-fongbe` | Whisper-small | |
| `inesassia/fonbench-mms-1b-fon-ft`, `-lora` | MMS-1B (affiné / LoRA) | |
| `asrDIL/mms-fongbe-finetuned-v4` | MMS-1B | organisation JML (asrDIL) |
| `asrDIL/fongbe-asr-v1.1.0`, `asrDIL/fonglab-asr`, `asrDIL/fonglab-asr-w2vbert` | à vérifier | organisation JML (asrDIL) |
| `asrDIL/fon-asr-lab-xlsr300m-ctc-v1`, `-v2` | XLS-R 300M CTC | organisation JML (asrDIL) |
| `Zelyanoth/wav2vec2-bert-fon`, `-colab` | w2v-BERT 2.0 CTC | comparer les empreintes (doublon possible) |
| `OctaSpace/wav2vec2-bert-fongbe` | w2v-BERT 2.0 CTC | |
| `FarmerlineML/w2v-bert-2.0_fongbe`, `ghananlpcommunity/w2v-bert-2.0_fongbe_farmerline`, `Kazeo57/w2v-bert-2.0_fon_colab` | w2v-BERT 2.0 | |
| `billfass/fongbe_asr_model` | à vérifier | code : GitHub `billfassinou/fongbe_asr_model` |
| `amaniopia/whisper-small-fon-v1` | Whisper-small | |
| `jemima1999/whisper_fongbe_model` (`_mode`) | Whisper | |
| `Paulalex/WhisperSmallFontranscript` | Whisper-small | |
| `GbBerenger/whisper-fon`, `whisper-fon-fr` | Whisper | |
| `JunxWinx/fon-asr-fongbe-v2` | à vérifier | |
| `whettenr/asr-fon-with-diacritics`, `-without-diacritics`, `-with-diacritics-bpe-256` | à vérifier (SpeechBrain ?) | |
| `whettenr/asr-fon-streaming-conformer-without-diacritics`, `asr-fon-french-streaming-…` | Conformer streaming | |
| `toutestnwaar/asr_fongbe` | SpeechBrain `.ckpt` | |
| `kaith/fon_awr_asr` | à vérifier | |
| `fortunedavis/afrihubert_fongbe_asr` | AfriHuBERT (SpeechBrain) | |
| `johnaoga/fongbe-asr` | à vérifier | |
| `Inebranlable/mms-300m-fongbe-onnx` | export ONNX de `Professor/mms-300m-fongbe` | |
| `bonadossou/multitask_model_fon_*` | OkwuGbé (Dossou) | à vérifier |
| `JMLDataTicket/afrihubert-fon-asr-vanilla*`, `dataJML/afrihubert-fon-asr-vanilla*`, `dataJML/fon-ctc-afrihubert`, `JMLDataTicket/fon-ctc-afrihubert` | AfriHuBERT CTC | **modèles JML anciens** : entraînés sur l'ancien découpage → remplacés par les recettes JML v2.1 (D-BENCH-1) ; listés pour mémoire |

## B. Multilingues couvrant le fon

| Modèle | Couverture du fon | Remarque |
|---|---|---|
| `facebook/mms-1b-all` (adaptateur `fon`) | **confirmée** (fiche) | |
| `facebook/mms-1b-l1107` | à vérifier | `mms-1b-fl102` : fon absent de la liste |
| omniASR CTC 300M / 1B / 3B / 7B, LLM 300M / 1B / 3B / 7B, v2, LLM-7B zéro-shot | **confirmée** (`fon_Latn`, article) | déjà sondés dans le chantier |
| UBC-NLP Simba-M / -H / -X / -S / -W, `Simba-SLID-49` | à vérifier (Simba-M part de MMS-1b-all) | SimbaBench (EMNLP 2025) |
| `espnet/xeus` | étiqueté fon (encodeur seul) | sans tête ASR fon : non évaluable en zéro-shot → signalé |
| SeamlessM4T v2 | fon non confirmé | |
| Gemma 4 / Gemma 3n | fon non confirmé (35 langues multimodales) | |
| Whisper (OpenAI), Qwen3-ASR, Voxtral, Parakeet, Phi-4 | fon non annoncé | listés comme « ne gèrent pas le fon » (une ligne, sans calcul) |
| `johntsi/ZeroSwot-*` | étiquette fon = langue CIBLE de traduction | pas de l'ASR du fon → exclu, motif écrit |

## C. GitHub et littérature

| Source | Contenu | Évaluable tel quel |
|---|---|---|
| OkwuGbé (Dossou & Emezue, AfricaNLP 2021), `bonaventuredossou/fonasr` | code PyTorch, poids non trouvés | à vérifier (`bonadossou/multitask_model_fon_*` sur HF) |
| Laleye et al. 2016 (FedCSIS), `laleye/pyFongbe`, `riebling/FONGBE-vm` (ALFFA, Kaldi) | recette Kaldi, pas de modèle publié | non (recette seulement) → signalé |
| `bococharbel/fongbe_asr_lstm_ctc`, `fongbe_asr_sphynx` (2017) | code | à vérifier |
| `billfassinou/fongbe_asr_model` | code du modèle `billfass/fongbe_asr_model` | voir A |
| `Appolinairee/fongbe-asr` (12/08/2026) | à vérifier | |
| `ToutEstNwaar/fongbe_unsupervised` | à vérifier | |
| `rudigerroger/FON-GPT` (07/10/2026) | assistant vocal ; ASR utilisé à identifier | |

## D. Systèmes JML (train v2.1, ce chantier)
Vote w2v-BERT-cpt + XLS-R-cpt + LLM-1B v2 ; w2v-BERT-cpt, MMS-1B-cpt, XLS-R-1B-cpt, AfriHuBERT-cpt (complets) ; LLM-1B v2 ;
pilotes de 5 000 pas de toutes les architectures (tableau B).

## E. Services commerciaux
Aucun service commercial annonçant la reconnaissance du fon n'a été trouvé (à vérifier : Google Cloud Speech, Azure,
AWS Transcribe, Lelapa) ; consigné comme tel.
