# Inventaire des modèles ASR couvrant le fon — 10/10/2026 (D-BENCH-4, GLM)

**Règle (Pricile, 10/10)** : TOUT modèle couvrant le fon, spécialisé ou multilingue, HF / GitHub / littérature, figure dans
le benchmark — évalué, non évaluable (motif) ou exclu (motif). **Aucun « à vérifier ».**

**Méthode** :
- HF : `inventaire_hf_fon.py` relancé le 10/10 (73 229 dépôts parcourus, hf-fon-20261010.json). **0 nouveau dépôt à
  étiquette/token fon depuis le 09/10** (diff tag par tag). Le filtre `language=` de l'API reste inutilisable seul
  (faux positifs : des dépôts sans aucune relation au fon).
- Familles multilingues section 0 : vérification de la liste réelle des langues (source mesurée, pas « à vérifier ») :
  `espnet/owsm_*` : le vocabulaire de langues du modèle (data/token_list/bpe_unigram50000/bpe.model d'`owsm_ctc_v4_1B`)
  contient 179 tokens de langue, **sans `fon`** → toute la famille exclue (v3.1/v3.2/v4 vérifiées par README aussi).
  `Sunbird/SunflowerASR-51-african-languages` (51 langues), `ai-sage/GigaAM-Multilingual` (5), `facebook/mms-1b-fl102` (158),
  `facebook/seamless-m4t-v2-large` (96), `google/gemma-3n-E4B-it`, `google/gemma-4-E4B-it`, `mistralai/Voxtral-*-Realtime-Arabic`
  (16) : **fon absent** des fiches (cardData + README parsés, jeton d'instance, jamais affiché) → exclus.
- Web : les modèles cités depuis le 09/10 (etienneddg/fongbe-whisper, TheWissage, HTInnovation, benjaminkabia, ThatGuyBenbi,
  REDASMAROK, dotgov/fon_gov_*, ffalleni, Hanif-bedji) : **tous RepositoryNotFoundError** ( HF API) → n'existent pas ;
  la recherche web seule ne suffit jamais.
- GitHub : `ToutEstNwaar/fongbe_unsupervised` : code wav2vec-U 2.0, **aucun poids** (entraînement local, checkpoints hors GitHub) →
  non exécutable ; `bococharbel/fongbe_asr_lstm_ctc` : **dépôt vide** → non évaluable ; `rudigerroger/FON-GPT` : notebook
  Colab dont l'ASR est omniASR_CTC_300M (déjà au benchmark) → aucun modèle nouveau ; `Appolinairee/fongbe-asr` : existe sur
  GitHub mais aucun dépôt HF du même nom (RepositoryNotFoundError) ; `laleye/pyFongbe` / ALFFA : recette Kaldi, pas de
  modèle publié → signalé.
- **Littérature** (OkwuGbé / FonMTL) : les vrais dépôts HF sont `bonadossou/multitask_model_fon_False_multiplicative` et
  `bonadossou/multitask_model_fon_True_multiplicative` (trois noms `_ctc/_postfrom/_pretr` introuvables).

## A. Dépôts spécifiques fon (Hugging Face)

| Dépôt | STATUT (10/10) | Motif / remarque |
|---|---|---|
| Déposés au lot 100e du 10/10 (29 modèles évalués sur le test) | **évalué** | `$SORTIES/bench-externes/journal-test.jsonl` |
| `speechbrain/asr-wav2vec2-dvoice-fongbe` | **évalué (11/10)** : WER 64,23 / tonal 85,79 (6 382, 0 vide) | SpeechBrain (DVoice/ALFFA) |
| `aioxlabs/dvoice-fongbe` | **évalué (11/10)** : fichier 64,23 / 85,79 | SpeechBrain (Common Voice fon) — **doublon de poids de l'autre dvoice : SHA-256 de `asr.ckpt` et `wav2vec2.ckpt` identiques (mesuré le 11/10), chiffres identiques attendus et obtenus** |
| `whettenr/asr-fon-streaming-conformer-without-diacritics` | **évalué (11/10) : WER 47,14 / tonal 78,79** (6 382, 0 vide, 0 ton) | StreamingASR Conformer, CC-BY-NC-4.0 |
| `whettenr/asr-fon-french-streaming-…` | **évalué (11/10) : WER 47,47 / tonal 78,64** (6 382, 0 vide, 5 tons) | idem version fon+fr |
| `toutestnwaar/asr_fongbe` | **non évaluable (11/10, essai réel)** | poids SpeechBrain présents mais **aucun `hyperparams.yaml`** : `EncoderASR/EncoderDecoderASR/StreamingASR.from_hparams` échouent (hyperparams.yaml introuvable) ; recette de chargement non publiée (CKPT.yaml = méta WER d'entraînement seul) |
| `fortunedavis/afrihubert_fongbe_asr` | **évalué (11/10) : WER 49,28 / tonal 71,23** (6 382, 0 vide, 45 592 tons) | le motif initial « pas de config.json » était erroné : recette SpeechBrain standard (`hyperparams.yaml`, `EncoderASR.from_hparams`), essai dev-5 44,29 / tonal 61,43 puis test (D-BENCH-3 exige l'essai avant le classement) |
| `JMLDataTicket/afrihubert-fon-asr-vanilla`, `dataJML/afrihubert-fon-asr-vanilla` | **exclu (11/10, D-BENCH-6)** | anciens modèles JML, remplacés par les modèles v2.1 ; entraînés sur un découpage antérieur qui recouvre le test v2.1 → score non comparable. Essai dev-5 arrêté (panne torchcodec non réparée, décision Pricile : ne pas réparer) |
| `dataJML/fon-ctc-afrihubert`, `JMLDataTicket/fon-ctc-afrihubert` | **exclu (11/10, D-BENCH-6)** | idem, anciens modèles JML (best.pt hors format standard de toute façon) |
| `kaith/fon_awr_asr` | **non évaluable** | config.json sans model_type ; modèle à code propre requis (exécution du code du dépôt exclue, D-BENCH-3) |
| `alaleye/mHuBERT-147-fongbe-cpt` | **non évaluable (11/10, motif mesuré)** | encodeur CPT mHuBERT-147 sans tête ASR publiée : config.json `architectures: ["HubertModel"]`, aucun vocab.json/tokeniseur (3 fichiers au dépôt, fiche sans model card). Le TypeError du premier essai (tokenizer wav2vec2 sans vocab) en est la conséquence directe | |
| `bonadossou/multitask_model_fon_False/True_multiplicative` | **non évaluable** | .bin unique sans config.json ni model_type : code du dépôt requis (énoncé D-BENCH-4) |
| `OpenVoiceOS/misterkissi-whisper-small-fongbe-onnx`, `Inebranlable/mms-300m-fongbe-onnx` | **exclu** | export ONNX d'un modèle déjà évalué ; ONNX non réglé « tel que publié » au protocole |
| `Qlerqly/griot-nano-1(-onnx)`, `griot-edge(-onnx)` | **exclu** | fon absent : ak, dag, ee, en, gaa (+dga) ; ONNX exclus en sus |
| `asrDIL/fonglab-asr`, `-w2vbert`, `kaith/fon_awr_asr` si LoRA sans base | **non évaluable** | code propre du dépôt requis (fait au 10/10 pour fonglab ×2) |
| `johnaoga/fongbe-asr` | **non évaluable** | dépôt à 2 fichiers, aucun poids |
| `FarmerlineML/w2v-bert-2.0_fongbe`, `ghananlpcommunity/…`, `Kazeo57/…` | **non évaluable** | aucun poids de modèle |
| `GbBerenger/whisper-fon`, `whisper-fon-fr` | **non évaluable** | 1 fichier (README), aucun poids |
| `jemima1999/whisper_fongbe_mode` | **non évaluable** | 1 fichier, aucun poids |
| `dataJML/fon-ctc-afrihubert`, `JMLDataTicket/fon-ctc-afrihubert` | voir essai : best.pt hors format standard (73-140 fichiers, best.pt à racine) — évaluable seulement si chargeable sans code du dépôt | ancien découpage |
| `JMLdata/fon-asr-api`, `JMLdata/fon-meilleur-asr`, `JaimeMaLangue/fon-meilleur-asr` | **n/l** | dépôts du service/de l'API de JML, pas des modèles ASR candidats |
| `asrDIL/fongbe-tts-*`, `hervezossou/speecht5_tts_fonvox`, `Fabrice-TOK/speech-Fon`, `toutestnwaar/tts_fongbe` | **hors périmètre** | TTS (synthèse) et non ASR |
| `Ellie-SEQ/...` (n'existaient pas) | — | — |
| `CapitainVigs/mece-tunepigier-9b` et `-adapter` | **hors périmètre** | étiquette fongbe mais pipeline `text-generation` (LLM de chat ; pas d'ASR) |
| `OctaSpace/wav2vec2-large-finetuned` | **exclu — pas de tête ASR** | `architectures: ["Wav2Vec2ForPreTraining"]` (pré-entraînement seul, fiche : « before any fine-tuning »), langues am/sw/wo, fon seulement en tag non documenté ; encodeur sans tête CTC/ASR publiée (config + README lus, 11/10) |
| `nellaw/nllb-fongbe-french-translation` | **hors périmètre** | pipeline `translation` (NLLB fon↔fr), pas d'ASR |

## B. Multilingues

| Modèle | Couverture fon | Statut |
|---|---|---|
| `facebook/mms-1b-all`, `mms-1b-l1107` | confirmée (adaptateur fon) | **évalué** (test 10/10) |
| omniASR (Meta) | confirmée (`fon_Latn`) | **D-BENCH-5 (11/10)** : cartes fairseq2 évaluées tels que publiés par `bench_omni_base.py` (journaux `$SORTIES/bench-externes` ; CTC/LLM 300M/1B v1+v2 OK sur le test, cartes 3B/7B/ZS en file `omnigros`) ; les cartes HF `facebook/omniASR-CTC/LLM-*` sont les mêmes poids au format fairseq2 (il n'existe **aucun dépôt HF public sous l'org `omniASR`** : 404 API, mesuré) |
| UBC-NLP Simba M/H/X/S/W | adaptateur fon requis : partiel | évalués sans adaptateur (Wav2Vec2/HuBERT) ; adapter fon absent (OSError/ValueError) — journal-test |
| `facebook/omniASR-W2V-300M/1B/3B/7B` | étiquette fon (famille omniASR) | **exclu par la règle D-BENCH-5** (encodeurs W2V seuls) — motif mesuré en sus : modèles SSL (pré-entraînement seul, « Features: SSL » dans la fiche), un seul fichier .pt, aucun tokeniseur (la fiche le note elle-même en TODO), aucune tête ASR publiée ; même type de motif que `espnet/xeus` et `OctaSpace/wav2vec2-large-finetuned` |
| `espnet/xeus` | étiquette fon | **non évaluable** : encodeur sans tête ASR |
| `espnet/owsm_*` (v1→v4) | **fon absent du vocabulaire de langues (179 langues, token fon absent — mesuré)** | exclu |
| SunflowerASR-51, GigaAM-Multilingual, mms-1b-fl102, SeamlessM4T v2, Gemma 3n/4, Voxtral-Arabic | fon absent des fiches | exclu |
| Whisper (OpenAI), Qwen3-ASR, Voxtral, Parakeet, Phi-4 | fon non annoncé | hors périmètre (une ligne) |
| `johntsi/ZeroSwot-*` | fon = langue cible de traduction | exclu |

## C. GitHub / littérature

| Source | STATUT |
|---|---|
| OkwuGbé / FonMTL (WiNLP-EMNLP 2023) : `bonadossou/multitask_model_fon_{False,True}_multiplicative` | **non évaluable** : .bin sans config.json (code propre requis) ; taches NER/POS d'après la fiche, pas d'ASR documenté |
| ToutEstNwaar/fongbe_unsupervised (GitHub) | **non évaluable** : code wav2vec-U 2.0 sans poids publiés |
| bococharbel/fongbe_asr_lstm_ctc (GitHub) | **non évaluable** : dépôt vide |
| rudigerroger/FON-GPT (GitHub) | **non évaluable comme modèle** : notebook Colab ; l'ASR stratégique est omniASR-CTC-300M, déjà évalué |
| Appolinairee/fongbe-asr (GitHub) | pas de poids identifiables publiés ; dépôt HF homonyme inexistant (RepositoryNotFoundError) → **non évaluable en l'état** |
| laleye/pyFongbe, ALFFA (Kaldi 2016) | recette seulement, pas de modèle publié → hors périmètre |
| julien-vanelian/fongbe-speech-recognition, ange-tp94/FonSpeech, luckylan/Toussaint, gbemide01/FongbeSpeech | 404 / utilisateurs sans dépôt fongbe (vérifié API GitHub) → n'existent plus |
| **FFSTC** (arXiv:2505.09664, « deeply annotated Fongbe speech translation corpus », mai 2025) | **non évaluable : aucun poids ASR publié** — le GitHub cité par l'article (`bruno-31/FFSTC`) est en 404 (vérifié API GitHub 11/10) ; seul relatif : `fortunedavis/Recipe_FFSTC` = recette d'entraînement S2TT AfriHuBERT+mBART code seul, pas de checkpoint, et tâche = traduction parole→texte (hors périmètre ASR du protocole D-BENCH-2) ; corpus FFSTC = traduction (S2TT/DST/En→Fon), anonymisé Zenodo pendant la revue |
| `fortunedavis/Recipe_FFSTC` (GitHub) | **non évaluable : recette d'entraînement, aucun poids publié** (README, train_*.py/.sh/.yaml seulement) |

## D. Services commerciaux
Aucun service commercial annonçant la reconnaissance du fon trouvé (Google Cloud, Azure, AWS, Lelapa — vérifié 10/10, recherche web).

## E. Fin de l'inventaire
- Statuts finaux : **évalué / non évaluable (motif)/ exclu (motif)/ n:l (hors périmètre)**. Aucun « à vérifier ».
- **Suite 11/10 (GLM, reprise étape 3 de la tâche)** : bug de NOS outils corrigé dans `bench_externes.py`
  (`src = snapshot_download(...)` renvoyait un `str` → `TypeError` ; `pathlib.Path(...)` ; sauvegarde `.bak-srcfix`).
  Essais dev-5 puis tests complets lancés en tmux (`db4stream`, `db4test`) : dvoice ×2 et whettenr streaming ×2 sur le
  test v2.1 (chiffres au retour dans `journal-test.jsonl`) ; whettenr n'écrit pas les tons (0 marques produites).
- **Essais dev-5 conclus (journal)** : dvoice ×2 OK (WER 68,57 / tonal 85,71 sur 5 énoncés, comme annoncé la veille) ;
  whettenr streaming ×2 OK (32,86 / 67,14 et 31,43 / 68,57) ; `toutestnwaar` et `fortunedavis` NON ÉVALUABLES (pas de
  config.json, code de recette requis — D-BENCH-3) ; `kaith/fon_awr_asr` NON ÉVALUABLE (config sans model_type).
- Anciens modèles JML : exclus (D-BENCH-6, décision Pricile 11/10), essais arrêtés.

## F. Contre-vérification littérature (Claude, 11/10 soir)
Recherche indépendante (web, arXiv, ACL/ISCA, API HF et GitHub) pour vérifier que chaque article publiant des poids fon est couvert :
| Article | Poids publiés | Statut dans le benchmark |
|---|---|---|
| Adjovi, Olufemi, Eiselen, Mitra — *From Speech to Text Corpora… Fongbe and Hausa*, arXiv:2606.22274 (20/06/2026) : MMS-300M affiné, 9,48 % WER / 3,96 % CER sur ALFFA | `Professor/mms-300m-fongbe` (la fiche HF donne exactement 0,0948 / 0,0396, base `facebook/mms-300m`, données `Professor/fongbe-speech-zenodo`) | **évalué** : 54,61 / tonal 83,01 sur notre test v2.1 |
| Kponou, Mdhaffar, Laleye, Ezin, Estève — *Extending the Fongbe to French Speech Translation Corpus* (FFSTC 2), Interspeech 2025 : ASR AfriHuBERT+CTC (WER 21,98 avec diacritiques) | « ASR recipes will be released » ; poids : `fortunedavis/afrihubert_fongbe_asr` ; modèles entraînés sur FFSTC 2 : `whettenr/asr-fon-*` | **évalués** (fortunedavis 49,28 / 71,23 ; whettenr ×5) ; jeu `GbeBenin/FFSTC-2` (données, pas de modèle ; organisation HF GbeBenin : 0 modèle) |
| Dossou & Emezue — *OkwuGbé*, WiNLP 2021 | GitHub `chrisemezue/okwugbe` : dossier `fon/` = README + jeu de caractères, **aucun poids** (arbre Git listé, 39 fichiers) ; poids XLSR associés : `chrisjay/fonxlsr` | **évalué** (fonxlsr 64,48 / 86,59) |
| Laleye et al. 2016 (ALFFA, Kaldi) | aucun | non évaluable (recette seulement) |
| ONNX `OpenVoiceOS/misterkissi-whisper-small-fongbe-onnx`, `Inebranlable/mms-300m-fongbe-onnx` | conversions de modèles déjà évalués | doublons (cf. section A) |
Restent **non testés** (motif D-BENCH-3 : code propre du dépôt requis) : `kaith/fon_awr_asr`, `bonadossou/multitask_model_fon_*`,
`asrDIL/fonglab-asr` ×2, `toutestnwaar/asr_fongbe` (pas de hyperparams.yaml). Coût pour les tester : écrire un chargeur maison
par dépôt (quelques heures chacun), sans exécuter leur code distant.
