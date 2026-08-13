# Modèles ASR open-source pour le lingala, le luganda et le shona

**État des lieux au 27 juillet 2026.**

Recherche menée par 5 agents en parallèle (un par langue, un sur les modèles multilingues, un sur la
littérature scientifique). Toutes les pages Hugging Face, tables de langues et métriques citées ont été
vérifiées par récupération directe des sources (`README.md`, `vocab.json`, `lang_ids.py`, `tokenizer.py`,
CSV officiels, PDF/HTML des papiers). Ce qui n'a pas pu être confirmé est isolé dans les sections
« non confirmé ».

Langues couvertes : **lingala** (`lin` / `ln`, RDC & Congo-Brazzaville), **luganda / ganda**
(`lug` / `lg`, Ouganda), **shona** (`sna` / `sn`, Zimbabwe).

---

## Table des matières

1. [Le contexte : Google WAXAL ASR Challenge](#1-le-contexte--google-waxal-asr-challenge)
2. [Modèles multilingues couvrant les trois langues](#2-modèles-multilingues-couvrant-les-trois-langues)
3. [Lingala](#3-lingala-lin)
4. [Luganda](#4-luganda-lug)
5. [Shona](#5-shona-sna)
6. [Dépôts de code, outillage et organisations](#6-dépôts-de-code-outillage-et-organisations)
7. [Datasets](#7-datasets)
8. [Benchmarks et scores publiés](#8-benchmarks-et-scores-publiés)
9. [Pièges pour la construction d'un leaderboard](#9-pièges-pour-la-construction-dun-leaderboard)
10. [Recommandations](#10-recommandations)
11. [Sources](#11-sources)

---

## 1. Le contexte : Google WAXAL ASR Challenge

Le **Google WAXAL ASR Challenge** sur Zindi cible **exactement** ces trois langues.

| | |
|---|---|
| URL | https://zindi.africa/competitions/google-waxal-asr-challenge |
| Dotation | 10 000 USD |
| Période | 26 juin 2026 → **2 août 2026** |
| Langues | **lingala, shona, luganda** |
| Métrique | 50 % WER + 50 % CER |
| Participation | 1 203 inscrits / 317 actifs |
| Résultats | Deep Learning Indaba, 2-7 août 2026 |

Cela explique la floraison soudaine de dépôts Hugging Face datés de juin-juillet 2026 — et aussi
l'absence quasi systématique de licence et de documentation sur ces dépôts. Une vague de modèles sera
publiée juste après la clôture.

**Aucun leaderboard public ne couvre ces trois langues aujourd'hui :**

| Benchmark | Couvre lin/lug/sna ? | Détail |
|---|---|---|
| HF Open ASR Leaderboard (multilingue) | ❌ | 5 langues européennes (de, fr, it, es, pt) |
| ML-SUPERB 2.0 | ❌ | ~142 langues, aucune des trois |
| AfriSpeech-200 / AfriSpeech-MultiBench | ❌ | Anglais **accentué** africain (120 accents) |
| IrokoBench | ❌ | Benchmark **texte** (AfriXNLI, AfriMGSM, AfriMMLU) |
| AfroLM | ❌ | Modèle de langue texte |
| WAXAL-NET (arXiv:2606.02375) | ✅ | 19 langues africaines, le seul à couvrir les trois |

---

## 2. Modèles multilingues couvrant les trois langues

### 2.1 Tableau de couverture

Couvertures vérifiées dans les fichiers de langue officiels, pas dans les tags Hugging Face.

| Modèle | lin | lug | sna | Poids ouverts | Preuve |
|---|:-:|:-:|:-:|:-:|---|
| **Meta Omnilingual ASR** (omniASR CTC / LLM, 300M→7B) | ✅ `lin_Latn` | ✅ `lug_Latn` | ✅ `sna_Latn` | ✅ Apache-2.0 | `lang_ids.py` |
| **Sunbird** `asr-whisper-51-african-languages` | ✅ tok. 50353 | ✅ tok. 50332 | ✅ tok. 50324 | ✅ Apache-2.0 (gated) | page HF + table WER |
| **Meta MMS** `mms-1b-all` | ✅ | ✅ | ✅ | ✅ CC-BY-NC-4.0 | `vocab.json`, 1198 adaptateurs |
| **Meta MMS** `mms-1b-fl102` | ✅ | ✅ | ✅ | ✅ CC-BY-NC-4.0 | `vocab.json`, 102 langues |
| **Meta MMS** `mms-1b-l1107` | ❌ **absent** | ✅ | ✅ | ✅ CC-BY-NC-4.0 | `vocab.json`, `lin` absent |
| **OpenAI Whisper** (tiny→large-v3, turbo) | ✅ `ln` | ❌ **absent** | ✅ `sn` | ✅ Apache-2.0 / MIT | `whisper/tokenizer.py` |
| **Meta SeamlessM4T** v1 / v2 / Streaming | ❌ **absent** | ✅ | ✅ | ✅ CC-BY-NC-4.0 | `docs/m4t/README.md` |
| **Meta w2v-BERT 2.0** (socle SSL) | ✅ | ✅ | ✅ | ✅ **MIT** | tags, 143 langues |
| **Meta XLS-R** 300M / 1B / 2B (socle SSL) | ✅ | ✅ | ✅ | ✅ Apache-2.0 | tags, 128 langues |
| **wav2vec2-large-XLSR-53** (socle SSL) | ❌ | ❌ | ❌ | ✅ Apache-2.0 | 53 langues |
| **AfriHuBERT** (socle SSL) | ✅ | ✅ | ✅ | ✅ `cc` (imprécis) | tags README |
| **ESPnet XEUS** (socle SSL) | ✅ | ✅ | ✅ | ✅ CC-BY-NC-SA-4.0 | 4 022 langues |
| **mHuBERT-147** (socle SSL) | ✅ | ✅ | ✅ | ✅ CC-BY-NC-SA-4.0 | 147 langues |
| **NVIDIA** Canary-1b-v2 / Parakeet-tdt-0.6b-v3 | ❌ | ❌ | ❌ | ✅ CC-BY-4.0 | 25 langues européennes |
| **Google Chirp / Chirp 2** (Cloud STT v2) | ✅ `ln-CD` | ✅ `lg-UG` (chirp_2) | ✅ `sn-ZW` | ❌ **API fermée** | table Cloud STT |
| **Google Chirp 3** | ❌ | ❌ | ❌ | ❌ API | absent de la table |
| **IBM Granite Speech 3.3-8b** | ❌ | ❌ | ❌ | ✅ Apache-2.0 | en/fr/de/es/pt |
| **Qwen2-Audio / Qwen3-Omni** | ❌ | ❌ | ❌ | ✅ Apache-2.0 | 19 langues, aucune africaine |
| **Microsoft Phi-4-multimodal** | ❌ | ❌ | ❌ | ✅ MIT | 23 langues |
| **Mistral Voxtral** (Mini-3B / Small-24B) | ❌ | ❌ | ❌ | ✅ Apache-2.0 | 8 langues européennes |
| **Ultravox v0.5** | ❌ | ❌ | ❌ | ✅ MIT | 42 langues, `sw` seul africain |
| **Lelapa AI Vulavula** | ❌ | ❌ | ❌ | ❌ API | en-ZA, af, zu, st, fr-Afr |
| **Spitch** | ❌ | ❌ | ❌ | ❌ API | yo/ha/ig/en/am |
| **Intron Health / AfriSpeech** | ❌ | ❌ | ❌ | ✅ Apache-2.0 | anglais accentué africain |
| **Kudra AI** | ? | ? | ? | ? | **non confirmé** |

> ⚠️ **Piège SeamlessM4T.** Les tags Hugging Face contiennent `ln`, `lg`, `sn`, mais la table de
> couverture officielle (`docs/m4t/README.md`, lignes 296-301, répliquée dans le README HF) passe de
> `ltz` → `lug` → `luo` : **`lin` n'y figure pas** et le mot « Lingala » n'apparaît pas une seule fois
> dans le document. Ne pas se fier aux tags HF.

> ⚠️ **Piège MMS.** `mms-1b-l1107` **ne liste pas** `lin` (voisins dans `vocab.json` : `lia, lid, lif,
> lip, lis`). Seuls `mms-1b-all` et `mms-1b-fl102` couvrent le lingala.

### 2.2 Détail des modèles directement utilisables

| Modèle | Architecture / décodage | Params | Licence | Comm. | Sortie |
|---|---|---|---|:-:|---|
| [`facebook/omniASR-LLM-7B`](https://huggingface.co/facebook/omniASR-LLM-7B) | wav2vec2 + décodeur LLaMA — **seq2seq** | 7 801 041 536 | Apache-2.0 | ✅ | 27 nov. 2025 |
| [`facebook/omniASR-LLM-300M/1B/3B`](https://huggingface.co/facebook/omniASR-LLM-1B) | idem, seq2seq | 1,63 / 2,28 / 4,38 G | Apache-2.0 | ✅ | 27 nov. 2025 |
| [`facebook/omniASR-CTC-300M/1B/3B/7B`](https://huggingface.co/facebook/omniASR-CTC-300M) | wav2vec2 + tête **CTC** (16-96× plus rapide) | 325 M → 6,50 G | Apache-2.0 | ✅ | 27 nov. 2025 |
| [`facebook/omniASR-LLM-7B-ZS`](https://huggingface.co/facebook/omniASR-LLM-7B-ZS) | seq2seq, zero-shot in-context | 7 810 900 608 | Apache-2.0 | ✅ | 27 nov. 2025 |
| [`Sunbird/asr-whisper-51-african-languages`](https://huggingface.co/Sunbird/asr-whisper-51-african-languages) | Whisper large-v3 adapté — enc-déc | ~1,55 G | Apache-2.0 (gated) | ✅ | 20 juil. 2026 |
| [`facebook/mms-1b-all`](https://huggingface.co/facebook/mms-1b-all) | Wav2Vec2 + adaptateurs — **CTC** | 964 845 850 | CC-BY-NC-4.0 | ❌ | 27 mai 2023 |
| [`openai/whisper-large-v3`](https://huggingface.co/openai/whisper-large-v3) | enc-déc | 1 543 490 560 | Apache-2.0 | ✅ | 7 nov. 2023 |
| [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) | enc-déc (4 couches décodeur) | 808 878 080 | MIT | ✅ | 1er oct. 2024 |
| [`facebook/seamless-m4t-v2-large`](https://huggingface.co/facebook/seamless-m4t-v2-large) | w2v-BERT 2.0 + décodeur texte — seq2seq | 2 309 249 669 | CC-BY-NC-4.0 | ❌ | 29 nov. 2023 |
| Google Cloud STT `chirp` / `chirp_2` | USM (poids non publiés) | — | API propriétaire | payant | 2023 / 2024 |

### 2.3 Socles SSL à fine-tuner

| Modèle | Type | Params | Licence | lin/lug/sna |
|---|---|---|---|:-:|
| [`facebook/w2v-bert-2.0`](https://huggingface.co/facebook/w2v-bert-2.0) | Conformer SSL, 4,5 M h / 143 langues | 580 493 120 | **MIT** | ✅ ✅ ✅ |
| [`facebook/wav2vec2-xls-r-300m`](https://huggingface.co/facebook/wav2vec2-xls-r-300m) | wav2vec2 SSL, 436 k h / 128 langues | 300 M | Apache-2.0 | ✅ ✅ ✅ |
| [`facebook/wav2vec2-xls-r-1b`](https://huggingface.co/facebook/wav2vec2-xls-r-1b) / `-2b` | idem | 1 G / 2 G | Apache-2.0 | ✅ ✅ ✅ |
| [`facebook/omniASR-W2V-300M…7B`](https://huggingface.co/facebook/omniASR-W2V-7B) | SSL Omnilingual (encodeur seul) | 317 M → 6,49 G | Apache-2.0 | ✅ ✅ ✅ |
| [`ajesujoba/AfriHuBERT`](https://huggingface.co/ajesujoba/AfriHuBERT) | mHuBERT-147 + MAFT sur 10 000 h africaines | ~95 M | `cc` (à clarifier) | ✅ ✅ ✅ |
| [`espnet/XEUS`](https://huggingface.co/espnet/XEUS) | E-Branchformer SSL, 4 000+ langues | ~577 M | CC-BY-NC-SA-4.0 | ✅ ✅ ✅ |
| [`utter-project/mHuBERT-147`](https://huggingface.co/utter-project/mHuBERT-147) | HuBERT compact 147 langues | ~95 M | CC-BY-NC-SA-4.0 | ✅ ✅ ✅ |
| [`facebook/wav2vec2-large-xlsr-53`](https://huggingface.co/facebook/wav2vec2-large-xlsr-53) | wav2vec2 SSL, 53 langues | 300 M | Apache-2.0 | ❌ ❌ ❌ |

---

## 3. Lingala (`lin`)

### 3.1 Modèles spécifiquement fine-tunés — les mieux documentés

| Modèle | Base | Décod. | Taille | Licence | Données | WER / CER | Date |
|---|---|---|---|---|---|---|---|
| [`sulaimank/w2vbert-lingala-waxal-punct-v2`](https://huggingface.co/sulaimank/w2vbert-lingala-waxal-punct-v2) | w2v-BERT 2.0 | CTC | 605 715 300 | ⚠️ aucune | WAXAL | 0,0555 / 0,0204 (stripped) | 19/07/2026 |
| [`sulaimank/w2vbert-lingala-waxal`](https://huggingface.co/sulaimank/w2vbert-lingala-waxal) | w2v-BERT 2.0 | CTC | 605 744 001 | ⚠️ aucune | WAXAL | 0,0961 / 0,0600 ; Zindi 0,9219 | 08/07/2026 |
| [`sulaimank/w2v-bert-waxal`](https://huggingface.co/sulaimank/w2v-bert-waxal) (lin/lug/sna) | w2v-BERT 2.0 | CTC | 0,6 G | ⚠️ aucune | WAXAL 3 langues | WER lin 0,1485 | 05/07/2026 |
| [`noirlab/whisper-large-v3-lingala-asr`](https://huggingface.co/noirlab/whisper-large-v3-lingala-asr) | Whisper large-v3 | enc-déc | 1 543 490 560 | **Apache-2.0** | FLEURS `ln_cd` | **WER 14,83** (val. FLEURS) | 05/10/2025 |
| [`sulaimank/wav2vec2-xls-r-300m-…-ln-109hrs-v2`](https://huggingface.co/sulaimank/wav2vec2-xls-r-300m-Fleurs_AMMI_AFRIVOICE_LRSC-ln-109hrs-v2) | XLS-R 300M | CTC | ~315 M | **Apache-2.0** | FLEURS+AMMI+AfriVoice+LRSC (109 h) | 0,1939 / 0,0632 | 29/06/2026 |
| [`Elie/whisper-small-fleurs-ln_cd`](https://huggingface.co/Elie/whisper-small-fleurs-ln_cd) | Whisper small | enc-déc | 241 734 912 | **Apache-2.0** | FLEURS `ln_cd` | WER 19,84 (val.) | 10/02/2025 |
| [`BantuLanguagesInitiative/bli-asr-0`](https://huggingface.co/BantuLanguagesInitiative/bli-asr-0) | Whisper large-v3 + LoRA | enc-déc | adaptateur | CC-BY-SA-4.0 | WAXAL lin, ~14 400 éch. | CER norm. 0,1703 | 30/05/2026 |
| [`sulaimank/omniASR-CTC-300M-waxal`](https://huggingface.co/sulaimank/omniASR-CTC-300M-waxal) | omniASR-CTC-300M | CTC | 300 M | **Apache-2.0** | WAXAL 3 langues | lin 40,9 / 18,4 | juil. 2026 |

Baselines WAXAL-NET publiées (arXiv:2606.02375) — WAXAL lin : 71,9 h, 14 400 énoncés, 95 locuteurs :

| Modèle | Base | Décod. | Taille | Licence | WER / CER (test WAXAL filtré) |
|---|---|---|---|---|---|
| [`waxal-benchmarking/mms-300m-waxal-lin`](https://huggingface.co/waxal-benchmarking/mms-300m-waxal-lin) | mms-300m | CTC | 315,5 M | CC-BY-NC-4.0 ❌ | **42,6 / 18,9** |
| [`waxal-benchmarking/whisper-small-waxal-lin`](https://huggingface.co/waxal-benchmarking/whisper-small-waxal-lin) | whisper-small | enc-déc | 241,7 M | Apache-2.0 ✅ | 42,7 / 21,7 |
| [`waxal-benchmarking/whisper-tiny-waxal-lin`](https://huggingface.co/waxal-benchmarking/whisper-tiny-waxal-lin) | whisper-tiny | enc-déc | 37,8 M | Apache-2.0 ✅ | 49,0 / 30,9 |

### 3.2 Modèles fonctionnels mais peu ou pas documentés

| Modèle | Base | Licence | WER | Dl/mois |
|---|---|---|---|---|
| [`BrainTheos/wav2vec2-large-mms-1b-all-lingala-ojpl`](https://huggingface.co/BrainTheos/wav2vec2-large-mms-1b-all-lingala-ojpl) | mms-1b-all | CC-BY-NC-4.0 ❌ | 0,2698 | **982** (le plus téléchargé) |
| [`BrainTheos/whisper-medium-ln-ojpl-2`](https://huggingface.co/BrainTheos/whisper-medium-ln-ojpl-2) | Whisper medium | Apache-2.0 | 0,2901 norm. / 35,83 ortho. | 5 |
| [`BrainTheos/whisper-base-ln`](https://huggingface.co/BrainTheos/whisper-base-ln) | Whisper base | Apache-2.0 | 25,05 | 6 |
| [`KasuleTrevor/whisper-lingala-small-test-20`](https://huggingface.co/KasuleTrevor/whisper-lingala-small-test-20) | Whisper small | Apache-2.0 | 37,23 (AfriVoice 20 h) | 50 |
| [`misterkissi/w2v2-lg-xls-r-300m-lingala`](https://huggingface.co/misterkissi/w2v2-lg-xls-r-300m-lingala) | XLS-R 300M | CC-BY-NC-SA-4.0 ❌ | 0,2648 | 8 |
| [`HuggingAnalist/mms-1b-asr-lin`](https://huggingface.co/HuggingAnalist/mms-1b-asr-lin) | MMS + KenLM 4-gram | ⚠️ aucune | non publié | 58 |
| [`keystats/lingala-xlsr-waxal-finetuned`](https://huggingface.co/keystats/lingala-xlsr-waxal-finetuned) | XLSR | ⚠️ aucune | non publié | 58 |
| [`exyms/lingala-asr-xlsr-robust`](https://huggingface.co/exyms/lingala-asr-xlsr-robust) | XLSR | ⚠️ aucune | non publié | 86 |
| [`Elod1e/whisper-small-lingala-qlora`](https://huggingface.co/Elod1e/whisper-small-lingala-qlora) | Whisper small + QLoRA | Apache-2.0 | ⚠️ **0,9973 / 0,9793 — entraînement raté** | 133 |

Modèles SSL lingala (pré-entraînés, pas d'ASR sans fine-tuning) : `Ussen/congowav2vec-lingala_pretrained`,
`Ussen/hubert-lingala_pretrained`, `Ussen/congowav2vec-multilingual_pretrained`, `Ussen/linTERA`.

### 3.3 Non confirmé / à écarter — lingala

| Élément | Statut |
|---|---|
| `Eddy-Emmanuel/wav2vec2-lingala` | ❌ **dépôt vide** (`.gitattributes` seul) |
| `KevinKibe/lingala-omni-300M` | ⚠️ existe, base non déclarée, aucune licence, WER val. 37,78 |
| `Elie/seamless_m4t_ln_cd` | ⚠️ aucune carte, tâche non déclarée |
| « OJPL » (BrainTheos) | ⚠️ **non résolu** — dataset en 401, cartes vides, profil sans bio. ⚠️ l'expansion « Open Judicial Platform Lingala » proposée par certains moteurs de recherche est **une invention non sourcée**. Détail en §6.6 |
| **LiSTra** ([ACL 2022.dclrl-1.8](https://aclanthology.org/2022.dclrl-1.8/)) | ⚠️ **ce n'est PAS de l'ASR lingala** — traduction parole *anglaise* → texte lingala. Le WER porte sur le décodeur anglais. Souvent mal cité. |
| Mozilla Common Voice | ❌ locale `ln` **absent** du corpus v26.0 |
| Lelapa AI / Vulavula | ❌ pas de lingala |
| CLEAR Global / TWB Voice | ❌ haoussa, kanuri, arabe shuwa |
| Zambezi Voice, Kallaama, NaijaVoices, AfriSpeech-200, MERaLiON | ❌ pas de lingala |
| Recettes ESPnet / NeMo / SpeechBrain / icefall | ❌ aucune recette lingala dédiée (ESPnet a une recette FLEURS générique, aucun checkpoint publié) |

---

## 4. Luganda (`lug`)

C'est la mieux dotée des trois langues.

### 4.1 Sunbird AI — l'acteur principal

| Modèle | Base | Décod. | Taille | Licence | WER / CER | Dl/mois |
|---|---|---|---|---|---|---|
| [`Sunbird/asr-whisper-51-african-languages`](https://huggingface.co/Sunbird/asr-whisper-51-african-languages) | Whisper large-v3 | enc-déc | 2 G | Apache-2.0 | **0,109 / 0,022** (SALT dev) | 343 |
| [`Sunbird/faster-whisper-51-african-languages`](https://huggingface.co/Sunbird/faster-whisper-51-african-languages) | CTranslate2 fp16 | enc-déc | 2 G | Apache-2.0 | non re-mesuré | 46 |
| [`Sunbird/asr-whisper-large-v3-salt`](https://huggingface.co/Sunbird/asr-whisper-large-v3-salt) | Whisper large-v3 | enc-déc | 2 G | MIT (gated auto) | 0,142 / 0,029 | 4 498 |
| [`Sunbird/asr-whisper-large-v2-salt`](https://huggingface.co/Sunbird/asr-whisper-large-v2-salt) | Whisper large-v2 | enc-déc | 2 G | ⚠️ non déclarée | **0,095 / 0,020** | 2 649 |
| [`Sunbird/asr-mms-salt`](https://huggingface.co/Sunbird/asr-mms-salt) | mms-1b-all + adaptateurs | CTC | ~1 G | CC-BY-NC-4.0 ❌ | non publié | 6 280 |
| [`Sunbird/Sunflower-Speech-Ultravox-32B`](https://huggingface.co/Sunbird/Sunflower-Speech-Ultravox-32B) | Ultravox (Whisper-v3 + Qwen3-32B) | LLM audio | 0,7 G (projecteur) | Apache-2.0 | 16,7 % après GRPO (22,6 avant) | 141 |

### 4.2 Baselines WAXAL-NET — luganda

WAXAL lug : 37,3 h train, test 638 énoncés.

| Modèle | Base | Décod. | Licence | WER / CER |
|---|---|---|---|---|
| [`waxal-benchmarking/mms-300m-waxal-lug`](https://huggingface.co/waxal-benchmarking/mms-300m-waxal-lug) | mms-300m | CTC | CC-BY-NC-4.0 ❌ | **16,9 / 3,4** |
| [`waxal-benchmarking/whisper-small-waxal-lug`](https://huggingface.co/waxal-benchmarking/whisper-small-waxal-lug) | whisper-small | enc-déc | Apache-2.0 ✅ | 21,6 / 5,5 |
| [`waxal-benchmarking/whisper-tiny-waxal-lug`](https://huggingface.co/waxal-benchmarking/whisper-tiny-waxal-lug) | whisper-tiny | enc-déc | Apache-2.0 ✅ | 33,8 / 12,8 |

### 4.3 Common Voice / FLEURS / Yogera

| Modèle | Base | Décod. | Licence | Données | WER / CER |
|---|---|---|---|---|---|
| [`indonesian-nlp/wav2vec2-luganda`](https://huggingface.co/indonesian-nlp/wav2vec2-luganda) | XLSR-53 | CTC + KenLM | Apache-2.0 | CV 7.0 | 15,38 sans LM / **7,53 avec KenLM** |
| [`cahya/wav2vec2-luganda`](https://huggingface.co/cahya/wav2vec2-luganda) | XLSR-53 | CTC + KenLM | Apache-2.0 | CV 7.0 | **9,332 / 1,987** |
| [`sulaimank/w2vbert-luganda-waxal-stage2`](https://huggingface.co/sulaimank/w2vbert-luganda-waxal-stage2) | w2v-BERT 2.0 | CTC | MIT | ⚠️ non doc. | 0,1006 / 0,0230 ⚠️ test non identifié |
| [`dmusingu/luganda-xls-r-yogera-cv-80-hours`](https://huggingface.co/dmusingu/luganda-xls-r-yogera-cv-80-hours) | XLS-R 300M | CTC | Apache-2.0 | Yogera + CV, 80 h | 0,1129 / 0,0254 ⚠️ |
| [`Alvin-Nahabwe/wav2vec2-asr-africa-base-…-400hrs-v0.1`](https://huggingface.co/Alvin-Nahabwe/wav2vec2-asr-africa-base-fintuned-luganda-400hrs-v0.1) | asr-africa base | CTC | ⚠️ | CV 17.0 + FLEURS ~400 h | 0,1884 / 0,0350 |
| [`sulaimank/whisper-small-luganda-400hrs`](https://huggingface.co/sulaimank/whisper-small-luganda-400hrs) | Whisper small | enc-déc | Apache-2.0 | ~400 h | 0,1930 / 0,0643 |
| [`dmusingu/w2v-bert-2.0-luganda-CV-train-validation-7.0`](https://huggingface.co/dmusingu/w2v-bert-2.0-luganda-CV-train-validation-7.0) | w2v-BERT 2.0 | CTC | MIT | CV 7.0 | 19,33 |
| [`Gemmar/LugandaASRwav2Vec300M`](https://huggingface.co/Gemmar/LugandaASRwav2Vec300M) | XLS-R 300M | CTC | Apache-2.0 | CV 13.0 | 0,2231 |
| [`FarmerlineML/w2v-bert-2.0_luganda`](https://huggingface.co/FarmerlineML/w2v-bert-2.0_luganda) | w2v-BERT 2.0 | CTC | MIT | CV 17.0 | 0,2868 |
| [`allandclive/whisper-medium-luganda`](https://huggingface.co/allandclive/whisper-medium-luganda) | Whisper medium | enc-déc | Apache-2.0 | FLEURS | ⚠️ **aucun score** — **14 319 dl/mois**, le plus téléchargé |
| [`lucio/wav2vec2-large-xlsr-luganda`](https://huggingface.co/lucio/wav2vec2-large-xlsr-luganda) | XLSR-53 | CTC | Apache-2.0 | CV | 29,52 |
| [`Tobius/lugandawav2vec`](https://huggingface.co/Tobius/lugandawav2vec) | ⚠️ **Whisper-small** malgré le nom | enc-déc | Apache-2.0 | Yogera | 54,28 |

> L'organisation [`asr-africa`](https://huggingface.co/asr-africa) (Makerere : Nahabwe, Kasule,
> Nabende, Katumba) publie **294 modèles**, dont ~44 pour le luganda : grilles w2v-BERT 2.0 /
> XLS-R / mms-1b-all / whisper-small entraînées sur 1 h → 414 h. Ce sont les artefacts de
> [arXiv:2512.10968](https://arxiv.org/abs/2512.10968). Fiches très incomplètes.

### 4.4 Autres architectures

| Modèle | Base | Décod. | Licence | WER / CER |
|---|---|---|---|---|
| [`CraneAILabs/crane-nemo-asr-1.2`](https://huggingface.co/CraneAILabs/crane-nemo-asr-1.2) | FastConformer cache-aware | **RNN-T streaming** | NVIDIA OML | 17,9 / 4,3 (50 clips ⚠️) |
| [`mbazaNLP/stt_rw_sw_lg_conformer_ctc_large`](https://huggingface.co/mbazaNLP/stt_rw_sw_lg_conformer_ctc_large) | Conformer NeMo | CTC | CC-BY-4.0 | ⚠️ aucun score |
| [`UBC-NLP/Simba-S`](https://huggingface.co/UBC-NLP/Simba-S) / `-W` / `-X` / `-M` / `-H` | SeamlessM4T-v2 / Whisper / XLS-R-2b / MMS / AfriHuBERT | mixte | CC-BY-4.0 | ⚠️ non publié par langue |

### 4.5 Parole atypique / dysarthrique (niche documentée)

| Modèle | Base | Licence | Données | WER / CER |
|---|---|---|---|---|
| [`KasuleTrevor/cdli-qwen3-asr-lg-typical-1p7b-base-finetune`](https://huggingface.co/KasuleTrevor/cdli-qwen3-asr-lg-typical-1p7b-base-finetune) | Qwen3-ASR-1.7B | Apache-2.0 | ~100 h | 0,2268 / 0,0661 |
| [`Nkugwa/wav2vec2-luganda-dysarthric-v7`](https://huggingface.co/Nkugwa/wav2vec2-luganda-dysarthric-v7) | indonesian-nlp/wav2vec2-luganda | Apache-2.0 | 6 347 éch. CDLI + 95 k augm. | 27,87 / **24,03 avec KenLM 5-gram** |
| [`cdli/whisper-large-v3_finetuned_ugandan_luganda_nonstandard_speech_v1.0`](https://huggingface.co/cdli/whisper-large-v3_finetuned_ugandan_luganda_nonstandard_speech_v1.0) | Whisper large-v3 | ⚠️ | CDLI nonstandard | 0,66 std / 0,53 par énoncé |

### 4.6 Non confirmé / à écarter — luganda

| Élément | Statut |
|---|---|
| `Sunbird/asr-wav2vec2-lug` | ⚠️ existe, **aucune model card** |
| `jq/mms-1b-lug`, `jq/mms-1b-lug-eng` | ⚠️ existent (John Quinn, Sunbird/Makerere), fiches vides |
| `Bateesa/mms-300m-ugandan` | ❌ **WER = 100 %**, entraînement échoué |
| `voidful/wav2vec2-xlsr-multilingual-56` | ⚠️ taggé `lg`, couverture réelle non vérifiée |
| Modèle Makerere Radio Speech Corpus (Coqui STT, LREC 2022) | ⚠️ WER 33 % / 47 % publiés, **aucun checkpoint téléchargeable** |
| Google USM | ⚠️ luganda **non mentionné** dans le blog officiel ; poids non publiés |
| Zindi — Mozilla Luganda ASR (2021-2022) | ⚠️ **leaderboard vide**, [fuite de données documentée](https://zindi.africa/competitions/mozilla-luganda-automatic-speech-recognition/discussions/9606) (WER 0,0005 par k-NN retrouvant le test dans Common Voice). **Ne pas utiliser comme référence.** |
| Zindi — GIZ NLP Agricultural Keyword Spotter | ⚠️ **keyword spotting**, pas de l'ASR |
| Kaggle | ❌ aucune compétition ASR luganda |
| Recettes ESPnet / NeMo / SpeechBrain / icefall / Kaldi | ❌ aucune recette luganda dédiée |

---

## 5. Shona (`sna`)

> **Désambiguïsation.** `sna_Latn` (shona) est distinct de `snd_Arab` (sindhi) et `sin_Sinh`
> (sinhala) — vérifié dans `lang_ids.py` d'Omnilingual et la table SeamlessM4T v2. Sur HF, le filtre
> `sn` (ISO 639-1) et `sna` (ISO 639-3) donnent des ensembles **différents** : `sn` ramène surtout des
> Whisper génériques, `sna` ramène les vrais modèles shona. Il faut interroger les deux.

### 5.1 w2v-BERT 2.0 / Conformer — les meilleurs scores

| Modèle | Base | Décod. | Taille | Licence | Données | WER / CER | Date |
|---|---|---|---|---|---|---|---|
| [`KhayaAI/w2v-bert-sna`](https://huggingface.co/KhayaAI/w2v-bert-sna) | w2v-BERT 2.0 | CTC | 0,6 G | **Apache-2.0** | parole lue religieuse | **WER 3,02 %** ⚠️ *in-domain* | 24/07/2026 |
| [`KhayaAI/w2v-bert-kik_mer_sna_en_fra`](https://huggingface.co/KhayaAI/w2v-bert-kik_mer_sna_en_fra) | w2v-BERT 2.0 | CTC | 0,6 G | **Apache-2.0** | multilingue | WER sna 4,78-5,08 % (papier DONDO) | 24/07/2026 |
| [`sulaimank/w2vbert-shona-waxal-punct-v2`](https://huggingface.co/sulaimank/w2vbert-shona-waxal-punct-v2) | w2v-BERT 2.0 | CTC | 0,6 G | MIT | WAXAL | 5,47 / 1,24 (stripped) ⚠️ **gated** | 19/07/2026 |
| [`sulaimank/w2vbert-shona-waxal`](https://huggingface.co/sulaimank/w2vbert-shona-waxal) | w2v-BERT 2.0 | CTC | 0,6 G | MIT | AfriVoice+FLEURS 100 h → WAXAL | 2,96 / 2,41 ; Zindi 0,9731 ⚠️ **gated** | 12/07/2026 |
| [`badrex/w2v-bert-2.0-shona-asr`](https://huggingface.co/badrex/w2v-bert-2.0-shona-asr) | w2v-BERT 2.0 | CTC | ~0,6 G | **CC-BY-4.0** | [`badrex/shona-speech`](https://huggingface.co/datasets/badrex/shona-speech) — **72 h** | WER < 23 % *in-domain* | 04/11/2025 |
| [`manassehzw/sna-w2v-bert-2.0-asr`](https://huggingface.co/manassehzw/sna-w2v-bert-2.0-asr) | w2v-BERT 2.0 | CTC | 0,6 G | MIT | 78 h, 14 324 ex. (Harare Inst. of Technology 🇿🇼) | **WER 20,31 %** (300 ex. held-out) | 09/04/2026 |
| [`manassehzw/sna-parakeet-tdt-0.6b-v3`](https://huggingface.co/manassehzw/sna-parakeet-tdt-0.6b-v3) | nvidia/parakeet-tdt-0.6b-v3 | **Transducteur TDT** | 0,6 G | MIT | 13 715 ex. | non évalué | 14/05/2026 |

### 5.2 Baselines WAXAL-NET — shona

WAXAL sna : **79,7 h**, 14 109 énoncés, 157 locuteurs.

| Modèle | Base | Décod. | Licence | WER / CER |
|---|---|---|---|---|
| [`waxal-benchmarking/mms-300m-waxal-sna`](https://huggingface.co/waxal-benchmarking/mms-300m-waxal-sna) | mms-300m | CTC | CC-BY-NC-4.0 ❌ | **25,0 / 4,3** |
| [`waxal-benchmarking/whisper-small-waxal-sna`](https://huggingface.co/waxal-benchmarking/whisper-small-waxal-sna) | whisper-small | enc-déc | Apache-2.0 ✅ | 26,9 / 5,1 |
| [`waxal-benchmarking/whisper-tiny-waxal-sna`](https://huggingface.co/waxal-benchmarking/whisper-tiny-waxal-sna) | whisper-tiny | enc-déc | Apache-2.0 ✅ | 31,4 / 8,9 |

### 5.3 Collection asr-africa / Makerere — courbe d'échelle

[Collection Shona](https://huggingface.co/collections/asr-africa/shona-66e1de0a076e2b2237b7c5a8) :
**32 modèles**, 4 architectures × 7 volumes (1 h → 100 h), oct. 2024.
⚠️ **Tous gated (approbation manuelle)** et 0 téléchargement/mois.

| Modèle | Base | Licence | Heures | WER / CER |
|---|---|---|---|---|
| [`asr-africa/W2V2_Bert_Afrivoice_FLEURS_Shona_100hr_v1`](https://huggingface.co/asr-africa/W2V2_Bert_Afrivoice_FLEURS_Shona_100hr_v1) | w2v-BERT 2.0 | MIT | 100 h | **20,47 / 3,77** |
| [`asr-africa/whisper_DigitalUmuganda_Afrivoice_Shona_86hr_v2`](https://huggingface.co/asr-africa/whisper_DigitalUmuganda_Afrivoice_Shona_86hr_v2) | whisper-small | Apache-2.0 | 86 h | 24,94 |
| [`asr-africa/mms-1B_all_DigitalUmuganda_Afrivoice_Shona_86hr_v1`](https://huggingface.co/asr-africa/mms-1B_all_DigitalUmuganda_Afrivoice_Shona_86hr_v1) | mms-1b-all | CC-BY-NC-4.0 ❌ | 86 h | 25,05 |
| [`asr-africa/W2V2_Bert_DigitalUmuganda_Afrivoice_Shona_86hr_v1`](https://huggingface.co/asr-africa/W2V2_Bert_DigitalUmuganda_Afrivoice_Shona_86hr_v1) | w2v-BERT 2.0 | MIT | 86 h | 28,52 / 6,08 |
| [`asr-africa/wav2vec2_xls_r_300m_…_Shona_86hr_v1`](https://huggingface.co/asr-africa/wav2vec2_xls_r_300m_DigitalUmuganda_Afrivoice_Shona_86hr_v1) | XLS-R 300M | Apache-2.0 | 86 h | 32,89 |

### 5.4 Whisper fine-tunés shona

| Modèle | Base | Licence | Données | WER |
|---|---|---|---|---|
| [`noirlab/whisper-large-v3-shona-asr`](https://huggingface.co/noirlab/whisper-large-v3-shona-asr) | whisper-large-v3 | Apache-2.0 | FLEURS `sn_zw` | **23,21** |
| [`CasperMuz/whisper-medium-sna`](https://huggingface.co/CasperMuz/whisper-medium-sna) | whisper-medium | Apache-2.0 | WAXAL | 34,16 |
| [`CasperMuz/whisper-small-sna`](https://huggingface.co/CasperMuz/whisper-small-sna) | whisper-small | Apache-2.0 | WAXAL | 37,11 |
| [`CasperMuz/wav2vec2-base-sna-cleaned`](https://huggingface.co/CasperMuz/wav2vec2-base-sna-cleaned) | wav2vec2-base | Apache-2.0 | WAXAL nettoyé | 37,73 |
| [`steja/whisper-large-shona`](https://huggingface.co/steja/whisper-large-shona) | whisper-large-v2 | Apache-2.0 | FLEURS `sn_zw` | 37,50 |
| [`steja/whisper-small-shona`](https://huggingface.co/steja/whisper-small-shona) | whisper-small | Apache-2.0 | FLEURS `sn_zw` | 49,91 |
| [`misterkissi/whisper-small-shona`](https://huggingface.co/misterkissi/whisper-small-shona) | whisper-small | CC-BY-NC-SA-4.0 ❌ | non doc. | 40,34 |

### 5.5 Non confirmé / à écarter — shona

| Élément | Statut |
|---|---|
| `dodziraynard/Shona`, `Shona2`, `whisper-small-shona-ee` | ⚠️ **mal étiquetés** — entraînés sur `ugspeechdata-**ewe**` (éwé, Ghana). **Pas des modèles shona.** |
| `alphaedge-ai/whisper-*-sna-{16384,32768}` (8 variantes) | ⚠️ **aucun audio shona** — simple élagage de vocabulaire (51 865 → 32 768/16 384 tokens) via texte `fineweb-2`. Point de départ, pas modèle ASR. |
| `buumba641/*-shona-proxy` (7 modèles) | ⚠️ le jeton shona sert de **proxy** pour transcrire tonga/nyanja/bemba. Non-shona en sortie. |
| `Kittech/*`, `dmatekenya/*`, `akera/*`, `cybux/ruzivo-shona-whisper` | ⚠️ existent, 0 dl, aucune carte, aucune métrique |
| Sirora & Mutandavari (IJIRCCE 2024/2025) | ⚠️ article réel (WER 29 %, PER 12 %, 13,7 h) mais **aucun poids ni code publié** |
| Zambezi Voice | ❌ nyanja, tonga, lozi, bemba, kikaonde, lunda — **pas de shona** (corpus zambien) |
| Mozilla Common Voice | ❌ `sn` **absent** des 294 locales de v26.0 (attention : `sd` = sindhi est présent) |
| OpenSLR, BibleTTS | ❌ aucune ressource ASR shona |
| Lelapa AI / Vulavula | ❌ shona non supporté, et API propriétaire |
| Recettes ESPnet / NeMo / SpeechBrain / icefall | ❌ aucune recette shona |

---

## 6. Dépôts de code, outillage et organisations

### 6.1 Dépôts GitHub dédiés au lingala

| Dépôt | Contenu réel | Licence | Note |
|---|---|---|---|
| [`ussenuk/CdWav2Vec-f`](https://github.com/ussenuk/CdWav2Vec-f) | **Le plus sérieux.** Scripts pré-entraînement + fine-tuning + décodage wav2vec2 pour langues congolaises. **Poids pré-entraînés et fine-tunés lingala téléchargeables** (variantes `cdmono` / `cdmulti`) | CC-BY | WER 21,4 → **18,4 avec LM**. ⚠️ poids hébergés sur Google Drive (fragile) |
| [`jnlandu/lingala-stt`](https://github.com/jnlandu/lingala-stt) | Constitution de corpus en continu : scraper **Radio Okapi** (RDC), alignement forcé Whisper, segmentation par silence, GitHub Actions toutes les 12 h | CC-BY-4.0 | ~24 fichiers (lingala, kikongo, tshiluba). Code seulement, données sur Drive |
| [`Kabongosalomon/LiSTra`](https://github.com/Kabongosalomon/LiSTra) | ⚠️ **Piège** — « Lingala Speech Translation » mais l'audio est **en anglais uniquement** (61 h train / 15 h test). Le lingala n'y est que du **texte cible**. Note 8 du papier : *« constrained by the licensing we have not released the audio files »* | MIT | 6 ⭐ |
| [`Leopold-Rony/maloba-lingala-dataset`](https://github.com/Leopold-Rony/maloba-lingala-dataset) | Dataset FR↔lingala depuis YouTube | Other | 0 ⭐ |
| [`charles-mbo/Congoles-language-dataset`](https://github.com/charles-mbo/Congoles-language-dataset) | Parallèle lingala / kikongo / swahili congolais — **texte** | — | 0 ⭐ |

**Solutions en cours du challenge WAXAL** (aucune licence, aucune étoile, mais c'est là qu'est l'activité en ce moment) :
[`jdaltonll02/asr_waxal`](https://github.com/jdaltonll02/asr_waxal) (22/07/2026, cible explicitement lin/sna/lug) ·
[`yigagilbert/waxal-zindi-challenge`](https://github.com/yigagilbert/waxal-zindi-challenge) (setup Whisper + XLS-R) ·
[`lucaneviani/google-waxal-asr-challenge`](https://github.com/lucaneviani/google-waxal-asr-challenge) (26/07/2026) ·
[`mohaskii/waxalNlp`](https://github.com/mohaskii/waxalNlp) (25/07/2026).

### 6.2 Toolkits ASR — verdict

| Toolkit | Recette dédiée ? | Détail |
|---|---|---|
| **ESPnet** | ⚠️ **générique, pas dédiée** | `egs2/fleurs/asr1` existe, mais `local/data.sh` ne code en dur aucune langue (`lang=af_za # see …/google/fleurs#dataset-structure`). Passer `lang=ln_cd` / `lg_ug` / `sn_zw` fonctionne mécaniquement — **aucune recette ni résultat publié pour ces langues** |
| **NVIDIA NeMo / Granary** | ❌ **non** | `nvidia/Granary` = **26 langues européennes** (bulgare → ukrainien), aucune langue africaine. Le seul lien NeMo ↔ Afrique centrale passe par Digital Umuganda, en **kinyarwanda** |
| **SpeechBrain** | ❌ aucune preuve | Aucune recette trouvée (absence de preuve, pas preuve d'absence) |
| **k2 / icefall** | ❌ aucune preuve | Idem |
| **Coqui STT / DeepSpeech** | ❌ non | Aucun modèle pour ces langues. Le seul modèle africain Coqui notable est `mbazaNLP/kinyarwanda-coqui-stt-model`. Coqui a cessé son activité |
| [`kevkibe/African-Whisper`](https://github.com/kevkibe/African-Whisper) | ⚠️ **archivé** | Framework de fine-tuning Whisper + déploiement (CTranslate2, diarisation, VAD). **Archivé le 09/03/2025, lecture seule**, 38 ⭐, MIT. Aucune de nos trois langues n'est nommée. ⚠️ mais l'auteur reste actif : `KevinKibe/lingala-omni-300M`, `KevinKibe/fleurs-lingala-omni` (24/07/2026) |

En pratique, **tout passe par du fine-tuning HuggingFace Transformers**. Aucun toolkit classique n'offre de recette prête pour lin/lug/sna.

### 6.3 Organisations — qui fait quoi

| Organisation | ASR sur ces langues ? | Détail |
|---|---|---|
| **Sunbird AI** 🇺🇬 | ✅ **les trois** | `asr-whisper-51-african-languages`, Apache-2.0, 04/07/2026. Le plus gros contributeur luganda. Leur dataset SALT ne contient **que** du luganda (pas de lin/sna) |
| **Digital Umuganda** 🇷🇼 | ⚠️ **détient les données, pas les modèles** | Aucun ASR lingala/shona publié (leurs ASR sont kinyarwanda/swahili). **Mais ils possèdent AfriVoice** et **ont fourni le lingala et le shona à WAXAL**. Voir §6.4 |
| **Google Research Africa** | ✅ données + challenge | WAXAL |
| **Makerere AI Lab** 🇺🇬 | ✅ benchmark + 294 modèles | [arXiv:2512.10968](https://arxiv.org/abs/2512.10968), org [`asr-africa`](https://huggingface.co/asr-africa) |
| **CMU Africa + LyngualLabs** | ✅ modèles | WAXAL-NET, org [`waxal-benchmarking`](https://huggingface.co/waxal-benchmarking) |
| **Bantu Languages Initiative** 🇨🇩 | ✅ **la seule org congolaise** | [bantulanguageinitiative.com](https://bantulanguageinitiative.com/en) — ONG « NLP et parole pour langues bantoues à faibles ressources ». `bli-asr-0` (Whisper-large-v3 + LoRA, CER 0,1703). Re-hébergent CSRC (97,8 k dl) et LRSC. Équipe : Esperant Konzo wa Konzo, Mobendza Dorval |
| **Khaya AI** (projet DONDO) | ✅ shona | `KhayaAI/w2v-bert-sna`, Apache-2.0 |
| **Crane AI Labs** 🇺🇬 | ✅ luganda + shona | NeMo FastConformer streaming |
| **Harare Institute of Technology** 🇿🇼 | ✅ shona | `manassehzw/*` — 78 h annotées, code-switching shona-anglais |
| **Masakhane** | ❌ **pas d'ASR** | 18 dépôts GitHub, **aucun dépôt speech/ASR**. Contribution = BibleTTS (TTS) et Masakhane-NLU (texte) |
| **AfricanVoices (CMU)** | ❌ TTS | 12 langues dont lingala. ⚠️ **africanvoices.tech ne résout plus en DNS** — voix non téléchargeables |
| **Lelapa AI / Vulavula** | ❌ | isiZulu, sesotho, anglais SA, afrikaans (+ swahili bêta). API commerciale fermée |
| **Mozilla Common Voice** | ❌ **0 h en lingala et shona** | Voir §6.5 |
| **Lacuna Fund** | ❌ pas de projet vocal | Aucun financement vocal lingala/RDC. Seul lien = Masakhane-NLU, **texte** |
| **CLEAR Global / TWB** | ❌ | ASR maison = haoussa, kanouri, yoruba, igbo. Les Gamayun kits contiennent bien du lingala (5 000 segments FR↔ln) mais c'est du **texte** |
| **Intron Health** | ❌ | Sahara v2 = 24 langues, aucune des trois. AfriSpeech-200 = anglais accentué |
| **Awarri / EqualyzAI / Spitch / Baamtu / Kera Health** | ❌ | Langues nigérianes, wolof, e-santé |
| **Orange** | ⚠️ **annoncé, non livré** | Communiqué du 28/11/2024 (avec OpenAI et Meta) : wolof et pulaar d'abord, extension **annoncée** au « lingala, swahili, bambara ». **Aucun modèle ni poids publié vérifiable** |

### 6.4 Le nœud Digital Umuganda

Digital Umuganda est le point de passage obligé des données lingala et shona : ils détiennent
**AfriVoice** et **ont fourni le lingala et le shona à WAXAL**.

⚠️ **Conséquence directe : ne pas additionner les volumes.** Les ~85-90 h de lingala WAXAL et les
~101 h transcrites d'AfriVoice viennent de la même organisation, avec un recouvrement très probable
mais **non vérifié**. Même logique côté shona (WAXAL 79,7 h vs AfriVoice 100 h transcrites).

### 6.5 Common Voice : le lingala et le shona ne sont pas juste absents, la collecte n'est pas ouverte

L'API officielle [`commonvoice.mozilla.org/api/v1/stats/languages`](https://commonvoice.mozilla.org/api/v1/stats/languages)
renvoie pour le lingala :

```json
{"locale":"ln","recordedHours":0,"validatedHours":0,"speakersCount":0,"is_contributable":0}
```

La locale existe au registre mais `is_contributable: 0` — **la collecte n'est même pas ouverte**.
Idem pour le shona (`sn` absent des 294 locales de v26.0). Pour comparaison : tshiluba `lua` 11 h,
**luganda `lg` 438 h**, kinyarwanda 2 003 h.

### 6.6 Le cas « OJPL » — non résolu

Une famille de **10 modèles ASR lingala** de **BrainTheos (Honoré Mbaya)** utilise un dataset `ojpl`,
dont `wav2vec2-large-mms-1b-all-lingala-ojpl` — **982 téléchargements, le modèle lingala le plus
téléchargé de Hugging Face**.

**Ce qu'est OJPL n'a pas pu être établi.** Le dataset
[`BrainTheos/ojpl`](https://huggingface.co/datasets/BrainTheos/ojpl) existe mais renvoie **401**
(privé ou gated). Les cartes de modèles ne disent que « audiofolder dataset » avec
« More information needed » partout. Le profil HF n'a ni bio, ni affiliation, ni organisation.

⚠️ Un moteur de recherche a proposé l'expansion « **Open Judicial Platform Lingala** » — **c'est une
invention non sourcée, à ne pas reprendre**. Aucune recherche ciblée ne l'a confirmée.

**Conséquence pratique** : le modèle lingala le plus téléchargé au monde est entraîné sur un corpus
dont personne ne connaît la nature, le domaine, ni le recouvrement éventuel avec les jeux de test
publics. À traiter comme non auditable.

---

## 7. Datasets

### 7.1 Vue d'ensemble

| Dataset | lin | lug | sna | Licence | Note |
|---|:-:|:-:|:-:|---|---|
| [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) | ✅ `ln_cd` | ✅ `lg_ug` | ✅ `sn_zw` | CC-BY-4.0 | **Le seul benchmark comparable pour les trois** |
| [`google/WaxalNLP`](https://huggingface.co/datasets/google/WaxalNLP) | ✅ `lin_asr` | ✅ `lug_asr` | ✅ `sna_asr` | CC-BY-4.0 / CC-BY-SA-4.0 | 19 langues ASR, ~1 250 h, créé 19 janv. 2026, 73 k dl/mois |
| [`DigitalUmuganda/AfriVoice`](https://huggingface.co/datasets/DigitalUmuganda/AfriVoice) | ✅ 517,13 h (100,98 h transcrites) | — | ✅ 574,16 h (100 h transcrites) | CC-BY-4.0 | Description d'images ; pas de split officiel |
| Mozilla Common Voice v26.0 | ❌ **0 h — collecte pas ouverte** (§6.5) | ✅ **436,9 h validées** | ❌ absent | CC0-1.0 | Le luganda est le 3ᵉ corpus africain |
| [`google/fleurs-r`](https://huggingface.co/datasets/google/fleurs-r) | ✅ `ln_cd` | ✅ `lg_ug` | ✅ `sn_zw` | CC-BY-4.0 | FLEURS avec audio restauré (Miipher) |
| [`Sunbird/salt`](https://huggingface.co/datasets/Sunbird/salt) | — | ✅ | — | CC-BY-SA-4.0 | ⚠️ gated |
| [`espnet/mms_ulab_v2`](https://huggingface.co/datasets/espnet/mms_ulab_v2) | ✅ | ✅ | ✅ | — | non supervisé, 4 023 langues |

### 7.2 Détail par langue

**Lingala**

| Dataset | Contenu | Licence |
|---|---|---|
| FLEURS `ln_cd` | 3 350 train / 209 val / 478 test. ⚠️ **volume contesté** : ~12 h selon une lecture, **~21,9 h** (18,24 / 1,07 / 2,58) selon une autre. Le papier FLEURS ne donne pas la ventilation par langue. 🔴 **contaminé** — voir piège n° 13 | CC-BY-4.0 |
| FLEURS-R `ln_cd` | idem, audio restauré (Miipher) | CC-BY-4.0 |
| WAXAL `lin_asr` | **71,9 h** train / 9,3 h val / 9,3 h test — 14 400 / 1 844 / 1 866 énoncés, 95 locuteurs (chiffres du papier WAXAL-NET ; une estimation par octets donne ~85 h au total). Non gated. + split `unlabeled` de 19,35 Go (~336 h) | CC-BY-SA-4.0 |
| [`KasuleTrevor/Lingala_100hrs`](https://huggingface.co/datasets/KasuleTrevor/Lingala_100hrs) | **110,7 h** (AfriVoice+LRSC+FLEURS), 100/5,1/5,6 h — le plus pratique clé en main | CC-BY-4.0 |
| **LRSC** ([Mendeley 28x8tc9n9k](https://data.mendeley.com/datasets/28x8tc9n9k/1)) | **4,3 h**, 2 849 énoncés, 32 locuteurs (Kinshasa) | CC-BY |
| **Congolese Speech Radio Corpus** (même DOI) | **274,1 h de lingala NON transcrit** (+ kikongo 174,4 h, tshiluba 112,8 h, swahili congolais 191,1 h) | CC-BY |
| **BibleTTS** lingala | **71,6 h alignées** (15 117 éch.) / 151,7 h non alignées | CC-BY-SA-4.0 |
| **OpenBibleTTS** lingala | **128,49 h**, 28 790 échantillons | — |
| [`shunyalabs/lingala-speech-dataset`](https://huggingface.co/datasets/shunyalabs/lingala-speech-dataset) | 4 420 lignes, 5,11 Go | ⚠️ non déclarée |

**Luganda**

| Dataset | Contenu | Licence |
|---|---|---|
| Common Voice 26.0 `lg` | **560,5 h totales / 436,9 h validées**, 348 837 clips, 672 locuteurs ; test = 13 399 clips | **CC0-1.0** |
| FLEURS `lg_ug` | 12,64 h (2 478) / 1,39 h (306) / **3,40 h (723 test)** | CC-BY-4.0 |
| WAXAL `lug_asr` | **37,3 h** (5 455) / 4,6 h (664) / **4,3 h (638 test)** + 91 718 énoncés non transcrits | CC-BY-SA-4.0 |
| Sunbird SALT | `multispeaker-lug` 5 002/103/99 · `studio-lug` 2 395/50/43 | CC-BY-SA-4.0 ⚠️ gated |
| [Makerere Radio Speech Corpus](https://zenodo.org/doi/10.5281/zenodo.5855017) | **155 h** dont ~20 h transcrites (radio) | 🔴 **CC-BY-NC-ND-4.0** — pas de dérivés |
| Yogera (Makerere) | 253,2 h transcrites toutes langues ; ventilation lug non publiée | ⚠️ non vérifiée |
| [`cdli/ugandan_luganda_nonstandard_speech_v1.0`](https://huggingface.co/datasets/cdli/ugandan_luganda_nonstandard_speech_v1.0) | 8 137 éch., 59 locuteurs (parole atypique) | CC-BY-SA-4.0 |
| [`allandclive/LugandaSoloSpeech_1K`](https://huggingface.co/datasets/allandclive/LugandaSoloSpeech_1K) | **> 1 000 h NON transcrites** (radio + YouTube) | ⚠️ non déclarée |

**Shona**

| Dataset | Contenu | Licence |
|---|---|---|
| FLEURS `sn_zw` | ~12 h, splits officiels | CC-BY-4.0 |
| WAXAL `sna_asr` | **79,7 h**, 14 109 énoncés, 157 locuteurs | CC-BY-4.0 / CC-BY-SA-4.0 |
| AfriVoice shona | **574,16 h dont 100 h transcrites** | CC-BY-4.0 |
| [`badrex/shona-speech`](https://huggingface.co/datasets/badrex/shona-speech) | ~72 h, 17 585 éch. (13 000/2 250/2 290) | ⚠️ non déclarée |
| `manassehzw/sna-dataset-annotated` | **78 h**, ~15 239 lignes ; inclut du **code-switching shona-anglais** | ⚠️ accès restreint |
| Omnilingual ASR | **220,2 h** shona en entraînement | CC-BY-4.0 |

### 7.3 Le projet WAXAL — provenance

- **Papier** : *WAXAL: A Large-Scale Multilingual African Language Speech Corpus*, Diack et al. —
  [arXiv:2602.02734](https://arxiv.org/abs/2602.02734)
- **Collecte** : janvier 2021 → mars 2024
- **Financement** : **Google** et la **Gates Foundation**, sous accord de mise à disposition ouverte
- **Partenaires** : Makerere University (5 langues ASR / 4 TTS), University of Ghana (6 / 2),
  Digital Umuganda (4 ASR), Media Trust (4 TTS), Loud and Clear, AIMS Sénégal
- **Méthode** : *image-prompted speech* — les participants décrivent des images (≥ 50 thèmes),
  enregistrement ≥ 15 s dans leur environnement naturel
- **Seuls 10 % de l'audio collecté ont été transcrits**, par des experts linguistiques locaux rémunérés
- **Licence** : CC-BY-4.0 (papier + blog Google) ; la carte HF mentionne aussi CC-BY-SA-4.0 pour
  certains fournisseurs ⚠️

⚠️ **Volumétrie divergente selon les sources :**

| Source | Langues | ASR | TTS |
|---|---|---|---|
| Papier arXiv 2602.02734, Table 1 | ASR 14 / TTS 10 | ~1 250 h, 224 767 instances, 1,7 To | ~186 h, 17 660 instances |
| Carte HF `google/WaxalNLP` | ASR 19 / TTS 17 | ~1 250 h | > 180 h |
| Blog Google Research | 27 | ~1 846 h | > 565 h |

### 7.4 🔴 Point bloquant : Common Voice n'est plus sur Hugging Face

Depuis **octobre 2025**, `huggingface.co/datasets/mozilla-foundation/common_voice_17_0` est **vide**
(2,88 kB). Les corpus Common Voice sont désormais distribués **exclusivement** via
[Mozilla Data Collective](https://mozilladatacollective.com/datasets).
Tout pipeline qui fait `load_dataset("mozilla-foundation/common_voice_XX")` **casse**.

---

## 8. Benchmarks et scores publiés

### 8.1 Meta Omnilingual ASR — CER officiels (`omniASR_LLM_7B`)

Source : [`per_language_results_table_7B_llm_asr.csv`](https://github.com/facebookresearch/omnilingual-asr/blob/main/per_language_results_table_7B_llm_asr.csv)

| Langue | Heures d'entraînement | CER |
|---|---:|---:|
| `sna_Latn` (shona) | 220,2 | **1,9** |
| `lin_Latn` (lingala) | 168,2 | **3,9** |
| `lug_Latn` (luganda) | 178,2 | **4,2** |

Contexte : CER < 10 sur 78 % des 1 600+ langues ; 6,2 % CER sur FLEURS-102. CER moyen par bucket —
High 3,13 (7B-LLM) / 3,7 (7B-CTC) ; Mid 3,0 / 4,4 ; Low 18,0 / 18,6. Le lingala est classé bucket
**High-resource** (Table 25, > 50 h annotées).

⚠️ Le corpus publié [`facebook/omnilingual-asr-corpus`](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus)
**ne contient pas ces heures** — ni le lingala, ni le luganda. Les 168,2 h / 178,2 h / 220,2 h viennent
d'**AllASR**, un agrégat interne non redistribué. Les scores sont donc reproductibles en inférence,
pas en entraînement.

### 8.2 Sunbird — WER/CER publiés sur la carte HF

| Code | Langue | WER | CER | n | Jeu d'éval |
|---|---|---:|---:|---:|---|
| `lug` | Luganda | **0,109** | **0,022** | 103 | SALT `multispeaker-*` dev |
| `sna` | Shona | **0,196** | **0,050** | 147 | dev des corpus d'entraînement |
| `lin` | Lingala | **0,243** | **0,104** | 193 | idem |

Le modèle se compare (graphique de la carte) à Gemini 3 Flash, GPT-4o Transcribe et OmniASR.

### 8.3 WAXAL-NET (arXiv:2606.02375) — le seul benchmark couvrant les trois langues

Filtrage appliqué : durée ≥ 1,5 s, débit ≤ 4 mots/s.

**Test WAXAL (parole spontanée), WER / CER**

| Modèle | Régime | lin | lug | sna |
|---|---|---|---|---|
| MMS-300M | fine-tuné | **42,6 / 18,9** | **16,9 / 3,4** | **25,0 / 4,3** |
| Whisper Small (244M) | fine-tuné | 42,7 / 21,7 | 21,6 / 5,5 | 26,9 / 5,1 |
| Whisper Tiny (39M) | fine-tuné | 49,0 / 30,9 | 33,8 / 12,8 | 31,4 / 8,9 |
| Omnilingual-1B | zero-shot | 45,3 / 25,1 | 42,9 / 8,5 | — |
| MMS-1B | zero-shot | 44,7 / 24,8 | 32,1 / 6,7 | 36,9 / 8,9 |
| Whisper Large-v3 | zero-shot | 93,0 / 64,0 | — | 112,4 / 29,9 |

**Test FLEURS hors-domaine (300 énoncés échantillonnés), lingala, WER / CER**

| Modèle | WER | CER |
|---|---|---|
| **Omnilingual-1B (zero-shot)** | **18,4** | **5,6** |
| MMS-300M (FT WAXAL) | 38,3 | 12,8 |
| Whisper Small (FT WAXAL) | 39,5 | 18,7 |
| Whisper Tiny (FT WAXAL) | 63,9 | 42,9 |
| Whisper Large-v3 (zero-shot) | 77,0 | 20,9 |
| MMS-1B (zero-shot) | **101,2** | 76,9 |

> Deux enseignements majeurs. **(a)** Omnilingual est l'état de l'art zero-shot en lingala et de très
> loin — sous licence Apache-2.0, contrairement à MMS. **(b)** MMS-1B s'effondre hors de son domaine
> d'entraînement (44,7 sur WAXAL → 101,2 sur FLEURS), ce qui est contre-intuitif et important à savoir.

> ⚠️ **L'effet du filtrage est massif** : sans le filtrage (durée ≥ 1,5 s, débit ≤ 4 mots/s), le WER de
> Whisper-Tiny en lingala passe de **113,5 % à 49,0 %**. À documenter explicitement dans tout classement.

### 8.4 Benchmarking ASR Models for African Languages (arXiv:2512.10968, Makerere)

Nahabwe et al., Deep Learning Indaba 2025. Checkpoints : Whisper-**small**, XLS-R **300M**,
w2v-BERT 2.0 **600M**, MMS **1B**. WER / CER.

**Lingala** (FLEURS + AfriVoice + LRSC + AMMI ; corpus texte LM : 9 025 326 mots)

| Modèle | 1 h | 5 h | 10 h | 20 h | 50 h | 100 h |
|---|---|---|---|---|---|---|
| XLS-R | 77,02/28,44 | 30,18/9,05 | 23,25/7,78 | 22,16/6,70 | 19,85/9,38 | **18,82/5,69** |
| w2v-BERT | **33,36/11,52** | 29,92/11,50 | 29,33/10,90 | 28,78/10,97 | 24,65/9,35 | 24,19/9,59 |
| w2v-BERT + KenLM | 31,27/11,19 | 27,40/9,91 | 26,94/9,63 | 25,36/9,15 | 23,13/8,28 | 22,74/8,52 |
| Whisper | 43,29/18,72 | 40,84/18,99 | 32,63/13,78 | 29,61/12,07 | 28,23/11,41 | 25,25/10,21 |
| MMS | 51,30/20,98 | 32,43/10,96 | 27,61/9,31 | 26,79/9,13 | 24,59/8,48 | 23,96/8,32 |

> Cas notable : le LM **dégrade** XLS-R en lingala au-delà de 5 h (XLS-R-LM 100 h : 25,39 vs 18,82 sans LM).

**Luganda** (FLEURS, parole lue)

| Modèle | 1 h | 10 h | 50 h | 200 h |
|---|---|---|---|---|
| XLS-R | 93,35/26,94 | 59,95/13,52 | 49,67/10,54 | 40,51/7,78 |
| w2v-BERT | 55,69/11,63 | 49,09/9,86 | 44,26/8,57 | 39,75/7,41 |
| **w2v-BERT + KenLM 5-gram** | **38,16/8,32** | **28,88/6,29** | **21,93/4,89** | **16,30/3,72** |
| Whisper-small | 98,91/37,34 | 48,15/11,92 | 30,06/7,54 | **20,45/5,54** |
| MMS-1B | 58,99/15,86 | 51,24/11,85 | 48,49/10,21 | 42,69/8,56 |

**Shona** (AfriVoice, parole descriptive)

| Modèle | 1 h | 10 h | 50 h | 100 h |
|---|---|---|---|---|
| XLS-R | 100,00/99 | 53,07/10 | 30,71/5 | 25,83/4 |
| w2v-BERT | **34,73/6** | 27,23/5 | 23,54/4 | 22,56/4 |
| **w2v-BERT + KenLM** | 34,50/6 | **12,92/5** | **8,61/2** | **9,28/2** |
| Whisper-small | 61,24/17 | 37,30/12 | 26,75/7 | 30,92/7 |
| MMS-1B | 100,00/96 | 28,20/5 | 24,60/4 | 23,70/4 |

**Conclusions du papier** : MMS et w2v-BERT sont les plus efficaces en très bas régime (1-10 h) ;
XLS-R monte le mieux en échelle ; Whisper excelle en régime moyen ; le décodage avec LM n-gramme
apporte des gains massifs en CTC.

### 8.5 Autres scores lingala vérifiés dans la littérature

| Jeu de test | Modèle | WER | CER | Source |
|---|---|---|---|---|
| FLEURS `ln_cd` | w2v-bert-51 (0,6 B) | — | **6,1** | FLEURS Table 7 |
| FLEURS `ln_cd` | mSLAM (0,6 B) | — | 6,8 | FLEURS Table 7 |
| FLEURS-102 | MMS 1B (FT FLEURS + FL LM) | — | **4,3** test / 4,0 dev | MMS Table A3 |
| FLEURS | Whisper large-v2 | **75,6** | — | Whisper Table 13 |
| FLEURS | Whisper large | 76,8 | — | Whisper Table 13 |
| FLEURS | Whisper medium | 83,2 | — | Whisper Table 13 |
| FLEURS | Whisper small | 91,3 | — | Whisper Table 13 |
| FLEURS | Whisper base | 96,7 | — | Whisper Table 13 |
| FLEURS | Whisper tiny | 105,4 | — | Whisper Table 13 |
| FLEURS (3 h FT) | **AfriHuBERT 95M** | **27,1 ± 0,4** | **8,7** | AfriHuBERT T4/T9 |
| FLEURS (3 h FT) | mHuBERT-147 | 28,0 | — | AfriHuBERT |
| **LRSC test** (lecture) | **MMS-1B-all** | **16,5** ⚠️ | — | Kimanuka T6 |
| LRSC test | CdWav2Vec (multi) | 21,4 ⚠️ | 6,81 ⚠️ | Kimanuka T6 |
| LRSC test | XLSR-53 | 24,0 ⚠️ | 6,8 ⚠️ | Kimanuka T6 |
| LRSC test | T-DNN (Kaldi) | 33,2 ⚠️ | 13,3 ⚠️ | Kimanuka T6 |

> ⚠️ **Kimanuka et al., *Data in Brief* 52 (2024) 109796** — la version PMC affiche les en-têtes de la
> Table 6 dans l'ordre « CER | WER », ce qui est incohérent (colonne 1 > colonne 2 partout). La seule
> lecture cohérente est colonne 1 = WER, colonne 2 = CER. **À vérifier sur le PDF ScienceDirect avant
> tout usage dans un leaderboard.** Sous cette réserve, MMS-1B-all à 16,5 % WER est le meilleur chiffre
> lingala en parole lue trouvé dans toute la littérature.

### 8.6 AfriHuBERT — données lingala de pré-entraînement

BibleTTS 54,0 h + VoxLingua107 77,8 h = **131,8 h**. AfriHuBERT (95 M params) atteint **27,1 % WER en
lingala avec seulement 3 h de fine-tuning** — le meilleur rapport données/performance de tout ce corpus
de résultats.

⚠️ Ce papier indique que XLSR-128 couvre `lin`, ce qui **contredit** la Table D.1 de *Voice of a
Continent* (XLS-R « – » pour le lingala).

### 8.7 Voice of a Continent / SimbaBench

[arXiv:2505.18436](https://arxiv.org/abs/2505.18436) · [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.559/)

Lingala : **présent dans la collecte (201,62 h), en TTS et en SLID, mais AUCUN jeu de test ASR
lingala**. Le fine-tuning ASR Simba a utilisé 215 h (5 h/langue) sur 43 langues africaines, le lingala
n'en fait pas partie. Le luganda a un test set (`asr_test_lug`, 1 000 ex. / 1,65 h) mais les scores par
langue n'ont pas pu être extraits du PDF.

---

## 9. Pièges pour la construction d'un leaderboard

1. **Le domaine domine tout.** Les mêmes modèles passent de ~18-25 % WER sur FLEURS/lecture à
   ~42-45 % WER sur parole spontanée WAXAL. Un classement unique tous jeux de test confondus n'a
   aucun sens — il faut classer **par jeu de test**.

2. **Les WER publiés ne sont pas comparables entre eux.** Les 3-5 % annoncés par certains modèles
   (KhayaAI, sulaimank-punct) sont mesurés *in-domain* sur des splits privés. Les mêmes architectures
   font 20-25 % sur AfriVoice/WAXAL. Mélanger les deux dans un même classement serait trompeur.

3. **Le filtrage change les chiffres du simple au double.** WAXAL-NET filtre à durée ≥ 1,5 s et
   débit ≤ 4 mots/s : le WER de Whisper-Tiny en lingala passe de 113,5 % à 49,0 % rien qu'avec ça.
   Le protocole de filtrage doit être publié avec les scores.

4. **Beaucoup de modèles sont gated.** Toute l'organisation `asr-africa` et la plupart des
   `sulaimank/*` sont en approbation **manuelle** ; les modèles Sunbird et `Sunbird/salt` sont en
   `auto`. Un worker d'évaluation automatique échouera sans token HF ayant accepté les conditions.

5. **CC-BY-NC exclut l'usage commercial** : toute la famille MMS, SeamlessM4T (v1/v2/Streaming),
   XEUS, mHuBERT-147, `Sunbird/asr-mms-salt`, et toutes les baselines `waxal-benchmarking/mms-300m-*`.

6. **~10 modèles n'ont aucune licence déclarée.** Juridiquement, l'absence de licence n'est pas une
   autorisation d'usage.

7. **Whisper zero-shot est inutilisable** sur ces langues : WER 75,6 % en lingala (meilleur cas du
   papier officiel), 93,0 % sur parole spontanée, 112,4 % en shona. Utile comme borne basse, pas
   comme référence.

8. **Modèles mal étiquetés à filtrer** : `dodziraynard/Shona*` (en réalité éwé),
   `alphaedge-ai/whisper-*-sna-*` (aucun audio shona, simple élagage de vocabulaire),
   `buumba641/*-shona-proxy` (shona utilisé comme proxy pour d'autres langues),
   `Tobius/lugandawav2vec` (c'est un Whisper malgré le nom), `Bateesa/mms-300m-ugandan` (WER 100 %),
   `Elod1e/whisper-small-lingala-qlora` (WER ~100 %).

9. **Le leaderboard Zindi Mozilla Luganda ASR (2021-2022) est corrompu** par une
   [fuite de données documentée](https://zindi.africa/competitions/mozilla-luganda-automatic-speech-recognition/discussions/9606)
   (WER 0,0005 obtenu par k-NN retrouvant le test dans Common Voice). Ne pas l'utiliser comme référence.

10. **AfriSpeech-200 est un piège récurrent** : c'est de l'anglais **accentué** africain, pas de la
    parole en langue africaine. « Luganda » y désigne un accent, pas la langue parlée.

11. **Ne pas se fier aux tags de langue Hugging Face.** SeamlessM4T est taggé `ln` mais ne couvre pas
    le lingala ; `mms-1b-l1107` est présenté comme couvrant 1 107 langues mais `lin` est absent de son
    `vocab.json`.

12. **LiSTra n'est pas de l'ASR lingala** — c'est de la traduction parole anglaise → texte lingala.
    Le WER rapporté porte sur le décodeur anglais. Le papier est régulièrement mal cité.

13. 🔴 **Contamination FLEURS massive en lingala.** C'est le piège le plus coûteux :
    - `shunyalabs/lingala-speech-dataset` reprend **exactement** les splits dev/test de FLEURS `ln_cd`
      (209 / 478 énoncés) ;
    - `KasuleTrevor/Lingala_100hrs` inclut FLEURS ;
    - `noirlab/whisper-large-v3-lingala-asr` annonce 14,83 % de WER **parce qu'il est entraîné sur
      FLEURS** ;
    - la capacité ASR lingala de MMS vient de FLEURS, pas des données bibliques (`lin` est dans
      `mms-1b-fl102`, **absent** de `mms-1b-l1107`).

    **Un test set FLEURS n'est plus held-out pour la majorité des modèles lingala publiés.** Cela
    invalide FLEURS comme jeu de test principal en lingala, alors qu'il reste défendable en luganda
    et en shona.

14. **Double comptage WAXAL / AfriVoice.** Les corpus lingala et shona des deux jeux viennent tous
    deux de **Digital Umuganda**. Recouvrement très probable, non vérifié. Ne pas additionner les
    ~85-90 h de WAXAL lingala et les ~101 h transcrites d'AfriVoice.

15. **Aucun test set lingala public, multi-domaine et de taille correcte n'existe.** Le test LRSC
    fait 0,1 h / 180 énoncés ; `BantuLanguagesInitiative/lingala_real_eval_benchmark_croped` fait
    **5 clips**. Le test WAXAL (1 866 énoncés) est le seul de taille décente, mais il sert de base à
    la compétition Zindi et sera donc sur-ajusté dès août 2026. C'est exactement le créneau qu'un jeu
    de test privé / held-out viendrait combler — la même logique que le 3ᵉ jeu de test JML Fon déjà
    en place pour le fongbé dans ce dépôt.

16. **Le modèle lingala le plus téléchargé n'est pas auditable.**
    `BrainTheos/wav2vec2-large-mms-1b-all-lingala-ojpl` (982 dl/mois) est entraîné sur un dataset
    `ojpl` qui renvoie 401. Nature, domaine et recouvrement avec les jeux de test publics : inconnus.
    Voir §6.6.

---

## 10. Recommandations

### Pour une référence zero-shot / baseline de leaderboard

1. **`facebook/omniASR-CTC-1B`** (ou `-3B`) — Apache-2.0, usage commercial libre, CTC très rapide
   (16-96× le 7B), couvre les trois langues nativement, CER officiels 1,9 à 4,2, et **18,4 % WER
   zero-shot sur FLEURS lingala** — état de l'art. C'est aujourd'hui la seule famille combinant
   couverture complète + licence permissive + poids ouverts.
   ⚠️ Réserve : la composition d'AllASR n'étant pas publiée (§8.1), on ne peut pas exclure que FLEURS
   y figure. Le « zero-shot » porte sur l'absence de fine-tuning, pas sur une garantie de non-exposition.
2. **`facebook/omniASR-LLM-7B`** si la qualité prime sur la vitesse (~17 GiB VRAM).
3. **`Sunbird/asr-whisper-51-african-languages`** — Apache-2.0, publié en juillet 2026, WER 0,109
   (lug) / 0,196 (sna) / 0,243 (lin). Nécessite d'accepter le gating HF. Bonne référence
   « spécialisée Afrique ».

### Pour fine-tuner sur ses propres données

1. **`facebook/w2v-bert-2.0`** (580 M, **MIT**) — le meilleur rapport qualité/effort. Le benchmark
   Makerere le montre systématiquement le plus efficace en très bas régime (shona 34,73 % WER dès
   1 h ; lingala 33,36 %), il couvre les trois langues au pré-entraînement, et MIT est la licence la
   plus permissive du lot.
2. **`facebook/omniASR-W2V-1B` / `-3B`** (Apache-2.0) — encodeur SSL le plus récent, vu 1 600+ langues
   dont les trois cibles.
3. **`facebook/wav2vec2-xls-r-300m`** (Apache-2.0) — à privilégier au-delà de **50-100 h par langue** :
   c'est le modèle qui monte le mieux en échelle (lingala 18,82 % WER à 100 h, meilleur score CTC sans LM).
4. **`openai/whisper-large-v3` / `-turbo`** — pertinent pour **lin** et **sna** (tokens `ln`/`sn`
   natifs) ; pour **lug**, il faut réassigner un token inutilisé, exactement ce que fait Sunbird
   (`lug` → 50332).

### Deux leviers à fort rendement

- **Ajouter un LM n-gramme (KenLM 5-gram) au décodage CTC.** Gains décisifs mesurés :
  shona 10 h 27,23 → **12,92 %** WER ; luganda 200 h 39,75 → **16,30 %** ; luganda dysarthrique
  27,87 → 24,03. Meilleur rapport gain/coût pour un socle CTC. Exception : dégrade XLS-R en lingala
  au-delà de 5 h.
- **`google/WaxalNLP`** (CC-BY, janvier 2026) fournit des données ASR pour les trois langues
  simultanément — la ressource la plus fraîche et la plus homogène disponible.

### Ressources sous-exploitées

- **Congolese Speech Radio Corpus** : 274,1 h de lingala non annoté (+ 3 autres langues congolaises),
  CC-BY. Matière première pour du pré-entraînement SSL ou du pseudo-étiquetage.
- **`allandclive/LugandaSoloSpeech_1K`** : > 1 000 h de luganda non transcrit (radio + YouTube).
- **BibleTTS lingala** : 71,6 h alignées, CC-BY-SA-4.0, explicitement « commercial-friendly ».
- [`jnlandu/lingala-stt`](https://github.com/jnlandu/lingala-stt) : pipeline déjà écrit pour scraper
  **Radio Okapi** (RDC) et aligner avec Whisper, en exécution automatique toutes les 12 h. Un point de
  départ pour constituer un corpus lingala de domaine radio — donc **non contaminé** par FLEURS.
- [`ussenuk/CdWav2Vec-f`](https://github.com/ussenuk/CdWav2Vec-f) : poids wav2vec2 pré-entraînés sur
  langues congolaises, téléchargeables. WER lingala 21,4 → 18,4 avec LM. ⚠️ hébergés sur Google Drive,
  à archiver si vous en dépendez.

### Choix de jeu de test pour un leaderboard reproductible

Le choix diffère **par langue**, à cause de la contamination FLEURS en lingala (piège n° 13).

| Langue | Test principal | Test secondaire | À éviter |
|---|---|---|---|
| **Lingala** | 🔴 **aucun jeu public satisfaisant.** Un **jeu privé / held-out** est la seule option propre — voir piège n° 15 | WAXAL `lin_asr` test (1 866 én.) pour la comparabilité aux baselines publiées | **FLEURS `ln_cd`** — contaminé pour la majorité des modèles publiés |
| **Luganda** | **FLEURS `lg_ug`** test (723 én., 3,40 h, CC-BY-4.0, non gated) | WAXAL `lug_asr` test (638 én.) · Common Voice `lg` test (13 399 clips, CC0) | Makerere Radio Corpus (CC-BY-NC-ND, dérivés interdits) |
| **Shona** | **FLEURS `sn_zw`** test | WAXAL `sna_asr` test | — |
| Les trois | — | — | AfriSpeech-200 (audio **anglais**) |

Dans tous les cas, publier explicitement le **protocole de filtrage et de normalisation** avec les
scores (cf. piège n° 3), et classer **par jeu de test**, jamais en agrégat (cf. pièges n° 1 et 2).

---

## 11. Sources

### Papiers

| Référence | URL |
|---|---|
| MMS — *Scaling Speech Technology to 1,000+ Languages* | https://arxiv.org/abs/2305.13516 |
| Omnilingual ASR (Meta, 2025) | https://arxiv.org/abs/2511.09690 · https://github.com/facebookresearch/omnilingual-asr |
| Whisper (OpenAI) | https://arxiv.org/abs/2212.04356 |
| SeamlessM4T v1 / v2 | https://arxiv.org/abs/2308.11596 · https://arxiv.org/abs/2312.05187 |
| FLEURS | https://arxiv.org/abs/2205.12446 |
| XTREME-S | https://arxiv.org/abs/2203.10752 |
| **WAXAL** (corpus) | https://arxiv.org/abs/2602.02734 |
| **WAXAL-NET** (benchmark 19 langues) | https://arxiv.org/abs/2606.02375 |
| **Benchmarking ASR Models for African Languages** (Makerere) | https://arxiv.org/abs/2512.10968 |
| Voice of a Continent / SimbaBench | https://arxiv.org/abs/2505.18436 · https://aclanthology.org/2025.emnlp-main.559/ |
| AfriHuBERT | https://arxiv.org/abs/2409.20201 |
| XEUS (ESPnet) | https://arxiv.org/abs/2407.00837 |
| DONDO (Khaya AI) | https://arxiv.org/html/2607.21540 |
| Kimanuka, wa Maina & Büyük — corpus congolais | *Data in Brief* 52 (2024) 109796 · DOI 10.1016/j.dib.2023.109796 |
| BibleTTS | https://arxiv.org/abs/2207.03546 |
| OpenBibleTTS | https://arxiv.org/abs/2606.09553 |
| AfriSpeech-200 | https://arxiv.org/abs/2310.00274 |
| LiSTra (⚠️ traduction, pas ASR) | https://aclanthology.org/2022.dclrl-1.8/ |
| Revue systématique ASR africain | https://arxiv.org/abs/2510.01145 |
| Makerere Radio Speech Corpus (LREC 2022) | https://aclanthology.org/2022.lrec-1.208/ |

### Organisations Hugging Face

| Org | Contenu |
|---|---|
| [`asr-africa`](https://huggingface.co/asr-africa) | 294 modèles (Makerere) — grilles par volume d'heures, lin/lug/sna |
| [`waxal-benchmarking`](https://huggingface.co/waxal-benchmarking) | 81 modèles, 19 langues — baselines WAXAL-NET |
| [`Sunbird`](https://huggingface.co/Sunbird) | Sunbird AI (Ouganda) — luganda et 51 langues africaines |
| [`CraneAILabs`](https://huggingface.co/CraneAILabs) | NeMo FastConformer streaming, luganda + shona |
| [`UBC-NLP`](https://huggingface.co/UBC-NLP) | Famille Simba (S/W/X/M/H) |
| [`KhayaAI`](https://huggingface.co/KhayaAI) | Projet DONDO — shona |
| [`sulaimank`](https://huggingface.co/sulaimank) | Soumissions WAXAL Challenge, les trois langues ⚠️ gated |

### Dépôts GitHub

| Dépôt | URL |
|---|---|
| Omnilingual ASR (Meta) | https://github.com/facebookresearch/omnilingual-asr |
| seamless_communication (table de langues officielle) | https://github.com/facebookresearch/seamless_communication |
| CdWav2Vec-f (langues congolaises, poids lingala) | https://github.com/ussenuk/CdWav2Vec-f |
| lingala-stt (scraper Radio Okapi) | https://github.com/jnlandu/lingala-stt |
| LiSTra (⚠️ audio anglais) | https://github.com/Kabongosalomon/LiSTra |
| African-Whisper (⚠️ archivé 03/2025) | https://github.com/kevkibe/African-Whisper |
| Zambezi Voice (⚠️ pas de shona) | https://github.com/unza-speech-lab/zambezi-voice |
| cv-dataset (statistiques Common Voice) | https://github.com/common-voice/cv-dataset |
| Yogera Dataset Metadata (Makerere) | https://github.com/AI-Lab-Makerere/Yogera-Dataset-Metadata |
| Solutions WAXAL en cours | `jdaltonll02/asr_waxal` · `yigagilbert/waxal-zindi-challenge` · `lucaneviani/google-waxal-asr-challenge` · `mohaskii/waxalNlp` |

### API et endpoints utiles

| Ressource | URL |
|---|---|
| Statistiques Common Voice par locale | https://commonvoice.mozilla.org/api/v1/stats/languages |
| Couverture MMS par langue et par tâche | https://dl.fbaipublicfiles.com/mms/misc/language_coverage_mms.html |
| Résultats Omnilingual par langue (CSV) | https://github.com/facebookresearch/omnilingual-asr/blob/main/per_language_results_table_7B_llm_asr.csv |
| Leaderboard WAXAL-NET | https://waxalnet.vercel.app/ |
| Corpus congolais LRSC + CSRC (Mendeley) | https://data.mendeley.com/datasets/28x8tc9n9k/1 |
| BibleTTS / OpenSLR 129 | http://www.openslr.org/129/ |

### Compétitions

| Compétition | URL | Statut |
|---|---|---|
| **Google WAXAL ASR Challenge** | https://zindi.africa/competitions/google-waxal-asr-challenge | 🔴 clôture **2 août 2026** |
| Zindi Mozilla Luganda ASR (2021-22) | https://zindi.africa/competitions/mozilla-luganda-automatic-speech-recognition | ⚠️ fuite de données, leaderboard vide |
| GIZ NLP Agricultural Keyword Spotter | https://zindi.africa/competitions/giz-nlp-agricultural-keyword-spotter | ⚠️ keyword spotting, pas ASR |
