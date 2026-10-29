# fon-tts-bench — benchmark de synthèse vocale (TTS) pour le fon

Ce dépôt fournit **un jeu de test figé, des juges figés et un script de notation figé**. Ensemble, ils permettent de comparer tous les modèles TTS fon sur la même base et d'alimenter un **leaderboard**.

Il contient aussi les scripts qui font parler les modèles de référence du laboratoire fonglab (OmniVoice affiné, VITS entraîné de zéro, MMS affiné), ainsi que leur fiche : base, architecture, taille, licence, vitesse, liens.

> Version **v1** — 29/10/2026. Jeu de test : `data/test_1KI_01.csv`, sha256 `396ea1317a34383b6f9cdd0866b847908742bf67b904fab536f824a5737c053d`.

---

## 1. Principe

Un TTS reçoit 104 phrases fon. Il produit un fichier audio par phrase. **Deux modèles de reconnaissance vocale (ASR) indépendants** retranscrivent ensuite cet audio. Plus la transcription est proche du texte d'origine, plus la voix est **intelligible**.

On mesure, pour chaque juge :

| Métrique | Définition |
|---|---|
| **WER** | taux d'erreur sur les mots, **tons compris** (un mot dont le ton est faux compte comme une erreur) |
| **WER sans tons** | même chose après suppression des 3 marques de ton (U+0300, U+0301, U+030C). L'écart avec le WER mesure les erreurs de ton. |
| **CER** | taux d'erreur sur les caractères, tons compris |

Les **vrais enregistrements** des 104 phrases sont notés de la même façon. Ils donnent le **plafond humain** : un TTS ne peut pas, raisonnablement, faire mieux que la vraie voix selon un juge donné.

## 2. Jeu de test (figé)

| | |
|---|---|
| Fichier | `data/test_1KI_01.csv` (colonnes `id, source_key, book, chapter, text, duration_s`) |
| Contenu | **104 phrases** du **1er livre des Rois, chapitre 1**, Bible fon |
| Volume | 18,0 min d'audio humain, **1 856 mots** |
| Audio humain | jeu de données HF privé `asrDIL/fonglab-tts-bench` (`audio_humain/<id>.wav`, 16 kHz mono) |
| Origine | test Bible gelé du labo le 01/10/2026 (`splits/bible_test.txt`, graine 20261001), chapitre « 1KI 1 ». Le titre de chapitre « Axɔ́sú 1 » est retiré, car il contient un chiffre. |

**Pourquoi seulement 1 Rois 1 ?**
- Le test TTS historique du labo (EXP-067) comprenait aussi **2 Rois, chapitre 8**.
- Une vérification du 29/10 a montré que **68 clips de 2 Rois 8 se trouvaient dans les données d'entraînement** d'OmniVoice EXP-132 et du VITS 220k.
- Le livre des Rois 1 est le seul **absent de l'entraînement de tous nos TTS**. C'est donc le seul test propre.

**Règle absolue :** les fichiers de test ne doivent jamais être modifiés. `bench/score.py` vérifie leur empreinte sha256 et refuse de noter si elle a changé.

### Piste B — parole courante (JML, 10 locuteurs)

| | |
|---|---|
| Fichier | `data/test_jml_parole.csv`, sha256 `76ceb4f5b78ce379c82ffec119207af4ec7a8e1c53249ae400c4d34bae8c14b1`. Colonnes : `id, jml_id, speaker_id, text, duration, ref_id, ref_text`. |
| Contenu | **166 phrases** de parole courante, prononcées par **10 locuteurs** du test officiel JML (`JMLdata/fon-split-v1.0`, `test.jsonl`) |
| Volume | 23,1 min d'audio humain, **3 166 mots** |
| Audio humain | `asrDIL/fonglab-tts-bench`, dans `trackB/audio_humain/<id>.wav` (16 kHz) |
| Clips de référence pour le clonage | un clip réel par locuteur, de 5 à 10 s, **jamais noté** : `trackB/refs/<speaker_id>.wav` à 24 kHz, transcription dans la colonne `ref_text` |

**Comment il a été construit (29/10/2026) :**
1. On part du test officiel JML (2 555 phrases).
2. On retire tout ce qui recoupe les données d'entraînement des TTS du labo (`asrDIL/fonglab-tts-full-data`) :
   - **273** phrases au même identifiant ;
   - **88** textes identiques ;
   - **406** textes presque identiques (similarité ≥ 90 %) ;
   - **4** locuteurs déjà présents à l'entraînement, dont `ab171edd3f2a`.

   Il reste 2 136 phrases et 39 locuteurs.
3. On ne garde que les locuteurs **jamais entendus par le juge JML** (`splits/jml_test_unseen_by_v21.txt`), et les phrases de 2 à 15 s sans chiffre. Il reste 1 432 phrases et 10 locuteurs.
4. Pour chaque locuteur : 1 clip de référence (5 à 10 s), puis jusqu'à 20 phrases notées (graine 0), sans aucun texte en commun avec le clip de référence.

   Deux locuteurs ont peu de matière : `07fc6104c51a` n'a qu'1 phrase, `2efe194c7eef` en a 5.

**Ce que mesure chaque piste :**
- **Piste B :** l'intelligibilité de la **parole courante**. Les modèles qui clonent une voix lisent chaque phrase avec la voix de son locuteur.
- Les modèles à voix fixes (VITS, MMS) lisent le même texte avec leur propre voix, ce qui doit être déclaré dans la fiche (`meta.json`).
- **Piste A :** la lecture biblique, avec une voix de référence commune.

> **Attention :** le **test officiel JML complet** ne doit **pas** servir à évaluer les TTS du labo. **10,7 % de ses phrases étaient dans les données d'entraînement** de ces TTS (EXP-131).

## 3. Règles pour inscrire un modèle au leaderboard

1. **Ne jamais entraîner ni régler un modèle sur les phrases du test :**
   - **piste A :** tout le livre `1KI` de la Bible fon ;
   - **piste B :** les identifiants `jml_id` et les 10 locuteurs de `test_jml_parole.csv`. Le plus simple est d'exclure tout le test officiel JML.

   Retirer aussi ces textes de tout corpus d'entraînement.
2. Synthétiser **les 104 phrases**, avec le texte de la colonne `text` tel quel. La seule chose permise est la normalisation automatique propre au modèle (NFC ou NFD, minuscules…). Pas de retouche manuelle, ni du texte, ni de l'audio.
3. Écrire un fichier par phrase, `<id>.wav` (ou `.flac`), dans un même dossier. Fréquence d'échantillonnage libre : l'audio est rééchantillonné à 16 kHz pour les juges. **Un fichier manquant compte comme une phrase entièrement fausse.**
4. Déclarer dans une fiche `meta.json` :
   - la **voix** utilisée, et si cette voix (le locuteur) a été **vue à l'entraînement** ;
   - la **base** et la **licence** du modèle ;
   - le dépôt des poids et la **vitesse** de parole utilisée.

   Une même voix sur de nouvelles phrases, c'est l'usage normal. En revanche, **les phrases du test ne doivent jamais avoir été vues**.
5. Noter :
   ```bash
   HF_TOKEN=... python bench/score.py --system mon_tts --wav-dir dossier_audio --meta meta.json
   ```
   Envoyer ensuite `results/mon_tts.json`.

## 4. Les juges (figés)

| Juge | Modèle | Entraîné sur | Biais connus |
|---|---|---|---|
| **`jml-w2vbert`** (classement principal) | w2v-BERT-2.0-cpt + CTC (JaimeMaLangue), dépôt `JaimeMaLangue/fon-best-asr-rover3-w2vb_xlsr_omni-v1` | JML v2.1 uniquement : **n'a jamais entendu la Bible** | Il ne connaît pas le style biblique, d'où un plafond humain élevé (~22 % de WER). Il est neutre vis-à-vis des TTS du labo. |
| **`fonasr`** | fonasr 0.9 : w2v-BERT 2.0 affiné par fonglab, unités syllabiques, dépôt `asrDIL/fonglab-asr-w2vbert` | JML, BIVARIANT et Bible. **Le chapitre 1KI 1 est exclu** de ses données. | Il connaît la voix du lecteur de la Bible, d'où un plafond bas (~4 %). Il peut un peu favoriser la voix « bible ». |

- **Décodage glouton (greedy), sans modèle de langue :** un modèle de langue pourrait « réparer » une mauvaise prononciation et masquer les défauts du TTS.
- **Normalisation identique** pour les références et les transcriptions : NFD, minuscules, lettres, chiffres, apostrophe et les 3 tons gardés, ponctuation supprimée, retour en NFC.
- Les deux juges sont téléchargés automatiquement. Il faut un `HF_TOKEN` qui a accès en lecture aux deux dépôts privés.

**Comparer deux modèles :** `python bench/compare.py sysA sysB` calcule un **bootstrap apparié** sur les 104 phrases (10 000 tirages, graine 0), avec un intervalle de confiance à 95 % de l'écart de WER et de CER. Un écart est **significatif** si cet intervalle ne contient pas 0.

**Classement :** `python bench/compare.py` affiche le tableau de tous les `results/*.json`, trié par WER du juge `jml-w2vbert`.

## 5. Modèles de référence fonglab

| Système (`results/`) | Modèle | Base | Architecture | Taille | Licence | RTF GPU / CPU* | Poids (HF, privé) | Code source (GitHub) |
|---|---|---|---|---|---|---|---|---|
| `omnivoice_bible`, `omnivoice_femme3`, `omnivoice_homme2` | **OmniVoice affiné fon** (EXP-132), en service dans l'API TTS du labo | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice), affinage complet sur 78 h et 72 voix | LLM Qwen3-0.6B + tokeniseur audio Higgs, génération par masques, **clonage de voix** | 813 M paramètres · 1,23 Go en fp16 | **non commerciale** (CC-BY-NC 4.0) | 0,13–0,18 / 5,6–17 | `asrDIL/fonglab-tts-omnivoice-fon` | [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) |
| `vits220k_bible`, `vits220k_femme3`, `vits220k_homme2` | **VITS fon entraîné de zéro** (EXP-136, 220 000 pas) | aucune (de zéro, 97 h, 74 voix) | VITS multi-locuteur (coqui-tts 0.27.2), voix fixes, pas de clonage | checkpoint de 346 Mo | **commerciale**** | 0,01 / **0,17** | `asrDIL/fonglab-tts-vits-fon` | [idiap/coqui-ai-TTS](https://github.com/idiap/coqui-ai-TTS) |
| `mms_a1c_bible` | **a1c, MMS affiné** (EXP-119) | facebook/mms-tts-fon → A1 (30 000 pas) → a1c (+7 000, Bible) | VITS mono-locuteur (HF transformers) | ~36 M paramètres · 145 Mo | **non commerciale** (CC-BY-NC 4.0) | — / 1,29 (Cloud Run) | `asrDIL/fonglab-tts-mms-a1c` | [fairseq/MMS](https://github.com/facebookresearch/fairseq/tree/main/examples/mms) · affinage [ylacombe/finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits) |
| `humain` | vrais enregistrements (plafond) | — | — | — | — | — | `asrDIL/fonglab-tts-bench` | — |

\* RTF = temps de calcul ÷ durée de l'audio produit. GPU : NVIDIA L40S. CPU : 8 cœurs. Pour a1c, CPU de Cloud Run.
\*\* Sous réserve des droits sur les enregistrements d'entraînement (Bible fon, JML, BIVARIANT), qui ne sont pas encore clarifiés.

**Voix utilisées :**

| Voix | Locuteur | OmniVoice (référence de clonage) | VITS (identifiant) | a1c |
|---|---|---|---|---|
| bible | lecteur de la Bible fon | `systems/refs/ref_bible.wav` + `.txt`, un clip d'**Exode 13** issu des données d'entraînement (jamais du test), vitesse 0,85 | `bible` | voix unique |
| femme3 | JML `SPK_ab171edd3f2a` | extrait réel choisi lors d'EXP-138, dans le dépôt HF (`voix.json`), vitesse 0,8 | `jml_SPK_ab171edd3f2a` | — |
| homme2 | JML `SPK_524d6ab0e98b` | idem | `jml_SPK_524d6ab0e98b` | — |

Les fiches complètes de chaque système sont dans `systems/meta/<système>.json`.

**Autres modèles du labo, absents du benchmark :**

| Modèle | Raison | Où |
|---|---|---|
| VITS départ éwé (EXP-142, 50k) | pas meilleur que VITS 220k ; poids absents de HF | serveur 51.159.165.123 : `/scratch/fonglab/vits_ewe/out/` |
| OmniVoice LoRA (EXP-126) | remplacé par EXP-132 | `asrDIL/fonglab-tts-omnivoice-lora` |
| A1, M3 (anciens MMS) | moins bons que a1c | `asrDIL/fongbe-tts-A1-checkpoints`, `Kimyayd/fongbe-tts-M3-checkpoints` |
| CosyVoice 2 (EXP-133) | archivé : environ 20 % de WER, lent | serveur 51.159.165.123 : `/scratch/fonglab/data/cosyvoice2/` |

## 6. Résultats

> **Les résultats sur ce jeu de test ne sont pas encore calculés.** La passe complète doit être lancée sur Kaggle (section 7). Le tableau s'écrira alors dans `results/LEADERBOARD.md`.

**En attendant, voici des résultats provisoires** (EXP-141 et EXP-143 du labo, 28/10/2026). Ils ont été mesurés sur **un autre jeu de 50 phrases**, aussi tirées de 1 Rois (`bible_dev` 40–89), avec les mêmes juges. Ils ne sont **pas** comparables au leaderboard, mais donnent l'ordre de grandeur :

| Voix | Système | WER / CER `jml-w2vbert` | WER / CER `fonasr` |
|---|---|---|---|
| bible | *vraie voix* | *22,7 / 6,9* | *4,1 / 1,0* |
| bible | OmniVoice | 21,5–21,7 / 6,7–7,1 | 3,8–4,5 / 0,8–1,0 |
| bible | VITS 220k | 38,9 / 14,3 | 20,3 / 7,6 |
| bible | a1c | 39,9 / 16,5 | 24,8 / 10,5 |
| femme3 | OmniVoice | 18,1–18,9 / 5,0–5,3 | 11,2 / 3,0–3,1 |
| femme3 | VITS 220k | 50,7 / 22,8 | 41,2 / 20,0 |
| homme2 | OmniVoice | 17,4–18,3 / 5,1 | 10,8–11,7 / 3,1 |
| homme2 | VITS 220k | 44,6 / 18,8 | 35,9 / 16,4 |

## 7. Lancer l'évaluation

### Sur Kaggle (recommandé, GPU gratuit)
1. Ajouter un **Secret** Kaggle `HF_TOKEN` : un token Hugging Face en **lecture**, avec accès à `asrDIL/*` et `JaimeMaLangue/*`.
2. Le code est lu depuis `asrDIL/fonglab-tts-bench`, dossier `code/`, qui est un miroir de ce dépôt. Après toute modification du dépôt, il faut remettre à jour ce miroir.
3. Dans `kaggle/kernel-metadata.json`, remplacer `KAGGLE_USER` par le nom du compte, puis :
   ```bash
   kaggle kernels push -p kaggle
   ```
   Il faut un GPU T4 et l'accès Internet activé. Durée estimée : environ 1 h 30 sur T4.
4. Sorties dans `/kaggle/working` : `results/*.json`, `results/LEADERBOARD.md`, `run.log`, et `out.zip` (tous les audios synthétisés).

### Sur une machine avec GPU
```bash
export HF_TOKEN=...   # lecture asrDIL/* et JaimeMaLangue/*
bash run_all.sh AB    # A = Bible, B = parole courante, AB = les deux
```
Le script crée 3 environnements isolés avec `uv` : `.venv-score` pour les juges, a1c et l'audio humain, `.venv-omni` pour OmniVoice, `.venv-vits` pour VITS. Le Python de la machine n'est jamais modifié. Chaque installation est vérifiée par un import, et le script s'arrête à la première qui échoue. Il synthétise et note, puis écrit `results/LEADERBOARD_A.md` et `results/LEADERBOARD_B.md`.

### Noter un seul système
```bash
pip install -r requirements-score.txt
python bench/score.py --system mon_tts --wav-dir mes_wavs/ --meta mon_meta.json                        # piste A
python bench/score.py --system B_mon_tts --wav-dir mes_wavs_B/ --test data/test_jml_parole.csv         # piste B
python bench/compare.py --track A                # classement de la piste A (ou --track B)
python bench/compare.py mon_tts omnivoice_bible # écart et intervalle de confiance
```

## 8. Structure du dépôt

```
data/test_1KI_01.csv        piste A, jeu de test figé (Bible, 104 phrases)
data/test_jml_parole.csv    piste B, jeu de test figé (parole courante JML, 166 phrases, 10 locuteurs)
bench/score.py              notation par les 2 juges (WER, WER sans tons, CER, erreurs par phrase)
bench/compare.py            classement et bootstrap apparié
systems/synth_omnivoice.py  synthèse OmniVoice (asrDIL/fonglab-tts-omnivoice-fon)
systems/synth_vits.py       synthèse VITS 220k (asrDIL/fonglab-tts-vits-fon)
systems/synth_mms_a1c.py    synthèse a1c (asrDIL/fonglab-tts-mms-a1c)
systems/get_human.py        vrais enregistrements (plafond)
systems/refs/               clip de référence « bible » pour le clonage (Exode 13, hors test)
systems/meta/*.json         fiches des systèmes de référence
run_all.sh                  passe complète
kaggle/                     lanceur Kaggle (kernel.py + kernel-metadata.json)
results/                    résultats JSON + LEADERBOARD.md
```

## 9. Limites connues

- **La piste B est petite :** 10 locuteurs seulement, dont 2 avec très peu de phrases. On ne connaît pas encore leur genre (une estimation par la hauteur de voix reste à faire). Et le juge `fonasr` a pu voir ces locuteurs à l'entraînement, ce qui n'est pas encore vérifié. Le juge JML, lui, ne les a jamais vus.
- **Le juge `fonasr` connaît la voix du lecteur de la Bible**, ce qui favorise la voix « bible ». C'est pour ça que le classement principal suit le juge JML.
- **Modèles basés sur MMS :** facebook/mms-tts-fon a été pré-entraîné par Meta sur des enregistrements bibliques. Il est possible qu'il ait entendu le livre des Rois 1. On ne peut pas l'exclure, donc ses scores peuvent être légèrement optimistes.
- **L'intelligibilité n'est pas le naturel.** Ce benchmark ne mesure ni la ressemblance avec la voix clonée, ni la prosodie, ni la qualité perçue. Un score MOS ou une écoute à l'aveugle restent nécessaires.
- **Licences.** Les juges et les données de test sont dans des dépôts privés : l'accès est soumis à autorisation.
