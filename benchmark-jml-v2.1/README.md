# Benchmark JML Fon v2.1 — à déployer sur le site FonBench (10/10/2026, complété le 11/10/2026)
n> **Pour déployer : suivre [`DEPLOIEMENT.md`](DEPLOIEMENT.md)** (guide pas à pas, ~15 min).

Ce dossier ajoute au site FonBench **deux nouveaux benchmarks, avec tous leurs résultats déjà calculés**. Il n'y a
**rien à réévaluer** : il suffit d'exécuter une migration SQL et de redéployer le site.

| Benchmark (id) | Contenu | Lignes |
|---|---|---|
| `jml-v2-1` — *JML Fon v2.1, systèmes disponibles* | Systèmes JML + **tous les modèles publiés couvrant le fon** évalués tels que publiés, en acoustique seule et avec KenLM | voir `resultats/tableaux.md`, tableau A |
| `jml-v2-1-architectures` — *architectures à données égales* | ~40 architectures affinées 5 000 pas sur le même train v2.1 | tableau B |

## 1. Déployer (≈ 5 minutes, aucune évaluation)

1. **Base de données** — Supabase → *SQL Editor* → coller et exécuter
   `supabase/migrations/20261011210000_jml_v2_1_final.sql` (**version finale du 11/10 : 132 résultats**, dont les 21 cartes
   omniASR de Meta et 5 nouveaux modèles fon). Elle contient tout : inutile d'exécuter avant elle `20261010200000_jml_v2_1.sql`,
   gardée pour l'historique ; si celle-ci a déjà été exécutée, la nouvelle met les lignes à jour et ajoute les 26 nouvelles. Prérequis : être déjà connecté une fois au site avec le compte
   administrateur (les résultats sont rattachés au premier profil `admin`). La migration est **rejouable** (identifiants
   déterministes, `on conflict`). Elle ajoute les colonnes `benchmarks.accepts_submissions` et `benchmarks.ranking_metric`, et crée les deux
   benchmarks avec `accepts_submissions = false` et `ranking_metric = 'wer'`.
2. **Site** — redéployer `web/` comme d'habitude (Vercel). Deux petites modifications de code dans cette branche :
   - `web/app/submit/page.tsx` : le formulaire ne propose que les benchmarks avec `accepts_submissions = true` ;
   - `web/lib/types.ts` : champs `accepts_submissions` et `ranking_metric` ajoutés au type `Benchmark` ;
   - `web/app/page.tsx` : classement sur le WER avec tons pour les benchmarks dont `ranking_metric = 'wer'`.
3. **Worker** — `worker/worker.py` refuse une soumission sur un benchmark fermé (garde-fou ; rien à redéployer si le worker
   n'est lancé qu'à la demande).
4. Vérifier : la page d'accueil propose les deux benchmarks JML ; le formulaire de soumission ne les propose pas.

**Pourquoi les soumissions sont fermées** : ces scores suivent le protocole JML (section 3), différent de
`eval/fonbench_eval.py`. Un modèle évalué par le worker actuel ne serait pas comparable. Les nouveaux modèles fon sont
évalués par JML et ajoutés en régénérant la migration (section 5).

## 2. Ce que contient ce dossier

| Chemin | Contenu |
|---|---|
| `rapport.md` | Rapport complet : question, données, protocole, systèmes, **réserves à lire avec les résultats**, tableaux en annexe |
| `resultats/tableaux.md` | Tableaux A et B (pistes 1 et 2) : WER, WER tonal, CER, CER tonal, **IC95 par locuteur**, nom du modèle **lié à son dépôt** à la révision évaluée |
| `resultats/tableaux.json` | Mêmes chiffres en JSON (+ SHA-256 du manifeste de test et de chaque fichier d'hypothèses) |
| `resultats/systemes.json`, `resultats/journal-test.jsonl` | Liste des systèmes ; révision figée et notes de chargement de chaque modèle externe |
| `inventaire/` | Inventaire des modèles couvrant le fon (Hugging Face, GitHub, littérature) avec le statut de chacun |
| `code/` | Normalisation (`texte.py`), métriques (`metriques.py` + test), scripts d'évaluation, `bench_tableau.py`, `bench_export_fonbench.py` (génère la migration) |

**Aucune donnée privée** : ni audio, ni transcription de référence, ni hypothèse ; seulement des agrégats. Les hypothèses
brutes (qui contiennent les références) restent sur Hugging Face, dépôt privé `JaimeMaLangue/fon-meilleur-asr`, dossier
`benchmark-v2.1/hypotheses/`.

## 3. Protocole (résumé — détail dans `rapport.md`)

- **Test v2.1** : 6 382 énoncés, 13,97 h, **60 locuteurs jamais vus à l'entraînement**, transcriptions validées par les
  linguistes (statut COMPLETED). Données privées JML (non publiées).
- Normalisation identique référence/hypothèse (`code/texte.py`) ; WER et CER **sur le corpus entier**, **avec tons** et
  **sans tons** ; IC95 par bootstrap des locuteurs (10 000 tirages).
- Modèles externes : **tels que publiés**, révision figée, `trust_remote_code=False`, code du dépôt jamais exécuté ;
  décodés **une seule fois** sur le test. Un dépôt qu'on ne peut pas exécuter est listé « non évaluable » avec son motif.
- Piste 1 = acoustique seule ; piste 2 = système complet avec KenLM appris sur le seul texte du train.

## 4. Correspondance avec les colonnes du site

| Colonne `results` | Valeur importée |
|---|---|
| `wer`, `cer` | WER / CER **avec tons** (fraction : 0,0969 = 9,69 %) |
| `wer_notone`, `cer_notone` | WER / CER **sans tons** |
| `wer_ton`, `twer`, `mer`, `wil`, `rtfx` | **vides** : métriques FonBench non calculées par ce protocole (rien n'est inventé) |
| `architecture`, `decoder_type` | famille du modèle ; `ctc` / `encoder-decoder` |
| `contamination_flag` | `true` pour les systèmes JML à encodeur « CPT » : leur pré-entraînement continu a utilisé de l'audio JML brut qui a pu contenir des audios du test (réserve écrite dans le rapport) |
| `model_id`, `model_revision` | dépôt HF et révision évalués (cartes omniASR : `omniASR/<carte>`, révision = nom de la carte fairseq2) ; systèmes JML : dépôt privé `JaimeMaLangue/fon-meilleur-asr` (la révision indique le système) ; pilotes non publiés : `JML/pilote-…` |

**Classement** : ces deux benchmarks sont classés sur le **WER avec tons** (décision JML : `benchmarks.ranking_metric = 'wer'`,
posé par la migration). `web/app/page.tsx` (`scoreOf`) l'applique pour ces benchmarks seulement : colonne de classement
« WER tonal », colonne voisine « WER_seg » (sans tons). Les autres benchmarks gardent leur classement (T-WER, sinon WER_seg).

**Liens** : la page d'un modèle pointe vers `https://huggingface.co/<model_id>` ; les cartes omniASR n'ont pas de dépôt HF à ce nom (dans `resultats/tableaux.md`, elles pointent vers https://github.com/facebookresearch/omnilingual-asr). Les modèles externes y sont publics (sauf 3 dépôts privés de l'organisation JML `asrDIL`, visibles des seuls membres) ; les
systèmes JML pointent vers un dépôt privé (404 pour un visiteur sans accès) ; les pilotes n'ont pas de dépôt public.

## 5. Mettre à jour les résultats (JML)

Après une nouvelle évaluation (nouveau modèle fon, etc.) côté JML :
```bash
python code/bench_tableau.py --systemes systemes.json --manifeste split-v2.1/test.jsonl --sortie tableaux/
python code/bench_export_fonbench.py --tableaux tableaux/tableaux.json --journal journal-test.jsonl \
    --manifeste split-v2.1/test.jsonl --sortie supabase/migrations/20261011210000_jml_v2_1_final.sql
```
puis réexécuter la migration (rejouable : les lignes existantes sont mises à jour).

## 6. Résumé des résultats (WER avec tons, test v2.1, 60 locuteurs jamais vus)

| Système | WER sans tons | WER avec tons |
|---|---|---|
| JML vote w2v-BERT-cpt + XLS-R-cpt + LLM-1B v2 + KenLM (piste 2) | 9,67 | **14,19** |
| JML vote, LLM glouton (système de l'API) | 9,69 | 14,22 |
| Meilleur modèle JML seul (w2v-BERT 2.0-cpt + KenLM) | 10,28 | 15,00 |
| Meilleur modèle externe : `asrDIL/mms-fongbe-finetuned-v4` | 39,47 | 50,87 |
| Meilleure carte omniASR (Meta) : LLM Unlimited 7B v2 | 41,16 | 54,10 |
| `facebook/mms-1b-l1107` | 46,40 | 54,98 |
| `bivariant/Griot-ASR-W-0.8-ALL` | 46,98 | 55,45 |

Tableaux complets (IC95, CER) : `resultats/tableaux.md`. Vérifications faites avant publication : 132 systèmes × 6 382
énoncés ; chaque chiffre du journal des modèles externes identique au tableau ; les 106 lignes déjà publiées le 10/10
inchangées ; aucun ancien modèle JML ; aucune donnée privée ni jeton dans ce dossier ; migration testée deux fois de suite sur
PostgreSQL avec le schéma FonBench (67 + 65 résultats).

## 7. Ajout du 13/10/2026 : `asrDIL/fonglab-asr-w2vbert` (fonasr 0.8.0)

Migration : `supabase/migrations/20261013120000_jml_v2_1_asrdil.sql` (3 lignes, rejouable). Révision évaluée :
`0550598179ed0535ca2c6802a8bfcb09a940d580`. Évalué par JML sur le test v2.1 complet avec le protocole ci-dessus.

**Exception au protocole** : ce modèle ne fonctionne qu'avec son propre code (`fonasr` : pièces syllabiques, LM 4-gramme,
rescorage LSTM). Ce code a été relu avant exécution (aucun appel réseau ni commande système hors ffmpeg), les fichiers
`.pyc` du dépôt ont été écartés, et `nlm.pt` est chargé en `weights_only=True`. Exception validée par JML le 13/10/2026.

**Contamination (`contamination_flag = true`)** : d'après la fiche du modèle, il a été entraîné sur des données JML
antérieures qui contiennent la plupart des voix du test ; seules 19 voix y sont déclarées inédites. Sur ses 2 188 clips
« sans fuite » (liste `splits/test_unseen_voices_texts.txt` du dépôt), 14 locuteurs de notre manifeste.

| % | WER avec tons | CER avec tons | WER sans tons | CER sans tons |
|---|---|---|---|---|
| **Test complet (6 382)** | | | | |
| asrDIL glouton | 16,41 | 6,07 | 11,53 | 4,76 |
| asrDIL + LM 4-gramme | 14,48 | 5,49 | 10,15 | 4,36 |
| asrDIL + LM + LSTM (`nlm=True`) | 14,31 | 5,53 | 9,98 | 4,39 |
| JML vote (piste 2) | 14,19 | 5,37 | 9,67 | 4,21 |
| **2 188 clips « sans fuite » d'asrDIL** | | | | |
| asrDIL + LM + LSTM | 14,35 | 5,26 | 9,89 | 4,15 |
| JML vote (piste 2) | 13,31 | 4,75 | 8,86 | 3,65 |

Test complet, écart apparié par locuteur (JML vote − asrDIL + LM + LSTM) : WER avec tons −0,13 [−0,41 ; +0,18] (p 0,41,
non significatif) ; WER sans tons −0,31 [−0,55 ; −0,04] (p 0,03). Sur les 2 188 clips, l'écart avec tons est de −1,04 point.
Le chiffre de 14,05 % déclaré par l'auteur porte sur ces 2 188 clips avec sa propre normalisation : il n'est pas comparable à
ce benchmark. La migration masque cette ligne déclarée (`is_hidden = true`, réversible) au profit des trois lignes mesurées.

**Site** : `space-static/app.js` reconnaît désormais aussi les variantes avec LM écrites `#kenlm…` ou « + KenLM » ;
auparavant, le filtre « With LM » n'affichait aucun système de ce benchmark.

## 8. Nom définitif du vote JML (14/10/2026)

Le meilleur système JML s'appelle désormais **`JaimeMaLangue/fon-best-asr-rover3-w2vb_xlsr_omni-v1`** (dépôt privé, révision
`c81cbb36813b42c0bda66733d6ef92a401517b8a`) : vote mot à mot de type ROVER entre trois systèmes (w2v-BERT 2.0-cpt, XLS-R 1B-cpt,
omniASR LLM-1B v2). Les fichiers sont ceux de `JaimeMaLangue/fon-meilleur-asr/modele-final-vote-v1` (empreintes SHA-256
vérifiées) : seuls le nom et le lien changent, les chiffres sont identiques (14,19 % et 14,22 % de WER avec tons).
Migration : `supabase/migrations/20261014120000_jml_v2_1_rover3.sql` (rejouable). Les autres lignes JML (modèles seuls) gardent
leur lien vers `JaimeMaLangue/fon-meilleur-asr`.

## 9. Trois ensembles rover3 supplémentaires (19/10/2026)

Migration : `supabase/migrations/20261019120000_jml_v2_1_rover3_ensembles.sql` (3 lignes, rejouable). Même vote mot à mot à
trois systèmes (`inference/vote.py`) que `JaimeMaLangue/fon-best-asr-rover3-w2vb_xlsr_omni-v1` ; valeurs recalculées le 15/10
depuis les hypothèses archivées du test v2.1 et recoupées par une mesure indépendante du 09/10.

| Modèle | WER avec tons | CER avec tons | WER sans tons | CER sans tons |
|---|---|---|---|---|
| `JaimeMaLangue/fon-asr-rover3-w2vb_mms_omni-v1` (w2v-BERT-cpt + MMS-1B-cpt + omniASR LLM) | 14,15 | 5,37 | 9,64 | 4,21 |
| `JaimeMaLangue/fon-asr-rover3-w2vb_mms_xlsr-v1` (w2v-BERT-cpt + MMS-1B-cpt + XLS-R-cpt) | 14,29 | 5,37 | 9,74 | 4,20 |
| `JaimeMaLangue/fon-asr-rover3-w2vb_xlsr_afrihubert-v1` (w2v-BERT-cpt + XLS-R-cpt + AfriHuBERT-cpt) | 14,69 | 5,59 | 10,04 | 4,41 |

Les deux ensembles qui contiennent MMS-1B sont sous **licence non commerciale** (celle de MMS) : c'est pourquoi le système de
l'API et le modèle nommé « best » n'utilisent pas MMS, bien que `w2vb_mms_omni` soit légèrement meilleur (14,15 contre 14,19).
Les fichiers de ces ensembles sont dans le dépôt privé `JaimeMaLangue/fon-meilleur-asr`, dossier `modele-final-vote-v1`.

## 10. ROVER de l'auteur de fonasr : `asrDIL/fon-asr-rover3-fonasr_xlsr_omni-v1` (20/10/2026)

Migration : `supabase/migrations/20261020120000_jml_v2_1_rover_fonasr.sql` (1 ligne, rejouable). Vote mot à mot de JML
(`inference/vote.py`, code inchangé), avec **fonasr** (asrDIL, w2v-BERT 2.0 en pièces syllabiques, LM 4-gramme + rescorage LSTM)
à la place du w2v-BERT-cpt de JML, plus XLS-R-1B-cpt + KenLM et omniASR LLM-1B v2 glouton de JML. Contrôle : le même code
redonne exactement le vote de l'API JML sur les 6 382 énoncés. fonasr 0.9 produit les mêmes sorties que la 0.8 évaluée le
13/10 (poids, modèles de langue et décodage identiques ; seules des options désactivées par défaut changent).

| % | WER avec tons | CER avec tons | WER sans tons | CER sans tons |
|---|---|---|---|---|
| **Test complet (6 382)** : ROVER fonasr | **13,78** | 5,29 | **9,41** | 4,15 |
| Test complet : vote JML (API) | 14,22 | 5,37 | 9,69 | 4,20 |
| **Sans fuite (2 674 énoncés, 19 voix jamais entendues par fonasr)** : ROVER fonasr | **13,41** | 4,72 | 8,82 | 3,54 |
| Sans fuite : vote JML (API) | 13,64 | 4,70 | 8,92 | 3,51 |

Écart apparié par locuteur (ROVER fonasr − vote JML) : test complet −0,45 [−0,60 ; −0,30] avec tons (p < 0,001) ; **sans fuite
−0,23 [−0,45 ; −0,04] avec tons (p = 0,03)**, −0,09 [−0,29 ; +0,08] sans tons (non significatif). `contamination_flag = true` :
fonasr a entendu 41 des 60 voix du test ; la ligne « sans fuite » est la comparaison équitable.

## 11. Système de `/transcribe` (API JML) depuis le 20/10/2026 : `JaimeMaLangue/fon-best-asr-rover3-fonasr_w2vb_omni-v1`

Migration : `supabase/migrations/20261021120000_jml_v2_1_rover_fonasr_w2vb.sql` (1 ligne, rejouable). Même vote mot à mot de JML
(`inference/vote.py`, code inchangé, ordre fonasr, w2v-BERT, LLM) que la section 10, avec le **w2v-BERT-cpt + KenLM de JML à la
place de XLS-R-1B-cpt** : fonasr (asrDIL, LM + rescorage LSTM) + w2v-BERT-cpt + KenLM + omniASR LLM-1B v2 glouton. Hypothèses
archivées, aucune nouvelle inférence. C'est le système servi par `/transcribe` depuis le 20/10/2026 23:42 UTC (choisi sur les noms
et les montants, en plus du WER).

| % | WER avec tons | CER avec tons | WER sans tons | CER sans tons |
|---|---|---|---|---|
| **Test complet (6 382)** : ROVER fonasr / w2v-BERT / LLM | **13,71** | **5,27** | **9,37** | 4,15 |
| Test complet : ROVER fonasr / XLS-R / LLM (section 10) | 13,78 | 5,29 | 9,41 | 4,15 |
| **Sans fuite (2 674 énoncés, 19 voix jamais entendues par fonasr)** : ROVER fonasr / w2v-BERT / LLM | **13,38** | 4,72 | 8,82 | 3,56 |
| Sans fuite : ROVER fonasr / XLS-R / LLM (section 10) | 13,41 | 4,72 | 8,82 | 3,54 |

Écart apparié par locuteur (w2v-BERT − XLS-R) : test complet −0,07 [−0,16 ; +0,03] avec tons (p = 0,16) ; sans fuite −0,02
[−0,16 ; +0,11] (p = 0,76) → **non significatifs** : les deux ROVER sont à égalité en WER. Sur le test complet, noms propres
(mots à majuscule hors début de phrase) écrits exactement : 89,8 % contre 89,2 % ; mots-nombres : 95,9 % dans les deux cas.
`contamination_flag = true` : fonasr a entendu 41 des 60 voix du test ; la ligne « sans fuite » est la comparaison équitable.
