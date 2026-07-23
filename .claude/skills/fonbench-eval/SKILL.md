---
name: fonbench-eval
description: Piloter le pipeline d'évaluation FonBench — file d'attente, lancement d'un GPU Lightning, ajout de modèles de référence, diagnostic des échecs. À charger dès qu'il s'agit d'évaluer des modèles ou de déboguer un job.
---

# FonBench — piloter les évaluations

## Comment ça tourne tout seul

`.github/workflows/auto-eval.yml` s'exécute **toutes les 15 minutes** :
interroge la file → si vide, s'arrête en ~15 s (aucun crédit) → sinon lance un
job GPU Lightning qui évalue tout puis s'éteint.

Garde-fous intégrés dans `scripts/launch_eval_job.py` :
- **Jamais deux jobs à la fois** (si une soumission est `running`, on n'en lance pas d'autre).
- **Soumission bloquée > 3 h** → remise en file automatiquement (worker mort).

Déclenchement manuel : onglet **Actions** → « Évaluations automatiques » → *Run workflow*.

## Cycle de vie d'une soumission

`queued` → `running` → `done` (résultat écrit dans `results`) ou `failed` (message lisible).
`canceled` = annulée par l'utilisateur ou l'admin.

## Lancer une évaluation à la main (depuis cette machine)

```powershell
# variables du .env racine
$env:SUPABASE_URL="..."; $env:SUPABASE_SECRET_KEY="..."; $env:HF_TOKEN="..."
$env:GITHUB_PAT="..."; $env:LIGHTNING_USER_ID="..."; $env:LIGHTNING_API_KEY="..."
python scripts/launch_eval_job.py
```

Le script n'engage un GPU que s'il y a réellement du travail.

## Ajouter des modèles de référence

1. **Vérifier la compatibilité d'abord** (évite de gaspiller du GPU) via l'API HF :
   il faut `pipeline_tag = automatic-speech-recognition`, `library_name = transformers`,
   et des poids présents (`.safetensors` ou `.bin`).
   - ✅ marchent : wav2vec2, wav2vec2-bert, whisper, MMS fine-tunés
   - ❌ ne marchent pas (worker v0.1) : SpeechBrain, NeMo, dépôts sans poids
2. Insérer une soumission par `(modèle, benchmark)` avec la **révision résolue** (`sha` de l'API HF),
   `user_id` = un compte admin, `status` par défaut `queued`.
3. Lancer **un seul** job pour toute la file : l'installation de l'environnement
   (~10 min) est payée une fois, pas une fois par modèle.

## Diagnostic des échecs (déjà rencontrés)

| Message | Cause | Correctif |
|---|---|---|
| `git: not found` | image Docker sans git | `apt-get install -y git` dans la commande du job |
| Clone qui reste bloqué | dépôt privé sans authentification | URL `https://x-access-token:$GITHUB_PAT@github.com/...` |
| `torch.load ... upgrade torch to at least v2.6` | poids `.bin` + torch < 2.6 | image `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` |
| `expanded size of the tensor (3000) vs (5140)` | Whisper + audio > 30 s | `chunk_length_s=30` |
| `CUDA out of memory` | batch trop grand / énoncés longs | géré : retry automatique 16 → 4 → 1 |
| `Could not load libtorchcodec` | `datasets` ≥ 4.0 sans FFmpeg | épingler `datasets[audio]<4.0` |

**Les logs Lightning ne sont pas lisibles pendant qu'un job tourne** (limite du
SDK). Pendant l'exécution, suivre l'avancement dans la base (statuts des
soumissions) ; lire `job.logs` (propriété, pas méthode) une fois le job terminé.

## Remettre en file après correction

```powershell
Invoke-RestMethod "$base/submissions?status=eq.failed" -Method Patch -Headers $h `
  -Body '{"status":"queued","error_message":null,"started_at":null,"finished_at":null}'
```

## Détecter une contamination

Le leaderboard a deux benchmarks **précisément** pour ça. Signature :

> Un modèle sain fait **moins bien sur Zenodo que sur ALFFA**.
> Un modèle qui fait **mieux sur Zenodo** a très probablement vu ces données à l'entraînement.

Vérifier aussi si le compte Hugging Face du modèle est **le même** que celui qui
publie le dataset servant de benchmark — c'est une preuve quasi directe.

Réaction : poser `contamination_flag = true` (le score reste affiché, avec un
badge d'avertissement). On signale, on n'accuse pas.

## Coûts

Ordre de grandeur mesuré sur T4 : ~100 s pour 1,5 h d'audio (facteur temps-réel
≈ 0,02×), soit quelques centimes par évaluation. Le plafond `max_runtime` du job
est fixé à 3 h comme garde-fou.
