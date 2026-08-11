---
name: fonbench-eval
description: Piloter le pipeline d'évaluation FonBench — serveur GPU L4, file d'attente, ajout de modèles, frameworks (transformers/SpeechBrain/OmniASR), diagnostic des échecs. À charger dès qu'il s'agit d'évaluer des modèles ou de déboguer une évaluation.
---

# FonBench — piloter les évaluations

## Moteur : serveur GPU L4 dédié (`root@51.15.247.208`)

Lightning AI **n'est plus utilisé** (crédits épuisés). Le worker tourne en
permanence sur la L4 :

```bash
systemctl status fonbench-worker     # état
journalctl -u fonbench-worker -f     # logs en direct
systemctl restart fonbench-worker    # après un git push (pull auto au démarrage)
```

- Service : `/etc/systemd/system/fonbench-worker.service`, `Restart=always`,
  poll 60 s, `git pull` avant chaque démarrage.
- Env principal : `/root/venv-main` (torch cu128, transformers, speechbrain).
- Le worker **remet en file au démarrage** toute soumission `running` depuis
  plus de 3 h (sinon l'index de déduplication la garderait verrouillée).
- `.github/workflows/auto-eval.yml` n'est plus qu'un **filet de sécurité** :
  il alerte si la file stagne plus de 2 h.

## Trois chemins d'évaluation selon le framework

| Framework | Script | Environnement |
|---|---|---|
| `transformers` (défaut) | `worker/worker.py` | `/root/venv-main` |
| `speechbrain` (non streaming) | `worker/worker.py` (détection auto) | `/root/venv-main` |
| **SpeechBrain streaming** | `worker/stream_eval.py` | **`/root/venv-stream`** |
| **OmniASR** (fairseq2) | `worker/omniasr_eval.py` | image/venv dédié |

### SpeechBrain streaming — pourquoi un venv à part
Trois incompatibilités **internes à SpeechBrain**, cumulées :
1. `StreamingASR` n'a pas de `transcribe_batch` → alimenter **chunk par chunk**
   (`make_streaming_context` + `transcribe_chunk`, `DynChunkTrainConfig(24, 4)`).
2. `transcribe_file` utilise `torchaudio.io`, **supprimé** des torchaudio récents.
3. SpeechBrain appelle une API dépréciée de `sentencepiece` → exige
   **`sentencepiece==0.2.0`**, d'où `/root/venv-stream` isolé.

⚠️ Piège : `EncoderASR.from_hparams` **réussit** sur un modèle streaming, mais
l'erreur (`'ModuleDict' object has no attribute 'encoder'`) n'apparaît qu'à la
transcription. Ne pas se fier au seul chargement.

### OmniASR — recette exacte (6 tentatives pour la trouver)
Image Python nue + `pip install omnilingual-asr`, puis **en dernier** :
`torch==2.8.0 torchaudio==2.8.0 --index-url .../cu128`.
fairseq2n exige **exactement** PyTorch 2.8.0 build CUDA 12.8 (il le dit dans
son message d'erreur). Prévoir aussi `apt install cmake build-essential
libboost-all-dev` (kenlm se compile depuis les sources) et le code langue
`fon_Latn`.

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
| `Format not recognised` (soundfile) | audio WebM/Opus (enregistrement navigateur, cas JML) | décodage via **PyAV** (`decode_audio`) |
| `Could not load model … with any of the following classes` | poids nommé autrement que `model.safetensors` | `repair_repo_layout()` copie et renomme |
| `no such class as … huggingface_wav2vec.HuggingFaceWav2Vec2` | dépôt publié avant SpeechBrain 1.0 | shim `_install_speechbrain_shims()` |
| `'ModuleDict' object has no attribute 'encoder'` | modèle SpeechBrain **streaming** | passer par `worker/stream_eval.py` |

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
