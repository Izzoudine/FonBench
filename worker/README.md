# FonBench — worker d'évaluation

Consomme la file `submissions` de Supabase, évalue chaque modèle sur le
benchmark demandé (révisions figées), écrit WER/CER dans `results`.

## Lancer en local

```bash
cd worker
pip install -r requirements.txt

# Les variables sont lues automatiquement depuis ../.env
# Mode test : 5 énoncés seulement, un passage puis stop
set MAX_UTTERANCES=5   # PowerShell : $env:MAX_UTTERANCES="5"
set RUN_ONCE=1
python worker.py
```

Variables utiles :

| Variable | Défaut | Rôle |
|---|---|---|
| `SUPABASE_URL` (ou `NEXT_PUBLIC_SUPABASE_URL`) | — | URL du projet |
| `SUPABASE_SECRET_KEY` | — | clé service |
| `HF_TOKEN` | — | token HF lecture (benchmarks + API) |
| `BATCH_SIZE` | 8 | batch d'inférence |
| `MAX_UTTERANCES` | 0 (tout) | limiter pour un test rapide |
| `RUN_ONCE` | — | `1` = vider la file puis s'arrêter |
| `POLL_SECONDS` | 30 | intervalle de vérification de la file |

## Déployer sur Lightning AI

Deux modes possibles — commencer par le mode B (zéro config) :

**Mode B — job à la demande (recommandé au début)** :
1. Créer un Studio sur [lightning.ai](https://lightning.ai), y cloner le repo
   (`git clone https://github.com/Izzoudine/FonBench.git`).
2. `pip install -r worker/requirements.txt` dans le Studio.
3. Renseigner les secrets du Studio : `SUPABASE_URL`, `SUPABASE_SECRET_KEY`,
   `HF_TOKEN`.
4. Quand des soumissions attendent : démarrer le Studio sur GPU (T4/L4),
   lancer `RUN_ONCE=1 python worker/worker.py`, le Studio s'arrête ensuite
   (crédits consommés uniquement pendant l'éval).
5. Automatisation possible : le scheduler de Lightning peut lancer ce job
   toutes les N heures.

**Mode A — endpoint scale-to-zero (plus tard)** : envelopper `process_one()`
dans un serveur LitServe et déployer avec min replicas = 0.

## Garanties

- `trust_remote_code=False` — le code des dépôts soumis n'est jamais exécuté.
- Le token HF d'un modèle privé est supprimé de la base dès la fin de
  l'évaluation (succès ou échec).
- Révisions figées (modèle + benchmark) : un score est reproductible via
  `eval/fonbench_eval.py`, dont la version est enregistrée avec chaque
  résultat (`worker_version`).

## Limites actuelles (v0.1)

- Formats compatibles `transformers` uniquement (wav2vec2/CTC, Whisper…).
  Les modèles SpeechBrain/NeMo échouent avec un message clair — support V2.
- Pas de checkpoint intra-évaluation : si le worker est interrompu au milieu
  d'une éval, elle reste en `running` (l'admin peut la repasser en file).
