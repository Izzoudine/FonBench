---
name: fonbench
description: Carte du projet FonBench (leaderboard ASR fongbe) — architecture, commandes, conventions et pièges déjà rencontrés. À charger AVANT toute modification du code, pour éviter de redécouvrir les mêmes problèmes.
---

# FonBench — playbook du projet

Leaderboard public d'ASR pour le **fongbe**. Les gens soumettent un modèle
Hugging Face, il est évalué (WER/CER) sur des benchmarks figés, le score
s'affiche publiquement.

## Carte du dépôt

| Dossier | Rôle |
|---|---|
| `web/` | App Next.js 16 (site public + API + admin). Déployée sur Vercel, **root directory = `web`** |
| `worker/` | Worker Python : consomme la file Supabase, évalue sur GPU, écrit les scores |
| `eval/` | `fonbench_eval.py` — normalisation fon + WER/CER. **Référence publique des scores** |
| `scripts/` | `launch_eval_job.py` — déclencheur : lance un job Lightning si la file n'est pas vide |
| `supabase/migrations/` | Schéma SQL (à exécuter à la main dans le SQL Editor) |
| `.github/workflows/` | `auto-eval.yml` — cron 15 min qui appelle le déclencheur |

## Flux complet

Inscription OAuth → profil → approbation admin → soumission (vérif HF +
révision figée + déduplication + quota) → file Supabase → GitHub Actions
détecte → job GPU Lightning → worker évalue → scores publics.

## Métriques (eval/fonbench_eval.py — LA référence)

| Métrique | Sens |
|---|---|
| WER, CER | standards, comparabilité avec la littérature |
| MER, WIL | bornés [0,1] ; sortent du même passage `jiwer.process_words` |
| **WER_seg** (colonne `wer_notone`) | WER après `strip_tones` — justesse phonétique, **comparable entre corpus** |
| **WER_ton** | distance d'édition sur les séquences tonales (H/L/R/F/M par voyelle) |
| **T-WER** = WER_seg + 2·WER_ton | **métrique phare**, double pénalité tonale |
| RTFx | durée audio / temps de traitement (plus haut = plus rapide) ; **toujours lire avec `gpu_name`** |

**Piège méthodologique majeur — densité tonale des corpus** (mesurée) :
ALFFA **0,000** ton/lettre · Zenodo **0,054** · JML **0,23**.
→ `WER_ton`/`T-WER` valent **`None`** si < 10 % des voyelles sont marquées
(garde-fou anti-biais dans `compute_metrics`). Le leaderboard classe donc par
**T-WER sur JML** et par **WER_seg ailleurs** — ne jamais comparer un WER brut
d'un corpus à l'autre, les conventions d'écriture diffèrent.

## Règles non négociables

- **Déduplication globale** : une éval par `(model_id, model_revision, benchmark_id, benchmark_version)`.
  Index unique en base — ne jamais contourner, c'est ce qui économise le GPU.
- **Révisions figées** : modèle ET benchmark sont épinglés par hash git. Sans ça les scores ne sont plus comparables.
- **`trust_remote_code=False`** dans le worker : on n'exécute jamais le code d'un dépôt soumis.
- **Token HF d'un modèle privé** : stocké dans `submission_secrets`, supprimé dès la fin de l'éval, jamais journalisé.

## Pièges déjà rencontrés (ne pas les refaire)

### Next.js 16
- `middleware.ts` n'existe plus → **`proxy.ts`** avec `export function proxy()`.
- `params` / `searchParams` sont **asynchrones** : `const sp = await props.searchParams`.
- Types générés : `PageProps<"/route">`, `LayoutProps`, `RouteContext`.
- Lire `web/node_modules/next/dist/docs/` en cas de doute — la doc est embarquée.

### shadcn/ui = Base UI (plus Radix)
- Pas de `asChild` → **prop `render`** : `<Button render={<Link href="/x" />} />`.
- Un bouton rendu en `<a>` exige **`nativeButton={false}`** sinon warning console.
- `DropdownMenuLabel`/`Separator`/`Item` doivent être **dans un `DropdownMenuGroup`**, sinon crash runtime.
- `onSelect` → **`onClick`** sur `DropdownMenuItem`.

### Supabase
- **Deux fichiers d'env à synchroniser** : `.env` (racine, worker/scripts) et `web/.env.local` (Next.js).
  Modifier l'un sans l'autre = bug silencieux.
- La clé secrète doit s'appeler `SUPABASE_SECRET_KEY` (**jamais** préfixée `NEXT_PUBLIC_`, sinon exposée au navigateur).
- Les clés `sb_secret_...` ont été rejetées sur ce projet → on utilise la clé **legacy `service_role`** (JWT `eyJ...`).
- **Le connecteur MCP Supabase pointe sur un AUTRE compte** : ne pas l'utiliser. Accéder à la base via HTTPS + clé service (voir `fonbench-check`).
- **Trigger `protect_profile_fields`** : il annule silencieusement les changements de `role`/`status`/`quota` faits sans identité admin.
  → Les actions admin sur les profils doivent utiliser le **client de session** (`createClient()`), pas la clé service.
  → La clé service reste correcte pour `submissions`, `results`, `submission_secrets`.

### Worker / évaluation
- `datasets` doit rester **< 4.0** (la 4.x impose FFmpeg/torchcodec).
- Image Docker : **torch ≥ 2.6** (transformers 5 refuse de charger des poids `.bin` en dessous, CVE-2025-32434).
- **Whisper** : passer `chunk_length_s=30`, sinon tout audio > 30 s fait planter le pipeline.
- OOM GPU : le worker réduit automatiquement le batch (16 → 4 → 1) et libère la VRAM entre deux modèles.

## Commandes

```bash
cd web && npm run dev      # dev local (localhost:3000)
cd web && npm run build    # OBLIGATOIRE avant tout push (voir fonbench-check)
git push                   # Vercel redéploie automatiquement
```

## Comptes et accès

- Admins (définis dans une migration) : `izzoudeenkanta@gmail.com`, `izzoudine.kanta@epitech.eu`.
- Secrets : tous dans `.env` racine (jamais commité). Les mêmes existent en
  **secrets GitHub Actions** (`SUPABASE_URL`, `SUPABASE_SECRET_KEY`, `HF_TOKEN`,
  `PAT_CLONE`, `LIGHTNING_USER_ID`, `LIGHTNING_API_KEY`) et en **variables Vercel**.
  Changer une valeur = la mettre à jour aux **trois** endroits.
