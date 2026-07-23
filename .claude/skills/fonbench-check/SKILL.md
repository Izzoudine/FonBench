---
name: fonbench-check
description: Vérifications à exécuter après CHAQUE modification de FonBench — build, routes, base de données, sanity-check des scores. À lancer avant d'annoncer qu'une étape est terminée, et avant tout push.
---

# FonBench — vérifier chaque étape

Objectif : ne jamais annoncer « c'est fait » sans preuve. Chaque niveau ci-dessous
correspond à un type de modification. Faire au minimum le niveau concerné.

## Niveau 1 — Toute modification du site (`web/`)

```bash
cd web && npm run build
```

**Obligatoire, sans exception.** Ce build attrape les erreurs TypeScript *et* les
incompatibilités Base UI (`asChild`, `render`, groupes de menus) qui, sinon,
n'apparaissent qu'à l'exécution chez l'utilisateur. Un build rouge = ne pas pousser.

Vérifier ensuite que les routes attendues figurent bien dans la liste affichée en
fin de build.

## Niveau 2 — Fumée sur les pages (serveur de dev lancé)

```powershell
foreach ($p in @("/", "/benchmarks", "/about", "/login", "/submit", "/submissions", "/admin", "/profile")) {
  try { $r = Invoke-WebRequest "http://localhost:3000$p" -UseBasicParsing -TimeoutSec 60
        "$p -> $($r.StatusCode)" } catch { "$p -> $($_.Exception.Response.StatusCode.value__)" }
}
```

Attendu : `200` sur les pages publiques ; `307` (redirection vers `/login`) sur
les pages protégées quand on n'est pas connecté — c'est le comportement correct,
pas une erreur.

Penser aussi à **lire les logs du serveur de dev** : les avertissements Base UI
(« expected a native `<button>` », « MenuGroupContext is missing ») n'apparaissent
que là et signalent de vrais bugs.

## Niveau 3 — État de la base

La base est la source de vérité. Accès direct (le connecteur MCP pointe sur un
autre compte, ne pas l'utiliser) — les valeurs viennent du `.env` racine :

```powershell
$key = "<SUPABASE_SECRET_KEY du .env>"
$h = @{ apikey = $key; Authorization = "Bearer $key" }
$base = "https://cqdimvcnmhrsdcoobkmd.supabase.co/rest/v1"

# Avancement de la file
Invoke-RestMethod "$base/submissions?select=model_id,benchmark_id,status,error_message" -Headers $h

# Leaderboard tel que le public le voit
Invoke-RestMethod "$base/results?is_hidden=eq.false&select=model_id,benchmark_id,wer,cer&order=wer" -Headers $h

# Comptes et rôles
Invoke-RestMethod "$base/profiles?select=email,role,status,motivation" -Headers $h
```

Utile pour distinguer un bug d'interface d'un vrai problème de données : si
l'écran affiche quelque chose d'inattendu, comparer d'abord avec la base.

## Niveau 4 — Modification du worker (`worker/`)

Toujours tester **en local et en mode réduit** avant d'engager du GPU :

```powershell
cd worker
$env:MAX_UTTERANCES="5"; $env:RUN_ONCE="1"; $env:BATCH_SIZE="2"
python worker.py
```

Cela traite la file réelle mais sur 5 énoncés seulement. **Supprimer ensuite les
résultats de test** (ils ne sont pas représentatifs et bloqueraient la vraie éval
par déduplication) :

```powershell
Invoke-RestMethod "$base/results?worker_version=eq.<version testee>" -Method Delete -Headers $h
# puis remettre les soumissions en file
Invoke-RestMethod "$base/submissions?status=eq.done" -Method Patch -Headers $h `
  -Body '{"status":"queued","started_at":null,"finished_at":null}'
```

## Niveau 5 — Sanity-check des scores (avant de les montrer)

Un score qui s'affiche n'est pas forcément un score valide. Règles de lecture :

| Observation | Interprétation | Action |
|---|---|---|
| WER = **100,0 %** exactement | Le modèle ne produit **aucune** sortie (que des omissions) — tête CTC non entraînée ou tokenizer cassé | Masquer |
| WER **> 100 %** | Le modèle **invente** du texte (hallucination, typique de Whisper) | Masquer |
| WER **meilleur sur Zenodo que sur ALFFA** | **Contamination probable** : tous les modèles sains font l'inverse | Poser le badge ⚠ contamination |
| Modèle publié par le même compte HF que le benchmark | Contamination quasi certaine | Poser le badge ⚠ |
| Éval qui échoue instantanément | Bug d'environnement, pas un mauvais modèle | Corriger le worker, remettre en file |

Masquer / flaguer : soit via l'admin du site, soit en base
(`is_hidden`, `contamination_flag` sur la table `results`).

## Niveau 6 — Après déploiement

- Vercel redéploie automatiquement à chaque `git push` — vérifier la page en ligne, pas seulement en local.
- Toute **nouvelle URL** (domaine, preview) doit être ajoutée dans Supabase →
  Authentication → URL Configuration, sinon le login OAuth casse en production.

## Règle finale

Avant d'annoncer qu'une étape est terminée : **build vert + preuve observée**
(code HTTP, ligne en base, ou log). Rapporter fidèlement ce qui a échoué plutôt
que d'affirmer que tout marche.
