---
name: fonbench-security
description: Règles de sécurité de FonBench — gestion des secrets, RLS, actions serveur, exécution de modèles tiers, tokens utilisateurs. À charger avant de toucher à l'authentification, aux clés, aux politiques d'accès, aux routes API ou au worker.
---

# FonBench — sécurité

Le projet manipule trois choses sensibles : des **clés de service**, des
**tokens d'utilisateurs tiers**, et du **code de modèles inconnus**. Chacune a
sa règle.

## 1. Secrets — les trois emplacements

Chaque secret vit à **trois** endroits qui doivent rester synchronisés :

| Emplacement | Usage |
|---|---|
| `.env` (racine) + `web/.env.local` | développement local |
| Variables d'environnement **Vercel** | site en production |
| **Secrets GitHub Actions** | déclencheur automatique |

Règles :
- `.env*` est dans `.gitignore` — **vérifier avant chaque premier commit** qu'aucun secret n'est indexé (`git status`).
- **Jamais** de préfixe `NEXT_PUBLIC_` sur une clé secrète : tout ce qui porte ce préfixe est envoyé au navigateur de chaque visiteur. La clé secrète Supabase s'appelle `SUPABASE_SECRET_KEY`, sans préfixe.
- Un secret affiché en clair dans une conversation, un log ou une capture doit être considéré comme compromis → le **régénérer**.

## 2. Clé service vs session utilisateur

- **Client de session** (`lib/supabase/server.ts`) : agit avec l'identité de
  l'utilisateur connecté, soumis à la RLS. **À utiliser par défaut.**
- **Clé service** (`lib/supabase/admin.ts`) : **contourne toute la RLS**.
  Réservée aux opérations serveur qui doivent voir/écrire au-delà d'un
  utilisateur : mise en file, quotas, déduplication, worker.
  - `import "server-only"` en tête du fichier — ne doit jamais atteindre le client.
  - Ne jamais l'utiliser pour modifier un profil : le trigger `protect_profile_fields`
    exige une identité admin réelle (voir `fonbench`).

## 3. Les actions serveur sont des endpoints publics

Une Server Action peut être appelée directement, sans passer par l'interface.
**Masquer un bouton ne protège rien.** Toute action sensible doit
**re-vérifier le rôle en base** à chaque appel :

```ts
async function requireAdmin() {
  const supabase = await createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) redirect("/login");
  const { data: profile } = await supabase
    .from("profiles").select("role").eq("id", user.id).single();
  if (profile?.role !== "admin") redirect("/");
  // ...
}
```

Garde-fous déjà en place : un admin ne peut ni se suspendre ni se supprimer
lui-même ; un utilisateur ne peut pas modifier son propre `role`, `status` ou
quota (trigger en base, pas seulement dans l'interface).

## 4. Politiques RLS attendues

| Table | Lecture | Écriture |
|---|---|---|
| `results`, `benchmarks` | **publique** (leaderboard sans compte) | admin |
| `profiles` | son propre profil, ou tout si admin | son profil (champs non protégés) |
| `submissions` | les siennes, ou toutes si admin | **serveur uniquement** (quota + déduplication) |
| `submission_secrets` | **aucune policy** → inaccessible sauf clé service | idem |

Après toute migration touchant à la RLS, vérifier qu'une lecture avec la **clé
publiable** ne ramène que ce qui doit être public.

## 5. Tokens Hugging Face des utilisateurs

Quand quelqu'un soumet un modèle privé, il confie **son** token. Règles strictes :

- Demander un token **lecture seule**, idéalement restreint au dépôt concerné.
- Stocké dans `submission_secrets` (table sans policy RLS), **jamais** dans `submissions`.
- **Supprimé dès la fin de l'évaluation**, succès ou échec — c'est dans le `finally` du worker.
- **Jamais journalisé** : ne pas l'inclure dans un message d'erreur, un log, ou une URL.
- Prévenir clairement l'utilisateur que **le score sera public** même si le modèle est privé.

## 6. Exécuter des modèles inconnus

Le worker charge du code publié par des tiers. Non négociable :

- **`trust_remote_code=False`** — on n'exécute jamais le code custom d'un dépôt soumis, uniquement les architectures standard de `transformers`.
- Limite de taille (8 milliards de paramètres) et `max_runtime` sur le job : un modèle pathologique ne peut pas vider les crédits.
- Le worker tourne dans un job **isolé et éphémère**, pas sur une machine partagée persistante.
- Validation du `model_id` par expression régulière avant tout appel réseau.

## 7. Surface publique

- Ne publier que des **scores agrégés** (WER/CER), jamais les transcriptions
  produites énoncé par énoncé — cela divulguerait progressivement le contenu
  d'un futur jeu de test privé.
- `/api/check-model` est réservée aux comptes **approuvés** : sinon elle
  deviendrait un proxy anonyme vers l'API Hugging Face.
- Les quotas par utilisateur sont autant une protection anti-abus qu'une
  économie de GPU.

## 8. OAuth

- Toute nouvelle URL (domaine, preview Vercel) doit être ajoutée dans Supabase →
  Authentication → URL Configuration. Ne **pas** élargir avec un joker permissif.
- Les secrets clients Google/GitHub vivent dans le dashboard Supabase, pas dans le code.

## 9. Dettes de sécurité connues (à traiter)

- Le token GitHub utilisé pour le clone est **fine-grained mais large** (« All
  repositories », sans expiration). À remplacer par un token limité au seul dépôt
  FonBench, en lecture de contenu, avec expiration.
- Les secrets ayant transité en clair pendant le développement mériteraient une
  **rotation** avant une ouverture large du site.
- Pas encore de limitation de débit sur les routes API au-delà du filtre
  « compte approuvé » — à ajouter si le trafic augmente.

## Réflexe avant chaque déploiement

1. `git status` — aucun `.env` indexé.
2. Aucune clé secrète sans son préfixe correct / aucune clé secrète côté client.
3. Toute nouvelle action serveur re-vérifie l'identité et le rôle.
4. Tout nouveau champ sensible est couvert par une policy RLS explicite.
