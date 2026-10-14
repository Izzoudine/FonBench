# Déployer le benchmark JML v2.1 sur FonBench — guide pas à pas (pour Izzoudine)

Durée : ~15 minutes. **Aucune évaluation à lancer** : les 132 résultats sont déjà calculés et contenus dans une migration SQL.

## 0. Ce qu'il faut
- Accès administrateur au projet **Supabase** de FonBench (Dashboard → SQL Editor).
- Accès au projet **Vercel** du site (ou à l'hébergement actuel de `web/`).
- Avoir **déjà ouvert une session une fois sur le site** avec le compte administrateur (la migration rattache les résultats au
  premier profil `admin` ; sans lui elle s'arrête avec le message « aucun profil administrateur »).

## 1. Récupérer la branche
```bash
git fetch origin
git checkout benchmark-jml-v2.1
```
Fichiers concernés : `supabase/migrations/20261011210000_jml_v2_1_final.sql` (données), `web/app/page.tsx`,
`web/app/submit/page.tsx`, `web/lib/types.ts`, `worker/worker.py` (petits changements), `benchmark-jml-v2.1/` (rapport, tableaux, code).

## 2. Base de données (Supabase)
1. Supabase Dashboard → **SQL Editor** → **New query**.
2. Coller **tout** le contenu de `supabase/migrations/20261011210000_jml_v2_1_final.sql` → **Run**.
   - Ou, si vous utilisez la CLI : `supabase db push` (la migration est dans `supabase/migrations/`).
   - Inutile d'exécuter `20261010200000_jml_v2_1.sql` (version du 10/10, gardée pour l'historique) ; si elle a déjà été exécutée,
     la nouvelle met les lignes à jour. La migration est **rejouable** : la relancer ne crée pas de doublon.
3. Vérifier (SQL Editor) :
```sql
select id, accepts_submissions, ranking_metric from public.benchmarks where id like 'jml-v2-1%';
-- attendu : jml-v2-1 | false | wer   et   jml-v2-1-architectures | false | wer
select benchmark_id, count(*) from public.results where benchmark_id like 'jml-v2-1%' group by 1;
-- attendu : jml-v2-1 = 67   et   jml-v2-1-architectures = 65
```

## 3. Site web
1. Fusionner la branche dans la branche déployée (ou déployer la branche directement sur Vercel).
2. Aucune nouvelle variable d'environnement : les mêmes qu'aujourd'hui (`NEXT_PUBLIC_SUPABASE_URL`,
   `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY`, `SUPABASE_SECRET_KEY`, `HF_TOKEN`, `GITHUB_DISPATCH_TOKEN`, `GITHUB_REPO`).
3. Avant de déployer, vérifier que ça compile : `cd web && npm ci && npm run build`
   (**non testé de notre côté** : notre machine de test a été arrêtée avant ce contrôle — merci de le faire).
4. Ce que changent les 3 fichiers web : classement sur le **WER avec tons** pour les benchmarks dont `ranking_metric = 'wer'`
   (les autres benchmarks gardent leur classement) ; le formulaire de soumission ne propose plus les benchmarks fermés.

## 4. Worker
`worker/worker.py` refuse une soumission sur un benchmark fermé (garde-fou). À redéployer seulement si le worker tourne en continu.

## 5. Vérifier sur le site
- La page d'accueil propose **« JML Fon v2.1 »** et **« architectures à données égales »**.
- En tête de « JML Fon v2.1 » : le vote JML (WER tonal **14,19 %**), puis le vote de l'API (14,22 %), puis les modèles JML seuls.
- Le meilleur modèle externe est `asrDIL/mms-fongbe-finetuned-v4` (50,87 %) ; la meilleure carte omniASR est LLM Unlimited 7B v2 (54,10 %).
- Le formulaire « Soumettre » ne propose pas ces deux benchmarks.

## 6. En cas de problème : annuler
```sql
delete from public.results     where benchmark_id like 'jml-v2-1%';
delete from public.submissions where benchmark_id like 'jml-v2-1%';
delete from public.benchmarks  where id like 'jml-v2-1%';
```
(Les colonnes ajoutées `accepts_submissions` / `ranking_metric` peuvent rester : valeurs par défaut sans effet sur les autres benchmarks.)

## Contact
Questions sur les chiffres ou le protocole : JML (Pricile GANGBE). Détails : `README.md` et `rapport.md` de ce dossier.
