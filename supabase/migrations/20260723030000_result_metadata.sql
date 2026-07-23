-- ============================================================
-- FonBench — métadonnées des résultats (filtres du leaderboard)
-- Ajoute l'architecture et la taille du modèle sur chaque résultat,
-- pour pouvoir filtrer et trier le classement.
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

alter table public.results
  add column if not exists architecture text,      -- model_type HF : whisper, wav2vec2, wav2vec2-bert…
  add column if not exists model_params bigint;    -- nombre de paramètres

-- Tri fréquent : classement par benchmark filtré sur l'architecture
create index if not exists results_arch_idx
  on public.results (benchmark_id, architecture)
  where not is_hidden;
