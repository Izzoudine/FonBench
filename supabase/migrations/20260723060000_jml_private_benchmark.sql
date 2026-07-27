-- ============================================================
-- FonBench — 3e benchmark : JML Fon (privé / held-out)
-- Sous-ensemble figé de 1 500 énoncés d'un dataset privé,
-- transcriptions humaines, ~143 locuteurs/shard. Non contaminé.
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

-- 1. Support des sous-ensembles figés + marquage privé
alter table public.benchmarks
  add column if not exists sample_size int,       -- nb d'énoncés retenus (null = tout)
  add column if not exists sample_seed int default 42,  -- graine du tirage reproductible
  add column if not exists is_private boolean not null default false;

-- 2. Le benchmark lui-même
--    Le worker lit ce dataset privé avec le token de service (HF_TOKEN),
--    applique shuffle(seed) + select(1500) → sous-ensemble reproductible.
insert into public.benchmarks
  (id, name, description, hf_dataset_id, hf_revision, hf_split, version,
   sample_size, sample_seed, is_private,
   num_utterances, duration_hours, source_url, license, is_active)
values
  ('jml-fon',
   'JML Fon (held-out)',
   'Jeu de test privé : 1 500 énoncés tirés d''un corpus fongbe à transcriptions humaines et forte diversité de locuteurs (~143/shard). Non publié — les modèles du leaderboard ne peuvent pas s''y être entraînés. Seuls les scores agrégés sont publiés.',
   'dataJML/fon-dataset-transcribed-v2',
   '5c6fecae36c2f79cf5d8442673df85cf7337e64e',
   'test', 1,
   1500, 42, true,
   1500, 3.2, null, null, true)
on conflict (id) do nothing;
