-- ============================================================
-- FonBench — suite complète de métriques
-- Qualité (MER, WIL), tonales (WER_ton, T-WER), efficience (RTFx, GPU, VRAM).
-- WER_seg / CER_seg réutilisent les colonnes wer_notone / cer_notone.
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

alter table public.results
  -- segmentale (dé-tonalisée) — si la migration notone n'a pas été jouée
  add column if not exists wer_notone numeric,
  add column if not exists cer_notone numeric,
  -- qualité
  add column if not exists mer numeric,
  add column if not exists wil numeric,
  -- tonales (null si le corpus n'annote pas les tons — non biaisé)
  add column if not exists wer_ton numeric,
  add column if not exists twer numeric,
  -- efficience
  add column if not exists rtfx numeric,
  add column if not exists gpu_name text,
  add column if not exists peak_vram_mb int;

-- Classement T-WER (là où il existe) puis WER_seg
create index if not exists results_twer_idx
  on public.results (benchmark_id, twer)
  where not is_hidden and twer is not null;
