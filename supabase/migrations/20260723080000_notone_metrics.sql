-- ============================================================
-- FonBench — WER/CER insensibles aux tons
-- Pour une langue tonale, les conventions de marquage tonal diffèrent
-- d'un corpus à l'autre (ALFFA n'en met aucune, JML les met toutes).
-- Ces métriques comparent la justesse phonétique de base, accents retirés.
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

alter table public.results
  add column if not exists wer_notone numeric,   -- WER après suppression des tons
  add column if not exists cer_notone numeric;   -- CER après suppression des tons
