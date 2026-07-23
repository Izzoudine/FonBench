-- ============================================================
-- FonBench — type de décodage sur les résultats
-- Distinction fondamentale en ASR :
--   · CTC              : non auto-régressif, rapide (wav2vec2, w2v-BERT, MMS…)
--   · encoder-decoder  : auto-régressif, contexte linguistique (Whisper…)
--   · transducer       : RNN-T / streaming
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

alter table public.results
  add column if not exists decoder_type text;

create index if not exists results_decoder_idx
  on public.results (benchmark_id, decoder_type)
  where not is_hidden;
