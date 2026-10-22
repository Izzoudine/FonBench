-- ============================================================
-- FonBench — benchmark JML v2.1 : ROVER fonasr + w2v-BERT-cpt + omniASR LLM (D-EVAL-9), système de /transcribe depuis le 20/10/2026
-- Vote mot à mot à 3 systèmes (code JML inchangé, ordre fonasr, w2v-BERT, LLM) sur les hypothèses archivées (aucune inférence).
-- contamination_flag = true : fonasr a entendu à l'entraînement 41 des 60 voix du test (fiche du modèle, mesuré par JML).
-- Rejouable. Agrégats seulement. Ajouté le 21/10/2026 (demande de Pricile).
-- ============================================================

do $$
declare adm uuid := (select id from public.profiles where role = 'admin' order by created_at limit 1);
begin
  if adm is null then raise exception 'aucun profil administrateur : se connecter une fois au site d''abord'; end if;
  insert into public.submissions (id, user_id, model_id, model_revision, benchmark_id, benchmark_version, status, started_at, finished_at) values ('d080cf6c-9869-5573-a6e6-3c4d9d7d79cf', adm, 'JaimeMaLangue/fon-best-asr-rover3-fonasr_w2vb_omni-v1', 'rover3 (API /transcribe depuis le 20/10/2026), fonasr 0.9 (asrDIL/fonglab-asr-w2vbert@0e5974d) + LM + NLM, w2v-BERT-cpt + KenLM (JML), omniASR LLM-1B v2 glouton (JML)', 'jml-v2-1', 1, 'done', now(), now()) on conflict (id) do nothing;
  insert into public.results (submission_id, model_id, model_revision, benchmark_id, benchmark_version, wer, cer, wer_notone, cer_notone, architecture, decoder_type, worker_version, contamination_flag) values ('d080cf6c-9869-5573-a6e6-3c4d9d7d79cf', 'JaimeMaLangue/fon-best-asr-rover3-fonasr_w2vb_omni-v1', 'rover3 (API /transcribe depuis le 20/10/2026), fonasr 0.9 (asrDIL/fonglab-asr-w2vbert@0e5974d) + LM + NLM, w2v-BERT-cpt + KenLM (JML), omniASR LLM-1B v2 glouton (JML)', 'jml-v2-1', 1, 0.137095, 0.052727, 0.093678, 0.041512, 'vote (fonasr w2v-BERT syllabes + w2v-BERT-cpt + omniASR LLM)', null, 'jml-v2.1 ; vote mot à mot JML (inference/vote.py inchangé) ; voix du test entendues à l''entraînement par fonasr (41 sur 60) ; sans fuite (2 674 énoncés, 19 voix) : WER 13,38 % / 8,82 % sans tons ; noms 89,8 %, mots-nombres 95,9 % (D-EVAL-10) ; réserve CPT', true)
    on conflict (model_id, model_revision, benchmark_id, benchmark_version) do update set wer = excluded.wer, cer = excluded.cer, wer_notone = excluded.wer_notone, cer_notone = excluded.cer_notone, architecture = excluded.architecture, decoder_type = excluded.decoder_type, worker_version = excluded.worker_version, contamination_flag = excluded.contamination_flag;
end $$;
