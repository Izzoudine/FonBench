-- ============================================================
-- FonBench — benchmark JML v2.1 : ROVER de l'auteur de fonasr (asrDIL), mesuré par JML le 20/10/2026
-- Vote mot à mot à 3 systèmes (code JML inchangé) : fonasr (asrDIL) à la place du w2v-BERT-cpt JML, + XLS-R-cpt + KenLM,
-- + omniASR LLM-1B v2 glouton. Contrôle : le même code redonne le vote de l'API JML sur 6 382 / 6 382 énoncés.
-- contamination_flag = true : fonasr a entendu à l'entraînement 41 des 60 voix du test (fiche du modèle, mesuré par JML).
-- Rejouable. Agrégats seulement.
-- ============================================================

do $$
declare adm uuid := (select id from public.profiles where role = 'admin' order by created_at limit 1);
begin
  if adm is null then raise exception 'aucun profil administrateur : se connecter une fois au site d''abord'; end if;
  insert into public.submissions (id, user_id, model_id, model_revision, benchmark_id, benchmark_version, status, started_at, finished_at) values ('6662bd35-603c-5783-9a1d-7d52e4bb69c7', adm, 'asrDIL/fon-asr-rover3-fonasr_xlsr_omni-v1', 'rover3, fonasr 0.9 (asrDIL/fonglab-asr-w2vbert@0e5974d) + LM + NLM, XLS-R-cpt + KenLM (JML), omniASR LLM-1B v2 glouton (JML)', 'jml-v2-1', 1, 'done', now(), now()) on conflict (id) do nothing;
  insert into public.results (submission_id, model_id, model_revision, benchmark_id, benchmark_version, wer, cer, wer_notone, cer_notone, architecture, decoder_type, worker_version, contamination_flag) values ('6662bd35-603c-5783-9a1d-7d52e4bb69c7', 'asrDIL/fon-asr-rover3-fonasr_xlsr_omni-v1', 'rover3, fonasr 0.9 (asrDIL/fonglab-asr-w2vbert@0e5974d) + LM + NLM, XLS-R-cpt + KenLM (JML), omniASR LLM-1B v2 glouton (JML)', 'jml-v2-1', 1, 0.137792, 0.05293, 0.094094, 0.041523, 'vote (fonasr w2v-BERT syllabes + XLS-R-cpt + omniASR LLM)', null, 'jml-v2.1 ; vote mot à mot JML (inference/vote.py inchangé) ; fonasr 0.9 = 0.8 pour ces sorties (poids, LM, NLM et décodage identiques, vérifié) ; voix du test entendues à l''entraînement par fonasr (41 sur 60) ; sans fuite (2 674 énoncés, 19 voix) : WER 13,41 % / 8,82 % sans tons ; réserve CPT', true)
    on conflict (model_id, model_revision, benchmark_id, benchmark_version) do update set wer = excluded.wer, cer = excluded.cer, wer_notone = excluded.wer_notone, cer_notone = excluded.cer_notone, architecture = excluded.architecture, decoder_type = excluded.decoder_type, worker_version = excluded.worker_version, contamination_flag = excluded.contamination_flag;
end $$;
