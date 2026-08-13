-- ============================================================
-- FonBench — séparer les modèles fongbe des modèles de base
--
-- Mélanger les deux dans un seul classement induit en erreur : un Whisper
-- multilingue à 143 % de WER n'est pas « mauvais », il n'a simplement
-- jamais vu de fongbe. Les comparer côte à côte n'a de sens que pour
-- mesurer l'apport du fine-tuning, pas pour désigner un vainqueur.
--
--   'fongbe' : entraîné ou affiné sur du fongbe
--   'base'   : modèle générique, multilingue ou d'une autre langue,
--              évalué tel quel en zéro-shot
--
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

alter table public.results
  add column if not exists model_kind text not null default 'base';
alter table public.results
  drop constraint if exists results_model_kind_check;
alter table public.results
  add constraint results_model_kind_check
  check (model_kind in ('fongbe', 'base'));

-- Déclaré au dépôt d'une demande publique, repris tel quel dans le résultat.
alter table public.public_requests
  add column if not exists model_kind text not null default 'base';
alter table public.public_requests
  drop constraint if exists public_requests_model_kind_check;
alter table public.public_requests
  add constraint public_requests_model_kind_check
  check (model_kind in ('fongbe', 'base'));

create index if not exists results_kind_idx
  on public.results (benchmark_id, model_kind)
  where not is_hidden;

-- Classement des 30 modèles déjà évalués. Tout le reste reste 'base'.
update public.results set model_kind = 'fongbe'
 where model_id in (
   'fonbench/wav2vec2-large-xlsr-53-fon-30h',
   'fonbench/mms-300m-fon-30h',
   'fonbench/w2v-bert-2.0-fon-30h',
   'fonbench/AfriHuBERT-fon-30h',
   'asrDIL/mms-fongbe-finetuned-v4',
   'asrDIL/fongbe-asr-v1.1.0',
   'whettenr/asr-fon-with-diacritics',
   'whettenr/asr-fon-without-diacritics',
   'whettenr/asr-fon-with-diacritics-bpe-256',
   'whettenr/asr-fon-streaming-conformer-without-diacritics',
   'whettenr/asr-fon-french-streaming-conformer-without-diacritics',
   'Zelyanoth/wav2vec2-bert-fon',
   'Professor/mms-300m-fongbe',
   'inesassia/fonbench-mms-1b-fon-ft',
   'misterkissi/whisper-small-fongbe',
   'billfass/fongbe_asr_model',
   'aioxlabs/dvoice-fongbe',
   'speechbrain/asr-wav2vec2-dvoice-fongbe',
   'chrisjay/fonxlsr',
   'OctaSpace/wav2vec2-bert-fongbe'
 );

-- space_finish : transporter la catégorie déclarée jusqu'au résultat.
create or replace function public.space_finish(
  p_token text, p_id uuid, p_status text,
  p_metrics jsonb, p_meta jsonb, p_error text
) returns text
language plpgsql security definer set search_path = ''
as $$
declare
  v_req public.public_requests;
  v_ver int;
  v_owner uuid;
  v_sub uuid;
begin
  perform public.space_auth(p_token);
  select * into v_req from public.public_requests where id = p_id;
  if v_req.id is null then
    raise exception 'Demande inconnue';
  end if;

  if p_status <> 'done' then
    update public.public_requests
       set status = 'failed', error_message = left(coalesce(p_error, ''), 500),
           finished_at = now()
     where id = p_id;
    delete from public.public_eval_progress where request_id = p_id;
    return 'failed';
  end if;

  select version into v_ver from public.benchmarks where id = v_req.benchmark_id;

  -- Les soumissions publiques sont rattachées au compte admin : la colonne
  -- user_id est obligatoire. Sans admin, échouer avec un message lisible
  -- plutôt qu'une violation de contrainte au bout de plusieurs heures.
  select id into v_owner from public.profiles
   where role = 'admin' order by created_at limit 1;
  if v_owner is null then
    raise exception 'Aucun profil admin : impossible de rattacher le score.';
  end if;

  insert into public.submissions
    (user_id, model_id, model_revision, model_params, benchmark_id,
     benchmark_version, status, finished_at)
  values
    (v_owner, v_req.model_id, v_req.model_revision,
     (p_meta ->> 'model_params')::bigint, v_req.benchmark_id,
     coalesce(v_ver, 1), 'done', now())
  returning id into v_sub;

  insert into public.results
    (submission_id, model_id, model_revision, benchmark_id, benchmark_version,
     wer, cer, mer, wil, wer_notone, cer_notone, wer_ton, twer,
     rtf, rtfx, eval_seconds, architecture, decoder_type, model_params,
     gpu_name, worker_version, model_kind)
  values
    (v_sub, v_req.model_id, v_req.model_revision, v_req.benchmark_id,
     coalesce(v_ver, 1),
     (p_metrics ->> 'wer')::numeric,       (p_metrics ->> 'cer')::numeric,
     (p_metrics ->> 'mer')::numeric,       (p_metrics ->> 'wil')::numeric,
     (p_metrics ->> 'wer_seg')::numeric,   (p_metrics ->> 'cer_seg')::numeric,
     (p_metrics ->> 'wer_ton')::numeric,   (p_metrics ->> 'twer')::numeric,
     (p_meta ->> 'rtf')::numeric,          (p_meta ->> 'rtfx')::numeric,
     (p_meta ->> 'eval_seconds')::numeric,
     p_meta ->> 'architecture',            p_meta ->> 'decoder_type',
     (p_meta ->> 'model_params')::bigint,
     -- Le matériel du Space est partagé : le RTFx n'est PAS comparable à
     -- celui mesuré sur L4. On le marque pour que l'affichage le sépare.
     coalesce(p_meta ->> 'hardware', 'HF Space'),
     coalesce(p_meta ->> 'worker_version', 'space'),
     coalesce(v_req.model_kind, 'base'));

  update public.public_requests
     set status = 'done', finished_at = now(), progress_done = progress_total
   where id = p_id;
  delete from public.public_eval_progress where request_id = p_id;

  return 'done';
end;
$$;

grant execute on function
  public.space_finish(text, uuid, text, jsonb, jsonb, text) to anon;
