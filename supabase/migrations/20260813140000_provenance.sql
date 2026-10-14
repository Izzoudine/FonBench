-- ============================================================
-- FonBench — provenance : qui a affiné le modèle, et sur quoi
--
-- Deux informations manquaient pour lire honnêtement le classement.
--
-- 1. QUI a affiné. Un modèle de base, un modèle que nous avons affiné et
--    un modèle affiné par un tiers ne répondent pas à la même question.
--    Les mélanger laissait croire à une compétition entre choses de
--    natures différentes. `model_kind` passe donc de deux à trois valeurs.
--
-- 2. SUR QUOI. « Affiné sur du fongbe » ne dit presque rien : ALFFA est de
--    la parole lue de 4 locuteurs, JML de la parole spontanée de plusieurs
--    centaines. Deux modèles au même WER n'ont pas appris la même chose,
--    et un modèle entraîné sur un corpus qui sert ailleurs de test n'est
--    pas comparable. Les valeurs viennent du champ `datasets` déclaré sur
--    le Hub par chaque auteur — jamais d'une supposition de notre part.
--    Le volume en heures n'est connu que pour nos propres modèles : les
--    auteurs tiers ne le publient pas.
--
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

alter table public.results
  add column if not exists train_data text,
  add column if not exists train_hours numeric,
  add column if not exists base_model text;
alter table public.public_requests
  add column if not exists train_data text,
  add column if not exists train_hours numeric,
  add column if not exists base_model text;

-- ---------- 1. Trois catégories au lieu de deux ----------

alter table public.results drop constraint if exists results_model_kind_check;
alter table public.public_requests
  drop constraint if exists public_requests_model_kind_check;

update public.results set model_kind = 'tiers' where model_kind = 'fongbe';
update public.results set model_kind = 'maison'
 where model_id like 'fonbench/%';

alter table public.results
  add constraint results_model_kind_check
  check (model_kind in ('base', 'maison', 'tiers'));

-- Une demande publique vient forcément d'un tiers : le défaut change.
alter table public.public_requests alter column model_kind set default 'tiers';
update public.public_requests set model_kind = 'tiers'
 where model_kind = 'fongbe';
alter table public.public_requests
  add constraint public_requests_model_kind_check
  check (model_kind in ('base', 'tiers'));

-- ---------- 2. Corpus d'entraînement ----------

update public.results
   set train_data = 'JML fon-split-v1.0', train_hours = 30
 where model_id like 'fonbench/%';

update public.results set train_data = 'ALFFA + ilovelanguage + FFR fon-fr'
 where model_id = 'asrDIL/mms-fongbe-finetuned-v4';
update public.results set train_data = 'beethogedeon/fongbe-speech'
 where model_id like 'whettenr/asr-fon-%';
update public.results set train_data = 'Fongbe Zenodo 2022'
 where model_id = 'Professor/mms-300m-fongbe';
update public.results set train_data = 'ALFFA (alaleye/fon)'
 where model_id = 'inesassia/fonbench-mms-1b-fon-ft';
update public.results set train_data = 'ALFFA (fon_dataset)'
 where model_id = 'chrisjay/fonxlsr';
update public.results set train_data = 'DVoice'
 where model_id in ('speechbrain/asr-wav2vec2-dvoice-fongbe',
                    'aioxlabs/dvoice-fongbe');
update public.results set train_data = 'alaleye/aloresb'
 where model_id = 'OctaSpace/wav2vec2-bert-fongbe';

-- Dire « aucun fongbe » plutôt que laisser vide : une case vide se lit
-- comme un oubli, alors que c'est ici le fait marquant.
update public.results set train_data = 'aucun fongbe'
 where model_kind = 'base' and train_data is null;

-- ---------- 3. Modèle de base ----------
-- Source : champ `base_model` de la carte du modèle, ou `_name_or_path` de
-- son config.json quand la carte est muette. Rien n'est déduit du nom.
-- C'est ce qui rend la comparaison lisible : chrisjay/fonxlsr et notre
-- wav2vec2-large-xlsr-53-fon-30h partent du même modèle, 69,3 % contre
-- 38,6 % — l'écart tient aux données et à l'entraînement, pas à la base.

update public.results set base_model = 'facebook/wav2vec2-large-xlsr-53'
 where model_id in ('fonbench/wav2vec2-large-xlsr-53-fon-30h',
                    'chrisjay/fonxlsr');
update public.results set base_model = 'facebook/mms-300m'
 where model_id in ('fonbench/mms-300m-fon-30h', 'Professor/mms-300m-fongbe');
update public.results set base_model = 'facebook/w2v-bert-2.0'
 where model_id in ('fonbench/w2v-bert-2.0-fon-30h',
                    'Zelyanoth/wav2vec2-bert-fon',
                    'OctaSpace/wav2vec2-bert-fongbe');
update public.results set base_model = 'ajesujoba/AfriHuBERT'
 where model_id = 'fonbench/AfriHuBERT-fon-30h';
update public.results set base_model = 'facebook/mms-1b-all'
 where model_id = 'inesassia/fonbench-mms-1b-fon-ft';
update public.results set base_model = 'openai/whisper-small'
 where model_id = 'misterkissi/whisper-small-fongbe';
update public.results set base_model = 'facebook/wav2vec2-xls-r-300m'
 where model_id = 'billfass/fongbe_asr_model';

create index if not exists results_kind_idx2
  on public.results (benchmark_id, model_kind)
  where not is_hidden;

-- ---------- 4. space_finish transporte la provenance ----------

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
     gpu_name, worker_version, model_kind, train_data, train_hours,
     base_model)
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
     coalesce(v_req.model_kind, 'tiers'),
     nullif(trim(coalesce(v_req.train_data, '')), ''), v_req.train_hours,
     nullif(trim(coalesce(v_req.base_model, '')), ''));

  update public.public_requests
     set status = 'done', finished_at = now(), progress_done = progress_total
   where id = p_id;
  delete from public.public_eval_progress where request_id = p_id;

  return 'done';
end;
$$;

grant execute on function
  public.space_finish(text, uuid, text, jsonb, jsonb, text) to anon;
