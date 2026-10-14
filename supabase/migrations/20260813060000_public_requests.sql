-- ============================================================
-- FonBench — évaluation publique depuis le Space Hugging Face
--
-- Le Space est un évaluateur autonome : il prend les demandes du public,
-- charge le corpus de test PRIVÉ (token HF côté Space, jamais exposé),
-- évalue sur son CPU et republie les scores.
--
-- Trois principes tenus par ce schéma :
--
--  1. Le Space n'a PAS la clé service. Il agit via quatre fonctions
--     `security definer` protégées par un jeton partagé. Même si un modèle
--     piégé volait ce jeton, sa portée se limite à la file publique — pas
--     à la base. La clé service ne quitte jamais la L4 et le serveur web.
--
--  2. Aucune transcription n'est stockée. La reprise après redémarrage
--     s'appuie sur des COMPTEURS d'erreurs cumulables (substitutions,
--     suppressions, insertions…), dont la somme redonne exactement les
--     mêmes WER/CER/T-WER qu'un calcul en un seul passage. Le corpus privé
--     ne laisse donc aucune empreinte en base.
--
--  3. Le public voit l'avancement, jamais les coordonnées d'un déposant :
--     la vue `public_queue` n'expose que modèle, état et progression.
--
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

-- ---------- 1. Demandes déposées depuis le Space ----------

create table if not exists public.public_requests (
  id uuid primary key default gen_random_uuid(),
  model_id text not null
    check (model_id ~ '^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$'),
  hf_username text,                       -- déclaré, non vérifié : jamais affiché
  contact text,                           -- facultatif, jamais exposé publiquement
  note text,
  benchmark_id text not null default 'jml-test-v1'
    references public.benchmarks (id),
  model_revision text,                    -- résolu par le Space au démarrage
  status text not null default 'pending'
    check (status in ('pending', 'running', 'done', 'failed', 'rejected')),
  error_message text,
  progress_done int not null default 0,
  progress_total int not null default 0,
  heartbeat_at timestamptz,               -- vivant ? sinon la tâche est reprise
  created_at timestamptz not null default now(),
  finished_at timestamptz
);

-- Rattrapage : une première version de cette migration a pu créer la table
-- avec un schéma plus pauvre (pas de benchmark, pas de progression). Les
-- `if not exists` ci-dessus ne l'auraient pas mise à niveau.
alter table public.public_requests
  add column if not exists benchmark_id text not null default 'jml-test-v1',
  add column if not exists model_revision text,
  add column if not exists error_message text,
  add column if not exists progress_done int not null default 0,
  add column if not exists progress_total int not null default 0,
  add column if not exists heartbeat_at timestamptz,
  add column if not exists finished_at timestamptz,
  drop column if exists reviewed_at;

-- Sur le chemin « table déjà créée », la clé étrangère vers benchmarks
-- n'existe pas encore ; sur le chemin « création neuve », elle est déjà
-- posée en ligne (sous un autre nom) — d'où le test sur son existence
-- plutôt que sur son nom, pour ne pas en créer une seconde.
do $$ begin
  if not exists (
    select 1 from pg_constraint
     where conrelid = 'public.public_requests'::regclass and contype = 'f'
  ) then
    alter table public.public_requests
      add constraint public_requests_benchmark_fk
      foreign key (benchmark_id) references public.benchmarks (id);
  end if;
end $$;

-- L'ancien jeu d'états (accepted/rejected) devient pending/running/done/…
alter table public.public_requests
  drop constraint if exists public_requests_status_check;
alter table public.public_requests
  add constraint public_requests_status_check
  check (status in ('pending', 'running', 'done', 'failed', 'rejected'));

alter table public.public_requests
  drop constraint if exists public_requests_model_id_check;
alter table public.public_requests
  add constraint public_requests_model_id_check
  check (model_id ~ '^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$');

drop index if exists public.public_requests_pending_idx;
create index if not exists public_requests_queue_idx
  on public.public_requests (status, created_at);

-- Reprise après redémarrage : compteurs cumulés, jamais de texte.
create table if not exists public.public_eval_progress (
  request_id uuid primary key
    references public.public_requests (id) on delete cascade,
  next_chunk int not null default 0,      -- première tranche non traitée
  counters jsonb not null default '{}'::jsonb,
  audio_seconds numeric not null default 0,
  compute_seconds numeric not null default 0,
  updated_at timestamptz not null default now()
);

-- Jetons du Space. RLS sans policy : seule la clé service peut les lire.
create table if not exists public.space_tokens (
  token text primary key,
  label text,
  created_at timestamptz not null default now()
);

alter table public.public_requests enable row level security;
alter table public.public_eval_progress enable row level security;
alter table public.space_tokens enable row level security;

-- Dépôt ouvert à tous (le Space est anonyme)…
drop policy if exists "public_requests_insert_anyone" on public.public_requests;
create policy "public_requests_insert_anyone" on public.public_requests
  for insert with check (true);
-- …lecture directe réservée aux admins (le public passe par la vue).
drop policy if exists "public_requests_admin_read" on public.public_requests;
create policy "public_requests_admin_read" on public.public_requests
  for select using (public.is_admin());
drop policy if exists "public_requests_admin_update" on public.public_requests;
drop policy if exists "public_requests_admin_write" on public.public_requests;
create policy "public_requests_admin_write" on public.public_requests
  for update using (public.is_admin()) with check (public.is_admin());

-- public_eval_progress et space_tokens : AUCUNE policy → clé service et
-- fonctions `security definer` uniquement.

-- ---------- 2. Garde-fous à l'insertion ----------
-- Le GPU/CPU d'évaluation est une ressource finie : on l'empêche d'être
-- saturé par un flot de demandes, au niveau de la base plutôt que du Space
-- (un formulaire se contourne, une contrainte serveur non).

create or replace function public.limit_public_requests()
returns trigger
language plpgsql security definer set search_path = ''
as $$
begin
  if exists (
    select 1 from public.public_requests
     where model_id = new.model_id
       and benchmark_id = new.benchmark_id
       and status in ('pending', 'running')
  ) then
    raise exception 'Ce modèle est déjà en file d''attente.';
  end if;

  if (select count(*) from public.public_requests
       where created_at > now() - interval '1 hour') >= 20 then
    raise exception 'Trop de demandes cette heure-ci, réessayez plus tard.';
  end if;

  if (select count(*) from public.public_requests
       where status = 'pending') >= 50 then
    raise exception 'La file est pleine, réessayez quand elle se sera vidée.';
  end if;

  return new;
end;
$$;

drop trigger if exists public_requests_rate_limit on public.public_requests;
create trigger public_requests_rate_limit
  before insert on public.public_requests
  for each row execute function public.limit_public_requests();

-- ---------- 3. Vue publique de la file ----------
-- `security_invoker = false` (volontaire) : la vue contourne la RLS de
-- public_requests pour n'en exposer que des colonnes inoffensives. Ni
-- contact, ni pseudo déclaré (non vérifié → usurpation possible).

drop view if exists public.public_queue;
create view public.public_queue
with (security_invoker = false) as
  select id, model_id, benchmark_id, status, error_message,
         progress_done, progress_total, created_at, finished_at
    from public.public_requests;

grant select on public.public_queue to anon, authenticated;

-- ---------- 4. API du Space (jeton partagé, pas la clé service) ----------

create or replace function public.space_auth(p_token text)
returns void
language plpgsql security definer set search_path = ''
as $$
begin
  if p_token is null or not exists (
    select 1 from public.space_tokens where token = p_token
  ) then
    raise exception 'Jeton invalide';
  end if;
end;
$$;

-- Prend la prochaine tâche : d'abord une évaluation abandonnée (Space
-- redémarré en plein travail — le cas normal ici), sinon une demande neuve.
create or replace function public.space_claim(p_token text)
returns jsonb
language plpgsql security definer set search_path = ''
as $$
declare
  v_req public.public_requests;
  v_bench public.benchmarks;
  v_prog public.public_eval_progress;
begin
  perform public.space_auth(p_token);

  update public.public_requests
     set heartbeat_at = now()
   where id = (
     select id from public.public_requests
      where status = 'running'
        and (heartbeat_at is null or heartbeat_at < now() - interval '20 minutes')
      order by created_at
      limit 1
      for update skip locked
   )
  returning * into v_req;

  if v_req.id is null then
    update public.public_requests
       set status = 'running', heartbeat_at = now()
     where id = (
       select id from public.public_requests
        where status = 'pending'
        order by created_at
        limit 1
        for update skip locked
     )
    returning * into v_req;
  end if;

  if v_req.id is null then
    return null;
  end if;

  select * into v_bench from public.benchmarks where id = v_req.benchmark_id;
  select * into v_prog from public.public_eval_progress where request_id = v_req.id;

  -- `to_jsonb` d'un enregistrement vide donne {"…": null} et non NULL :
  -- sans ce test, un travail neuf serait indiscernable d'une reprise.
  return jsonb_build_object(
    'request', to_jsonb(v_req) - 'contact' - 'hf_username',
    'benchmark', to_jsonb(v_bench),
    'progress', case when v_prog.request_id is null then 'null'::jsonb
                     else to_jsonb(v_prog) end
  );
end;
$$;

-- Révision résolue : refuse tout de suite si ce couple a déjà un score
-- (déduplication globale — on ne recalcule jamais deux fois la même chose).
create or replace function public.space_begin(
  p_token text, p_id uuid, p_revision text, p_total int
) returns text
language plpgsql security definer set search_path = ''
as $$
declare v_bench text; v_ver int;
begin
  perform public.space_auth(p_token);

  select r.benchmark_id, b.version into v_bench, v_ver
    from public.public_requests r
    join public.benchmarks b on b.id = r.benchmark_id
   where r.id = p_id;

  if exists (
    select 1 from public.results
     where model_id = (select model_id from public.public_requests where id = p_id)
       and model_revision = p_revision
       and benchmark_id = v_bench
       and benchmark_version = coalesce(v_ver, 1)
  ) then
    update public.public_requests
       set status = 'done', model_revision = p_revision, finished_at = now(),
           error_message = 'Déjà évalué : score existant réutilisé.'
     where id = p_id;
    return 'duplicate';
  end if;

  update public.public_requests
     set model_revision = p_revision, progress_total = p_total,
         heartbeat_at = now()
   where id = p_id;

  insert into public.public_eval_progress (request_id)
  values (p_id)
  on conflict (request_id) do nothing;

  return 'go';
end;
$$;

-- Sauvegarde d'une tranche : compteurs cumulés, aucun texte.
create or replace function public.space_checkpoint(
  p_token text, p_id uuid, p_next_chunk int, p_done int,
  p_counters jsonb, p_audio numeric, p_compute numeric
) returns void
language plpgsql security definer set search_path = ''
as $$
begin
  perform public.space_auth(p_token);

  update public.public_eval_progress
     set next_chunk = p_next_chunk, counters = p_counters,
         audio_seconds = p_audio, compute_seconds = p_compute,
         updated_at = now()
   where request_id = p_id;

  update public.public_requests
     set progress_done = p_done, heartbeat_at = now()
   where id = p_id;
end;
$$;

-- Publication du score : crée la soumission puis le résultat, en une fois.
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
     gpu_name, worker_version)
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
     coalesce(p_meta ->> 'hardware', 'HF Space CPU'),
     coalesce(p_meta ->> 'worker_version', 'space'));

  update public.public_requests
     set status = 'done', finished_at = now(), progress_done = progress_total
   where id = p_id;
  delete from public.public_eval_progress where request_id = p_id;

  return 'done';
end;
$$;

revoke all on function public.space_auth(text) from public, anon, authenticated;
grant execute on function public.space_claim(text) to anon;
grant execute on function public.space_begin(text, uuid, text, int) to anon;
grant execute on function
  public.space_checkpoint(text, uuid, int, int, jsonb, numeric, numeric) to anon;
grant execute on function
  public.space_finish(text, uuid, text, jsonb, jsonb, text) to anon;

-- ---------- 5. Corpus de test privé publié sur le Hub ----------
-- Le Space ne peut pas lire /root/data : le corpus est désormais un dataset
-- HF PRIVÉ, lisible seulement par le token stocké en secret du Space.
-- `insert … on conflict` plutôt qu'un simple `update` : le benchmark avait
-- été créé par script (pas par migration), donc il manque à toute base
-- reconstruite depuis zéro — or le défaut de public_requests le référence.
insert into public.benchmarks
  (id, name, description, hf_dataset_id, hf_revision, hf_split, version,
   num_utterances, duration_hours, license, is_private, is_active)
values
  ('jml-test-v1',
   'JML Fon test v1.0',
   'Jeu de test tenu à l''écart du corpus JML : 2 555 énoncés, 4,98 h, '
   '45 locuteurs disjoints de l''entraînement et coupure temporelle sur le '
   'texte. Non publié — seuls les scores agrégés le sont.',
   'JMLdata/fon-test-v1', 'b1c2db22604e76763cd850c2b473e80bd84b4059',
   'test', 1, 2555, 4.98, 'privé', true, true)
on conflict (id) do update
   set hf_dataset_id = excluded.hf_dataset_id,
       hf_revision = excluded.hf_revision,
       is_private = true;

-- L'ancien benchmark JML partageait 83 % de ses énoncés avec le train du
-- split v1.0 : on le retire du classement public au profit de jml-test-v1.
update public.benchmarks set is_active = false where id = 'jml-fon';

-- ---------- 6. Jeton du Space ----------
-- Valeur tirée au hasard, à recopier dans les secrets du Space
-- (SPACE_TOKEN). Si elle fuite, la révoquer par un simple delete ici.
insert into public.space_tokens (token, label)
values ('IpvHz7cdbixCEDc6Mlw8mdqdrQBBKpBXEcU1YMXwHm0', 'HF Space FonBench')
on conflict (token) do nothing;
