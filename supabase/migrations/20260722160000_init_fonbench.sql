-- ============================================================
-- FonBench — schéma initial
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

-- ---------- 1. Profils utilisateurs ----------
create table public.profiles (
  id uuid primary key references auth.users (id) on delete cascade,
  email text,
  full_name text,
  affiliation text,
  hf_username text,
  motivation text,
  role text not null default 'user' check (role in ('user', 'admin')),
  status text not null default 'pending' check (status in ('pending', 'approved', 'suspended')),
  quota_limit int not null default 2,
  quota_period text not null default 'week' check (quota_period in ('day', 'week', 'month')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

-- Création automatique du profil à la première connexion OAuth.
-- L'email ci-dessous devient automatiquement admin approuvé (bootstrap).
create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer set search_path = ''
as $$
begin
  insert into public.profiles (id, email, full_name, role, status)
  values (
    new.id,
    new.email,
    coalesce(new.raw_user_meta_data ->> 'full_name', new.raw_user_meta_data ->> 'name'),
    case when new.email = 'maqsoudtawaliou@gmail.com' then 'admin' else 'user' end,
    case when new.email = 'maqsoudtawaliou@gmail.com' then 'approved' else 'pending' end
  );
  return new;
end;
$$;

create trigger on_auth_user_created
  after insert on auth.users
  for each row execute function public.handle_new_user();

-- Helper : l'utilisateur courant est-il admin ?
create or replace function public.is_admin()
returns boolean
language sql stable
security definer set search_path = ''
as $$
  select exists (
    select 1 from public.profiles
    where id = (select auth.uid()) and role = 'admin'
  );
$$;

-- Un utilisateur ne peut pas modifier lui-même son rôle/statut/quota.
create or replace function public.protect_profile_fields()
returns trigger
language plpgsql
security definer set search_path = ''
as $$
begin
  if not public.is_admin() then
    new.role := old.role;
    new.status := old.status;
    new.quota_limit := old.quota_limit;
    new.quota_period := old.quota_period;
  end if;
  new.updated_at := now();
  return new;
end;
$$;

create trigger protect_profile_fields
  before update on public.profiles
  for each row execute function public.protect_profile_fields();

-- ---------- 2. Benchmarks ----------
create table public.benchmarks (
  id text primary key,                -- slug, ex. 'alffa-fon'
  name text not null,
  description text,
  hf_dataset_id text not null,        -- ex. 'alaleye/fon'
  hf_revision text not null,          -- hash git figé → scores comparables
  hf_config text,
  hf_split text not null default 'test',
  version int not null default 1,     -- incrémenté si les données changent
  num_utterances int,
  duration_hours numeric,
  source_url text,
  license text,
  is_active boolean not null default true,
  created_at timestamptz not null default now()
);

-- ---------- 3. Soumissions ----------
create table public.submissions (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.profiles (id) on delete cascade,
  model_id text not null,             -- repo HF, ex. 'org/mon-modele'
  model_revision text not null,       -- hash résolu à la soumission
  model_params bigint,
  benchmark_id text not null references public.benchmarks (id),
  benchmark_version int not null default 1,
  status text not null default 'queued'
    check (status in ('queued', 'running', 'done', 'failed', 'canceled')),
  error_message text,
  is_private_model boolean not null default false,
  created_at timestamptz not null default now(),
  started_at timestamptz,
  finished_at timestamptz
);

-- Déduplication GLOBALE (tous comptes confondus) : une seule évaluation par
-- (modèle, révision, benchmark, version). Un échec ou une annulation
-- libère le slot pour une nouvelle tentative.
create unique index submissions_unique_eval
  on public.submissions (model_id, model_revision, benchmark_id, benchmark_version)
  where status in ('queued', 'running', 'done');

create index submissions_user_idx on public.submissions (user_id, created_at desc);
create index submissions_status_idx on public.submissions (status) where status in ('queued', 'running');

-- ---------- 4. Secrets de soumission (modèles privés) ----------
-- RLS activée SANS policy : seule la clé service (serveur + worker) y accède.
-- Le worker supprime la ligne dès l'évaluation terminée.
create table public.submission_secrets (
  submission_id uuid primary key references public.submissions (id) on delete cascade,
  hf_token text not null,
  created_at timestamptz not null default now()
);

-- ---------- 5. Résultats ----------
create table public.results (
  id uuid primary key default gen_random_uuid(),
  submission_id uuid not null unique references public.submissions (id) on delete cascade,
  model_id text not null,
  model_revision text not null,
  benchmark_id text not null references public.benchmarks (id),
  benchmark_version int not null default 1,
  wer numeric not null,
  cer numeric not null,
  rtf numeric,                        -- facteur temps réel (V2)
  eval_seconds numeric,
  worker_version text,
  is_hidden boolean not null default false,
  contamination_flag boolean not null default false,
  created_at timestamptz not null default now(),
  unique (model_id, model_revision, benchmark_id, benchmark_version)
);

create index results_leaderboard_idx on public.results (benchmark_id, wer) where not is_hidden;

-- ---------- 6. Row Level Security ----------
alter table public.profiles enable row level security;
alter table public.benchmarks enable row level security;
alter table public.submissions enable row level security;
alter table public.submission_secrets enable row level security;
alter table public.results enable row level security;

-- profiles : chacun voit/édite le sien, l'admin voit tout
create policy "profiles_select_own_or_admin" on public.profiles
  for select using ((select auth.uid()) = id or public.is_admin());
create policy "profiles_update_own" on public.profiles
  for update using ((select auth.uid()) = id)
  with check ((select auth.uid()) = id);
create policy "profiles_update_admin" on public.profiles
  for update using (public.is_admin()) with check (public.is_admin());

-- benchmarks : lecture publique (leaderboard sans compte), écriture admin
create policy "benchmarks_public_read" on public.benchmarks
  for select using (true);
create policy "benchmarks_admin_write" on public.benchmarks
  for all using (public.is_admin()) with check (public.is_admin());

-- submissions : l'utilisateur voit les siennes, l'admin tout.
-- Les écritures passent exclusivement par le serveur (clé service, bypass RLS)
-- pour garantir quota + déduplication.
create policy "submissions_select_own_or_admin" on public.submissions
  for select using ((select auth.uid()) = user_id or public.is_admin());

-- submission_secrets : AUCUNE policy → inaccessible sauf clé service.

-- results : lecture publique sauf entrées masquées (admin voit tout)
create policy "results_public_read" on public.results
  for select using (not is_hidden or public.is_admin());

-- ---------- 7. Seed : les deux benchmarks de lancement ----------
-- Révisions figées le 2026-07-22 (hash git des datasets HF).
insert into public.benchmarks
  (id, name, description, hf_dataset_id, hf_revision, hf_split, version,
   num_utterances, duration_hours, source_url, license)
values
  ('alffa-fon',
   'ALFFA Fongbe',
   'Parole lue en fongbe, corpus ALFFA/pyFongbe (Fréjus Laleye, 2016). Split test : 2 168 énoncés, 4 locuteurs jamais vus à l''entraînement. ⚠️ Public depuis 2016 : risque de contamination pour les modèles fongbe existants.',
   'alaleye/fon',
   '5a899610f2f33560bceefbc66362dc881ad9cd7f',
   'test', 1, 2168, 1.5,
   'https://huggingface.co/datasets/alaleye/fon',
   'CC-BY-4.0'),
  ('fongbe-zenodo',
   'Fongbe Zenodo 2022',
   'Collecte Zenodo 2022 (DOI 10.5281/zenodo.6604637), transcriptions avec diacritiques et tons complets. Split validation : 3 179 énoncés (~5,1 h) — données distinctes du test ALFFA.',
   'Professor/fongbe-speech-zenodo',
   '47dbcd0054659842f53a4cce96b82124bad2d0e3',
   'validation', 1, 3179, 5.11,
   'https://huggingface.co/datasets/Professor/fongbe-speech-zenodo',
   'CC0-1.0');
