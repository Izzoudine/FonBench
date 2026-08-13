-- ============================================================
-- FonBench — soumissions depuis le Space Hugging Face public
--
-- Le Space est anonyme : il ne peut pas écrire dans `submissions`
-- (réservée au serveur, qui applique quota et déduplication). On passe
-- par une table tampon où tout le monde peut DÉPOSER une demande, que
-- personne ne peut LIRE, et qu'un admin valide avant mise en file.
--
-- Cette asymétrie est volontaire : elle empêche à la fois le spam
-- d'atteindre le GPU et un tiers de cartographier les soumissions.
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

create table if not exists public.public_requests (
  id uuid primary key default gen_random_uuid(),
  model_id text not null,
  hf_username text,                       -- auteur déclaré (Space HF)
  contact text,                           -- facultatif, pour le prévenir
  note text,                              -- description libre du modèle
  status text not null default 'pending'
    check (status in ('pending', 'accepted', 'rejected')),
  reviewed_at timestamptz,
  created_at timestamptz not null default now()
);

create index if not exists public_requests_pending_idx
  on public.public_requests (created_at desc)
  where status = 'pending';

alter table public.public_requests enable row level security;

-- Dépôt ouvert à tous (le Space est anonyme)…
create policy "public_requests_insert_anyone" on public.public_requests
  for insert with check (true);

-- …mais lecture et modification réservées aux admins.
create policy "public_requests_admin_read" on public.public_requests
  for select using (public.is_admin());
create policy "public_requests_admin_update" on public.public_requests
  for update using (public.is_admin()) with check (public.is_admin());

-- L'ancien benchmark JML partageait 83 % de ses énoncés avec le train du
-- split v1.0 : on le retire du classement public au profit de jml-test-v1.
update public.benchmarks set is_active = false where id = 'jml-fon';
