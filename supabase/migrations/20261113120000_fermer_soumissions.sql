-- ============================================================
-- FonBench — soumissions publiques fermées (13/11/2026)
--
-- Le classement reste visible, mais plus aucune nouvelle demande ne doit
-- pouvoir être déposée, ni par les formulaires des Spaces, ni directement
-- avec la clé publique (POST /rest/v1/public_requests).
--
--  1. accepts_submissions passe à false pour tous les benchmarks. Les
--     formulaires (Space Kimyayd/FonBench, Space statique) n'ont alors plus
--     de jeu de test à proposer. Les benchmarks inactifs sont fermés aussi :
--     sinon on pourrait encore viser leur id à la main.
--
--  2. La règle d'insertion anonyme exige désormais un benchmark actif qui
--     accepte les soumissions. Pour rouvrir plus tard, il suffit de remettre
--     accepts_submissions à true sur le benchmark voulu : pas de nouvelle
--     migration à écrire.
--
-- Les demandes déjà en base et space_claim ne changent pas (aucune n'est en
-- attente au 13/11/2026).
--
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

update public.benchmarks set accepts_submissions = false where accepts_submissions;

drop policy if exists "public_requests_insert_anyone" on public.public_requests;
drop policy if exists "public_requests_insert_open_benchmark" on public.public_requests;
create policy "public_requests_insert_open_benchmark" on public.public_requests
  for insert with check (
    exists (
      select 1 from public.benchmarks b
       where b.id = benchmark_id and b.is_active and b.accepts_submissions
    )
  );

-- Contrôle : doit renvoyer 0 ligne, puis la seule règle d'insertion.
select id from public.benchmarks where accepts_submissions;
select policyname, cmd, with_check from pg_policies
 where schemaname = 'public' and tablename = 'public_requests' and cmd = 'INSERT';
