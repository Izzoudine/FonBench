-- ============================================================
-- FonBench — correction de l'email admin de bootstrap
-- Admin : izzoudeenkanta@gmail.com (et non maqsoudtawaliou@gmail.com)
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

-- 1. Le trigger de création de profil pointe désormais sur le bon email.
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
    case when new.email = 'izzoudeenkanta@gmail.com' then 'admin' else 'user' end,
    case when new.email = 'izzoudeenkanta@gmail.com' then 'approved' else 'pending' end
  );
  return new;
end;
$$;

-- 2. Si le compte Google existe déjà (créé avant cette correction),
--    on le promeut immédiatement.
update public.profiles
set role = 'admin', status = 'approved'
where email = 'izzoudeenkanta@gmail.com';

-- 3. Par sécurité : retirer les droits admin de l'ancien email s'il existait.
update public.profiles
set role = 'user'
where email = 'maqsoudtawaliou@gmail.com';
