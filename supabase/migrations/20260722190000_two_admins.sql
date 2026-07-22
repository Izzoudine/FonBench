-- ============================================================
-- FonBench — les DEUX comptes du propriétaire sont admin :
--   · izzoudeenkanta@gmail.com   (Google)
--   · izzoudine.kanta@epitech.eu (GitHub)
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- (remplace la migration 20260722180000 si elle n'a pas encore été jouée)
-- ============================================================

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
    case when new.email in ('izzoudeenkanta@gmail.com', 'izzoudine.kanta@epitech.eu')
         then 'admin' else 'user' end,
    case when new.email in ('izzoudeenkanta@gmail.com', 'izzoudine.kanta@epitech.eu')
         then 'approved' else 'pending' end
  );
  return new;
end;
$$;

-- Promotion immédiate des comptes déjà existants
update public.profiles
set role = 'admin', status = 'approved'
where email in ('izzoudeenkanta@gmail.com', 'izzoudine.kanta@epitech.eu');

-- Nettoyage : l'email de bootstrap initial (erroné) perd tout rôle admin
update public.profiles
set role = 'user'
where email = 'maqsoudtawaliou@gmail.com';
