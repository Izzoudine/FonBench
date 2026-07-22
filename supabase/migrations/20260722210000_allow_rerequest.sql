-- ============================================================
-- FonBench — un utilisateur refusé/suspendu peut redemander l'accès
-- Le trigger de protection autorise UNE seule transition faite par
-- l'utilisateur lui-même : suspended → pending. Tout le reste
-- (rôle, quotas, auto-approbation) reste verrouillé.
-- À exécuter dans : Supabase Dashboard → SQL Editor → Run
-- ============================================================

create or replace function public.protect_profile_fields()
returns trigger
language plpgsql
security definer set search_path = ''
as $$
begin
  if not public.is_admin() then
    -- Exception : redemander l'accès après un refus
    if not ((select auth.uid()) = old.id
            and old.status = 'suspended'
            and new.status = 'pending') then
      new.status := old.status;
    end if;
    new.role := old.role;
    new.quota_limit := old.quota_limit;
    new.quota_period := old.quota_period;
  end if;
  new.updated_at := now();
  return new;
end;
$$;
