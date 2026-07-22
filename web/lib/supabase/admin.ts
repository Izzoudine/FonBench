import "server-only";
import { createClient as createSupabaseClient } from "@supabase/supabase-js";

// Client à clé secrète : bypasse la RLS. Réservé aux routes serveur
// (soumission, admin). Ne jamais importer côté client.
export function createAdminClient() {
  return createSupabaseClient(
    process.env.NEXT_PUBLIC_SUPABASE_URL!,
    process.env.SUPABASE_SECRET_KEY!,
    { auth: { persistSession: false, autoRefreshToken: false } }
  );
}
