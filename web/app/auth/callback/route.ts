import { NextResponse } from "next/server";
import { createClient } from "@/lib/supabase/server";

// Retour OAuth (Google/GitHub) : échange le code contre une session,
// puis oriente vers le formulaire de profil si c'est une première connexion.
export async function GET(request: Request) {
  const { searchParams, origin } = new URL(request.url);
  const code = searchParams.get("code");
  const next = searchParams.get("next") ?? "/";

  if (code) {
    const supabase = await createClient();
    const { error } = await supabase.auth.exchangeCodeForSession(code);

    if (!error) {
      const {
        data: { user },
      } = await supabase.auth.getUser();

      if (user) {
        const { data: profile } = await supabase
          .from("profiles")
          .select("motivation, role")
          .eq("id", user.id)
          .single();

        // Profil pas encore rempli (et pas admin) → formulaire de présentation
        if (profile && profile.role !== "admin" && !profile.motivation) {
          return NextResponse.redirect(`${origin}/complete-profile`);
        }
      }
      return NextResponse.redirect(`${origin}${next}`);
    }
  }

  return NextResponse.redirect(`${origin}/login?error=auth`);
}
