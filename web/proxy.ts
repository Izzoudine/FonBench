import { createServerClient } from "@supabase/ssr";
import { NextResponse, type NextRequest } from "next/server";

// Convention Next 16 : proxy.ts remplace middleware.ts.
// Rafraîchit la session Supabase et protège les pages connectées.
export async function proxy(request: NextRequest) {
  let supabaseResponse = NextResponse.next({ request });

  const supabase = createServerClient(
    process.env.NEXT_PUBLIC_SUPABASE_URL!,
    process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY!,
    {
      cookies: {
        getAll() {
          return request.cookies.getAll();
        },
        setAll(cookiesToSet) {
          cookiesToSet.forEach(({ name, value }) =>
            request.cookies.set(name, value)
          );
          supabaseResponse = NextResponse.next({ request });
          cookiesToSet.forEach(({ name, value, options }) =>
            supabaseResponse.cookies.set(name, value, options)
          );
        },
      },
    }
  );

  // Ne rien insérer entre createServerClient et getUser (risque de déconnexions aléatoires).
  const {
    data: { user },
  } = await supabase.auth.getUser();

  const path = request.nextUrl.pathname;
  // /submit n'est plus ici : tant que le formulaire est fermé, la page renvoie vers
  // le Space et doit rester lisible sans compte. Quand il est ouvert, la page
  // exige elle-même la connexion (redirect vers /login dans SubmitPage et dans
  // l'action serveur), donc la protection ne dépend pas de cette liste.
  const needsAuth = ["/submissions", "/admin", "/complete-profile", "/profile"].some(
    (p) => path === p || path.startsWith(`${p}/`)
  );

  if (!user && needsAuth) {
    const url = request.nextUrl.clone();
    url.pathname = "/login";
    return NextResponse.redirect(url);
  }

  return supabaseResponse;
}

export const config = {
  matcher: [
    "/((?!_next/static|_next/image|favicon.ico|.*\\.(?:svg|png|jpg|jpeg|gif|webp|ico)$).*)",
  ],
};
