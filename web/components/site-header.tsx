import Link from "next/link";
import { createClient } from "@/lib/supabase/server";
import { Button } from "@/components/ui/button";
import { UserMenu } from "@/components/user-menu";
import type { Profile } from "@/lib/types";

const navLinkClass = "text-white/85 hover:bg-white/10 hover:text-white";

export async function SiteHeader() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  let profile: Pick<
    Profile,
    "full_name" | "role" | "status" | "motivation"
  > | null = null;
  if (user) {
    const { data } = await supabase
      .from("profiles")
      .select("full_name, role, status, motivation")
      .eq("id", user.id)
      .single();
    profile = data;
  }

  // La bannière d'attente n'apparaît qu'une fois le formulaire de
  // présentation rempli — pas pendant la première connexion.
  const profileComplete = Boolean(profile?.motivation);

  return (
    <header>
      <div className="bg-fon-indigo text-white">
        <div className="mx-auto flex h-14 max-w-5xl items-center justify-between px-4">
          <Link href="/" className="flex items-baseline gap-2">
            <span className="text-lg font-bold tracking-tight">
              Fon<span className="text-amber-400">Bench</span>
            </span>
            <span className="hidden text-xs text-white/60 sm:inline">
              Fon ASR Leaderboard
            </span>
          </Link>
          <nav className="flex items-center gap-1 sm:gap-2">
            <Button
              variant="ghost"
              size="sm"
              className={navLinkClass}
              nativeButton={false}
              render={<Link href="/" />}
            >
              Leaderboard
            </Button>
            <Button
              variant="ghost"
              size="sm"
              className={navLinkClass}
              nativeButton={false}
              render={<Link href="/benchmarks" />}
            >
              Benchmarks
            </Button>
            <Button
              variant="ghost"
              size="sm"
              className={navLinkClass}
              nativeButton={false}
              render={<Link href="/about" />}
            >
              À propos
            </Button>
            {user ? (
              <UserMenu
                email={user.email ?? ""}
                name={profile?.full_name ?? null}
                isAdmin={profile?.role === "admin"}
              />
            ) : (
              <Button
                size="sm"
                className="ml-1 bg-amber-600 text-white hover:bg-amber-500"
                nativeButton={false}
              render={<Link href="/login" />}
              >
                Se connecter
              </Button>
            )}
          </nav>
        </div>
      </div>
      {/* Liseré géométrique inspiré des appliqués d'Abomey */}
      <div className="motif-border" aria-hidden />
      {profile?.status === "pending" && profileComplete && (
        <div className="border-b border-amber-300 bg-amber-50 px-4 py-2 text-center text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-200">
          Ton compte est en attente d&apos;approbation — tu peux explorer le
          leaderboard, la soumission sera débloquée après validation.{" "}
          <Link href="/profile" className="font-medium underline underline-offset-2">
            Voir mon profil
          </Link>
        </div>
      )}
      {profile?.status === "suspended" && (
        <div className="border-b border-red-300 bg-red-50 px-4 py-2 text-center text-sm text-red-900 dark:border-red-800 dark:bg-red-950 dark:text-red-200">
          Ton accès a été refusé ou suspendu.{" "}
          <Link href="/profile" className="font-medium underline underline-offset-2">
            Redemander l&apos;accès
          </Link>
        </div>
      )}
    </header>
  );
}
