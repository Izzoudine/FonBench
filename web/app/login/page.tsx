import Link from "next/link";
import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import { LoginButtons } from "@/components/login-buttons";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";

export default async function LoginPage(props: PageProps<"/login">) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (user) redirect("/");

  const searchParams = await props.searchParams;
  const hasError = searchParams.error === "auth";

  return (
    <main className="flex flex-1 items-center justify-center px-4 py-16">
      <Card className="w-full max-w-sm">
        <CardHeader className="text-center">
          <CardTitle className="text-xl">Connexion à FonBench</CardTitle>
          <CardDescription>
            Un compte sert uniquement à soumettre des modèles. Le leaderboard
            reste public. Après inscription, un admin approuve ton accès.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          {hasError && (
            <p className="rounded-md bg-destructive/10 px-3 py-2 text-sm text-destructive">
              La connexion a échoué. Réessaie.
            </p>
          )}
          <LoginButtons />
          <p className="text-center text-xs text-muted-foreground">
            <Link href="/" className="underline underline-offset-2">
              ← Retour au leaderboard
            </Link>
          </p>
        </CardContent>
      </Card>
    </main>
  );
}
