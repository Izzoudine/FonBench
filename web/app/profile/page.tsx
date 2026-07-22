import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Separator } from "@/components/ui/separator";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { SignOutButton } from "@/components/sign-out-button";
import type { Profile } from "@/lib/types";

const statusLabels: Record<
  Profile["status"],
  { label: string; className: string }
> = {
  pending: {
    label: "En attente d'approbation",
    className: "border-amber-500 text-amber-600",
  },
  approved: {
    label: "Approuvé",
    className: "border-green-600 text-green-700 dark:text-green-400",
  },
  suspended: {
    label: "Suspendu",
    className: "border-red-500 text-red-600",
  },
};

const periodLabels: Record<Profile["quota_period"], string> = {
  day: "jour",
  week: "semaine",
  month: "mois",
};

async function rerequestAccess(formData: FormData) {
  "use server";

  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) redirect("/login");

  const motivation = String(formData.get("motivation") ?? "").trim();
  const { error } = await supabase
    .from("profiles")
    .update({
      status: "pending",
      ...(motivation ? { motivation } : {}),
    })
    .eq("id", user.id);

  if (error) redirect("/profile?error=rerequest");
  redirect("/profile?rerequested=1");
}

async function updateProfile(formData: FormData) {
  "use server";

  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) redirect("/login");

  await supabase
    .from("profiles")
    .update({
      full_name: String(formData.get("full_name") ?? "").trim() || null,
      affiliation: String(formData.get("affiliation") ?? "").trim() || null,
      hf_username: String(formData.get("hf_username") ?? "").trim() || null,
      motivation: String(formData.get("motivation") ?? "").trim() || null,
    })
    .eq("id", user.id);

  redirect("/profile?saved=1");
}

export default async function ProfilePage(props: PageProps<"/profile">) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) redirect("/login");

  const { data } = await supabase
    .from("profiles")
    .select("*")
    .eq("id", user.id)
    .single();
  const profile = data as Profile | null;
  if (!profile) redirect("/login");

  const searchParams = await props.searchParams;
  const saved = searchParams.saved === "1";
  const rerequested = searchParams.rerequested === "1";
  const rerequestFailed = searchParams.error === "rerequest";
  const status = statusLabels[profile.status];

  return (
    <main className="mx-auto w-full max-w-2xl flex-1 px-4 py-10">
      <div className="mb-6 flex items-center justify-between">
        <h1 className="text-2xl font-bold tracking-tight">Mon profil</h1>
        <SignOutButton />
      </div>

      <Card className="mb-6">
        <CardHeader>
          <CardTitle className="text-base">Compte</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3 text-sm">
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Email</span>
            <span className="font-medium">{profile.email}</span>
          </div>
          <Separator />
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Statut</span>
            <Badge variant="outline" className={status.className}>
              {status.label}
            </Badge>
          </div>
          <Separator />
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Quota d&apos;évaluations</span>
            <span className="font-medium">
              {profile.quota_limit} / {periodLabels[profile.quota_period]}
            </span>
          </div>
          {profile.role === "admin" && (
            <>
              <Separator />
              <div className="flex items-center justify-between">
                <span className="text-muted-foreground">Rôle</span>
                <Badge className="bg-fon-indigo text-white">Admin</Badge>
              </div>
            </>
          )}
        </CardContent>
      </Card>

      {rerequested && (
        <p className="mb-6 rounded-md bg-green-50 px-3 py-2 text-sm text-green-800 dark:bg-green-950 dark:text-green-300">
          Demande envoyée — ton compte est de nouveau en attente
          d&apos;approbation par l&apos;équipe.
        </p>
      )}

      {profile.status === "suspended" && (
        <Card className="mb-6 border-red-300 dark:border-red-800">
          <CardHeader>
            <CardTitle className="text-base">Redemander l&apos;accès</CardTitle>
            <CardDescription>
              Ton accès a été refusé ou suspendu. Tu peux expliquer ta démarche
              et soumettre une nouvelle demande — elle repartira dans la file
              d&apos;approbation.
            </CardDescription>
          </CardHeader>
          <CardContent>
            {rerequestFailed && (
              <p className="mb-4 rounded-md bg-destructive/10 px-3 py-2 text-sm text-destructive">
                La demande a échoué. Réessaie (et vérifie que la migration
                « allow_rerequest » a bien été exécutée).
              </p>
            )}
            <form action={rerequestAccess} className="flex flex-col gap-4">
              <div className="grid gap-2">
                <Label htmlFor="rerequest_motivation">
                  Motivation (mise à jour conseillée)
                </Label>
                <Textarea
                  id="rerequest_motivation"
                  name="motivation"
                  rows={3}
                  defaultValue={profile.motivation ?? ""}
                  placeholder="Explique pourquoi tu souhaites soumettre des modèles…"
                />
              </div>
              <Button type="submit" className="self-start">
                Redemander l&apos;accès
              </Button>
            </form>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Informations</CardTitle>
          <CardDescription>
            Visibles par l&apos;équipe d&apos;administration.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {saved && (
            <p className="mb-4 rounded-md bg-green-50 px-3 py-2 text-sm text-green-800 dark:bg-green-950 dark:text-green-300">
              Profil enregistré.
            </p>
          )}
          <form action={updateProfile} className="flex flex-col gap-4">
            <div className="grid gap-2">
              <Label htmlFor="full_name">Nom affiché</Label>
              <Input
                id="full_name"
                name="full_name"
                defaultValue={profile.full_name ?? ""}
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="affiliation">Affiliation</Label>
              <Input
                id="affiliation"
                name="affiliation"
                defaultValue={profile.affiliation ?? ""}
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="hf_username">Pseudo Hugging Face</Label>
              <Input
                id="hf_username"
                name="hf_username"
                defaultValue={profile.hf_username ?? ""}
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="motivation">Motivation</Label>
              <Textarea
                id="motivation"
                name="motivation"
                rows={3}
                defaultValue={profile.motivation ?? ""}
              />
            </div>
            <Button type="submit" className="self-start">
              Enregistrer
            </Button>
          </form>
        </CardContent>
      </Card>
    </main>
  );
}
