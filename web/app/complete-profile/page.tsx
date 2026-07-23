import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";

async function completeProfile(formData: FormData) {
  "use server";

  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) redirect("/login");

  const affiliation = String(formData.get("affiliation") ?? "").trim();
  const hfUsername = String(formData.get("hf_username") ?? "").trim();
  const motivation = String(formData.get("motivation") ?? "").trim();

  // Sauvegarde partielle : ne jamais perdre ce qui a déjà été saisi,
  // même si la motivation (obligatoire) manque encore.
  await supabase
    .from("profiles")
    .update({
      affiliation: affiliation || null,
      hf_username: hfUsername || null,
      ...(motivation ? { motivation } : {}),
    })
    .eq("id", user.id);

  if (!motivation) redirect("/complete-profile?error=motivation");

  redirect("/");
}

export default async function CompleteProfilePage(
  props: PageProps<"/complete-profile">
) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) redirect("/login");

  const { data: profile } = await supabase
    .from("profiles")
    .select("motivation, affiliation, hf_username")
    .eq("id", user.id)
    .single();
  if (profile?.motivation) redirect("/");

  const searchParams = await props.searchParams;
  const missingMotivation = searchParams.error === "motivation";

  return (
    <main className="flex flex-1 items-center justify-center px-4 py-16">
      <Card className="w-full max-w-lg">
        <CardHeader>
          <CardTitle className="text-xl">Présente-toi</CardTitle>
          <CardDescription>
            Ces informations aident l&apos;équipe à approuver ton compte pour la
            soumission de modèles.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form action={completeProfile} className="flex flex-col gap-4">
            <div className="grid gap-2">
              <Label htmlFor="affiliation">Affiliation</Label>
              <Input
                id="affiliation"
                name="affiliation"
                defaultValue={profile?.affiliation ?? ""}
                placeholder="Université, entreprise, indépendant…"
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="hf_username">Pseudo Hugging Face</Label>
              <Input
                id="hf_username"
                name="hf_username"
                defaultValue={profile?.hf_username ?? ""}
                placeholder="ex. Izzoudine"
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="motivation">
                Pourquoi veux-tu soumettre des modèles ? *
              </Label>
              <Textarea
                id="motivation"
                name="motivation"
                required
                rows={4}
                placeholder="Ex. : je travaille sur l'ASR fongbe et je veux comparer mon modèle fine-tuné…"
              />
              {missingMotivation && (
                <p className="text-sm text-destructive">
                  La motivation est requise.
                </p>
              )}
            </div>
            <Button type="submit" className="w-full">
              Envoyer ma demande
            </Button>
          </form>
        </CardContent>
      </Card>
    </main>
  );
}
