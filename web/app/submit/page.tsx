import Link from "next/link";
import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import { createAdminClient } from "@/lib/supabase/admin";
import { resolveModel } from "@/lib/hf";
import { triggerEvaluation } from "@/lib/trigger-eval";
import { Button } from "@/components/ui/button";
import { SubmitForm } from "@/components/submit-form";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import type { Benchmark, Profile } from "@/lib/types";

// Le formulaire de ce site envoyait les demandes à un serveur d'évaluation (le L4)
// qui n'est plus disponible : sa dernière évaluation date du 13 août. Une demande
// serait acceptée puis resterait en file sans jamais être évaluée. Les soumissions
// se font sur le Space Hugging Face, qui évalue. Repasser à `true` seulement si
// un évaluateur est de nouveau branché sur la table `submissions`.
const SOUMISSIONS_OUVERTES = false;
const URL_SPACE = "https://huggingface.co/spaces/Kimyayd/FonBench";

const QUOTA_WINDOW_MS: Record<Profile["quota_period"], number> = {
  day: 24 * 3600 * 1000,
  week: 7 * 24 * 3600 * 1000,
  month: 30 * 24 * 3600 * 1000,
};

const PERIOD_LABEL: Record<Profile["quota_period"], string> = {
  day: "24 h glissantes",
  week: "7 jours glissants",
  month: "30 jours glissants",
};

const ERROR_MESSAGES: Record<string, string> = {
  "invalid-id":
    "Identifiant invalide. Format attendu : organisation/nom-du-modele (comme sur Hugging Face).",
  benchmark: "Benchmark inconnu ou inactif.",
  "not-found":
    "Modèle introuvable sur Hugging Face. S'il est privé, fournis un token de lecture.",
  "not-asr":
    "Ce dépôt n'est pas taggé automatic-speech-recognition sur le Hub. Ajoute le tag dans le README du modèle.",
  "too-big": "Modèle trop grand (limite : 8 milliards de paramètres).",
  "hf-error": "L'API Hugging Face n'a pas répondu. Réessaie dans un instant.",
  "dup-pending":
    "Cette révision du modèle est déjà en file d'attente sur ce benchmark.",
  quota: "Quota d'évaluations atteint. Réessaie plus tard.",
  server: "Erreur interne. Réessaie, et préviens l'équipe si ça persiste.",
};

async function countRecentSubmissions(
  userId: string,
  period: Profile["quota_period"]
) {
  const admin = createAdminClient();
  const since = new Date(Date.now() - QUOTA_WINDOW_MS[period]).toISOString();
  const { count } = await admin
    .from("submissions")
    .select("id", { count: "exact", head: true })
    .eq("user_id", userId)
    .gte("created_at", since)
    .neq("status", "canceled");
  return count ?? 0;
}

async function submitModel(formData: FormData) {
  "use server";
  if (!SOUMISSIONS_OUVERTES) redirect("/submit");

  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) redirect("/login");

  const { data: profileData } = await supabase
    .from("profiles")
    .select("*")
    .eq("id", user.id)
    .single();
  const profile = profileData as Profile | null;
  if (!profile || profile.status !== "approved") redirect("/submit");

  const modelId = String(formData.get("model_id") ?? "").trim();
  const benchmarkId = String(formData.get("benchmark_id") ?? "");
  const hfToken = String(formData.get("hf_token") ?? "").trim();

  if (!/^[\w.-]+\/[\w.-]+$/.test(modelId)) redirect("/submit?error=invalid-id");

  const admin = createAdminClient();

  // Appels indépendants en parallèle — le clic doit rester rapide.
  const [{ data: benchmarkData }, model, used] = await Promise.all([
    admin
      .from("benchmarks")
      .select("*")
      .eq("id", benchmarkId)
      .eq("is_active", true)
      .eq("accepts_submissions", true)   // benchmarks JML v2.1 : résultats importés, pas de soumission
      .single(),
    resolveModel(modelId, hfToken || undefined),
    countRecentSubmissions(user.id, profile.quota_period),
  ]);
  const benchmark = benchmarkData as Benchmark | null;
  if (!benchmark) redirect("/submit?error=benchmark");
  if (!model.ok) redirect(`/submit?error=${model.error}`);

  // Déduplication globale : une seule éval par (modèle, révision, benchmark, version)
  const { data: existing } = await admin
    .from("submissions")
    .select("id, status")
    .eq("model_id", modelId)
    .eq("model_revision", model.sha)
    .eq("benchmark_id", benchmark.id)
    .eq("benchmark_version", benchmark.version)
    .in("status", ["queued", "running", "done"])
    .maybeSingle();
  if (existing?.status === "done") redirect(`/model/${modelId}`);
  if (existing) redirect("/submit?error=dup-pending");

  // Quota (fenêtre glissante)
  if (used >= profile.quota_limit) redirect("/submit?error=quota");

  const { data: sub, error } = await admin
    .from("submissions")
    .insert({
      user_id: user.id,
      model_id: modelId,
      model_revision: model.sha,
      model_params: model.params,
      benchmark_id: benchmark.id,
      benchmark_version: benchmark.version,
      is_private_model: model.isPrivate,
    })
    .select("id")
    .single();

  if (error || !sub) {
    // 23505 = index unique violé : soumission concurrente identique
    if (error?.code === "23505") redirect("/submit?error=dup-pending");
    redirect("/submit?error=server");
  }

  // Token pour modèle privé : table à part, lisible uniquement par le worker,
  // supprimé après l'évaluation.
  if (hfToken) {
    await admin
      .from("submission_secrets")
      .insert({ submission_id: sub.id, hf_token: hfToken });
  }

  // Réveille le pipeline tout de suite (sinon : attente du cron)
  await triggerEvaluation();

  redirect("/submissions?submitted=1");
}

export default async function SubmitPage(props: PageProps<"/submit">) {
  if (!SOUMISSIONS_OUVERTES) {
    return (
      <main className="mx-auto w-full max-w-2xl flex-1 px-4 py-10">
        <Card>
          <CardHeader>
            <CardTitle>Soumettre un modèle</CardTitle>
            <CardDescription>
              Les soumissions se font sur le Space Hugging Face de FonBench.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4 text-sm">
            <p>
              L&apos;évaluation automatique tourne sur le Space{" "}
              <a
                href={URL_SPACE}
                target="_blank"
                rel="noopener noreferrer"
                className="font-medium underline underline-offset-2"
              >
                Kimyayd/FonBench
              </a>
              , sans compte. Elle accepte les modèles publics au format
              transformers (CTC : wav2vec2, wav2vec2-BERT, HuBERT, MMS) sur le
              benchmark JML Fon v2.1. Les modèles Whisper ne sont pas encore pris
              en charge.
            </p>
            <p className="text-muted-foreground">
              Le formulaire de ce site est suspendu : le serveur d&apos;évaluation
              auquel il envoyait les demandes n&apos;est plus disponible.
            </p>
            <a
              href={URL_SPACE}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex h-9 items-center rounded-md bg-primary px-4 text-sm font-medium text-primary-foreground hover:bg-primary/90"
            >
              Ouvrir le Space et soumettre
            </a>
          </CardContent>
        </Card>
      </main>
    );
  }

  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) redirect("/login");

  const { data: profileData } = await supabase
    .from("profiles")
    .select("*")
    .eq("id", user.id)
    .single();
  const profile = profileData as Profile | null;
  if (!profile) redirect("/login");

  if (profile.status !== "approved") {
    return (
      <main className="flex flex-1 items-center justify-center px-4 py-16">
        <Card className="w-full max-w-md text-center">
          <CardHeader>
            <CardTitle>Compte non approuvé</CardTitle>
            <CardDescription>
              {profile.status === "pending"
                ? "Ton compte est en attente de validation par l'équipe. Tu pourras soumettre dès qu'il sera approuvé."
                : "Ton accès a été refusé ou suspendu — tu peux le redemander depuis ton profil."}
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Button variant="outline" nativeButton={false} render={<Link href="/" />}>
              ← Retour au leaderboard
            </Button>
          </CardContent>
        </Card>
      </main>
    );
  }

  const [{ data: benchmarksData }, used, searchParams] = await Promise.all([
    supabase.from("benchmarks").select("*").eq("is_active", true).eq("accepts_submissions", true).order("id"),
    countRecentSubmissions(user.id, profile.quota_period),
    props.searchParams,
  ]);
  const benchmarks = (benchmarksData ?? []) as Benchmark[];
  const remaining = Math.max(0, profile.quota_limit - used);
  const errorMsg =
    typeof searchParams.error === "string"
      ? ERROR_MESSAGES[searchParams.error]
      : null;

  return (
    <main className="mx-auto w-full max-w-2xl flex-1 px-4 py-10">
      <h1 className="mb-2 text-2xl font-bold tracking-tight">
        Soumettre un modèle
      </h1>
      <p className="mb-6 text-sm text-muted-foreground">
        Quota restant :{" "}
        <span className="font-semibold text-foreground">
          {remaining} / {profile.quota_limit}
        </span>{" "}
        ({PERIOD_LABEL[profile.quota_period]}). Une évaluation déjà réalisée par
        quelqu&apos;un d&apos;autre ne consomme pas ton quota — le score existant
        te sera montré directement.
      </p>
      {benchmarks.length === 0 && (
        <p className="mb-6 rounded-md border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900">
          Les soumissions sont fermées : les benchmarks actifs sont évalués par
          l&apos;équipe JML avec son propre protocole.
        </p>
      )}

      <Card>
        <CardContent className="pt-6">
          <SubmitForm
            benchmarks={benchmarks}
            remaining={remaining}
            action={submitModel}
            serverError={errorMsg}
          />
        </CardContent>
      </Card>
    </main>
  );
}
