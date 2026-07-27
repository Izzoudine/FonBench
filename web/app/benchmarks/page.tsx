import { createClient } from "@/lib/supabase/server";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import type { Benchmark } from "@/lib/types";

export const metadata = { title: "Benchmarks — FonBench" };

export default async function BenchmarksPage() {
  const supabase = await createClient();
  const { data } = await supabase
    .from("benchmarks")
    .select("*")
    .eq("is_active", true)
    .order("id");
  const benchmarks = (data ?? []) as Benchmark[];

  return (
    <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-10">
      <h1 className="mb-2 text-3xl font-bold tracking-tight">Benchmarks</h1>
      <p className="mb-8 max-w-2xl text-muted-foreground">
        Les jeux de données d&apos;évaluation, figés par révision pour que les
        scores restent comparables dans le temps.
      </p>
      <div className="grid gap-4 sm:grid-cols-2">
        {benchmarks.map((b) => (
          <Card key={b.id}>
            <CardHeader>
              <CardTitle className="flex items-center justify-between gap-2">
                {b.name}
                <Badge variant="secondary">
                  {b.is_private ? "held-out privé" : b.license}
                </Badge>
              </CardTitle>
              <CardDescription>{b.description}</CardDescription>
            </CardHeader>
            <CardContent className="text-sm text-muted-foreground">
              <dl className="grid grid-cols-2 gap-1">
                <dt>Énoncés</dt>
                <dd className="text-right font-medium text-foreground">
                  {b.num_utterances?.toLocaleString("fr-FR") ?? "—"}
                </dd>
                <dt>Durée</dt>
                <dd className="text-right font-medium text-foreground">
                  {b.duration_hours ? `≈ ${b.duration_hours} h` : "—"}
                </dd>
                <dt>Split</dt>
                <dd className="text-right font-mono text-xs">{b.hf_split}</dd>
                <dt>Révision figée</dt>
                <dd className="text-right font-mono text-xs">
                  {b.hf_revision.slice(0, 8)}
                </dd>
              </dl>
              {b.is_private && (
                <p className="mt-3 text-xs">
                  🔒 Données non publiées. Le classement n&apos;expose que les
                  scores agrégés — jamais l&apos;audio ni les transcriptions.
                </p>
              )}
              {b.source_url && (
                <a
                  href={b.source_url}
                  target="_blank"
                  rel="noreferrer"
                  className="mt-3 inline-block text-fon-ochre underline underline-offset-2"
                >
                  {b.hf_dataset_id} sur Hugging Face ↗
                </a>
              )}
            </CardContent>
          </Card>
        ))}
      </div>
    </main>
  );
}
