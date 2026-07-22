import Link from "next/link";
import { createClient } from "@/lib/supabase/server";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import type { Benchmark, Result } from "@/lib/types";

export const dynamic = "force-dynamic";

function formatPct(value: number) {
  return `${(value * 100).toFixed(2).replace(".", ",")} %`;
}

function rankBadge(rank: number) {
  if (rank === 1) return "🥇";
  if (rank === 2) return "🥈";
  if (rank === 3) return "🥉";
  return rank;
}

export default async function HomePage(props: PageProps<"/">) {
  const supabase = await createClient();

  const { data: benchmarksData } = await supabase
    .from("benchmarks")
    .select("*")
    .eq("is_active", true)
    .order("id");
  const benchmarks = (benchmarksData ?? []) as Benchmark[];

  const searchParams = await props.searchParams;
  const requested =
    typeof searchParams.benchmark === "string" ? searchParams.benchmark : null;
  const activeBenchmark =
    benchmarks.find((b) => b.id === requested) ?? benchmarks[0] ?? null;

  let results: Result[] = [];
  if (activeBenchmark) {
    const { data } = await supabase
      .from("results")
      .select("*")
      .eq("benchmark_id", activeBenchmark.id)
      .eq("is_hidden", false)
      .order("wer", { ascending: true });
    results = (data ?? []) as Result[];
  }

  return (
    <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-10">
      <div className="mb-8">
        <h1 className="text-3xl font-bold tracking-tight">
          Reconnaissance vocale pour le fongbe
        </h1>
        <p className="mt-2 max-w-2xl text-muted-foreground">
          Classement ouvert des modèles ASR évalués sur des benchmarks publics
          en fongbe. Soumets ton modèle Hugging Face, obtiens ses WER/CER.
        </p>
      </div>

      {/* Sélecteur de benchmark */}
      <div className="mb-4 flex flex-wrap gap-2">
        {benchmarks.map((b) => {
          const isActive = b.id === activeBenchmark?.id;
          return (
            <Link
              key={b.id}
              href={b.id === benchmarks[0]?.id ? "/" : `/?benchmark=${b.id}`}
              className={cn(
                "rounded-full border px-4 py-1.5 text-sm font-medium transition-colors",
                isActive
                  ? "border-fon-indigo bg-fon-indigo text-white"
                  : "border-border bg-card text-muted-foreground hover:border-fon-indigo/40 hover:text-foreground"
              )}
            >
              {b.name}
            </Link>
          );
        })}
      </div>

      {activeBenchmark && (
        <p className="mb-4 text-sm text-muted-foreground">
          {activeBenchmark.num_utterances?.toLocaleString("fr-FR")} énoncés ·{" "}
          {activeBenchmark.duration_hours} h · split{" "}
          <code className="font-mono text-xs">{activeBenchmark.hf_split}</code>{" "}
          ·{" "}
          <Link
            href="/benchmarks"
            className="underline underline-offset-2 hover:text-foreground"
          >
            détails du benchmark
          </Link>
        </p>
      )}

      <div className="overflow-x-auto rounded-lg border">
        <Table>
          <TableHeader>
            <TableRow className="bg-muted/50">
              <TableHead className="w-14 text-center">#</TableHead>
              <TableHead>Modèle</TableHead>
              <TableHead className="text-right">WER ↓</TableHead>
              <TableHead className="text-right">CER</TableHead>
              <TableHead className="hidden text-right sm:table-cell">
                Évalué le
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {results.length === 0 ? (
              <TableRow>
                <TableCell
                  colSpan={5}
                  className="py-12 text-center text-muted-foreground"
                >
                  Aucune évaluation sur ce benchmark pour l&apos;instant. Les
                  premiers scores arrivent bientôt.
                </TableCell>
              </TableRow>
            ) : (
              results.map((r, i) => (
                <TableRow key={r.id}>
                  <TableCell className="text-center text-base">
                    {rankBadge(i + 1)}
                  </TableCell>
                  <TableCell>
                    <Link
                      href={`/model/${r.model_id}`}
                      className="font-medium hover:underline"
                    >
                      {r.model_id}
                    </Link>
                    {r.contamination_flag && (
                      <Badge
                        variant="outline"
                        className="ml-2 border-amber-500 text-amber-600"
                        title="Modèle possiblement entraîné sur ce jeu de test"
                      >
                        ⚠ contamination
                      </Badge>
                    )}
                  </TableCell>
                  <TableCell className="text-right font-semibold tabular-nums">
                    {formatPct(r.wer)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums text-muted-foreground">
                    {formatPct(r.cer)}
                  </TableCell>
                  <TableCell className="hidden text-right text-sm text-muted-foreground sm:table-cell">
                    {new Date(r.created_at).toLocaleDateString("fr-FR")}
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </div>

      <p className="mt-6 text-sm text-muted-foreground">
        Ton modèle n&apos;est pas là ?{" "}
        <Link
          href="/submit"
          className="font-medium text-fon-ochre underline underline-offset-2"
        >
          Soumets-le à l&apos;évaluation
        </Link>
        .
      </p>
    </main>
  );
}
