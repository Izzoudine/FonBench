import Link from "next/link";
import { notFound } from "next/navigation";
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
import type { Benchmark, Result } from "@/lib/types";

export const dynamic = "force-dynamic";

function formatPct(value: number) {
  return `${(value * 100).toFixed(2).replace(".", ",")} %`;
}

export default async function ModelPage(props: PageProps<"/model/[...slug]">) {
  const params = await props.params;
  const modelId = params.slug.map(decodeURIComponent).join("/");

  const supabase = await createClient();
  const [{ data: resultsData }, { data: benchmarksData }] = await Promise.all([
    supabase
      .from("results")
      .select("*")
      .eq("model_id", modelId)
      .eq("is_hidden", false)
      .order("created_at", { ascending: false }),
    supabase.from("benchmarks").select("*"),
  ]);

  const results = (resultsData ?? []) as Result[];
  if (results.length === 0) notFound();

  const benchmarks = new Map(
    ((benchmarksData ?? []) as Benchmark[]).map((b) => [b.id, b])
  );

  return (
    <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-10">
      <p className="mb-2 text-sm">
        <Link
          href="/"
          className="text-muted-foreground underline underline-offset-2 hover:text-foreground"
        >
          ← Leaderboard
        </Link>
      </p>
      <div className="mb-8 flex flex-wrap items-center gap-3">
        <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">
          {modelId}
        </h1>
        <a
          href={`https://huggingface.co/${modelId}`}
          target="_blank"
          rel="noreferrer"
          className="text-sm text-fon-ochre underline underline-offset-2"
        >
          Voir sur Hugging Face ↗
        </a>
      </div>

      <div className="overflow-x-auto rounded-lg border">
        <Table>
          <TableHeader>
            <TableRow className="bg-muted/50">
              <TableHead>Benchmark</TableHead>
              <TableHead className="text-right">WER</TableHead>
              <TableHead className="text-right">CER</TableHead>
              <TableHead className="hidden sm:table-cell">Révision du modèle</TableHead>
              <TableHead className="hidden text-right sm:table-cell">
                Évalué le
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {results.map((r) => (
              <TableRow key={r.id}>
                <TableCell>
                  <span className="font-medium">
                    {benchmarks.get(r.benchmark_id)?.name ?? r.benchmark_id}
                  </span>
                  <span className="ml-2 text-xs text-muted-foreground">
                    v{r.benchmark_version}
                  </span>
                  {r.contamination_flag && (
                    <Badge
                      variant="outline"
                      className="ml-2 border-amber-500 text-amber-600"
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
                <TableCell className="hidden font-mono text-xs sm:table-cell">
                  {r.model_revision.slice(0, 8)}
                </TableCell>
                <TableCell className="hidden text-right text-sm text-muted-foreground sm:table-cell">
                  {new Date(r.created_at).toLocaleDateString("fr-FR")}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>

      <p className="mt-4 text-xs text-muted-foreground">
        La révision identifie l&apos;état exact du modèle au moment de
        l&apos;évaluation — un modèle mis à jour sur le Hub peut être resoumis.
      </p>
    </main>
  );
}
