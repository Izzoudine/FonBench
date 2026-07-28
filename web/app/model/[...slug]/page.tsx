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

function formatPct(value: number | null) {
  if (value == null) return "—";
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
              <TableHead className="text-right" title="WER_seg + 2·WER_ton (corpus annoté en tons)">
                T-WER
              </TableHead>
              <TableHead className="text-right" title="WER sans tons — justesse phonétique">
                WER_seg
              </TableHead>
              <TableHead className="text-right" title="Taux d'erreur sur les seules marques tonales">
                WER_ton
              </TableHead>
              <TableHead className="text-right">WER</TableHead>
              <TableHead className="text-right">CER</TableHead>
              <TableHead className="text-right" title="Match Error Rate — borné [0,1]">
                MER
              </TableHead>
              <TableHead className="text-right" title="Word Information Lost">
                WIL
              </TableHead>
              <TableHead className="text-right" title="Durée audio / temps — plus haut = plus rapide">
                RTFx
              </TableHead>
              <TableHead className="text-right" title="Pic mémoire GPU à l'inférence">
                VRAM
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
                  {formatPct(r.twer)}
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  {formatPct(r.wer_notone)}
                </TableCell>
                <TableCell className="text-right tabular-nums text-muted-foreground">
                  {formatPct(r.wer_ton)}
                </TableCell>
                <TableCell className="text-right tabular-nums text-muted-foreground">
                  {formatPct(r.wer)}
                </TableCell>
                <TableCell className="text-right tabular-nums text-muted-foreground">
                  {formatPct(r.cer)}
                </TableCell>
                <TableCell className="text-right tabular-nums text-muted-foreground">
                  {formatPct(r.mer)}
                </TableCell>
                <TableCell className="text-right tabular-nums text-muted-foreground">
                  {formatPct(r.wil)}
                </TableCell>
                <TableCell className="text-right tabular-nums text-muted-foreground">
                  {r.rtfx != null ? `${r.rtfx.toLocaleString("fr-FR")}×` : "—"}
                </TableCell>
                <TableCell className="text-right tabular-nums text-muted-foreground">
                  {r.peak_vram_mb != null
                    ? `${(r.peak_vram_mb / 1000).toFixed(1)} Go`
                    : "—"}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>

      <p className="mt-4 max-w-3xl text-xs text-muted-foreground">
        <strong>T-WER</strong> = WER_seg + 2·WER_ton, métrique phare (uniquement
        sur les corpus qui annotent les tons ; « — » sinon).{" "}
        <strong>WER_seg</strong> mesure la justesse phonétique (tons retirés),{" "}
        <strong>WER_ton</strong> l&apos;erreur sur les seules marques tonales.
        RTFx et VRAM dépendent du GPU d&apos;évaluation
        {results[0]?.gpu_name ? ` (${results[0].gpu_name})` : ""}. La révision
        fige l&apos;état exact du modèle évalué.
      </p>
    </main>
  );
}
