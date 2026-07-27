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
import {
  ARCHITECTURE_FAMILIES,
  DECODER_TYPES,
  familyOf,
  formatParams,
  type Benchmark,
  type Result,
} from "@/lib/types";

export const dynamic = "force-dynamic";

type SortKey = "wer" | "notone" | "cer" | "size" | "date";

const SORTABLE: { key: SortKey; label: string; numeric: boolean; hint?: string }[] = [
  { key: "wer", label: "WER", numeric: true },
  {
    key: "notone",
    label: "WER∅tons",
    numeric: true,
    hint: "WER sans marques tonales — compare la justesse phonétique, indépendamment de la convention de tons du corpus",
  },
  { key: "cer", label: "CER", numeric: true },
  { key: "size", label: "Taille", numeric: true },
  { key: "date", label: "Évalué le", numeric: false },
];

function formatPct(value: number) {
  return `${(value * 100).toFixed(2).replace(".", ",")} %`;
}

function rankBadge(rank: number) {
  if (rank === 1) return "🥇";
  if (rank === 2) return "🥈";
  if (rank === 3) return "🥉";
  return rank;
}

/** Conserve les filtres courants en changeant un seul paramètre. */
function buildHref(
  current: Record<string, string | undefined>,
  changes: Record<string, string | undefined>
) {
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries({ ...current, ...changes })) {
    if (v) params.set(k, v);
  }
  const qs = params.toString();
  return qs ? `/?${qs}` : "/";
}

export default async function HomePage(props: PageProps<"/">) {
  const supabase = await createClient();

  const { data: benchmarksData } = await supabase
    .from("benchmarks")
    .select("*")
    .eq("is_active", true)
    .order("id");
  const benchmarks = (benchmarksData ?? []) as Benchmark[];

  const sp = await props.searchParams;
  const asStr = (v: string | string[] | undefined) =>
    typeof v === "string" ? v : undefined;

  const activeBenchmark =
    benchmarks.find((b) => b.id === asStr(sp.benchmark)) ?? benchmarks[0] ?? null;
  const archFilter = asStr(sp.arch);
  const decoderFilter = asStr(sp.decoder);
  const sortKey = (asStr(sp.sort) ?? "wer") as SortKey;
  const desc = asStr(sp.dir) === "desc";

  const currentParams = {
    benchmark: activeBenchmark?.id === benchmarks[0]?.id ? undefined : activeBenchmark?.id,
    arch: archFilter,
    decoder: decoderFilter,
    sort: sortKey === "wer" ? undefined : sortKey,
    dir: desc ? "desc" : undefined,
  };

  let results: Result[] = [];
  if (activeBenchmark) {
    const { data } = await supabase
      .from("results")
      .select("*")
      .eq("benchmark_id", activeBenchmark.id)
      .eq("is_hidden", false);
    results = (data ?? []) as Result[];
  }

  // Comptages croisés : chaque facette compte ce qui resterait en tenant
  // compte de l'AUTRE filtre actif. Sans ça on proposerait des filtres qui
  // mènent à un tableau vide (ex. wav2vec2 + encodeur-décodeur).
  const forArch = decoderFilter
    ? results.filter((r) => r.decoder_type === decoderFilter)
    : results;
  const forDecoder = archFilter
    ? results.filter((r) => familyOf(r.architecture) === archFilter)
    : results;

  const familyCounts = new Map<string, number>();
  for (const r of forArch) {
    const fam = familyOf(r.architecture);
    if (fam) familyCounts.set(fam, (familyCounts.get(fam) ?? 0) + 1);
  }

  const decoderCounts = new Map<string, number>();
  for (const r of forDecoder) {
    if (r.decoder_type)
      decoderCounts.set(r.decoder_type, (decoderCounts.get(r.decoder_type) ?? 0) + 1);
  }

  let rows = results;
  if (archFilter) rows = rows.filter((r) => familyOf(r.architecture) === archFilter);
  if (decoderFilter) rows = rows.filter((r) => r.decoder_type === decoderFilter);

  // Le rang porte sur les modèles actuellement affichés : filtrer, c'est
  // demander « qui est le meilleur parmi ceux-là ». Il reste calculé sur le
  // WER même si l'on trie la colonne par taille ou par date.
  const rankByModel = new Map(
    [...rows].sort((a, b) => a.wer - b.wer).map((r, i) => [r.id, i + 1] as const)
  );

  rows = [...rows].sort((a, b) => {
    let diff: number;
    switch (sortKey) {
      case "notone":
        diff = (a.wer_notone ?? 1) - (b.wer_notone ?? 1);
        break;
      case "cer":
        diff = a.cer - b.cer;
        break;
      case "size":
        diff = (a.model_params ?? 0) - (b.model_params ?? 0);
        break;
      case "date":
        diff = Date.parse(a.created_at) - Date.parse(b.created_at);
        break;
      default:
        diff = a.wer - b.wer;
    }
    return desc ? -diff : diff;
  });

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

      {/* Benchmark */}
      <div className="mb-3 flex flex-wrap gap-2">
        {benchmarks.map((b) => {
          const isActive = b.id === activeBenchmark?.id;
          return (
            <Link
              key={b.id}
              href={buildHref(currentParams, {
                benchmark: b.id === benchmarks[0]?.id ? undefined : b.id,
              })}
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

      {/* Architecture */}
      <div className="mb-4 flex flex-wrap items-center gap-2 text-sm">
        <span className="text-muted-foreground">Architecture :</span>
        <Link
          href={buildHref(currentParams, { arch: undefined })}
          className={cn(
            "rounded-md border px-2.5 py-1 text-xs font-medium transition-colors",
            !archFilter
              ? "border-fon-ochre bg-fon-ochre/10 text-fon-ochre"
              : "border-border text-muted-foreground hover:text-foreground"
          )}
        >
          Toutes ({forArch.length})
        </Link>
        {ARCHITECTURE_FAMILIES.map((f) => {
          const count = familyCounts.get(f.id) ?? 0;
          if (count === 0) return null;
          const isActive = archFilter === f.id;
          return (
            <Link
              key={f.id}
              href={buildHref(currentParams, { arch: f.id })}
              className={cn(
                "rounded-md border px-2.5 py-1 text-xs font-medium transition-colors",
                isActive
                  ? "border-fon-ochre bg-fon-ochre/10 text-fon-ochre"
                  : "border-border text-muted-foreground hover:text-foreground"
              )}
            >
              {f.label} ({count})
            </Link>
          );
        })}
      </div>

      {/* Décodage */}
      {decoderCounts.size > 0 && (
        <div className="mb-4 flex flex-wrap items-center gap-2 text-sm">
          <span className="text-muted-foreground">Décodage :</span>
          <Link
            href={buildHref(currentParams, { decoder: undefined })}
            className={cn(
              "rounded-md border px-2.5 py-1 text-xs font-medium transition-colors",
              !decoderFilter
                ? "border-fon-indigo bg-fon-indigo/10 text-fon-indigo dark:text-foreground"
                : "border-border text-muted-foreground hover:text-foreground"
            )}
          >
            Tous ({forDecoder.length})
          </Link>
          {DECODER_TYPES.map((d) => {
            const count = decoderCounts.get(d.id) ?? 0;
            if (count === 0) return null;
            const isActive = decoderFilter === d.id;
            return (
              <Link
                key={d.id}
                href={buildHref(currentParams, { decoder: d.id })}
                title={d.hint}
                className={cn(
                  "rounded-md border px-2.5 py-1 text-xs font-medium transition-colors",
                  isActive
                    ? "border-fon-indigo bg-fon-indigo/10 text-fon-indigo dark:text-foreground"
                    : "border-border text-muted-foreground hover:text-foreground"
                )}
              >
                {d.label} ({count})
              </Link>
            );
          })}
        </div>
      )}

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
              {SORTABLE.map((col) => {
                const isActive = sortKey === col.key;
                // Un clic sur la colonne active inverse le sens du tri.
                const nextDir = isActive && !desc ? "desc" : undefined;
                return (
                  <TableHead
                    key={col.key}
                    className={cn(col.numeric ? "text-right" : "text-right",
                      col.key === "date" && "hidden sm:table-cell")}
                  >
                    <Link
                      href={buildHref(currentParams, {
                        sort: col.key === "wer" ? undefined : col.key,
                        dir: nextDir,
                      })}
                      title={col.hint}
                      className={cn(
                        "inline-flex items-center gap-1 hover:text-foreground",
                        isActive ? "font-semibold text-foreground" : "text-muted-foreground"
                      )}
                    >
                      {col.label}
                      <span className="text-[10px]">
                        {isActive ? (desc ? "▼" : "▲") : "↕"}
                      </span>
                    </Link>
                  </TableHead>
                );
              })}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.length === 0 ? (
              <TableRow>
                <TableCell
                  colSpan={7}
                  className="py-12 text-center text-muted-foreground"
                >
                  {results.length === 0
                    ? "Aucune évaluation sur ce benchmark pour l'instant."
                    : "Aucun modèle ne correspond à ce filtre."}
                </TableCell>
              </TableRow>
            ) : (
              rows.map((r) => (
                <TableRow key={r.id}>
                  <TableCell className="text-center text-base">
                    {rankBadge(rankByModel.get(r.id) ?? 0)}
                  </TableCell>
                  <TableCell>
                    <Link
                      href={`/model/${r.model_id}`}
                      className="font-medium hover:underline"
                    >
                      {r.model_id}
                    </Link>
                    {r.architecture && (
                      <span className="ml-2 text-xs text-muted-foreground">
                        {r.architecture}
                        {r.decoder_type === "ctc" && " · CTC"}
                        {r.decoder_type === "encoder-decoder" && " · enc-déc"}
                        {r.decoder_type === "transducer" && " · transducer"}
                      </span>
                    )}
                    {r.contamination_flag && (
                      <Badge
                        variant="outline"
                        className="ml-2 border-amber-500 text-amber-600"
                        title="Modèle possiblement entraîné sur ce jeu de test — score non comparable"
                      >
                        ⚠ contamination
                      </Badge>
                    )}
                  </TableCell>
                  <TableCell className="text-right font-semibold tabular-nums">
                    {formatPct(r.wer)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums text-muted-foreground">
                    {r.wer_notone != null ? formatPct(r.wer_notone) : "—"}
                  </TableCell>
                  <TableCell className="text-right tabular-nums text-muted-foreground">
                    {formatPct(r.cer)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums text-muted-foreground">
                    {formatParams(r.model_params)}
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

      <p className="mt-3 text-xs text-muted-foreground">
        Le rang (#) classe par WER les modèles affichés — il se recalcule selon
        les filtres actifs. <strong>WER∅tons</strong> = WER après suppression des
        marques tonales : il isole la justesse phonétique de la fidélité aux tons
        (les corpus n&apos;ont pas tous la même convention). Les scores marqués ⚠
        ne sont pas comparables aux autres.
      </p>

      <p className="mt-4 text-sm text-muted-foreground">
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
