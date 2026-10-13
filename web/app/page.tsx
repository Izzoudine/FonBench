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

type SortKey = "score" | "wer" | "cer" | "cer_seg" | "rtfx" | "size";

function formatPct(value: number | null) {
  if (value == null) return "—";
  return `${(value * 100).toFixed(2).replace(".", ",")} %`;
}

// Métrique de classement : T-WER là où les tons sont annotés (JML),
// sinon WER_seg (segmental, non biaisé), sinon WER brut en dernier recours.
// Un benchmark peut imposer sa métrique (benchmarks.ranking_metric = 'wer' : WER AVEC tons, protocole JML v2.1).
function scoreOf(r: Result, rankByWer = false): number {
  if (rankByWer) return r.wer;
  return r.twer ?? r.wer_notone ?? r.wer;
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
  const sortKey = (asStr(sp.sort) ?? "score") as SortKey;
  const desc = asStr(sp.dir) === "desc";

  const currentParams = {
    benchmark: activeBenchmark?.id === benchmarks[0]?.id ? undefined : activeBenchmark?.id,
    arch: archFilter,
    decoder: decoderFilter,
    sort: sortKey === "score" ? undefined : sortKey,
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

  // Ce benchmark annote-t-il les tons ? (au moins un T-WER présent)
  const toneAnnotated = results.some((r) => r.twer != null);
  const rankByWer = activeBenchmark?.ranking_metric === "wer";
  const scoreLabel = rankByWer ? "WER" : toneAnnotated ? "T-WER" : "WER_seg";

  const SORTABLE: {
    key: SortKey;
    label: string;
    hint?: string;
    hiddenSm?: boolean;
  }[] = [
    {
      key: "score",
      label: scoreLabel,
      hint: rankByWer
        ? "WER avec tons (protocole JML v2.1) : une erreur de ton compte comme une erreur de mot"
        : toneAnnotated
        ? "T-WER = WER_seg + 2·WER_ton — métrique phare : double pénalité sur les erreurs tonales (corpus annoté en tons)"
        : "WER_seg = WER après suppression des tons — justesse phonétique, comparable même sans annotation tonale",
    },
    { key: "wer", label: rankByWer ? "WER sans tons" : "WER" },
    { key: "cer", label: rankByWer ? "CER" : "CER" },
    ...(rankByWer
      ? [{ key: "cer_seg" as SortKey, label: "CER sans tons" }]
      : [{ key: "rtfx" as SortKey, label: "RTFx", hint: "Durée audio / temps de traitement — plus haut = plus rapide (dépend du GPU)" }]),
    { key: "size", label: "Taille", hiddenSm: true },
  ];

  // Le rang porte sur les modèles affichés, classés par la métrique phare.
  const rankByModel = new Map(
    [...rows].sort((a, b) => scoreOf(a, rankByWer) - scoreOf(b, rankByWer)).map((r, i) => [r.id, i + 1] as const)
  );

  rows = [...rows].sort((a, b) => {
    let diff: number;
    switch (sortKey) {
      case "wer":
        diff = rankByWer ? (a.wer_notone ?? 0) - (b.wer_notone ?? 0) : a.wer - b.wer;
        break;
      case "cer":
        diff = a.cer - b.cer;
        break;
      case "cer_seg":
        diff = (a.cer_notone ?? 9e9) - (b.cer_notone ?? 9e9);
        break;
      case "rtfx":
        // Plus haut = mieux : on met les plus rapides d'abord par défaut.
        diff = (b.rtfx ?? 0) - (a.rtfx ?? 0);
        break;
      case "size":
        diff = (a.model_params ?? 0) - (b.model_params ?? 0);
        break;
      default:
        diff = scoreOf(a, rankByWer) - scoreOf(b, rankByWer);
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
                    className={cn("text-right",
                      col.hiddenSm && "hidden sm:table-cell",
                      col.key === "score" && "text-foreground")}
                  >
                    <Link
                      href={buildHref(currentParams, {
                        sort: col.key === "score" ? undefined : col.key,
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
                    {formatPct(scoreOf(r, rankByWer))}
                  </TableCell>
                  <TableCell className="text-right tabular-nums text-muted-foreground">
                    {formatPct(rankByWer ? r.wer_notone : r.wer)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums text-muted-foreground">
                    {formatPct(r.cer)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums text-muted-foreground">
                    {rankByWer
                      ? formatPct(r.cer_notone)
                      : r.rtfx != null ? `${r.rtfx.toLocaleString("fr-FR")}×` : "—"}
                  </TableCell>
                  <TableCell className="hidden text-right tabular-nums text-muted-foreground sm:table-cell">
                    {formatParams(r.model_params)}
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </div>

      <p className="mt-3 max-w-3xl text-xs text-muted-foreground">
        Classement par <strong>{scoreLabel}</strong>
        {rankByWer ? (
          <>
            {" "}: WER en gardant les tons (protocole JML v2.1, IC95 par locuteur
            dans le rapport). « Sans tons » = même calcul après suppression des
            marques de ton, pour le WER comme pour le CER.
          </>
        ) : toneAnnotated ? (
          <>
            {" "}(= WER_seg + 2·WER_ton) : ce benchmark annote les tons, on
            pénalise doublement l&apos;erreur tonale.
          </>
        ) : (
          <>
            {" "}: WER après suppression des tons — justesse phonétique. Ce
            corpus n&apos;annote pas (ou peu) les tons, donc le T-WER n&apos;y
            serait pas fiable (biais méthodologique).
          </>
        )}{" "}
        Le rang (#) se recalcule selon les filtres actifs. <strong>RTFx</strong>{" "}
        = vitesse (dépend du GPU). Détail complet des métriques sur la fiche de
        chaque modèle. Les scores ⚠ ne sont pas comparables.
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
