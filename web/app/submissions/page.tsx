import Link from "next/link";
import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import { createAdminClient } from "@/lib/supabase/admin";
import { AutoRefresh } from "@/components/auto-refresh";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { Benchmark, Submission, SubmissionStatus } from "@/lib/types";

export const dynamic = "force-dynamic";

const STATUS_BADGES: Record<SubmissionStatus, { label: string; className: string }> = {
  queued: { label: "En file", className: "border-sky-500 text-sky-600" },
  running: { label: "En cours…", className: "border-amber-500 text-amber-600" },
  done: { label: "Terminé", className: "border-green-600 text-green-700 dark:text-green-400" },
  failed: { label: "Échec", className: "border-red-500 text-red-600" },
  canceled: { label: "Annulé", className: "border-muted-foreground text-muted-foreground" },
};

async function cancelSubmission(formData: FormData) {
  "use server";

  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) redirect("/login");

  const id = String(formData.get("id") ?? "");
  const admin = createAdminClient();
  // Annulation possible uniquement sur SES soumissions encore en file
  await admin
    .from("submissions")
    .update({ status: "canceled" })
    .eq("id", id)
    .eq("user_id", user.id)
    .eq("status", "queued");

  redirect("/submissions");
}

export default async function SubmissionsPage(
  props: PageProps<"/submissions">
) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) redirect("/login");

  const [{ data: subsData }, { data: benchmarksData }, searchParams] =
    await Promise.all([
      supabase
        .from("submissions")
        .select("*")
        .eq("user_id", user.id)
        .order("created_at", { ascending: false })
        .limit(50),
      supabase.from("benchmarks").select("*"),
      props.searchParams,
    ]);

  const submissions = (subsData ?? []) as Submission[];
  const benchmarks = new Map(
    ((benchmarksData ?? []) as Benchmark[]).map((b) => [b.id, b])
  );
  const justSubmitted = searchParams.submitted === "1";
  const hasActive = submissions.some((s) =>
    ["queued", "running"].includes(s.status)
  );

  return (
    <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-10">
      {hasActive && <AutoRefresh />}
      <div className="mb-6 flex items-center justify-between">
        <h1 className="text-2xl font-bold tracking-tight">Mes soumissions</h1>
        <Button nativeButton={false} render={<Link href="/submit" />}>
          Soumettre un modèle
        </Button>
      </div>

      {justSubmitted && (
        <p className="mb-4 rounded-md bg-green-50 px-3 py-2 text-sm text-green-800 dark:bg-green-950 dark:text-green-300">
          Soumission enregistrée ! Elle sera évaluée au prochain passage du
          worker — le statut se met à jour automatiquement.
        </p>
      )}

      <div className="overflow-x-auto rounded-lg border">
        <Table>
          <TableHeader>
            <TableRow className="bg-muted/50">
              <TableHead>Modèle</TableHead>
              <TableHead>Benchmark</TableHead>
              <TableHead>Statut</TableHead>
              <TableHead className="hidden text-right sm:table-cell">
                Soumis le
              </TableHead>
              <TableHead className="w-24" />
            </TableRow>
          </TableHeader>
          <TableBody>
            {submissions.length === 0 ? (
              <TableRow>
                <TableCell
                  colSpan={5}
                  className="py-12 text-center text-muted-foreground"
                >
                  Aucune soumission pour l&apos;instant.{" "}
                  <Link href="/submit" className="underline underline-offset-2">
                    Soumets ton premier modèle
                  </Link>
                  .
                </TableCell>
              </TableRow>
            ) : (
              submissions.map((s) => {
                const badge = STATUS_BADGES[s.status];
                return (
                  <TableRow key={s.id}>
                    <TableCell>
                      <span className="font-medium">{s.model_id}</span>
                      <span className="ml-2 font-mono text-xs text-muted-foreground">
                        {s.model_revision.slice(0, 8)}
                      </span>
                      {s.status === "failed" && s.error_message && (
                        <p className="mt-1 text-xs text-red-600">
                          {s.error_message}
                        </p>
                      )}
                    </TableCell>
                    <TableCell className="text-sm">
                      {benchmarks.get(s.benchmark_id)?.name ?? s.benchmark_id}
                    </TableCell>
                    <TableCell>
                      <Badge variant="outline" className={badge.className}>
                        {badge.label}
                      </Badge>
                    </TableCell>
                    <TableCell className="hidden text-right text-sm text-muted-foreground sm:table-cell">
                      {new Date(s.created_at).toLocaleString("fr-FR", {
                        dateStyle: "short",
                        timeStyle: "short",
                      })}
                    </TableCell>
                    <TableCell className="text-right">
                      {s.status === "queued" && (
                        <form action={cancelSubmission}>
                          <input type="hidden" name="id" value={s.id} />
                          <Button variant="ghost" size="xs" type="submit">
                            Annuler
                          </Button>
                        </form>
                      )}
                      {s.status === "done" && (
                        <Button
                          variant="ghost"
                          size="xs"
                          nativeButton={false}
                          render={<Link href={`/model/${s.model_id}`} />}
                        >
                          Voir le score
                        </Button>
                      )}
                    </TableCell>
                  </TableRow>
                );
              })
            )}
          </TableBody>
        </Table>
      </div>
    </main>
  );
}
