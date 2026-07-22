import Link from "next/link";
import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import { createAdminClient } from "@/lib/supabase/admin";
import {
  adminResultAction,
  adminSubmissionAction,
  deleteUser,
  setUserQuota,
  setUserStatus,
} from "./actions";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { cn } from "@/lib/utils";
import type {
  Benchmark,
  Profile,
  Result,
  Submission,
  SubmissionStatus,
} from "@/lib/types";

export const dynamic = "force-dynamic";

const TABS = [
  { id: "users", label: "Utilisateurs" },
  { id: "subs", label: "Évaluations" },
  { id: "results", label: "Résultats" },
] as const;

const STATUS_BADGES: Record<
  Profile["status"],
  { label: string; className: string }
> = {
  pending: { label: "En attente", className: "border-amber-500 text-amber-600" },
  approved: {
    label: "Approuvé",
    className: "border-green-600 text-green-700 dark:text-green-400",
  },
  suspended: { label: "Suspendu", className: "border-red-500 text-red-600" },
};

const SUB_BADGES: Record<SubmissionStatus, string> = {
  queued: "border-sky-500 text-sky-600",
  running: "border-amber-500 text-amber-600",
  done: "border-green-600 text-green-700 dark:text-green-400",
  failed: "border-red-500 text-red-600",
  canceled: "border-muted-foreground text-muted-foreground",
};

function formatPct(value: number) {
  return `${(value * 100).toFixed(2).replace(".", ",")} %`;
}

export default async function AdminPage(props: PageProps<"/admin">) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) redirect("/login");

  const { data: me } = await supabase
    .from("profiles")
    .select("role")
    .eq("id", user.id)
    .single();
  if (me?.role !== "admin") redirect("/");

  const searchParams = await props.searchParams;
  const tab =
    TABS.find((t) => t.id === searchParams.tab)?.id ?? ("users" as const);

  const admin = createAdminClient();
  const [
    { data: profilesData },
    { data: subsData },
    { data: resultsData },
    { data: benchmarksData },
  ] = await Promise.all([
    admin.from("profiles").select("*").order("created_at", { ascending: false }),
    admin
      .from("submissions")
      .select("*")
      .order("created_at", { ascending: false })
      .limit(100),
    admin
      .from("results")
      .select("*")
      .order("created_at", { ascending: false })
      .limit(100),
    admin.from("benchmarks").select("*"),
  ]);

  const profiles = (profilesData ?? []) as Profile[];
  const submissions = (subsData ?? []) as Submission[];
  const results = (resultsData ?? []) as Result[];
  const benchmarks = new Map(
    ((benchmarksData ?? []) as Benchmark[]).map((b) => [b.id, b])
  );
  const profileById = new Map(profiles.map((p) => [p.id, p]));
  const pendingCount = profiles.filter((p) => p.status === "pending").length;

  return (
    <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-10">
      <h1 className="mb-6 text-2xl font-bold tracking-tight">Administration</h1>

      {searchParams.error === "1" && (
        <p className="mb-4 rounded-md bg-destructive/10 px-3 py-2 text-sm text-destructive">
          L&apos;action a échoué côté serveur — vérifie la clé secrète Supabase
          (SUPABASE_SECRET_KEY dans web/.env.local) puis redémarre le serveur.
          Détail dans les logs du terminal.
        </p>
      )}

      <div className="mb-6 flex gap-1 border-b">
        {TABS.map((t) => (
          <Link
            key={t.id}
            href={`/admin?tab=${t.id}`}
            className={cn(
              "relative px-4 py-2 text-sm font-medium transition-colors",
              tab === t.id
                ? "border-b-2 border-fon-indigo text-foreground"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            {t.label}
            {t.id === "users" && pendingCount > 0 && (
              <span className="ml-1.5 rounded-full bg-amber-500 px-1.5 text-xs font-semibold text-white">
                {pendingCount}
              </span>
            )}
          </Link>
        ))}
      </div>

      {tab === "users" && (
        <div className="overflow-x-auto rounded-lg border">
          <Table>
            <TableHeader>
              <TableRow className="bg-muted/50">
                <TableHead>Utilisateur</TableHead>
                <TableHead>Statut</TableHead>
                <TableHead>Quota</TableHead>
                <TableHead className="text-right">Actions</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {profiles.map((p) => (
                <TableRow key={p.id}>
                  <TableCell className="align-top">
                    <div className="font-medium">
                      {p.full_name ?? "—"}
                      {p.role === "admin" && (
                        <Badge className="ml-2 bg-fon-indigo text-white">
                          Admin
                        </Badge>
                      )}
                    </div>
                    <div className="text-xs text-muted-foreground">
                      {p.email}
                      {p.hf_username && <> · HF : {p.hf_username}</>}
                      {p.affiliation && <> · {p.affiliation}</>}
                    </div>
                    {p.motivation && (
                      <p className="mt-1 max-w-md text-xs text-muted-foreground">
                        « {p.motivation} »
                      </p>
                    )}
                  </TableCell>
                  <TableCell className="align-top">
                    <Badge
                      variant="outline"
                      className={STATUS_BADGES[p.status].className}
                    >
                      {STATUS_BADGES[p.status].label}
                    </Badge>
                  </TableCell>
                  <TableCell className="align-top">
                    <form action={setUserQuota} className="flex items-center gap-1.5">
                      <input type="hidden" name="id" value={p.id} />
                      <Input
                        type="number"
                        name="quota_limit"
                        defaultValue={p.quota_limit}
                        min={0}
                        max={1000}
                        className="h-7 w-16 text-sm"
                      />
                      <span className="text-xs text-muted-foreground">/</span>
                      <select
                        name="quota_period"
                        defaultValue={p.quota_period}
                        className="h-7 rounded-md border bg-transparent px-1 text-sm"
                      >
                        <option value="day">jour</option>
                        <option value="week">semaine</option>
                        <option value="month">mois</option>
                      </select>
                      <Button variant="outline" size="xs" type="submit">
                        OK
                      </Button>
                    </form>
                  </TableCell>
                  <TableCell className="text-right align-top">
                    <div className="flex justify-end gap-1">
                      {p.status !== "approved" && (
                        <form action={setUserStatus}>
                          <input type="hidden" name="id" value={p.id} />
                          <input type="hidden" name="status" value="approved" />
                          <Button size="xs" type="submit">
                            Approuver
                          </Button>
                        </form>
                      )}
                      {p.status === "approved" && p.id !== user.id && (
                        <form action={setUserStatus}>
                          <input type="hidden" name="id" value={p.id} />
                          <input type="hidden" name="status" value="suspended" />
                          <Button variant="outline" size="xs" type="submit">
                            Suspendre
                          </Button>
                        </form>
                      )}
                      {p.id !== user.id && (
                        <form action={deleteUser}>
                          <input type="hidden" name="id" value={p.id} />
                          <Button variant="destructive" size="xs" type="submit">
                            Supprimer
                          </Button>
                        </form>
                      )}
                    </div>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}

      {tab === "subs" && (
        <div className="overflow-x-auto rounded-lg border">
          <Table>
            <TableHeader>
              <TableRow className="bg-muted/50">
                <TableHead>Modèle</TableHead>
                <TableHead>Benchmark</TableHead>
                <TableHead>Par</TableHead>
                <TableHead>Statut</TableHead>
                <TableHead className="text-right">Actions</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {submissions.length === 0 ? (
                <TableRow>
                  <TableCell
                    colSpan={5}
                    className="py-10 text-center text-muted-foreground"
                  >
                    Aucune soumission.
                  </TableCell>
                </TableRow>
              ) : (
                submissions.map((s) => (
                  <TableRow key={s.id}>
                    <TableCell>
                      <span className="font-medium">{s.model_id}</span>
                      <span className="ml-2 font-mono text-xs text-muted-foreground">
                        {s.model_revision.slice(0, 8)}
                      </span>
                      {s.error_message && (
                        <p className="mt-1 max-w-sm text-xs text-red-600">
                          {s.error_message}
                        </p>
                      )}
                    </TableCell>
                    <TableCell className="text-sm">
                      {benchmarks.get(s.benchmark_id)?.name ?? s.benchmark_id}
                    </TableCell>
                    <TableCell className="text-xs text-muted-foreground">
                      {profileById.get(s.user_id)?.email ?? "?"}
                      <br />
                      {new Date(s.created_at).toLocaleString("fr-FR", {
                        dateStyle: "short",
                        timeStyle: "short",
                      })}
                    </TableCell>
                    <TableCell>
                      <Badge variant="outline" className={SUB_BADGES[s.status]}>
                        {s.status}
                      </Badge>
                    </TableCell>
                    <TableCell className="text-right">
                      <div className="flex justify-end gap-1">
                        {s.status === "failed" && (
                          <form action={adminSubmissionAction}>
                            <input type="hidden" name="id" value={s.id} />
                            <input type="hidden" name="action" value="requeue" />
                            <Button variant="outline" size="xs" type="submit">
                              Relancer
                            </Button>
                          </form>
                        )}
                        {["queued", "running"].includes(s.status) && (
                          <form action={adminSubmissionAction}>
                            <input type="hidden" name="id" value={s.id} />
                            <input type="hidden" name="action" value="cancel" />
                            <Button variant="outline" size="xs" type="submit">
                              Annuler
                            </Button>
                          </form>
                        )}
                        <form action={adminSubmissionAction}>
                          <input type="hidden" name="id" value={s.id} />
                          <input type="hidden" name="action" value="delete" />
                          <Button variant="destructive" size="xs" type="submit">
                            Supprimer
                          </Button>
                        </form>
                      </div>
                    </TableCell>
                  </TableRow>
                ))
              )}
            </TableBody>
          </Table>
        </div>
      )}

      {tab === "results" && (
        <div className="overflow-x-auto rounded-lg border">
          <Table>
            <TableHeader>
              <TableRow className="bg-muted/50">
                <TableHead>Modèle</TableHead>
                <TableHead>Benchmark</TableHead>
                <TableHead className="text-right">WER</TableHead>
                <TableHead className="text-right">CER</TableHead>
                <TableHead>État</TableHead>
                <TableHead className="text-right">Actions</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {results.length === 0 ? (
                <TableRow>
                  <TableCell
                    colSpan={6}
                    className="py-10 text-center text-muted-foreground"
                  >
                    Aucun résultat.
                  </TableCell>
                </TableRow>
              ) : (
                results.map((r) => (
                  <TableRow key={r.id}>
                    <TableCell>
                      <span className="font-medium">{r.model_id}</span>
                      <span className="ml-2 font-mono text-xs text-muted-foreground">
                        {r.model_revision.slice(0, 8)}
                      </span>
                    </TableCell>
                    <TableCell className="text-sm">
                      {benchmarks.get(r.benchmark_id)?.name ?? r.benchmark_id}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {formatPct(r.wer)}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {formatPct(r.cer)}
                    </TableCell>
                    <TableCell>
                      <div className="flex flex-wrap gap-1">
                        {r.is_hidden && (
                          <Badge variant="outline" className="text-muted-foreground">
                            masqué
                          </Badge>
                        )}
                        {r.contamination_flag && (
                          <Badge
                            variant="outline"
                            className="border-amber-500 text-amber-600"
                          >
                            ⚠ contamination
                          </Badge>
                        )}
                      </div>
                    </TableCell>
                    <TableCell className="text-right">
                      <div className="flex justify-end gap-1">
                        <form action={adminResultAction}>
                          <input type="hidden" name="id" value={r.id} />
                          <input
                            type="hidden"
                            name="action"
                            value={r.is_hidden ? "show" : "hide"}
                          />
                          <Button variant="outline" size="xs" type="submit">
                            {r.is_hidden ? "Afficher" : "Masquer"}
                          </Button>
                        </form>
                        <form action={adminResultAction}>
                          <input type="hidden" name="id" value={r.id} />
                          <input
                            type="hidden"
                            name="action"
                            value={r.contamination_flag ? "unflag" : "flag"}
                          />
                          <Button variant="outline" size="xs" type="submit">
                            {r.contamination_flag ? "Retirer ⚠" : "⚠ Contam."}
                          </Button>
                        </form>
                        <form action={adminResultAction}>
                          <input type="hidden" name="id" value={r.id} />
                          <input type="hidden" name="action" value="delete" />
                          <Button variant="destructive" size="xs" type="submit">
                            Supprimer
                          </Button>
                        </form>
                      </div>
                    </TableCell>
                  </TableRow>
                ))
              )}
            </TableBody>
          </Table>
        </div>
      )}
    </main>
  );
}
