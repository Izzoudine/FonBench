"use client";

import { useState } from "react";
import { useFormStatus } from "react-dom";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import type { Benchmark } from "@/lib/types";

type CheckState =
  | { kind: "idle" }
  | { kind: "checking" }
  | { kind: "ok"; isPrivate: boolean }
  | { kind: "maybe-private" }
  | { kind: "error"; message: string };

const CHECK_ERRORS: Record<string, string> = {
  "invalid-id":
    "Identifiant invalide. Format attendu : organisation/nom-du-modele.",
  "not-found":
    "Modèle introuvable, même avec ce token. Vérifie l'identifiant et les droits du token.",
  "not-asr":
    "Ce dépôt n'est pas taggé automatic-speech-recognition sur le Hub — impossible de continuer. Ajoute le tag dans le README du modèle.",
  "too-big": "Modèle trop grand (limite : 8 milliards de paramètres).",
  "hf-error": "L'API Hugging Face n'a pas répondu. Réessaie dans un instant.",
  unauthorized: "Session expirée — recharge la page.",
};

type Props = {
  benchmarks: Benchmark[];
  remaining: number;
  action: (formData: FormData) => Promise<void>;
  serverError: string | null;
};

export function SubmitForm({ benchmarks, remaining, action, serverError }: Props) {
  const [modelId, setModelId] = useState("");
  const [token, setToken] = useState("");
  const [check, setCheck] = useState<CheckState>({ kind: "idle" });

  const showToken = check.kind === "maybe-private" || (check.kind === "ok" && check.isPrivate);
  const verified = check.kind === "ok";
  const canSubmit = verified && remaining > 0;

  async function verify() {
    setCheck({ kind: "checking" });
    try {
      const res = await fetch("/api/check-model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_id: modelId,
          hf_token: token || undefined,
        }),
      });
      const data = await res.json();
      if (data.state === "ok") {
        setCheck({ kind: "ok", isPrivate: Boolean(data.isPrivate) });
      } else if (data.state === "maybe-private") {
        setCheck({ kind: "maybe-private" });
      } else {
        setCheck({
          kind: "error",
          message: CHECK_ERRORS[data.state] ?? CHECK_ERRORS["hf-error"],
        });
      }
    } catch {
      setCheck({ kind: "error", message: CHECK_ERRORS["hf-error"] });
    }
  }

  return (
    <form action={action} className="flex flex-col gap-5">
      {serverError && (
        <p className="rounded-md bg-destructive/10 px-3 py-2 text-sm text-destructive">
          {serverError}
        </p>
      )}

      <div className="grid gap-2">
        <Label htmlFor="model_id">Modèle Hugging Face *</Label>
        <div className="flex gap-2">
          <Input
            id="model_id"
            name="model_id"
            required
            placeholder="organisation/nom-du-modele"
            className="font-mono"
            value={modelId}
            onChange={(e) => {
              setModelId(e.target.value);
              setCheck({ kind: "idle" });
            }}
          />
          <Button
            type="button"
            variant="outline"
            onClick={verify}
            disabled={!modelId.trim() || check.kind === "checking"}
          >
            {check.kind === "checking" ? "Vérification…" : "Vérifier"}
          </Button>
        </div>

        {check.kind === "ok" && (
          <p className="rounded-md bg-green-50 px-3 py-2 text-sm text-green-800 dark:bg-green-950 dark:text-green-300">
            ✓ Modèle accessible{check.isPrivate ? " (privé)" : " (public)"} —
            prêt à soumettre.
            {check.isPrivate &&
              " ⚠ Le score sera public sur le leaderboard même si le modèle est privé."}
          </p>
        )}
        {check.kind === "maybe-private" && (
          <p className="rounded-md bg-amber-50 px-3 py-2 text-sm text-amber-900 dark:bg-amber-950 dark:text-amber-200">
            Modèle introuvable en accès public. S&apos;il est privé, colle un
            token de lecture ci-dessous puis re-vérifie. Sinon, corrige
            l&apos;identifiant.
          </p>
        )}
        {check.kind === "error" && (
          <p className="rounded-md bg-destructive/10 px-3 py-2 text-sm text-destructive">
            {check.message}
          </p>
        )}
      </div>

      {showToken && (
        <div className="grid gap-2">
          <Label htmlFor="hf_token">
            Token HF lecture seule {check.kind === "maybe-private" && "*"}
          </Label>
          <div className="flex gap-2">
            <Input
              id="hf_token"
              name="hf_token"
              type="password"
              placeholder="hf_…"
              autoComplete="off"
              value={token}
              onChange={(e) => {
                setToken(e.target.value);
                if (check.kind !== "maybe-private") setCheck({ kind: "idle" });
              }}
            />
            {check.kind === "maybe-private" && (
              <Button
                type="button"
                variant="outline"
                onClick={verify}
                disabled={!token.trim()}
              >
                Re-vérifier
              </Button>
            )}
          </div>
          <p className="text-xs text-muted-foreground">
            Utilisé une seule fois pour l&apos;évaluation puis supprimé. Jamais
            affiché ni journalisé.
          </p>
        </div>
      )}

      <div className="grid gap-2">
        <Label>Benchmark *</Label>
        <div className="flex flex-col gap-2">
          {benchmarks.map((b, i) => (
            <label
              key={b.id}
              className="flex cursor-pointer items-start gap-3 rounded-md border p-3 text-sm has-checked:border-fon-indigo has-checked:bg-fon-indigo/5"
            >
              <input
                type="radio"
                name="benchmark_id"
                value={b.id}
                defaultChecked={i === 0}
                className="mt-0.5 accent-(--fon-indigo)"
              />
              <span>
                <span className="font-medium">{b.name}</span>
                <span className="block text-xs text-muted-foreground">
                  {b.num_utterances?.toLocaleString("fr-FR")} énoncés ·{" "}
                  {b.duration_hours} h · v{b.version}
                </span>
              </span>
            </label>
          ))}
        </div>
      </div>

      <SubmitButton
        canSubmit={canSubmit}
        remaining={remaining}
        verified={verified}
      />
    </form>
  );
}

// useFormStatus doit vivre DANS le <form> : feedback immédiat au clic,
// pendant que le serveur re-valide et met en file (quelques secondes).
function SubmitButton({
  canSubmit,
  remaining,
  verified,
}: {
  canSubmit: boolean;
  remaining: number;
  verified: boolean;
}) {
  const { pending } = useFormStatus();
  return (
    <Button
      type="submit"
      className="self-start"
      disabled={!canSubmit || pending}
    >
      {pending
        ? "Mise en file de l'évaluation…"
        : remaining === 0
          ? "Quota atteint"
          : verified
            ? "Lancer l'évaluation"
            : "Vérifie d'abord le modèle"}
    </Button>
  );
}
