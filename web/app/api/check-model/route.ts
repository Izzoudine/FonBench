import { NextResponse } from "next/server";
import { createClient } from "@/lib/supabase/server";
import { resolveModel } from "@/lib/hf";

// Vérification interactive d'un modèle avant soumission.
// Réservée aux comptes approuvés (évite l'usage comme proxy de l'API HF).
export async function POST(request: Request) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) {
    return NextResponse.json({ state: "unauthorized" }, { status: 401 });
  }
  const { data: profile } = await supabase
    .from("profiles")
    .select("status")
    .eq("id", user.id)
    .single();
  if (profile?.status !== "approved") {
    return NextResponse.json({ state: "unauthorized" }, { status: 403 });
  }

  let body: { model_id?: string; hf_token?: string };
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ state: "invalid-id" }, { status: 400 });
  }

  const modelId = String(body.model_id ?? "").trim();
  const hfToken = String(body.hf_token ?? "").trim() || undefined;

  if (!/^[\w.-]+\/[\w.-]+$/.test(modelId)) {
    return NextResponse.json({ state: "invalid-id" });
  }

  const model = await resolveModel(modelId, hfToken);

  if (model.ok) {
    return NextResponse.json({
      state: "ok",
      isPrivate: model.isPrivate,
      sha: model.sha,
      params: model.params,
    });
  }

  if (model.error === "not-found") {
    // Sans token, un 404 peut cacher un modèle privé : on propose le token.
    return NextResponse.json({
      state: hfToken ? "not-found" : "maybe-private",
    });
  }

  return NextResponse.json({ state: model.error }); // not-asr | too-big | hf-error
}
