"use server";

import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import { createAdminClient } from "@/lib/supabase/admin";

// Chaque action re-vérifie le rôle : un server action est un endpoint public.
async function requireAdmin() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) redirect("/login");

  const { data: profile } = await supabase
    .from("profiles")
    .select("role")
    .eq("id", user.id)
    .single();
  if (profile?.role !== "admin") redirect("/");

  // `session` agit avec l'identité de l'admin connecté (RLS + trigger le
  // reconnaissent) ; `admin` (clé service) sert aux opérations hors RLS.
  return { adminUserId: user.id, admin: createAdminClient(), session: supabase };
}

export async function setUserStatus(formData: FormData) {
  const { adminUserId, session } = await requireAdmin();
  const id = String(formData.get("id") ?? "");
  const status = String(formData.get("status") ?? "");

  if (["pending", "approved", "suspended"].includes(status) && id) {
    // Un admin ne peut pas se suspendre lui-même
    if (!(id === adminUserId && status !== "approved")) {
      // Session admin (pas la clé service) : le trigger de protection des
      // champs sensibles n'accepte que les modifications faites par un admin.
      const { error } = await session
        .from("profiles")
        .update({ status })
        .eq("id", id);
      if (error) {
        console.error("setUserStatus:", error.message);
        redirect("/admin?tab=users&error=1");
      }
    }
  }
  redirect("/admin?tab=users");
}

export async function setUserQuota(formData: FormData) {
  const { session } = await requireAdmin();
  const id = String(formData.get("id") ?? "");
  const limit = Number(formData.get("quota_limit"));
  const period = String(formData.get("quota_period") ?? "");

  if (
    id &&
    Number.isInteger(limit) &&
    limit >= 0 &&
    limit <= 1000 &&
    ["day", "week", "month"].includes(period)
  ) {
    const { error } = await session
      .from("profiles")
      .update({ quota_limit: limit, quota_period: period })
      .eq("id", id);
    if (error) {
      console.error("setUserQuota:", error.message);
      redirect("/admin?tab=users&error=1");
    }
  }
  redirect("/admin?tab=users");
}

export async function deleteUser(formData: FormData) {
  const { adminUserId, admin } = await requireAdmin();
  const id = String(formData.get("id") ?? "");

  if (id && id !== adminUserId) {
    // Supprime le compte auth ; le profil et ses soumissions suivent en cascade.
    const { error } = await admin.auth.admin.deleteUser(id);
    if (error) {
      console.error("deleteUser:", error.message);
      redirect("/admin?tab=users&error=1");
    }
  }
  redirect("/admin?tab=users");
}

export async function adminSubmissionAction(formData: FormData) {
  const { admin } = await requireAdmin();
  const id = String(formData.get("id") ?? "");
  const action = String(formData.get("action") ?? "");

  if (id) {
    if (action === "requeue") {
      await admin
        .from("submissions")
        .update({
          status: "queued",
          error_message: null,
          started_at: null,
          finished_at: null,
        })
        .eq("id", id)
        .eq("status", "failed");
    } else if (action === "cancel") {
      await admin
        .from("submissions")
        .update({ status: "canceled" })
        .eq("id", id)
        .in("status", ["queued", "running"]);
    } else if (action === "delete") {
      await admin.from("submissions").delete().eq("id", id);
    }
  }
  redirect("/admin?tab=subs");
}

export async function adminResultAction(formData: FormData) {
  const { admin } = await requireAdmin();
  const id = String(formData.get("id") ?? "");
  const action = String(formData.get("action") ?? "");

  if (id) {
    if (action === "hide") {
      await admin.from("results").update({ is_hidden: true }).eq("id", id);
    } else if (action === "show") {
      await admin.from("results").update({ is_hidden: false }).eq("id", id);
    } else if (action === "flag") {
      await admin
        .from("results")
        .update({ contamination_flag: true })
        .eq("id", id);
    } else if (action === "unflag") {
      await admin
        .from("results")
        .update({ contamination_flag: false })
        .eq("id", id);
    } else if (action === "delete") {
      await admin.from("results").delete().eq("id", id);
    }
  }
  redirect("/admin?tab=results");
}
