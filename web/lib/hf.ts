import "server-only";

const MAX_PARAMS = 8_000_000_000; // limite de taille des modèles acceptés

export type ResolvedModel =
  | {
      ok: true;
      sha: string;
      isPrivate: boolean;
      params: number | null;
    }
  | {
      ok: false;
      error: "not-found" | "not-asr" | "too-big" | "hf-error";
      httpStatus?: number;
    };

// Interroge l'API HF : existence du modèle, hash de révision (clé de
// déduplication), tag pipeline, taille.
export async function resolveModel(
  modelId: string,
  userToken?: string
): Promise<ResolvedModel> {
  const token = userToken || process.env.HF_TOKEN;

  let res: Response;
  try {
    res = await fetch(
      `https://huggingface.co/api/models/${modelId}`,
      {
        headers: token ? { Authorization: `Bearer ${token}` } : {},
        cache: "no-store",
      }
    );
  } catch {
    return { ok: false, error: "hf-error" };
  }

  // 401/403/404 : HF renvoie 404 aussi pour les modèles privés sans token
  // (pour ne pas révéler leur existence) — l'appelant décide du message.
  if ([401, 403, 404].includes(res.status)) {
    return { ok: false, error: "not-found", httpStatus: res.status };
  }
  if (!res.ok) return { ok: false, error: "hf-error", httpStatus: res.status };

  const data = await res.json();

  if (data.pipeline_tag !== "automatic-speech-recognition") {
    return { ok: false, error: "not-asr" };
  }

  const params: number | null = data.safetensors?.total ?? null;
  if (params && params > MAX_PARAMS) return { ok: false, error: "too-big" };

  return {
    ok: true,
    sha: data.sha as string,
    isPrivate: Boolean(data.private),
    params,
  };
}
