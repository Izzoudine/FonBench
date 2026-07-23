import "server-only";

// Réveille immédiatement le pipeline d'évaluation après une soumission,
// au lieu d'attendre le passage du cron (15 min et souvent plus).
// Best-effort : si GitHub ne répond pas, le cron de secours prendra le relais —
// on ne fait jamais échouer une soumission à cause de ça.
export async function triggerEvaluation(): Promise<void> {
  const token = process.env.GITHUB_DISPATCH_TOKEN;
  const repo = process.env.GITHUB_REPO ?? "Izzoudine/FonBench";
  if (!token) return;

  try {
    const res = await fetch(`https://api.github.com/repos/${repo}/dispatches`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: "application/vnd.github+json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ event_type: "fonbench-submission" }),
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) {
      console.error(`triggerEvaluation: GitHub a répondu ${res.status}`);
    }
  } catch (err) {
    console.error("triggerEvaluation:", err);
  }
}
