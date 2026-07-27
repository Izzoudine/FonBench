"""FonBench — déclencheur automatique des évaluations.

Vérifie la file Supabase et lance un job GPU Lightning s'il y a du travail.
Conçu pour tourner sur GitHub Actions (cron) ou à la main.

Sortie : ne lance rien si la file est vide ou si un worker est déjà actif,
pour ne jamais consommer de crédits inutilement.

Variables requises :
  SUPABASE_URL, SUPABASE_SECRET_KEY, HF_TOKEN,
  LIGHTNING_USER_ID, LIGHTNING_API_KEY, GITHUB_PAT
Optionnelles :
  LIGHTNING_TEAMSPACE (défaut: deploy-model-project)
  LIGHTNING_USER      (défaut: izzoudine)
  GITHUB_REPO         (défaut: Izzoudine/FonBench)
  MACHINE             (défaut: T4)
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import time
import urllib.error
import urllib.request

SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
SECRET_KEY = os.environ["SUPABASE_SECRET_KEY"]
HF_TOKEN = os.environ.get("HF_TOKEN", "")
GITHUB_PAT = os.environ["GITHUB_PAT"]
TEAMSPACE = os.environ.get("LIGHTNING_TEAMSPACE", "deploy-model-project")
LIGHTNING_USER = os.environ.get("LIGHTNING_USER", "izzoudine")
GITHUB_REPO = os.environ.get("GITHUB_REPO", "Izzoudine/FonBench")
MACHINE_NAME = os.environ.get("MACHINE", "T4")

# Au-delà de ce délai, une soumission « running » est considérée comme
# abandonnée (worker mort) : on la remet en file et on relance.
STALE_AFTER_MINUTES = 180


def supa(path: str, method: str = "GET", body: dict | None = None):
    req = urllib.request.Request(
        f"{SUPABASE_URL}/rest/v1/{path}",
        method=method,
        data=json.dumps(body).encode() if body else None,
        headers={
            "apikey": SECRET_KEY,
            "Authorization": f"Bearer {SECRET_KEY}",
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read().decode()
        return json.loads(raw) if raw else []


def minutes_since(iso: str | None) -> float:
    if not iso:
        return 1e9
    stamp = datetime.datetime.fromisoformat(iso.replace("Z", "+00:00"))
    now = datetime.datetime.now(datetime.timezone.utc)
    return (now - stamp).total_seconds() / 60


def main() -> int:
    # 1. Un worker est-il déjà en train de travailler ?
    running = supa("submissions?status=eq.running&select=id,model_id,started_at")
    active = [r for r in running if minutes_since(r.get("started_at")) < STALE_AFTER_MINUTES]
    stale = [r for r in running if r not in active]

    for s in stale:
        print(f"Soumission bloquée depuis longtemps, remise en file : {s['model_id']}")
        supa(
            f"submissions?id=eq.{s['id']}",
            "PATCH",
            {"status": "queued", "started_at": None},
        )

    if active:
        print(f"Un worker est déjà actif ({active[0]['model_id']}) — rien à faire.")
        return 0

    # 2. Y a-t-il du travail ?
    queued = supa("submissions?status=eq.queued&select=id,model_id,benchmark_id")
    if not queued:
        print("File vide — aucun job lancé (aucun crédit consommé).")
        return 0

    print(f"{len(queued)} évaluation(s) en attente :")
    for q in queued[:10]:
        print(f"  - {q['model_id']} / {q['benchmark_id']}")

    # 3. Lancer le job GPU
    from lightning_sdk import Job, Machine

    command = (
        "set -e; "
        "apt-get update -qq && apt-get install -y -qq git > /dev/null; "
        "pip install --no-cache-dir --quiet 'datasets[audio]<4.0' transformers "
        "jiwer requests soundfile librosa av; "
        f'git clone --depth 1 "https://x-access-token:${{GITHUB_PAT}}@github.com/{GITHUB_REPO}.git" '
        "/tmp/FonBench; "
        "cd /tmp/FonBench/worker && python worker.py"
    )

    job = Job.run(
        name=f"fonbench-auto-{int(time.time())}",
        machine=getattr(Machine, MACHINE_NAME),
        command=command,
        image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime",
        teamspace=TEAMSPACE,
        user=LIGHTNING_USER,
        env={
            "SUPABASE_URL": SUPABASE_URL,
            "SUPABASE_SECRET_KEY": SECRET_KEY,
            "HF_TOKEN": HF_TOKEN,
            "GITHUB_PAT": GITHUB_PAT,
            "RUN_ONCE": "1",
            "BATCH_SIZE": os.environ.get("BATCH_SIZE", "16"),
        },
        max_runtime=3 * 3600,
    )
    print(f"Job lancé : {job.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
