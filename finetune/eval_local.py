"""Évalue un modèle entraîné localement sur un benchmark local.

Le worker principal charge les modèles depuis le Hub ; nos modèles fine-tunés
vivent sur disque. Ce module fait le pont : mêmes métriques (fonbench_eval),
mêmes règles, résultat écrit dans la table `results` pour apparaître sur le
leaderboard au même titre que les autres.
"""

from __future__ import annotations

import datetime
import os
import sys
import time

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "worker"))
from audio_io import decode_audio  # noqa: E402
from fonbench_eval import FONBENCH_EVAL_VERSION, compute_metrics  # noqa: E402

SUPABASE_URL = (os.environ.get("SUPABASE_URL") or "").rstrip("/")
SECRET_KEY = os.environ.get("SUPABASE_SECRET_KEY", "")
REST = f"{SUPABASE_URL}/rest/v1"
H = {
    "apikey": SECRET_KEY,
    "Authorization": f"Bearer {SECRET_KEY}",
    "Content-Type": "application/json",
}
ADMIN_ID = os.environ.get("ADMIN_ID", "a98d2e97-1328-4750-8c5a-528170ef9cf1")


def log(msg: str) -> None:
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


def evaluate_local(
    model_dir: str,
    benchmark: dict,
    model_id: str,
    batch_size: int = 8,
    max_utterances: int = 0,
) -> dict:
    """Transcrit le benchmark avec un modèle local et renvoie les métriques."""
    import torch
    from datasets import Audio, load_dataset
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    asr = pipeline(
        "automatic-speech-recognition",
        model=model_dir,
        device=device,
        trust_remote_code=False,
    )

    data_dir = benchmark["hf_dataset_id"]
    ds = load_dataset("parquet", data_files=f"{data_dir}/*.parquet", split="train")
    if max_utterances:
        ds = ds.select(range(min(max_utterances, len(ds))))
    ds = ds.cast_column("audio", Audio(decode=False))

    references = list(ds["transcription"])
    audio_seconds = 0.0

    def inputs():
        nonlocal audio_seconds
        for row in ds:
            arr = decode_audio(row["audio"])
            audio_seconds += len(arr) / 16000
            yield {"raw": arr, "sampling_rate": 16000}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    hypotheses: list[str] = []
    started = time.time()
    bs = batch_size
    while True:
        try:
            hypotheses = []
            audio_seconds = 0.0
            started = time.time()
            for out in asr(inputs(), batch_size=bs):
                hypotheses.append(out["text"] if isinstance(out, dict) else str(out))
                if len(hypotheses) % 500 == 0:
                    log(f"    {len(hypotheses)}/{len(ds)} transcrits")
            break
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            log(f"    mémoire saturée → batch {bs}")

    eval_seconds = time.time() - started
    metrics = compute_metrics(references, hypotheses)
    rtfx = round(audio_seconds / eval_seconds, 2) if eval_seconds else None

    record = {
        "model_id": model_id,
        "model_revision": "local",
        "benchmark_id": benchmark["id"],
        "benchmark_version": benchmark["version"],
        "wer": metrics["wer"],
        "cer": metrics["cer"],
        "mer": metrics.get("mer"),
        "wil": metrics.get("wil"),
        "wer_notone": metrics.get("wer_seg"),
        "cer_notone": metrics.get("cer_seg"),
        "wer_ton": metrics.get("wer_ton"),
        "twer": metrics.get("twer"),
        "rtfx": rtfx,
        "rtf": round(1 / rtfx, 4) if rtfx else None,
        "eval_seconds": round(eval_seconds, 1),
        "worker_version": f"finetune-0.1.0/eval-{FONBENCH_EVAL_VERSION}",
        "architecture": getattr(asr.model.config, "model_type", None),
        "decoder_type": "ctc",
        "model_params": sum(p.numel() for p in asr.model.parameters()),
        "gpu_name": (torch.cuda.get_device_name(0)
                     if torch.cuda.is_available() else "cpu"),
        "peak_vram_mb": (round(torch.cuda.max_memory_allocated() / 1e6)
                         if torch.cuda.is_available() else None),
    }

    del asr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def publish(record: dict) -> None:
    """Enregistre le résultat (soumission + résultat) pour le leaderboard."""
    sub = requests.post(
        f"{REST}/submissions",
        headers={**H, "Prefer": "return=representation"},
        json={
            "user_id": ADMIN_ID,
            "model_id": record["model_id"],
            "model_revision": record["model_revision"],
            "model_params": record.get("model_params"),
            "benchmark_id": record["benchmark_id"],
            "benchmark_version": record["benchmark_version"],
            "status": "done",
            "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        timeout=30,
    )
    if sub.status_code >= 300:
        log(f"    ⚠ soumission refusée ({sub.status_code}) — résultat non publié")
        return
    record = {**record, "submission_id": sub.json()[0]["id"]}
    r = requests.post(f"{REST}/results", headers=H, json=record, timeout=30)
    if r.status_code >= 300:
        log(f"    ⚠ résultat refusé ({r.status_code}): {r.text[:120]}")
    else:
        log("    résultat publié sur le leaderboard")
