"""FonBench — évaluation des modèles SpeechBrain *streaming*.

Ces modèles (conformer streaming) ne passent pas par le worker principal :
`StreamingASR` n'a pas d'API par lots, et sa méthode `transcribe_file`
s'appuie sur `torchaudio.io`, supprimé des versions récentes de torchaudio.
On alimente donc le modèle chunk par chunk.

Ils exigent aussi `sentencepiece < 0.2.1` (SpeechBrain appelle une API
dépréciée), d'où un environnement Python dédié : /root/venv-stream.

Usage :  /root/venv-stream/bin/python worker/stream_eval.py
Variables : SUPABASE_URL, SUPABASE_SECRET_KEY, HF_TOKEN
Optionnelles : ONLY_BENCHMARK (défaut jml-fon), MAX_UTTERANCES,
               CHUNK_SIZE (24), LEFT_CONTEXT (4)
"""

from __future__ import annotations

import datetime
import os
import sys

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
sys.path.insert(0, os.path.dirname(__file__))
from fonbench_eval import FONBENCH_EVAL_VERSION, compute_metrics  # noqa: E402
from worker import decode_audio  # noqa: E402  (même décodage que le worker)

SUPABASE_URL = (
    os.environ.get("SUPABASE_URL")
    or os.environ.get("NEXT_PUBLIC_SUPABASE_URL")
    or ""
).rstrip("/")
SECRET_KEY = os.environ.get("SUPABASE_SECRET_KEY", "")
HF_TOKEN = os.environ.get("HF_TOKEN") or None
BENCHMARK_ID = os.environ.get("ONLY_BENCHMARK", "jml-fon")
MAX_UTTERANCES = int(os.environ.get("MAX_UTTERANCES", "0"))
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "24"))
LEFT_CONTEXT = int(os.environ.get("LEFT_CONTEXT", "4"))
WORKER_VERSION = f"stream-0.1.0/eval-{FONBENCH_EVAL_VERSION}"

REST = f"{SUPABASE_URL}/rest/v1"
H = {
    "apikey": SECRET_KEY,
    "Authorization": f"Bearer {SECRET_KEY}",
    "Content-Type": "application/json",
}


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def log(m: str) -> None:
    print(f"[{now()}] {m}", flush=True)


def pending_streaming_submissions() -> list[dict]:
    """Soumissions en échec/en file pour des modèles streaming."""
    r = requests.get(
        f"{REST}/submissions",
        headers=H,
        params={
            "benchmark_id": f"eq.{BENCHMARK_ID}",
            "status": "in.(failed,queued)",
            "model_id": "like.*streaming*",
            "select": "*",
        },
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def get_benchmark() -> dict:
    r = requests.get(
        f"{REST}/benchmarks",
        headers=H,
        params={"id": f"eq.{BENCHMARK_ID}", "select": "*"},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()[0]


def transcribe(model, arrays: list, device: str) -> list[str]:
    """Transcrit chaque énoncé en alimentant le modèle chunk par chunk."""
    import time

    import torch
    from speechbrain.utils.dynamic_chunk_training import DynChunkTrainConfig

    cfg = DynChunkTrainConfig(CHUNK_SIZE, LEFT_CONTEXT)
    size = model.get_chunk_size_frames(cfg)
    hyps: list[str] = []
    started = time.time()

    for n, arr in enumerate(arrays, 1):
        ctx = model.make_streaming_context(cfg)  # contexte neuf par énoncé
        audio = torch.from_numpy(arr).to(device)
        pieces: list[str] = []
        for i in range(0, len(audio), size):
            chunk = audio[i : i + size]
            if len(chunk) < size:
                chunk = torch.nn.functional.pad(chunk, (0, size - len(chunk)))
            pieces += [str(p) for p in model.transcribe_chunk(ctx, chunk.unsqueeze(0))]
        hyps.append("".join(pieces).strip())
        if n % 100 == 0:
            log(f"  {n}/{len(arrays)} transcrits ({time.time() - started:.0f}s)")
    return hyps


def evaluate(sub: dict, bench: dict) -> None:
    import time

    import torch
    from datasets import Audio, load_dataset
    from speechbrain.inference.ASR import StreamingASR

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    log(f"▶ {sub['model_id']} sur {bench['id']} (device={device})")

    requests.patch(
        f"{REST}/submissions",
        headers=H,
        params={"id": f"eq.{sub['id']}"},
        json={"status": "running", "started_at": now(), "error_message": None},
        timeout=30,
    )

    try:
        model = StreamingASR.from_hparams(
            source=sub["model_id"],
            savedir=f"/tmp/sb_stream_{sub['model_id'].replace('/', '_')}",
            run_opts={"device": device},
        )

        ds = load_dataset(
            bench["hf_dataset_id"],
            bench.get("hf_config") or None,
            revision=bench["hf_revision"],
            split=bench["hf_split"],
            token=HF_TOKEN,
        )
        audio_col = "audio" if "audio" in ds.column_names else ds.column_names[0]
        text_col = next(
            c
            for c in ("text", "sentence", "transcription", "transcript")
            if c in ds.column_names
        )
        ds = ds.cast_column(audio_col, Audio(decode=False))

        size = bench.get("sample_size")
        if size and size < len(ds):
            ds = ds.shuffle(seed=bench.get("sample_seed") or 42).select(range(size))
        if MAX_UTTERANCES:
            ds = ds.select(range(min(MAX_UTTERANCES, len(ds))))

        references = list(ds[text_col])
        arrays = [decode_audio(ds[i][audio_col]) for i in range(len(ds))]
        audio_seconds = sum(len(a) / 16000 for a in arrays)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = time.time()
        hypotheses = transcribe(model, arrays, device)
        eval_seconds = time.time() - started

        metrics = compute_metrics(references, hypotheses)
        rtfx = round(audio_seconds / eval_seconds, 2) if eval_seconds else None
        log(
            f"✔ WER={metrics['wer']:.2%} WER_seg={metrics['wer_seg']:.2%} "
            f"T-WER={metrics['twer']:.2%} RTFx={rtfx}"
            if metrics.get("twer") is not None
            else f"✔ WER={metrics['wer']:.2%}"
        )

        requests.post(
            f"{REST}/results",
            headers=H,
            json={
                "submission_id": sub["id"],
                "model_id": sub["model_id"],
                "model_revision": sub["model_revision"],
                "benchmark_id": bench["id"],
                "benchmark_version": bench["version"],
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
                "worker_version": WORKER_VERSION,
                "architecture": "conformer-streaming",
                "decoder_type": "transducer",
                "model_params": sub.get("model_params"),
                "gpu_name": (
                    torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else "cpu"
                ),
                "peak_vram_mb": (
                    round(torch.cuda.max_memory_allocated() / 1e6)
                    if torch.cuda.is_available()
                    else None
                ),
            },
            timeout=30,
        ).raise_for_status()

        requests.patch(
            f"{REST}/submissions",
            headers=H,
            params={"id": f"eq.{sub['id']}"},
            json={"status": "done", "finished_at": now()},
            timeout=30,
        )
    except Exception as exc:  # noqa: BLE001 — tout échec doit être visible
        log(f"✘ échec : {type(exc).__name__}: {str(exc)[:200]}")
        requests.patch(
            f"{REST}/submissions",
            headers=H,
            params={"id": f"eq.{sub['id']}"},
            json={
                "status": "failed",
                "error_message": f"{type(exc).__name__}: {exc}",
                "finished_at": now(),
            },
            timeout=30,
        )


def main() -> int:
    if not SUPABASE_URL or not SECRET_KEY:
        sys.exit("SUPABASE_URL et SUPABASE_SECRET_KEY sont requis")
    log(f"FonBench stream_eval {WORKER_VERSION}")
    bench = get_benchmark()
    subs = pending_streaming_submissions()
    if not subs:
        log("aucune soumission streaming en attente")
        return 0
    log(f"{len(subs)} modèle(s) streaming à évaluer")
    for sub in subs:
        evaluate(sub, bench)
    log("terminé.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
