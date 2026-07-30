"""FonBench — évaluation d'OmniASR (Meta), chemin dédié.

OmniASR n'utilise pas `transformers` mais le package `omnilingual-asr`
(fairseq2). Ce script autonome évalue un modèle OmniASR sur les benchmarks
fongbe actifs et écrit les scores directement (hors file de soumissions
classique, pour ne pas interférer avec le worker transformers).

Variables : SUPABASE_URL, SUPABASE_SECRET_KEY, HF_TOKEN.
Optionnelles : OMNIASR_MODEL_ID (défaut facebook/omniASR-CTC-1B),
               OMNIASR_CARD (défaut omniASR_CTC_1B),
               OMNIASR_LANG (défaut fon_Latn), BATCH_SIZE, MAX_UTTERANCES.
"""

from __future__ import annotations

import datetime
import os
import sys
import tempfile

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
sys.path.insert(0, os.path.dirname(__file__))
from fonbench_eval import FONBENCH_EVAL_VERSION, compute_metrics  # noqa: E402


def _load_dotenv() -> None:
    path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()

SUPABASE_URL = (os.environ.get("SUPABASE_URL")
                or os.environ.get("NEXT_PUBLIC_SUPABASE_URL") or "").rstrip("/")
SECRET_KEY = os.environ.get("SUPABASE_SECRET_KEY", "")
HF_TOKEN = os.environ.get("HF_TOKEN") or None
MODEL_ID = os.environ.get("OMNIASR_MODEL_ID", "facebook/omniASR-CTC-1B")
CARD = os.environ.get("OMNIASR_CARD", "omniASR_CTC_1B")
LANG = os.environ.get("OMNIASR_LANG", "fon_Latn")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
MAX_UTTERANCES = int(os.environ.get("MAX_UTTERANCES", "0"))
ADMIN_ID = os.environ.get("ADMIN_ID", "a98d2e97-1328-4750-8c5a-528170ef9cf1")
WORKER_VERSION = f"omniasr-0.1.0/eval-{FONBENCH_EVAL_VERSION}"

if not SUPABASE_URL or not SECRET_KEY:
    sys.exit("SUPABASE_URL et SUPABASE_SECRET_KEY requis")

REST = f"{SUPABASE_URL}/rest/v1"
H = {"apikey": SECRET_KEY, "Authorization": f"Bearer {SECRET_KEY}",
     "Content-Type": "application/json"}


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def log(m: str) -> None:
    print(f"[{now()}] {m}", flush=True)


def resolve_revision() -> str:
    r = requests.get(f"https://huggingface.co/api/models/{MODEL_ID}",
                     headers={"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {},
                     timeout=30)
    r.raise_for_status()
    return r.json()["sha"]


def active_benchmarks() -> list[dict]:
    params = {"is_active": "eq.true", "select": "*"}
    only = os.environ.get("ONLY_BENCHMARK")
    if only:  # restreindre à un seul benchmark (ex. jml-fon)
        params["id"] = f"eq.{only}"
    r = requests.get(f"{REST}/benchmarks", headers=H, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def already_done(model_rev: str, bench: dict) -> bool:
    r = requests.get(f"{REST}/results", headers=H, params={
        "model_id": f"eq.{MODEL_ID}", "model_revision": f"eq.{model_rev}",
        "benchmark_id": f"eq.{bench['id']}",
        "benchmark_version": f"eq.{bench['version']}", "select": "id",
    }, timeout=30)
    r.raise_for_status()
    return bool(r.json())


def decode_to_wav(cell, tmpdir: str, idx: int) -> str:
    import io

    import av
    import numpy as np
    import soundfile as sf

    raw = cell["bytes"] if isinstance(cell, dict) else cell
    with av.open(io.BytesIO(raw)) as container:
        stream = container.streams.audio[0]
        resampler = av.audio.resampler.AudioResampler(
            format="flt", layout="mono", rate=16000)
        chunks: list = []

        def emit(frame):
            res = resampler.resample(frame)
            for rf in res if isinstance(res, list) else ([res] if res else []):
                chunks.append(rf.to_ndarray().reshape(-1))

        for frame in container.decode(stream):
            emit(frame)
        emit(None)
    arr = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(1, "float32")
    path = os.path.join(tmpdir, f"{idx:06d}.wav")
    sf.write(path, arr, 16000)
    return path


def evaluate(pipeline, bench: dict) -> None:
    from datasets import Audio, load_dataset

    model_rev = pipeline._fonbench_rev
    if already_done(model_rev, bench):
        log(f"  {bench['id']} déjà évalué — ignoré")
        return

    # submission (running) pour rattacher le résultat
    sub = requests.post(f"{REST}/submissions",
                        headers={**H, "Prefer": "return=representation"}, json={
        "user_id": ADMIN_ID, "model_id": MODEL_ID, "model_revision": model_rev,
        "benchmark_id": bench["id"], "benchmark_version": bench["version"],
        "status": "running", "started_at": now(),
    }, timeout=30)
    if sub.status_code >= 300:
        log(f"  {bench['id']} : soumission refusée ({sub.status_code}) — ignoré")
        return
    sub_id = sub.json()[0]["id"]

    try:
        log(f"  chargement {bench['hf_dataset_id']}@{bench['hf_revision'][:8]} "
            f"split={bench['hf_split']}")
        ds = load_dataset(bench["hf_dataset_id"], bench.get("hf_config") or None,
                          revision=bench["hf_revision"], split=bench["hf_split"],
                          token=HF_TOKEN)
        audio_col = "audio" if "audio" in ds.column_names else ds.column_names[0]
        text_col = next(c for c in ("text", "sentence", "transcription",
                                    "transcript") if c in ds.column_names)
        ds = ds.cast_column(audio_col, Audio(decode=False))

        size = bench.get("sample_size")
        if size and size < len(ds):
            ds = ds.shuffle(seed=bench.get("sample_seed") or 42).select(range(size))
        if MAX_UTTERANCES:
            ds = ds.select(range(min(MAX_UTTERANCES, len(ds))))

        references = list(ds[text_col])
        started = datetime.datetime.now()

        with tempfile.TemporaryDirectory() as tmp:
            paths = [decode_to_wav(ds[i][audio_col], tmp, i) for i in range(len(ds))]
            log(f"  {len(paths)} audios décodés — transcription OmniASR ({LANG})")
            hyps = pipeline.transcribe(paths, lang=[LANG] * len(paths),
                                       batch_size=BATCH_SIZE)

        eval_seconds = (datetime.datetime.now() - started).total_seconds()
        metrics = compute_metrics(references, [str(h) for h in hyps])
        log(f"  ✔ {bench['id']} : WER={metrics['wer']*100:.2f}% "
            f"CER={metrics['cer']*100:.2f}%")

        requests.post(f"{REST}/results", headers=H, json={
            "submission_id": sub_id, "model_id": MODEL_ID,
            "model_revision": model_rev, "benchmark_id": bench["id"],
            "benchmark_version": bench["version"], "wer": metrics["wer"],
            "cer": metrics["cer"], "mer": metrics.get("mer"),
            "wil": metrics.get("wil"),
            "wer_notone": metrics.get("wer_seg"),
            "cer_notone": metrics.get("cer_seg"),
            "wer_ton": metrics.get("wer_ton"), "twer": metrics.get("twer"),
            "eval_seconds": round(eval_seconds, 1),
            "worker_version": WORKER_VERSION, "architecture": "omniASR",
            "decoder_type": "ctc", "model_params": None,
        }, timeout=30).raise_for_status()
        requests.patch(f"{REST}/submissions", headers=H,
                       params={"id": f"eq.{sub_id}"},
                       json={"status": "done", "finished_at": now()}, timeout=30)
    except Exception as e:
        log(f"  ✘ {bench['id']} échec : {type(e).__name__}: {str(e)[:200]}")
        requests.patch(f"{REST}/submissions", headers=H,
                       params={"id": f"eq.{sub_id}"},
                       json={"status": "failed", "error_message": f"{type(e).__name__}: {e}",
                             "finished_at": now()}, timeout=30)


def main() -> int:
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    log(f"OmniASR {MODEL_ID} (card={CARD}, lang={LANG})")
    rev = resolve_revision()
    pipeline = ASRInferencePipeline(model_card=CARD)
    pipeline._fonbench_rev = rev

    for bench in active_benchmarks():
        evaluate(pipeline, bench)
    log("terminé.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
