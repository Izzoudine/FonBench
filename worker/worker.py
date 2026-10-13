"""FonBench — worker d'évaluation.

Boucle : réclame une soumission `queued` dans Supabase, télécharge le modèle
(révision figée) et le benchmark (révision figée), transcrit, calcule WER/CER
via fonbench_eval, écrit le résultat, marque `done` (ou `failed`).

Variables d'environnement (chargées aussi depuis ../.env si présent) :
  SUPABASE_URL / NEXT_PUBLIC_SUPABASE_URL   URL du projet
  SUPABASE_SECRET_KEY                        clé service
  HF_TOKEN                                   token HF lecture (benchmarks)
  BATCH_SIZE      taille de batch d'inférence (défaut 8)
  MAX_UTTERANCES  limite d'énoncés — pour les tests uniquement (défaut : tout)
  POLL_SECONDS    intervalle entre deux vérifications de la file (défaut 30)
  RUN_ONCE=1      vider la file puis s'arrêter (mode job/cron)

Usage :  python worker.py            # boucle
         RUN_ONCE=1 python worker.py # un passage
"""

from __future__ import annotations

import datetime
import os
import sys
import time
import traceback

import requests

# fonbench_eval.py vit dans ../eval (monorepo) ou à côté (déploiement).
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
sys.path.insert(0, os.path.dirname(__file__))
from audio_io import decode_audio  # noqa: E402  (partagé avec l'entraînement)
from fonbench_eval import FONBENCH_EVAL_VERSION, compute_metrics  # noqa: E402

WORKER_VERSION = f"worker-0.1.0/eval-{FONBENCH_EVAL_VERSION}"

# --- config ------------------------------------------------------------

def _load_dotenv() -> None:
    """Charge ../.env (clé=valeur) sans dépendance externe."""
    path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

SUPABASE_URL = (
    os.environ.get("SUPABASE_URL")
    or os.environ.get("NEXT_PUBLIC_SUPABASE_URL")
    or ""
).rstrip("/")
SECRET_KEY = os.environ.get("SUPABASE_SECRET_KEY", "")
HF_TOKEN = os.environ.get("HF_TOKEN") or None
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))
MAX_UTTERANCES = int(os.environ.get("MAX_UTTERANCES", "0"))  # 0 = tout
POLL_SECONDS = int(os.environ.get("POLL_SECONDS", "30"))
RUN_ONCE = os.environ.get("RUN_ONCE") == "1"

if not SUPABASE_URL or not SECRET_KEY:
    sys.exit("SUPABASE_URL et SUPABASE_SECRET_KEY sont requis")

REST = f"{SUPABASE_URL}/rest/v1"
HEADERS = {
    "apikey": SECRET_KEY,
    "Authorization": f"Bearer {SECRET_KEY}",
    "Content-Type": "application/json",
}


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def log(msg: str) -> None:
    print(f"[{_now()}] {msg}", flush=True)


# --- accès Supabase ----------------------------------------------------

def requeue_stale(hours: int = 3) -> None:
    """Remet en file les évaluations bloquées en `running` (worker mort).

    Sans ça, l'index de déduplication garderait la paire (modèle, benchmark)
    verrouillée indéfiniment. Le seuil doit rester supérieur à la plus longue
    évaluation réelle pour ne jamais voler le travail d'un worker actif.
    """
    cutoff = (
        datetime.datetime.now(datetime.timezone.utc)
        - datetime.timedelta(hours=hours)
    ).isoformat()
    try:
        r = requests.patch(
            f"{REST}/submissions",
            headers={**HEADERS, "Prefer": "return=representation"},
            params={"status": "eq.running", "started_at": f"lt.{cutoff}"},
            json={"status": "queued", "started_at": None},
            timeout=30,
        )
        r.raise_for_status()
        for row in r.json():
            log(f"↻ remise en file (bloquée > {hours} h) : {row['model_id']}")
    except Exception as exc:  # noqa: BLE001 — ne doit jamais tuer le worker
        log(f"⚠ requeue_stale : {type(exc).__name__}")


def claim_next_submission() -> dict | None:
    """Prend la plus ancienne soumission queued (passage atomique en running)."""
    r = requests.get(
        f"{REST}/submissions",
        headers=HEADERS,
        params={
            "status": "eq.queued",
            "order": "created_at.asc",
            "limit": "1",
            "select": "*",
        },
        timeout=30,
    )
    r.raise_for_status()
    rows = r.json()
    if not rows:
        return None

    sub = rows[0]
    r = requests.patch(
        f"{REST}/submissions",
        headers={**HEADERS, "Prefer": "return=representation"},
        params={"id": f"eq.{sub['id']}", "status": "eq.queued"},
        json={"status": "running", "started_at": _now()},
        timeout=30,
    )
    r.raise_for_status()
    claimed = r.json()
    return claimed[0] if claimed else None  # None = pris par un autre worker


def get_benchmark(benchmark_id: str) -> dict:
    r = requests.get(
        f"{REST}/benchmarks",
        headers=HEADERS,
        params={"id": f"eq.{benchmark_id}", "select": "*"},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()[0]


def get_secret_token(submission_id: str) -> str | None:
    r = requests.get(
        f"{REST}/submission_secrets",
        headers=HEADERS,
        params={"submission_id": f"eq.{submission_id}", "select": "hf_token"},
        timeout=30,
    )
    r.raise_for_status()
    rows = r.json()
    return rows[0]["hf_token"] if rows else None


def delete_secret(submission_id: str) -> None:
    requests.delete(
        f"{REST}/submission_secrets",
        headers=HEADERS,
        params={"submission_id": f"eq.{submission_id}"},
        timeout=30,
    )


def finish(submission_id: str, status: str, error: str | None = None) -> None:
    requests.patch(
        f"{REST}/submissions",
        headers=HEADERS,
        params={"id": f"eq.{submission_id}"},
        json={
            "status": status,
            "error_message": (error or "")[:500] or None,
            "finished_at": _now(),
        },
        timeout=30,
    ).raise_for_status()


def decoder_type_of(model_class_name: str) -> str | None:
    """Déduit le type de décodage du nom de la classe transformers chargée."""
    if model_class_name.endswith("ForCTC"):
        return "ctc"
    if model_class_name.endswith(("ForConditionalGeneration", "ForSpeechSeq2Seq")):
        return "encoder-decoder"
    if "Transducer" in model_class_name or model_class_name.endswith("ForTDT"):
        return "transducer"
    return None


def insert_result(sub: dict, metrics: dict, eval_seconds: float, extra: dict) -> None:
    requests.post(
        f"{REST}/results",
        headers=HEADERS,
        json={
            "submission_id": sub["id"],
            "model_id": sub["model_id"],
            "model_revision": sub["model_revision"],
            "benchmark_id": sub["benchmark_id"],
            "benchmark_version": sub["benchmark_version"],
            # qualité
            "wer": metrics["wer"],
            "cer": metrics["cer"],
            "mer": metrics.get("mer"),
            "wil": metrics.get("wil"),
            # segmentale (dé-tonalisée) — colonnes existantes wer_notone/cer_notone
            "wer_notone": metrics.get("wer_seg"),
            "cer_notone": metrics.get("cer_seg"),
            # tonale + phare
            "wer_ton": metrics.get("wer_ton"),
            "twer": metrics.get("twer"),
            # efficience
            "rtf": extra.get("rtf"),
            "rtfx": extra.get("rtfx"),
            "gpu_name": extra.get("gpu_name"),
            "peak_vram_mb": extra.get("peak_vram_mb"),
            "eval_seconds": round(eval_seconds, 1),
            "worker_version": WORKER_VERSION,
            "architecture": extra.get("architecture"),
            "decoder_type": extra.get("decoder"),
            "model_params": sub.get("model_params"),
        },
        timeout=30,
    ).raise_for_status()


# --- évaluation --------------------------------------------------------

TEXT_COLUMNS = ["text", "sentence", "transcription", "transcript", "normalized_text"]


def detect_framework(model_id: str, token: str | None) -> str:
    """Framework du dépôt HF : 'speechbrain' ou 'transformers' (défaut)."""
    try:
        r = requests.get(
            f"https://huggingface.co/api/models/{model_id}",
            headers={"Authorization": f"Bearer {token}"} if token else {},
            timeout=20,
        )
        r.raise_for_status()
        return "speechbrain" if r.json().get("library_name") == "speechbrain" else "transformers"
    except Exception:
        return "transformers"


def repair_repo_layout(model_id: str, revision: str, token: str | None) -> str | None:
    """Répare un dépôt dont le fichier de poids porte un nom non standard.

    `transformers` cherche `model.safetensors` (ou l'index shardé). Certains
    dépôts publient par ex. `model-001.safetensors`, ce qui rend le modèle
    inchargeable. On télécharge le dépôt et on crée le nom attendu.
    Renvoie le chemin local, ou None si ce n'est pas le problème.
    """
    import glob
    import os
    import shutil

    from huggingface_hub import snapshot_download

    try:
        local = snapshot_download(model_id, revision=revision, token=token)
    except Exception:  # noqa: BLE001
        return None

    expected = os.path.join(local, "model.safetensors")
    if os.path.exists(expected) or glob.glob(os.path.join(local, "*.index.json")):
        return None  # nom déjà correct : le problème est ailleurs

    candidates = sorted(glob.glob(os.path.join(local, "*.safetensors")))
    if len(candidates) != 1:
        return None

    # Le cache HF est en lecture seule : on travaille dans une copie.
    workdir = f"/tmp/repair_{model_id.replace('/', '_')}"
    os.makedirs(workdir, exist_ok=True)
    for path in glob.glob(os.path.join(local, "*")):
        if os.path.isfile(path):
            dest = os.path.join(workdir, os.path.basename(path))
            if not os.path.exists(dest):
                shutil.copy(path, dest)
    src = os.path.join(workdir, os.path.basename(candidates[0]))
    dest = os.path.join(workdir, "model.safetensors")
    if os.path.exists(src) and not os.path.exists(dest):
        os.rename(src, dest)
    return workdir


def _install_speechbrain_shims() -> None:
    """Rétablit les chemins de modules SpeechBrain supprimés.

    Certains dépôts publiés avant SpeechBrain 1.0 référencent
    `speechbrain.lobes.models.huggingface_wav2vec.HuggingFaceWav2Vec2`,
    classe déplacée depuis. On recrée l'ancien module comme alias.
    """
    import sys
    import types

    name = "speechbrain.lobes.models.huggingface_wav2vec"
    if name in sys.modules:
        return
    try:
        from speechbrain.lobes.models.huggingface_transformers.wav2vec2 import (
            Wav2Vec2,
        )
    except Exception:  # noqa: BLE001 — shim best-effort
        return
    shim = types.ModuleType(name)
    shim.HuggingFaceWav2Vec2 = Wav2Vec2  # type: ignore[attr-defined]
    sys.modules[name] = shim


def _transcribe_streaming(model, arrays: list) -> list[str]:
    """StreamingASR n'expose pas transcribe_batch : on passe par des WAV."""
    import os
    import tempfile

    import soundfile as sf

    hyps: list[str] = []
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for i, arr in enumerate(arrays):
            path = os.path.join(tmp, "u.wav")
            sf.write(path, arr, 16000)
            hyps.append(str(model.transcribe_file(path)))
            if (i + 1) % 100 == 0:
                log(f"  {i + 1}/{len(arrays)} transcrits "
                    f"({time.time() - started:.0f}s)")
    return hyps


def transcribe_speechbrain(model_id: str, arrays: list, device: str) -> list[str]:
    """Transcrit avec SpeechBrain (Encoder / EncoderDecoder / Streaming)."""
    import torch
    from speechbrain.inference.ASR import (
        EncoderASR,
        EncoderDecoderASR,
        StreamingASR,
    )

    _install_speechbrain_shims()

    savedir = f"/tmp/sb_{model_id.replace('/', '_')}"
    model = None
    last_error = None
    for cls in (EncoderASR, EncoderDecoderASR, StreamingASR):
        try:
            model = cls.from_hparams(
                source=model_id, savedir=savedir,
                run_opts={"device": device},
            )
            log(f"  SpeechBrain chargé via {cls.__name__}")
            break
        except Exception as e:  # noqa: BLE001 — on essaie la classe suivante
            last_error = f"{cls.__name__}: {type(e).__name__}: {e}"
            log(f"  {cls.__name__} : {type(e).__name__} — essai suivant")
    if model is None:
        raise RuntimeError(f"chargement SpeechBrain impossible — {last_error}")

    # Les modèles streaming n'ont pas d'API par lots.
    if isinstance(model, StreamingASR):
        return _transcribe_streaming(model, arrays)

    hyps: list[str] = []
    started = time.time()
    # Batch par lots homogènes : SpeechBrain veut (batch, temps) + longueurs
    # relatives ; on trie par durée pour limiter le padding.
    order = sorted(range(len(arrays)), key=lambda i: len(arrays[i]))
    results: dict[int, str] = {}
    bs = max(1, BATCH_SIZE // 2)
    for start in range(0, len(order), bs):
        idxs = order[start:start + bs]
        batch = [torch.from_numpy(arrays[i]) for i in idxs]
        maxlen = max(len(b) for b in batch)
        padded = torch.zeros(len(batch), maxlen)
        lens = torch.zeros(len(batch))
        for k, b in enumerate(batch):
            padded[k, : len(b)] = b
            lens[k] = len(b) / maxlen
        with torch.no_grad():
            texts, _ = model.transcribe_batch(padded.to(device), lens.to(device))
        for k, i in enumerate(idxs):
            results[i] = texts[k] if isinstance(texts[k], str) else " ".join(texts[k])
        if (start + bs) % 100 < bs:
            log(f"  {min(start + bs, len(order))}/{len(order)} transcrits "
                f"({time.time() - started:.0f}s)")
    hyps = [results[i] for i in range(len(arrays))]
    return hyps


def evaluate(
    sub: dict, benchmark: dict, model_token: str | None
) -> tuple[dict, float, float | None, str | None, str | None]:
    import torch
    from datasets import Audio, load_dataset
    from transformers import pipeline
    from transformers.pipelines.pt_utils import KeyDataset

    device = 0 if torch.cuda.is_available() else -1
    framework = detect_framework(sub["model_id"], model_token or HF_TOKEN)
    log(f"  chargement du modèle {sub['model_id']}@{sub['model_revision'][:8]} "
        f"(device={'cuda' if device == 0 else 'cpu'}, framework={framework})")

    asr = None
    if framework == "transformers":
        common = {
            "token": model_token or HF_TOKEN,
            # jamais de code arbitraire des dépôts soumis
            "trust_remote_code": False,
            "device": device,
        }
        try:
            asr = pipeline(
                "automatic-speech-recognition",
                model=sub["model_id"],
                revision=sub["model_revision"],
                **common,
            )
        except Exception as exc:  # noqa: BLE001 — tentative de réparation
            local = repair_repo_layout(
                sub["model_id"], sub["model_revision"], model_token or HF_TOKEN
            )
            if local is None:
                raise
            log(f"  dépôt réparé localement ({type(exc).__name__}) → {local}")
            asr = pipeline("automatic-speech-recognition", model=local, **common)

        # MMS multilingue : activer l'adaptateur de langue fongbe ('fon').
        # Sans ça, mms-1b-all transcrirait en anglais (langue par défaut).
        # Ne concerne que les tokenizers MMS (méthode set_target_lang) ; les
        # modèles MMS déjà fine-tunés/fusionnés n'en ont pas → inchangé.
        if hasattr(asr.tokenizer, "set_target_lang"):
            try:
                asr.model.load_adapter("fon")
                asr.tokenizer.set_target_lang("fon")
                log("  adaptateur MMS 'fon' activé")
            except Exception as e:
                log(f"  ⚠ adaptateur 'fon' indisponible ({type(e).__name__}) "
                    "— modèle utilisé tel quel")

    dataset_id = benchmark["hf_dataset_id"]
    log(f"  chargement du benchmark {dataset_id}"
        f"@{benchmark['hf_revision'][:8]} split={benchmark['hf_split']}")
    if dataset_id.startswith("/"):
        # Benchmark matérialisé localement (jeu de test dérivé d'un corpus
        # trop volumineux pour être stocké, ou non publiable sur le Hub).
        ds = load_dataset(
            "parquet",
            data_files=os.path.join(dataset_id, "*.parquet"),
            split="train",
        )
    else:
        ds = load_dataset(
            dataset_id,
            benchmark.get("hf_config") or None,
            revision=benchmark["hf_revision"],
            split=benchmark["hf_split"],
            token=HF_TOKEN,
        )

    audio_col = "audio" if "audio" in ds.column_names else ds.column_names[0]
    text_col = next((c for c in TEXT_COLUMNS if c in ds.column_names), None)
    if text_col is None:
        raise RuntimeError(
            f"colonne de transcription introuvable parmi {ds.column_names}"
        )
    # decode=False : on récupère les octets bruts et on décode nous-mêmes,
    # car soundfile ne gère pas tous les conteneurs (WebM, Opus… fréquents
    # dans les datasets enregistrés via navigateur). PyAV embarque ffmpeg.
    ds = ds.cast_column(audio_col, Audio(decode=False))

    # Sous-ensemble figé du benchmark : shuffle à graine fixe + sélection.
    # Reproductible tant que (révision du dataset, graine, taille) sont
    # inchangés — c'est ce qui rend le score comparable dans le temps.
    sample_size = benchmark.get("sample_size")
    if sample_size and sample_size < len(ds):
        seed = benchmark.get("sample_seed") or 42
        ds = ds.shuffle(seed=seed).select(range(sample_size))
        log(f"  sous-ensemble fixe : {len(ds)} énoncés (graine {seed})")

    if MAX_UTTERANCES > 0:
        ds = ds.select(range(min(MAX_UTTERANCES, len(ds))))
        log(f"  ⚠ mode test : limité à {len(ds)} énoncés")

    references = list(ds[text_col])

    # Générateur d'entrées : décode chaque audio en 16 kHz mono float32,
    # quel que soit le conteneur. Accumule la durée audio réellement traitée
    # (pour le RTFx, plus fiable que la durée nominale du benchmark).
    audio = {"seconds": 0.0}

    def make_inputs():
        audio["seconds"] = 0.0
        for row in ds:
            arr = decode_audio(row[audio_col])
            audio["seconds"] += len(arr) / 16000
            yield {"raw": arr, "sampling_rate": 16000}

    # Whisper ne traite que 30 s d'audio à la fois : le mode « chunké » est
    # obligatoire, sinon tout énoncé plus long fait planter le pipeline.
    call_kwargs: dict = {}
    if asr is not None and getattr(asr.model.config, "model_type", "") == "whisper":
        call_kwargs["chunk_length_s"] = 30

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if framework == "speechbrain":
        # SpeechBrain veut les tableaux en mémoire (pas de générateur).
        arrays = [decode_audio(ds[i][audio_col]) for i in range(len(ds))]
        audio["seconds"] = sum(len(a) / 16000 for a in arrays)
        started = time.time()
        hypotheses = transcribe_speechbrain(
            sub["model_id"], arrays, "cuda" if device == 0 else "cpu"
        )
    else:
        # OOM → on réessaie avec un batch plus petit (énoncés longs possibles)
        batch_size = BATCH_SIZE
        while True:
            try:
                hypotheses = []
                started = time.time()
                for out in asr(make_inputs(), batch_size=batch_size, **call_kwargs):
                    hypotheses.append(out["text"] if isinstance(out, dict) else str(out))
                    if len(hypotheses) % 100 == 0:
                        log(f"  {len(hypotheses)}/{len(ds)} transcrits "
                            f"({time.time() - started:.0f}s)")
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size <= 1:
                    raise
                batch_size = max(1, batch_size // 4)
                log(f"  ⚠ mémoire GPU saturée — nouvelle tentative avec "
                    f"batch_size={batch_size}")
    eval_seconds = time.time() - started

    metrics = compute_metrics(references, hypotheses)

    # RTFx = durée audio / temps de traitement (plus haut = plus rapide).
    rtfx = round(audio["seconds"] / eval_seconds, 2) if eval_seconds > 0 else None
    extra = {
        "rtfx": rtfx,
        "rtf": round(1 / rtfx, 4) if rtfx else None,
        "architecture": (getattr(asr.model.config, "model_type", None)
                         if asr is not None else "speechbrain"),
        "decoder": (decoder_type_of(type(asr.model).__name__)
                    if asr is not None else "ctc"),
        "gpu_name": (torch.cuda.get_device_name(0)
                     if torch.cuda.is_available() else "cpu"),
        "peak_vram_mb": (round(torch.cuda.max_memory_allocated() / 1e6)
                         if torch.cuda.is_available() else None),
    }
    return metrics, eval_seconds, extra


def free_disk_gb(path: str = "/root") -> float:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 1e9


def free_space_if_needed(min_gb: float = 15.0) -> None:
    """Purge le cache Hugging Face quand le disque devient critique.

    Chaque modèle évalué laisse 1 à 4 Go dans le cache ; sur une file de
    plusieurs dizaines de modèles le disque sature (constaté 3 fois, avec
    des échecs « No space left on device »). Les modèles sont
    re-téléchargeables : leur cache est jetable, contrairement aux
    benchmarks locaux et aux modèles entraînés.
    """
    import shutil

    if free_disk_gb() >= min_gb:
        return

    hub = os.path.expanduser("~/.cache/huggingface/hub")
    datasets_cache = os.path.expanduser("~/.cache/huggingface/datasets")
    log(f"⚠ disque bas ({free_disk_gb():.0f} Go) — purge du cache HF")

    shutil.rmtree(datasets_cache, ignore_errors=True)
    if os.path.isdir(hub):
        entries = []
        for name in os.listdir(hub):
            path = os.path.join(hub, name)
            if not name.startswith("models--"):
                continue  # on ne touche pas aux datasets épinglés
            try:
                size = sum(
                    os.path.getsize(os.path.join(dp, f))
                    for dp, _, fs in os.walk(path) for f in fs
                )
                entries.append((os.path.getatime(path), size, path))
            except OSError:
                continue
        # Les moins récemment utilisés d'abord.
        for _, size, path in sorted(entries):
            if free_disk_gb() >= min_gb * 2:
                break
            shutil.rmtree(path, ignore_errors=True)
            log(f"   purgé {os.path.basename(path)} ({size / 1e9:.1f} Go)")
    log(f"   disque libre : {free_disk_gb():.0f} Go")


def process_one() -> bool:
    """Traite une soumission. Renvoie False si la file est vide."""
    sub = claim_next_submission()
    if sub is None:
        return False

    free_space_if_needed()
    log(f"▶ éval {sub['model_id']} sur {sub['benchmark_id']} (id={sub['id'][:8]})")
    model_token = get_secret_token(sub["id"])
    try:
        benchmark = get_benchmark(sub["benchmark_id"])
        if benchmark.get("accepts_submissions") is False:   # benchmarks JML v2.1 : résultats importés (protocole JML)
            raise RuntimeError("benchmark fermé aux soumissions : résultats importés, évaluation faite par JML")
        metrics, eval_seconds, extra = evaluate(sub, benchmark, model_token)
        insert_result(sub, metrics, eval_seconds, extra)
        finish(sub["id"], "done")
        twer = metrics.get("twer")
        twer_txt = f" T-WER={twer:.2%}" if twer is not None else ""
        log(f"✔ terminé : WER={metrics['wer']:.2%} CER={metrics['cer']:.2%} "
            f"WER_seg={metrics['wer_seg']:.2%}{twer_txt} en {eval_seconds:.0f}s")
    except Exception as exc:  # noqa: BLE001 — tout échec doit marquer failed
        log(f"✘ échec : {exc}")
        traceback.print_exc()
        finish(sub["id"], "failed", f"{type(exc).__name__}: {exc}")
    finally:
        model_token = None
        delete_secret(sub["id"])  # le token ne survit jamais à l'évaluation
        # Libère la VRAM avant l'évaluation suivante
        import gc

        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    return True


def main() -> None:
    log(f"FonBench worker {WORKER_VERSION} — file: {SUPABASE_URL}")
    requeue_stale()  # auto-réparation au démarrage (worker précédent mort)
    last_sweep = time.time()
    while True:
        try:
            busy = process_one()
        except Exception as exc:  # erreur d'infra (réseau…) : on réessaie
            log(f"erreur de boucle : {exc}")
            busy = False
        if not busy:
            if RUN_ONCE:
                log("file vide — arrêt (RUN_ONCE)")
                return
            # Balayage périodique : une évaluation interrompue APRÈS le
            # démarrage (worker redémarré en plein travail) resterait sinon
            # bloquée en `running` indéfiniment — cas déjà rencontré.
            if time.time() - last_sweep > 3600:
                requeue_stale()
                last_sweep = time.time()
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
