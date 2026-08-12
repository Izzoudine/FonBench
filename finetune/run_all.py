"""FonBench — campagne de fine-tuning autonome.

Enchaîne, sans surveillance :
  1. attente de la fin de l'extraction des splits
  2. création du benchmark `jml-test-v1` (jeu propre, locuteurs disjoints)
  3. pour chaque modèle de base : fine-tuning 30 h → évaluation → publication

Conçu pour tourner la nuit : un modèle qui échoue n'interrompt pas les
suivants, chaque étape est journalisée, et les checkpoints intermédiaires
sont purgés pour tenir dans l'espace disque.

    setsid nohup python finetune/run_all.py > /root/night.log 2>&1 &
"""

from __future__ import annotations

import datetime
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

SUPABASE_URL = (os.environ.get("SUPABASE_URL") or "").rstrip("/")
SECRET_KEY = os.environ.get("SUPABASE_SECRET_KEY", "")
REST = f"{SUPABASE_URL}/rest/v1"
H = {
    "apikey": SECRET_KEY,
    "Authorization": f"Bearer {SECRET_KEY}",
    "Content-Type": "application/json",
}

DATA_ROOT = os.environ.get("OUT_ROOT", "/root/data")
TRAIN_DIR = f"{DATA_ROOT}/jml-train-v1"
DEV_DIR = f"{DATA_ROOT}/jml-dev-v1"
TEST_DIR = f"{DATA_ROOT}/jml-test-v1"
HOURS = float(os.environ.get("HOURS", "30"))
EPOCHS = float(os.environ.get("EPOCHS", "3"))
BENCH_ID = "jml-test-v1"

# Modèles de base à fine-tuner, du plus prometteur au plus coûteux.
# Ce sont ceux qui n'ont PAS de tête ASR : inutilisables en zero-shot,
# ils ne prennent leur sens qu'une fois fine-tunés.
# (modèle, batch, accumulation, learning rate)
# Le LR n'est PAS universel : 3e-4 convient à wav2vec2/MMS mais fait diverger
# HuBERT et w2v-BERT — leur perte reste bloquée à sa valeur initiale (constaté :
# 6,4 et 11,9 contre 1,1 pour xlsr-53 qui converge). Ces deux-là veulent 10× moins.
BASES = [
    ("facebook/mms-300m", 8, 2, 3e-4),          # base des MMS
    ("facebook/wav2vec2-large-xlsr-53", 8, 2, 3e-4),  # base de fonxlsr
    ("facebook/w2v-bert-2.0", 4, 4, 3e-5),      # base de Zelyanoth
    ("ajesujoba/AfriHuBERT", 8, 2, 3e-5),       # spécialisé langues africaines
]


def log(msg: str) -> None:
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


def wait_for_extraction(timeout_h: float = 4.0) -> bool:
    """Attend que les 3 splits soient extraits (le train est le plus long)."""
    manifest_counts = {"train": 44225, "dev": 1392, "test": 2555}
    deadline = time.time() + timeout_h * 3600
    while time.time() < deadline:
        running = subprocess.run(
            ["pgrep", "-f", "build_jml_splits"], capture_output=True
        ).returncode == 0
        n_test = len(glob.glob(f"{TEST_DIR}/*.parquet"))
        n_train = len(glob.glob(f"{TRAIN_DIR}/*.parquet"))
        if not running and n_test and n_train:
            log(f"extraction terminée ({n_train} shards train, {n_test} test)")
            return True
        if not running and not n_test:
            log("⚠ l'extraction n'est plus active mais le test est vide")
            return False
        log(f"  extraction en cours… train={n_train} shards, test={n_test}")
        time.sleep(300)
    log("⚠ délai d'attente dépassé pour l'extraction")
    return False


def ensure_benchmark() -> dict:
    """Crée (ou récupère) le benchmark du jeu de test propre."""
    r = requests.get(
        f"{REST}/benchmarks", headers=H,
        params={"id": f"eq.{BENCH_ID}", "select": "*"}, timeout=30,
    )
    r.raise_for_status()
    if r.json():
        log(f"benchmark {BENCH_ID} déjà présent")
        return r.json()[0]

    payload = {
        "id": BENCH_ID,
        "name": "JML Fon test v1.0",
        "description": (
            "Jeu de test officiel du split fon-split-v1.0 : 2 555 énoncés "
            "(4,98 h, 45 locuteurs). Locuteurs disjoints du train et "
            "transcriptions postérieures au gel du normalisateur — aucun "
            "modèle entraîné sur ce corpus ne peut l'avoir vu. Remplace "
            "l'ancien benchmark JML, dont 83 % des énoncés figuraient dans "
            "le train."
        ),
        "hf_dataset_id": TEST_DIR,       # chemin local (token HF en lecture seule)
        "hf_revision": "fon-split-v1.0",
        "hf_split": "test",
        "version": 1,
        "num_utterances": 2555,
        "duration_hours": 4.98,
        "license": None,
        "is_private": True,
        "is_active": True,
    }
    r = requests.post(
        f"{REST}/benchmarks", headers={**H, "Prefer": "return=representation"},
        json=payload, timeout=30,
    )
    r.raise_for_status()
    log(f"benchmark {BENCH_ID} créé")
    return r.json()[0]


def train_one(base: str, batch: int, accum: int, lr: float) -> str | None:
    """Lance le fine-tuning ; renvoie le dossier du modèle ou None."""
    name = f"{base.split('/')[-1]}-fon-{int(HOURS)}h"
    outdir = os.path.join(ROOT, "runs", name)
    if os.path.exists(os.path.join(outdir, "model.safetensors")):
        log(f"  {name} déjà entraîné — on saute")
        return outdir

    cmd = [
        sys.executable, os.path.join(HERE, "train_ctc.py"),
        "--base", base, "--hours", str(HOURS), "--epochs", str(EPOCHS),
        "--batch", str(batch), "--grad-accum", str(accum),
        "--lr", str(lr), "--name", name,
    ]
    log(f"  entraînement : {' '.join(cmd[2:])}")
    started = time.time()
    # Journal dédié par modèle : `capture_output` masquerait la progression
    # jusqu'à la fin, ce qui rend une campagne de plusieurs heures aveugle.
    train_log = os.path.join(ROOT, "runs", f"{name}.log")
    with open(train_log, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                              text=True)
    if proc.returncode != 0:
        with open(train_log, encoding="utf-8") as fh:
            tail = fh.read()[-1500:]
        log(f"  ✘ échec de l'entraînement ({proc.returncode}) — {train_log}\n{tail}")
        return None
    log(f"  ✔ entraîné en {(time.time() - started) / 60:.0f} min ({train_log})")
    return outdir


def cleanup_checkpoints(outdir: str) -> None:
    """Supprime les checkpoints intermédiaires (plusieurs Go chacun)."""
    for ckpt in glob.glob(os.path.join(outdir, "checkpoint-*")):
        shutil.rmtree(ckpt, ignore_errors=True)


def cleanup_dataset_cache() -> None:
    """Purge le cache Arrow de `datasets` entre deux modèles.

    Le prétraitement matérialise 30 h d'audio en features float32 : ~25-30 Go
    par modèle. Sans purge, le disque sature au 2e ou 3e entraînement (déjà
    constaté : campagne interrompue, disque à 100 %).
    """
    for path in ("/root/.cache/huggingface/datasets", "/tmp/hf_datasets"):
        if os.path.isdir(path):
            size_gb = sum(
                os.path.getsize(os.path.join(dp, f))
                for dp, _, fs in os.walk(path) for f in fs
            ) / 1e9
            shutil.rmtree(path, ignore_errors=True)
            log(f"  cache datasets purgé ({size_gb:.1f} Go)")


def free_disk_gb() -> float:
    st = os.statvfs("/root")
    return st.f_bavail * st.f_frsize / 1e9


def main() -> int:
    log("=== campagne de fine-tuning FonBench ===")
    log(f"    {HOURS} h de données, {EPOCHS} epochs, {len(BASES)} modèles")

    if not wait_for_extraction():
        return 1

    benchmark = ensure_benchmark()

    from eval_local import evaluate_local, publish  # après l'attente

    summary = []
    for base, batch, accum, lr in BASES:
        log(f"▶ {base}  (lr={lr}, disque libre : {free_disk_gb():.0f} Go)")
        cleanup_dataset_cache()  # avant chaque modèle : le cache est jetable
        if free_disk_gb() < 25:
            log("  ✘ espace disque insuffisant (< 25 Go) — modèle ignoré")
            summary.append((base, "disque insuffisant", None))
            continue
        try:
            outdir = train_one(base, batch, accum, lr)
            if outdir is None:
                summary.append((base, "échec entraînement", None))
                continue
            cleanup_checkpoints(outdir)

            model_id = f"fonbench/{os.path.basename(outdir)}"
            log(f"  évaluation sur {BENCH_ID}")
            record = evaluate_local(outdir, benchmark, model_id)
            publish(record)
            twer = record.get("twer")
            log(f"  ✔ WER={record['wer']:.2%} WER_seg={record['wer_notone']:.2%}"
                + (f" T-WER={twer:.2%}" if twer is not None else ""))
            summary.append((base, "ok", record))
        except Exception as exc:  # noqa: BLE001 — un modèle ne doit pas tout stopper
            log(f"  ✘ {type(exc).__name__}: {str(exc)[:300]}")
            summary.append((base, f"échec: {type(exc).__name__}", None))

    log("=== bilan ===")
    for base, status, rec in summary:
        if rec:
            log(f"  {base:42s} T-WER={rec.get('twer')} WER_seg={rec.get('wer_notone')}")
        else:
            log(f"  {base:42s} {status}")
    with open("/root/night_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            [{"base": b, "status": s,
              "twer": (r or {}).get("twer"), "wer_seg": (r or {}).get("wer_notone")}
             for b, s, r in summary],
            f, ensure_ascii=False, indent=2,
        )
    log("campagne terminée.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
