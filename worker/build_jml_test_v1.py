"""Construit le jeu de test JML v1.0 en local, à partir du corpus brut.

Le manifeste `JMLdata/fon-split-v1.0/test.jsonl` ne contient que des IDs ;
l'audio vit dans `JMLdata/fon-dataset-raw` (~74 Go, trop gros pour le disque).
On le parcourt donc en streaming et on ne matérialise que les énoncés du test
(~5 h d'audio, quelques centaines de Mo).

Pourquoi ce jeu de test remplace l'ancien benchmark JML :
  · locuteurs disjoints du train (aucune voix apprise)
  · non-contamination du texte (transcrit après le gel du normalisateur)
  · l'ancien benchmark partageait 83 % de ses énoncés avec le train v1.0,
    ce qui aurait invalidé tout score de modèle fine-tuné dessus.

Sortie : /root/data/jml-test-v1/ (parquet) — chemin utilisé par le benchmark.
"""

from __future__ import annotations

import json
import os
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download

HF_TOKEN = os.environ.get("HF_TOKEN")
OUT_DIR = os.environ.get("OUT_DIR", "/root/data/jml-test-v1")
SPLIT_REPO = "JMLdata/fon-split-v1.0"
RAW_REPO = "JMLdata/fon-dataset-raw"
SPLIT_FILE = os.environ.get("SPLIT_FILE", "test.jsonl")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wanted_ids() -> dict[str, dict]:
    path = hf_hub_download(
        SPLIT_REPO, SPLIT_FILE, repo_type="dataset", token=HF_TOKEN
    )
    wanted = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                wanted[row["id"]] = row
    return wanted


def main() -> int:
    wanted = wanted_ids()
    total_h = sum(float(r.get("duration") or 0) for r in wanted.values()) / 3600
    log(f"manifeste {SPLIT_FILE} : {len(wanted)} énoncés ({total_h:.2f} h)")

    ds = load_dataset(RAW_REPO, split="train", streaming=True, token=HF_TOKEN)
    ds = ds.cast_column("audio", Audio(decode=False))

    os.makedirs(OUT_DIR, exist_ok=True)
    prefix = SPLIT_FILE.replace(".jsonl", "")

    def flush(buffer: list[dict], shard: int) -> None:
        """Écrit un lot sur disque : le train (93 h) ne tient pas en RAM."""
        table = pa.table({
            "id": [r["id"] for r in buffer],
            # Struct compatible avec la feature Audio de `datasets`
            "audio": [{"bytes": r["audio"], "path": f"{r['id']}.flac"}
                      for r in buffer],
            "transcription": [r["transcription"] for r in buffer],
            "duration_sec": [r["duration_sec"] for r in buffer],
            "recorded_by": [r["recorded_by"] for r in buffer],
            "transcribed_by": [r["transcribed_by"] for r in buffer],
        })
        out = os.path.join(OUT_DIR, f"{prefix}-{shard:05d}.parquet")
        pq.write_table(table, out)
        log(f"  → écrit {os.path.basename(out)} "
            f"({os.path.getsize(out) / 1e6:.0f} Mo, {len(buffer)} énoncés)")

    SHARD_SIZE = 2000
    buffer: list[dict] = []
    found_ids: set[str] = set()
    shard = seen = 0
    started = time.time()

    for row in ds:
        seen += 1
        rid = row.get("id")
        if rid in wanted and rid not in found_ids:
            found_ids.add(rid)
            buffer.append({
                "id": rid,
                "audio": row["audio"]["bytes"],
                "transcription": row["transcription"],
                "duration_sec": row.get("duration_sec"),
                "recorded_by": row.get("recorded_by"),
                "transcribed_by": row.get("transcribed_by"),
            })
            if len(buffer) >= SHARD_SIZE:
                flush(buffer, shard)
                buffer, shard = [], shard + 1
            if len(found_ids) % 250 == 0:
                log(f"  {len(found_ids)}/{len(wanted)} trouvés "
                    f"({seen} parcourus, {time.time() - started:.0f}s)")
            if len(found_ids) == len(wanted):
                log("  tous les énoncés trouvés — arrêt anticipé du parcours")
                break
        elif seen % 20000 == 0:
            log(f"  … {seen} parcourus, {len(found_ids)} trouvés "
                f"({time.time() - started:.0f}s)")

    if buffer:
        flush(buffer, shard)

    log(f"extraction terminée : {len(found_ids)}/{len(wanted)} "
        f"en {time.time() - started:.0f}s")
    missing = set(wanted) - found_ids
    if missing:
        log(f"⚠ {len(missing)} énoncés introuvables dans le corpus brut")
    return 0


if __name__ == "__main__":
    sys.exit(main())
