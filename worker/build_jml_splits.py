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
SPLIT_REPO = "JMLdata/fon-split-v1.0"
RAW_REPO = "JMLdata/fon-dataset-raw"
# Un ou plusieurs manifestes, extraits en UNE SEULE passe : parcourir les
# 74 Go du corpus brut prend ~1 h, autant ne le faire qu'une fois.
SPLITS = [s.strip() for s in os.environ.get("SPLITS", "test").split(",") if s.strip()]
OUT_ROOT = os.environ.get("OUT_ROOT", "/root/data")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wanted_ids(split: str) -> dict[str, dict]:
    path = hf_hub_download(
        SPLIT_REPO, f"{split}.jsonl", repo_type="dataset", token=HF_TOKEN
    )
    wanted = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                wanted[row["id"]] = row
    return wanted


SHARD_SIZE = 2000


class SplitWriter:
    """Accumule les énoncés d'un split et les écrit par lots."""

    def __init__(self, split: str) -> None:
        self.split = split
        self.wanted = wanted_ids(split)
        self.out_dir = os.path.join(OUT_ROOT, f"jml-{split}-v1")
        os.makedirs(self.out_dir, exist_ok=True)
        self.buffer: list[dict] = []
        self.found: set[str] = set()
        self.shard = 0
        hours = sum(float(r.get("duration") or 0) for r in self.wanted.values()) / 3600
        log(f"  {split}: {len(self.wanted)} énoncés ({hours:.2f} h) → {self.out_dir}")

    def take(self, rid: str, row: dict) -> bool:
        if rid not in self.wanted or rid in self.found:
            return False
        self.found.add(rid)
        self.buffer.append({
            "id": rid,
            "audio": row["audio"]["bytes"],
            "transcription": row["transcription"],
            "duration_sec": row.get("duration_sec"),
            "recorded_by": row.get("recorded_by"),
            "transcribed_by": row.get("transcribed_by"),
        })
        if len(self.buffer) >= SHARD_SIZE:
            self.flush()
        return True

    def flush(self) -> None:
        """Écrit un lot : le train (93 h ≈ 10 Go) ne tient pas en RAM."""
        if not self.buffer:
            return
        table = pa.table({
            "id": [r["id"] for r in self.buffer],
            # Struct compatible avec la feature Audio de `datasets`
            "audio": [{"bytes": r["audio"], "path": f"{r['id']}.flac"}
                      for r in self.buffer],
            "transcription": [r["transcription"] for r in self.buffer],
            "duration_sec": [r["duration_sec"] for r in self.buffer],
            "recorded_by": [r["recorded_by"] for r in self.buffer],
            "transcribed_by": [r["transcribed_by"] for r in self.buffer],
        })
        out = os.path.join(self.out_dir, f"{self.split}-{self.shard:05d}.parquet")
        pq.write_table(table, out)
        log(f"  → {os.path.basename(out)} "
            f"({os.path.getsize(out) / 1e6:.0f} Mo, {len(self.buffer)} énoncés)")
        self.buffer = []
        self.shard += 1

    @property
    def complete(self) -> bool:
        return len(self.found) == len(self.wanted)


def main() -> int:
    log(f"manifestes demandés : {', '.join(SPLITS)}")
    writers = [SplitWriter(s) for s in SPLITS]

    ds = load_dataset(RAW_REPO, split="train", streaming=True, token=HF_TOKEN)
    ds = ds.cast_column("audio", Audio(decode=False))

    seen = 0
    started = time.time()
    for row in ds:
        seen += 1
        rid = row.get("id")
        for w in writers:
            if w.take(rid, row):
                break
        if seen % 20000 == 0:
            state = " ".join(f"{w.split}={len(w.found)}/{len(w.wanted)}"
                             for w in writers)
            log(f"  … {seen} parcourus | {state} ({time.time() - started:.0f}s)")
        if all(w.complete for w in writers):
            log("  tous les énoncés trouvés — arrêt anticipé")
            break

    for w in writers:
        w.flush()
        missing = len(w.wanted) - len(w.found)
        log(f"{w.split}: {len(w.found)}/{len(w.wanted)} extraits"
            + (f" — ⚠ {missing} introuvables" if missing else ""))
    log(f"terminé en {time.time() - started:.0f}s ({seen} énoncés parcourus)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
