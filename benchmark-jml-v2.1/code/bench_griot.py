#!/usr/bin/env python
"""D-BENCH-2, tableau A : bivariant/Griot-ASR-W-0.8-ALL évalué SELON SA FICHE, adaptateur `fon`.

La fiche charge le modèle avec `trust_remote_code=True, language="fon"`. Le code du dépôt
(`modeling_multilingual_whisper.py`, 29 lignes, relu le 09/10) se limite à : Whisper du dépôt → `resize_token_embeddings`
à la taille du tokeniseur `fon/` → `PeftModel.from_pretrained(..., subfolder="fon")`. Ce script reproduit exactement ces
étapes SANS exécuter de code du dépôt, à la révision figée, puis décode avec les paramètres de la fiche :
num_beams=4, repetition_penalty=1.0, no_repeat_ngram_size=14, max_new_tokens=440, length_penalty=1.2.
Sortie au format de `bench_externes.py` (hypothèses + ligne de journal), mesures par le protocole du chantier.

    python bench_griot.py --manifeste ../split-v2.1/test.jsonl --audio $AUDIO --sortie $SORTIES/bench-externes [--limite 5]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import metriques  # noqa: E402
import texte  # noqa: E402

DEPOT = "bivariant/Griot-ASR-W-0.8-ALL"
GEN = {"num_beams": 4, "repetition_penalty": 1.0, "no_repeat_ngram_size": 14, "max_new_tokens": 440, "length_penalty": 1.2}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifeste", type=pathlib.Path, required=True)
    ap.add_argument("--audio", type=pathlib.Path, required=True)
    ap.add_argument("--sortie", type=pathlib.Path, required=True)
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--lot", type=int, default=16)
    a = ap.parse_args()
    fait = a.sortie / DEPOT.replace("/", "__") / f"hyp-{a.manifeste.stem + (f'-{a.limite}' if a.limite else '')}.jsonl"
    if fait.exists() and sum(1 for _ in fait.open(encoding="utf-8")) == (a.limite or sum(1 for _ in a.manifeste.open(encoding="utf-8"))):
        print(f"DÉJÀ FAIT : {fait}", flush=True)        # lancé en parallèle plus tôt : pas de second décodage du test
        return
    from huggingface_hub import HfApi, snapshot_download
    from peft import PeftModel
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer
    rev = HfApi().model_info(DEPOT).sha
    cache = a.sortie / "cache" / "griot"
    loc = pathlib.Path(snapshot_download(DEPOT, revision=rev, cache_dir=str(cache),
                                         allow_patterns=["*.json", "*.safetensors", "*.txt", "fon/*"]))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fe = WhisperFeatureExtractor.from_pretrained(loc)
    tok = WhisperTokenizer.from_pretrained(loc, subfolder="fon")
    base = WhisperForConditionalGeneration.from_pretrained(loc)
    base.resize_token_embeddings(len(tok))
    modele = PeftModel.from_pretrained(base, str(loc), subfolder="fon", adapter_name="fon")
    modele.set_adapter("fon")
    modele.to(dev).eval()
    items = [json.loads(l) for l in a.manifeste.open(encoding="utf-8")]
    items = [x for x in items if (a.audio / f"{x['id']}.npy").exists()]
    if a.limite:
        items = items[:a.limite]
    nom_jeu = a.manifeste.stem + (f"-{a.limite}" if a.limite else "")
    ordre = sorted(range(len(items)), key=lambda k: -items[k]["duration"])
    hyps, t0 = [""] * len(items), time.time()
    with torch.inference_mode():
        for d in range(0, len(ordre), a.lot):
            idx = ordre[d:d + a.lot]
            ondes = [np.load(a.audio / f"{items[k]['id']}.npy").astype(np.float32) for k in idx]
            x = fe(ondes, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
            out = modele.generate(input_features=x, return_dict_in_generate=True, **GEN)
            for k, h in zip(idx, tok.batch_decode(out.sequences, skip_special_tokens=True)):
                hyps[k] = h.strip()
    sec = time.time() - t0
    refs, locs = [x["text"] for x in items], [x["speaker_id"] for x in items]
    m, mt = metriques.evaluer(refs, hyps, locs), metriques.evaluer(refs, hyps, locs, tons=True)
    tons = sum(1 for h in hyps for c in texte.normaliser(h) if c in texte.TONS)
    d = a.sortie / DEPOT.replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"hyp-{nom_jeu}.jsonl").open("w", encoding="utf-8") as f:
        for x, h in zip(items, hyps):
            f.write(json.dumps({"id": x["id"], "speaker_id": x["speaker_id"], "ref": x["text"], "hyp": h}, ensure_ascii=False) + "\n")
    r = {"modele": DEPOT, "jeu": nom_jeu, "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "enonces": len(items), "revision": rev,
         "architecture": "whisper + LoRA fon", "notes": ["adaptateur fon selon la fiche (code du dépôt reproduit, non exécuté)",
                                                         f"génération {GEN}", "Whisper : audio tronqué à 30 s par le extracteur"],
         "secondes": round(sec, 1), "statut": "OK", "WER": m["WER"], "CER": m["CER"], "WER_tonal": mt["WER"],
         "CER_tonal": mt["CER"], "marques_tonales_produites": tons, "vides": sum(1 for h in hyps if not h)}
    with (a.sortie / f"journal-{nom_jeu}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.rmtree(cache, ignore_errors=True)
    print(f"OK    {DEPOT} (fon) WER {m['WER']:.2f} · tonal {mt['WER']:.2f} · tons produits {tons} · {sec:.0f} s", flush=True)


if __name__ == "__main__":
    main()
