#!/usr/bin/env python
"""D-BENCH-5 (suite) : omniASR_LLM_7B_ZS de Meta, tel que publié. Cette carte REFUSE `transcribe()` (« does not support
inference without context conditioning ») : elle s'utilise seulement avec `transcribe_with_context()`, c.-à-d. quelques
paires (audio, texte) de la langue cible fournies en exemple. Protocole fixé avant la mesure :
  - 10 exemples de contexte (le nombre d'entraînement du modèle, cf. docstring Meta), tirés du TRAIN v2.1 seulement
    (jamais dev/test), graine 0, durée 3–15 s, 10 locuteurs différents ; les MÊMES 10 pour tous les énoncés du test ;
  - pas de code de langue, pas de KenLM ; essai sur 5 énoncés du dev puis UN décodage du test ;
  - sorties au format de `bench_omni_base.py` (`omniASR__omniASR_LLM_7B_ZS/hyp-test.jsonl`, `journal-test.jsonl`).

    FAIRSEQ2_CACHE_DIR=/scratch/meilleur-asr/fairseq2-cache venv-omni/bin/python bench_omni_zs.py --train ../split-v2.1/train.jsonl \
        --manifeste ../split-v2.1/test.jsonl --dev ../split-v2.1/dev.jsonl --audio $AUDIO --sortie $SORTIES/bench-externes [--purger]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import metriques  # noqa: E402
import texte  # noqa: E402

CARTE = "omniASR_LLM_7B_ZS"


def contexte(train, audio, n=10, graine=0):
    xs = [x for x in train if 3.0 <= x.get("duration", 0) <= 15.0 and x.get("status", "COMPLETED") == "COMPLETED"]
    random.Random(graine).shuffle(xs)
    choisis, locs = [], set()
    for x in xs:
        if x["speaker_id"] not in locs:
            choisis.append(x)
            locs.add(x["speaker_id"])
        if len(choisis) == n:
            break
    return choisis


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    for k in ("train", "manifeste", "dev", "audio", "sortie"):
        ap.add_argument(f"--{k}", type=pathlib.Path, required=True)
    ap.add_argument("--lot", type=int, default=4)
    ap.add_argument("--purger", action="store_true")
    a = ap.parse_args()
    from fairseq2.data.tokenizers.hub import load_tokenizer
    from fairseq2.models.hub import load_model
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline, ContextExample
    cache = pathlib.Path(os.environ.get("FAIRSEQ2_CACHE_DIR", str(pathlib.Path.home() / ".cache/fairseq2")))
    lire = lambda p: [json.loads(l) for l in p.open(encoding="utf-8")]  # noqa: E731
    train, test, dev5 = lire(a.train), lire(a.manifeste), lire(a.dev)[:5]
    ids_eval = {x["id"] for x in test} | {x["id"] for x in lire(a.dev)}
    ctx = contexte(train, a.audio)
    assert not ({x["id"] for x in ctx} & ids_eval) and not ({x["speaker_id"] for x in ctx} & {x["speaker_id"] for x in test})
    onde = lambda x: {"waveform": np.load(a.audio / f"{x['id']}.npy").astype(np.float32), "sample_rate": 16000}  # noqa: E731
    exemples = [ContextExample(audio=onde(x), text=x["text"]) for x in ctx]
    mid = f"omniASR/{CARTE}"
    d = a.sortie / mid.replace("/", "__")
    avant = set(cache.rglob("*")) if cache.exists() else set()
    r = {"modele": mid, "jeu": "test", "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "revision": CARTE, "architecture": "omniasr-llm-zs",
         "notes": ["omniASR (Meta) tel que publié ; carte zéro-shot : transcribe_with_context obligatoire",
                   "10 exemples de contexte du TRAIN v2.1 (graine 0, 3–15 s, 10 locuteurs, aucun locuteur du test), identiques "
                   "pour tous les énoncés ; sans code de langue, sans KenLM", "ids contexte : " + ",".join(x["id"] for x in ctx)]}

    def transcrire(pipe, xs):
        hyps = []
        for k in range(0, len(xs), a.lot):
            b = xs[k:k + a.lot]
            hyps += pipe.transcribe_with_context([onde(x) for x in b], [exemples] * len(b), batch_size=len(b))
            if k and k % (a.lot * 100) == 0:
                print(f"  {k}/{len(xs)}", flush=True)
        return [texte.espace_eval_tonal(h) for h in hyps]

    try:
        t = time.time()
        modele = load_model(CARTE, device=torch.device("cpu"), dtype=torch.bfloat16)
        pipe = ASRInferencePipeline(None, model=modele, tokenizer=load_tokenizer(CARTE), dtype=torch.bfloat16)
        t5 = time.time()
        h5 = transcrire(pipe, dev5)
        print(f"essai dev-5 {mid} ({time.time() - t5:.0f} s) : {h5[:2]} | réf : {[x['text'] for x in dev5[:2]]}", flush=True)
        t0 = time.time()
        hyps = transcrire(pipe, test)
        sec = time.time() - t0
        refs, locs = [x["text"] for x in test], [x["speaker_id"] for x in test]
        m, mt = metriques.evaluer(refs, hyps, locs), metriques.evaluer(refs, hyps, locs, tons=True)
        d.mkdir(parents=True, exist_ok=True)
        with (d / "hyp-test.jsonl").open("w", encoding="utf-8") as f:
            for x, h in zip(test, hyps):
                f.write(json.dumps({"id": x["id"], "speaker_id": x["speaker_id"], "ref": x["text"], "hyp": h}, ensure_ascii=False) + "\n")
        tons = sum(1 for h in hyps for c in texte.normaliser(h) if c in texte.TONS)
        r.update({"enonces": len(test), "secondes": round(sec, 1), "statut": "OK", "WER": m["WER"], "CER": m["CER"],
                  "WER_tonal": mt["WER"], "CER_tonal": mt["CER"], "marques_tonales_produites": tons, "vides": sum(1 for h in hyps if not h)})
        print(f"OK    {mid} WER {m['WER']:.2f} · tonal {mt['WER']:.2f} · {sec:.0f} s (chargement compris {time.time() - t:.0f} s)", flush=True)
    except Exception as e:  # noqa: BLE001
        r.update({"statut": "ÉCHEC", "erreur": f"{type(e).__name__}: {e}"[:400]})
        print(f"ÉCHEC {mid} : {r['erreur']}", flush=True)
    with (a.sortie / "journal-test.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if a.purger and cache.exists():
        for p in sorted(set(cache.rglob("*")) - avant, key=lambda p: -len(p.parts)):
            if p.is_file():
                p.unlink()
            elif p.is_dir() and not any(p.iterdir()):
                p.rmdir()
        print(f"purgé (téléchargé par ce script) : {CARTE}", flush=True)
    print("FIN_OMNI_ZS", flush=True)


if __name__ == "__main__":
    main()
