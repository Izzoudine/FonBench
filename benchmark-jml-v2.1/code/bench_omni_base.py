#!/usr/bin/env python
"""D-BENCH-5 : modèles omniASR de Meta (cartes fairseq2 publiées) évalués TELS QUE PUBLIÉS, en zéro-shot, langue `fon_Latn`
(le fon fait partie des langues d'entraînement déclarées). Aucun réglage, aucun KenLM : tableau A, piste 1. Pour chaque
carte : essai sur 5 énoncés du dev, puis UN décodage du test ; hypothèses et ligne de journal au format de
`bench_externes.py` (`$SORTIES/bench-externes/omniASR__<carte>/hyp-test.jsonl`, `journal-test.jsonl`), mesures du protocole.
Cache des poids : `FAIRSEQ2_CACHE_DIR` (sur /scratch) ; `--purger` supprime après usage les poids que CE script a téléchargés
(jamais ceux déjà présents avant son lancement).

    FAIRSEQ2_CACHE_DIR=/scratch/meilleur-asr/fairseq2-cache venv-omni/bin/python bench_omni_base.py \
        --cartes omniASR_CTC_300M omniASR_LLM_300M_v2 --manifeste ../split-v2.1/test.jsonl --dev ../split-v2.1/dev.jsonl \
        --audio $AUDIO --sortie $SORTIES/bench-externes [--purger]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import metriques  # noqa: E402
import texte  # noqa: E402


def transcrire(pipe, xs, audio, lot):
    hyps = []
    for k in range(0, len(xs), lot):
        b = xs[k:k + lot]
        ent = [{"waveform": np.load(audio / f"{x['id']}.npy").astype(np.float32), "sample_rate": 16000} for x in b]
        hyps += pipe.transcribe(ent, lang=["fon_Latn"] * len(b), batch_size=len(b))
    return [texte.espace_eval_tonal(h) for h in hyps]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cartes", nargs="+", required=True)
    ap.add_argument("--manifeste", type=pathlib.Path, required=True)
    ap.add_argument("--dev", type=pathlib.Path, required=True)
    ap.add_argument("--audio", type=pathlib.Path, required=True)
    ap.add_argument("--sortie", type=pathlib.Path, required=True)
    ap.add_argument("--lot", type=int, default=8)
    ap.add_argument("--purger", action="store_true")
    a = ap.parse_args()
    from fairseq2.data.tokenizers.hub import load_tokenizer
    from fairseq2.models.hub import load_model
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
    cache = pathlib.Path(os.environ.get("FAIRSEQ2_CACHE_DIR", str(pathlib.Path.home() / ".cache/fairseq2")))
    test = [json.loads(l) for l in a.manifeste.open(encoding="utf-8")]
    dev5 = [json.loads(l) for l in a.dev.open(encoding="utf-8")][:5]
    for carte in a.cartes:
        mid = f"omniASR/{carte}"
        d = a.sortie / mid.replace("/", "__")
        fait = d / "hyp-test.jsonl"
        if fait.exists() and sum(1 for _ in fait.open(encoding="utf-8")) == len(test):
            print(f"DÉJÀ FAIT : {mid}", flush=True)
            continue
        avant = set(cache.rglob("*")) if cache.exists() else set()
        r = {"modele": mid, "jeu": "test", "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "revision": carte,
             "architecture": "omniasr-llm" if "_LLM_" in carte else "omniasr-ctc",
             "notes": ["omniASR (Meta) tel que publié, zéro-shot, langue fon_Latn, sans KenLM", "carte fairseq2 " + carte]}
        try:
            t = time.time()
            modele = load_model(carte, device=torch.device("cpu"), dtype=torch.bfloat16)
            pipe = ASRInferencePipeline(None, model=modele, tokenizer=load_tokenizer(carte), dtype=torch.bfloat16)
            h5 = transcrire(pipe, dev5, a.audio, a.lot)                       # essai d'exécution (D-BENCH-3)
            print(f"essai dev-5 {mid} : {h5[:2]}", flush=True)
            t0 = time.time()
            hyps = transcrire(pipe, test, a.audio, a.lot)
            sec = time.time() - t0
            refs, locs = [x["text"] for x in test], [x["speaker_id"] for x in test]
            m, mt = metriques.evaluer(refs, hyps, locs), metriques.evaluer(refs, hyps, locs, tons=True)
            d.mkdir(parents=True, exist_ok=True)
            with fait.open("w", encoding="utf-8") as f:
                for x, h in zip(test, hyps):
                    f.write(json.dumps({"id": x["id"], "speaker_id": x["speaker_id"], "ref": x["text"], "hyp": h},
                                       ensure_ascii=False) + "\n")
            tons = sum(1 for h in hyps for c in texte.normaliser(h) if c in texte.TONS)
            r.update({"enonces": len(test), "secondes": round(sec, 1), "statut": "OK", "WER": m["WER"], "CER": m["CER"],
                      "WER_tonal": mt["WER"], "CER_tonal": mt["CER"], "marques_tonales_produites": tons,
                      "vides": sum(1 for h in hyps if not h)})
            print(f"OK    {mid} WER {m['WER']:.2f} · tonal {mt['WER']:.2f} · {sec:.0f} s (chargement compris {time.time() - t:.0f} s)",
                  flush=True)
            del pipe, modele
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001 — une carte en échec n'arrête pas les suivantes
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
            print(f"purgé (téléchargé par ce script) : {carte}", flush=True)


if __name__ == "__main__":
    main()
