#!/usr/bin/env python3
"""Évalue le système d'ensemble Pricile21/jaimemalangue (consensus_or_mbr.py)
sur le corpus de test FonBench.

Ce n'est pas un modèle Hugging Face : c'est un script qui combine trois
systèmes déjà entraînés — BestRQ BPE (whettenr/asr-fon-with-diacritics-
bpe-256), AfriHuBERT (fortunedavis/afrihubert_fongbe_asr), OMNI (Meta
Omnilingual ASR, omniASR_LLM_1B) — et sélectionne, par énoncé, soit un
consensus MBR (Minimum Bayes Risk) si les trois s'accordent, soit
l'hypothèse OMNI par défaut sinon.

On réutilise leurs classes ASRModels et HypothesisSelector telles quelles
(aucune réimplémentation de leur logique de sélection), on adapte
uniquement la SOURCE audio : leur script attend un dossier de .wav locaux,
notre corpus est un jeu de données HF privé. On extrait temporairement en
wav, on nettoie systématiquement après — le corpus ne doit jamais rester
sur disque au-delà de la durée de l'évaluation.

    python eval_jaimemalangue.py --limit 5
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import soundfile as sf

RACINE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RACINE)
from fonbench_eval import accumulate, finalize, new_counters  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", default="/root/jaimemalangue")
    ap.add_argument("--dataset", default="JMLdata/fon-test-v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--revision",
                    default="b1c2db22604e76763cd850c2b473e80bd84b4059")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--scratch", default="/root/scratch_jml_audio")
    args = ap.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    hugginface_key = os.environ.get("hugginface_key") or hf_token
    if not hugginface_key:
        sys.exit("HF_TOKEN (ou hugginface_key) requis.")

    # consensus_or_mbr.py lit son propre .env au moment de l'import (via
    # load_dotenv() + login()) — on lui en fournit un dans son dossier
    # plutôt que de modifier leur code.
    env_path = os.path.join(args.repo_dir, ".env")
    with open(env_path, "w", encoding="utf-8") as f:
        f.write(f'hugginface_key = "{hugginface_key}"\n')

    sys.path.insert(0, args.repo_dir)
    os.chdir(args.repo_dir)  # load_dotenv() lit le .env du répertoire courant
    import consensus_or_mbr as cm  # noqa: E402

    from datasets import Audio, load_dataset

    from audio import decode_audio  # noqa: E402  (RACINE déjà dans sys.path)

    print("chargement du corpus...")
    ds = load_dataset(args.dataset, split=args.split, revision=args.revision,
                      token=hf_token)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    ds = ds.cast_column("audio", Audio(decode=False))
    print(f"corpus : {len(ds)} énoncés")

    os.makedirs(args.scratch, exist_ok=True)
    print("chargement des trois modèles (BestRQ + AfriHuBERT + OMNI)...")
    t0 = time.time()
    asr = cm.ASRModels()
    print(f"  chargés en {time.time()-t0:.0f}s")
    selector = cm.HypothesisSelector(threshold=0.2, n_models=3)

    counters = new_counters()
    par_methode = {"MBR": 0, "Consensus": 0}
    par_modele = {"BESTRQ": 0, "AFRIHUBERT": 0, "OMNI": 0}
    audio_s = compute_s = 0.0
    resultats_detail = []

    try:
        for n, row in enumerate(ds, 1):
            # Un nom UNIQUE par énoncé : SpeechBrain/OMNI mettent en cache
            # par chemin de fichier, et réutiliser "u.wav" fait transcrire au
            # n-ième énoncé l'audio du précédent (constaté, hypothèses
            # décalées d'un cran).
            wav_path = os.path.join(args.scratch, f"u{n:05d}.wav")
            try:
                arr = decode_audio(row["audio"])
                sf.write(wav_path, arr, 16000)
                audio_s += len(arr) / 16000.0

                t0 = time.time()
                hyps = asr.transcribe_all(wav_path)
                res = selector.select(hyps, audio_file=os.path.basename(wav_path))
                compute_s += time.time() - t0

                accumulate(counters, [row["transcription"]], [res.best_hypothesis])
                par_methode[res.method.value] = par_methode.get(res.method.value, 0) + 1
                par_modele[res.best_model.value] = par_modele.get(res.best_model.value, 0) + 1
                resultats_detail.append({
                    "ref": row["transcription"][:60],
                    "hyp": res.best_hypothesis[:60],
                    "method": res.method.value,
                    "model": res.best_model.value,
                })
            except Exception as exc:  # noqa: BLE001 — un énoncé raté ne doit
                # pas arrêter les 2554 autres.
                print(f"  ⚠ énoncé {n} : {type(exc).__name__}: {exc}")
            finally:
                if os.path.exists(wav_path):
                    os.remove(wav_path)  # jamais de corpus laissé sur disque

            if n % 50 == 0 or n == len(ds):
                print(f"  {n}/{len(ds)} — méthodes {par_methode}", flush=True)
    finally:
        asr.cleanup()
        shutil.rmtree(args.scratch, ignore_errors=True)
        if os.path.exists(env_path):
            os.remove(env_path)  # ne pas laisser le token en clair non plus

    m = finalize(counters)
    ton_txt = "—" if m["wer_ton"] is None else f"{m['wer_ton']*100:.2f} %"
    twer_txt = "—" if m["twer"] is None else f"{m['twer']*100:.2f} %"
    print(f"\nWER {m['wer']*100:.2f} %  CER {m['cer']*100:.2f} %  "
          f"WER_seg {m['wer_seg']*100:.2f} %  WER_ton {ton_txt}  T-WER {twer_txt}")
    print(f"sélection : {par_methode} | modèle gagnant : {par_modele}")

    print(json.dumps({
        "model_id": "Pricile21/jaimemalangue",
        "note": "ensemble consensus/MBR — BestRQ+AfriHuBERT+OMNI, GitHub (pas HF)",
        "metrics": m,
        "selection_methode": par_methode,
        "modele_gagnant": par_modele,
        "rtfx": round(audio_s / compute_s, 3) if compute_s else None,
        "eval_seconds": round(compute_s, 1),
        "exemples": resultats_detail[:5],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
