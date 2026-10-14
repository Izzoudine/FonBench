#!/usr/bin/env python
"""D-BENCH-2, tableau B : transcription du TEST par les pilotes « modèles complets » (Qwen3-ASR, Seamless / Simba-S),
modèle final du pas 5 000 (`<pilote>/modele-pas005000`, format Hugging Face), SANS entraînement.

Réutilise les classes de chaque famille (`entrainer_qwen3asr.Qwen3ASR`, `entrainer_seamless.Seamless`) et
`modeles_complets.transcrire` : même chargement, même décodage (glouton ET faisceau du pilote) que pour le dev. Le garde-fou
« test interdit » de `modeles_complets` protège l'ENTRAÎNEMENT ; ce script ne fait qu'une évaluation (décision D-BENCH-2).

    python bench_complets.py --famille qwen --pilote $SORTIES/v21-pilote-qwen3asr-06b --audio $AUDIO --split ../split-v2.1 -- --langue Fon --poids fp32
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import modeles_complets as mc  # noqa: E402

DEFAUTS = {
    "qwen": {"modele": "Qwen/Qwen3-ASR-0.6B-hf", "lr": 2e-5, "echauffement": 0.02, "decroissance_poids": 0.0,
             "betas": [0.9, 0.999], "eps": 1e-8, "micro_sec": 60.0, "micro_lot": 16, "faisceau": 5, "lot_inference": 16},
    "seamless": {"modele": "facebook/seamless-m4t-v2-large", "lr": 1e-5, "echauffement": 0.1, "decroissance_poids": 0.01,
                 "betas": [0.9, 0.98], "eps": 1e-6, "micro_sec": 60.0, "micro_lot": 16, "faisceau": 5, "lot_inference": 16},
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    argv = sys.argv[1:]
    propres, famille_args = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    o = dict(zip(propres[::2], propres[1::2]))
    famille, pilote = o["--famille"], pathlib.Path(o["--pilote"])
    ap = mc.arguments(__doc__, DEFAUTS[famille])
    if famille == "qwen":
        import entrainer_qwen3asr as fam
        ap.add_argument("--langue", default="Fon"); ap.add_argument("--poids", choices=["fp32", "bf16"], default="fp32")
        ap.add_argument("--geler-plongements", action="store_true")
        cls = fam.Qwen3ASR
    else:
        import entrainer_seamless as fam
        ap.add_argument("--langue-cible", default="yor"); ap.add_argument("--lissage", type=float, default=0.2)
        ap.add_argument("--sans-checkpointing", dest="checkpointing", action="store_false")
        cls = fam.Seamless
    final = pilote / "modele-pas005000"
    if not (final / "FINI").exists():
        sys.exit(f"MODÈLE FINAL ABSENT : {final}")
    a = ap.parse_args(["--split", o["--split"], "--audio", o["--audio"], "--sortie", str(pilote / "bench"),
                       "--modele", str(final)] + famille_args)
    ad = cls(a)
    ad.charger()
    items = mc.lire_manifeste(a.split / "test.jsonl")
    b = pilote / "bench"
    b.mkdir(exist_ok=True)
    for nom, k in [("glouton", 1)] + ([(f"faisceau{a.faisceau}", a.faisceau)] if a.faisceau > 1 else []):
        f = b / f"hyp-test-{nom}.jsonl"
        if f.exists() and sum(1 for _ in f.open(encoding="utf-8")) == len(items):
            continue
        hyps = mc.transcrire(ad, items, a.audio, k, a.lot_inference, a.workers)
        with f.open("w", encoding="utf-8") as g:
            for x, h in zip(items, hyps):
                g.write(json.dumps({"id": x["id"], "speaker_id": x["speaker_id"], "ref": x["text"], "hyp": h},
                                   ensure_ascii=False) + "\n")
        print(f"TEST {pilote.name} {nom} → {f}", flush=True)
    print("FIN_BENCH_COMPLETS", flush=True)


if __name__ == "__main__":
    main()
