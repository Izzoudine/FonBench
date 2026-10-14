"""Test de validité : `pipeline/metriques.py` retrouve-t-il les chiffres officiels publiés ?

Relit les hypothèses archivées de 11 systèmes sur le test de juillet et compare notre WER au
chiffre publié (FonBench, rapport encodeurs). Tolérance : 0,005 point. Un écart = la mesure n'est
pas comparable, et rien ne doit être publié.
"""
from __future__ import annotations

import json
import pathlib
import sys

ICI = pathlib.Path(__file__).resolve().parent
CHANTIER = ICI.parents[1]
sys.path.insert(0, str(CHANTIER / "pipeline"))
import metriques  # noqa: E402

OFFICIELS = {
    "test-w2vbert-v2.0": 16.09, "test-mms1b-v2.0": 16.58, "test-fon-ctc-v1.0": 18.75,
    "test-jml-v2.0": 19.41, "test-kenlm-W2VB": 15.20, "test-kenlm-MMS1B": 15.34,
    "test-kenlm-v1.0": 16.44, "test-kenlm-JMLv20": 16.62, "test-alaleye-asr": 38.60,
    "test-controle-juillet": 19.61, "test-controle-gradmax": 19.37,
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ok = True
    for nom, officiel in OFFICIELS.items():
        rows = [json.loads(l) for l in (CHANTIER / "donnees/hyp" / f"{nom}.hyp.jsonl").open(encoding="utf-8")]
        w = metriques.evaluer([r["ref"] for r in rows], [r["hyp"] for r in rows])["WER"]
        bon = abs(round(w, 2) - officiel) < 0.005
        ok &= bon
        print(f"  {nom:<24} {w:6.3f} %   publié {officiel:5.2f} %   {'ok' if bon else 'ÉCART'}")
    assert ok, "ÉCHEC : la mesure ne retrouve pas les chiffres publiés"
    print("MÉTRIQUES VALIDES : les 11 chiffres publiés sont retrouvés")


if __name__ == "__main__":
    main()
