#!/usr/bin/env python
"""D-BENCH-2, tableau B (pilotes CTC de 5 000 pas) : retrouve la commande d'entraînement de chaque pilote dans les lots
(`--sortie $SORTIES/<pilote>`) et écrit un lot de file : emballage du pas 5 000 (`emballer_pilote.py`, si absent) puis logits
de `test` et de `dev-rapide` (`decoder.py logits`). Le décodage (glouton, KenLM) se fait ensuite sur CPU.

    python bench_pilotes.py --lots pipeline/lots --sorties $SORTIES --sortie lots/a-suivre/lot100a-bench-pilotes-ctc.json
"""
import argparse
import json
import pathlib
import re
import shlex

OPTS = ("--encodeur", "--tokeniseur", "--langue-adaptateur", "--masque-temps", "--abandon-couches")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lots", type=pathlib.Path, required=True)
    ap.add_argument("--sorties", type=pathlib.Path, required=True)
    ap.add_argument("--sortie", type=pathlib.Path, required=True)
    a = ap.parse_args()
    cmds = {}
    for f in sorted(a.lots.rglob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        for t in d.get("travaux", []) if isinstance(d, dict) else []:
            c = " ".join(t.get("commande", []))
            # commandes chaînées (audit && entrainer.py …) : chaque appel à entrainer.py est isolé
            for seg in c.split("entrainer.py")[1:]:
                seg = re.split(r"&&|;|\|\|", seg)[0]
                m = re.search(r"--sortie \$SORTIES/([\w.-]+)", seg)
                if m:
                    cmds[m.group(1)] = ("entrainer.py" + seg, f.name)
    travaux, manquants = [], []
    for hyp in sorted(a.sorties.glob("*/hyp-dev-pas005000.jsonl")):
        p = hyp.parent
        if sum(1 for _ in hyp.open(encoding="utf-8")) != 4248 or not (p / "pas005000.pt").exists():
            continue
        if (p / "bench/test.npz").exists() and (p / "bench/dev-rapide.npz").exists():
            continue                                   # déjà fait (relance après incident)
        if p.name not in cmds:
            manquants.append(p.name); continue
        c, lot = cmds[p.name]
        toks = shlex.split(c)
        o = {k: toks[toks.index(k) + 1] for k in OPTS if k in toks}
        if "--sonde-somme" in toks:
            o["--sonde-somme"] = ""
        if o.get("--tokeniseur", "").endswith("chiffres"):
            continue
        emb = " ".join(f"{k} {v}".strip() for k, v in o.items())
        S = f"$SORTIES/{p.name}"
        # modele-pas005000.pt = copie emballée (reconstructible) : supprimée après usage si créée ici (disque, 09/10)
        sh = (f"[ -f {S}/bench/test.npz ] && [ -f {S}/bench/dev-rapide.npz ] && exit 0; "   # déjà fait par un autre lot
              f"cree=0; [ -f {S}/modele-pas005000.pt ] || {{ cree=1; $PY $CHANTIER/pipeline/emballer_pilote.py --pilote {S} --pas 5000 "
              f"--split $CHANTIER/split-v2.1 {emb} || exit 1; }}; for m in test dev-rapide; do $PY $CHANTIER/pipeline/decoder.py "
              f"logits --modele {S}/modele-pas005000.pt --manifeste $CHANTIER/split-v2.1/$m.jsonl --split $CHANTIER/split-v2.1 "
              f"--audio $AUDIO --sortie {S}/bench || exit 1; done; [ $cree = 1 ] && rm -f {S}/modele-pas005000.pt; exit 0")
        travaux.append({"nom": f"bench-{p.name}", "gpu_max_go": 14, "attend": [], "codes_ok": [0],
                        "commande": ["bash", "-c", sh], "source": lot})
    a.sortie.write_text(json.dumps({"description": "Lot 100a (D-BENCH-2, tableau B) : logits test + dev-rapide des pilotes "
                                    "CTC de 5 000 pas (poids du pas 5 000, emballés sans moyennage).", "travaux": travaux},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(travaux)} pilotes CTC · sans commande retrouvée : {manquants}")
    for t in travaux:
        print("  ", t["nom"], "←", t["source"])


if __name__ == "__main__":
    main()
