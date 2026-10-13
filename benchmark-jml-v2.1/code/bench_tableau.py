#!/usr/bin/env python
"""D-BENCH-2 : tableaux du benchmark régénérés depuis les hypothèses brutes (aucun chiffre saisi à la main).

Entrée : un fichier JSON [{"systeme", "tableau" (A|B), "piste" (1|2), "hyp" (chemin .jsonl : id, speaker_id, ref, hyp),
"decodage", "remarque"}]. Chaque fichier d'hypothèses doit porter EXACTEMENT les identifiants du test v2.1 (sinon refusé).
Mesures (protocole du chantier) : `metriques.compter` sur chaque énoncé → WER, WER tonal, CER, CER tonal sur le corpus entier ;
IC95 par bootstrap des LOCUTEURS (10 000 tirages, graine 1908) de WER, WER tonal, CER et CER tonal ; nom du système
lié à son dépôt Hugging Face (révision évaluée) quand il en a un ; WER tonal non rapporté si le système
n'écrit aucune marque tonale. Les références sont relues dans le manifeste (pas dans les fichiers d'hypothèses).

    python bench_tableau.py --systemes systemes.json --manifeste ../split-v2.1/test.jsonl --sortie $SORTIES/bench/tableaux
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from metriques import compter  # noqa: E402
import texte  # noqa: E402


def mesurer(refs, hyps, locs, tirages=10_000):
    L = sorted(set(locs)); li = {l: k for k, l in enumerate(L)}
    acc = {t: {"e": np.zeros(len(L)), "n": np.zeros(len(L)), "ec": np.zeros(len(L)), "nc": np.zeros(len(L))} for t in (False, True)}
    for r, h, l in zip(refs, hyps, locs):
        for t in (False, True):
            c = compter(r, h, t)
            a = acc[t]; k = li[l]
            a["e"][k] += c.erreurs_mots; a["n"][k] += c.mots; a["ec"][k] += c.erreurs_car; a["nc"][k] += c.car
    rng = np.random.default_rng(1908)
    P = np.stack([np.bincount(rng.integers(0, len(L), len(L)), minlength=len(L)) for _ in range(tirages)])
    out = {"locuteurs": len(L)}
    for t, nom in ((False, ""), (True, "_tonal")):
        a = acc[t]
        out["WER" + nom] = 100 * a["e"].sum() / a["n"].sum()
        out["CER" + nom] = 100 * a["ec"].sum() / a["nc"].sum()
        for m, e, n in (("WER", "e", "n"), ("CER", "ec", "nc")):
            b = 100 * (P @ a[e]) / (P @ a[n])
            out[m + nom + "_ic95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--systemes", type=pathlib.Path, required=True)
    ap.add_argument("--manifeste", type=pathlib.Path, required=True)
    ap.add_argument("--sortie", type=pathlib.Path, required=True)
    ap.add_argument("--tirages", type=int, default=10_000)
    a = ap.parse_args()
    man = {x["id"]: x for x in map(json.loads, a.manifeste.open(encoding="utf-8"))}
    ids = sorted(man)
    sha = hashlib.sha256(a.manifeste.read_bytes()).hexdigest()
    lignes = []
    for s in json.loads(a.systemes.read_text(encoding="utf-8")):
        H = {x["id"]: x["hyp"] for x in map(json.loads, open(s["hyp"], encoding="utf-8"))}
        if sorted(H) != ids:
            manq = len(set(ids) - set(H)); trop = len(set(H) - set(ids))
            lignes.append({**s, "statut": f"REFUSÉ : identifiants ≠ test ({manq} manquants, {trop} en trop)"}); continue
        hyps = [H[i] for i in ids]
        m = mesurer([man[i]["text"] for i in ids], hyps, [man[i]["speaker_id"] for i in ids], a.tirages)
        tons = sum(1 for h in hyps for c in texte.normaliser(h) if c in texte.TONS)
        if tons == 0:
            for k in ("WER_tonal", "CER_tonal", "WER_tonal_ic95", "CER_tonal_ic95"):
                m[k] = None
        lignes.append({**s, **m, "marques_tonales": tons, "statut": "OK",
                       "sha256_hyp": hashlib.sha256(pathlib.Path(s["hyp"]).read_bytes()).hexdigest()})
        print(f"{s['tableau']}{s['piste']} {s['systeme']:<45} WER {m['WER']:6.2f} "
              + (f"· tonal {m['WER_tonal']:6.2f}" if m["WER_tonal"] is not None else "· (n'écrit pas les tons)"), flush=True)
    a.sortie.mkdir(parents=True, exist_ok=True)
    (a.sortie / "tableaux.json").write_text(json.dumps({"manifeste": str(a.manifeste), "sha256_manifeste": sha,
                                                        "enonces": len(ids), "lignes": lignes}, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    md = [f"Test v2.1 : {len(ids)} énoncés · manifeste SHA-256 `{sha[:16]}…` · IC95 = bootstrap des locuteurs\n"]
    for tab in ("A", "B"):
        for piste in (1, 2):
            sel = sorted((l for l in lignes if l["tableau"] == tab and l["piste"] == piste and l["statut"] == "OK"),
                         key=lambda l: (l["WER_tonal"] is None, l["WER_tonal"] if l["WER_tonal"] is not None else l["WER"]))
            if not sel:
                continue
            md += [f"\n## Tableau {tab} · piste {piste} ({'acoustique seule' if piste == 1 else 'système complet'})\n",
                   "| rang | système | WER [IC95] | WER tonal [IC95] | CER [IC95] | CER tonal [IC95] | décodage | remarque |",
                   "|---:|---|---|---|---|---|---|---|"]
            for k, l in enumerate(sel, 1):
                wt = (f"{l['WER_tonal']:.2f} [{l['WER_tonal_ic95'][0]:.2f} ; {l['WER_tonal_ic95'][1]:.2f}]"
                      if l["WER_tonal"] is not None else "n'écrit pas les tons")
                ct = (f"{l['CER_tonal']:.2f} [{l['CER_tonal_ic95'][0]:.2f} ; {l['CER_tonal_ic95'][1]:.2f}]"
                      if l["CER_tonal"] is not None else "—")
                nom = l["systeme"]
                if l.get("url"):       # modèle hors Hugging Face (cartes omniASR) : lien vers la publication
                    nom = f"[{nom}]({l['url']})"
                elif l.get("depot"):   # lien vers le dépôt du modèle, à la révision évaluée
                    url = f"https://huggingface.co/{l['depot']}/tree/{l.get('revision') or 'main'}"
                    nom = f"[{nom}]({url}{'/' + l['chemin'] if l.get('chemin') else ''})"
                md.append(f"| {k} | {nom} | {l['WER']:.2f} [{l['WER_ic95'][0]:.2f} ; {l['WER_ic95'][1]:.2f}] | {wt} | "
                          f"{l['CER']:.2f} [{l['CER_ic95'][0]:.2f} ; {l['CER_ic95'][1]:.2f}] | {ct} | "
                          f"{l.get('decodage', '')} | {l.get('remarque', '')} |")
    refuses = [l for l in lignes if l["statut"] != "OK"]
    if refuses:
        md += ["\n## Refusés", *[f"- {l['systeme']} : {l['statut']}" for l in refuses]]
    (a.sortie / "tableaux.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"TABLEAUX → {a.sortie}")


if __name__ == "__main__":
    main()
