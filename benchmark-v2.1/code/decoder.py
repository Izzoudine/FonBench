#!/usr/bin/env python
"""Décodage et évaluation d'un modèle du chantier : glouton, puis faisceau + modèle de langue.

Trois commandes :

  lm        construit le KenLM n-gramme sur le texte du TRAIN seul, **décontaminé** (D-LM-1) :
            toute phrase identique à une phrase du dev ou du test est retirée avant l'entraînement ;
  logits    calcule une fois les log-probabilités d'un modèle sur un manifeste (cache .npz) ;
  evaluer   décode (glouton ou KenLM) et mesure. `--balayage` règle α et β — **sur le dev
            uniquement**, le script refuse tout autre manifeste — puis on fige le couple.

Cible tonale (registre T1) : `lm --tons` construit le KenLM sur le texte AVEC tons (décontamination toujours
comparée SANS tons, donc plus stricte) ; un modèle à tokeniseur tonal est mesuré avec et sans tons, α/β réglés
sur le WER tonal ; un LM et un modèle acoustique de deux espaces différents sont refusés (leçon mesurée :
`docs/doc-scientifique.md:324-331`).

Les hypothèses sont écrites avec `id`, `ref`, `hyp` et `speaker_id` : elles alimentent le bootstrap
par locuteur (`metriques.bootstrap_apparie`) sans jamais redécoder.

    python decoder.py lm --split ../split-v2 --kenlm-bin /scratch/meilleur-asr/kenlm-bin --sortie …/lm
    python decoder.py logits --modele …/modele-moyenne.pt --manifeste ../split-v2/dev.jsonl --audio … --sortie …
    python decoder.py evaluer --logits …/dev.npz --lm …/lm --balayage
    python decoder.py evaluer --logits …/test.npz --lm …/lm --alpha 0.3 --beta 0.5
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

ICI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
import metriques  # noqa: E402
import texte  # noqa: E402


def cmd_lm(a) -> None:
    exclure = set()
    for nom in ("dev.jsonl", "test.jsonl", "quarantaine.jsonl", "controle-chiffres.jsonl"):
        if nom == "controle-chiffres.jsonl" and (not a.chiffres or not (a.split / nom).exists()):
            continue          # contrôle D-NUM-1 exclu du KenLM de la seule variante « chiffres » (KenLM de base inchangés)
        exclure |= {texte.espace_eval(json.loads(l)["text"]) for l in (a.split / nom).open(encoding="utf-8")}
    lignes, retirees = [], 0
    if a.chiffres and not a.tons:
        sys.exit("ARRÊT : --chiffres n'existe qu'avec --tons (D-NUM-1)")
    espace = ((lambda t: texte.espace_eval_tonal(t, chiffres=True)) if a.chiffres
              else texte.espace_eval_tonal if a.tons else texte.espace_eval)
    for l in (a.split / a.train).open(encoding="utf-8"):
        t = json.loads(l)["text"]
        e = espace(t)
        if not e:
            continue
        if texte.espace_eval(t) in exclure:      # décontamination toujours SANS tons : plus stricte
            retirees += 1
            continue
        lignes.append(e)
    lignes *= max(1, a.poids_train)               # le train répété pèse plus que le texte externe dans les comptes
    ext = {"fichiers": len(a.externe), "lues": 0, "gardees": 0, "contaminees": 0, "hors_alphabet": 0}
    if a.externe:
        # texte externe : décontamination STRICTE contre tout ce qui est évalué (dev*, test*, juillet*, quarantaine) —
        # une ligne est rejetée si elle partage un 5-gramme de mots (sans tons) avec une phrase évaluée, ou si elle
        # est identique à une phrase évaluée de moins de 5 mots
        evals = set()
        for f in sorted(a.split.glob("*.jsonl")):
            if f.name.startswith(("dev", "test", "juillet", "quarantaine")):
                evals |= {texte.espace_eval(json.loads(l).get("text", "")) for l in f.open(encoding="utf-8")}
        evals.discard("")
        cinq = {tuple(m[i:i + 5]) for e in evals for m in [e.split()] for i in range(len(m) - 4)}
        courtes = {e for e in evals if len(e.split()) < 5}
        alphabet = {c for l in lignes for c in l}
        for f in a.externe:
            for t in f.open(encoding="utf-8", errors="replace"):
                ext["lues"] += 1
                e = espace(t)
                if not e:
                    continue
                if not set(e) <= alphabet:
                    ext["hors_alphabet"] += 1
                    continue
                m = texte.espace_eval(t).split()
                if " ".join(m) in courtes or any(tuple(m[i:i + 5]) in cinq for i in range(len(m) - 4)):
                    ext["contaminees"] += 1
                    continue
                lignes.append(e); ext["gardees"] += 1
        print(f"  externe : {ext}", flush=True)
    a.sortie.mkdir(parents=True, exist_ok=True)
    corpus = a.sortie / "corpus.txt"
    corpus.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    arpa, binaire = a.sortie / f"lm-{a.ordre}g.arpa", a.sortie / f"lm-{a.ordre}g.bin"
    with corpus.open("rb") as fin, arpa.open("wb") as fout:
        subprocess.run([str(a.kenlm_bin / "lmplz"), "-o", str(a.ordre), "--discount_fallback", "-S", "25%",
                        "-T", str(a.sortie)] + (["--prune", *a.elaguer.split()] if a.elaguer else []),
                       stdin=fin, stdout=fout, check=True)
    subprocess.run([str(a.kenlm_bin / "build_binary"), str(arpa), str(binaire)], check=True)
    vocab = sorted({w for l in lignes for w in l.split()})
    (a.sortie / "unigrammes.txt").write_text("\n".join(vocab), encoding="utf-8")
    rapport = {"ordre": a.ordre, "tons": a.tons, "chiffres": a.chiffres, "train": a.train, "lignes": len(lignes), "retirees_decontamination": retirees,
               "mots_distincts": len(vocab), "poids_train": a.poids_train, "elaguer": a.elaguer,
               "externe": {**ext, "sources": [f.name for f in a.externe]}}
    (a.sortie / "rapport-lm.json").write_text(json.dumps(rapport, indent=1), encoding="utf-8")
    print(f"LM_PRET · {len(lignes)} lignes · {retirees} retirées (identiques au dev/test) · "
          f"{len(vocab)} formes", flush=True)


def cmd_logits(a) -> None:
    import torch
    import entrainer
    import tokeniseurs
    e = torch.load(a.modele, map_location="cpu", weights_only=False)
    train = [json.loads(l)["text"] for l in (a.split / "train.jsonl").open(encoding="utf-8")]
    tok = tokeniseurs.construire(e["tokeniseur"], train, a.sortie / "tokeniseur")
    assert tok.empreinte() == e["empreinte_tokeniseur"], "tokenizer différent de celui de l'entraînement"
    # même module qu'à l'entraînement : `masked_spec_embed` n'existe que si le masquage était actif (revue du 30/09 :
    # sans cela load_state_dict échouait après des heures d'entraînement). Le masquage reste inactif en mode eval().
    modele = entrainer.ModeleCTC(e["encodeur"], e["n_sorties"], float(e.get("masque_temps", 0.05)),
                                 float(e.get("abandon_couches", 0.0)), 0.0, somme=bool(e.get("sonde_somme", False)),
                                 langue_adaptateur=e.get("langue_adaptateur", ""))
    manquants, inattendus = modele.load_state_dict(e["modele"], strict=False)
    tolere = {k for k in manquants + inattendus if k.endswith("masked_spec_embed")}
    assert set(manquants + inattendus) <= tolere, f"poids incompatibles : {manquants} {inattendus}"
    modele = modele.to(entrainer.APPAREIL).eval()
    entrees = entrainer.Entrees(modele.type, e["encodeur"])
    items = entrainer.lire_manifeste(a.manifeste)
    tableaux, ids, refs, locs = {}, [], [], []
    with torch.no_grad():
        for lot in entrainer.lots_par_duree(items, 120, 0, melanger=False):
            x, m = entrees([entrainer.charger_onde(a.audio, it["id"]) for it in lot])
            with torch.autocast(entrainer.APPAREIL, dtype=torch.bfloat16,
                                enabled=entrainer.APPAREIL == "cuda"):
                lg, lon = modele(x.to(entrainer.APPAREIL), m.to(entrainer.APPAREIL))
            lp = lg.float().log_softmax(-1).cpu().numpy()
            for k, it in enumerate(lot):
                tableaux[f"a{len(ids)}"] = lp[k, :int(lon[k])].astype(np.float16)
                # audio non transcrit (pseudo-étiquetage) : pas de texte de référence
                ids.append(it["id"]); refs.append(it.get("text", "")); locs.append(it["speaker_id"])
    a.sortie.mkdir(parents=True, exist_ok=True)
    nom = a.manifeste.stem
    np.savez(a.sortie / f"{nom}.npz", **tableaux)
    (a.sortie / f"{nom}.meta.json").write_text(json.dumps(
        {"ids": ids, "refs": refs, "locuteurs": locs, "tokeniseur": e["tokeniseur"], "tonal": tok.tonal,
         "unites": tok.unites, "manifeste": str(a.manifeste)}, ensure_ascii=False), encoding="utf-8")
    print(f"LOGITS_PRETS · {nom} · {len(ids)} énoncés", flush=True)


def decodeur(unites, lm, alpha, beta):
    from pyctcdecode import build_ctcdecoder
    etiquettes = [""] + list(unites)                # indice 0 = blank
    if lm is None:
        return build_ctcdecoder(etiquettes)
    unig = [w for w in (lm / "unigrammes.txt").read_text(encoding="utf-8").split("\n") if w]
    binaire = sorted(lm.glob("lm-*g.bin"))[-1]
    return build_ctcdecoder(etiquettes, kenlm_model_path=str(binaire), unigrams=unig,
                            alpha=alpha, beta=beta)


def decoder_tout(unites, lm, alpha, beta, lps, faisceau, processus):
    """Décodage faisceau de tous les énoncés, en parallèle : le balayage séquentiel prenait des heures (01/10).
    Le pool est créé APRÈS le décodeur (sinon pyctcdecode perd son modèle de langue : KeyError, vu le 25/09)."""
    from multiprocessing import Pool
    dec = decodeur(unites, lm, alpha, beta)
    if processus <= 1:
        sorties = [dec.decode(lp, beam_width=faisceau) for lp in lps]
    else:
        with Pool(processus) as pool:
            sorties = dec.decode_batch(pool, lps, beam_width=faisceau)
    return [" ".join(h.split()) for h in sorties]


def cmd_pseudo(a) -> None:
    """Pseudo-étiquettes de l'audio non transcrit : texte (faisceau + KenLM, α/β réglés sur le DEV) et confiance.
    confiance_acoustique = moyenne, sur les trames non vides, de la log-probabilité du symbole retenu (glouton) ;
    accord_glouton = 1 − WER(faisceau, glouton), en guise de stabilité. Le filtrage se décide ensuite sur le dev."""
    meta = json.loads(a.logits.with_suffix(".meta.json").read_text(encoding="utf-8"))
    z = np.load(a.logits)
    lps = [z[f"a{k}"].astype(np.float32) for k in range(len(meta["ids"]))]
    hyps = decoder_tout(meta["unites"], a.lm, a.alpha, a.beta, lps, a.faisceau, a.processus)
    gloutons = decoder_tout(meta["unites"], None, 0.0, 0.0, lps, 1, a.processus)
    with a.sortie.open("w", encoding="utf-8") as f:
        for i, l, lp, h, g in zip(meta["ids"], meta["locuteurs"], lps, hyps, gloutons):
            am = lp.argmax(-1); non_vides = am != 0
            conf = float(lp.max(-1)[non_vides].mean()) if non_vides.any() else -99.0
            accord = 1.0 - metriques.evaluer([h], [g], [l])["WER"] / 100 if h else 0.0
            f.write(json.dumps({"id": i, "speaker_id": l, "text": h, "confiance_acoustique": round(conf, 4),
                                "accord_glouton": round(accord, 4), "trames": int(len(lp))},
                               ensure_ascii=False) + "\n")
    print(f"PSEUDO_PRETS · {len(hyps)} énoncés → {a.sortie}", flush=True)


def cmd_evaluer(a) -> None:
    meta = json.loads(a.logits.with_suffix(".meta.json").read_text(encoding="utf-8"))
    z = np.load(a.logits)
    lps = [z[f"a{k}"].astype(np.float32) for k in range(len(meta["ids"]))]
    if a.balayage and pathlib.Path(meta["manifeste"]).stem not in ("dev", "dev-rapide"):
        sys.exit("ARRÊT : α et β ne se règlent que sur le dev — jamais sur le test")
    tonal = bool(meta.get("tonal", False))
    cle = "WER_tonal" if tonal else "WER"          # métrique du balayage
    if a.lm is not None and not a.glouton:
        r_lm = json.loads((a.lm / "rapport-lm.json").read_text(encoding="utf-8"))
        if bool(r_lm.get("tons", False)) != tonal:
            sys.exit(f"ARRÊT : modèle de langue {'avec' if r_lm.get('tons') else 'sans'} tons pour un modèle "
                     f"acoustique {'avec' if tonal else 'sans'} tons — les deux doivent vivre dans le même espace")
        if bool(r_lm.get("chiffres", False)) != str(meta.get("tokeniseur", "")).endswith("-chiffres"):
            sys.exit("ARRÊT : KenLM et modèle acoustique ne traitent pas les chiffres de la même façon (D-NUM-1)")

    def mesurer(alpha, beta, lm):
        hyps = decoder_tout(meta["unites"], lm, alpha, beta, lps, a.faisceau, a.processus)
        r = metriques.evaluer(meta["refs"], hyps, meta["locuteurs"])     # sans tons : toujours
        if tonal:
            rt = metriques.evaluer(meta["refs"], hyps, meta["locuteurs"], tons=True)
            r.update({"WER_tonal": rt["WER"], "CER_tonal": rt["CER"],
                      "WER_tonal_par_locuteur": rt["WER_par_locuteur"]})
        return r, hyps

    if a.balayage:
        grille = []
        for al, be in itertools.product(a.alphas, a.betas):
            r, _ = mesurer(al, be, a.lm)
            grille.append({"alpha": al, "beta": be, **r})
            print(f"  α={al:<5} β={be:<5} WER {r['WER']:.2f} %"
                  + (f" · WER tonal {r['WER_tonal']:.2f} %" if tonal else ""), flush=True)
        best = min(grille, key=lambda g: g[cle])
        bord = best["alpha"] in (min(a.alphas), max(a.alphas)) or best["beta"] in (min(a.betas), max(a.betas))
        print(f"MEILLEUR α={best['alpha']} β={best['beta']} · {cle} {best[cle]:.2f} %"
              + ("  ⚠️ en bord de grille : élargir avant de figer" if bord else ""), flush=True)
        (a.logits.parent / f"balayage-{a.logits.stem}.json").write_text(
            json.dumps({"grille": grille, "meilleur": best, "bord_de_grille": bord, "critere": cle}, indent=1),
            encoding="utf-8")
        return
    lm = None if a.glouton else a.lm
    r, hyps = mesurer(a.alpha, a.beta, lm)
    nom = f"{a.logits.stem}-{'glouton' if a.glouton else 'kenlm'}"
    (a.logits.parent / f"hyp-{nom}.jsonl").write_text("".join(
        json.dumps({"id": i, "ref": rf, "hyp": h, "speaker_id": l}, ensure_ascii=False) + "\n"
        for i, rf, h, l in zip(meta["ids"], meta["refs"], hyps, meta["locuteurs"])), encoding="utf-8")
    (a.logits.parent / f"resultat-{nom}.json").write_text(json.dumps(
        {**r, "alpha": a.alpha, "beta": a.beta, "faisceau": a.faisceau}, indent=1), encoding="utf-8")
    print(f"{nom} · WER {r['WER']:.2f} % · CER {r['CER']:.2f} % · WER/locuteur {r['WER_par_locuteur']:.2f} %"
          + (f" · WER tonal {r['WER_tonal']:.2f} % · CER tonal {r['CER_tonal']:.2f} %" if tonal else ""))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lm")
    p.add_argument("--split", type=pathlib.Path, required=True)
    p.add_argument("--kenlm-bin", type=pathlib.Path, required=True)
    p.add_argument("--sortie", type=pathlib.Path, required=True)
    p.add_argument("--ordre", type=int, default=4)
    p.add_argument("--tons", action="store_true", help="KenLM sur le texte AVEC tons (modèles tonals, T1)")
    p.add_argument("--externe", type=pathlib.Path, nargs="*", default=[], help="textes fon externes (une phrase/ligne)")
    p.add_argument("--poids-train", type=int, default=1)
    p.add_argument("--elaguer", default="", help="seuils --prune de lmplz, ex. « 0 0 1 »")
    p.add_argument("--chiffres", action="store_true", help="D-NUM-1 : chiffres gardés, un chiffre = un mot")
    p.add_argument("--train", default="train.jsonl", help="manifeste du texte d'entraînement (D-NUM-1 : train-chiffres.jsonl)")
    p = sub.add_parser("logits")
    p.add_argument("--modele", type=pathlib.Path, required=True)
    p.add_argument("--manifeste", type=pathlib.Path, required=True)
    p.add_argument("--split", type=pathlib.Path, required=True)
    p.add_argument("--audio", type=pathlib.Path, required=True)
    p.add_argument("--sortie", type=pathlib.Path, required=True)
    p = sub.add_parser("evaluer")
    p.add_argument("--logits", type=pathlib.Path, required=True)
    p.add_argument("--lm", type=pathlib.Path)
    p.add_argument("--glouton", action="store_true")
    p.add_argument("--balayage", action="store_true")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    p.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0])
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--faisceau", type=int, default=100)
    p.add_argument("--processus", type=int, default=max(1, (os.cpu_count() or 2) - 4),
                   help="processus de décodage (CPU partagé avec l'entraînement en cours)")
    p = sub.add_parser("pseudo")
    p.add_argument("--logits", type=pathlib.Path, required=True)
    p.add_argument("--lm", type=pathlib.Path, default=None, help="KenLM du même espace (sans = glouton en faisceau)")
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--beta", type=float, required=True)
    p.add_argument("--faisceau", type=int, default=100)
    p.add_argument("--processus", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    p.add_argument("--sortie", type=pathlib.Path, required=True)
    a = ap.parse_args()
    {"lm": cmd_lm, "logits": cmd_logits, "evaluer": cmd_evaluer, "pseudo": cmd_pseudo}[a.cmd](a)


if __name__ == "__main__":
    main()
