"""Mesures du chantier — module autonome : WER, CER, bootstrap apparié, correction de Holm.

Définitions (celles de FonBench, pour rester comparable) :
- **WER** = (substitutions + suppressions + insertions) / nombre de mots de référence, **cumulés
  sur le corpus** (pas une moyenne de WER par énoncé), dans `texte.espace_eval` ;
- **CER** = même chose au niveau des caractères, espaces compris ;
- **WER par locuteur** (macro) : moyenne des WER de chaque locuteur. Rapporté à côté du WER
  cumulé, parce qu'un locuteur pèse 15,6 % du test : sans lui, une seule voix dominerait le chiffre.

Bootstrap apparié : on rééchantillonne les **locuteurs** (D-MET-2 ; chacun emporte tous ses énoncés, mêmes
tirages pour les deux systèmes), 10 000 tirages, graine 1908 ; l'écart est significatif si l'IC95 exclut zéro
ET si la p-valeur corrigée de Holm < 0,05. Le tirage par énoncé n'existe plus que sur demande explicite
(`par_enonce=True`) : il donne des IC trop étroits (revue du 30/09, I11).

Distance d'édition écrite ici (programmation dynamique classique), validée contre les chiffres
officiels par `tests/test_metriques.py`.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

import texte


def distance(ref: list, hyp: list) -> int:
    """Distance de Levenshtein entre deux séquences (mots ou caractères)."""
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prec = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cour = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cour[j] = min(prec[j] + 1, cour[j - 1] + 1, prec[j - 1] + (r != h))
        prec = cour
    return prec[-1]


@dataclass
class Compte:
    erreurs_mots: int
    mots: int
    erreurs_car: int
    car: int


def compter(ref: str, hyp: str, tons: bool = False) -> Compte:
    f = texte.espace_eval_tonal if tons else texte.espace_eval
    r, h = f(ref), f(hyp)
    return Compte(distance(r.split(), h.split()), len(r.split()), distance(list(r), list(h)), len(r))


def evaluer(refs: list[str], hyps: list[str], locuteurs: list[str] | None = None,
            tons: bool = False) -> dict:
    comptes = [compter(r, h, tons) for r, h in zip(refs, hyps)]
    em, m = sum(c.erreurs_mots for c in comptes), sum(c.mots for c in comptes)
    ec, c_ = sum(c.erreurs_car for c in comptes), sum(c.car for c in comptes)
    res = {"n": len(comptes), "WER": 100 * em / max(m, 1), "CER": 100 * ec / max(c_, 1)}
    if locuteurs:
        par = {}
        for loc, c in zip(locuteurs, comptes):
            e, n = par.get(loc, (0, 0))
            par[loc] = (e + c.erreurs_mots, n + c.mots)
        res["WER_par_locuteur"] = float(np.mean([100 * e / max(n, 1) for e, n in par.values()]))
        res["locuteurs"] = len(par)
    return res


def bootstrap_apparie(refs, hyps_a, hyps_b, tirages=10_000, graine=1908,
                      locuteurs: list[str] | None = None, tons: bool = False,
                      par_enonce: bool = False) -> dict:
    """Écart de WER b − a (points), IC95 et p bilatérale ; `tons=True` : WER avec tons.

    **Par défaut, on rééchantillonne les locuteurs** (D-MET-2), chacun emportant tous ses énoncés :
    `locuteurs` est alors obligatoire. Raison (vérification du 29/09) : le test ne compte qu'environ
    14 locuteurs effectifs sur 45 ; les énoncés d'une même voix ne sont pas indépendants, et un tirage
    par énoncé donnerait des intervalles trop étroits, donc de faux « significatifs ». Le tirage par
    énoncé reste possible, mais seulement si on le demande (`par_enonce=True`).
    """
    if not par_enonce and locuteurs is None:
        raise ValueError("bootstrap par locuteur (D-MET-2) : passer `locuteurs`, "
                         "ou `par_enonce=True` pour le tirage par énoncé, explicitement")
    if par_enonce:
        locuteurs = None
    ca = [compter(r, h, tons) for r, h in zip(refs, hyps_a)]
    cb = [compter(r, h, tons) for r, h in zip(refs, hyps_b)]
    ea = np.array([c.erreurs_mots for c in ca]); eb = np.array([c.erreurs_mots for c in cb])
    n = np.array([c.mots for c in ca])
    if locuteurs is not None:                    # agrégation par locuteur, puis tirage des locuteurs
        groupes = sorted(set(locuteurs))
        g = {l: i for i, l in enumerate(groupes)}
        gi = np.array([g[l] for l in locuteurs])
        ea = np.bincount(gi, ea, len(groupes)); eb = np.bincount(gi, eb, len(groupes))
        n = np.bincount(gi, n, len(groupes))
    rng = np.random.default_rng(graine)
    diffs = np.empty(tirages)
    for k in range(tirages):
        s = rng.integers(0, len(n), len(n))
        diffs[k] = 100 * (eb[s].sum() - ea[s].sum()) / max(n[s].sum(), 1)
    obs = 100 * (eb.sum() - ea.sum()) / max(n.sum(), 1)
    bas, haut = np.quantile(diffs, [0.025, 0.975])
    p = min(1.0, 2 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))))
    return {"ecart": float(obs), "ic95": [float(bas), float(haut)], "p": p}


def holm(pvaleurs: list[float]) -> list[float]:
    ordre = sorted(range(len(pvaleurs)), key=lambda i: pvaleurs[i])
    corr, courant, m = [0.0] * len(pvaleurs), 0.0, len(pvaleurs)
    for rang, i in enumerate(ordre):
        courant = max(courant, min(1.0, (m - rang) * pvaleurs[i]))
        corr[i] = courant
    return corr


def _auto_test() -> None:
    assert distance("a b c".split(), "a x c".split()) == 1
    assert distance([], ["a"]) == 1 and distance(["a"], []) == 1
    r = evaluer(["un nɔ́ ɖɔxó"], ["un nɔ ɖɔxo"])
    assert r["WER"] == 0.0, r                       # les tons ne comptent pas en WER sans tons
    refs = ["mi ɖo axi"] * 40
    locs = [f"L{k % 10}" for k in range(40)]
    b = bootstrap_apparie(refs, refs, ["mi ɖo agbo"] * 20 + refs[:20], tirages=2000, locuteurs=locs)
    assert b["ic95"][0] > 0, "un écart franc doit exclure zéro"
    n = bootstrap_apparie(refs, refs, refs, tirages=2000, locuteurs=locs)
    assert n["ic95"][0] <= 0 <= n["ic95"][1]
    try:                                            # par défaut : par locuteur, donc locuteurs obligatoires
        bootstrap_apparie(refs, refs, refs, tirages=10)
        raise AssertionError("bootstrap sans locuteurs accepté")
    except ValueError:
        pass
    e = bootstrap_apparie(refs, refs, ["mi ɖo agbo"] * 20 + refs[:20], tirages=2000, par_enonce=True)
    assert e["ic95"][0] > 0
    t = bootstrap_apparie(["mǐ ɖó axi"] * 10, ["mǐ ɖó axi"] * 10, ["mi ɖo axi"] * 10, tirages=500,
                          locuteurs=locs[:10], tons=True)
    assert abs(t["ecart"] - 200 / 3) < 1e-9, t     # 2 mots sur 3 perdent leur ton
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    print("metriques.py : auto-test OK")


if __name__ == "__main__":
    _auto_test()
