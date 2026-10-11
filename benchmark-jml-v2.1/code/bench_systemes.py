#!/usr/bin/env python
"""D-BENCH-2 : liste des systèmes du benchmark (entrée de `bench_tableau.py`), construite depuis les fichiers présents.
Un système n'est retenu que si son fichier d'hypothèses porte exactement les 6 382 énoncés du test (contrôle refait par
`bench_tableau.py`). Les modèles externes viennent du journal `bench-externes/journal-test.jsonl` (dernière ligne OK).

    python bench_systemes.py --sorties $SORTIES --sortie $SORTIES/bench/systemes.json
"""
import argparse
import glob
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sorties", required=True)
    ap.add_argument("--sortie", required=True)
    a = ap.parse_args()
    S = a.sorties.rstrip("/") + "/"
    L = []

    def add(sys_, tab, p, f, dec, rem="", depot=None, revision=None, chemin=None, url=None):
        """depot/revision/chemin : dépôt Hugging Face du modèle (lien cliquable dans les tableaux)."""
        if os.path.exists(f) and sum(1 for _ in open(f, encoding="utf-8")) == 6382:
            L.append({"systeme": sys_, "tableau": tab, "piste": p, "hyp": f, "decodage": dec, "remarque": rem,
                      **({"depot": depot, "revision": revision or "main", "chemin": chemin or ""} if depot else {}),
                      **({"url": url} if url else {})})

    JML = {"depot": "JaimeMaLangue/fon-meilleur-asr", "chemin": "modele-final-vote-v1"}   # dépôt privé du paquet final

    llm_g = S + "omni-llm1b-v2-v21/bench/hyp-test.jsonl"     # glouton (lot 100c2) ; le hyp-test.jsonl du 08/10 = fusion
    # ── Tableau A : systèmes JML ──
    add("JML vote w2v-BERT-cpt + XLS-R-cpt + LLM-1B v2 glouton (API)", "A", 2, S + "bench/vote-llm-glouton/hyp-test.jsonl",
        "vote mot à mot ; CTC faisceau 100 + KenLM ; LLM glouton", "réserve CPT ; système de l'API (D-VIT-4)", **JML)
    add("JML vote w2v-BERT-cpt + XLS-R-cpt + LLM-1B v2 faisceau 5 + KenLM", "A", 2, S + "bench/vote-llm/hyp-test.jsonl",
        "vote mot à mot ; CTC faisceau 100 + KenLM ; LLM faisceau 5 + KenLM", "réserve CPT", **JML)
    for m, n in [("w2vbert", "w2v-BERT 2.0"), ("mms1b", "MMS-1B"), ("xlsr1b", "XLS-R-1B"), ("afrihubert", "AfriHuBERT")]:
        add(f"JML {n}-cpt (complet)", "A", 1, S + f"v21-pilote-{m}-cpt/bench-piste1/hyp-test-glouton.jsonl", "glouton", "réserve CPT", **JML)
        add(f"JML {n}-cpt (complet) + KenLM", "A", 2, S + f"v21-pilote-{m}-cpt/logits-test/hyp-test-kenlm.jsonl",
            "faisceau 100 + KenLM", "réserve CPT", **JML)
    add("JML omniASR LLM-1B v2", "A", 1, llm_g, "glouton", "", **JML)
    add("JML omniASR LLM-1B v2 + KenLM", "A", 2, S + "test-llm1bv2-avant99d1/hyp-nbest5-test-fusion.jsonl",
        "faisceau 5 + fusion KenLM", "", **JML)
    # ── Tableau A : externes (tels que publiés, D-BENCH-3) ──
    j = S + "bench-externes/journal-test.jsonl"
    if os.path.exists(j):
        dernier = {}
        for l in open(j, encoding="utf-8"):
            r = json.loads(l); dernier[r["modele"]] = r
        for mid, r in sorted(dernier.items()):
            if r.get("statut") == "OK" and mid.startswith("omniASR/"):     # cartes fairseq2 de Meta : pas de dépôt HF
                rem = "omniASR (Meta) tel que publié, langue fon_Latn"
                if mid.endswith("_ZS"):
                    rem = "omniASR (Meta) tel que publié ; carte zéro-shot : 10 exemples audio+texte du train v2.1 en contexte"
                add(mid, "A", 1, S + f"bench-externes/{mid.replace('/', '__')}/hyp-test.jsonl", "tel que publié", rem,
                    url="https://github.com/facebookresearch/omnilingual-asr")
            elif r.get("statut") == "OK":
                add(mid, "A", 1, S + f"bench-externes/{mid.replace('/', '__')}/hyp-test.jsonl",
                    "tel que publié", "; ".join(r.get("notes", [])), depot=mid, revision=r.get("revision"))
    # ── Tableau B : pilotes de 5 000 pas ──
    for b in sorted(glob.glob(S + "v21-pilote-*/bench")):
        n = b.split("/")[-2].replace("v21-pilote-", "")
        if os.path.exists(b + "/hyp-test-faisceau5.jsonl"):     # modèle complet : décodage principal du pilote seulement
            add(n, "B", 1, b + "/hyp-test-faisceau5.jsonl", "faisceau 5 (modèle complet)")
            continue
        add(n, "B", 1, b + "/hyp-test-glouton.jsonl", "glouton (CTC)")
        add(n + " + KenLM", "B", 2, b + "/hyp-test-kenlm.jsonl", "faisceau 100 + KenLM")
        add(n, "B", 1, b + "/hyp-test-pas005000.jsonl", "faisceau (tête)")
    add("omniasr-llm1b-v2", "B", 1, llm_g, "glouton")
    for d in ["omni-llm300m-v21", "omni-llm300m-v21-g7", "omni-llm300m-v2-v21", "omni-llm1b-v21-e", "omni-ctc300m-v21"]:
        add(d, "B", 1, S + d + "/bench/hyp-test.jsonl", "glouton (omni_inferer)",
            "base EXCLUE par l'audit de contamination" if d.startswith("omni-llm300m-v21") else "")
    json.dump(L, open(a.sortie, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(L)} systèmes → {a.sortie}")


if __name__ == "__main__":
    main()
