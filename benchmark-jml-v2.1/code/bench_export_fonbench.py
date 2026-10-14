#!/usr/bin/env python
"""Benchmark v2.1 → migration SQL pour le site FonBench d'Izzoudine (Supabase : tables benchmarks / submissions / results).
Aucune évaluation refaite : les chiffres viennent de `tableaux.json` (produit par `bench_tableau.py` depuis les hypothèses
brutes). Seuls des agrégats sortent (aucune hypothèse, aucune référence, aucun audio).

Deux benchmarks : `jml-v2-1` (tableau A : systèmes disponibles, tels que publiés, pistes 1 et 2) et `jml-v2-1-architectures`
(tableau B : pilotes de 5 000 pas à données égales). Correspondance des colonnes :
    (le site stocke des FRACTIONS — 0,0969 — et affiche ×100 : les pourcentages du rapport sont divisés par 100)
    wer / cer               ← WER / CER AVEC tons (protocole du chantier, `texte.espace_eval_tonal`)
    wer_notone / cer_notone ← WER / CER SANS tons (`texte.espace_eval`)
    wer_ton / twer          ← NULL (métriques FonBench non calculées par ce protocole : rien d'inventé)
Pour un système qui n'écrit aucun ton, `tableaux.json` ne publie pas de WER tonal : on le recalcule ici depuis ses
hypothèses (même `metriques.compter`), car la colonne `wer` du site est obligatoire.

    python bench_export_fonbench.py --tableaux $SORTIES/bench/tableaux/tableaux.json --journal $SORTIES/bench-externes/journal-test.jsonl \
        --manifeste ../split-v2.1/test.jsonl --sortie 20261010120000_jml_v2_1.sql
"""
import argparse
import json
import pathlib
import sys
import uuid

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from metriques import compter  # noqa: E402

ESPACE = uuid.UUID("6f1c2a43-8b5e-4e0a-9d1f-0b8a3c5e7d21")      # UUID déterministes : migration rejouable


def q(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(round(float(v), 6))
    return "'" + str(v).replace("'", "''") + "'"


def wer_tonal(hyp_path, man):
    e = n = ec = nc = 0
    for x in map(json.loads, open(hyp_path, encoding="utf-8")):
        c = compter(man[x["id"]]["text"], x["hyp"], True)
        e += c.erreurs_mots; n += c.mots; ec += c.erreurs_car; nc += c.car
    return 100 * e / n, 100 * ec / nc


def famille(l, arch_ext):
    s = l["systeme"]
    if s.startswith("omniASR/"):                           # cartes fairseq2 de Meta
        return ("omniasr-llm", "encoder-decoder") if "_LLM_" in s else ("omniasr-ctc", "ctc")
    if l.get("depot") and l["depot"] in arch_ext:
        a = arch_ext[l["depot"]] or ""
        return a, ("encoder-decoder" if "whisper" in a.lower() else "ctc")
    if s.startswith("JML vote"):
        return "vote (w2v-BERT-cpt + XLS-R-cpt + omniASR LLM)", None
    if "LLM" in s or "llm" in s or "qwen" in s.lower() or "seamless" in s.lower():
        return "omniasr-llm" if ("LLM" in s or "llm" in s) else s.split()[0], "encoder-decoder"
    if "transducteur" in s or "rnnt" in s.lower():
        return "transducer", "transducer"
    return s.replace("JML ", "").split(" (")[0].split(" + ")[0], "ctc"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tableaux", type=pathlib.Path, required=True)
    ap.add_argument("--journal", type=pathlib.Path, required=True)
    ap.add_argument("--manifeste", type=pathlib.Path, required=True)
    ap.add_argument("--sortie", type=pathlib.Path, required=True)
    a = ap.parse_args()
    T = json.loads(a.tableaux.read_text(encoding="utf-8"))
    man = {x["id"]: x for x in map(json.loads, a.manifeste.open(encoding="utf-8"))}
    arch_ext, rev_ext = {}, {}
    for l in a.journal.open(encoding="utf-8"):
        r = json.loads(l); arch_ext[r["modele"]] = r.get("architecture"); rev_ext[r["modele"]] = r.get("revision")
    sha = T["sha256_manifeste"]
    out = ["-- ============================================================",
           "-- FonBench — benchmark JML v2.1 (protocole du chantier « meilleur ASR fon », 10/10/2026)",
           "-- Généré par meilleur-asr/pipeline/bench_export_fonbench.py depuis tableaux.json : NE PAS ÉDITER À LA MAIN.",
           f"-- Test v2.1 : {T['enonces']} énoncés, 60 locuteurs, manifeste SHA-256 {sha}. Agrégats seulement.",
           "-- À exécuter dans : Supabase Dashboard → SQL Editor → Run (rejouable).",
           "-- ============================================================", "",
           "alter table public.benchmarks add column if not exists accepts_submissions boolean not null default true;",
           "alter table public.benchmarks add column if not exists ranking_metric text;   -- 'wer' = classement sur le WER AVEC tons", ""]
    B = {"A": ("jml-v2-1", "JML Fon v2.1 — systèmes disponibles",
               "Test privé JML v2.1 : 6 382 énoncés, 60 locuteurs jamais vus à l'entraînement, transcriptions validées par "
               "les linguistes. Systèmes JML et tous les modèles publiés couvrant le fon, évalués tels que publiés (révision "
               "figée, aucun code de dépôt exécuté). Piste « ctc/glouton » = acoustique seule ; « + KenLM » = système complet. "
               "WER/CER avec tons et sans tons, protocole JML (IC95 par locuteur dans le rapport). Soumissions fermées : "
               "évaluation faite par JML avec son protocole."),
         "B": ("jml-v2-1-architectures", "JML Fon v2.1 — architectures à données égales",
               "Même test privé JML v2.1. Une trentaine d'architectures affinées 5 000 pas sur le même train v2.1 "
               "(50 323 énoncés validés) : compare les architectures à budget égal, pas des modèles publiés. Soumissions fermées.")}
    for tab, (bid, nom, desc) in B.items():
        out.append("insert into public.benchmarks (id, name, description, hf_dataset_id, hf_revision, hf_split, version, "
                   "num_utterances, duration_hours, is_private, is_active, accepts_submissions, ranking_metric) values "
                   f"({q(bid)}, {q(nom)}, {q(desc)}, 'JMLdata/fon-dataset-raw', {q('split-v2.1:' + sha[:16])}, 'test', 1, "
                   f"{T['enonces']}, 13.97, true, true, false, 'wer')\n  on conflict (id) do update set name = excluded.name, "
                   "description = excluded.description, num_utterances = excluded.num_utterances, "
                   "accepts_submissions = false, ranking_metric = 'wer';")
    out += ["", "-- les résultats sont rattachés au premier compte administrateur du site",
            "do $$", "declare adm uuid := (select id from public.profiles where role = 'admin' order by created_at limit 1);",
            "begin", "  if adm is null then raise exception 'aucun profil administrateur : se connecter une fois au site d''abord'; end if;"]
    n = 0
    for l in T["lignes"]:
        if l.get("statut") != "OK":
            continue
        bid = B[l["tableau"]][0]
        if l.get("url") and not l.get("depot"):            # externe hors Hugging Face (cartes omniASR) : révision du journal
            mid, rev = l["systeme"], rev_ext.get(l["systeme"]) or "main"
        elif l.get("depot"):
            mid, rev = l["depot"], l.get("revision") or "main"
            if mid.startswith("JaimeMaLangue/"):          # plusieurs systèmes JML dans un même dépôt
                rev = f"{l.get('chemin', '')}#{l['systeme']}"
        else:                                              # pilote non publié : identifiant lisible, sans espace
            base = l["systeme"].split(" + KenLM")[0].replace(" ", "-")
            mid, rev = f"JML/pilote-{base}", "train-v2.1-5000-pas" + ("#kenlm" if l["piste"] == 2 else "")
        if l.get("depot") and not mid.startswith("JaimeMaLangue/") and l["piste"] == 2:
            rev += "#kenlm"
        wt, ct = l.get("WER_tonal"), l.get("CER_tonal")
        if wt is None:
            wt, ct = wer_tonal(l["hyp"], man)
        arch, dec = famille(l, arch_ext)
        sid = uuid.uuid5(ESPACE, f"{bid}|{mid}|{rev}")
        rem = "; ".join(x for x in (l.get("decodage"), l.get("remarque")) if x)
        out.append(f"  insert into public.submissions (id, user_id, model_id, model_revision, benchmark_id, benchmark_version, "
                   f"status, started_at, finished_at) values ({q(str(sid))}, adm, {q(mid)}, {q(rev)}, {q(bid)}, 1, 'done', "
                   f"now(), now()) on conflict (id) do nothing;")
        out.append(f"  insert into public.results (submission_id, model_id, model_revision, benchmark_id, benchmark_version, "
                   f"wer, cer, wer_notone, cer_notone, architecture, decoder_type, worker_version, contamination_flag) values "
                   f"({q(str(sid))}, {q(mid)}, {q(rev)}, {q(bid)}, 1, {q(wt / 100)}, {q(ct / 100)}, {q(l['WER'] / 100)}, {q(l['CER'] / 100)}, "
                   f"{q(arch)}, {q(dec)}, {q(('jml-v2.1 ; ' + rem)[:250])}, "
                   f"{q('réserve CPT' in (l.get('remarque') or ''))})\n    on conflict (model_id, model_revision, benchmark_id, "
                   "benchmark_version) do update set wer = excluded.wer, cer = excluded.cer, wer_notone = excluded.wer_notone, "
                   "cer_notone = excluded.cer_notone, architecture = excluded.architecture, decoder_type = excluded.decoder_type, "
                   "worker_version = excluded.worker_version, contamination_flag = excluded.contamination_flag;")
        n += 1
    out += ["end $$;", ""]
    a.sortie.write_text("\n".join(out), encoding="utf-8")
    print(f"{n} résultats → {a.sortie}")


if __name__ == "__main__":
    main()
