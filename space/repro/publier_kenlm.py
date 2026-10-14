#!/usr/bin/env python3
"""Publie un résultat de decode_kenlm.py comme variante distincte au
classement — jamais en écrasant le score glouton déjà publié.

Convention de révision : "<sha>:kenlm-a<alpha>-b<beam>". La colonne
train_data/base_model reprend celles de la ligne d'origine quand elle
existe, pour ne pas perdre cette information.

Accepte soit un fichier JSON pur, soit le LOG complet de decode_kenlm.py
(impressions de progression + JSON final mêlés) — le bloc JSON en est
extrait automatiquement, comme pour les publications précédentes de ce
projet.

    python publier_kenlm.py kenlm_chrisjay.log
"""
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request


def extraire_json(chemin: str) -> dict:
    txt = open(chemin, encoding="utf-8").read()
    blocs = list(re.finditer(r"^\{\n.*?^\}", txt, re.S | re.M))
    if not blocs:
        sys.exit(f"aucun bloc JSON trouvé dans {chemin}")
    return json.loads(blocs[-1].group(0))  # le dernier : le résultat final

K = os.environ["SUPABASE_SECRET_KEY"]
B = "https://cqdimvcnmhrsdcoobkmd.supabase.co/rest/v1"
H = {"apikey": K, "Authorization": "Bearer " + K,
    "Content-Type": "application/json", "Prefer": "return=representation"}


def req(path, body=None, method="GET"):
    r = urllib.request.Request(
        f"{B}/{path}", method=method,
        data=json.dumps(body).encode() if body else None, headers=H)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            raw = resp.read().decode()
            return json.loads(raw) if raw else []
    except urllib.error.HTTPError as e:
        return {"_err": e.code, "_body": e.read().decode()[:200]}


def main():
    d = extraire_json(sys.argv[1])
    mid = d["model_id"]
    m = d["detonalise_avec_kenlm"]
    rev = f"{d['model_revision']}:kenlm-a{d['alpha']}-b{d['beam']}"

    existe = req(f"results?model_id=eq.{urllib.parse.quote(mid)}"
                f"&model_revision=eq.{urllib.parse.quote(rev)}&select=id")
    if existe:
        print(f"= déjà publié : {mid} @ {rev}")
        return

    # On hérite aussi d'architecture/decoder_type/model_params : sans eux la
    # ligne kenlm échapperait aux filtres Architecture et Decoder du
    # classement, et sa colonne Decoder afficherait « — + kenlm ».
    origine = req(f"results?model_id=eq.{urllib.parse.quote(mid)}"
                 f"&benchmark_id=eq.jml-test-v1&model_revision=eq."
                 f"{urllib.parse.quote(d['model_revision'])}"
                 f"&select=base_model,train_data,train_hours,model_kind,"
                 f"architecture,decoder_type,model_params&limit=1")
    heritage = origine[0] if origine else {}

    admin = req("profiles?role=eq.admin&select=id&order=created_at&limit=1")[0]["id"]
    sub = req("submissions", {
        "user_id": admin, "model_id": mid, "model_revision": rev,
        "benchmark_id": "jml-test-v1", "benchmark_version": 1,
        "status": "done", "is_private_model": False,
    }, "POST")
    if isinstance(sub, dict) and "_err" in sub:
        print(f"x soumission : {sub['_body'][:150]}")
        return

    res = req("results", {
        "submission_id": sub[0]["id"], "model_id": mid, "model_revision": rev,
        "benchmark_id": "jml-test-v1", "benchmark_version": 1,
        # Noté contre la référence tonale, comme tout le classement : un
        # système sans tons porte donc un wer_ton élevé qui mesure une
        # absence. C'est la convention déjà appliquée aux autres systèmes
        # non tonals (whettenr/asr-fon-without-diacritics, hubert-ls960…),
        # et la seule façon de garder la colonne WER comparable.
        "wer": m["wer"], "cer": m["cer"], "mer": m["mer"], "wil": m["wil"],
        "wer_notone": m["wer_seg"], "cer_notone": m["cer_seg"],
        "wer_ton": m["wer_ton"], "twer": m["twer"],
        "rtfx": d.get("rtfx"),
        "rtf": round(1 / d["rtfx"], 6) if d.get("rtfx") else None,
        "eval_seconds": d.get("eval_seconds"),
        "worker_version": "decode_kenlm-1.0/eval-0.3.0",
        "model_kind": heritage.get("model_kind", "tiers"),
        "base_model": heritage.get("base_model"),
        "train_data": heritage.get("train_data"),
        "train_hours": heritage.get("train_hours"),
        "architecture": heritage.get("architecture"),
        "decoder_type": heritage.get("decoder_type"),
        "model_params": heritage.get("model_params"),
        "gpu_name": "NVIDIA L4",
    }, "POST")
    ok = not (isinstance(res, dict) and "_err" in res)
    print(f"{'+' if ok else 'x'} {mid} @ {rev} "
          f"WER_seg {m['wer_seg']*100:.2f}%"
          + ("" if ok else f" -> {res['_body'][:150]}"))


if __name__ == "__main__":
    main()
