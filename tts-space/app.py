"""fon-tts-bench — Space privé : classement TTS fon (test v2, 304 phrases) et notation d'un système envoyé en zip.

Les résultats vivent dans le jeu de données privé asrDIL/fonglab-tts-bench, dossier results/ : un JSON par système, au format
exact de bench/score.py (passe Kaggle ou notation faite ici). La normalisation vient de score_ref.py, copie inchangée de
bench/score.py ; noter_dossier reprend son calcul des scores, pour le seul juge JML ; juges.py adapte les juges à ZeroGPU.
"""
import hashlib
import io
import json
import os
import re
import tempfile
import time
import zipfile
from pathlib import Path

import gradio as gr
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from rapidfuzz.distance import Levenshtein as L

import score_ref as S
from juges import Juges

try:
    import spaces
    GPU = spaces.GPU
except ImportError:  # exécution locale sans ZeroGPU
    def GPU(**_):
        return lambda f: f

DEPOT = "asrDIL/fonglab-tts-bench"
TOKEN = os.environ.get("HF_TOKEN")
api = HfApi(token=TOKEN)
FICHIER_TEST = "test_v2.csv"
JUGE = "jml-w2vbert"  # décision du 29/10/2026 : seul le juge JML est utilisé
NOMS_PARTIES = {"parole_courante": "Parole courante", "conversation": "Conversation", "bible": "Bible", "bonus_marche": "Bonus marché"}
TRANCHE = 24  # phrases par créneau GPU
# RTF (GPU, CPU) relevés dans code/README.md du banc, §5 ; absents des JSON de résultats
# mms_a1c_bible GPU : Kaggle T4, 31/10/2026, 362 phrases. jml_voix_fon GPU : Kaggle T4, 02/11/2026 ; CPU = valeur de serveur_p1.py
# du dépôt du modèle (EPYC 9555P, 8 fils, bf16, 16 pas)
RTF = {"jml_voix_fon": ("0,43 (T4)", "0,79 (EPYC, 16 pas)"), "omnivoice": ("0,13–0,18", "5,6–17"), "vits220k_bible": ("0,01", "0,17"),
       "mms_a1c_bible": ("0,027 (T4)", "1,29 (Cloud Run)")}
# voix livrées avec chaque modèle (fiches et fichiers des dépôts HF : voix/*.pt, voix.json, speakers.pth)
VOIX = {"jml_voix_fon": "3 : homme2, homme (Bible), femme ; + clonage",
        "omnivoice": "7 : bible, femme, femme2, femme3, homme1, homme2, l51 ; + clonage",
        "vits220k_bible": "74 voix fixes (bible, voix JML, BIVARIANT) ; pas de clonage",
        "mms_a1c_bible": "1 : lecteur de la Bible ; pas de clonage"}


def charger_test():
    p = hf_hub_download(DEPOT, f"v2/{FICHIER_TEST}", repo_type="dataset", token=TOKEN)
    h = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert h == S.TEST_SHA256[FICHIER_TEST], f"{FICHIER_TEST} modifié (sha256 {h})"
    return pd.read_csv(p, dtype=str).fillna(""), h


TEST, SHA_TEST = charger_test()
JUGES = Juges(Path(tempfile.gettempdir()) / "juges", TOKEN)


@GPU(duration=120)
def gpu_transcrire(nom, wavs):
    return JUGES.transcrire(nom, wavs)


# ------------------------------------------------------------------ classement
def lire_resultats():
    fichiers = [f for f in api.list_repo_files(DEPOT, repo_type="dataset") if re.fullmatch(r"results/[^/]+\.json", f)]
    out = []
    for f in fichiers:
        try:
            out.append(json.load(open(hf_hub_download(DEPOT, f, repo_type="dataset", token=TOKEN, force_download=True), encoding="utf-8")))
        except Exception as e:  # noqa: BLE001
            print("illisible", f, e)
    return out


def moyenne(pp, cle):
    v = [pp[p][cle] for p in S.RANKED if p in pp]
    return round(sum(v) / len(v), 2) if len(v) == len(S.RANKED) else None


def tableau(resultats):
    lignes = []
    for r in resultats:
        if r.get("test") != FICHIER_TEST or JUGE not in r.get("juges", {}):
            continue
        m, j = r.get("meta") or {}, r["juges"][JUGE]
        pp = j.get("par_partie", {})
        nom_sys = f"[{r['system']}](https://huggingface.co/{m['hf']})" if m.get("hf") else r["system"]
        ligne = {"Système": ("🎙️ " if r["system"] == "humain" else "") + nom_sys, "Voix disponibles": VOIX.get(r["system"], "—"),
                 "WER": j.get("classement"), "CER": moyenne(pp, "cer"), "Sans tons": moyenne(pp, "wer_sans_tons")}
        for p, nom in NOMS_PARTIES.items():
            ligne[nom] = pp.get(p, {}).get("wer")
        ligne["RTF GPU (L40S)"], ligne["RTF CPU (8 cœurs)"] =RTF.get(r["system"], ("—", "—"))
        ligne.update({"Usage commercial": m.get("commercial", ""), "Manquants": len(r.get("fichiers_manquants", [])),
                      "Date": r.get("date", "")})
        lignes.append(ligne)
    df = pd.DataFrame(lignes)
    if not len(df):
        return df
    df = df.sort_values("WER", na_position="last").reset_index(drop=True)
    df.insert(0, "#", range(1, len(df) + 1))
    return df


def rafraichir():
    return tableau(lire_resultats())


# ------------------------------------------------------------------ notation
def noter(zip_file, systeme, modele, hf, base, licence, voix, voix_vue, progress=gr.Progress()):
    systeme = (systeme or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", systeme):
        raise gr.Error("Nom de système : lettres, chiffres, _ . - (64 caractères max).")
    if f"results/{systeme}.json" in api.list_repo_files(DEPOT, repo_type="dataset"):
        raise gr.Error(f"results/{systeme}.json existe déjà : choisissez un autre nom.")
    if zip_file is None:
        raise gr.Error("Ajoutez un zip contenant un fichier <id>.wav (ou .flac) par phrase.")
    ids = set(TEST.id)
    dossier = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(zip_file) as z:
        for info in z.infolist():
            nom = Path(info.filename).name
            stem, ext = os.path.splitext(nom)
            if stem in ids and ext.lower() in (".wav", ".flac") and not info.is_dir():
                (dossier / nom).write_bytes(z.read(info))
    meta = {k: v.strip() for k, v in dict(modele=modele, hf=hf, base=base, commercial=licence, voix=voix,
                                           voix_vue_entrainement=voix_vue).items() if v and v.strip()}
    return noter_dossier(dossier, systeme, meta, progress)


def noter_dossier(dossier, systeme, meta, progress):
    fichier = lambda i: next((dossier / f"{i}{e}" for e in (".wav", ".flac") if (dossier / f"{i}{e}").exists()), None)  # noqa: E731
    # comme bench/score.py : la partie bonus n'est notée que si le système l'a produite
    T = TEST[(TEST.partie != "bonus_marche") | TEST.id.map(lambda i: fichier(i) is not None)].reset_index(drop=True)
    files = [fichier(i) for i in T.id]
    manquants = [i for i, f in zip(T.id, files) if f is None]
    if len(manquants) == len(T):
        raise gr.Error("Aucun fichier du zip ne porte un identifiant du test (voir la colonne id de test_v2.csv).")
    refs = [S.norm(t) for t in T.text]
    ff = S.ffmpeg()
    wavs = [S.dec16(f, ff) if f else None for f in files]
    res = {"system": systeme, "test": FICHIER_TEST, "test_sha256": SHA_TEST, "n_phrases": len(T), "date": time.strftime("%Y-%m-%d"),
           "meta": meta, "juges": {}, "fichiers_manquants": manquants, "note_par": "Space Kimyayd/fon-tts-bench"}
    a_noter = [k for k, w in enumerate(wavs) if w is not None and len(w)]
    brutes = {}
    for d in range(0, len(a_noter), TRANCHE):
        lot = a_noter[d:d + TRANCHE]
        progress(d / max(len(a_noter), 1), desc=f"juge {JUGE} : {d}/{len(a_noter)} phrases")
        for k, h in zip(lot, gpu_transcrire(JUGE, [wavs[k] for k in lot])):
            brutes[k] = h
    hyps = [S.norm(brutes[k]) if k in brutes else "" for k in range(len(T))]
    e1 = [L.distance(r.split(), h.split()) for r, h in zip(refs, hyps)]
    e2 = [L.distance(S.sans_tons(r).split(), S.sans_tons(h).split()) for r, h in zip(refs, hyps)]
    ec = [L.distance(r, h) for r, h in zip(refs, hyps)]
    nw, nc = sum(len(r.split()) for r in refs), sum(len(r) for r in refs)
    j = {"wer": round(100 * sum(e1) / nw, 2), "wer_sans_tons": round(100 * sum(e2) / nw, 2), "cer": round(100 * sum(ec) / nc, 2),
         "mots": nw, "car": nc, "err_mots": e1, "err_mots_sans_tons": e2, "err_car": ec,
         "mots_par_phrase": [len(r.split()) for r in refs], "car_par_phrase": [len(r) for r in refs], "hypotheses": hyps}
    pp = {}
    for p in T.partie.unique():
        ix = [k for k, q in enumerate(T.partie) if q == p]
        w, c = sum(len(refs[k].split()) for k in ix), sum(len(refs[k]) for k in ix)
        pp[p] = {"n": len(ix), "wer": round(100 * sum(e1[k] for k in ix) / w, 2),
                 "wer_sans_tons": round(100 * sum(e2[k] for k in ix) / w, 2), "cer": round(100 * sum(ec[k] for k in ix) / c, 2)}
    j["par_partie"] = pp
    ranked = [pp[p]["wer"] for p in S.RANKED if p in pp]
    if len(ranked) == len(S.RANKED):
        j["classement"] = round(sum(ranked) / len(ranked), 2)
    res["juges"][JUGE] = j
    res["parties"] = list(T.partie)
    api.upload_file(path_or_fileobj=io.BytesIO(json.dumps(res, ensure_ascii=False, indent=1).encode("utf-8")),
                    path_in_repo=f"results/{systeme}.json", repo_type="dataset", repo_id=DEPOT,
                    commit_message=f"résultat {systeme} (test v2, noté sur le Space)")
    resume = (f"**{systeme}** : classement WER **{j.get('classement', '—')}**, {len(T) - len(manquants)}/{len(T)} phrases"
              + (f" ({len(manquants)} manquantes, comptées entièrement fausses)" if manquants else "") + "\n\n"
              + "| partie | WER | WER sans tons | CER |\n|---|---|---|---|\n"
              + "\n".join(f"| {NOMS_PARTIES.get(p, p)} | {v['wer']} | {v['wer_sans_tons']} | {v['cer']} |" for p, v in pp.items()))
    return resume, rafraichir()


# ------------------------------------------------------------------ interface
REGLES = """
**Principe.** Le TTS lit 304 phrases, dites par 13 voix dans les enregistrements réels, en 3 parties : parole courante (120),
conversation (80), Bible (104), plus un bonus marché (58, hors classement). Le juge `jml-w2vbert` (glouton, sans modèle de
langue) retranscrit l'audio. Plus la transcription est proche du texte, plus la voix est intelligible.
**Classement = moyenne du WER des 3 parties**, plus bas = meilleur. La ligne 🎙️ note les vrais enregistrements avec le même juge :
c'est un niveau de référence, pas un plafond absolu, car ils peuvent être bruités.

**Colonnes.** Voix disponibles = voix livrées avec le modèle (« + clonage » : il imite aussi une voix à partir d'un court
extrait). WER = moyenne des 3 parties. CER et Sans tons (WER sans les tons) = même moyenne pour ces mesures. Les colonnes
Parole courante, Conversation, Bible et Bonus marché donnent le WER de chaque partie. Toutes ces valeurs sont en %.
La vitesse se compare sur GPU et sur CPU : RTF = temps de calcul ÷ durée de l'audio produit (sous 1 : plus vite que le temps réel).
GPU : NVIDIA L40S ; CPU : 8 cœurs, sauf les valeurs marquées (T4 : Kaggle ; Cloud Run ; EPYC : chiffre donné par l'auteur du modèle, 16 pas). — = non mesuré. Manquants = phrases sans audio dans l'envoi, comptées entièrement fausses.

**Règles.** Aucun entraînement ni réglage sur les phrases ou locuteurs du test. Texte de la colonne `text` tel quel, aucune
retouche. Un fichier `<id>.wav` (ou `.flac`) par phrase, toute fréquence. **Fichier manquant = phrase entièrement fausse**, sauf
pour le bonus, noté seulement s'il est produit. L'intelligibilité n'est pas le naturel : ni ressemblance de voix, ni prosodie.
"""

with gr.Blocks(title="fon-tts-bench") as demo:
    gr.Markdown("# 🇧🇯 fon-tts-bench — classement TTS fon (privé)")
    gr.Markdown(REGLES)
    with gr.Tab("Classement"):
        table = gr.Dataframe(interactive=False, wrap=True,
                             datatype=["number", "markdown", "str"] + ["number"] * 7 + ["str", "str", "str", "number", "str"])
        rb = gr.Button("Rafraîchir")
    with gr.Tab("Noter un système"):
        with gr.Row():
            fichier = gr.File(label="Zip des audios (<id>.wav ou .flac)", file_types=[".zip"])
            systeme = gr.Textbox(label="Nom du système (results/<nom>.json)")
        with gr.Row():
            modele = gr.Textbox(label="Modèle")
            hf = gr.Textbox(label="Dépôt des poids (HF)")
            base = gr.Textbox(label="Base")
        with gr.Row():
            licence = gr.Textbox(label="Usage commercial (ex. no (CC-BY-NC 4.0))")
            voix = gr.Textbox(label="Voix utilisée (et vitesse)")
            voix_vue = gr.Textbox(label="Voix vue à l'entraînement ?")
        go = gr.Button("Noter", variant="primary")
        sortie = gr.Markdown()
    rb.click(rafraichir, outputs=[table])
    go.click(noter, inputs=[fichier, systeme, modele, hf, base, licence, voix, voix_vue], outputs=[sortie, table],
             concurrency_limit=1)
    demo.load(rafraichir, outputs=[table])

demo.queue(default_concurrency_limit=1).launch()
