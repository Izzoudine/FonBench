"""fon-tts-bench — Space privé : classement TTS fon (pistes A et B) et notation d'un système envoyé en zip.

Les résultats vivent dans le jeu de données privé asrDIL/fonglab-tts-bench, dossier results/ : un JSON par système, au format
exact de bench/score.py (que ce soit une passe Kaggle ou une notation faite ici). La normalisation et les métriques viennent de
score_ref.py, copie inchangée de bench/score.py ; seuls le chargement et le placement GPU des juges sont adaptés (juges.py).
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
PISTES = {"A": ("test_1KI_01.csv", "Piste A — Bible (1 Rois 1, 104 phrases)"),
          "B": ("test_jml_parole.csv", "Piste B — parole courante JML (166 phrases, 10 locuteurs)")}
TRANCHE = 24  # phrases par créneau GPU


def charger_test(fichier):
    p = hf_hub_download(DEPOT, f"code/data/{fichier}", repo_type="dataset", token=TOKEN)
    h = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert h == S.TEST_SHA256[fichier], f"{fichier} modifié (sha256 {h})"
    return pd.read_csv(p, dtype=str).fillna(""), h


TESTS = {k: charger_test(f) for k, (f, _) in PISTES.items()}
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


def tableau(resultats, piste):
    fichier = PISTES[piste][0]
    lignes = []
    for r in resultats:
        if r.get("test") != fichier:
            continue
        m, j = r.get("meta") or {}, r.get("juges", {})
        g = lambda n, k: j.get(n, {}).get(k)  # noqa: E731
        humain = r["system"].removeprefix("B_") == "humain"
        lignes.append({
            "Système": ("🎙️ " if humain else "") + r["system"] + (" (vraie voix, plafond)" if humain else ""),
            "Modèle": m.get("modele", ""), "Voix": m.get("voix", ""),
            "WER JML": g("jml-w2vbert", "wer"), "WER sans tons JML": g("jml-w2vbert", "wer_sans_tons"), "CER JML": g("jml-w2vbert", "cer"),
            "WER fonasr": g("fonasr", "wer"), "WER sans tons fonasr": g("fonasr", "wer_sans_tons"), "CER fonasr": g("fonasr", "cer"),
            "Manquants": len(r.get("fichiers_manquants", [])), "Base": m.get("base", ""), "Licence commerciale": m.get("commercial", ""),
            "Voix vue à l'entraînement": m.get("voix_vue_entrainement", ""), "Poids": m.get("hf", ""), "Date": r.get("date", ""),
        })
    cols = ["Système", "Modèle", "Voix", "WER JML", "WER sans tons JML", "CER JML", "WER fonasr", "WER sans tons fonasr", "CER fonasr",
            "Manquants", "Base", "Licence commerciale", "Voix vue à l'entraînement", "Poids", "Date"]
    df = pd.DataFrame(lignes, columns=cols)
    return df.sort_values("WER JML", na_position="last").reset_index(drop=True) if len(df) else df


def rafraichir():
    r = lire_resultats()
    return tableau(r, "A"), tableau(r, "B")


# ------------------------------------------------------------------ notation
def noter(zip_file, piste, systeme, modele, hf, base, licence, voix, voix_vue, progress=gr.Progress()):
    piste = piste[0]
    systeme = (systeme or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", systeme):
        raise gr.Error("Nom de système : lettres, chiffres, _ . - (64 caractères max).")
    if piste == "B" and not systeme.startswith("B_"):
        systeme = "B_" + systeme
    if f"results/{systeme}.json" in api.list_repo_files(DEPOT, repo_type="dataset"):
        raise gr.Error(f"results/{systeme}.json existe déjà : choisissez un autre nom.")
    if zip_file is None:
        raise gr.Error("Ajoutez un zip contenant un fichier <id>.wav (ou .flac) par phrase.")

    ids = set(TESTS[piste][0].id)
    dossier = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(zip_file) as z:
        for info in z.infolist():
            nom = Path(info.filename).name
            stem, ext = os.path.splitext(nom)
            if stem in ids and ext.lower() in (".wav", ".flac") and not info.is_dir():
                (dossier / nom).write_bytes(z.read(info))
    meta = {k: v.strip() for k, v in dict(modele=modele, hf=hf, base=base, commercial=licence, voix=voix,
                                           voix_vue_entrainement=voix_vue).items() if v and v.strip()}
    return noter_dossier(dossier, piste, systeme, meta, progress)


def noter_humain(progress=gr.Progress()):
    """Plafond : note les vrais enregistrements des deux pistes, lus dans le jeu de données (jamais hors du Space)."""
    from huggingface_hub import snapshot_download
    resumes = []
    for piste, prefixe, systeme in (("A", "audio_humain", "humain"), ("B", "trackB/audio_humain", "B_humain")):
        d = Path(snapshot_download(DEPOT, repo_type="dataset", token=TOKEN, allow_patterns=[f"{prefixe}/*"]))
        meta = json.load(open(hf_hub_download(DEPOT, f"code/systems/meta/{systeme}.json", repo_type="dataset", token=TOKEN),
                              encoding="utf-8"))
        resumes.append(noter_dossier(d / prefixe, piste, systeme, meta, progress, remplacer=True)[0])
    return ("\n\n".join(resumes), *rafraichir())


def noter_dossier(dossier, piste, systeme, meta, progress, remplacer=False):
    T, sha = TESTS[piste]
    refs = [S.norm(t) for t in T.text]
    files = [next((dossier / f"{i}{e}" for e in (".wav", ".flac") if (dossier / f"{i}{e}").exists()), None) for i in T.id]
    manquants = [i for i, f in zip(T.id, files) if f is None]
    if len(manquants) == len(T):
        raise gr.Error("Aucun fichier du zip ne porte un identifiant du test (ex. 1KI01_001.wav, JML_000.wav).")
    ff = S.ffmpeg()
    wavs = [S.dec16(f, ff) if f else None for f in files]
    res = {"system": systeme, "test": PISTES[piste][0], "test_sha256": sha, "n_phrases": len(T), "date": time.strftime("%Y-%m-%d"),
           "meta": meta, "juges": {}, "fichiers_manquants": manquants, "note_par": "Space Kimyayd/fon-tts-bench"}
    for nom in JUGES.noms:
        a_noter = [k for k, w in enumerate(wavs) if w is not None and len(w)]
        hyp_brutes = {}
        for d in range(0, len(a_noter), TRANCHE):
            lot = a_noter[d:d + TRANCHE]
            progress(d / max(len(a_noter), 1), desc=f"juge {nom} : {d}/{len(a_noter)} phrases")
            for k, h in zip(lot, gpu_transcrire(nom, [wavs[k] for k in lot])):
                hyp_brutes[k] = h
        hyps = [S.norm(hyp_brutes[k]) if k in hyp_brutes else "" for k in range(len(T))]
        e1 = [L.distance(r.split(), h.split()) for r, h in zip(refs, hyps)]
        e2 = [L.distance(S.sans_tons(r).split(), S.sans_tons(h).split()) for r, h in zip(refs, hyps)]
        ec = [L.distance(r, h) for r, h in zip(refs, hyps)]
        nw, nc = sum(len(r.split()) for r in refs), sum(len(r) for r in refs)
        res["juges"][nom] = {"wer": round(100 * sum(e1) / nw, 2), "wer_sans_tons": round(100 * sum(e2) / nw, 2),
                             "cer": round(100 * sum(ec) / nc, 2), "mots": nw, "car": nc, "err_mots": e1, "err_mots_sans_tons": e2,
                             "err_car": ec, "mots_par_phrase": [len(r.split()) for r in refs],
                             "car_par_phrase": [len(r) for r in refs], "hypotheses": hyps}
    api.upload_file(path_or_fileobj=io.BytesIO(json.dumps(res, ensure_ascii=False, indent=1).encode("utf-8")),
                    path_in_repo=f"results/{systeme}.json", repo_type="dataset", repo_id=DEPOT,
                    commit_message=f"résultat {systeme} (piste {piste}, noté sur le Space)")
    j, f = res["juges"]["jml-w2vbert"], res["juges"]["fonasr"]
    resume = (f"**{systeme}** — piste {piste}, {len(T) - len(manquants)}/{len(T)} phrases"
              + (f" ({len(manquants)} manquantes, comptées entièrement fausses)" if manquants else "") + "\n\n"
              f"| juge | WER | WER sans tons | CER |\n|---|---|---|---|\n"
              f"| jml-w2vbert | {j['wer']} | {j['wer_sans_tons']} | {j['cer']} |\n| fonasr | {f['wer']} | {f['wer_sans_tons']} | {f['cer']} |")
    return (resume, *rafraichir())


# ------------------------------------------------------------------ interface
REGLES = """
**Principe.** Le TTS lit les phrases du test ; deux ASR indépendants (décodage glouton, sans modèle de langue) les retranscrivent.
Plus la transcription est proche du texte, plus la voix est intelligible. Classement par le **WER du juge `jml-w2vbert`**
(n'a jamais entendu la Bible) ; `fonasr` connaît la voix du lecteur de la Bible et la favorise. La ligne 🎙️ = vrais
enregistrements : le plafond humain pour chaque juge.

**Règles.** Aucun entraînement ni réglage sur les phrases du test (piste A : tout le livre 1KI ; piste B : tout le test officiel
JML). Texte de la colonne `text` tel quel, aucune retouche manuelle. Un fichier `<id>.wav` (ou `.flac`) par phrase, toute
fréquence. **Fichier manquant = phrase entièrement fausse.** L'intelligibilité n'est pas le naturel : ni ressemblance de
voix, ni prosodie, ni MOS ne sont mesurés.
"""

with gr.Blocks(title="fon-tts-bench") as demo:
    gr.Markdown("# 🇧🇯 fon-tts-bench — classement TTS fon (privé)")
    gr.Markdown(REGLES)
    with gr.Tab("Piste A — Bible"):
        gr.Markdown(PISTES["A"][1])
        ta = gr.Dataframe(interactive=False, wrap=True)
    with gr.Tab("Piste B — parole courante"):
        gr.Markdown(PISTES["B"][1] + ". Les modèles à clonage lisent chaque phrase avec la voix de son locuteur.")
        tb = gr.Dataframe(interactive=False, wrap=True)
    with gr.Tab("Noter un système"):
        with gr.Row():
            fichier = gr.File(label="Zip des audios (<id>.wav ou .flac)", file_types=[".zip"])
            with gr.Column():
                piste = gr.Radio(["A — Bible", "B — parole courante"], value="A — Bible", label="Piste")
                systeme = gr.Textbox(label="Nom du système (results/<nom>.json ; préfixe B_ ajouté pour la piste B)")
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
        humain = gr.Button("Noter les vrais enregistrements (plafond, pistes A et B)", size="sm")
    rb = gr.Button("Rafraîchir")
    rb.click(rafraichir, outputs=[ta, tb])
    go.click(noter, inputs=[fichier, piste, systeme, modele, hf, base, licence, voix, voix_vue], outputs=[sortie, ta, tb],
             concurrency_limit=1)
    humain.click(noter_humain, outputs=[sortie, ta, tb], concurrency_limit=1)
    demo.load(rafraichir, outputs=[ta, tb])

demo.queue(default_concurrency_limit=1).launch()
