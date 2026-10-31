"""fon-tts-bench — score one system: intelligibility of the synthesised audio, judged by TWO independent Fon ASR models
(greedy CTC decoding, no language model, so an LM cannot repair a bad pronunciation).

  judge 1  fonasr 0.9      w2v-BERT 2.0 fine-tuned by fonglab (asrDIL/fonglab-asr-w2vbert, fonasr/), syllable units, saw Bible audio
  judge 2  jml-w2vbert     w2v-BERT-2.0-cpt CTC by JaimeMaLangue (JaimeMaLangue/fon-best-asr-rover3-w2vb_xlsr_omni-v1), trained on JML v2.1
                           only: never heard the Bible reader -> independent of the Bible domain

Input : a folder with one WAV/FLAC per test sentence, named <id>.wav (any sample rate, mono or stereo; resampled to 16 kHz by ffmpeg).
Output: results/<system>.json with, per judge, WER / tone-free WER / CER on the whole test set and the per-sentence errors
        (needed for the paired bootstrap of compare.py). Missing files count as fully wrong (100 % of their words), except in
        the v2 bonus part (no human audio for it), where a missing file is simply left out.
        For a test set with a `partie` column (v2), the scores are also given per part, and "classement" = mean WER of the
        ranked parts (parole_courante, conversation, bible).

Usage:
  HF_TOKEN=... python bench/score.py --system my_tts --wav-dir out/my_tts [--test data/test_v2.csv] [--meta meta.json]
"""
import argparse, hashlib, json, os, subprocess, sys, time, unicodedata as ud
from pathlib import Path
import numpy as np, pandas as pd, torch
from rapidfuzz.distance import Levenshtein as L

ROOT = Path(__file__).resolve().parents[1]
TEST_SHA256 = {"test_v2.csv": "7d26e37afe3f050a0a4f6e86d7ce9b63e60f81e8d8a1c6e0714d845a0ab8e7d9",          # v2 (default, leaderboard)
               "test_1KI_01.csv": "396ea1317a34383b6f9cdd0866b847908742bf67b904fab536f824a5737c053d",       # v1 track A, Bible
               "test_jml_parole.csv": "76ceb4f5b78ce379c82ffec119207af4ec7a8e1c53249ae400c4d34bae8c14b1"}   # v1 track B, JML
RANKED = ("parole_courante", "conversation", "bible")   # v2: the ranking is the mean of these parts; bonus_marche is reported only
TONES = {"̀", "́", "̌"}


def norm(t):
    """Reference / hypothesis normalisation shared by both judges: NFD lowercase, keep letters, digits, apostrophe and the 3 tone
    marks, drop punctuation, collapse spaces, back to NFC."""
    return " ".join(ud.normalize("NFC", "".join(c for c in ud.normalize("NFD", str(t).lower()) if c.isalnum() or c in " '̀́̌")).split())


def sans_tons(t):
    return ud.normalize("NFC", "".join(c for c in ud.normalize("NFD", t) if c not in TONES))


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def dec16(path, ff):
    r = subprocess.run([ff, "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"], capture_output=True)
    return np.frombuffer(r.stdout, np.float32).copy()


def load_judges(cache):
    from huggingface_hub import snapshot_download
    tok = os.environ.get("HF_TOKEN")
    a = Path(snapshot_download("asrDIL/fonglab-asr-w2vbert", token=tok, allow_patterns=["fonasr/*"], local_dir=str(cache / "fonasr")))
    os.environ.setdefault("FONASR_DIR", str(a / "fonasr")); sys.path.insert(0, str(a))
    import fonasr
    j = Path(snapshot_download("JaimeMaLangue/fon-best-asr-rover3-w2vb_xlsr_omni-v1", token=tok, local_dir=str(cache / "jml"),
                               allow_patterns=["code/*", "encodeurs/w2v-bert-2.0-fongbe-cpt/*", "modeles/w2vbert-cpt/*"]))
    sys.path.insert(0, str(j / "code")); import entrainer
    e = torch.load(j / "modeles/w2vbert-cpt/modele-moyenne.pt", map_location="cpu", weights_only=False)
    unites = json.loads((j / "modeles/w2vbert-cpt/unites.json").read_text(encoding="utf-8")); enc = str(j / "encodeurs/w2v-bert-2.0-fongbe-cpt")
    jm = entrainer.ModeleCTC(enc, e["n_sorties"], float(e.get("masque_temps", 0.05)), float(e.get("abandon_couches", 0.0)), 0.0,
                             somme=bool(e.get("sonde_somme", False)), langue_adaptateur=e.get("langue_adaptateur", ""))
    miss, unexp = jm.load_state_dict(e["modele"], strict=False)
    assert all(k.endswith("masked_spec_embed") for k in miss + unexp), (miss[:3], unexp[:3])
    jm.eval(); ent = entrainer.Entrees(jm.type, enc); voc = [""] + unites

    def jml(w):
        with torch.no_grad():
            x, mk = ent([w]); lg, lon = jm(x, mk); ids = lg[0, :int(lon[0])].argmax(-1).tolist()
        out, prev = [], None
        for i in ids:
            if i != prev and i != 0: out.append(voc[i])
            prev = i
        return " ".join("".join(out).replace("|", " ").split())

    return {"fonasr": lambda w: fonasr.transcribe(w, lm=False), "jml-w2vbert": jml}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, help="name of the system (results/<system>.json)")
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--test", default=str(ROOT / "data/test_v2.csv"))
    ap.add_argument("--meta", help="optional JSON with the system card (model, base, licence, voice...)")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--cache", default=str(ROOT / ".cache"))
    a = ap.parse_args()
    if Path(a.test).name in TEST_SHA256:
        h = hashlib.sha256(Path(a.test).read_bytes()).hexdigest()
        assert h == TEST_SHA256[Path(a.test).name], f"test file modified (sha256 {h}): results would not be comparable"
    T = pd.read_csv(a.test, dtype=str).fillna(""); W = Path(a.wav_dir); ff = ffmpeg()
    if "partie" not in T.columns: T["partie"] = "all"
    have = lambda i: any((W / f"{i}{ext}").exists() for ext in (".wav", ".flac"))
    T = T[(T.partie != "bonus_marche") | T.id.map(have)].reset_index(drop=True)      # bonus: scored only when the system produced it
    refs = [norm(t) for t in T.text]
    judges = load_judges(Path(a.cache))
    res = {"system": a.system, "test": Path(a.test).name, "test_sha256": hashlib.sha256(Path(a.test).read_bytes()).hexdigest(),
           "n_phrases": len(T), "date": time.strftime("%Y-%m-%d"), "meta": json.load(open(a.meta, encoding="utf-8")) if a.meta else {}, "juges": {}}
    files = [next((W / f"{i}{ext}" for ext in (".wav", ".flac") if (W / f"{i}{ext}").exists()), None) for i in T.id]
    res["fichiers_manquants"] = [i for i, f in zip(T.id, files) if f is None]
    wavs = [dec16(f, ff) if f else None for f in files]
    for name, fn in judges.items():
        hyps = [norm(fn(w)) if w is not None and len(w) else "" for w in wavs]
        e1 = [L.distance(r.split(), h.split()) for r, h in zip(refs, hyps)]
        e2 = [L.distance(sans_tons(r).split(), sans_tons(h).split()) for r, h in zip(refs, hyps)]
        ec = [L.distance(r, h) for r, h in zip(refs, hyps)]
        nw, nc = sum(len(r.split()) for r in refs), sum(len(r) for r in refs)
        res["juges"][name] = {"wer": round(100 * sum(e1) / nw, 2), "wer_sans_tons": round(100 * sum(e2) / nw, 2), "cer": round(100 * sum(ec) / nc, 2),
                              "mots": nw, "car": nc, "err_mots": e1, "err_mots_sans_tons": e2, "err_car": ec,
                              "mots_par_phrase": [len(r.split()) for r in refs], "car_par_phrase": [len(r) for r in refs], "hypotheses": hyps}
        pp = {}
        for p in T.partie.unique():
            ix = [k for k, q in enumerate(T.partie) if q == p]
            w, c = sum(len(refs[k].split()) for k in ix), sum(len(refs[k]) for k in ix)
            pp[p] = {"n": len(ix), "wer": round(100 * sum(e1[k] for k in ix) / w, 2), "wer_sans_tons": round(100 * sum(e2[k] for k in ix) / w, 2),
                     "cer": round(100 * sum(ec[k] for k in ix) / c, 2)}
        res["juges"][name]["par_partie"] = pp
        ranked = [pp[p]["wer"] for p in RANKED if p in pp]
        if len(ranked) == len(RANKED): res["juges"][name]["classement"] = round(sum(ranked) / len(ranked), 2)
        print(f"{a.system} {name}: WER {res['juges'][name]['wer']} | sans tons {res['juges'][name]['wer_sans_tons']} | CER {res['juges'][name]['cer']}"
              f" | par partie {({p: v['wer'] for p, v in pp.items()})} | classement {res['juges'][name].get('classement', '-')}", flush=True)
    res["parties"] = list(T.partie)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(a.out) / f"{a.system}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
