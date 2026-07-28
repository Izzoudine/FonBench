"""FonBench — normalisation du texte fongbe et métriques ASR.

Ce module est LA référence des scores du leaderboard : le worker l'utilise,
et n'importe qui peut le réexécuter pour vérifier un résultat.

Métriques (un seul passage) :
  · Qualité      : WER, CER, MER, WIL (jiwer)
  · Segmentale   : WER_seg / CER_seg — texte dé-tonalisé (accents retirés).
                   Non biaisée : comparable même entre corpus qui ne marquent
                   pas les tons (ALFFA n'en met aucune, JML les met toutes).
  · Tonale       : WER_ton — taux d'erreur sur les seules marques tonales.
                   None si le corpus n'annote pas les tons (sinon biaisé).
  · Phare        : T-WER = WER_seg + 2·WER_ton (double pénalité tonale).
                   None là où WER_ton l'est.

Normalisation (références ET hypothèses) : NFC, minuscules, ponctuation
retirée (on garde lettres, diacritiques, chiffres, espaces), espaces réduits.
"""

from __future__ import annotations

import re
import unicodedata

import jiwer

FONBENCH_EVAL_VERSION = "0.3.0"

_WHITESPACE = re.compile(r"\s+")

# Voyelles fongbe (base, après minuscules/NFD).
_VOWELS = set("aeiouɛɔ")

# Marques tonales combinantes → symbole de ton.
_TONE_MARKS = {
    "́": "H",  # accent aigu — ton haut
    "̀": "L",  # accent grave — ton bas
    "̌": "R",  # caron — ton montant (rising)
    "̂": "F",  # circonflexe — ton descendant (falling)
    "̄": "M",  # macron — ton moyen
}
# Seuil : en dessous, le corpus n'annote pas vraiment les tons → WER_ton biaisé.
_TONE_ANNOTATION_THRESHOLD = 0.10


def normalize_fon(text: str) -> str:
    """Normalise un texte fongbe avant le calcul des métriques."""
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = "".join(
        ch
        for ch in text
        if unicodedata.category(ch)[0] in ("L", "M", "N") or ch.isspace()
    )
    return _WHITESPACE.sub(" ", text).strip()


def strip_tones(text: str) -> str:
    """Retire les marques diacritiques tonales, garde les lettres fongbe.

    ɖ, ɛ, ɔ, ŋ… sont des caractères atomiques (non décomposables) et restent ;
    seuls les accents combinants (á→a, ɔ́→ɔ, ě→e) tombent.
    """
    decomposed = unicodedata.normalize("NFD", text)
    without_marks = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return unicodedata.normalize("NFC", without_marks)


def tone_sequence(text: str) -> tuple[list[str], int]:
    """Séquence de tons (un par voyelle) + nombre de voyelles réellement marquées.

    Chaque voyelle donne un symbole : H/L/R/F/M selon sa marque, '.' si aucune.
    """
    d = unicodedata.normalize("NFD", text)
    seq: list[str] = []
    marked = 0
    i = 0
    while i < len(d):
        ch = d[i]
        if ch in _VOWELS:
            tone = "."
            j = i + 1
            while j < len(d) and unicodedata.category(d[j]) == "Mn":
                if d[j] in _TONE_MARKS:
                    tone = _TONE_MARKS[d[j]]
                j += 1
            if tone != ".":
                marked += 1
            seq.append(tone)
            i = j
        else:
            i += 1
    return seq, marked


def _levenshtein(a: list[str], b: list[str]) -> int:
    """Distance d'édition entre deux séquences (espace linéaire)."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def compute_metrics(references: list[str], hypotheses: list[str]) -> dict:
    """Toutes les métriques FonBench, sur des listes parallèles réf/hyp.

    Les paires dont la référence est vide après normalisation sont écartées.
    """
    if len(references) != len(hypotheses):
        raise ValueError(
            f"références ({len(references)}) et hypothèses ({len(hypotheses)}) "
            "doivent avoir la même longueur"
        )

    pairs = [
        (normalize_fon(ref), normalize_fon(hyp))
        for ref, hyp in zip(references, hypotheses)
    ]
    pairs = [(r, h) for r, h in pairs if r]
    if not pairs:
        raise ValueError("aucune référence non vide après normalisation")

    refs = [r for r, _ in pairs]
    hyps = [h for _, h in pairs]

    # --- Qualité (un passage jiwer) ---
    words = jiwer.process_words(refs, hyps)
    cer = jiwer.cer(refs, hyps)

    # --- Segmentale (dé-tonalisée) ---
    refs_seg = [strip_tones(r) for r in refs]
    hyps_seg = [strip_tones(h) for h in hyps]
    wer_seg = jiwer.wer(refs_seg, hyps_seg)
    cer_seg = jiwer.cer(refs_seg, hyps_seg)

    # --- Tonale ---
    tone_dist = tone_units = tone_marked = 0
    for r, h in zip(refs, hyps):
        rs, rm = tone_sequence(r)
        hs, _ = tone_sequence(h)
        tone_dist += _levenshtein(rs, hs)
        tone_units += len(rs)
        tone_marked += rm

    annotated = tone_units > 0 and (tone_marked / tone_units) >= _TONE_ANNOTATION_THRESHOLD
    wer_ton = round(tone_dist / tone_units, 4) if annotated else None
    twer = round(wer_seg + 2 * wer_ton, 4) if wer_ton is not None else None

    return {
        "wer": round(words.wer, 4),
        "cer": round(cer, 4),
        "mer": round(words.mer, 4),
        "wil": round(words.wil, 4),
        "wer_seg": round(wer_seg, 4),
        "cer_seg": round(cer_seg, 4),
        "wer_ton": wer_ton,
        "twer": twer,
        "tone_annotated": annotated,
        "num_utterances_scored": len(refs),
        "version": FONBENCH_EVAL_VERSION,
    }


if __name__ == "__main__":
    # Auto-tests : python fonbench_eval.py
    assert normalize_fon("Ɖò xwégbè,  é ɖù nǔ!") == "ɖò xwégbè é ɖù nǔ"
    assert strip_tones("étɛ́ ká ɖíe") == "etɛ ka ɖie", strip_tones("étɛ́ ká ɖíe")

    seq, marked = tone_sequence("étɛ́ ká ɖíe")  # é=H, ɛ́=H, á=H, í=H, e=.
    assert seq == ["H", "H", "H", "H", "."], seq
    assert marked == 4, marked

    # Erreur purement tonale : segmental parfait, tonal fautif
    m = compute_metrics(["étɛ́ ká ɖíe"], ["etɛ ka ɖie"])
    assert m["wer_seg"] == 0.0, m
    assert m["wer_ton"] and m["wer_ton"] > 0, m
    assert m["twer"] == round(0 + 2 * m["wer_ton"], 4), m

    # Corpus sans tons (type ALFFA) : wer_ton doit être None (non biaisé)
    m2 = compute_metrics(["un yi axi me"], ["un yi axi me"])
    assert m2["wer_ton"] is None and m2["twer"] is None, m2

    print("fonbench_eval OK —", compute_metrics(["étɛ́ ká ɖíe"], ["etɛ ka die"]))
