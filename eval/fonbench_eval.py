"""FonBench — normalisation du texte fongbe et métriques ASR.

Ce module est LA référence des scores du leaderboard : le worker l'utilise,
et n'importe qui peut le réexécuter pour vérifier un résultat.

Règles de normalisation (appliquées aux références ET aux hypothèses) :
  1. Unicode NFC — les diacritiques (ɖ, ɛ, ɔ, tons) ont plusieurs encodages
     possibles ; sans NFC, deux textes identiques à l'œil compteraient
     comme différents.
  2. Minuscules.
  3. Suppression de la ponctuation (tout ce qui n'est pas lettre, signe
     diacritique, chiffre ou espace). Les tons et caractères spéciaux du
     fongbe sont conservés.
  4. Espaces multiples réduits à un seul.
"""

from __future__ import annotations

import re
import unicodedata

import jiwer

FONBENCH_EVAL_VERSION = "0.2.0"

_WHITESPACE = re.compile(r"\s+")


def normalize_fon(text: str) -> str:
    """Normalise un texte fongbe avant le calcul du WER/CER."""
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    # Garde lettres (L*), diacritiques combinants (M*), chiffres (N*), espaces.
    text = "".join(
        ch
        for ch in text
        if unicodedata.category(ch)[0] in ("L", "M", "N") or ch.isspace()
    )
    return _WHITESPACE.sub(" ", text).strip()


def strip_tones(text: str) -> str:
    """Retire les marques diacritiques tonales (accents) d'un texte normalisé.

    Les tons du fongbe s'écrivent avec des accents combinants (á, ɔ́, ě, ǐ…).
    On décompose en NFD puis on supprime les marques non-espaçantes (Mn) :
    seuls les accents tombent. Les LETTRES fongbe (ɖ, ɛ, ɔ, ŋ…) sont des
    caractères atomiques — elles ne se décomposent pas et sont conservées.

    Sert au WER/CER « insensibles aux tons » : mesure la justesse phonétique
    de base, indépendamment de la convention de marquage tonal (qui diffère
    d'un corpus à l'autre — ALFFA n'en met aucune, JML les met toutes).
    """
    decomposed = unicodedata.normalize("NFD", text)
    without_marks = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return unicodedata.normalize("NFC", without_marks)


def compute_metrics(references: list[str], hypotheses: list[str]) -> dict:
    """WER et CER sur des listes parallèles de références/hypothèses.

    Les paires dont la référence est vide après normalisation sont écartées
    (elles rendraient le WER indéfini).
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

    # Variante sans tons : mêmes paires, accents retirés des deux côtés.
    refs_nt = [strip_tones(r) for r in refs]
    hyps_nt = [strip_tones(h) for h in hyps]

    return {
        "wer": round(jiwer.wer(refs, hyps), 4),
        "cer": round(jiwer.cer(refs, hyps), 4),
        "wer_notone": round(jiwer.wer(refs_nt, hyps_nt), 4),
        "cer_notone": round(jiwer.cer(refs_nt, hyps_nt), 4),
        "num_utterances_scored": len(refs),
        "version": FONBENCH_EVAL_VERSION,
    }


if __name__ == "__main__":
    # Auto-test rapide : python fonbench_eval.py
    assert normalize_fon("Ɖò xwégbè,  é ɖù nǔ!") == "ɖò xwégbè é ɖù nǔ"
    # NFC : "ɖ" précomposé vs décomposé doivent converger
    assert normalize_fon("é") == normalize_fon("é")
    perfect = compute_metrics(["ɖò xwégbè"], ["Ɖò xwégbè !"])
    assert perfect["wer"] == 0.0 and perfect["cer"] == 0.0, perfect
    partial = compute_metrics(["un yì axi mɛ"], ["un yi axi mɛ"])
    assert 0 < partial["wer"] <= 0.5, partial

    # strip_tones : retire les accents, garde les lettres fongbe
    assert strip_tones("étɛ́ ká ɖíe") == "etɛ ka ɖie", strip_tones("étɛ́ ká ɖíe")
    # Une erreur purement tonale : WER=100% mais WER sans tons=0%
    tone_only = compute_metrics(["un yì axi mɛ"], ["un yi axi mɛ"])
    assert tone_only["wer"] > 0 and tone_only["wer_notone"] == 0.0, tone_only
    print("fonbench_eval OK —", tone_only)
