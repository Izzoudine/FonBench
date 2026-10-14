#!/usr/bin/env python3
"""JMLDataTicket/fon-ctc-afrihubert — avec restauration des tons.

Ce système a deux têtes CTC sur un encodeur partagé : une tête caractères
qui vise du texte DÉ-TONALISÉ, et une tête tonale auxiliaire qui prédit une
classe par voyelle. Le code d'origine ne recombine jamais les deux : il
publie du texte sans tons, et évalue la tête tonale à part.

Conséquence sur le classement : le modèle domine largement le WER_seg
(18,3 % contre 38,6 % au deuxième) mais s'écroule sur le T-WER, parce que
son WER_ton mesure une absence — aucun ton produit — et non une erreur.
Le chiffre est exact, mais il décrit mal le système : les tons SONT prédits,
simplement jamais écrits.

Ce script rebranche la tête tonale sur la sortie caractères avant de
mesurer. Deux alignements sont comparés, parce qu'aucun n'est évident :

  positionnel  la tête tonale est entraînée à émettre une étiquette par
               voyelle (cf. `tons_par_voyelle`) ; sa sortie CTC décodée
               s'apparie donc rang par rang avec les voyelles du texte.
  trame        les deux têtes lisent les mêmes trames de l'encodeur : on
               relève la prédiction tonale à la trame exacte où la tête
               caractères a émis la voyelle.

Le script affiche les métriques dans les trois cas — sans tons, positionnel,
par trame — pour que le gain soit visible et le choix argumenté.

    python eval_fon_ctc_tons.py --checkpoint fon-ctc-v1.0-averaged.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import unicodedata

import torch
import torch.nn as nn

RACINE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RACINE)
from fonbench_eval import accumulate, finalize, new_counters  # noqa: E402

DEPOT = "JMLDataTicket/fon-ctc-afrihubert"
# Le checkpoint embarque les 211 tenseurs de l'encodeur : le dépôt public ne
# sert qu'à fournir la forme. 768 = AfriHuBERT, 1024 = le juge MMS-300M.
ARCHIS = {768: "ajesujoba/AfriHuBERT", 1024: "facebook/mms-300m"}

# Voyelles fongbe — même définition que `fon_tok.VOYELLES`, sans quoi
# l'appariement ton/voyelle se décalerait.
VOYELLES = frozenset("aeiou") | {"ɔ", "ɛ"}

# Les quatre classes que la tête tonale sait prédire, et leur diacritique.
# DESCENDANT et MOYEN existent dans leur alphabet mais sont hors du jeu
# entraîné : ils sont repliés sur NA à l'entraînement, donc jamais émis.
DIACRITIQUE = {"HAUT": "́", "BAS": "̀", "MONTANT": "̌", "NA": ""}


class FonCTCModel(nn.Module):
    """Reprise fidèle de `scripts/train_ctc.py` du dépôt évalué."""

    def __init__(self, encoder_id: str, n_char: int, n_tone: int):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(encoder_id)
        self.encoder.config.apply_spec_augment = False
        d = self.encoder.config.hidden_size
        self.char_head = nn.Linear(d, n_char + 1)   # +1 = blank CTC (id 0)
        self.tone_head = nn.Linear(d, n_tone + 1)

    def forward(self, wav):
        h = self.encoder(wav, attention_mask=None).last_hidden_state
        return self.char_head(h), self.tone_head(h)


def normalize_wav(x: torch.Tensor) -> torch.Tensor:
    """Normalisation d'entrée du dépôt évalué — à reproduire à l'identique."""
    x = x - x.mean()
    return x / (x.std() + 1e-7)


def ctc_reduire(ids: list[int], blank: int = 0):
    """Replie les répétitions et retire le blank, en gardant les trames.

    Renvoie (etiquettes, trames) : la trame est celle où l'étiquette a été
    émise, ce qui permet d'apparier les deux têtes au même instant.
    """
    labels, trames, precedent = [], [], None
    for t, i in enumerate(ids):
        if i != blank and i != precedent:
            labels.append(i)
            trames.append(t)
        precedent = i
    return labels, trames


def restaurer_positionnel(texte: str, classes: list[str]) -> tuple[str, int]:
    """Repose les tons sur les voyelles, dans l'ordre.

    Renvoie aussi l'écart entre le nombre de voyelles et le nombre
    d'étiquettes : c'est la mesure de désalignement des deux têtes.
    """
    sortie, i = [], 0
    for c in texte:
        sortie.append(c)
        if c in VOYELLES:
            sortie.append(DIACRITIQUE.get(classes[i], "") if i < len(classes) else "")
            i += 1
    ecart = abs(i - len(classes))
    return unicodedata.normalize("NFC", "".join(sortie)), ecart


def restaurer_par_trame(texte_ids, trames_char, inv_char,
                        tone_ids, classes_tone) -> str:
    """Relève la prédiction tonale à la trame où la voyelle a été émise.

    Les deux têtes lisent la même sortie d'encodeur : à la trame où la tête
    caractères pose une voyelle, la tête tonale a un avis sur son ton. On
    cherche la classe non-blank la plus proche, dans une petite fenêtre —
    sous CTC, l'étiquette n'est pas forcément sur la trame exacte.
    """
    FENETRE = 4
    sortie = []
    for ident, t in zip(texte_ids, trames_char):
        c = inv_char.get(ident, "")
        sortie.append(c)
        if c not in VOYELLES:
            continue
        classe = "NA"
        for d in range(FENETRE + 1):
            for tt in (t + d, t - d):
                if 0 <= tt < len(tone_ids) and tone_ids[tt] != 0:
                    classe = classes_tone[tone_ids[tt] - 1]
                    break
            else:
                continue
            break
        sortie.append(DIACRITIQUE.get(classe, ""))
    return unicodedata.normalize("NFC", "".join(sortie))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="fon-ctc-v1.0-averaged.pt")
    ap.add_argument("--archi", default=None)
    ap.add_argument("--dataset", default="JMLdata/fon-test-v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--revision",
                    default="b1c2db22604e76763cd850c2b473e80bd84b4059")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    args = ap.parse_args()

    from datasets import Audio, load_dataset
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN requis : le dépôt du modèle et le corpus sont privés.")

    local = snapshot_download(DEPOT, token=token, allow_patterns=["fon_tok/*"])
    sys.path.insert(0, local)
    from fon_tok import CLASSES_TONALES, FonTokenizer  # noqa: E402

    tok = FonTokenizer()
    sha = HfApi(token=token).model_info(DEPOT).sha
    ck = torch.load(hf_hub_download(DEPOT, args.checkpoint, token=token),
                    map_location="cpu", weights_only=False)
    largeur = ck["model"]["char_head.weight"].shape[1]
    archi = args.archi or ARCHIS.get(largeur)
    n_char = ck["model"]["char_head.weight"].shape[0] - 1
    n_tone = ck["model"]["tone_head.weight"].shape[0] - 1
    print(f"checkpoint : {args.checkpoint} | ossature {archi} | "
          f"|V|={n_char} | tons={n_tone} ({', '.join(CLASSES_TONALES)})")

    model = FonCTCModel(archi, n_char, n_tone)
    manquants, surplus = model.load_state_dict(ck["model"], strict=False)
    if manquants or surplus:
        sys.exit(f"poids incompatibles : {len(manquants)} / {len(surplus)}")
    model = model.to(args.device).eval()
    n_params = sum(p.numel() for p in model.parameters())

    ds = load_dataset(args.dataset, split=args.split, revision=args.revision,
                      token=token)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    ds = ds.cast_column("audio", Audio(decode=False))
    print(f"corpus : {len(ds)} énoncés sur {args.device}")

    sys.path.insert(0, os.path.join(RACINE))
    from evaluate import decode_audio  # noqa: E402

    # Trois mesures menées en parallèle sur les mêmes hypothèses : c'est ce
    # qui rend le gain attribuable à la restauration, et à rien d'autre.
    compteurs = {k: new_counters() for k in ("sans", "positionnel", "trame")}
    audio_s = compute_s = 0.0
    illisibles = ecart_total = n_voyelles = 0

    for n, row in enumerate(ds, 1):
        try:
            wav = decode_audio(row["audio"])
        except Exception:  # noqa: BLE001 — énoncé illisible, pas la faute du modèle
            illisibles += 1
            continue
        x = normalize_wav(torch.from_numpy(wav)).unsqueeze(0).to(args.device)
        t0 = time.time()
        with torch.inference_mode():
            char_logits, tone_logits = model(x)
        compute_s += time.time() - t0
        audio_s += len(wav) / 16000.0

        char_ids = char_logits.argmax(-1)[0].tolist()
        tone_ids = tone_logits.argmax(-1)[0].tolist()
        labels, trames = ctc_reduire(char_ids)
        sans = tok.ctc_decode(char_ids)
        classes = [CLASSES_TONALES[i - 1] for i, _ in zip(*ctc_reduire(tone_ids))
                   if 0 < i <= len(CLASSES_TONALES)] if tone_ids else []

        pos, ecart = restaurer_positionnel(sans, classes)
        ecart_total += ecart
        n_voyelles += sum(1 for c in sans if c in VOYELLES)
        trame = restaurer_par_trame(labels, trames, tok.inv, tone_ids,
                                    list(CLASSES_TONALES))

        ref = [row["transcription"]]
        accumulate(compteurs["sans"], ref, [sans])
        accumulate(compteurs["positionnel"], ref, [pos])
        accumulate(compteurs["trame"], ref, [trame])
        if n % 250 == 0:
            print(f"  {n}/{len(ds)} — RTFx {audio_s/compute_s:.1f}", flush=True)

    if illisibles:
        print(f"  {illisibles} énoncés illisibles écartés")
    print(f"  désalignement ton/voyelle : {ecart_total} étiquettes sur "
          f"{n_voyelles} voyelles ({100*ecart_total/max(n_voyelles,1):.1f} %)")

    rtfx = round(audio_s / compute_s, 3) if compute_s else None
    resultats = {}
    for nom, c in compteurs.items():
        m = finalize(c)
        resultats[nom] = m
        t = f"{m['twer']*100:.2f}" if m["twer"] is not None else "—"
        ton = f"{m['wer_ton']*100:.2f}" if m["wer_ton"] is not None else "—"
        print(f"  {nom:12s} WER_seg {m['wer_seg']*100:6.2f} %  "
              f"WER_ton {ton:>6} %  T-WER {t:>6} %")

    print(json.dumps({
        "model_id": f"{DEPOT}:{args.checkpoint}",
        "model_revision": f"{sha}:{args.checkpoint}",
        "architecture": model.encoder.config.model_type,
        "base_model": archi, "decoder_type": "ctc", "model_params": n_params,
        "rtfx": rtfx, "eval_seconds": round(compute_s, 1),
        "device": args.device,
        "desalignement_pct": round(100 * ecart_total / max(n_voyelles, 1), 2),
        "variantes": resultats,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
