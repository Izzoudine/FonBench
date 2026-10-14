#!/usr/bin/env python3
"""FonBench — décodage CTC avec fusion d'un modèle de langue kenlm.

Le kenlm utilisé (JMLDataTicket/fon-ctc-afrihubert, dossier kenlm/) est un
LM 4-grammes **par mots**, entraîné sur du texte dé-tonalisé (29 caractères,
11 155 mots). C'est la configuration standard pour `pyctcdecode` : le
décodeur CTC caractère segmente sur l'espace, et le LM note chaque mot
candidat.

Deux garde-fous avant de faire confiance à un résultat :

1. Test de sanité — décoder avec alpha=0 (LM neutralisé) doit redonner
   *le même texte* que l'argmax glouton déjà publié pour ce modèle. Si ce
   n'est pas le cas, l'indexation du blank ou l'ordre du vocabulaire sont
   probablement faux, et rien de ce qui suit n'est fiable.
2. Éligibilité par vocabulaire — le kenlm ne connaît que 29 caractères
   fongbe dé-tonalisés en minuscules. Un modèle dont le vocabulaire de
   sortie s'écarte trop de cet ensemble (BPE, casse mixte, ponctuation)
   n'est pas un bon candidat à la fusion : le LM ne reconnaîtrait presque
   aucun mot produit.

    python decode_kenlm.py --model chrisjay/fonxlsr --limit 30
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import unicodedata

import numpy as np
import torch

RACINE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RACINE)
from fonbench_eval import accumulate, finalize, new_counters, strip_tones  # noqa: E402

KENLM_BIN = os.path.join(RACINE, "kenlm", "fon_4gram.binary")
KENLM_UNIGRAMS = os.path.join(RACINE, "kenlm", "fon_unigrams.txt")
# Valeurs publiées par JMLDataTicket (reports/resultats_afrihubert.json),
# mesurées sur leur split dev pour LEUR modèle — point de départ, pas une
# garantie de transfert à un autre vocabulaire.
ALPHA_DEFAUT = 0.6
BETA_DEFAUT = 0.0
BEAM_DEFAUT = 100


def vocab_du_modele(processor, taille_sortie: int) -> list[str]:
    """Liste ordonnée id -> caractère, alignée sur la taille RÉELLE de la
    couche de sortie du modèle (blank en position 0, convention pad_token_id
    == 0 == blank CTC).

    Le vocabulaire du tokenizer peut être plus grand que ce que le
    classifieur sait produire — vu en pratique (chrisjay/fonxlsr : 53
    entrées déclarées, 51 seulement dans `lm_head`, les deux dernières
    ("<s>"/"</s>" typiquement) ne correspondent à aucune ligne de poids et
    ne peuvent jamais apparaître dans les logits. On les exclut, avec un
    avertissement — ce n'est pas une perte d'information, elles n'en
    portaient aucune."""
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    vocab = tok.get_vocab()
    if max(vocab.values()) + 1 != taille_sortie:
        hors = {t: i for t, i in vocab.items() if i >= taille_sortie}
        print(f"  ⚠ vocabulaire tokenizer ({max(vocab.values())+1}) != sortie "
              f"modèle ({taille_sortie}) — jetons jamais produits par le "
              f"classifieur, exclus : {hors}")
    labels = [""] * taille_sortie
    for tok_str, idx in vocab.items():
        if idx < taille_sortie:
            labels[idx] = tok_str
    return labels


def detonaliser_label(lab: str) -> str:
    """Forme dé-tonalisée ET minuscule d'une unité de vocabulaire.

    Même règle que `strip_tones()` de fonbench_eval, appliquée label par
    label plutôt qu'au texte final, plus un passage en minuscules : le
    kenlm est construit sur du fongbe minuscule dé-tonalisé, donc casse et
    tons relèvent du même repli. Sans ça, un modèle à vocabulaire majuscule
    (facebook/wav2vec2-large-960h-lv60-self, hubert-large-ls960-ft) ne
    correspondrait à aucun mot du LM.
    """
    d = unicodedata.normalize("NFD", lab)
    sans = "".join(c for c in d if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", sans).lower()


def construire_table_fusion(labels: list[str]) -> tuple[list[str], list[list[int]]]:
    """Regroupe les indices de vocabulaire par forme dé-tonalisée.

    Le kenlm ne connaît que du texte dé-tonalisé (29 caractères) : la
    quasi-totalité de nos modèles gardent les tons dans leur vocabulaire
    (á, é, í… comme unités distinctes de a, e, i). Comparer les vocabulaires
    tel quels donnerait une fausse incompatibilité. On fusionne donc les
    classes tonales de sortie AVANT le décodage — au niveau des probabilités,
    pas du texte — puis on décode du dé-tonalisé de bout en bout.

    Renvoie (labels_reduits, groupes) où groupes[j] liste les indices
    originaux dont la forme dé-tonalisée est labels_reduits[j].
    """
    speciaux = {"<pad>", "[PAD]", "<s>", "</s>", "<unk>", "[UNK]"}
    par_forme: dict[str, list[int]] = {}
    for i, lab in enumerate(labels):
        if lab in speciaux:
            forme = ""  # fondu dans le blank
        elif lab == "|":
            forme = " "
        else:
            forme = detonaliser_label(lab)
        par_forme.setdefault(forme, []).append(i)
    formes = list(par_forme)
    # Le blank doit rester en position 0 pour pyctcdecode (convention "").
    if "" in formes:
        formes.remove("")
        formes.insert(0, "")
    else:
        formes.insert(0, "")
        par_forme[""] = []
    return formes, [par_forme[f] for f in formes]


def fusionner_logits(logprobs: np.ndarray, groupes: list[list[int]]) -> np.ndarray:
    """logsumexp des classes fusionnées, trame par trame."""
    from scipy.special import logsumexp

    T = logprobs.shape[0]
    out = np.full((T, len(groupes)), -60.0, dtype=np.float32)  # ~ -inf
    for j, idxs in enumerate(groupes):
        if idxs:
            out[:, j] = logsumexp(logprobs[:, idxs], axis=1)
    return out


def couverture_apres_fusion(labels_reduits: list[str]) -> tuple[float, list[str]]:
    """Après fusion, tout ce qui n'est pas dans l'alphabet kenlm signale un
    vrai problème de vocabulaire (langue différente, ponctuation…), pas
    juste des tons — c'est le bon moment pour juger l'éligibilité."""
    KENLM_ALPHABET = set("abcdefghijklmnopqrstuvwxyzɔɖɛ")
    vus, hors = 0, []
    for lab in labels_reduits:
        if lab in ("", " "):
            continue
        vus += 1
        if lab.lower() not in KENLM_ALPHABET:
            hors.append(lab)
    couverture = 1 - len(hors) / max(vus, 1)
    return couverture, hors


_UNIGRAMS: list[str] | None = None


def unigrammes() -> list[str]:
    """Chargés une fois : le .binary compilé ne les expose pas lui-même
    (contrairement au .arpa), pyctcdecode en a besoin séparément pour noter
    correctement les mots hors-vocabulaire pendant le beam search."""
    global _UNIGRAMS
    if _UNIGRAMS is None:
        _UNIGRAMS = [l.split()[0] for l in
                    open(KENLM_UNIGRAMS, encoding="utf-8") if l.strip()]
    return _UNIGRAMS


def construire_decodeur(labels_reduits: list[str], alpha: float, beta: float):
    from pyctcdecode import build_ctcdecoder

    return build_ctcdecoder(labels_reduits, kenlm_model_path=KENLM_BIN,
                            unigrams=unigrammes(), alpha=alpha, beta=beta)


def sanity_check(modele, processor, groupes, formes, arrays: list,
                 device: str, refs: list[str]) -> bool:
    """Le décodage fusionné sans LM (alpha=0) doit reproduire
    strip_tones(argmax glouton) : ça isole le seul effet de la fusion,
    avant d'ajouter le kenlm. Si ça diverge, la table de fusion ou
    l'indexation du blank sont probablement fausses."""
    from pyctcdecode import build_ctcdecoder

    neutre = build_ctcdecoder(formes)  # sans kenlm_model_path = pas de LM
    ok = 0
    for arr, ref in zip(arrays, refs):
        x = processor(arr, sampling_rate=16000, return_tensors="pt").input_values
        with torch.inference_mode():
            logits = modele(x.to(device)).logits[0].cpu()
        logprobs = torch.log_softmax(logits, dim=-1).numpy()

        ids = logits.argmax(-1)
        greedy = processor.batch_decode(ids.unsqueeze(0))[0].strip()
        fusion = fusionner_logits(logprobs, groupes)
        detonalise = neutre.decode(fusion, beam_width=1).strip()

        attendu = strip_tones(greedy).lower().replace(" ", "")
        if detonalise.lower().replace(" ", "") == attendu:
            ok += 1
    taux = ok / max(len(arrays), 1)
    print(f"  sanity check (fusion sans LM vs strip_tones(argmax)) : "
          f"{ok}/{len(arrays)} identiques ({taux*100:.0f} %)")
    return taux >= 0.8  # tolérance : espacement, ties d'argmax


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--subfolder", default=None)
    ap.add_argument("--private-model", action="store_true")
    ap.add_argument("--dataset", default="JMLdata/fon-test-v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--revision",
                    default="b1c2db22604e76763cd850c2b473e80bd84b4059")
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAUT)
    ap.add_argument("--beta", type=float, default=BETA_DEFAUT)
    ap.add_argument("--beam", type=int, default=BEAM_DEFAUT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-sanity", action="store_true",
                    help="ne pas vérifier alpha=0 contre l'argmax (déconseillé)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    args = ap.parse_args()

    from datasets import Audio, load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoConfig, AutoModelForCTC, AutoProcessor

    from audio import decode_audio  # noqa: E402

    hf_token = os.environ.get("HF_TOKEN")
    jeton_modele = hf_token if args.private_model else False
    commun = {"trust_remote_code": False, "token": jeton_modele}
    if args.subfolder:
        commun["subfolder"] = args.subfolder

    sha = args.model_revision or HfApi(token=jeton_modele).model_info(args.model).sha
    commun["revision"] = sha

    cfg = AutoConfig.from_pretrained(args.model, **commun)
    if cfg.model_type not in ("wav2vec2", "wav2vec2-bert", "hubert"):
        print(f"❌ architecture '{cfg.model_type}' non CTC-caractère standard "
              f"— non éligible sans adaptation, abandon.")
        return 1

    processor = AutoProcessor.from_pretrained(args.model, **commun)
    modele = AutoModelForCTC.from_pretrained(args.model, **commun
                                             ).to(args.device).eval()
    if getattr(modele.config, "adapter_attn_dim", None):
        try:
            modele.load_adapter("fon")
            processor.tokenizer.set_target_lang("fon")
        except Exception:  # noqa: BLE001
            pass

    # `lm_head` est le nom standard de la projection CTC finale chez
    # transformers (Wav2Vec2/HuBERT/Wav2Vec2-BERT ForCTC) ; on retombe sur
    # la config si un jour ce n'est pas le cas plutôt que de planter net.
    taille_sortie = getattr(getattr(modele, "lm_head", None), "out_features",
                            None) or modele.config.vocab_size
    labels = vocab_du_modele(processor, taille_sortie)
    formes, groupes = construire_table_fusion(labels)
    couverture, hors = couverture_apres_fusion(formes)
    print(f"vocabulaire : {len(labels)} unités -> {len(formes)} après fusion "
          f"tonale | couverture kenlm : {couverture*100:.0f} % | "
          f"hors alphabet : {hors[:10]}")
    if couverture < 0.85:
        print("❌ couverture insuffisante même après fusion des tons — vrai "
              "désaccord de vocabulaire (langue, ponctuation…). Non éligible, "
              "abandon.")
        return 1

    ds = load_dataset(args.dataset, split=args.split, revision=args.revision,
                      token=hf_token)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    ds = ds.cast_column("audio", Audio(decode=False))
    print(f"corpus : {len(ds)} énoncés sur {args.device}")

    arrays, refs = [], []
    for row in ds:
        try:
            arrays.append(decode_audio(row["audio"]))
            refs.append(row["transcription"])
        except Exception:  # noqa: BLE001
            continue

    if not args.skip_sanity:
        echantillon = min(15, len(arrays))
        if not sanity_check(modele, processor, groupes, formes,
                            arrays[:echantillon], args.device,
                            refs[:echantillon]):
            print("❌ le test de sanité échoue — table de fusion ou "
                  "indexation du blank probablement incorrectes. Abandon "
                  "plutôt que de publier un résultat non fiable.")
            return 1

    from pyctcdecode import build_ctcdecoder

    decodeur = construire_decodeur(formes, args.alpha, args.beta)
    # Vraiment sans LM (pas de kenlm_model_path du tout), pour une
    # comparaison honnête — alpha=0 avec un LM attaché n'est pas équivalent.
    neutre = build_ctcdecoder(formes)

    # Trois variantes, comme pour la tête tonale et le charlm : la
    # fusion à elle seule (déjà comparable à WER_seg d'origine) puis le
    # kenlm par-dessus, pour isoler ce que le LM apporte réellement.
    counters_detonalise = new_counters()
    counters_kenlm = new_counters()
    audio_s = compute_s = 0.0
    debut = time.time()
    for n, (arr, ref) in enumerate(zip(arrays, refs), 1):
        x = processor(arr, sampling_rate=16000, return_tensors="pt").input_values
        t0 = time.time()
        with torch.inference_mode():
            logits = modele(x.to(args.device)).logits[0].cpu()
        compute_s += time.time() - t0
        audio_s += len(arr) / 16000.0
        logprobs = torch.log_softmax(logits, dim=-1).numpy()
        fusion = fusionner_logits(logprobs, groupes)

        # Le beam search CTC+LM (CPU, largeur 100) domine largement le temps
        # total — c'est lui, pas le passage GPU, qui fixe la durée réelle.
        sans_lm = neutre.decode(fusion, beam_width=args.beam).strip()
        avec_lm = decodeur.decode(fusion, beam_width=args.beam).strip()

        # On score contre la référence D'ORIGINE (tonale), pas contre une
        # référence dé-tonalisée : c'est la convention de tout le classement,
        # où un système sans tons est pénalisé pour les tons manquants (cf.
        # whettenr/asr-fon-without-diacritics, WER 73,99 % / WER_seg 44,80 %).
        # finalize() en tire les deux lectures d'un seul comptage : `wer`
        # comparable aux autres lignes, `wer_seg` purement segmental. Scorer
        # contre du dé-tonalisé donnerait un WER flatteur et incomparable.
        accumulate(counters_detonalise, [ref], [sans_lm])
        accumulate(counters_kenlm, [ref], [avec_lm])
        if n % 100 == 0 or n == len(arrays):
            ecoule = time.time() - debut
            print(f"  {n}/{len(arrays)} — {ecoule:.0f}s écoulées, "
                  f"~{ecoule/n:.2f}s/énoncé", flush=True)

    m_det = finalize(counters_detonalise)
    m_lm = finalize(counters_kenlm)
    print("\nScores contre la référence d'origine (tonale), "
          "comme le reste du classement :")
    for nom, m in (("fusion seule, sans LM", m_det),
                  ("fusion + kenlm", m_lm)):
        print(f"  {nom:22s} WER {m['wer']*100:6.2f} %  CER {m['cer']*100:6.2f} %"
              f"  WER_seg {m['wer_seg']*100:6.2f} %  "
              f"CER_seg {m['cer_seg']*100:6.2f} %")

    print(json.dumps({
        "model_id": args.model, "model_revision": sha,
        "alpha": args.alpha, "beta": args.beta, "beam": args.beam,
        "rtfx": round(audio_s / compute_s, 3) if compute_s else None,
        "eval_seconds": round(compute_s, 1),
        "vocab_couverture": couverture,
        "detonalise_sans_lm": m_det,
        "detonalise_avec_kenlm": m_lm,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
