"""FonBench — fine-tuning CTC (wav2vec2 / w2v-BERT / MMS) sur le fongbe.

Données : split `JMLdata/fon-split-v1.0`, matérialisé localement en
parquet. Le split garantit des locuteurs disjoints entre train, dev et
test — vérifié : 471 locuteurs à l'entraînement, 45 au test, aucun en
commun — et une coupure temporelle sur le texte. C'est ce qui rend le
score final honnête.

Échantillonnage : quand on n'entraîne pas sur les 93 h, on tire un
sous-ensemble en **préservant la diversité des locuteurs** (on prend un peu
de chaque voix plutôt que tout de quelques-unes) : c'est ce qui compte le
plus pour la généralisation, davantage que le volume brut.

Exemple :
    python finetune/train_ctc.py \
        --base facebook/mms-300m --hours 30 --epochs 3 --batch 8

Sortie : ./runs/<nom>/ (checkpoints + processor), prêt pour l'évaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import unicodedata
from dataclasses import dataclass

import numpy as np
import torch
from datasets import Audio, load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Exactement le même décodage qu'à l'évaluation : c'est ce qui garantit
# qu'un modèle voit à l'entraînement le signal qu'il verra au test.
from evaluate import decode_audio  # noqa: E402

from transformers import (
    AutoFeatureExtractor,
    AutoModelForCTC,
    Trainer,
    TrainingArguments,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor,
)

TRAIN_DIR = os.environ.get("TRAIN_DIR", "/root/data/jml-train-v1")
DEV_DIR = os.environ.get("DEV_DIR", "/root/data/jml-dev-v1")


# --- texte ------------------------------------------------------------

_KEEP = re.compile(r"[^\w\sɖɛɔŋƒʋàáâǎèéêěìíîǐòóôǒùúûǔ]", re.UNICODE)


def clean_text(text: str) -> str:
    """Normalisation d'entraînement : cohérente avec fonbench_eval.

    On garde les tons et les lettres fongbe (ils font partie de la cible),
    on retire la ponctuation qui n'est pas prononcée.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = _KEEP.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_vocab(texts: list[str], out_path: str) -> str:
    chars = sorted({c for t in texts for c in t})
    vocab = {c: i for i, c in enumerate(chars)}
    vocab["|"] = vocab.pop(" ", len(vocab))  # séparateur de mots CTC
    vocab["[UNK]"] = len(vocab)
    vocab["[PAD]"] = len(vocab)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    return out_path


# --- échantillonnage ---------------------------------------------------

def sample_hours(ds, hours: float, seed: int = 42):
    """Sous-ensemble d'environ `hours` heures, équilibré par locuteur."""
    if hours <= 0:
        return ds
    by_speaker: dict[str, list[int]] = {}
    for i, spk in enumerate(ds["recorded_by"]):
        by_speaker.setdefault(spk or "?", []).append(i)

    rng = random.Random(seed)
    for idxs in by_speaker.values():
        rng.shuffle(idxs)

    durations = ds["duration_sec"]
    target = hours * 3600
    chosen: list[int] = []
    total = 0.0
    # Tour de rôle entre locuteurs : chacun contribue un peu avant qu'un
    # seul ne domine l'échantillon.
    pointers = {spk: 0 for spk in by_speaker}
    speakers = list(by_speaker)
    while total < target:
        progressed = False
        for spk in speakers:
            p = pointers[spk]
            if p >= len(by_speaker[spk]):
                continue
            i = by_speaker[spk][p]
            pointers[spk] += 1
            chosen.append(i)
            total += float(durations[i] or 0)
            progressed = True
            if total >= target:
                break
        if not progressed:  # plus rien à prendre
            break
    print(f"  échantillon : {len(chosen)} énoncés, {total / 3600:.2f} h, "
          f"{len(by_speaker)} locuteurs")
    return ds.select(chosen)


# --- collate ------------------------------------------------------------

@dataclass
class CTCCollator:
    """Assemble les lots, quelle que soit la convention d'entrée du modèle.

    wav2vec2 / HuBERT consomment le signal brut (`input_values`) ; w2v-BERT
    et Seamless consomment des mel-spectrogrammes (`input_features`).
    """

    processor: object
    input_key: str = "input_values"

    def __call__(self, features: list[dict]) -> dict:
        inputs = [{self.input_key: f[self.input_key]} for f in features]
        labels = [{"input_ids": f["labels"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            inputs, padding=True, return_tensors="pt"
        )
        # transformers 5.x : `as_target_processor()` n'existe plus,
        # on passe directement par le tokenizer.
        lab = self.processor.tokenizer.pad(
            labels, padding=True, return_tensors="pt"
        )
        # -100 = position ignorée par la perte CTC
        batch["labels"] = lab["input_ids"].masked_fill(
            lab.attention_mask.ne(1), -100
        )
        return batch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="facebook/mms-300m",
                    help="modèle pré-entraîné de départ")
    ap.add_argument("--hours", type=float, default=30.0,
                    help="heures d'entraînement (0 = tout)")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    name = args.name or (
        f"{args.base.split('/')[-1]}-fon-{int(args.hours)}h"
    )
    outdir = os.path.join("runs", name)
    os.makedirs(outdir, exist_ok=True)
    print(f"▶ fine-tuning {args.base} → {outdir}")

    train = load_dataset("parquet", data_files=f"{TRAIN_DIR}/*.parquet",
                         split="train")
    dev = load_dataset("parquet", data_files=f"{DEV_DIR}/*.parquet",
                       split="train")
    print(f"  train complet : {len(train)} énoncés | dev : {len(dev)}")

    train = sample_hours(train, args.hours)

    train = train.map(lambda b: {"text": clean_text(b["transcription"])})
    dev = dev.map(lambda b: {"text": clean_text(b["transcription"])})

    vocab_path = build_vocab(list(train["text"]), os.path.join(outdir, "vocab.json"))
    tokenizer = Wav2Vec2CTCTokenizer(
        vocab_path, unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|"
    )
    # L'extracteur doit venir du modèle de base : w2v-BERT attend des
    # mel-spectrogrammes, wav2vec2/HuBERT le signal brut.
    try:
        extractor = AutoFeatureExtractor.from_pretrained(args.base)
    except Exception:
        extractor = Wav2Vec2FeatureExtractor(
            feature_size=1, sampling_rate=16000, padding_value=0.0,
            do_normalize=True, return_attention_mask=True,
        )
    processor = Wav2Vec2Processor(feature_extractor=extractor, tokenizer=tokenizer)
    processor.save_pretrained(outdir)

    probe = extractor(np.zeros(16000, dtype="float32"), sampling_rate=16000)
    input_key = "input_features" if "input_features" in probe else "input_values"
    print(f"  extracteur : {type(extractor).__name__} → clé '{input_key}'")

    # decode=False + PyAV : soundfile échoue sur certains fichiers du corpus
    # (« array is too big »), comme déjà constaté côté worker.
    train = train.cast_column("audio", Audio(decode=False))
    dev = dev.cast_column("audio", Audio(decode=False))

    def prepare(batch):
        try:
            array = decode_audio(batch["audio"])
            feats = extractor(array, sampling_rate=16000)
            batch[input_key] = feats[input_key][0]
            batch["labels"] = processor.tokenizer(batch["text"]).input_ids
            batch["ok"] = True
        except Exception:  # noqa: BLE001 — énoncé illisible : on l'écarte
            batch[input_key] = [0.0]
            batch["labels"] = [0]
            batch["ok"] = False
        return batch

    cols = train.column_names
    train = train.map(prepare, remove_columns=cols, num_proc=4)
    dev = dev.map(prepare, remove_columns=dev.column_names, num_proc=4)

    before = len(train), len(dev)
    train = train.filter(lambda b: b["ok"]).remove_columns("ok")
    dev = dev.filter(lambda b: b["ok"]).remove_columns("ok")
    dropped = (before[0] - len(train)) + (before[1] - len(dev))
    if dropped:
        print(f"  ⚠ {dropped} énoncés illisibles écartés")

    # ~10 % de warmup, calculé explicitement (warmup_ratio n'existe plus)
    steps_per_epoch = max(1, len(train) // (args.batch * args.grad_accum))
    total_steps = int(steps_per_epoch * args.epochs)
    warmup_steps = max(50, int(0.1 * total_steps))
    print(f"  {steps_per_epoch} steps/epoch × {args.epochs} epochs "
          f"= {total_steps} steps (warmup {warmup_steps})")

    model = AutoModelForCTC.from_pretrained(
        args.base,
        vocab_size=len(processor.tokenizer),
        ctc_loss_reduction="mean",
        pad_token_id=processor.tokenizer.pad_token_id,
        ignore_mismatched_sizes=True,
    )
    # Geler l'extracteur CNN n'a de sens que pour les modèles qui consomment
    # le signal brut ; w2v-BERT part de mel-spectrogrammes (pas de CNN).
    if input_key == "input_values" and hasattr(model, "freeze_feature_encoder"):
        model.freeze_feature_encoder()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=outdir,
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            per_device_eval_batch_size=args.batch,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            # transformers 5.x n'a plus `warmup_ratio` : on calcule les steps.
            warmup_steps=warmup_steps,
            fp16=torch.cuda.is_available(),
            gradient_checkpointing=True,
            eval_strategy="epoch",
            save_strategy="epoch",
            # 1 seul checkpoint conservé : un modèle 600M en pèse ~2,5 Go et
            # la campagne enchaîne plusieurs entraînements sur le même disque.
            save_total_limit=1,
            load_best_model_at_end=True,
            logging_steps=50,
            report_to=[],
        ),
        train_dataset=train,
        eval_dataset=dev,
        data_collator=CTCCollator(processor, input_key),
    )
    trainer.train()
    trainer.save_model(outdir)
    processor.save_pretrained(outdir)
    print(f"✔ modèle enregistré dans {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
