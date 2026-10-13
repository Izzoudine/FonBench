#!/usr/bin/env python
"""D-BENCH-2, tableau A : modèles EXTERNES couvrant le fon, évalués TELS QUE PUBLIÉS (aucun réglage sur le test).

Chargement : pipeline `transformers` « automatic-speech-recognition » (`trust_remote_code=False` : le code des dépôts n'est
jamais exécuté), révision figée (hash git résolu au lancement, consigné) ; MMS multilingue : adaptateur `fon` ; Whisper :
découpage en morceaux de 30 s ; décodage = celui par défaut du modèle (configuration publiée). Le texte produit est mesuré
par le protocole du chantier (`metriques.evaluer`, espaces `texte.espace_eval` / `espace_eval_tonal`), comme nos systèmes.
Un modèle qui ne se charge pas ou ne produit rien est consigné avec son erreur (il figure au tableau, motif écrit).
Cache HF propre à chaque modèle, effacé après usage (fichiers publics, re-téléchargeables à la même révision) : disque.

    python bench_externes.py --modeles liste.txt --manifeste ../split-v2.1/test.jsonl --audio $AUDIO --sortie $SORTIES/bench-externes [--limite 5]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import metriques  # noqa: E402
import texte  # noqa: E402


# ── SpeechBrain : repris de FonBench (`worker/worker.py`, _install_speechbrain_shims / transcribe_speechbrain), même
#    logique (EncoderASR, puis EncoderDecoderASR, puis StreamingASR ; alias des anciens modules wav2vec) ──
def _shims_speechbrain() -> None:
    import types
    nom = "speechbrain.lobes.models.huggingface_wav2vec"
    if nom in sys.modules:
        return
    try:
        from speechbrain.lobes.models.huggingface_transformers.wav2vec2 import Wav2Vec2
    except Exception:  # noqa: BLE001
        return
    m = types.ModuleType(nom); m.HuggingFaceWav2Vec2 = Wav2Vec2; sys.modules[nom] = m


def transcrire_speechbrain(mid: str, rev: str, ondes: list, cache: pathlib.Path, lot: int) -> tuple[list[str], str]:
    import torch
    from speechbrain.inference.ASR import EncoderASR, EncoderDecoderASR, StreamingASR
    _shims_speechbrain()
    cache = pathlib.Path(cache).resolve()          # absolu : on change de dossier courant plus bas
    cache.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from huggingface_hub import snapshot_download
    src = snapshot_download(mid, revision=rev, cache_dir=str(cache))   # révision figée, puis chargement local
    modele, erreur = None, None
    import contextlib
    # certaines recettes (hyperparams.yaml) téléchargent leur encodeur dans un chemin RELATIF (ex. model_checkpoints/) :
    # on travaille dans le cache temporaire, jamais dans le dossier courant (disque système plein le 10/10)
    with contextlib.chdir(cache):
        for cls in (EncoderASR, EncoderDecoderASR, StreamingASR):
            try:
                modele = cls.from_hparams(source=src, savedir=str(cache / "sb"), run_opts={"device": dev})
                break
            except Exception as e:  # noqa: BLE001 — classe suivante
                erreur = f"{cls.__name__}: {type(e).__name__}: {e}"
    if modele is None:
        raise RuntimeError(f"chargement SpeechBrain impossible — {erreur}")
    if isinstance(modele, StreamingASR):
        import soundfile as sf
        hyps = []
        for o in ondes:
            f = cache / "u.wav"; sf.write(f, o, 16000); hyps.append(str(modele.transcribe_file(str(f))))
        return hyps, type(modele).__name__
    ordre = sorted(range(len(ondes)), key=lambda i: len(ondes[i]))
    res = {}
    for d in range(0, len(ordre), max(1, lot // 2)):
        idx = ordre[d:d + max(1, lot // 2)]
        b = [torch.from_numpy(ondes[i]) for i in idx]
        L = max(len(x) for x in b)
        pad = torch.zeros(len(b), L); lon = torch.zeros(len(b))
        for k, x in enumerate(b):
            pad[k, :len(x)] = x; lon[k] = len(x) / L
        with torch.no_grad():
            t, _ = modele.transcribe_batch(pad.to(dev), lon.to(dev))
        for k, i in enumerate(idx):
            res[i] = t[k] if isinstance(t[k], str) else " ".join(t[k])
    return [res[i] for i in range(len(ondes))], type(modele).__name__


class NonEvaluable(Exception):
    """Le dépôt ne contient pas de modèle utilisable sans exécuter son propre code (motif consigné)."""


POIDS = (".safetensors", ".bin", ".pt", ".ckpt", ".nemo", ".onnx", ".gguf")


def preparer_depot(local: pathlib.Path, fichiers: set, cache: pathlib.Path):
    """Cas de dépôts publiés hors format standard, résolus SANS exécuter de code du dépôt ; sinon (None, [motif])."""
    import glob
    import os
    notes = []
    if not any(f.endswith(POIDS) for f in fichiers):
        return None, ["dépôt sans poids de modèle (fichiers de tokeniseur seulement, ou vide)"]
    if (local / "adapter_config.json").exists():
        return local, ["adaptateur LoRA (PEFT) appliqué au modèle de base déclaré"]
    if not (local / "config.json").exists():
        cps = sorted(glob.glob(str(local / "checkpoint-*" / "config.json")), key=lambda p: int(p.split("checkpoint-")[1].split("/")[0]))
        if cps:
            return pathlib.Path(cps[-1]).parent, [f"modèle publié seulement en sous-dossier : {pathlib.Path(cps[-1]).parent.name} (le dernier)"]
        return None, ["pas de config.json : modèle à code propre (exécution du code du dépôt exclue)"]
    cfg = json.loads((local / "config.json").read_text(encoding="utf-8"))
    if "model_type" not in cfg and "architectures" not in cfg:
        return None, ["config.json sans model_type : modèle à code propre (exécution du code du dépôt exclue)"]
    st = sorted(glob.glob(str(local / "*.safetensors")))
    travail = None
    if not (local / "model.safetensors").exists() and not glob.glob(str(local / "*.index.json")) and len(st) == 1             and not (local / "pytorch_model.bin").exists():
        travail = cache / "repare"                    # repris de FonBench (repair_repo_layout) : poids mal nommés
        travail.mkdir(parents=True, exist_ok=True)
        for f in local.iterdir():
            if f.is_file():
                os.symlink(os.path.realpath(f), travail / (("model.safetensors") if str(f) == st[0] else f.name))
        notes.append(f"poids renommés {pathlib.Path(st[0]).name} → model.safetensors (réparation FonBench)")
    base = travail or local
    if not any((base / n).exists() for n in ("vocab.json", "tokenizer.json", "tokenizer_config.json")):
        sous = [d for d in base.iterdir() if d.is_dir() and (d / "vocab.json").exists()]
        if sous:
            travail2 = cache / "assemble"
            travail2.mkdir(parents=True, exist_ok=True)
            for src in list(base.iterdir()) + list(sous[0].iterdir()):
                if src.is_file() and not (travail2 / src.name).exists():
                    os.symlink(os.path.realpath(src), travail2 / src.name)
            notes.append(f"tokeniseur publié dans le sous-dossier {sous[0].name}/ (assemblé sans exécuter de code)")
            base = travail2
    return base, notes


def construire_pipeline(loc: pathlib.Path, dev, notes, cache: pathlib.Path):
    from transformers import pipeline
    if (loc / "adapter_config.json").exists():
        import torch
        from peft import PeftModel
        from transformers import AutoConfig, AutoModelForCTC, AutoModelForSpeechSeq2Seq, AutoProcessor
        ac = json.loads((loc / "adapter_config.json").read_text(encoding="utf-8"))
        b = ac["base_model_name_or_path"]
        cfg = AutoConfig.from_pretrained(b, cache_dir=str(cache))
        cls = AutoModelForSpeechSeq2Seq if cfg.model_type in ("whisper",) else AutoModelForCTC
        kw = {}
        if cls is AutoModelForCTC:
            # tête CTC publiée DANS l'adaptateur avec son propre vocabulaire (ex. 51 unités contre 154 pour la base) :
            # la base est construite à la taille de cette tête, puis la tête publiée la remplace
            from safetensors import safe_open
            f = loc / "adapter_model.safetensors"
            if f.exists():
                with safe_open(str(f), "pt") as g:
                    k = next((k for k in g.keys() if k.endswith("lm_head.weight")), None)
                    if k:
                        kw = {"vocab_size": g.get_slice(k).get_shape()[0], "ignore_mismatched_sizes": True}
        m = cls.from_pretrained(b, cache_dir=str(cache), **kw)
        try:
            m = PeftModel.from_pretrained(m, str(loc)).merge_and_unload()
        except ValueError as e:
            if "task type" not in str(e):
                raise
            # adapter_config.json publié avec un task_type inconnu de PEFT (ex. « CTC ») : champ d'étiquetage seulement,
            # retiré ; les poids LoRA et leur cible sont chargés tels quels
            from peft import LoraConfig
            c = {k: v for k, v in ac.items() if k in LoraConfig.__dataclass_fields__ and k != "task_type"}
            m = PeftModel.from_pretrained(m, str(loc), config=LoraConfig(**c)).merge_and_unload()
            notes.append(f"task_type « {ac.get('task_type')} » non reconnu par PEFT : ignoré")
        try:
            proc = AutoProcessor.from_pretrained(str(loc))
        except Exception:  # noqa: BLE001
            proc = AutoProcessor.from_pretrained(b, cache_dir=str(cache)); notes.append("processeur du modèle de base")
        notes.append(f"modèle de base {b}")
        return pipeline("automatic-speech-recognition", model=m, tokenizer=proc.tokenizer,
                        feature_extractor=proc.feature_extractor, device=dev)
    return pipeline("automatic-speech-recognition", model=str(loc), trust_remote_code=False, device=dev)


def evaluer_modele(mid: str, items: list[dict], audio: pathlib.Path, cache: pathlib.Path, lot: int) -> dict:
    import torch
    from huggingface_hub import HfApi
    from transformers import pipeline
    from huggingface_hub import hf_hub_download, snapshot_download
    info = HfApi().model_info(mid)
    rev = info.sha
    if getattr(info, "library_name", None) == "speechbrain":
        ondes = [np.load(audio / f"{x['id']}.npy").astype(np.float32) for x in items]
        t0 = time.time()
        hyps, classe = transcrire_speechbrain(mid, rev, ondes, cache, lot)
        return {"revision": rev, "architecture": "speechbrain", "notes": [f"SpeechBrain {classe}"],
                "hyps": [h.strip() for h in hyps], "secondes": round(time.time() - t0, 1)}
    fichiers = {f.rfilename for f in (info.siblings or [])}
    # tout le dépôt à la révision figée, sauf formats inutiles ici et adaptateurs MMS des autres langues
    local = snapshot_download(mid, revision=rev, cache_dir=str(cache),
                              ignore_patterns=["*.h5", "*.msgpack", "*.onnx", "onnx/*", "*.ot", "*.gguf", "adapter.*",
                                               "*.tflite", "coreml/*"])
    if any(f.startswith("adapter.fon.") for f in fichiers):
        for f in fichiers:
            if f.startswith("adapter.fon."):
                hf_hub_download(mid, f, revision=rev, cache_dir=str(cache))
    dev = 0 if torch.cuda.is_available() else -1
    loc, notes0 = preparer_depot(pathlib.Path(local), fichiers, cache)
    if loc is None:
        raise NonEvaluable(notes0[-1])
    asr = construire_pipeline(loc, dev, notes0, cache)
    notes = list(notes0)
    if hasattr(asr.tokenizer, "set_target_lang"):
        try:
            asr.model.load_adapter("fon"); asr.tokenizer.set_target_lang("fon"); notes.append("adaptateur MMS fon")
        except Exception as e:  # noqa: BLE001
            notes.append(f"adaptateur fon indisponible ({type(e).__name__})")
    kw = {"chunk_length_s": 30} if getattr(asr.model.config, "model_type", "") == "whisper" else {}
    t0, hyps = time.time(), []
    entrees = ({"raw": np.load(audio / f"{x['id']}.npy").astype(np.float32), "sampling_rate": 16000} for x in items)
    for out in asr(entrees, batch_size=lot, **kw):
        hyps.append((out["text"] if isinstance(out, dict) else str(out)).strip())
    sec = time.time() - t0
    return {"revision": rev, "architecture": getattr(asr.model.config, "model_type", None), "notes": notes,
            "hyps": hyps, "secondes": round(sec, 1)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", type=pathlib.Path, required=True, help="un identifiant HF par ligne (# = commentaire)")
    ap.add_argument("--manifeste", type=pathlib.Path, required=True)
    ap.add_argument("--audio", type=pathlib.Path, required=True)
    ap.add_argument("--sortie", type=pathlib.Path, required=True)
    ap.add_argument("--limite", type=int, default=0, help="test d'exécution (ex. 5 énoncés)")
    ap.add_argument("--lot", type=int, default=8)
    a = ap.parse_args()
    items = [json.loads(l) for l in a.manifeste.open(encoding="utf-8")]
    items = [x for x in items if (a.audio / f"{x['id']}.npy").exists()]
    if a.limite:
        items = items[:a.limite]
    nom_jeu = a.manifeste.stem + (f"-{a.limite}" if a.limite else "")
    a.sortie.mkdir(parents=True, exist_ok=True)
    journal = a.sortie / f"journal-{nom_jeu}.jsonl"
    # seuls les succès sont sautés : une relance réessaie les échecs (la dernière ligne du journal fait foi)
    faits = ({r["modele"] for r in map(json.loads, journal.open(encoding="utf-8")) if r.get("statut") == "OK"}
             if journal.exists() else set())
    for mid in [l.strip() for l in a.modeles.open(encoding="utf-8") if l.strip() and not l.startswith("#")]:
        if mid in faits:
            continue
        cache = a.sortie / "cache" / mid.replace("/", "__")
        r = {"modele": mid, "jeu": nom_jeu, "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "enonces": len(items)}
        try:
            e = evaluer_modele(mid, items, a.audio, cache, a.lot)
            refs, locs = [x["text"] for x in items], [x["speaker_id"] for x in items]
            m = metriques.evaluer(refs, e["hyps"], locs)
            mt = metriques.evaluer(refs, e["hyps"], locs, tons=True)
            tons = sum(1 for h in e["hyps"] for c in texte.normaliser(h) if c in texte.TONS)
            r.update({k: v for k, v in e.items() if k != "hyps"}, statut="OK", WER=m["WER"], CER=m["CER"],
                     WER_tonal=mt["WER"], CER_tonal=mt["CER"], marques_tonales_produites=tons,
                     vides=sum(1 for h in e["hyps"] if not h))
            d = a.sortie / mid.replace("/", "__")
            d.mkdir(exist_ok=True)
            with (d / f"hyp-{nom_jeu}.jsonl").open("w", encoding="utf-8") as f:
                for x, h in zip(items, e["hyps"]):
                    f.write(json.dumps({"id": x["id"], "speaker_id": x["speaker_id"], "ref": x["text"], "hyp": h},
                                       ensure_ascii=False) + "\n")
            print(f"OK    {mid:<60} WER {m['WER']:6.2f} · tonal {mt['WER']:6.2f} · tons produits {tons} · {e['secondes']} s",
                  flush=True)
        except NonEvaluable as ex:
            r.update(statut="NON ÉVALUABLE", motif=str(ex))
            print(f"NON   {mid:<60} {ex}", flush=True)
        except Exception as ex:  # noqa: BLE001 — consigné, le modèle figure au tableau avec son motif
            r.update(statut="ÉCHEC", erreur=f"{type(ex).__name__}: {str(ex)[:300]}", trace=traceback.format_exc()[-800:])
            print(f"ÉCHEC {mid:<60} {r['erreur'][:150]}", flush=True)
        finally:
            shutil.rmtree(cache, ignore_errors=True)
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
        with journal.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("FIN_BENCH_EXTERNES", flush=True)


if __name__ == "__main__":
    main()
