"""Les deux juges ASR de fon-tts-bench, chargés comme dans score_ref.load_judges, mais utilisables sous ZeroGPU.

score_ref.py (copie inchangée de bench/score.py) charge les juges et transcrit sur le périphérique courant. Sous ZeroGPU, le
GPU n'existe que dans la fonction décorée @spaces.GPU, exécutée dans un processus dérivé : on charge donc tout sur CPU dans le
processus principal (en masquant CUDA, sinon fonasr tente .to("cuda") et lève), puis on déplace les modèles sur GPU à
l'intérieur du créneau. Mêmes dépôts, mêmes fichiers, même décodage glouton sans LM que score_ref.load_judges.
"""
import json
import os
import sys
from pathlib import Path

import torch

FONASR_REPO = "asrDIL/fonglab-asr-w2vbert"
JML_REPO = "JaimeMaLangue/fon-best-asr-rover3-w2vb_xlsr_omni-v1"


class Juges:
    def __init__(self, cache: Path, token: str | None):
        from huggingface_hub import snapshot_download

        disponible = torch.cuda.is_available
        torch.cuda.is_available = lambda: False
        try:
            a = Path(snapshot_download(FONASR_REPO, token=token, allow_patterns=["fonasr/*"], local_dir=str(cache / "fonasr")))
            os.environ.setdefault("FONASR_DIR", str(a / "fonasr"))
            sys.path.insert(0, str(a))
            import fonasr
            fonasr._load()
            self.fonasr = fonasr

            j = Path(snapshot_download(JML_REPO, token=token, local_dir=str(cache / "jml"),
                                       allow_patterns=["code/*", "encodeurs/w2v-bert-2.0-fongbe-cpt/*", "modeles/w2vbert-cpt/*"]))
            sys.path.insert(0, str(j / "code"))
            import entrainer
            e = torch.load(j / "modeles/w2vbert-cpt/modele-moyenne.pt", map_location="cpu", weights_only=False)
            unites = json.loads((j / "modeles/w2vbert-cpt/unites.json").read_text(encoding="utf-8"))
            enc = str(j / "encodeurs/w2v-bert-2.0-fongbe-cpt")
            jm = entrainer.ModeleCTC(enc, e["n_sorties"], float(e.get("masque_temps", 0.05)), float(e.get("abandon_couches", 0.0)),
                                     0.0, somme=bool(e.get("sonde_somme", False)), langue_adaptateur=e.get("langue_adaptateur", ""))
            miss, unexp = jm.load_state_dict(e["modele"], strict=False)
            assert all(k.endswith("masked_spec_embed") for k in miss + unexp), (miss[:3], unexp[:3])
            jm.eval()
            self.jm, self.ent, self.voc = jm, entrainer.Entrees(jm.type, enc), [""] + unites
        finally:
            torch.cuda.is_available = disponible
        self.noms = ("jml-w2vbert", "fonasr")

    def _sur_gpu(self):
        """À appeler dans le créneau GPU : y déplace les deux modèles (une fois par processus dérivé)."""
        if not torch.cuda.is_available():
            return "cpu"
        modele, fe, units, neww, dev = self.fonasr._state
        if dev != "cuda":
            self.fonasr._state = (modele.to("cuda"), fe, units, neww, "cuda")
        self.jm.to("cuda")
        return "cuda"

    def _jml(self, w, dev):
        def vers(o):
            if torch.is_tensor(o):
                return o.to(dev)
            if isinstance(o, dict):
                return {k: vers(v) for k, v in o.items()}
            return o

        with torch.no_grad():
            x, mk = self.ent([w])
            lg, lon = self.jm(vers(x), vers(mk))
            ids = lg[0, :int(lon[0])].argmax(-1).tolist()
        out, prev = [], None
        for i in ids:
            if i != prev and i != 0:
                out.append(self.voc[i])
            prev = i
        return " ".join("".join(out).replace("|", " ").split())

    def transcrire(self, nom: str, wavs: list) -> list[str]:
        dev = self._sur_gpu()
        if nom == "fonasr":
            return [self.fonasr.transcribe(w, lm=False) for w in wavs]
        return [self._jml(w, dev) for w in wavs]
