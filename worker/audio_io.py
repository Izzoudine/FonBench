"""Décodage audio partagé (évaluation et entraînement).

Isolé du worker pour être importable sans effet de bord : `worker.py`
s'arrête au chargement si les identifiants Supabase manquent, ce qui n'a
pas de sens pour un script d'entraînement.

PyAV (ffmpeg embarqué) plutôt que soundfile : le corpus contient des
conteneurs que libsndfile ne sait pas ouvrir (WebM, Opus) et des fichiers
dont l'en-tête le fait échouer (« array is too big »).
"""

from __future__ import annotations

import io


def decode_audio(cell, target_sr: int = 16000):
    """Décode un audio (WAV/FLAC/OGG/Opus/WebM/MP3…) en mono float32 16 kHz.

    `cell` est soit un dict {bytes, path} (feature Audio en decode=False),
    soit directement des octets.
    """
    import av
    import numpy as np

    raw = cell["bytes"] if isinstance(cell, dict) else cell
    if raw is None and isinstance(cell, dict) and cell.get("path"):
        with open(cell["path"], "rb") as f:
            raw = f.read()

    with av.open(io.BytesIO(raw)) as container:
        stream = container.streams.audio[0]
        resampler = av.audio.resampler.AudioResampler(
            format="flt", layout="mono", rate=target_sr
        )
        chunks: list = []

        def _emit(frame):
            res = resampler.resample(frame)
            for rf in res if isinstance(res, list) else ([res] if res else []):
                chunks.append(rf.to_ndarray().reshape(-1))

        for frame in container.decode(stream):
            _emit(frame)
        _emit(None)  # flush du resampler

    if not chunks:
        return np.zeros(1, dtype="float32")
    return np.concatenate(chunks).astype("float32")
