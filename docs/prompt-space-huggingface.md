# Prompt à donner à Claude (navigateur) — Space FonBench

> Copier tout ce qui suit la ligne de séparation.

---

Construis un Space Hugging Face (Gradio, SDK `gradio`, matériel CPU basic)
nommé **FonBench** : un leaderboard public de reconnaissance vocale pour le
**fongbe**, langue tonale du Bénin (~2,3 M de locuteurs).

Le Space a deux rôles : **afficher** le classement, et **évaluer lui-même**
les modèles que le public propose. Il n'y a aucun serveur GPU : toute
l'inférence tourne sur le CPU du Space, en tâche de fond.

---

## 0. Crée le Space toi-même

Tu pilotes le navigateur : ne te contente pas de produire les fichiers,
crée le Space et mets-le en ligne. Lis d'abord tout le document, puis :

**a. Créer le Space** — https://huggingface.co/new-space

| Champ | Valeur |
|---|---|
| Owner | `JMLdata` (à défaut `Kimyayd`) |
| Space name | `FonBench` |
| Short description | Classement public des modèles de reconnaissance vocale pour le fongbe, évalués sur un corpus de test privé. |
| License | `apache-2.0` |
| SDK | **Gradio**, template *Blank* |
| Hardware | **CPU basic** (gratuit) |
| Visibility | **Public** |

**b. Poser les secrets AVANT d'envoyer le code** — onglet *Settings* du
Space, section *Variables and secrets* :

| Nom | Bouton | Valeur |
|---|---|---|
| `SPACE_TOKEN` | New secret | `IpvHz7cdbixCEDc6Mlw8mdqdrQBBKpBXEcU1YMXwHm0` |
| `HF_DATA_TOKEN` | New secret | **demande-la à l'utilisateur** — c'est un token Hugging Face personnel, il n'a pas sa place dans ce document |
| `SUPABASE_URL` | New variable | `https://cqdimvcnmhrsdcoobkmd.supabase.co` |
| `SUPABASE_ANON_KEY` | New variable | `sb_publishable_MapYll-_Y0hNoLYOfaDR3w_tsTEHyiz` |

Si le code part avant les secrets, le premier démarrage échoue — sans
gravité, mais autant l'éviter.

**c. Envoyer les cinq fichiers** — onglet *Files* → *Add file* →
*Create a new file*, un par un : `app.py`, `fonbench_eval.py`,
`evaluator.py`, `requirements.txt`, `README.md`.

**d. Vérifier que ça tourne vraiment.** Ouvre l'onglet *Logs*, attends la
fin du build, et corrige jusqu'à ce que le Space démarre sans erreur.
Contrôle ensuite trois choses dans l'interface :

1. Le classement affiche bien une trentaine de modèles sur `jml-test-v1`,
   le premier autour de 38,6 % de WER_seg.
2. Les filtres par architecture et par décodeur recalculent les rangs.
3. Les logs montrent le thread de fond qui interroge la file (« aucune
   tâche » tant que personne n'a soumis) — et **pas** une exception.

Ne déclare le travail terminé qu'une fois ces trois points vérifiés dans
le Space en ligne, pas seulement dans le code.

---

## 1. Architecture d'ensemble

```
Visiteur ──▶ [onglet Soumettre]  ──▶ Supabase: public_requests (INSERT)
                                            │
Thread de fond du Space ◀───────────────────┘  RPC space_claim()
      │  1. résout la révision du modèle sur le Hub
      │  2. charge le corpus de test PRIVÉ (token secret du Space)
      │  3. transcrit par tranches, sauvegarde après chaque tranche
      │  4. calcule les métriques et publie
      ▼
  Supabase: results ──▶ [onglet Leaderboard] ──▶ Visiteur
```

Le corpus de test est **privé** : c'est un dataset Hugging Face en accès
restreint. Le Space le lit avec un token stocké en secret ; les personnes
qui soumettent un modèle n'y ont jamais accès et ne peuvent pas le
télécharger. Ne prévois aucune fonctionnalité qui exposerait l'audio ou les
transcriptions de référence — ni téléchargement, ni aperçu, ni affichage
d'exemples, ni message d'erreur contenant du texte du corpus.

---

## 2. Secrets et variables du Space

Posés à l'étape 0.b. Le code les lit via `os.environ` :

| Nom | Type | Rôle |
|---|---|---|
| `SUPABASE_URL` | variable | adresse du projet Supabase |
| `SUPABASE_ANON_KEY` | variable | clé de lecture publique |
| `SPACE_TOKEN` | **secret** | droit d'écrire dans la file d'évaluation |
| `HF_DATA_TOKEN` | **secret** | lecture du corpus de test privé |

`SUPABASE_ANON_KEY` est publique par conception (protégée par Row Level
Security) : tu peux l'écrire en clair dans le code, avec l'URL, comme
valeurs de repli si la variable d'environnement manque. Les deux **secrets**
en revanche ne doivent jamais apparaître dans le code, dans un log, ni dans
une sortie Gradio — lis-les uniquement depuis `os.environ`, et si l'un
manque, arrête le thread d'évaluation avec un message explicite plutôt que
de continuer à vide.

---

## 3. API Supabase

Base : `{SUPABASE_URL}/rest/v1`. En-tête commun : `apikey: {SUPABASE_ANON_KEY}`.
Utilise `requests` ; pas besoin du SDK Supabase.

### Lecture (clé anonyme)

```
GET /rest/v1/benchmarks?is_active=eq.true&select=*&order=id
GET /rest/v1/results?is_hidden=eq.false&benchmark_id=eq.{id}&select=*
GET /rest/v1/public_queue?select=*&order=created_at.desc&limit=50
```

### Écriture d'une demande (clé anonyme)

```
POST /rest/v1/public_requests
  en-têtes : apikey, Content-Type: application/json, Prefer: return=minimal
  corps    : {"model_id": "org/nom", "hf_username": "...", "contact": "...",
              "note": "...", "benchmark_id": "jml-test-v1"}
```

La base applique elle-même les garde-fous et renvoie un message d'erreur
lisible en français qu'il faut afficher tel quel : modèle déjà en file,
plus de 20 demandes dans l'heure, file pleine (50 en attente), format
`organisation/nom` invalide. Affiche le message renvoyé par PostgREST
(champ `message` du JSON d'erreur), pas une trace d'exception.

### API d'évaluation (jeton `SPACE_TOKEN`)

Quatre procédures stockées, appelées en POST sur `/rest/v1/rpc/<nom>` avec
la clé anonyme en en-tête et le jeton dans le corps.

| Appel | Corps | Retour |
|---|---|---|
| `space_claim` | `{"p_token": …}` | `null` si rien à faire, sinon `{request, benchmark, progress}` |
| `space_begin` | `{"p_token", "p_id", "p_revision", "p_total"}` | `"go"` ou `"duplicate"` |
| `space_checkpoint` | `{"p_token", "p_id", "p_next_chunk", "p_done", "p_counters", "p_audio", "p_compute"}` | — |
| `space_finish` | `{"p_token", "p_id", "p_status", "p_metrics", "p_meta", "p_error"}` | `"done"` / `"failed"` |

- `space_claim` renvoie d'abord une évaluation abandonnée (Space redémarré
  en plein travail), sinon la plus ancienne demande en attente. Le champ
  `progress` vaut `null` pour un travail neuf, sinon
  `{next_chunk, counters, audio_seconds, compute_seconds}` — c'est de là
  qu'il faut **reprendre**.
- `space_begin` renvoie `"duplicate"` si ce couple (modèle, révision,
  benchmark) a déjà un score : dans ce cas, abandonne la tâche sans
  évaluer et repasse à la suivante.
- `space_finish` avec `p_status = "failed"` enregistre l'échec ;
  `p_error` doit être un message court et **sans aucun extrait du corpus**.

Formes attendues :

```jsonc
// p_metrics — sortie de finalize() (section 5)
{"wer":0.412,"cer":0.153,"mer":0.401,"wil":0.588,
 "wer_seg":0.386,"cer_seg":0.141,"wer_ton":0.352,"twer":1.090}

// p_meta
{"architecture":"wav2vec2","decoder_type":"ctc","model_params":315000000,
 "rtfx":2.9,"rtf":0.34,"eval_seconds":6180,"hardware":"HF Space CPU",
 "worker_version":"space-1.0"}
```

---

## 4. Boucle d'évaluation (thread de fond)

Un unique thread démon lancé au démarrage du Space, avec cette boucle :

1. `space_claim` toutes les 60 s tant qu'il n'y a rien.
2. Résoudre la révision : `HfApi().model_info(model_id)` → `info.sha`. Si le
   dépôt est introuvable ou privé : `space_finish(failed, "Modèle
   introuvable ou privé sur le Hub")`.
3. **Refuser les dépôts sans `safetensors`** (`.bin` = pickle → exécution de
   code arbitraire au chargement). Message : « Poids `safetensors` requis ».
4. Charger le corpus **avant** le modèle, puis retirer `HF_DATA_TOKEN` de
   l'environnement et du cache `huggingface_hub` — ainsi le modèle
   inconnu ne tourne jamais dans un processus qui détient encore le token :

   ```python
   ds = load_dataset(bench["hf_dataset_id"], split=bench["hf_split"],
                     token=os.environ["HF_DATA_TOKEN"])
   ds = ds.cast_column("audio", Audio(decode=False))
   os.environ.pop("HF_DATA_TOKEN", None)
   ```
5. Charger le modèle avec **`trust_remote_code=False` systématiquement**
   (jamais `True`, quelle que soit l'erreur rencontrée).
6. Transcrire par tranches de 50 énoncés. Après chaque tranche :
   `space_checkpoint` avec les compteurs cumulés. Le Space redémarre
   souvent : sans ces points de reprise, une évaluation longue ne
   finirait jamais.
7. À la fin : `finalize(counters)` puis `space_finish`.

Enveloppe toute la boucle dans un `try/except` qui ne peut jamais tuer le
thread, et journalise (`print`, flush) sans jamais afficher de texte du
corpus.

### Chargement du modèle

```python
cfg = AutoConfig.from_pretrained(model_id, revision=sha, trust_remote_code=False)
arch = cfg.model_type                    # wav2vec2, whisper, wav2vec2-bert…
```

- **CTC** (`wav2vec2`, `hubert`, `wav2vec2-bert`, `mms`) : `AutoModelForCTC`
  + `AutoProcessor`. `decoder_type = "ctc"`.
- **Encodeur-décodeur** (`whisper`, `speech_to_text`) :
  `AutoModelForSpeechSeq2Seq` + `pipeline("automatic-speech-recognition",
  chunk_length_s=30)` — le `chunk_length_s` est indispensable, sinon les
  énoncés dépassant 30 s font échouer Whisper.
  `decoder_type = "encoder-decoder"`.
- Cas MMS avec adaptateur fongbe : si `"fon"` figure dans les langues du
  dépôt, appeler `model.load_adapter("fon")` et
  `processor.tokenizer.set_target_lang("fon")`.
- `model_params` = `sum(p.numel() for p in model.parameters())`.
- Tout en `float32` sur CPU, `model.eval()`, sous `torch.inference_mode()`.

### Décodage audio — PyAV obligatoire

Le corpus contient des conteneurs WebM/Opus que `soundfile` ne sait pas
ouvrir (et qui déclenchent « array is too big »). Utilise exactement :

```python
import io

def decode_audio(cell, target_sr: int = 16000):
    """Décode un audio (WAV/FLAC/OGG/Opus/WebM/MP3…) en mono float32 16 kHz."""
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
```

La colonne de référence du corpus s'appelle `transcription`, l'audio
`audio`, la durée `duration_sec`.

---

## 5. Métriques — code de référence, à reproduire à l'identique

Les scores doivent être **exactement** comparables à ceux déjà en base
(calculés sur GPU par le même code). Reprends ce module tel quel dans un
fichier `fonbench_eval.py`, sans en modifier une ligne :

```python
"""FonBench — normalisation du texte fongbe et métriques ASR."""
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
    "̌": "R",  # caron — ton montant
    "̂": "F",  # circonflexe — ton descendant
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
    """Retire les marques tonales, garde les lettres fongbe (ɖ, ɛ, ɔ, ŋ…)."""
    decomposed = unicodedata.normalize("NFD", text)
    without_marks = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return unicodedata.normalize("NFC", without_marks)


def tone_sequence(text: str) -> tuple[list[str], int]:
    """Séquence de tons (un par voyelle) + nombre de voyelles marquées."""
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


def levenshtein(a: list[str], b: list[str]) -> int:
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
```

### Accumulation par tranches (à écrire, c'est le cœur de la reprise)

Une évaluation dure des heures et le Space redémarre : il faut pouvoir
reprendre. Mais **aucune transcription ne doit être stockée** — ce serait
une fuite du corpus privé. On ne sauvegarde donc que des compteurs
d'erreurs, dont la somme redonne *exactement* les mêmes scores qu'un calcul
en un seul passage (les alignements jiwer sont indépendants d'un énoncé à
l'autre : c'est une identité, pas une approximation).

Pour chaque tranche, après `normalize_fon` sur références et hypothèses, et
après avoir écarté les paires dont la **référence** est vide :

```python
w  = jiwer.process_words(refs, hyps)            # tons compris
c  = jiwer.process_characters(refs, hyps)
ws = jiwer.process_words(refs_seg, hyps_seg)    # strip_tones appliqué
cs = jiwer.process_characters(refs_seg, hyps_seg)
```

Compteurs à cumuler (`counters`, un dict de 15 entiers, sérialisé en JSON) :

- `w_s, w_d, w_i, w_h` — substitutions/suppressions/insertions/succès, mots avec tons
- `c_s, c_d, c_i, c_h` — idem, caractères avec tons
- `ws_s, ws_d, ws_i, ws_h` — mots dé-tonalisés
- `cs_s, cs_d, cs_i, cs_h` — caractères dé-tonalisés
- `tone_dist` — somme des `levenshtein(tone_sequence(ref)[0], tone_sequence(hyp)[0])`
- `tone_units` — somme des longueurs de `tone_sequence(ref)[0]`
- `tone_marked` — somme des voyelles réellement marquées dans les références
- `n_scored` — nombre d'énoncés retenus

Formules finales (`finalize`), arrondies à 4 décimales :

```
ref_words = w_h + w_s + w_d          hyp_words = w_h + w_s + w_i
wer  = (w_s + w_d + w_i) / ref_words
mer  = (w_s + w_d + w_i) / (w_s + w_d + w_i + w_h)
wil  = 1 - (w_h / ref_words) * (w_h / hyp_words)
cer  = (c_s + c_d + c_i) / (c_h + c_s + c_d)
wer_seg = (ws_s + ws_d + ws_i) / (ws_h + ws_s + ws_d)
cer_seg = (cs_s + cs_d + cs_i) / (cs_h + cs_s + cs_d)

annotated = tone_units > 0 and tone_marked / tone_units >= 0.10
wer_ton   = tone_dist / tone_units   si annotated, sinon None
twer      = wer_seg + 2 * wer_ton    si wer_ton, sinon None
```

Garde-fous : dénominateur nul → la métrique vaut `None` ; `hyp_words` nul
(modèle muet) → `wil = 1.0`.

**Efficience** : `rtfx = audio_seconds / compute_seconds` (plus haut = plus
rapide), `rtf = 1 / rtfx`. Ne chronomètre que l'inférence, pas le décodage
audio ni les appels réseau.

### Auto-tests à inclure

```python
assert normalize_fon("Ɖò xwégbè,  é ɖù nǔ!") == "ɖò xwégbè é ɖù nǔ"
assert strip_tones("étɛ́ ká ɖíe") == "etɛ ka ɖie"
assert tone_sequence("étɛ́ ká ɖíe") == (["H", "H", "H", "H", "."], 4)
# Erreur purement tonale : segmental parfait, tonal fautif
# Corpus sans tons : wer_ton et twer doivent valoir None
```

---

## 6. Ce que signifient les métriques (à expliquer dans l'interface)

Le fongbe est une langue **tonale** : les tons s'écrivent avec des accents
(á, ɔ́, ě…) et changent le sens des mots. Or les corpus fongbe n'ont pas la
même convention — certains ne notent aucun ton. Comparer un WER brut d'un
corpus à l'autre n'a donc pas de sens. D'où trois familles :

| Métrique | Ce qu'elle mesure | Sens |
|---|---|---|
| **WER_seg** | WER après suppression des tons | justesse phonétique, **comparable entre tous les corpus** — c'est le classement par défaut |
| **WER_ton** | erreur sur les seules marques tonales | maîtrise du ton ; `—` si le corpus n'annote pas les tons |
| **T-WER** | `WER_seg + 2 × WER_ton` | **métrique phare**, double pénalité tonale |
| WER, CER | erreurs mot / caractère, tons compris | référence classique |
| MER, WIL | *match error rate*, *word information lost* | robustes aux insertions massives |
| RTFx | durée d'audio ÷ temps de calcul | vitesse ; **plus haut = plus rapide** |

Règle de classement : **T-WER** quand il existe pour le benchmark
sélectionné, sinon **WER_seg**. Affiche toujours laquelle est utilisée.

Deux avertissements à faire figurer :

- Un badge **⚠ contamination** sur les lignes où `contamination_flag` est
  vrai (modèle probablement entraîné sur ce jeu de test → score non
  comparable), avec une infobulle qui l'explique.
- Le RTFx dépend du matériel : les scores portant `gpu_name = "HF Space CPU"`
  ont été mesurés sur CPU partagé, les autres sur GPU L4. Signale-le et ne
  classe jamais par RTFx sans le préciser.

---

## 7. Schéma des tables lues

`benchmarks` : `id`, `name`, `description`, `num_utterances`,
`duration_hours`, `license`, `source_url`, `is_private`, `is_active`,
`hf_dataset_id`, `hf_split`, `version`.

`results` : `model_id`, `model_revision`, `benchmark_id`,
`benchmark_version`, `wer`, `cer`, `mer`, `wil`, `wer_notone` (= WER_seg),
`cer_notone` (= CER_seg), `wer_ton`, `twer`, `rtf`, `rtfx`, `eval_seconds`,
`gpu_name`, `peak_vram_mb`, `architecture`, `decoder_type`, `model_params`,
`is_hidden`, `contamination_flag`, `created_at`.

`public_queue` (vue) : `id`, `model_id`, `benchmark_id`, `status`
(`pending` / `running` / `done` / `failed` / `rejected`), `error_message`,
`progress_done`, `progress_total`, `created_at`, `finished_at`.

---

## 8. Interface

**Onglet « Classement »**
- Sélecteur de benchmark alimenté par `benchmarks`, avec pour chacun le
  nombre d'énoncés, la durée et un badge « corpus privé » si `is_private`.
- Tableau, une ligne par modèle : rang · 🥇🥈🥉 pour le top 3 · modèle
  (lien vers `https://huggingface.co/<model_id>`) · **métrique de
  classement** · WER_seg · WER_ton · T-WER · WER · CER · MER · WIL · RTFx ·
  taille (formatée `316 M`, `1,5 Md`) · architecture · décodeur. Les
  métriques en pourcentage à une décimale, `—` quand la valeur est nulle.
- Filtres : architecture, type de décodage (CTC / encodeur-décodeur),
  masquer les lignes contaminées. **Les rangs se recalculent selon le
  filtre** (rang 1 = premier de la sélection affichée).
- Tri cliquable sur chaque colonne numérique.
- Sous le tableau : le tableau explicatif des métriques de la section 6.

**Onglet « File d'attente »**
- Lecture de `public_queue` : modèle, état, barre de progression
  (`progress_done / progress_total`), date. Rafraîchissement manuel.
- Une phrase d'attente honnête : l'évaluation tourne sur CPU partagé, elle
  prend de 1 h à 2 h pour un modèle CTC de 300 M paramètres, et peut
  atteindre plusieurs jours pour un gros modèle autorégressif type Whisper.

**Onglet « Soumettre un modèle »**
- Champs : identifiant HF (obligatoire, `organisation/nom`), pseudo HF,
  contact (facultatif), note libre, benchmark (par défaut `jml-test-v1`).
- Validation du format côté client avant envoi ; affiche tel quel le
  message d'erreur renvoyé par la base sinon.
- Conditions à rappeler : dépôt **public**, poids au format
  **safetensors**, pas de code personnalisé (`trust_remote_code` est
  désactivé). Architectures reconnues : wav2vec2, wav2vec2-BERT, HuBERT,
  MMS, Whisper.
- Après envoi : confirmer, renvoyer vers l'onglet file d'attente, et
  préciser que le résultat apparaîtra au classement une fois calculé.

**Onglet « À propos »**
- Le projet : premier leaderboard ASR dédié au fongbe.
- Pourquoi le corpus de test est privé : les corpus fongbe publics
  circulent depuis 2016 et certains modèles s'y sont entraînés, ce qui
  gonfle artificiellement leurs scores. Le jeu de test principal
  (2 555 énoncés, 4,98 h, 45 locuteurs) n'est donc pas publié ; ses
  locuteurs sont disjoints de ceux de l'entraînement. Seuls les scores
  agrégés sont rendus publics.
- Le protocole : révision de modèle figée au moment de l'évaluation,
  normalisation de texte identique pour tous, aucun code arbitraire
  exécuté, déduplication globale (un couple modèle/révision/benchmark
  n'est jamais recalculé).

---

## 9. Contraintes techniques

- Interface **en français**, lisible sur mobile.
- Identité visuelle : indigo profond et ocre/ambre, en écho aux tentures
  appliquées d'Abomey. Sobre, pas de dégradés criards.
- Cache de 60 s sur les lectures Supabase + bouton de rafraîchissement.
- Si la base est injoignable : message clair, jamais une trace d'exception.
- L'interface doit rester réactive pendant qu'une évaluation tourne : le
  thread d'évaluation est strictement séparé des callbacks Gradio.
- `requirements.txt` : `gradio`, `requests`, `pandas`, `torch` (CPU),
  `transformers`, `datasets[audio]<4.0`, `av`, `jiwer`, `huggingface_hub`,
  `numpy<2`.
- `README.md` avec le front-matter YAML d'un Space (`title`, `emoji`,
  `colorFrom`, `colorTo`, `sdk: gradio`, `app_file: app.py`, `pinned`).

Cinq fichiers : `app.py`, `fonbench_eval.py`, `evaluator.py` (le thread de
fond), `requirements.txt`, `README.md`.

Puis reprends l'étape **0.d** : le Space doit être en ligne, sans erreur au
build, classement affiché et thread de fond actif. Si un point coince,
corrige et renvoie le fichier concerné plutôt que de le signaler et t'arrêter.
