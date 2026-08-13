"""FonBench — leaderboard ASR pour le fongbe.

Vitrine publique du classement, formulaire de soumission, et lancement de
l'évaluateur de fond (voir evaluator.py). Cette interface ne lit que des
scores agrégés : ni l'audio ni les transcriptions du corpus de test n'y
transitent jamais.
"""

from __future__ import annotations

import time

import gradio as gr
import pandas as pd
import requests

import evaluator

# evaluator.env() : une valeur collée dans l'interface du Space traîne
# souvent un retour à la ligne, qui rend l'en-tête HTTP invalide.
SUPABASE_URL = evaluator.SUPABASE_URL
ANON_KEY = evaluator.ANON_KEY
REST = f"{SUPABASE_URL}/rest/v1"
HEADERS = {"apikey": ANON_KEY}

CACHE_SECONDS = 60
_cache: dict = {}

# Indigo profond et ocre — les couleurs des tentures appliquées d'Abomey.
CSS = """
:root { --fb-indigo:#2a2a5e; --fb-ocre:#c8873b; }
.fb-title { font-size:2.1rem; font-weight:700; color:var(--fb-indigo);
            margin-bottom:.15rem; letter-spacing:-.02em; }
.dark .fb-title { color:#b9b9ee; }
.fb-sub { color:#6b6b7b; margin-bottom:1rem; }
.fb-note { font-size:.9rem; line-height:1.55; }
.fb-badge { display:inline-block; padding:.1rem .5rem; border-radius:999px;
            font-size:.75rem; font-weight:600; background:var(--fb-ocre);
            color:#fff; }
footer { display:none !important; }
"""


# --- lecture de la base -------------------------------------------------

def fetch(path: str, params: dict, ttl: int = CACHE_SECONDS):
    key = (path, tuple(sorted(params.items())))
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    r = requests.get(f"{REST}/{path}", headers=HEADERS, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    _cache[key] = (time.time(), data)
    return data


def get_benchmarks() -> list[dict]:
    return fetch("benchmarks", {"is_active": "eq.true", "select": "*",
                                "order": "id"}, ttl=600)


def get_results(benchmark_id: str) -> list[dict]:
    return fetch("results", {"is_hidden": "eq.false",
                             "benchmark_id": f"eq.{benchmark_id}",
                             "select": "*"})


# --- mise en forme ------------------------------------------------------

def pct(x) -> str:
    return "—" if x is None else f"{float(x) * 100:.1f} %"


def params_txt(n) -> str:
    if not n:
        return "—"
    n = int(n)
    return f"{n / 1e9:.1f} Md".replace(".", ",") if n >= 1e9 else f"{n / 1e6:.0f} M"


def train_txt(r: dict) -> str:
    """Corpus d'entraînement déclaré, avec le volume quand il est connu.

    Seuls nos propres modèles ont un volume : les auteurs tiers déclarent
    leur corpus sur le Hub, presque jamais le nombre d'heures.
    """
    data = r.get("train_data")
    if not data:
        return "non déclaré"
    heures = r.get("train_hours")
    return f"{data} · {float(heures):g} h" if heures else data


def categorie(r: dict) -> str:
    """Section d'un modèle, tolérante aux schémas intermédiaires.

    La colonne `model_kind` a d'abord valu 'fongbe' ou 'base' avant de
    passer à trois valeurs. Entre les deux migrations, un classement lu au
    pied de la lettre ferait disparaître tous les modèles fongbe : on
    retombe alors sur le préfixe du dépôt, qui dit la même chose.
    """
    k = r.get("model_kind")
    if k in ("base", "maison", "tiers"):
        return k
    if k == "fongbe":
        return "maison" if r["model_id"].startswith("fonbench/") else "tiers"
    return "base"


def build_table(benchmark_id: str, archs: list[str], decoders: list[str],
                hide_contaminated: bool, sort_by: str):
    try:
        rows = get_results(benchmark_id)
    except Exception as exc:  # noqa: BLE001
        return (pd.DataFrame({"Erreur": [f"Base injoignable : {exc}"]}),
                pd.DataFrame(), pd.DataFrame(), "", "", "", "",
                gr.update(), gr.update())

    all_archs = sorted({r["architecture"] for r in rows if r.get("architecture")})
    all_decs = sorted({r["decoder_type"] for r in rows if r.get("decoder_type")})

    sel = rows
    if archs:
        sel = [r for r in sel if r.get("architecture") in archs]
    if decoders:
        sel = [r for r in sel if r.get("decoder_type") in decoders]
    if hide_contaminated:
        sel = [r for r in sel if not r.get("contamination_flag")]

    # Le corpus annote-t-il les tons ? Si oui le T-WER fait foi, sinon on
    # classe sur le WER_seg — comparer des WER bruts entre corpus dont les
    # conventions tonales diffèrent n'aurait aucun sens.
    tonal = any(r.get("twer") is not None for r in rows)
    metric = "twer" if tonal else "wer_notone"

    def trier(lignes: list[dict]) -> list[dict]:
        if sort_by == "Vitesse (RTFx)":
            return sorted(lignes, key=lambda r: -(r.get("rtfx") or 0))
        if sort_by == "Taille du modèle":
            return sorted(lignes, key=lambda r: (r.get("model_params") or 0))
        return sorted(lignes,
                      key=lambda r: (r.get(metric) is None, r.get(metric) or 9e9))

    def tableau(lignes: list[dict]) -> pd.DataFrame:
        # Chaque section a son propre classement : le rang 1 d'une section
        # est le meilleur de cette section, pas du tableau entier.
        data = []
        for i, r in enumerate(trier(lignes), 1):
            medaille = {1: "🥇", 2: "🥈", 3: "🥉"}.get(i, "")
            nom = f"[{r['model_id']}](https://huggingface.co/{r['model_id']})"
            if r.get("contamination_flag"):
                nom += " ⚠️"
            data.append({
                "#": f"{i} {medaille}".strip(),
                "Modèle": nom,
                "T-WER": pct(r.get("twer")),
                "WER_seg": pct(r.get("wer_notone")),
                "WER_ton": pct(r.get("wer_ton")),
                "WER": pct(r.get("wer")),
                "CER": pct(r.get("cer")),
                "MER": pct(r.get("mer")),
                "WIL": pct(r.get("wil")),
                "RTFx": "—" if not r.get("rtfx") else f"{float(r['rtfx']):.1f}×",
                "Taille": params_txt(r.get("model_params")),
                "Base": (f"[{r['base_model']}]"
                         f"(https://huggingface.co/{r['base_model']})"
                         if r.get("base_model") else "—"),
                "Entraîné sur": train_txt(r),
                "Architecture": r.get("architecture") or "—",
                "Décodage": r.get("decoder_type") or "—",
            })
        return pd.DataFrame(data)

    classe = any("model_kind" in r for r in rows)
    if classe:
        base = [r for r in sel if categorie(r) == "base"]
        maison = [r for r in sel if categorie(r) == "maison"]
        tiers = [r for r in sel if categorie(r) == "tiers"]
    else:
        # Colonne absente : un classement unique vaut mieux que trois
        # sections dont deux vides, qui feraient croire à une panne.
        base, maison, tiers = sel, [], []

    bench = next((b for b in get_benchmarks() if b["id"] == benchmark_id), {})
    entete = (
        f"**{bench.get('name', benchmark_id)}** — "
        f"{bench.get('num_utterances', '?')} énoncés · "
        f"{bench.get('duration_hours', '?')} h"
        + ("  ·  <span class='fb-badge'>corpus privé</span>"
           if bench.get("is_private") else "")
        + f"  ·  classement par **{'T-WER' if tonal else 'WER_seg'}**"
        + f"  ·  {len(sel)} modèle(s) affiché(s) sur {len(rows)}"
    )
    t_base = (
        f"### 🌍 1. Modèles de base — {len(base)}\n"
        "Modèles génériques ou multilingues, évalués tels quels. Leurs scores "
        "élevés ne traduisent pas une faiblesse mais une absence : ils n'ont "
        "jamais vu de fongbe. C'est le point de départ."
    ) if classe else "### Classement"
    t_maison = (
        f"### 🔧 2. Affinés par FonBench — {len(maison)}\n"
        "Mêmes bases, affinées sur 30 h du corpus JML dans des conditions "
        "identiques — 3 époques, locuteurs disjoints du test. La comparaison "
        "avec la section précédente mesure l'apport du fine-tuning ; "
        "l'onglet **Fine-tuning** détaille le protocole et les deux "
        "entraînements qui ont échoué."
    ) if classe else ""
    t_tiers = (
        f"### 👥 3. Affinés par la communauté — {len(tiers)}\n"
        "Modèles fongbe publiés par d'autres équipes, sur **des données "
        "différentes** — voir la colonne *Entraîné sur*. Ils sont comparables "
        "parce qu'ils passent le même test, pas parce qu'ils ont appris la "
        "même chose."
    ) if classe else ""
    return (tableau(base), tableau(maison), tableau(tiers), entete,
            t_base, t_maison, t_tiers,
            gr.update(choices=all_archs), gr.update(choices=all_decs))


NOTE_METRIQUES = """
### Lire ce tableau

Le fongbe est une langue **tonale** : les tons s'écrivent avec des accents
(á, ɔ́, ě…) et changent le sens des mots. Or les corpus fongbe ne suivent pas
la même convention — certains ne notent aucun ton. Comparer un WER brut d'un
corpus à l'autre n'aurait donc pas de sens. D'où trois familles de mesures.

| Mesure | Ce qu'elle dit |
|---|---|
| **WER_seg** | erreurs sur les mots, **tons retirés**. Mesure la justesse phonétique et reste comparable entre tous les corpus. |
| **WER_ton** | erreurs portant sur les seules marques tonales. Vaut « — » quand le corpus n'annote pas les tons, pour ne pas fausser la mesure. |
| **T-WER** | `WER_seg + 2 × WER_ton`. Métrique phare : elle pénalise doublement les fautes de ton. |
| WER, CER | erreurs de mots et de caractères, tons compris. Repères classiques. |
| MER, WIL | *match error rate* et *word information lost* : plus robustes quand un modèle produit beaucoup d'insertions. |
| RTFx | durée d'audio traitée par seconde de calcul. **Plus haut = plus rapide.** |

Pour toutes ces mesures sauf le RTFx, **plus bas vaut mieux**.

⚠️ **Contamination.** Un modèle marqué ⚠️ a probablement été entraîné sur ce
jeu de test : son score paraît excellent sans rien prouver. Il reste affiché
par transparence, mais n'est pas comparable aux autres.

⏱️ **Vitesse.** Le RTFx dépend du matériel, indiqué pour chaque score. Un
modèle mesuré sur le GPU partagé du Space n'est pas directement comparable à
un modèle mesuré sur L4 dédiée : ne comparez les vitesses qu'à matériel égal.
"""


# --- file d'attente -----------------------------------------------------

def build_queue():
    try:
        rows = fetch("public_queue", {"select": "*", "order": "created_at.desc",
                                      "limit": "50"}, ttl=15)
    except Exception as exc:  # noqa: BLE001
        return pd.DataFrame({"Erreur": [f"Base injoignable : {exc}"]}), ""

    etats = {"pending": "⏳ en attente", "running": "⚙️ en cours",
             "done": "✅ terminé", "failed": "❌ échec",
             "rejected": "🚫 refusé"}
    data = []
    for r in rows:
        total = r.get("progress_total") or 0
        done = r.get("progress_done") or 0
        avance = f"{done}/{total}" if total else "—"
        if total and r["status"] == "running":
            avance += f"  ({done * 100 // total} %)"
        data.append({
            "Modèle": r["model_id"],
            "État": etats.get(r["status"], r["status"]),
            "Avancement": avance,
            "Détail": (r.get("error_message") or "")[:120],
            "Déposé le": (r.get("created_at") or "")[:10],
        })

    etat = evaluator.status()
    ligne = f"**Évaluateur :** {etat['message']}"
    if etat.get("model"):
        ligne += f" — {etat['model']} ({etat['done']}/{etat['total']})"
    return pd.DataFrame(data), ligne


# --- soumission ---------------------------------------------------------

def submit(model_id: str, hf_username: str, contact: str, note: str,
           benchmark_id: str, fongbe: bool, train_data: str = "",
           train_hours=None):
    model_id = (model_id or "").strip()
    if "/" not in model_id or len(model_id.split("/")) != 2 or \
            not all(model_id.split("/")):
        return ("### ❌ Format invalide\n"
                "L'identifiant doit être de la forme `organisation/nom`, "
                "tel qu'il apparaît dans l'URL du modèle sur Hugging Face.")

    # Une soumission publique vient forcément d'un tiers : la section
    # « affinés par FonBench » n'est renseignée que par nous.
    payload = {"model_id": model_id, "benchmark_id": benchmark_id,
               "model_kind": "tiers" if fongbe else "base"}
    for champ, valeur in (("hf_username", hf_username), ("contact", contact),
                          ("note", note), ("train_data", train_data)):
        if (valeur or "").strip():
            payload[champ] = valeur.strip()
    if train_hours:
        payload["train_hours"] = float(train_hours)

    try:
        r = requests.post(
            f"{REST}/public_requests",
            headers={**HEADERS, "Content-Type": "application/json",
                     "Prefer": "return=minimal"},
            json=payload, timeout=30,
        )
    except Exception as exc:  # noqa: BLE001
        return f"### ❌ Envoi impossible\nBase injoignable : {exc}"

    if r.status_code >= 400:
        # La base applique elle-même les garde-fous (doublon, débit, file
        # pleine) et renvoie un message déjà rédigé en français.
        try:
            detail = r.json().get("message") or r.text
        except Exception:  # noqa: BLE001
            detail = r.text
        return f"### ❌ Demande refusée\n{detail}"

    _cache.clear()
    return (
        f"### ✅ `{model_id}` est en file d'attente\n\n"
        "L'évaluation tourne par tranches sur le GPU partagé du Space. Selon "
        "le quota disponible, comptez de quelques minutes à quelques heures. "
        "Le score apparaîtra au classement une fois calculé — suivez "
        "l'avancement dans l'onglet **File d'attente**."
    )


FINE_TUNING = """
## Le fine-tuning FonBench

Quatre modèles pré-entraînés ont été affinés sur du fongbe dans des
conditions strictement identiques, pour que l'écart entre eux ne tienne
qu'au modèle de départ.

### Les données

Le corpus d'entraînement compte **44 225 énoncés**, dont **13 716 ont été
retenus — 30,00 h, 471 locuteurs**. L'échantillon n'est pas tiré au hasard :
il est constitué par tour de rôle entre locuteurs, chacun contribuant un peu
avant qu'aucun ne domine. Pour la généralisation, la diversité des voix pèse
plus lourd que le volume brut.

Les locuteurs du jeu de test sont **disjoints** de ceux de l'entraînement, et
une coupure temporelle sépare les textes. Un modèle ne peut donc pas obtenir
un bon score en ayant mémorisé une voix ou une phrase.

### Le protocole

Identique pour les quatre : **3 époques**, soit 2 574 pas, dont 257 de
montée en charge. Décodage CTC, vocabulaire de caractères construit sur le
corpus d'entraînement, extracteur de traits repris du modèle de base. Une
seule L4 24 Go, `fp16`, points de contrôle de gradient.

| Modèle produit | Base | Taux d'apprentissage | Lot | Durée | Perte finale (dev) | WER_seg |
|---|---|---|---|---|---|---|
| `wav2vec2-large-xlsr-53-fon-30h` | facebook/wav2vec2-large-xlsr-53 | 3·10⁻⁴ | 8×2 | 54 min | **0,468** | **38,6 %** |
| `mms-300m-fon-30h` | facebook/mms-300m | 3·10⁻⁴ | 8×2 | ~50 min | non conservée | **42,8 %** |
| `w2v-bert-2.0-fon-30h` | facebook/w2v-bert-2.0 | 3·10⁻⁵ | 4×4 | 116 min | 3,102 | 96,9 % |
| `AfriHuBERT-fon-30h` | ajesujoba/AfriHuBERT | 3·10⁻⁵ | 8×2 | 24 min | 3,078 | 100,0 % |

### Ce que ça montre

**Le fine-tuning fait la différence, pas la base.** `chrisjay/fonxlsr` part
exactement du même modèle que notre premier — `facebook/wav2vec2-large-xlsr-53`,
vérifié dans sa configuration — et obtient 69,3 % là où nous obtenons 38,6 %.
L'erreur est divisée par 1,8 avec 30 h de données bien choisies.

**Deux entraînements sur quatre ont échoué**, et il faut le dire. `w2v-bert-2.0`
et `AfriHuBERT` apprennent : leur perte chute nettement pendant
l'entraînement. Mais elle plafonne autour de 3,1 contre 0,47 pour le modèle
qui réussit — le signe qu'ils se sont installés dans la solution triviale du
CTC, prédire le symbole vide partout. Ce n'est pas un problème de taux
d'apprentissage : le réessai à 3·10⁻⁵ a donné exactement le même résultat.
Il leur faudrait beaucoup plus d'époques, ou plus de données.

Ces deux échecs restent au classement. Les retirer donnerait une image
flatteuse et fausse de ce que le fine-tuning garantit.

### Reproduire

Le code d'entraînement est dans le dépôt du projet (`finetune/train_ctc.py`),
et le calcul des scores dans `fonbench_eval.py`, publié dans ce Space.
"""


A_PROPOS = """
## FonBench

Premier classement public de reconnaissance vocale pour le **fongbe**, langue
tonale parlée par environ 2,3 millions de personnes au Bénin. Le projet
répond à une difficulté concrète : jusqu'ici, les scores publiés sur le
fongbe n'étaient pas comparables entre eux, faute d'un protocole et d'un jeu
de test communs.

### Pourquoi le corpus de test n'est pas publié

Les corpus fongbe publics circulent depuis 2016, et plusieurs modèles
diffusés se sont entraînés dessus. Leur WER sur ces données paraît alors
remarquable — sans rien dire de leur capacité réelle à transcrire une voix
nouvelle. Nous l'avons mesuré : l'un des jeux de test que nous utilisions
partageait **83 % de ses énoncés** avec les données d'entraînement d'un split
public.

Le jeu de test principal (**2 555 énoncés, 4,98 h, 45 locuteurs**) n'est donc
pas diffusé. Ses locuteurs sont disjoints de ceux de l'entraînement, et une
coupure temporelle sépare les textes. Seuls les scores agrégés sont rendus
publics : personne — pas même via ce Space — ne peut en télécharger l'audio
ou les transcriptions.

### Le protocole

- **Révision figée.** Chaque score est rattaché au hash exact du dépôt évalué.
  Republier un modèle sous le même nom ne change pas le score déjà obtenu.
- **Normalisation commune.** Même code de normalisation et de calcul pour
  tous les modèles, tons compris. Il est ouvert : `fonbench_eval.py`.
- **Aucun code arbitraire.** Les modèles sont chargés avec
  `trust_remote_code=False` : le code personnalisé éventuellement présent
  dans un dépôt n'est jamais exécuté. Les poids `.bin`, encore majoritaires
  sur les modèles fongbe, sont lus en mode `weights_only`.
- **Pas de calcul en double.** Un couple (modèle, révision, corpus) n'est
  jamais réévalué : le score existant est réutilisé.

### Soumettre un modèle

Le dépôt doit être **public** sur le Hub. Architectures reconnues :
wav2vec2, wav2vec2-BERT, HuBERT, MMS, Whisper. Aucun compte n'est requis.
"""


# --- interface ----------------------------------------------------------

def build_ui() -> gr.Blocks:
    try:
        benchs = get_benchmarks()
    except Exception:  # noqa: BLE001 — l'interface doit s'afficher malgré tout
        benchs = []
    choix = [(f"{b['name']} ({b.get('num_utterances', '?')} énoncés)", b["id"])
             for b in benchs]
    defaut = "jml-test-v1" if any(b["id"] == "jml-test-v1" for b in benchs) \
        else (benchs[0]["id"] if benchs else "")

    # Gradio 6 : `theme` et `css` se passent à launch(), plus au constructeur.
    with gr.Blocks(title="FonBench — leaderboard ASR fongbe") as demo:
        gr.HTML("<div class='fb-title'>FonBench</div>"
                "<div class='fb-sub'>Classement public des modèles de "
                "reconnaissance vocale pour le fongbe</div>")

        with gr.Tabs():
            with gr.Tab("Classement"):
                with gr.Row():
                    b_sel = gr.Dropdown(choix, value=defaut, label="Corpus",
                                        scale=3)
                    tri = gr.Dropdown(
                        ["Qualité (métrique de classement)", "Vitesse (RTFx)",
                         "Taille du modèle"],
                        value="Qualité (métrique de classement)",
                        label="Trier par", scale=2)
                with gr.Row():
                    f_arch = gr.Dropdown([], multiselect=True,
                                         label="Architecture", scale=2)
                    f_dec = gr.Dropdown([], multiselect=True,
                                        label="Décodage", scale=2)
                    f_cont = gr.Checkbox(label="Masquer les modèles contaminés",
                                         scale=2)
                    rafraichir = gr.Button("Rafraîchir", scale=1)

                # 15 colonnes ; seules « Modèle » (indice 1) et « Base »
                # (indice 11) contiennent des liens.
                DTYPES = (["str", "markdown"] + ["str"] * 9
                          + ["markdown"] + ["str"] * 3)
                entete = gr.Markdown()

                # Trois sections dans l'ordre du récit : d'où l'on part, ce
                # que le fine-tuning apporte, ce que fait la communauté. Un
                # classement unique laissait croire à une compétition entre
                # choses de natures différentes.
                titre_base = gr.Markdown()
                table_base = gr.Dataframe(interactive=False, wrap=True,
                                          datatype=DTYPES)
                titre_maison = gr.Markdown()
                table_maison = gr.Dataframe(interactive=False, wrap=True,
                                            datatype=DTYPES)
                titre_tiers = gr.Markdown()
                table_tiers = gr.Dataframe(interactive=False, wrap=True,
                                           datatype=DTYPES)
                gr.Markdown(NOTE_METRIQUES, elem_classes="fb-note")

                entrees = [b_sel, f_arch, f_dec, f_cont, tri]
                sorties = [table_base, table_maison, table_tiers, entete,
                           titre_base, titre_maison, titre_tiers,
                           f_arch, f_dec]
                for widget in (b_sel, tri, f_arch, f_dec, f_cont):
                    widget.change(build_table, entrees, sorties)
                rafraichir.click(lambda: _cache.clear(), None, None).then(
                    build_table, entrees, sorties)
                demo.load(build_table, entrees, sorties)

            with gr.Tab("File d'attente"):
                etat_line = gr.Markdown()
                q_table = gr.Dataframe(interactive=False, wrap=True)
                gr.Button("Rafraîchir").click(build_queue, None,
                                              [q_table, etat_line])
                gr.Markdown(
                    "L'évaluation tourne par tranches sur le GPU partagé du "
                    "Space (ZeroGPU). Le calcul lui-même est rapide — quelques "
                    "minutes pour un modèle CTC — mais le quota GPU quotidien "
                    "est limité : une évaluation peut s'étaler sur plusieurs "
                    "heures, en pause entre deux tranches. Une évaluation "
                    "interrompue reprend exactement là où elle s'était arrêtée.",
                    elem_classes="fb-note")
                demo.load(build_queue, None, [q_table, etat_line])

            with gr.Tab("Soumettre un modèle"):
                gr.Markdown(
                    "Le dépôt doit être **public** et ne pas dépendre de code "
                    "personnalisé : `trust_remote_code` est désactivé. Les "
                    "poids `safetensors` comme `.bin` sont acceptés. "
                    "Aucun compte requis.")
                s_model = gr.Textbox(label="Identifiant Hugging Face",
                                     placeholder="organisation/nom-du-modele")
                with gr.Row():
                    s_user = gr.Textbox(label="Votre pseudo HF (facultatif)")
                    s_contact = gr.Textbox(label="Contact (facultatif)")
                s_note = gr.Textbox(label="Note (facultatif)", lines=2,
                                    placeholder="Base, données d'entraînement…")
                s_bench = gr.Dropdown(choix, value=defaut, label="Corpus")
                with gr.Row():
                    s_train = gr.Textbox(
                        label="Corpus d'entraînement (facultatif)",
                        placeholder="ALFFA, Zenodo, corpus privé…",
                        info="Affiché au classement : c'est ce qui permet de "
                             "comparer honnêtement deux modèles.")
                    s_hours = gr.Number(label="Heures d'entraînement "
                                              "(facultatif)", value=None)
                s_fon = gr.Checkbox(
                    label="Ce modèle a été entraîné ou affiné sur du fongbe",
                    info="Décochez pour un modèle générique ou multilingue : "
                         "il ira dans la section « Modèles de base ».",
                    value=True)
                s_out = gr.Markdown()
                gr.Button("Soumettre", variant="primary").click(
                    submit,
                    [s_model, s_user, s_contact, s_note, s_bench, s_fon,
                     s_train, s_hours],
                    s_out)

            with gr.Tab("Fine-tuning"):
                gr.Markdown(FINE_TUNING, elem_classes="fb-note")

            with gr.Tab("À propos"):
                gr.Markdown(A_PROPOS, elem_classes="fb-note")

    return demo


THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="amber")

# Au niveau du module, pas sous `__main__` : le lanceur de Hugging Face
# importe app.py et cherche une variable nommée `demo`.
evaluator.start()
demo = build_ui()

if __name__ == "__main__":
    demo.launch(css=CSS, theme=THEME)
