/* FonBench — version statique du classement.
 *
 * Un Space statique ne peut pas exécuter de Python : cette copie affiche le
 * classement, la file et le formulaire, mais l'évaluation reste sur le Space
 * Gradio qui détient le GPU et l'accès au corpus privé. Les données sont lues
 * en direct depuis la même base : rien ici n'est une copie figée.
 *
 * La clé ci-dessous est publique par conception — c'est la Row Level Security
 * qui décide de ce qui est lisible, pas le secret de la clé.
 */
const SUPABASE = "https://cqdimvcnmhrsdcoobkmd.supabase.co/rest/v1";
const ANON = "sb_publishable_MapYll-_Y0hNoLYOfaDR3w_tsTEHyiz";
const H = { apikey: ANON };

const EVALUATEUR = "https://huggingface.co/spaces/Kimyayd/FonBench";

const TYPES = { base: "🌍 General", maison: "🔧 FonBench", tiers: "👥 Community" };
// « Fine-tuned » réunit les deux origines : c'est la question la plus
// fréquente — quels modèles ont vu du fongbe.
const VUES = [
  ["All models", null],
  ["🎯 Fine-tuned on Fon", ["maison", "tiers"]],
  ["🔧 By FonBench", ["maison"]],
  ["👥 By the community", ["tiers"]],
  ["🌍 General-purpose", ["base"]],
];

// Décodage avec ou sans n-gram externe. La variante est marquée dans la
// révision (« <sha>:kenlm-a0.6-b100 ») : c'est déjà l'identité exacte de la
// configuration évaluée, pas besoin d'une colonne dédiée.
const LM_VUES = [
  ["All decoding", null],
  ["With LM", true],
  ["No LM", false],
];

// Variante avec LM : suffixe « :kenlm-… » (soumissions FonBench), « #kenlm… » (benchmark JML v2.1, externes)
// ou « + KenLM » dans le nom (systèmes JML v2.1).
const avecKenlm = (r) => /[:#]kenlm|\+\s*kenlm/i.test(r.model_revision || "");

const SUFFIXE_LM = /:kenlm-[^:]*$/;

// Une ligne par modele, portant les deux WER de decodage. Les
// configurations d'un meme modele ne different que par le suffixe de
// revision : on regroupe la-dessus. La ligne affichee reste celle retenue au
// classement (non masquee) ; l'autre ne sert qu'a remplir la colonne de WER
// qui lui manque. Un groupe sans aucune ligne visible reste absent, ce qui
// permet d'ecarter durablement un checkpoint sans perdre ses mesures.
//
// rankByWer : un benchmark peut imposer sa metrique de classement
// (benchmarks.ranking_metric = 'wer' : WER AVEC tons, protocole JML v2.1) ;
// sinon T-WER la ou les tons sont annotes, WER_seg a defaut.
function apparier(rows, rankByWer = false) {
  const groupes = new Map();
  for (const r of rows) {
    const cle = r.model_id + "|" + (r.model_revision || "").replace(SUFFIXE_LM, "");
    if (!groupes.has(cle)) groupes.set(cle, []);
    groupes.get(cle).push(r);
  }
  const sortie = [];
  for (const membres of groupes.values()) {
    const visibles = membres.filter((r) => !r.is_hidden);
    if (!visibles.length) continue;
    // Configuration retenue = la meilleure selon la metrique qui classe.
    const rang = (r) => rankByWer ? (r.wer ?? 9e9) : (r.twer ?? r.wer_notone ?? r.wer ?? 9e9);
    const canon = visibles.reduce((a, b) => (rang(a) <= rang(b) ? a : b));
    const glouton = membres.find((r) => !avecKenlm(r));
    const avec = membres.find((r) => avecKenlm(r));
    sortie.push(Object.assign({}, canon, {
      wer_greedy: (glouton || canon).wer,
      wer_lm: avec ? avec.wer : null,
      a_variante_lm: !!avec,
    }));
  }
  return sortie;
}

const ONGLETS = [
  ["leaderboard", "Leaderboard"], ["queue", "Queue"],
  ["submit", "Submit a model"], ["finetuning", "Fine-tuning"], ["about", "About"],
];

let etat = { vue: 0, lm: 0, benchmarks: [], resultats: [], tri: null, sens: 1 };

/* --- accès aux données ------------------------------------------------ */

async function lire(chemin) {
  const r = await fetch(`${SUPABASE}/${chemin}`, { headers: H });
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

/* --- mise en forme ----------------------------------------------------- */

const pct = (x) => (x === null || x === undefined ? "—" : (x * 100).toFixed(2));

function taille(n) {
  if (!n) return "—";
  return n >= 1e9 ? `${(n / 1e9).toFixed(1)}B` : `${Math.round(n / 1e6)}M`;
}

/* La colonne model_kind a d'abord valu « fongbe » ou « base » avant de passer
 * à trois valeurs. On retombe sur le préfixe du dépôt le cas échéant, sinon
 * une base à l'ancien schéma ferait disparaître des lignes entières. */
function categorie(r) {
  const k = r.model_kind;
  if (["base", "maison", "tiers"].includes(k)) return k;
  if (k === "fongbe") return r.model_id.startsWith("fonbench/") ? "maison" : "tiers";
  return "base";
}

/* Chaque nom du classement renvoie vers la source réellement évaluée :
 * - dépôt Hugging Face : la révision exacte téléchargée pour l'évaluation
 *   (« /tree/<sha> », sha en tête de model_revision) ;
 * - omniASR (Meta) : chargé par les cartes fairseq2 du paquet
 *   omnilingual-asr (poids sur dl.fbaipublicfiles.com, pas sur Hugging
 *   Face) : on renvoie vers la carte, à un commit figé ;
 * - pilotes JML v2.1 (aucun dépôt de modèle) : leurs hypothèses du test,
 *   dans l'archive privée JML ; systèmes JML : le paquet évalué.
 * Sans cela, https://huggingface.co/<nom> mène à une page 404. */
const CARTES_OMNI = "https://github.com/facebookresearch/omnilingual-asr/blob/94925bae799b77a3e0c802cb02447637b1f70a84/src/omnilingual_asr/cards/models/rc_models_";
const OMNI = {
  "omniASR_CTC_300M": "v1.yaml#L47",
  "omniASR_CTC_1B": "v1.yaml#L55",
  "omniASR_CTC_3B": "v1.yaml#L63",
  "omniASR_CTC_7B": "v1.yaml#L71",
  "omniASR_LLM_300M": "v1.yaml#L79",
  "omniASR_LLM_1B": "v1.yaml#L87",
  "omniASR_LLM_3B": "v1.yaml#L95",
  "omniASR_LLM_7B": "v1.yaml#L103",
  "omniASR_LLM_7B_ZS": "v1.yaml#L111",
  "omniASR_CTC_300M_v2": "v2.yaml#L12",
  "omniASR_CTC_1B_v2": "v2.yaml#L20",
  "omniASR_CTC_3B_v2": "v2.yaml#L28",
  "omniASR_CTC_7B_v2": "v2.yaml#L36",
  "omniASR_LLM_300M_v2": "v2.yaml#L44",
  "omniASR_LLM_1B_v2": "v2.yaml#L52",
  "omniASR_LLM_3B_v2": "v2.yaml#L60",
  "omniASR_LLM_7B_v2": "v2.yaml#L68",
  "omniASR_LLM_Unlimited_300M_v2": "v2.yaml#L76",
  "omniASR_LLM_Unlimited_1B_v2": "v2.yaml#L84",
  "omniASR_LLM_Unlimited_3B_v2": "v2.yaml#L92",
  "omniASR_LLM_Unlimited_7B_v2": "v2.yaml#L100"
};
const ARCHIVE_JML = "https://huggingface.co/JaimeMaLangue/fon-meilleur-asr";
const HYP_JML = ARCHIVE_JML + "/blob/main/benchmark-v2.1/hypotheses/";
const PILOTES_HYP = {
  "omni-ctc300m-v21": "omni-ctc300m-v21__bench__hyp-test.jsonl",
  "omni-llm1b-v21-e": "omni-llm1b-v21-e__bench__hyp-test.jsonl",
  "omni-llm300m-v2-v21": "omni-llm300m-v2-v21__bench__hyp-test.jsonl",
  "omni-llm300m-v21": "omni-llm300m-v21__bench__hyp-test.jsonl",
  "omni-llm300m-v21-g7": "omni-llm300m-v21-g7__bench__hyp-test.jsonl",
  "omniasr-llm1b-v2": "omni-llm1b-v2-v21__bench__hyp-test.jsonl",
  "qwen3asr-06b": "v21-pilote-qwen3asr-06b__bench__hyp-test-faisceau5.jsonl",
  "qwen3asr-17b": "v21-pilote-qwen3asr-17b__bench__hyp-test-faisceau5.jsonl",
  "seamless-m4t-v2": "v21-pilote-seamless-m4t-v2__bench__hyp-test-faisceau5.jsonl",
  "simba-s": "v21-pilote-simba-s__bench__hyp-test-faisceau5.jsonl",
  "tetes-hybride": "v21-pilote-tetes-hybride__bench__hyp-test-pas005000.jsonl",
  "tetes-transducteur": "v21-pilote-tetes-transducteur__bench__hyp-test-pas005000.jsonl",
  "tetes-transducteur-w2vbert-cpt": "v21-pilote-tetes-transducteur-w2vbert-cpt__bench__hyp-test-pas005000.jsonl",
};

function urlModele(id, revision) {
  if (id.startsWith("omniASR/")) {
    const c = OMNI[id.slice("omniASR/".length)];
    return c ? CARTES_OMNI + c : "https://github.com/facebookresearch/omnilingual-asr";
  }
  if (id.startsWith("JML/pilote-")) {
    const p = id.slice("JML/pilote-".length);
    // Les deux seuls pilotes dont les poids (pas 5 000) ont été gardés.
    if (["tetes-transducteur-w2vbert-cpt", "w2vbert-cpt-car"].includes(p))
      return `${ARCHIVE_JML}/tree/main/resultats/v21-pilote-${p}`;
    return HYP_JML + (PILOTES_HYP[p] || `v21-pilote-${p}__bench__hyp-test-glouton.jsonl`);
  }
  const rev = (revision || "").split(/[#:]/)[0];
  if (id === "JaimeMaLangue/fon-meilleur-asr" && rev.startsWith("modele-final-vote-v1"))
    return ARCHIVE_JML + "/tree/main/modele-final-vote-v1";
  if (/^[0-9a-f]{40}$/.test(rev)) return `https://huggingface.co/${id}/tree/${rev}`;
  return `https://huggingface.co/${id}`;
}

function lienModele(id, checkpoint, revision) {
  if (!id) return "—";
  const url = urlModele(id, revision);
  const base = `<a href="${url}" target="_blank" rel="noopener">${id}</a>`;
  return checkpoint ? `${base}<br><small>↳ ${checkpoint}</small>` : base;
}

const esc = (s) =>
  String(s).replace(/[&<>"]/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* --- classement -------------------------------------------------------- */

const COLONNES = [
  ["#", null], ["Model", null], ["Type", null],
  ["WER", "wer"], ["WER (no tones)", "wer_notone"],
  ["CER", "cer"], ["CER (no tones)", "cer_notone"],
  ["Size", "model_params"],
  ["Base model", null], ["Trained on", null],
  ["Architecture", null], ["Decoder", null],
];

function entraineSur(r) {
  if (!r.train_data) return "not declared";
  if (r.train_data === "aucun fongbe") return "no Fon data";
  return r.train_hours ? `${r.train_data} · ${+r.train_hours}h` : r.train_data;
}

function dessinerClassement() {
  const rows = etat.resultats;
  const bench = etat.benchmarks.find((b) => b.id === document.getElementById("bench").value) || {};

  // Renseigne les listes d'architectures et de décodeurs à partir des données.
  for (const [id, champ] of [["arch", "architecture"], ["dec", "decoder_type"]]) {
    const sel = document.getElementById(id);
    const vals = [...new Set(rows.map((r) => r[champ]).filter(Boolean))].sort();
    const courant = sel.value;
    sel.innerHTML = '<option value="">all</option>' +
      vals.map((v) => `<option${v === courant ? " selected" : ""}>${esc(v)}</option>`).join("");
  }

  let sel = rows.slice();
  const vises = VUES[etat.vue][1];
  if (vises) sel = sel.filter((r) => vises.includes(categorie(r)));
  const a = document.getElementById("arch").value;
  const d = document.getElementById("dec").value;
  if (a) sel = sel.filter((r) => r.architecture === a);
    if (d) sel = sel.filter((r) => r.decoder_type === d);
  const viseLm = LM_VUES[etat.lm][1];
  if (viseLm !== null) sel = sel.filter((r) => !!r.a_variante_lm === viseLm);
  if (document.getElementById("contam").checked)
    sel = sel.filter((r) => !r.contamination_flag);

  // Le corpus annote-t-il les tons ? Si oui le T-WER fait foi, sinon le
  // WER_seg : comparer des WER bruts entre conventions tonales différentes
  // n'aurait aucun sens. Un benchmark peut imposer sa propre métrique
  // (ranking_metric = 'wer' : WER avec tons, protocole JML v2.1).
  const rankByWer = bench.ranking_metric === "wer";
  const tonal = rows.some((r) => r.twer !== null && r.twer !== undefined);
  const metrique = rankByWer ? "wer" : (tonal ? "twer" : "wer_notone");
  const grand = 9e9;

  if (etat.tri) {
    sel.sort((x, y) => etat.sens * ((x[etat.tri] ?? grand) - (y[etat.tri] ?? grand)));
  } else {
    const mode = document.getElementById("sort").value;
    if (mode === "size") sel.sort((x, y) => (x.model_params ?? 0) - (y.model_params ?? 0));
    else sel.sort((x, y) => (x[metrique] ?? grand) - (y[metrique] ?? grand));
  }

  const medaille = { 1: "🥇", 2: "🥈", 3: "🥉" };
  const corps = sel.map((r, i) => {
    // Séparateur « # » (benchmarks importés) ou « : » (checkpoint, kenlm).
    const rev = r.model_revision || "";
    const sep = rev.includes("#") ? "#" : ":";
    const ck = rev.split(sep);
    const nom = lienModele(r.model_id, ck.length > 1 ? esc(ck.slice(1).join(sep)) : null, rev)
      + (r.contamination_flag ? " ⚠️" : "");
    return `<tr>
      <td class="num">${i + 1} ${medaille[i + 1] || ""}</td>
      <td>${nom}</td><td>${TYPES[categorie(r)]}</td>
      <td class="num">${pct(r.wer)}</td><td class="num">${pct(r.wer_notone)}</td>
      <td class="num">${pct(r.cer)}</td><td class="num">${pct(r.cer_notone)}</td>
      <td class="num">${taille(r.model_params)}</td>
      <td>${lienModele(r.base_model, null)}</td>
      <td>${esc(entraineSur(r))}</td>
      <td>${esc(r.architecture || "—")}</td><td>${esc((r.decoder_type || "—") +
        (avecKenlm(r) ? " + kenlm" : ""))}</td>
    </tr>`;
  }).join("");

  document.getElementById("board").innerHTML =
    `<thead><tr>${COLONNES.map(([t, c], i) =>
      `<th data-col="${c || ""}" title="${c ? "Trier" : ""}">${t}${
        etat.tri === c && c ? (etat.sens > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}
     </tr></thead><tbody>${corps || '<tr><td colspan="12">Aucun modèle.</td></tr>'}</tbody>`;

  document.querySelectorAll("#board th[data-col]").forEach((th) => {
    const c = th.dataset.col;
    if (!c) return;
    th.onclick = () => {
      etat.sens = etat.tri === c ? -etat.sens : 1;
      etat.tri = c;
      dessinerClassement();
    };
  });

  const compte = { maison: 0, tiers: 0, base: 0 };
  sel.forEach((r) => compte[categorie(r)]++);
  const drapeau = `<svg viewBox="0 0 30 20" width="20" height="13"
      style="border-radius:2px"><rect width="30" height="20" fill="#FCD116"/>
      <rect y="10" width="30" height="10" fill="#E8112D"/>
      <rect width="12" height="20" fill="#008751"/></svg>`;
  document.getElementById("meta").innerHTML =
    `<span>${drapeau} <b>${esc(bench.name || "")}</b></span>
     <span><b>${bench.num_utterances ?? "?"}</b> utterances</span>
     <span><b>${bench.duration_hours ?? "?"}</b> hours</span>
     ${bench.is_private ? '<span class="badge">private test set</span>' : ""}
     <span>ranked by <b>${rankByWer ? "WER" : (tonal ? "T-WER" : "WER_seg")}</b></span>
     <span><b>${sel.length}</b> of ${rows.length} models shown</span>
     <span>🔧 <b>${compte.maison}</b>&nbsp;fine-tuned by FonBench · 👥
       <b>${compte.tiers}</b>&nbsp;fine-tuned by the community · 🌍
       <b>${compte.base}</b>&nbsp;general-purpose</span>`;

  document.getElementById("legend").innerHTML =
    "All error rates in <b>%</b>, lower is better. <b>⚠️</b> marks a model " +
    "likely trained on this test set: its score is not comparable. Click a " +
    "column header to sort.";
}

async function chargerClassement() {
  const id = document.getElementById("bench").value;
  const bench = etat.benchmarks.find((b) => b.id === id) || {};
  try {
    etat.resultats = apparier(await lire(
      `results?benchmark_id=eq.${encodeURIComponent(id)}&select=*`),
      bench.ranking_metric === "wer");
    dessinerClassement();
  } catch (e) {
    document.getElementById("board").innerHTML =
      `<tbody><tr><td>Database unreachable: ${esc(e.message)}</td></tr></tbody>`;
  }
}

/* --- file d'attente ---------------------------------------------------- */

async function chargerFile() {
  const etats = {
    pending: "⏳ pending", running: "⚙️ running", done: "✅ done",
    failed: "❌ failed", rejected: "🚫 rejected",
  };
  try {
    const rows = await lire("public_queue?select=*&order=created_at.desc&limit=50");
    const corps = rows.map((r) => {
      const t = r.progress_total || 0, f = r.progress_done || 0;
      let av = t ? `${f}/${t}` : "—";
      if (t && r.status === "running") av += ` (${Math.floor((f * 100) / t)}%)`;
      return `<tr><td>${esc(r.model_id)}</td><td>${etats[r.status] || esc(r.status)}</td>
        <td class="num">${av}</td><td>${esc((r.error_message || "").slice(0, 120))}</td>
        <td>${esc((r.created_at || "").slice(0, 10))}</td></tr>`;
    }).join("");
    document.getElementById("queue").innerHTML =
      `<thead><tr><th>Model</th><th>Status</th><th>Progress</th><th>Details</th>
       <th>Submitted</th></tr></thead>
       <tbody>${corps || '<tr><td colspan="5">Queue empty.</td></tr>'}</tbody>`;
  } catch (e) {
    document.getElementById("queue").innerHTML =
      `<tbody><tr><td>Database unreachable: ${esc(e.message)}</td></tr></tbody>`;
  }
}

/* --- soumission -------------------------------------------------------- */

async function soumettre(ev) {
  ev.preventDefault();
  const sortie = document.getElementById("submit-out");
  const val = (id) => document.getElementById(id).value.trim();
  if (!val("f-bench")) {
    sortie.innerHTML = '<div class="msg"><b>Submissions are closed</b><br>No test set ' +
      "currently accepts submissions: the active benchmarks are evaluated by the " +
      "JML team with their own protocol.</div>";
    return;
  }
  const modele = val("f-model");
  const bouts = modele.split("/");
  if (bouts.length !== 2 || !bouts[0] || !bouts[1]) {
    sortie.innerHTML = '<div class="msg"><b>❌ Invalid format</b><br>The identifier ' +
      "must look like <code>organisation/name</code>, exactly as it appears in " +
      "the model URL on Hugging Face.</div>";
    return;
  }
  const corps = { model_id: modele, benchmark_id: val("f-bench") };
  for (const [champ, id] of [["hf_username", "f-user"], ["contact", "f-contact"],
                             ["note", "f-note"], ["train_data", "f-data"],
                             ["base_model", "f-base"]]) {
    if (val(id)) corps[champ] = val(id);
  }
  if (val("f-hours")) corps.train_hours = parseFloat(val("f-hours"));

  try {
    const r = await fetch(`${SUPABASE}/public_requests`, {
      method: "POST",
      headers: { ...H, "Content-Type": "application/json", Prefer: "return=minimal" },
      body: JSON.stringify(corps),
    });
    if (!r.ok) {
      // La base applique elle-même les garde-fous (doublon, débit, file
      // pleine) et renvoie un message déjà rédigé.
      let detail = await r.text();
      try { detail = JSON.parse(detail).message || detail; } catch (_) {}
      sortie.innerHTML = `<div class="msg"><b>❌ Submission rejected</b><br>${esc(detail)}</div>`;
      return;
    }
    sortie.innerHTML = `<div class="msg"><b>✅ <code>${esc(modele)}</code> is queued</b><br>
      Evaluation runs in slices on the GPU of
      <a href="${EVALUATEUR}" target="_blank" rel="noopener">Kimyayd/FonBench</a>.
      Depending on the available quota, expect anywhere from a few minutes to a
      few hours. The score will appear in the leaderboard once computed — follow
      progress in the <b>Queue</b> tab.</div>`;
    chargerFile();
  } catch (e) {
    sortie.innerHTML = `<div class="msg"><b>❌ Could not submit</b><br>${esc(e.message)}</div>`;
  }
}

/* --- textes longs ------------------------------------------------------ */

const NOTE_METRIQUES = `
<h3>Reading the table</h3>
<p>Fon is a <b>tonal</b> language: tones are written with diacritics (á, ɔ́, ě…)
and change the meaning of words. But Fon corpora don't follow the same
convention — some mark no tone at all. A raw WER therefore isn't comparable
from one corpus to the next. Hence two views of the same errors.</p>
<table>
<tr><th>Metric</th><th>What it tells you</th></tr>
<tr><td><b>WER</b></td><td>Word error rate, <b>tones included</b>: a wrong tone
 makes the word wrong.</td></tr>
<tr><td><b>WER (no tones)</b></td><td>The same word errors after <b>stripping tone
 marks</b>. Measures phonetic accuracy and stays comparable across every corpus.</td></tr>
<tr><td><b>CER</b></td><td>Character error rate, tones included.</td></tr>
<tr><td><b>CER (no tones)</b></td><td>The same character errors after stripping tone
 marks.</td></tr>
</table>
<p><b>Model types.</b> 🌍 <i>General-purpose</i> models were not built for Fon:
some are multilingual systems that do cover it among a thousand other languages
(the MMS family ships a Fon adapter), others are multilingual without Fon, and
others again are monolingual systems for English or French. They are not
<i>base</i> models in the pretrained sense — <code>wav2vec2-large-960h-lv60-self</code>
is a finished English recogniser, not a starting point. The <b>Trained on</b>
column says exactly what each one saw. 🔧 <i>FonBench</i> and 👥 <i>Community</i>
models were fine-tuned on Fon.</p>
<p>Truly <i>base</i> models — raw pretrained checkpoints such as
<code>facebook/wav2vec2-large-xlsr-53</code> — cannot appear here at all: without
a CTC head or a vocabulary they transcribe nothing. They show up only in the
<b>Base model</b> column, as the starting point of the models fine-tuned from
them.</p>`;

const FINE_TUNING = `
<h3>The FonBench fine-tuning runs</h3>
<p><i>These four runs and their scores belong to the former test set (JML test v1.0, 2,555
utterances). They are not comparable with the ranking of the current benchmark.</i></p>
<p>Four pretrained models were fine-tuned on Fon under strictly identical
conditions, so that any gap between them comes from the starting model alone.</p>
<p><b>The data.</b> The training corpus holds 44,225 utterances, of which
<b>13,716 were kept — 30.00 hours from 471 speakers</b>. The sample is not drawn
at random: it is built by taking turns across speakers, each contributing a
little before any one of them dominates. For generalisation, the diversity of
voices matters more than raw volume.</p>
<p>The 471 training speakers and the 45 test speakers are <b>strictly
disjoint</b> — verified, zero in common. A temporal cutoff separates the
transcripts; 20 sentences out of 2,555 (0.8%) do appear in both, too few to move
a score but worth stating rather than claiming a perfect separation.</p>
<p><b>The protocol.</b> Identical across all four: 3 epochs, i.e. 2,574 steps
with 257 of warmup. CTC decoding, character vocabulary built from the training
corpus, feature extractor taken from the base model. A single 24 GB L4,
<code>fp16</code>, gradient checkpointing.</p>
<table>
<tr><th>Resulting model</th><th>Base</th><th>LR</th><th>Batch</th>
    <th>Wall time</th><th>Dev loss</th><th>WER_seg</th></tr>
<tr><td><code>wav2vec2-large-xlsr-53-fon-30h</code></td><td>wav2vec2-large-xlsr-53</td>
    <td>3·10⁻⁴</td><td>8×2</td><td>54 min</td><td><b>0.468</b></td><td><b>38.6%</b></td></tr>
<tr><td><code>mms-300m-fon-30h</code></td><td>mms-300m</td><td>3·10⁻⁴</td>
    <td>8×2</td><td>not retained</td><td>not retained</td><td><b>42.8%</b></td></tr>
<tr><td><code>w2v-bert-2.0-fon-30h</code></td><td>w2v-bert-2.0</td><td>3·10⁻⁵</td>
    <td>4×4</td><td>116 min</td><td>3.102</td><td>96.9%</td></tr>
<tr><td><code>AfriHuBERT-fon-30h</code></td><td>ajesujoba/AfriHuBERT</td>
    <td>3·10⁻⁵</td><td>8×2</td><td>24 min</td><td>3.078</td><td>100.0%</td></tr>
</table>
<p><b>Fine-tuning makes the difference, not the base.</b>
<code>chrisjay/fonxlsr</code> starts from exactly the same model as our best run
— <code>facebook/wav2vec2-large-xlsr-53</code>, confirmed in its configuration —
and reaches 69.3% where we reach 38.6%. The error is cut by a factor of 1.8 with
30 hours of well-chosen data.</p>
<p><b>Two runs out of four failed</b>, and that deserves saying plainly.
<code>w2v-bert-2.0</code> and <code>AfriHuBERT</code> do learn: their loss drops
clearly during training. But it plateaus around 3.1 against 0.47 for the run that
succeeds — the signature of settling into the trivial CTC solution, emitting the
blank symbol everywhere. This is not a learning-rate problem: both were first run
at 3·10⁻⁴, then rerun at 3·10⁻⁵ — the figures in the table — for exactly the same
outcome. The same collapse was later reproduced independently by three
<code>afrihubert-fon-asr-vanilla</code> runs from another team, all between 97.8%
and 99.7%; the same encoder preceded by continued pretraining on 960 h of Fon
reaches 18.3%. Four failures and one success point at the same cause.</p>
<p>Both failures stay in the leaderboard. Removing them would paint a flattering
and false picture of what fine-tuning guarantees.</p>
<p><b>Reproducing.</b> The training and evaluation code is published at
<a href="https://github.com/Izzoudine/EvalScripts" target="_blank" rel="noopener">
github.com/Izzoudine/EvalScripts</a> — one script per evaluated model.</p>`;

const A_PROPOS = `
<h3>FonBench</h3>
<p>The first public speech-recognition leaderboard for <b>Fon</b>, a tonal
language spoken by over two million people in Benin. The project answers a
concrete difficulty: until now, published Fon results were not comparable with
one another, for lack of a shared protocol and a shared test set.</p>
<h3>Why the test set is not published</h3>
<p>Public Fon corpora have been circulating since 2016, and several released
models were trained on them. Their WER on that data then looks remarkable —
while saying nothing about their real ability to transcribe an unseen voice. We
measured it: one of the test sets we were using shared <b>83% of its
utterances</b> with the training split of a public dataset.</p>
<p>The test set of the current benchmark, <b>JML Fon v2.1</b>, holds
<b>6,382 utterances, 13.97 hours and 60 speakers</b>. It is therefore not
distributed: only aggregate scores are made public. Its clips, speakers and
sentences are disjoint from the v2.1 training data (checked on the published
identifier lists); 259 of its clips come from the former official test, none of
them in the v2.1 training data. A model whose training predates v2.1 may still
have heard some of its voices: such rows carry a <b>⚠ contamination</b> mark.</p>
<h3>The protocol</h3>
<ul>
<li><b>Pinned revision.</b> Every score is tied to the exact commit hash of the
 repository evaluated.</li>
<li><b>One scorer for every row.</b> WER and CER, with and without tones, come
 from the JML reference code (<code>jml_v21/</code> in the files of the
 <a href="${EVALUATEUR}" target="_blank" rel="noopener">evaluator Space</a>,
 copied unchanged). Imported and evaluated rows use the same code. The ranking
 is on the <b>WER with tones</b>.</li>
<li><b>No arbitrary code, with two documented exceptions.</b> Models are loaded
 with <code>trust_remote_code=False</code>. The exceptions are pinned to a
 reviewed revision: <code>asrDIL/fonglab-asr-w2vbert</code>, whose own decoding
 package is executed, and two private <code>Fongbe-ASR</code> repositories in
 standard format, read with a token and run without any repository code.</li>
<li><b>Where a row comes from.</b> Evaluated on the evaluator Space; imported
 from JML (computed by JML); or outputs supplied by the authors and scored here
 (stated in the row's revision text).</li>
<li><b>No duplicate work.</b> A (model, revision, corpus) triple is never
 re-evaluated.</li>
</ul>
<h3>Where things run</h3>
<p>This page is a <i>static</i> Space: it renders the leaderboard and accepts
submissions, but cannot execute Python. Evaluation runs on
<a href="${EVALUATEUR}" target="_blank" rel="noopener">Kimyayd/FonBench</a>,
which holds the GPU and the read access to the private test set. Both read and
write the same database, so what you see here is live, not a copy.</p>
<h3>Verify any number</h3>
<p>The scoring code of the current benchmark is published, unchanged, in the
files of the <a href="${EVALUATEUR}" target="_blank" rel="noopener">evaluator
Space</a> (<code>jml_v21/</code>, with the commit and SHA-256 of the JML
reference code). Applied to the published outputs of four models, it returns
exactly the scores that JML imported. The scripts of the previous protocol use
another text normalisation and do not reproduce the current rows.</p>`;

/* --- démarrage --------------------------------------------------------- */

function onglets() {
  const nav = document.getElementById("tabs");
  nav.innerHTML = ONGLETS.map(([id, titre], i) =>
    `<button data-tab="${id}" aria-selected="${i === 0}">${titre}</button>`).join("");
  nav.querySelectorAll("button").forEach((b) => {
    b.onclick = () => {
      nav.querySelectorAll("button").forEach((x) =>
        x.setAttribute("aria-selected", x === b));
      ONGLETS.forEach(([id]) =>
        document.getElementById(`tab-${id}`).classList.toggle("hidden", id !== b.dataset.tab));
      if (b.dataset.tab === "queue") chargerFile();
    };
  });
}

async function demarrer() {
  onglets();
  document.getElementById("metrics-note").innerHTML = NOTE_METRIQUES;
  document.getElementById("ft").innerHTML = FINE_TUNING;
  document.getElementById("about").innerHTML = A_PROPOS;

  document.getElementById("views").innerHTML = VUES.map(([t], i) =>
    `<button data-vue="${i}" aria-pressed="${i === 0}">${t}</button>`).join("");
  document.querySelectorAll("#views button").forEach((b) => {
    b.onclick = () => {
      etat.vue = +b.dataset.vue;
      document.querySelectorAll("#views button").forEach((x) =>
        x.setAttribute("aria-pressed", x === b));
      dessinerClassement();
    };
  });

  document.getElementById("lmviews").innerHTML = LM_VUES.map(([t], i) =>
    `<button data-lm="${i}" aria-pressed="${i === 0}">${t}</button>`).join("");
  document.querySelectorAll("#lmviews button").forEach((b) => {
    b.onclick = () => {
      etat.lm = +b.dataset.lm;
      document.querySelectorAll("#lmviews button").forEach((x) =>
        x.setAttribute("aria-pressed", x === b));
      dessinerClassement();
    };
  });

  try {
    etat.benchmarks = await lire("benchmarks?is_active=eq.true&select=*&order=id");
  } catch (e) {
    document.getElementById("meta").textContent = `Database unreachable: ${e.message}`;
    return;
  }
  // Le classement s'ouvre sur le benchmark le plus complet.
  const defautBench = etat.benchmarks.some((x) => x.id === "jml-v2-1")
    ? "jml-v2-1" : "jml-test-v1";
  const libelle = (b) =>
    `${esc(b.name)} (${b.num_utterances ?? "?"} utterances)`;
  document.getElementById("bench").innerHTML = etat.benchmarks.map((b) =>
    `<option value="${esc(b.id)}"${b.id === defautBench ? " selected" : ""}>
      ${libelle(b)}</option>`).join("");
  // Un benchmark peut fermer ses soumissions (résultats importés, évaluation
  // faite par JML avec son propre protocole) : il reste visible au
  // classement mais disparaît du formulaire de soumission.
  document.getElementById("f-bench").innerHTML = etat.benchmarks
    .filter((b) => b.accepts_submissions !== false)
    .map((b) => `<option value="${esc(b.id)}">${libelle(b)}</option>`).join("");

  ["bench", "sort", "arch", "dec"].forEach((id) => {
    document.getElementById(id).onchange = () => {
      etat.tri = null;
      if (id === "bench") chargerClassement(); else dessinerClassement();
    };
  });
  document.getElementById("contam").onchange = dessinerClassement;
  document.getElementById("refresh").onclick = chargerClassement;
  document.getElementById("refresh-queue").onclick = chargerFile;
  document.getElementById("submit-form").onsubmit = soumettre;

  chargerClassement();
}

demarrer();
