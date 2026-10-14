export type Profile = {
  id: string;
  email: string | null;
  full_name: string | null;
  affiliation: string | null;
  hf_username: string | null;
  motivation: string | null;
  role: "user" | "admin";
  status: "pending" | "approved" | "suspended";
  quota_limit: number;
  quota_period: "day" | "week" | "month";
  created_at: string;
  updated_at: string;
};

export type Benchmark = {
  id: string;
  name: string;
  description: string | null;
  hf_dataset_id: string;
  hf_revision: string;
  hf_config: string | null;
  hf_split: string;
  version: number;
  num_utterances: number | null;
  duration_hours: number | null;
  source_url: string | null;
  license: string | null;
  is_active: boolean;
  is_private: boolean;
  accepts_submissions?: boolean;   // false : résultats importés (benchmarks JML v2.1), soumissions fermées
  ranking_metric?: string | null;  // 'wer' : classement sur le WER avec tons (benchmarks JML v2.1) ; sinon T-WER/WER_seg
  sample_size: number | null;
  sample_seed: number | null;
};

export type SubmissionStatus = "queued" | "running" | "done" | "failed" | "canceled";

export type Submission = {
  id: string;
  user_id: string;
  model_id: string;
  model_revision: string;
  model_params: number | null;
  benchmark_id: string;
  benchmark_version: number;
  status: SubmissionStatus;
  error_message: string | null;
  is_private_model: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
};

export type Result = {
  id: string;
  submission_id: string;
  model_id: string;
  model_revision: string;
  benchmark_id: string;
  benchmark_version: number;
  wer: number;
  cer: number;
  mer: number | null;
  wil: number | null;
  wer_notone: number | null; // = WER_seg (segmental, dé-tonalisé)
  cer_notone: number | null; // = CER_seg
  wer_ton: number | null;
  twer: number | null;
  rtf: number | null;
  rtfx: number | null;
  gpu_name: string | null;
  peak_vram_mb: number | null;
  eval_seconds: number | null;
  architecture: string | null;
  decoder_type: string | null;
  model_params: number | null;
  is_hidden: boolean;
  contamination_flag: boolean;
  created_at: string;
};

// Familles d'architectures affichées comme filtres sur le leaderboard.
// `match` liste les model_type Hugging Face correspondants.
export const ARCHITECTURE_FAMILIES = [
  { id: "whisper", label: "Whisper", match: ["whisper"] },
  { id: "wav2vec2", label: "wav2vec2", match: ["wav2vec2"] },
  { id: "w2v-bert", label: "wav2vec2-BERT", match: ["wav2vec2-bert"] },
] as const;

export function familyOf(architecture: string | null): string | null {
  if (!architecture) return null;
  const found = ARCHITECTURE_FAMILIES.find((f) =>
    (f.match as readonly string[]).includes(architecture)
  );
  return found?.id ?? null;
}

// Distinction majeure en ASR : CTC (non auto-régressif, rapide) vs
// encodeur-décodeur (auto-régressif, exploite le contexte linguistique).
export const DECODER_TYPES = [
  { id: "ctc", label: "CTC", hint: "Non auto-régressif — rapide" },
  {
    id: "encoder-decoder",
    label: "Encodeur-décodeur",
    hint: "Auto-régressif — contexte linguistique",
  },
  { id: "transducer", label: "Transducer", hint: "RNN-T / streaming" },
] as const;

export function formatParams(params: number | null): string {
  if (!params) return "—";
  if (params >= 1e9) return `${(params / 1e9).toFixed(1).replace(".", ",")} Md`;
  return `${Math.round(params / 1e6)} M`;
}
