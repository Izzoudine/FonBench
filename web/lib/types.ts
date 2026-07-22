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
  rtf: number | null;
  eval_seconds: number | null;
  is_hidden: boolean;
  contamination_flag: boolean;
  created_at: string;
};
