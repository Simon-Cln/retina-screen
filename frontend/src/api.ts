export type Finding = { code: string; name: string; score: number; threshold: number; flagged: boolean };

export type Prediction = {
  prediction: "NORMAL" | "ANOMALY";
  risk: number;
  threshold: number;
  findings: Finding[];
  image: string;
  heatmaps: Record<string, string>;
  /** Set on placeholder results produced when the server is unreachable. */
  mock?: true;
};

export type DiseaseMetric = {
  code: string;
  name: string;
  positives: number;
  auroc: number | null;
  ap: number | null;
};

export type Mistake = { kind: string; risk: number; said: string; truth: string; image: string };

/** ROC curve of the risk output; thresholds are probabilities in decreasing order. */
export type Roc = { fpr: number[]; tpr: number[]; thresholds: number[] };

export type SplitMetrics = {
  images: number;
  score: number;
  risk_auroc: number;
  risk_auroc_ci: [number, number];
  risk_auprc: number;
  disease_auroc: number;
  disease_map: number;
  sensitivity: number;
  specificity: number;
  risk_threshold: number;
  diseases: DiseaseMetric[];
  roc?: Roc;
  mistakes?: Mistake[];
};

export type ModelCard = {
  arch: string;
  image_size: number;
  test: SplitMetrics;
  /** Set on placeholder metrics produced when the server is unreachable. */
  mock?: true;
};

/** The server is down, or up without a trained model. */
export class ServerDownError extends Error {}

const BASE = import.meta.env.VITE_API_URL ?? "";

async function unwrap<T>(response: Response): Promise<T> {
  if (response.ok) return response.json();
  if (response.status >= 502 && response.status <= 504) throw new ServerDownError("The analysis server is not running.");
  const body = await response.json().catch(() => null);
  throw new Error(body?.detail ?? `The server answered ${response.status}`);
}

export async function predict(file: Blob, name: string): Promise<Prediction> {
  const form = new FormData();
  form.append("file", file, name);
  let response: Response;
  try {
    response = await fetch(`${BASE}/api/predict`, { method: "POST", body: form });
  } catch {
    throw new ServerDownError("Could not reach the analysis server.");
  }
  return unwrap(response);
}

export async function fetchModelCard(): Promise<ModelCard> {
  return unwrap(await fetch(`${BASE}/api/model`));
}
