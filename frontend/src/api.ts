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

/** No analysis is possible: the server is down, or the model files are missing. */
export class ServerDownError extends Error {}

// "browser" (default): the model runs in the visitor's browser and the site is
// fully static. "api": requests go to the FastAPI server (used by the Docker image).
const USE_API = import.meta.env.VITE_INFERENCE === "api";
export const RUNS_IN_BROWSER = !USE_API;
const BASE = import.meta.env.VITE_API_URL ?? "";

async function unwrap<T>(response: Response): Promise<T> {
  if (response.status >= 502 && response.status <= 504) throw new ServerDownError("The analysis server is not running.");
  // A static host answers an unknown path with its HTML page.
  if (response.headers.get("content-type")?.includes("text/html")) throw new ServerDownError("Not found.");
  if (response.ok) return response.json();
  const body = await response.json().catch(() => null);
  throw new Error(body?.detail ?? `The server answered ${response.status}`);
}

/** `onProgress` reports the one-off model download when the model runs in the browser. */
export async function predict(
  file: Blob,
  name: string,
  onProgress?: (fraction: number | null) => void,
): Promise<Prediction> {
  if (!USE_API) {
    const { predictInBrowser, ModelUnavailable } = await import("./inference/browser");
    try {
      return await predictInBrowser(file, onProgress);
    } catch (error) {
      if (error instanceof ModelUnavailable) throw new ServerDownError(error.message);
      throw error;
    }
  }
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

/** Called as soon as an image is chosen, so the model is ready when Analyze is pressed. */
export function warmUp(): void {
  if (!USE_API) import("./inference/browser").then((module) => module.warmUp());
}

export async function fetchModelCard(): Promise<ModelCard> {
  const url = USE_API ? `${BASE}/api/model` : `${import.meta.env.BASE_URL}model/metrics.json`;
  return unwrap(await fetch(url));
}
