// Placeholder results shown when the analysis server cannot be reached, so the
// interface can still be explored. They are flagged `mock` and labelled as such
// in the UI: none of these numbers come from the model.
import type { Finding, ModelCard, Prediction } from "./api";

const NAMES: Record<string, string> = {
  DR: "Diabetic retinopathy",
  ARMD: "Age-related macular degeneration",
  BRVO: "Branch retinal vein occlusion",
  MYA: "Myopia",
  ODC: "Optic disc cupping",
  DN: "Drusen",
  MH: "Media haze",
  TSLN: "Tessellation",
  EDN: "Exudation",
  ODP: "Optic disc pallor",
};

type Preset = { risk: number; scores: Record<string, number>; focus: [number, number] };

const BY_SAMPLE: Record<string, Preset> = {
  "Diabetic retinopathy": { risk: 0.97, scores: { DR: 0.91, EDN: 0.34, MH: 0.12 }, focus: [58, 52] },
  Normal: { risk: 0.06, scores: { TSLN: 0.08, MH: 0.05, DN: 0.03 }, focus: [50, 50] },
  "Macular degeneration": { risk: 0.94, scores: { ARMD: 0.83, DN: 0.41, DR: 0.09 }, focus: [52, 50] },
  "Vein occlusion": { risk: 0.98, scores: { BRVO: 0.88, DR: 0.27, MH: 0.1 }, focus: [48, 68] },
  Myopia: { risk: 0.92, scores: { MYA: 0.86, TSLN: 0.62, ODC: 0.15 }, focus: [62, 48] },
  "Optic disc cupping": { risk: 0.81, scores: { ODC: 0.77, ODP: 0.21, MYA: 0.09 }, focus: [36, 50] },
};

const FALLBACK: Preset = { risk: 0.5, scores: { DR: 0.2, MH: 0.15, TSLN: 0.1 }, focus: [50, 50] };
const THRESHOLD = 0.62;

function heatmap([x, y]: [number, number]): string {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 320;
  const context = canvas.getContext("2d")!;
  const cx = (x / 100) * 320;
  const cy = (y / 100) * 320;
  const gradient = context.createRadialGradient(cx, cy, 0, cx, cy, 150);
  gradient.addColorStop(0, "rgb(56 120 255 / 0.8)");
  gradient.addColorStop(0.45, "rgb(56 120 255 / 0.35)");
  gradient.addColorStop(1, "rgb(56 120 255 / 0)");
  context.fillStyle = gradient;
  context.fillRect(0, 0, 320, 320);
  return canvas.toDataURL("image/png");
}

export function mockPrediction(imageUrl: string, sample?: string): Prediction {
  const preset = (sample && BY_SAMPLE[sample]) || FALLBACK;
  const findings: Finding[] = Object.entries(NAMES)
    .map(([code, name], index) => {
      const score = preset.scores[code] ?? 0.01 + (index % 4) * 0.01;
      return { code, name, score, threshold: 0.5, flagged: score >= 0.5 };
    })
    .sort((a, b) => b.score - a.score);

  const [x, y] = preset.focus;
  const offsets = [[0, 0], [8, -6], [-10, 8], [6, 12]];
  const heatmaps: Record<string, string> = {};
  ["Disease_Risk", ...findings.slice(0, 3).map((finding) => finding.code)].forEach((code, index) => {
    heatmaps[code] = heatmap([x + offsets[index][0], y + offsets[index][1]]);
  });

  return {
    mock: true,
    prediction: preset.risk >= THRESHOLD ? "ANOMALY" : "NORMAL",
    risk: preset.risk,
    threshold: THRESHOLD,
    findings,
    image: imageUrl,
    heatmaps,
  };
}

const MOCK_DISEASES: [string, string, number, number, number][] = [
  ["DR", "Diabetic retinopathy", 124, 0.972, 0.931],
  ["MH", "Media haze", 104, 0.958, 0.861],
  ["ODC", "Optic disc cupping", 91, 0.921, 0.742],
  ["TSLN", "Tessellation", 65, 0.947, 0.703],
  ["DN", "Drusen", 46, 0.902, 0.512],
  ["MYA", "Myopia", 32, 0.991, 0.884],
  ["ARMD", "Age-related macular degeneration", 29, 0.963, 0.712],
  ["BRVO", "Branch retinal vein occlusion", 23, 0.978, 0.801],
  ["ODP", "Optic disc pallor", 26, 0.934, 0.553],
  ["OTHER", "Other rare finding", 41, 0.842, 0.384],
];

// A smooth made-up curve: sensitivity = (false-positive rate) ^ 0.06.
function mockRoc() {
  const steps = Array.from({ length: 81 }, (_, i) => i / 80);
  const fpr = steps.map((t) => Math.pow(t, 3));
  return { fpr, tpr: fpr.map((x) => Math.pow(x, 0.06)), thresholds: steps.map((t) => 1 - t) };
}

const SAMPLES = `${import.meta.env.BASE_URL}samples/`;

const MOCK_MISTAKES = [
  { kind: "Missed", risk: 0.41, said: "No abnormality", truth: "Optic disc cupping", image: SAMPLES + "odc.jpg" },
  { kind: "False alarm", risk: 0.71, said: "Abnormal, most likely tessellation", truth: "Normal", image: SAMPLES + "normal.jpg" },
  { kind: "Wrong finding", risk: 0.93, said: "Diabetic retinopathy", truth: "Age-related macular degeneration", image: SAMPLES + "armd.jpg" },
];

/** Placeholder metrics for the model section when the server is unreachable. */
export function mockModelCard(): ModelCard {
  return {
    mock: true,
    arch: "convnext_tiny.in12k_ft_in1k_384",
    image_size: 320,
    test: {
      images: 640,
      score: 0.861,
      risk_auroc: 0.962,
      risk_auroc_ci: [0.945, 0.977],
      risk_auprc: 0.989,
      disease_auroc: 0.941,
      disease_map: 0.708,
      sensitivity: 0.84,
      specificity: 0.945,
      risk_threshold: THRESHOLD,
      roc: mockRoc(),
      mistakes: MOCK_MISTAKES,
      diseases: MOCK_DISEASES.map(([code, name, positives, auroc, ap]) => ({ code, name, positives, auroc, ap })),
    },
  };
}
