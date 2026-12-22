// In-browser analysis: the photograph never leaves the visitor's device.
import type { Finding, Prediction } from "../api";
import { prepare } from "./preprocess";
import type { Reply, Request } from "./worker";

type Meta = {
  image_size: number;
  cache_size: number;
  mean: number[];
  std: number[];
  outputs: { code: string; name: string }[];
  thresholds: number[];
  calibration: { scale: number; bias: number };
};

/** Thrown when the model files are not deployed alongside the site. */
export class ModelUnavailable extends Error {}

const MODEL_DIR = `${import.meta.env.BASE_URL}model/`;
const HEAT = [56, 120, 255];
const HEATMAPS_FOR_TOP = 3;

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

let meta: Promise<Meta> | null = null;
let worker: Worker | null = null;
let nextId = 0;

function loadMeta(): Promise<Meta> {
  meta ??= fetch(`${MODEL_DIR}meta.json`).then((response) => {
    if (!response.ok || response.headers.get("content-type")?.includes("text/html")) {
      meta = null;
      throw new ModelUnavailable("meta.json is missing");
    }
    return response.json();
  });
  return meta;
}

type Progress = (fraction: number | null) => void;

function run(input: Float32Array | undefined, size: number, onProgress?: Progress) {
  worker ??= new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  const id = ++nextId;
  const active = worker;
  return new Promise<Extract<Reply, { kind: "done" | "ready" }>>((resolve, reject) => {
    const listen = (event: MessageEvent<Reply>) => {
      const reply = event.data;
      if (reply.kind === "progress") return onProgress?.(reply.fraction);
      if (reply.id !== id) return;
      active.removeEventListener("message", listen);
      if (reply.kind === "done" || reply.kind === "ready") resolve(reply);
      else reject(reply.missing ? new ModelUnavailable(reply.message) : new Error(reply.message));
    };
    active.addEventListener("message", listen);
    const request: Request = { id, modelUrl: `${MODEL_DIR}model.onnx`, input, size };
    active.postMessage(request, input ? [input.buffer] : []);
  });
}

/** One class's score map as a transparent overlay: one colour, opacity = strength. */
function heatmap(maps: Float32Array, index: number, rows: number, cols: number, size: number): string {
  const cells = maps.subarray(index * rows * cols, (index + 1) * rows * cols);
  const peak = Math.max(1e-8, ...cells);
  const small = document.createElement("canvas");
  small.width = cols;
  small.height = rows;
  const pixels = small.getContext("2d")!.createImageData(cols, rows);
  cells.forEach((value, i) => {
    const strength = Math.max(0, value) / peak;
    pixels.data.set([...HEAT, Math.round(strength ** 1.5 * 200)], i * 4);
  });
  small.getContext("2d")!.putImageData(pixels, 0, 0);

  // Scaling up with smoothing turns the coarse grid into soft regions.
  const large = document.createElement("canvas");
  large.width = large.height = size;
  const context = large.getContext("2d")!;
  context.imageSmoothingQuality = "high";
  context.drawImage(small, 0, 0, size, size);
  return large.toDataURL("image/png");
}

/** Start downloading and compiling the model before it is needed. Never throws. */
export function warmUp(): void {
  loadMeta()
    .then((loaded) => run(undefined, loaded.image_size))
    .catch(() => {});
}

export async function predictInBrowser(file: Blob, onProgress?: Progress): Promise<Prediction> {
  const { image_size: size, cache_size: cacheSize, mean, std, outputs, thresholds, calibration } = await loadMeta();
  const prepared = await prepare(file, size, cacheSize, mean, std);
  const reply = await run(prepared.tensor, size, onProgress);
  if (reply.kind !== "done") throw new Error("The model returned no result.");
  const { logits, maps, mapShape } = reply;

  const risk = sigmoid(calibration.scale * logits[0] + calibration.bias);
  const findings: (Finding & { index: number })[] = outputs
    .slice(1)
    .map(({ code, name }, i) => {
      const score = sigmoid(logits[i + 1]);
      return { code, name, score, threshold: thresholds[i + 1], flagged: score >= thresholds[i + 1], index: i + 1 };
    })
    .sort((a, b) => b.score - a.score);

  const [, , rows, cols] = mapShape;
  const heatmaps: Record<string, string> = {};
  for (const index of [0, ...findings.slice(0, HEATMAPS_FOR_TOP).map((finding) => finding.index)]) {
    heatmaps[outputs[index].code] = heatmap(maps, index, rows, cols, cacheSize);
  }

  return {
    prediction: risk >= thresholds[0] ? "ANOMALY" : "NORMAL",
    risk,
    threshold: thresholds[0],
    findings: findings.map(({ index: _, ...finding }) => finding),
    image: prepared.image,
    heatmaps,
  };
}

export const metricsUrl = `${MODEL_DIR}metrics.json`;
