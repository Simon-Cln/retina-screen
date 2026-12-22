// Runs the model off the main thread, so the page stays responsive while it computes.
import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";

/** Without `input`, the request only loads the model, to warm it up. */
export type Request = { id: number; modelUrl: string; input?: Float32Array; size: number };
export type Reply =
  | { id: number; kind: "progress"; fraction: number | null }
  | { id: number; kind: "ready" }
  | { id: number; kind: "done"; logits: Float32Array; maps: Float32Array; mapShape: number[] }
  | { id: number; kind: "error"; message: string; missing: boolean };

ort.env.wasm.wasmPaths = { wasm: wasmUrl };
// Threads need cross-origin isolation headers, which static hosts do not send.
ort.env.wasm.numThreads = 1;

class ModelMissing extends Error {}

let session: Promise<ort.InferenceSession> | null = null;

// Progress is broadcast with id 0: a warm-up and an analysis may both be waiting on it.
async function download(url: string): Promise<Uint8Array> {
  const response = await fetch(url);
  // A static host answers a missing file with its HTML fallback page.
  if (!response.ok || response.headers.get("content-type")?.includes("text/html")) {
    throw new ModelMissing(`No model at ${url}`);
  }
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body!.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    // Some hosts compress the file and send no length: report progress without a figure.
    postMessage({ id: 0, kind: "progress", fraction: total ? received / total : null } satisfies Reply);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}

self.onmessage = async (event: MessageEvent<Request>) => {
  const { id, modelUrl, input, size } = event.data;
  try {
    session ??= download(modelUrl).then((bytes) =>
      ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }),
    );
    const model = await session;
    if (!input) {
      postMessage({ id, kind: "ready" } satisfies Reply);
      return;
    }
    const output = await model.run({ image: new ort.Tensor("float32", input, [1, 3, size, size]) });
    postMessage({
      id,
      kind: "done",
      logits: output.logits.data as Float32Array,
      maps: output.maps.data as Float32Array,
      mapShape: [...output.maps.dims],
    } satisfies Reply);
  } catch (error) {
    session = null;
    postMessage({ id, kind: "error", message: String(error), missing: error instanceof ModelMissing } satisfies Reply);
  }
};
