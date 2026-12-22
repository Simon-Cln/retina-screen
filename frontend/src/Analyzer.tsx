import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { predict, RUNS_IN_BROWSER, ServerDownError, warmUp, type Prediction } from "./api";
import Backdrop from "./Backdrop";
import { mockPrediction } from "./mock";
import Report from "./Report";

// Six images from the RFMiD test split, never seen during training.
const SAMPLES = [
  { file: "dr.jpg", label: "Diabetic retinopathy" },
  { file: "normal.jpg", label: "Normal" },
  { file: "armd.jpg", label: "Macular degeneration" },
  { file: "brvo.jpg", label: "Vein occlusion" },
  { file: "myopia.jpg", label: "Myopia" },
  { file: "odc.jpg", label: "Optic disc cupping" },
];

const RISK = "Disease_Risk";
const SHOWN_FINDINGS = 6;

// What sits in the bar, waiting to be analyzed. `sample` is set for test images.
type Selection = { blob: Blob; name: string; url: string; sample?: string };

type Status =
  | { kind: "idle" }
  | { kind: "loading"; download?: number | null }
  | { kind: "done"; result: Prediction }
  | { kind: "error"; message: string };

// One full turn of the ring around the thumbnail, so the animation always reads.
const MIN_ANALYSIS_MS = 1200;

const percent = (value: number) => `${Math.round(value * 100)}%`;

export default function Analyzer() {
  const [selection, setSelection] = useState<Selection | null>(null);
  const [status, setStatus] = useState<Status>({ kind: "idle" });
  const [dragging, setDragging] = useState(false);
  const [reportOpen, setReportOpen] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const analyzeButton = useRef<HTMLButtonElement>(null);
  const resultWindow = useRef<HTMLDivElement>(null);
  const url = selection?.url;

  useEffect(() => {
    if (url) return () => URL.revokeObjectURL(url);
  }, [url]);

  const load = (blob: Blob, name: string, sample?: string) => {
    if (!blob.type.startsWith("image/")) {
      setStatus({ kind: "error", message: "That file is not an image." });
      return;
    }
    setSelection({ blob, name, sample, url: URL.createObjectURL(blob) });
    warmUp();
    setStatus({ kind: "idle" });
    analyzeButton.current?.focus();
  };

  const loadSample = async (sample: (typeof SAMPLES)[number]) => {
    const response = await fetch(`${import.meta.env.BASE_URL}samples/${sample.file}`);
    load(await response.blob(), sample.file, sample.label);
  };

  const clear = () => {
    setSelection(null);
    setStatus({ kind: "idle" });
  };

  const analyze = async () => {
    if (!selection) {
      input.current?.click();
      return;
    }
    setStatus({ kind: "loading" });
    const started = performance.now();
    let result: Prediction;
    try {
      result = await predict(selection.blob, selection.name, (download) => setStatus({ kind: "loading", download }));
    } catch (error) {
      if (!(error instanceof ServerDownError)) {
        setStatus({ kind: "error", message: (error as Error).message });
        return;
      }
      // No model to run: show a clearly labelled placeholder instead of a dead end.
      result = mockPrediction(selection.url, selection.sample);
    }
    const remaining = MIN_ANALYSIS_MS - (performance.now() - started);
    if (remaining > 0) await new Promise((resolve) => setTimeout(resolve, remaining));
    setStatus({ kind: "done", result });
  };

  useEffect(() => {
    if (status.kind === "done") resultWindow.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [status.kind]);

  const loading = status.kind === "loading";

  return (
    <div
      className="relative"
      onDragOver={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDragging(false);
        const file = event.dataTransfer.files[0];
        if (file) load(file, file.name);
      }}
    >
      <Backdrop palette="sky" />
      <div
        className={`relative mx-auto max-w-[900px] px-4 sm:px-8 ${
          status.kind === "done" ? "py-12 sm:py-16" : "py-20 sm:py-28"
        }`}
      >
        <div className="mx-auto max-w-[660px]">
          <div
            className={`group/bar flex items-center gap-3 rounded-full border bg-card p-2 transition-colors ${
              dragging ? "border-ink" : "border-ink/10"
            }`}
          >
            {selection ? (
              <span className="relative h-11 w-11 shrink-0">
                <img src={selection.url} alt="" className="h-full w-full rounded-full bg-black object-cover" />
                {loading && (
                  <svg aria-hidden viewBox="0 0 52 52" fill="none" className="absolute -inset-1 -rotate-90 stroke-ink">
                    <circle
                      cx="26"
                      cy="26"
                      r="25"
                      pathLength="100"
                      strokeWidth="1.5"
                      strokeLinecap="round"
                      strokeDasharray="100"
                      className="animate-[trace_1.2s_ease-in-out_infinite]"
                    />
                  </svg>
                )}
              </span>
            ) : (
              <button
                type="button"
                onClick={() => input.current?.click()}
                aria-label="Choose a file"
                className="h-11 w-11 shrink-0 cursor-pointer rounded-full"
              >
                {/* On hover or drag-over, an ink ring draws itself around the
                    faint one and the plus makes a quarter turn with a slight overshoot. */}
                <svg viewBox="0 0 44 44" fill="none" strokeWidth="1" className="h-full w-full stroke-ink" aria-hidden>
                  <circle cx="22" cy="22" r="21.5" className="stroke-ink/20" />
                  <circle
                    cx="22"
                    cy="22"
                    r="21.5"
                    transform="rotate(-90 22 22)"
                    strokeDasharray="136"
                    className={`transition-[stroke-dashoffset] duration-500 ease-out group-hover/bar:[stroke-dashoffset:0] ${
                      dragging ? "[stroke-dashoffset:0]" : "[stroke-dashoffset:136]"
                    }`}
                  />
                  <path
                    d="M22 15v14M15 22h14"
                    strokeLinecap="round"
                    className={`origin-center transition-transform duration-500 ease-[cubic-bezier(0.34,1.56,0.64,1)] [transform-box:fill-box] group-hover/bar:rotate-90 ${
                      dragging ? "rotate-90" : ""
                    }`}
                  />
                </svg>
              </button>
            )}

            {selection ? (
              <p className="min-w-0 flex-1 truncate text-[15px]">
                {selection.sample ?? selection.name}
                {selection.sample && <span className="text-mute"> · test image</span>}
              </p>
            ) : (
              <button
                type="button"
                onClick={() => input.current?.click()}
                className="min-w-0 flex-1 cursor-pointer truncate text-left text-[15px] text-mute"
              >
                {dragging ? (
                  "Release to load the image"
                ) : (
                  <>
                    <span className="sm:hidden">Choose a photograph</span>
                    <span className="hidden sm:inline">
                      Drop a fundus photograph, or{" "}
                      <span className="text-ink underline decoration-ink/30 underline-offset-4">choose a file</span>
                    </span>
                  </>
                )}
              </button>
            )}

            {selection && !loading && (
              <button
                type="button"
                onClick={clear}
                aria-label="Remove the image"
                className="grid h-8 w-8 shrink-0 cursor-pointer place-items-center rounded-full text-lg leading-none text-mute hover:bg-ink/[0.05] hover:text-ink"
              >
                ×
              </button>
            )}
            <button
              ref={analyzeButton}
              type="button"
              onClick={analyze}
              disabled={loading}
              className="shrink-0 cursor-pointer rounded-full bg-ink px-5 py-2.5 text-sm font-medium text-paper hover:bg-ink/85 disabled:cursor-default disabled:bg-ink/60"
            >
              {status.kind !== "loading"
                ? "Analyze"
                : status.download === null
                  ? "Loading model…"
                  : status.download !== undefined && status.download < 1
                    ? `Loading model ${Math.round(status.download * 100)}%`
                    : "Analyzing…"}
            </button>
          </div>
          <input
            ref={input}
            type="file"
            accept="image/png,image/jpeg"
            className="sr-only"
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) load(file, file.name);
              event.target.value = "";
            }}
          />

          <div className="mt-4 flex flex-wrap justify-center gap-2">
            {SAMPLES.map((sample) => {
              const active = selection?.sample === sample.label;
              return (
                <button
                  key={sample.file}
                  type="button"
                  disabled={loading}
                  onClick={() => (active ? clear() : loadSample(sample))}
                  aria-pressed={active}
                  className={`flex cursor-pointer items-center gap-2 rounded-full border py-1 pl-1 pr-3 text-sm transition-colors disabled:cursor-default ${
                    active ? "border-ink bg-card" : "border-ink/10 bg-card/75 hover:bg-card"
                  }`}
                >
                  <img src={`${import.meta.env.BASE_URL}samples/${sample.file}`} alt="" className="h-5 w-5 rounded-full bg-black object-cover" />
                  {sample.label}
                </button>
              );
            })}
          </div>

          {RUNS_IN_BROWSER && (
            <p className="mt-4 text-center text-xs text-ink/60">
              Runs in your browser: the photograph never leaves your device.
            </p>
          )}

          {status.kind === "error" && (
            <p role="alert" className="mx-auto mt-4 w-fit rounded-full bg-card px-4 py-1.5 text-sm text-signal">
              {status.message}
            </p>
          )}
        </div>

        {status.kind === "done" && selection && (
          <div
            ref={resultWindow}
            className="mt-10 animate-[rise_0.6s_cubic-bezier(0.2,0.7,0.2,1)_both] scroll-mt-[76px] overflow-hidden rounded-xl border border-ink/10 bg-card"
          >
            {status.result.mock && (
              <p role="status" className="border-b border-line bg-signal/10 px-5 py-3 text-sm text-signal sm:px-6">
                <span className="font-medium">Demo result: the model is not available.</span> The values below
                are placeholders, not an analysis of this image.
              </p>
            )}
            <div className="flex items-center justify-between gap-4 border-b border-line py-2.5 pl-5 pr-3 sm:pl-6">
              <p className="min-w-0 truncate text-sm">
                <span className="text-mute">{selection.sample ? "Test image · " : "Your image · "}</span>
                {selection.sample ?? selection.name}
              </p>
              <button
                type="button"
                onClick={() => setReportOpen(true)}
                className="shrink-0 cursor-pointer rounded-full border border-ink/10 px-3.5 py-1.5 text-sm hover:border-ink/30"
              >
                Open the report
              </button>
            </div>
            <Result result={status.result} reference={selection.sample} onReset={clear} />
          </div>
        )}
      </div>
      {/* Outside #root, so that printing can hide the site and keep the report. */}
      {reportOpen &&
        status.kind === "done" &&
        selection &&
        createPortal(
          <Report
            result={status.result}
            title={selection.sample ? `${selection.sample} (test image)` : selection.name}
            onClose={() => setReportOpen(false)}
          />,
          document.body,
        )}
    </div>
  );
}

function Result({
  result,
  reference,
  onReset,
}: {
  result: Prediction;
  reference?: string;
  onReset: () => void;
}) {
  // Which heatmap is shown, and how far the divider has been dragged across.
  const [overlay, setOverlay] = useState(RISK);
  const [split, setSplit] = useState(50);
  const anomaly = result.prediction === "ANOMALY";
  const findings = result.findings.slice(0, SHOWN_FINDINGS);
  const overlayName =
    overlay === RISK ? "any abnormality" : result.findings.find((f) => f.code === overlay)?.name.toLowerCase();

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] md:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
      <div className="border-b border-line p-5 sm:p-6 md:border-b-0 md:border-r">
        <div className="relative overflow-hidden rounded-xl bg-black">
          <img src={result.image} alt="Analyzed fundus" className="block aspect-square w-full" />
          {/* Left of the divider: the photograph. Right of it: the heatmap on top. */}
          {result.heatmaps[overlay] && (
            <img
              src={result.heatmaps[overlay]}
              alt=""
              className="absolute inset-0 h-full w-full"
              style={{ clipPath: `inset(0 0 0 ${split}%)` }}
            />
          )}
          <div className="pointer-events-none absolute inset-y-0 w-px bg-white" style={{ left: `${split}%` }}>
            <span className="absolute left-1/2 top-1/2 grid h-8 w-8 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full bg-white text-xs text-black">
              ↔
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={100}
            value={split}
            onChange={(event) => setSplit(Number(event.target.value))}
            aria-label="Drag to compare the photograph and the heatmap"
            className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
          />
        </div>
        <div className="mt-3 flex justify-between gap-4 text-xs text-mute">
          <span>Photograph</span>
          <span className="text-right">Blue: regions that drove “{overlayName}”</span>
        </div>
      </div>

      <div className="flex flex-col p-5 sm:p-6">
        <p className="text-xs text-mute">Screening result</p>
        <h3 className="mt-1 text-[28px] font-medium leading-tight tracking-[-0.03em]">
          {anomaly ? "Signs of an abnormality" : "No abnormality detected"}
        </h3>

        <div className="mt-5 flex items-end justify-between">
          <button
            type="button"
            onClick={() => setOverlay(RISK)}
            className="cursor-pointer text-left text-sm text-mute hover:text-ink"
          >
            Probability of any abnormality
          </button>
          <span className={`font-mono text-3xl tracking-tight ${anomaly ? "text-signal" : "text-calm"}`}>
            {percent(result.risk)}
          </span>
        </div>
        <div className="relative mt-2 h-1.5 rounded-full bg-ink/[0.07]">
          <div
            className={`h-full rounded-full animate-[grow_0.9s_cubic-bezier(0.2,0.7,0.2,1)_both] ${anomaly ? "bg-signal" : "bg-calm"}`}
            style={{ width: percent(result.risk) }}
          />
          <div
            className="absolute -top-1 h-3.5 w-px bg-ink"
            style={{ left: percent(result.threshold) }}
            title={`Decision threshold: ${percent(result.threshold)}`}
          />
        </div>
        <p className="mt-1.5 text-[11px] text-faint">
          The tick marks the decision threshold ({percent(result.threshold)}).
        </p>

        <p className="mt-6 text-xs text-mute">Most likely findings</p>
        <ul className="mt-2 divide-y divide-line border-y border-line">
          {findings.map((finding) => {
            const hasMap = finding.code in result.heatmaps;
            const active = overlay === finding.code;
            return (
              <li key={finding.code}>
                <button
                  type="button"
                  disabled={!hasMap}
                  onClick={() => setOverlay(finding.code)}
                  className={`flex w-full items-center gap-3 py-2.5 text-left text-sm ${
                    hasMap ? "cursor-pointer hover:bg-ink/[0.025]" : "cursor-default"
                  } ${active ? "bg-ink/[0.035]" : ""}`}
                >
                  <span
                    className={`ml-1 h-1.5 w-1.5 shrink-0 rounded-full ${finding.flagged ? "bg-signal" : "bg-ink/15"}`}
                  />
                  <span className={`min-w-0 flex-1 truncate ${finding.flagged ? "font-medium" : "text-mute"}`}>
                    {finding.name}
                  </span>
                  <span className="h-1 w-16 shrink-0 rounded-full bg-ink/[0.07]">
                    <span
                      className="block h-full rounded-full bg-ink/70 animate-[grow_0.9s_cubic-bezier(0.2,0.7,0.2,1)_both]"
                      style={{ width: percent(finding.score) }}
                    />
                  </span>
                  <span className="w-10 shrink-0 pr-1 text-right font-mono text-xs">{percent(finding.score)}</span>
                </button>
              </li>
            );
          })}
        </ul>
        <p className="mt-2 text-[11px] text-faint">
          An orange dot means the score passed that finding’s threshold. Select one of the first three to see its heatmap.
        </p>

        {reference && (
          <p className="mt-4 text-xs text-mute">
            Label given by the dataset’s ophthalmologists: <span className="text-ink">{reference}</span>
          </p>
        )}

        <div className="mt-auto flex items-center justify-between gap-4 pt-6">
          <p className="text-[11px] leading-snug text-faint">Not a diagnosis. See an eye-care professional.</p>
          <button
            type="button"
            onClick={onReset}
            className="shrink-0 cursor-pointer rounded-full bg-ink px-4 py-2 text-sm font-medium text-paper hover:bg-ink/85"
          >
            Analyze another
          </button>
        </div>
      </div>
    </div>
  );
}
