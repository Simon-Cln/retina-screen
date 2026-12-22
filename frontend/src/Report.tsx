import { useEffect, useState, type ReactNode } from "react";
import { fetchModelCard, type DiseaseMetric, type ModelCard, type Prediction } from "./api";
import { GLOSSARY } from "./glossary";
import { mockModelCard } from "./mock";

const RISK = "Disease_Risk";
const percent = (value: number, digits = 0) => `${(value * 100).toFixed(digits)}%`;

/** How much a finding's score can be trusted, from its results on the test split. */
function reliability(metric?: DiseaseMetric): string {
  if (!metric || metric.auroc === null) return "Not measured on the test images.";
  const basis = `AUROC ${metric.auroc.toFixed(3)} on ${metric.positives} test cases`;
  if (metric.positives < 10) return `${basis}: too few cases to judge.`;
  if (metric.auroc >= 0.95) return `${basis}: usually reliable for this finding.`;
  if (metric.auroc >= 0.85) return `${basis}: fairly reliable for this finding.`;
  return `${basis}: often wrong for this finding.`;
}

/**
 * A one-page report of a result. Unlike the result window, it puts the answer in
 * context: how often this kind of answer was wrong on the test images, what each
 * finding means, and how reliable the model is for it. Prints to a single page.
 */
export default function Report({ result, title, onClose }: { result: Prediction; title: string; onClose: () => void }) {
  const [card, setCard] = useState<ModelCard | null>(null);

  useEffect(() => {
    fetchModelCard().then(setCard, () => setCard(mockModelCard()));
  }, []);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    document.documentElement.classList.add("report-open");
    window.addEventListener("keydown", onKey);
    return () => {
      document.documentElement.classList.remove("report-open");
      window.removeEventListener("keydown", onKey);
    };
  }, [onClose]);

  const anomaly = result.prediction === "ANOMALY";
  const flagged = result.findings.filter((finding) => finding.flagged);
  const detailed = flagged.length ? flagged : result.findings.slice(0, 3);
  const metrics = new Map(card?.test.diseases.map((disease) => [disease.code, disease]));
  const demo = result.mock || card?.mock;
  const now = new Date();
  const date = now.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
  const time = now.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  const tone = anomaly ? "bg-signal" : "bg-calm";

  return (
    <div className="report fixed inset-0 z-50 overflow-y-auto bg-paper" role="dialog" aria-modal="true" aria-label="Screening report">
      <div className="no-print sticky top-0 z-10 border-b border-line bg-paper/90 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-[800px] items-center justify-between px-4">
          <button type="button" onClick={onClose} className="cursor-pointer text-sm text-mute hover:text-ink">
            ← Back to the result
          </button>
          <button
            type="button"
            onClick={() => window.print()}
            className="cursor-pointer rounded-full bg-ink px-4 py-2 text-sm font-medium text-paper hover:bg-ink/85"
          >
            Print or save as PDF
          </button>
        </div>
      </div>

      <article className="report-sheet mx-auto my-8 max-w-[800px] border border-ink/10 bg-card px-7 py-9 sm:px-12 sm:py-11">
        <header className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 border-b border-line pb-4">
          <p className="text-[17px] font-medium tracking-tight">Retina Screen · screening report</p>
          <p className="font-mono text-xs text-mute">
            {date}, {time}
          </p>
        </header>
        <dl className="mt-4 grid gap-x-8 gap-y-1 text-sm sm:grid-cols-3">
          <Fact label="Image" value={title} />
          <Fact label="Model" value={card ? `${card.arch.split(".")[0]}, ${card.image_size}px` : "…"} />
          <Fact label="Findings scored" value={String(result.findings.length)} />
        </dl>

        {demo && (
          <p className="mt-5 bg-signal/10 px-4 py-3 text-sm text-signal">
            <span className="font-medium">Demo report: the analysis server is not running.</span> Every figure on
            this page is a placeholder, not an analysis of this image.
          </p>
        )}

        {/* 1. Summary */}
        <section className="mt-8 grid gap-7 sm:grid-cols-[minmax(0,1fr)_auto]">
          <div>
            <p className="text-xs text-mute">Screening result</p>
            <h2 className="mt-1 text-[30px]">{anomaly ? "Signs of an abnormality" : "No abnormality detected"}</h2>
            <p className={`mt-4 font-mono text-4xl tracking-tight ${anomaly ? "text-signal" : "text-calm"}`}>
              {percent(result.risk)}
            </p>
            <p className="mt-1 text-sm text-mute">probability of any abnormality</p>
            <Gauge value={result.risk} threshold={result.threshold} tone={tone} className="mt-4 max-w-xs" />
            <p className="mt-2 text-xs text-faint">
              The tick is the decision threshold: eyes are flagged from {percent(result.threshold)}.
            </p>
          </div>
          <div className="flex gap-3">
            {["Photograph", "Where the model looked"].map((caption, index) => (
              <figure key={caption} className="w-32 sm:w-36">
                <Fundus image={result.image} heatmap={index === 1 ? result.heatmaps[RISK] : undefined} />
                <figcaption className="mt-1.5 text-xs text-mute">{caption}</figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* 2. Trust */}
        <Heading>How far to trust this answer</Heading>
        {card ? (
          <>
            <p className="mt-3 text-[15px] leading-relaxed">
              {anomaly ? (
                <>
                  On {card.test.images} test images the model had never seen, it flagged{" "}
                  <strong className="font-medium">{percent(1 - card.test.specificity, 1)} of healthy eyes by mistake</strong>.
                  A flag is a reason to get the eye examined, not a confirmation of disease.
                </>
              ) : (
                <>
                  On {card.test.images} test images the model had never seen, it{" "}
                  <strong className="font-medium">missed {percent(1 - card.test.sensitivity, 1)} of abnormal eyes</strong>.
                  A clear result does not rule out disease, especially if there are symptoms.
                </>
              )}
            </p>
            <dl className="mt-5 grid grid-cols-2 border-y border-line sm:grid-cols-4">
              {[
                ["Sensitivity", percent(card.test.sensitivity, 1), "abnormal eyes flagged"],
                ["Specificity", percent(card.test.specificity, 1), "healthy eyes cleared"],
                ["AUROC", card.test.risk_auroc.toFixed(3), `${card.test.risk_auroc_ci[0].toFixed(3)} to ${card.test.risk_auroc_ci[1].toFixed(3)}`],
                ["Test images", String(card.test.images), "never seen in training"],
              ].map(([label, value, note], index) => (
                <div key={label} className={`py-3.5 ${index ? "border-line pl-4 sm:border-l" : ""} ${index === 1 ? "border-l" : ""} ${index === 3 ? "border-l" : ""} ${index >= 2 ? "border-t sm:border-t-0" : ""}`}>
                  <dt className="text-xs text-mute">{label}</dt>
                  <dd className="mt-1 text-2xl font-medium tracking-[-0.04em]">{value}</dd>
                  <p className="text-xs text-faint">{note}</p>
                </div>
              ))}
            </dl>
          </>
        ) : (
          <p className="mt-3 text-sm text-mute">Loading the test results…</p>
        )}

        {/* 3. Findings in detail */}
        <Heading>{flagged.length ? "Findings that passed their threshold" : "Highest scores (none passed its threshold)"}</Heading>
        <ul className="divide-y divide-line">
          {detailed.map((finding) => (
            <li key={finding.code} className="flex gap-5 py-5">
              {result.heatmaps[finding.code] && (
                <div className="w-24 shrink-0">
                  <Fundus image={result.image} heatmap={result.heatmaps[finding.code]} />
                </div>
              )}
              <div className="min-w-0 flex-1">
                <div className="flex items-baseline justify-between gap-4">
                  <p className="font-medium">{finding.name}</p>
                  <p className="font-mono text-sm">{percent(finding.score)}</p>
                </div>
                <Gauge value={finding.score} threshold={finding.threshold} tone="bg-ink/70" className="mt-2" />
                <p className="mt-2.5 text-sm leading-relaxed text-mute">{GLOSSARY[finding.code]}</p>
                <p className="mt-1 text-xs text-faint">{reliability(metrics.get(finding.code))}</p>
              </div>
            </li>
          ))}
        </ul>

        {/* 4. Every score */}
        <Heading>Every score</Heading>
        <p className="mt-3 text-sm text-mute">
          All {result.findings.length} findings the model scores, highest first. A dot marks those that passed their own
          threshold, shown in the last column.
        </p>
        <div className="mt-3 grid gap-x-10 sm:grid-cols-2">
          {result.findings.map((finding) => (
            <div key={finding.code} className="flex items-center gap-3 border-b border-line py-1.5 text-sm">
              <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${finding.flagged ? "bg-signal" : "bg-ink/15"}`} />
              <span className={`min-w-0 flex-1 truncate ${finding.flagged ? "font-medium" : ""}`}>{finding.name}</span>
              <span className="w-9 text-right font-mono text-xs">{percent(finding.score)}</span>
              <span className="w-9 text-right font-mono text-xs text-faint">{percent(finding.threshold)}</span>
            </div>
          ))}
        </div>

        {/* 5. Method */}
        <Heading>How this analysis was made</Heading>
        <ol className="mt-3 grid gap-x-10 gap-y-3 text-sm leading-relaxed text-mute sm:grid-cols-2">
          {[
            ["Framing", "The black border around the retina is cropped and the image is squared and resized."],
            ["Scoring", "A vision model fine-tuned on 1,920 labelled fundus images scores every finding in one pass."],
            ["Calibration", "The overall probability is adjusted on held-out images so that it matches observed frequencies."],
            ["Explanation", "The blue areas mark the regions that pushed each score up the most (Grad-CAM)."],
          ].map(([step, text], index) => (
            <li key={step}>
              <span className="text-ink">
                {index + 1}. {step}.
              </span>{" "}
              {text}
            </li>
          ))}
        </ol>

        {/* 6. Vocabulary */}
        <Heading>Reading the figures</Heading>
        <dl className="mt-3 grid gap-x-10 gap-y-3 text-sm leading-relaxed text-mute sm:grid-cols-2">
          {[
            ["Probability", "How likely the model thinks the finding is present, from 0 to 100%."],
            ["Threshold", "The probability from which a finding is reported. Each finding has its own."],
            ["Sensitivity and specificity", "The share of abnormal eyes that get flagged, and of healthy eyes that get cleared."],
            ["AUROC", "How well the model ranks abnormal eyes above healthy ones: 0.5 is chance, 1 is perfect."],
          ].map(([term, text]) => (
            <div key={term}>
              <dt className="inline text-ink">{term}. </dt>
              <dd className="inline">{text}</dd>
            </div>
          ))}
        </dl>

        {/* 7. Limits */}
        <Heading>What this report cannot tell you</Heading>
        <ul className="mt-3 list-disc space-y-1.5 pl-5 text-sm leading-relaxed text-mute">
          <li>It reads one photograph. It knows nothing about symptoms, history or the other eye.</li>
          <li>It learned from 1,920 images of a single dataset; other cameras or populations may behave differently.</li>
          <li>A blurred, dark or off-centre photograph can produce a confident but meaningless answer.</li>
          <li>Conditions that are rare in the dataset are grouped together or not covered at all.</li>
        </ul>

        <footer className="mt-9 border-t border-line pt-4 text-xs leading-relaxed text-mute">
          Personal project, not a medical device and not a diagnosis. Show this page to an eye-care professional
          rather than acting on it. Data: RFMiD, Pachade et al. 2021.
        </footer>
      </article>
    </div>
  );
}

function Heading({ children }: { children: ReactNode }) {
  return <h3 className="mt-10 border-b border-line pb-2 text-[17px] font-medium tracking-tight">{children}</h3>;
}

function Fact({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex gap-2">
      <dt className="shrink-0 text-mute">{label}</dt>
      <dd className="min-w-0 truncate">{value}</dd>
    </div>
  );
}

function Fundus({ image, heatmap }: { image: string; heatmap?: string }) {
  return (
    <div className="relative overflow-hidden rounded-lg bg-black">
      <img src={image} alt="" className="block aspect-square w-full" />
      {heatmap && <img src={heatmap} alt="" className="absolute inset-0 h-full w-full" />}
    </div>
  );
}

/** A 0-to-1 bar with a tick at the threshold. */
function Gauge({ value, threshold, tone, className = "" }: { value: number; threshold: number; tone: string; className?: string }) {
  return (
    <div className={`relative h-1.5 rounded-full bg-ink/[0.08] ${className}`} aria-hidden>
      <div className={`h-full rounded-full ${tone}`} style={{ width: percent(value, 1) }} />
      <div className="absolute -top-1 h-3.5 w-px bg-ink" style={{ left: percent(threshold, 1) }} />
    </div>
  );
}
