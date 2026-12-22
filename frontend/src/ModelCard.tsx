import { useEffect, useState } from "react";
import { fetchModelCard, type Mistake, type ModelCard as Card, type Roc } from "./api";
import { mockModelCard } from "./mock";

const fixed = (value: number | null, digits = 3) => (value === null ? "–" : value.toFixed(digits));
const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

export default function ModelCard() {
  const [card, setCard] = useState<Card | null>(null);

  useEffect(() => {
    // No server: show clearly labelled placeholder metrics instead of an empty section.
    fetchModelCard().then(setCard, () => setCard(mockModelCard()));
  }, []);

  if (!card) return <p className="px-6 py-10 text-sm text-mute sm:px-8">Loading metrics…</p>;

  const test = card.test;
  // Every meter runs from 0 to 1, so lengths compare honestly across tiles and rows.
  const tiles = [
    {
      value: fixed(test.risk_auroc),
      meter: test.risk_auroc,
      interval: test.risk_auroc_ci,
      label: "AUROC, any abnormality",
      note: `95% interval ${fixed(test.risk_auroc_ci[0])} to ${fixed(test.risk_auroc_ci[1])}, marked on the bar`,
    },
    { value: percent(test.sensitivity), meter: test.sensitivity, label: "Sensitivity", note: "Abnormal eyes correctly flagged" },
    { value: percent(test.specificity), meter: test.specificity, label: "Specificity", note: "Healthy eyes correctly cleared" },
    { value: fixed(test.score), meter: test.score, label: "RIADD challenge score", note: "Risk and per-disease metrics combined" },
  ];
  const diseases = [...test.diseases].sort((a, b) => b.positives - a.positives);
  const facts = [
    ["Model", card.arch.split(".")[0].replace("_", " ")],
    ["Input", `${card.image_size} × ${card.image_size} px`],
    ["Test images", String(test.images)],
    ["Findings scored", String(test.diseases.length)],
  ];

  return (
    <>
      {card.mock && (
        <p role="status" className="border-b border-line bg-signal/10 px-6 py-3 text-sm text-signal sm:px-8">
          <span className="font-medium">Demo metrics: the analysis server is not running.</span> The figures below
          are placeholders, not measurements of the model.
        </p>
      )}
      <dl className="grid grid-cols-2 border-b border-line lg:grid-cols-4">
        {tiles.map((tile, index) => (
          <div
            key={tile.label}
            className={`flex flex-col px-6 pb-7 pt-6 sm:px-8 ${index % 2 ? "border-l border-line" : ""} ${
              index >= 2 ? "border-t border-line lg:border-t-0" : ""
            } ${index === 2 ? "lg:border-l" : ""}`}
          >
            <dt className="text-sm text-mute">{tile.label}</dt>
            <dd className="mt-5 text-[clamp(2.2rem,4vw,3rem)] font-medium leading-none tracking-[-0.045em]">
              {tile.value}
            </dd>
            <div className="relative mt-5 h-[3px] rounded-full bg-ink/[0.08]" aria-hidden>
              <div className="h-full rounded-full bg-ink/30" style={{ width: `${tile.meter * 100}%` }} />
              {tile.interval && (
                <div
                  className="absolute inset-y-0 rounded-full bg-ink"
                  style={{
                    left: `${tile.interval[0] * 100}%`,
                    width: `${(tile.interval[1] - tile.interval[0]) * 100}%`,
                  }}
                />
              )}
            </div>
            <p className="mt-3 text-xs leading-relaxed text-mute">{tile.note}</p>
          </div>
        ))}
      </dl>

      {test.roc && <ThresholdExplorer roc={test.roc} chosen={test.risk_threshold} />}

      <div className="grid lg:grid-cols-[minmax(0,1fr)_minmax(0,2fr)]">
        <div className="border-b border-line px-6 py-8 sm:px-8 lg:border-b-0 lg:border-r">
          <dl className="border-t border-line text-sm">
            {facts.map(([key, value]) => (
              <div key={key} className="flex items-baseline justify-between gap-4 border-b border-line py-2.5">
                <dt className="text-mute">{key}</dt>
                <dd className="text-right">{value}</dd>
              </div>
            ))}
          </dl>
          <p className="mt-6 text-sm leading-relaxed text-mute">
            Measured on RFMiD test images the model never saw. Thresholds and calibration were set on the
            separate validation split.
          </p>
          <p className="mt-3 text-sm leading-relaxed text-mute">
            Rare findings have few test cases, so their scores are rough estimates. Images from other cameras
            or populations may behave differently.
          </p>
        </div>

        <div className="overflow-x-auto px-6 py-8 sm:px-8">
          <table className="w-full min-w-[520px] text-sm">
            <caption className="sr-only">Per-finding metrics on the test split</caption>
            <thead>
              <tr className="text-left text-xs text-mute">
                <th className="pb-3 font-normal">Finding</th>
                <th className="pb-3 pr-6 text-right font-normal">Test cases</th>
                <th className="w-[26%] pb-3 font-normal">AUROC</th>
                <th className="w-[26%] pb-3 font-normal">Average precision</th>
              </tr>
            </thead>
            <tbody>
              {diseases.map((disease) => (
                <tr key={disease.code} className="border-t border-line transition-colors hover:bg-ink/[0.025]">
                  <td className="py-2.5 pr-4">{disease.name}</td>
                  <td className="py-2.5 pr-6 text-right font-mono text-xs text-mute">{disease.positives}</td>
                  <Meter value={disease.auroc} />
                  <Meter value={disease.ap} />
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {test.mistakes && test.mistakes.length > 0 && <Mistakes items={test.mistakes} />}
    </>
  );
}

const CHART_W = 300;
const CHART_H = 220;

/** Move the decision threshold and watch the trade-off on the ROC curve. */
function ThresholdExplorer({ roc, chosen }: { roc: Roc; chosen: number }) {
  const [threshold, setThreshold] = useState(Math.round(chosen * 100));
  // Thresholds decrease along the curve: take the last point still at or above the slider.
  let index = 0;
  while (index < roc.thresholds.length - 1 && roc.thresholds[index + 1] >= threshold / 100) index += 1;
  const fpr = roc.fpr[index];
  const sensitivity = roc.tpr[index];
  const x = fpr * CHART_W;
  const y = CHART_H - sensitivity * CHART_H;
  const points = roc.fpr.map((value, i) => `${(value * CHART_W).toFixed(1)},${(CHART_H - roc.tpr[i] * CHART_H).toFixed(1)}`);

  return (
    <div className="grid border-b border-line lg:grid-cols-2">
      <div className="border-b border-line px-6 py-8 sm:px-8 lg:border-b-0 lg:border-r">
        <svg
          viewBox={`-34 -8 ${CHART_W + 44} ${CHART_H + 40}`}
          className="mx-auto w-full max-w-[440px]"
          role="img"
          aria-label={`ROC curve. At a ${threshold}% threshold: sensitivity ${percent(sensitivity)}, specificity ${percent(1 - fpr)}.`}
        >
          <rect width={CHART_W} height={CHART_H} fill="none" className="stroke-line" />
          <line x1="0" y1={CHART_H} x2={CHART_W} y2="0" className="stroke-line" strokeDasharray="3 4" />
          <polyline points={points.join(" ")} fill="none" className="stroke-ink" strokeWidth="2" strokeLinejoin="round" />
          <line x1={x} y1={CHART_H} x2={x} y2={y} className="stroke-ink/30" />
          <line x1="0" y1={y} x2={x} y2={y} className="stroke-ink/30" />
          <circle cx={x} cy={y} r="6" className="fill-ink stroke-paper" strokeWidth="2" />
          <text x={CHART_W / 2} y={CHART_H + 26} textAnchor="middle" className="fill-mute text-[11px]">
            Healthy eyes flagged by mistake →
          </text>
          <text transform={`translate(-18 ${CHART_H / 2}) rotate(-90)`} textAnchor="middle" className="fill-mute text-[11px]">
            Abnormal eyes caught →
          </text>
        </svg>
      </div>
      <div className="px-6 py-8 sm:px-8">
        <h3 className="text-[17px] font-medium tracking-tight">Move the threshold</h3>
        <p className="mt-1.5 text-[15px] leading-relaxed text-mute">
          Above which probability should an eye be flagged? Lower catches more disease but raises more false alarms.
        </p>
        <label className="mt-6 flex items-baseline justify-between text-sm">
          <span className="text-mute">Decision threshold</span>
          <span className="font-mono text-2xl">{threshold}%</span>
        </label>
        <input
          type="range"
          min={1}
          max={99}
          value={threshold}
          onChange={(event) => setThreshold(Number(event.target.value))}
          className="mt-3 w-full accent-[var(--color-ink)]"
        />
        <p className="mt-1 text-xs text-faint">
          This site uses {Math.round(chosen * 100)}%.{" "}
          {threshold !== Math.round(chosen * 100) && (
            <button type="button" onClick={() => setThreshold(Math.round(chosen * 100))} className="cursor-pointer text-ink underline underline-offset-2">
              Reset
            </button>
          )}
        </p>
        <dl className="mt-6 grid grid-cols-2 border-y border-line">
          <div className="py-4 pr-6">
            <dt className="text-sm text-mute">Sensitivity</dt>
            <dd className="mt-1.5 text-3xl font-medium tracking-[-0.04em]">{percent(sensitivity)}</dd>
          </div>
          <div className="border-l border-line py-4 pl-6">
            <dt className="text-sm text-mute">Specificity</dt>
            <dd className="mt-1.5 text-3xl font-medium tracking-[-0.04em]">{percent(1 - fpr)}</dd>
          </div>
        </dl>
        <p className="mt-5 text-[15px] leading-relaxed text-mute">
          Out of 100 abnormal eyes, <span className="text-ink">{Math.round((1 - sensitivity) * 100)} would be missed</span>.
          Out of 100 healthy eyes, <span className="text-ink">{Math.round(fpr * 100)} would be flagged by mistake</span>.
        </p>
      </div>
    </div>
  );
}

/** The model's most confident error of each kind on the test split. */
function Mistakes({ items }: { items: Mistake[] }) {
  return (
    <div className="border-t border-line">
      <div className="px-6 pb-2 pt-8 sm:px-8">
        <h3 className="text-[17px] font-medium tracking-tight">Where it gets it wrong</h3>
        <p className="mt-1.5 max-w-xl text-[15px] leading-relaxed text-mute">
          Its most confident mistake of each kind on the test images. A good score does not mean it is always right.
        </p>
      </div>
      <div className="grid md:grid-cols-3">
        {items.map((item, index) => (
          <div key={item.kind} className={`px-6 py-7 sm:px-8 ${index ? "border-t border-line md:border-l md:border-t-0" : ""}`}>
            <div className="flex items-center gap-4">
              <img src={item.image} alt="" className="h-16 w-16 rounded-full bg-black object-cover" />
              <div>
                <p className="text-xs text-signal">{item.kind}</p>
                <p className="font-mono text-2xl">{Math.round(item.risk * 100)}%</p>
                <p className="text-xs text-mute">probability of abnormality</p>
              </div>
            </div>
            <dl className="mt-5 border-t border-line text-sm">
              <div className="flex justify-between gap-4 border-b border-line py-2.5">
                <dt className="shrink-0 text-mute">The model said</dt>
                <dd className="text-right">{item.said}</dd>
              </div>
              <div className="flex justify-between gap-4 border-b border-line py-2.5">
                <dt className="shrink-0 text-mute">Ophthalmologists said</dt>
                <dd className="text-right">{item.truth}</dd>
              </div>
            </dl>
          </div>
        ))}
      </div>
    </div>
  );
}

/** A table cell: the figure, then a thin 0-to-1 bar. */
function Meter({ value }: { value: number | null }) {
  return (
    <td className="py-2.5 pr-4 last:pr-0">
      <span className="flex items-center gap-3">
        <span className="w-10 shrink-0 font-mono text-xs">{fixed(value)}</span>
        <span className="h-[3px] flex-1 rounded-full bg-ink/[0.08]" aria-hidden>
          {value !== null && (
            <span className="block h-full rounded-full bg-ink/70" style={{ width: `${value * 100}%` }} />
          )}
        </span>
      </span>
    </td>
  );
}
