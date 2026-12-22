import Analyzer from "./Analyzer";
import Backdrop from "./Backdrop";
import ModelCard from "./ModelCard";
import Reveal from "./Reveal";
import { toggleTheme, useTheme } from "./theme";

const REPO = "https://github.com/Simon-Cln/retina-screen";

const STEPS = [
  {
    title: "One pass, many findings",
    text: "A single model scores the overall risk and each of the retinal conditions it was trained on.",
  },
  {
    title: "A probability you can read",
    text: "The risk is calibrated on held-out images, so 80% means about four in five such eyes are abnormal.",
  },
  {
    title: "It shows where it looked",
    text: "A heatmap highlights the regions of the retina that pushed the model toward its answer.",
  },
];

// A fundus seen through the pupil: the optic disc and the two vessel arcades.
function Logo() {
  return (
    <span className="flex items-center gap-2.5 whitespace-nowrap text-[16px] font-medium tracking-[-0.02em]">
      <svg
        width="22"
        height="22"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        aria-hidden
      >
        <circle cx="12" cy="12" r="10.25" />
        <path d="M15.4 11C12.6 7.3 8.8 6.3 5.4 7.5" />
        <path d="M15.4 13c-2.8 3.7-6.6 4.7-10 3.5" />
        <circle cx="16.6" cy="12" r="2.1" fill="currentColor" stroke="none" />
      </svg>
      Retina Screen
    </span>
  );
}

const NAV_LINK =
  "items-center border-l border-line px-4 text-sm text-mute transition-colors hover:bg-ink/[0.03] hover:text-ink sm:px-6";

export default function App() {
  const dark = useTheme() === "dark";
  return (
    <div className="min-h-screen bg-paper">
      <header className="sticky top-0 z-20 border-b border-line bg-paper/90 backdrop-blur">
        <nav className="mx-auto flex h-14 max-w-[1180px] items-stretch border-x border-line">
          <a href="#top" aria-label="Retina Screen, home" className="flex items-center px-6 sm:px-8">
            <Logo />
          </a>
          <div className="ml-auto flex">
            <a href="#analyze" className={`hidden sm:flex ${NAV_LINK}`}>Analyze</a>
            <a href="#model" className={`hidden sm:flex ${NAV_LINK}`}>Model</a>
            <a href={REPO} className={`flex ${NAV_LINK}`}>
              GitHub<span className="ml-1 text-faint" aria-hidden>↗</span>
            </a>
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
              className={`flex cursor-pointer ${NAV_LINK}`}
            >
              {/* A disc, half lit: the lit half swaps sides with the theme. */}
              <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden className="transition-transform duration-500" style={{ transform: dark ? "rotate(180deg)" : "none" }}>
                <circle cx="8" cy="8" r="7.25" fill="none" stroke="currentColor" strokeWidth="1.5" />
                <path d="M8 1a7 7 0 0 0 0 14Z" fill="currentColor" />
              </svg>
            </button>
          </div>
        </nav>
      </header>

      <main id="top" className="mx-auto max-w-[1180px] border-x border-line">
        <section className="grid gap-8 px-6 py-16 sm:px-8 sm:py-20 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)] lg:items-end">
          <h1 className="text-[clamp(2.4rem,5.4vw,3.6rem)]">
            A second look
            <br />
            at the retina.
          </h1>
          <p className="max-w-md text-[17px] leading-relaxed text-mute">
            <span className="text-ink">Upload a fundus photograph.</span> A vision model estimates how likely
            the eye is to show an abnormality, names the most probable findings and shows where it looked.
          </p>
        </section>

        <section id="analyze" className="scroll-mt-[60px] border-t border-line">
          <Analyzer />
        </section>

        <section className="grid border-t border-line md:grid-cols-3">
          {STEPS.map((step, index) => (
            <div
              key={step.title}
              className={`px-6 py-8 sm:px-8 ${index ? "border-t border-line md:border-l md:border-t-0" : ""}`}
            >
              <Reveal>
                <h3 className="text-[17px] font-medium tracking-tight">{step.title}</h3>
                <p className="mt-1.5 text-[15px] leading-relaxed text-mute">{step.text}</p>
              </Reveal>
            </div>
          ))}
        </section>

        <section id="model" className="scroll-mt-[60px] border-t border-line">
          <Reveal className="grid gap-6 border-b border-line px-6 py-14 sm:px-8 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)] lg:items-end">
            <h2 className="text-[clamp(1.9rem,3.6vw,2.4rem)]">
              How good is it,
              <br />
              measured honestly
            </h2>
            <p className="max-w-md text-[17px] leading-relaxed text-mute">
              Fine-tuned on 1,920 labelled fundus images from the RFMiD dataset and scored on 640 it never saw.
            </p>
          </Reveal>
          <Reveal>
            <ModelCard />
          </Reveal>
        </section>

        <section className="relative border-t border-line">
          <Backdrop palette="dawn" />
          <Reveal className="relative px-6 py-20 text-center sm:px-8">
            <p className="mx-auto max-w-xl text-[clamp(1.4rem,2.6vw,1.75rem)] font-medium leading-snug tracking-[-0.025em]">
              This is a personal project, not a medical device. It cannot replace an eye examination.
            </p>
          </Reveal>
        </section>

        <footer className="flex flex-col gap-3 border-t border-line px-6 py-8 text-sm text-mute sm:flex-row sm:items-center sm:justify-between sm:px-8">
          <span>© {new Date().getFullYear()} Simon Calarn</span>
          <span>
            Data:{" "}
            <a href="https://doi.org/10.3390/data6020014" className="underline underline-offset-2 hover:text-ink">
              RFMiD
            </a>
            , Pachade et al. 2021, CC BY 4.0 ·{" "}
            <a href={REPO} className="underline underline-offset-2 hover:text-ink">
              Source on GitHub
            </a>
          </span>
        </footer>
      </main>
    </div>
  );
}
