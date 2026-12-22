import { useId } from "react";
import { useTheme } from "./theme";

// Soft colour fields pushed around by fractal noise, so they read as brush strokes.
const PALETTES = {
  sky: { base: "#a9bfe6", blobs: ["#f6efe6", "#f3b9c0", "#8fa9dc", "#fbe3c8", "#c9b8e6", "#f7d4d0"] },
  dawn: { base: "#f1dca8", blobs: ["#fff6e0", "#f4b79a", "#b9cbe6", "#fbe9b0", "#e9c1cf", "#fdf1d6"] },
  lilac: { base: "#b9addb", blobs: ["#efe6f6", "#8f86c8", "#f2c6d8", "#d8d0f0", "#a7c0e4", "#f6e4ee"] },
} as const;

// The same skies after dark.
const NIGHT: Record<keyof typeof PALETTES, { base: string; blobs: string[] }> = {
  sky: { base: "#141a33", blobs: ["#2b3a6b", "#4a2f5e", "#0c1126", "#3d4f8a", "#5a3a6e", "#1d2748"] },
  dawn: { base: "#1c1730", blobs: ["#3b2a52", "#6b3a4a", "#141a33", "#4a3560", "#7a4a3e", "#241d3d"] },
  lilac: { base: "#1a1633", blobs: ["#3a2f66", "#2a2452", "#5a3a6e", "#34306a", "#27335e", "#4a3360"] },
};

const BLOBS = [
  [260, 150, 330, 150],
  [980, 560, 380, 190],
  [640, 420, 300, 220],
  [1010, 120, 260, 120],
  [140, 600, 320, 170],
  [560, 60, 280, 90],
];

export default function Backdrop({ palette = "sky" }: { palette?: keyof typeof PALETTES }) {
  const id = useId();
  const { base, blobs } = (useTheme() === "dark" ? NIGHT : PALETTES)[palette];
  return (
    <svg
      aria-hidden
      className="absolute inset-0 h-full w-full"
      viewBox="0 0 1200 720"
      preserveAspectRatio="xMidYMid slice"
    >
      <defs>
        <filter id={`${id}-soft`} x="-50%" y="-50%" width="200%" height="200%">
          <feGaussianBlur stdDeviation="38" />
        </filter>
        <filter id={`${id}-paint`} x="-10%" y="-10%" width="120%" height="120%">
          <feTurbulence type="fractalNoise" baseFrequency="0.006 0.014" numOctaves="4" seed="11" result="wide" />
          <feDisplacementMap in="SourceGraphic" in2="wide" scale="260" xChannelSelector="R" yChannelSelector="G" result="swept" />
          <feTurbulence type="fractalNoise" baseFrequency="0.035 0.11" numOctaves="3" seed="4" result="bristle" />
          <feDisplacementMap in="swept" in2="bristle" scale="46" xChannelSelector="G" yChannelSelector="B" />
        </filter>
      </defs>
      <rect width="1200" height="720" fill={base} />
      <g filter={`url(#${id}-paint)`}>
        <g filter={`url(#${id}-soft)`}>
          {BLOBS.map(([cx, cy, rx, ry], index) => (
            <ellipse key={index} cx={cx} cy={cy} rx={rx} ry={ry} fill={blobs[index]} opacity="0.92" />
          ))}
        </g>
      </g>
    </svg>
  );
}
