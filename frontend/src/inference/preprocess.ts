// The browser counterpart of backend/retina_screen/preprocess.py: crop the black
// border around the retina, pad to a square, resize, normalise.

const MASK_SIDE = 512; // the border is found on roughly this many rows and columns
const DARK = 12; // a pixel brighter than this, on any channel, belongs to the retina
const MIN_FILLED = 0.02; // share of bright pixels for a row or column to count

function context(width: number, height: number): CanvasRenderingContext2D {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas.getContext("2d", { willReadFrequently: true })!;
}

/** Bounding box of the retina, found on every `step`-th pixel as in crop_fundus. */
function retinaBox({ data, width, height }: ImageData): { x: number; y: number; width: number; height: number } {
  const step = Math.max(1, Math.floor(Math.min(width, height) / MASK_SIDE));
  const rowCount = Math.ceil(height / step);
  const colCount = Math.ceil(width / step);
  const rows = new Uint32Array(rowCount);
  const cols = new Uint32Array(colCount);
  for (let r = 0; r < rowCount; r++) {
    for (let c = 0; c < colCount; c++) {
      const i = (r * step * width + c * step) * 4;
      if (Math.max(data[i], data[i + 1], data[i + 2]) > DARK) {
        rows[r]++;
        cols[c]++;
      }
    }
  }
  const span = (counts: Uint32Array, across: number): [number, number] | null => {
    let first = -1;
    let last = -1;
    counts.forEach((count, index) => {
      if (count / across > MIN_FILLED) {
        if (first < 0) first = index;
        last = index;
      }
    });
    return first < 0 ? null : [first * step, (last + 1) * step];
  };
  const ys = span(rows, colCount);
  const xs = span(cols, rowCount);
  if (!ys || !xs) return { x: 0, y: 0, width, height };
  const right = Math.min(width, xs[1]);
  const bottom = Math.min(height, ys[1]);
  return { x: xs[0], y: ys[0], width: right - xs[0], height: bottom - ys[0] };
}

type Pixels = { data: Uint8ClampedArray; width: number; height: number };

const lanczos = (x: number) => {
  if (x === 0) return 1;
  if (x <= -3 || x >= 3) return 0;
  const px = Math.PI * x;
  return (3 * Math.sin(px) * Math.sin(px / 3)) / (px * px);
};
const triangle = (x: number) => Math.max(0, 1 - Math.abs(x));
const KERNELS = { lanczos: { fn: lanczos, support: 3 }, bilinear: { fn: triangle, support: 1 } };

/**
 * Resize along one axis the way Pillow does: each output pixel is a weighted mean
 * of the source pixels under a kernel stretched by the scale factor. Browsers'
 * own scaling differs from one to the next, and the model is sensitive to it.
 */
function resizeAxis(source: Pixels, target: number, horizontal: boolean, kernel: keyof typeof KERNELS): Pixels {
  const { fn, support } = KERNELS[kernel];
  const length = horizontal ? source.width : source.height;
  const width = horizontal ? target : source.width;
  const height = horizontal ? source.height : target;
  const out = new Uint8ClampedArray(width * height * 4);
  const scale = length / target;
  const stretch = Math.max(scale, 1);
  const radius = support * stretch;
  const stride = horizontal ? 4 : source.width * 4;

  for (let t = 0; t < target; t++) {
    const center = (t + 0.5) * scale;
    const first = Math.max(0, Math.floor(center - radius));
    const last = Math.min(length, Math.ceil(center + radius));
    const weights = new Float64Array(last - first);
    let total = 0;
    for (let i = first; i < last; i++) total += weights[i - first] = fn((i + 0.5 - center) / stretch);

    const lines = horizontal ? height : width;
    for (let line = 0; line < lines; line++) {
      const base = horizontal ? line * source.width * 4 : line * 4;
      const to = horizontal ? (line * width + t) * 4 : (t * width + line) * 4;
      let r = 0;
      let g = 0;
      let b = 0;
      for (let i = first; i < last; i++) {
        const from = base + i * stride;
        const weight = weights[i - first];
        r += source.data[from] * weight;
        g += source.data[from + 1] * weight;
        b += source.data[from + 2] * weight;
      }
      out[to] = Math.round(r / total);
      out[to + 1] = Math.round(g / total);
      out[to + 2] = Math.round(b / total);
      out[to + 3] = 255;
    }
  }
  return { data: out, width, height };
}

const resize = (source: Pixels, side: number, kernel: keyof typeof KERNELS) =>
  resizeAxis(resizeAxis(source, side, true, kernel), side, false, kernel);

export type Prepared = {
  /** Normalised pixels, channel first: what the model takes. */
  tensor: Float32Array;
  /** The cropped, squared fundus as shown in the result. */
  image: string;
};

/**
 * Same steps as the dataset the model was trained and evaluated on: crop, pad to a
 * square, Lanczos to `cacheSize`, then bilinear down to the model's input `size`.
 */
export async function prepare(
  file: Blob,
  size: number,
  cacheSize: number,
  mean: number[],
  std: number[],
): Promise<Prepared> {
  const source = await createImageBitmap(file);
  const full = context(source.width, source.height);
  full.drawImage(source, 0, 0);
  const box = retinaBox(full.getImageData(0, 0, source.width, source.height));
  const side = Math.max(box.width, box.height);

  // The crop at full resolution, centred on a black square.
  const square = context(side, side);
  square.fillStyle = "#000";
  square.fillRect(0, 0, side, side);
  square.drawImage(
    source,
    box.x,
    box.y,
    box.width,
    box.height,
    Math.floor((side - box.width) / 2),
    Math.floor((side - box.height) / 2),
    box.width,
    box.height,
  );
  source.close();

  const cached = resize(square.getImageData(0, 0, side, side), cacheSize, "lanczos");
  const input = resize(cached, size, "bilinear");

  const plane = size * size;
  const tensor = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let channel = 0; channel < 3; channel++) {
      tensor[channel * plane + i] = (input.data[i * 4 + channel] / 255 - mean[channel]) / std[channel];
    }
  }

  const shown = context(cacheSize, cacheSize);
  const frame = shown.createImageData(cacheSize, cacheSize);
  frame.data.set(cached.data);
  shown.putImageData(frame, 0, 0);
  return { tensor, image: shown.canvas.toDataURL("image/jpeg", 0.9) };
}
