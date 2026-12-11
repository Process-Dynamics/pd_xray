// Label masks of xy slices: (height, width) class indices as a row-major Uint8Array, 0 = not labelled. Pure functions
// (no DOM) for the Labelling page's tools: brush, eraser, polygon, region fill; undo records; colouring.
//
// Every edit respects locked classes: their pixels are never changed, and a locked class is never painted.

export interface LabelClass {
  /** Value in the masks, 1 to 255; never reused for another class. */
  index: number;
  name: string;
  /** Red, green, blue, alpha (0 to 255). */
  colour: [number, number, number, number];
  locked: boolean;
}

/** A label set of an open volume: its classes and saved slices as (time step, z). */
export interface LabelsInfo {
  name: string;
  classes: LabelClass[];
  labelled: [number, number][];
}

export interface Mask {
  width: number;
  height: number;
  data: Uint8Array;
}

/** Changed rectangle of an edit and its pixels before the edit (for undo). */
export interface Change {
  x: number;
  y: number;
  width: number;
  height: number;
  before: Uint8Array;
}

/** Which values an edit may overwrite: everything except locked classes. */
export function editable(classes: LabelClass[]): Uint8Array {
  const allowed = new Uint8Array(256).fill(1);
  for (const c of classes) if (c.locked) allowed[c.index] = 0;
  return allowed;
}

/**
 * Paint (value > 0) or erase (value 0) a disk of `radius` pixels at each point of the segment (x0, y0) → (x1, y1).
 * `only`: change only pixels of this value (eraser limited to one class); `allowed` from `editable`.
 */
export function stroke(
  mask: Mask,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  radius: number,
  value: number,
  allowed: Uint8Array,
  only: number | null = null,
): void {
  const steps = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0)));
  const r = Math.max(0, radius);
  for (let i = 0; i <= steps; i++) {
    const cx = Math.round(x0 + ((x1 - x0) * i) / steps);
    const cy = Math.round(y0 + ((y1 - y0) * i) / steps);
    for (let y = Math.max(0, cy - r); y <= Math.min(mask.height - 1, cy + r); y++) {
      const half = Math.floor(Math.sqrt(r * r - (y - cy) * (y - cy)));
      const start = Math.max(0, cx - half);
      const end = Math.min(mask.width - 1, cx + half);
      for (let x = start, k = y * mask.width + start; x <= end; x++, k++) {
        const old = mask.data[k]!;
        if (allowed[old] && (only === null || old === only)) mask.data[k] = value;
      }
    }
  }
}

/** Fill a polygon (vertices in pixel coordinates; a pixel is inside if its centre is, even-odd rule). */
export function fillPolygon(mask: Mask, points: [number, number][], value: number, allowed: Uint8Array): void {
  if (points.length < 3) return;
  const top = Math.max(0, Math.floor(Math.min(...points.map((p) => p[1]))));
  const bottom = Math.min(mask.height - 1, Math.ceil(Math.max(...points.map((p) => p[1]))));
  for (let y = top; y <= bottom; y++) {
    const cy = y + 0.5;
    const crossings: number[] = [];
    for (let i = 0; i < points.length; i++) {
      const [ax, ay] = points[i]!;
      const [bx, by] = points[(i + 1) % points.length]!;
      if (ay <= cy !== by <= cy) crossings.push(ax + ((cy - ay) * (bx - ax)) / (by - ay));
    }
    crossings.sort((a, b) => a - b);
    for (let i = 0; i + 1 < crossings.length; i += 2) {
      const start = Math.max(0, Math.ceil(crossings[i]! - 0.5));
      const end = Math.min(mask.width - 1, Math.floor(crossings[i + 1]! - 0.5));
      for (let x = start, k = y * mask.width + start; x <= end; x++, k++) {
        if (allowed[mask.data[k]!]) mask.data[k] = value;
      }
    }
  }
}

/** Set every pixel of `region` (0/1 per pixel, same size) to `value`. */
export function fillRegion(mask: Mask, region: Uint8Array, value: number, allowed: Uint8Array): void {
  for (let k = 0; k < region.length; k++) {
    if (region[k] && allowed[mask.data[k]!]) mask.data[k] = value;
  }
}

/** Class values from intensity bands (server `/bands`): band i gets `values[i]` (0: not labelled); 255 (no value)
 * gets 0. */
export function bandsToMask(bands: Uint8Array, values: number[]): Uint8Array {
  const lookup = new Uint8Array(256);
  values.forEach((v, i) => (lookup[i] = v));
  const out = new Uint8Array(bands.length);
  for (let k = 0; k < bands.length; k++) out[k] = lookup[bands[k]!]!;
  return out;
}

/**
 * Put `result` into the mask where both the old and the new value may change (neither is a locked class).
 * `keepZeros`: a 0 in `result` leaves the pixel as it is (applying a pre-annotation preview); otherwise 0 clears it
 * (applying a cleaned copy of the mask).
 */
export function applyResult(mask: Mask, result: Uint8Array, allowed: Uint8Array, keepZeros: boolean): void {
  for (let k = 0; k < result.length; k++) {
    const value = result[k]!;
    if ((value || !keepZeros) && allowed[mask.data[k]!] && allowed[value]) mask.data[k] = value;
  }
}

/** The rectangle where `after` differs from `before` (same size), with the old pixels; null if nothing changed. */
export function changeBetween(before: Uint8Array, after: Mask): Change | null {
  const { width, height, data } = after;
  let x0 = width;
  let y0 = height;
  let x1 = -1;
  let y1 = -1;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      if (before[row + x] !== data[row + x]) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        y0 = Math.min(y0, y);
        y1 = y;
      }
    }
  }
  if (x1 < 0) return null;
  const change = { x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1 };
  return { ...change, before: crop(before, width, change) };
}

function crop(data: Uint8Array, stride: number, r: { x: number; y: number; width: number; height: number }) {
  const out = new Uint8Array(r.width * r.height);
  for (let y = 0; y < r.height; y++) {
    out.set(data.subarray((r.y + y) * stride + r.x, (r.y + y) * stride + r.x + r.width), y * r.width);
  }
  return out;
}

/** Put a change's old pixels back; returns the change that redoes it. */
export function revert(mask: Mask, change: Change): Change {
  const redo = { ...change, before: crop(mask.data, mask.width, change) };
  for (let y = 0; y < change.height; y++) {
    mask.data.set(
      change.before.subarray(y * change.width, (y + 1) * change.width),
      (change.y + y) * mask.width + change.x,
    );
  }
  return redo;
}

/** RGBA colours by mask value as little-endian 32-bit words (for a Uint32Array view of ImageData); 0 is clear. */
export function palette(classes: LabelClass[]): Uint32Array {
  const words = new Uint32Array(256);
  for (const c of classes) {
    const [r, g, b, a] = c.colour;
    words[c.index] = ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;
  }
  for (let v = 1; v < 256; v++) {
    if (!classes.some((c) => c.index === v)) words[v] = 0xffff00ff; // a value without class: magenta, visible
  }
  return words;
}

/** Write the colours of a rectangle of the mask into `pixels` (a Uint32Array view of the mask-sized ImageData). */
export function colourise(
  mask: Mask,
  colours: Uint32Array,
  pixels: Uint32Array,
  r = { x: 0, y: 0, width: mask.width, height: mask.height },
): void {
  for (let y = r.y; y < r.y + r.height; y++) {
    for (let k = y * mask.width + r.x, end = k + r.width; k < end; k++) pixels[k] = colours[mask.data[k]!]!;
  }
}

/** Class colours for new classes, in order (alpha 255; the overlay opacity is a display setting). */
export const CLASS_COLOURS: [number, number, number][] = [
  [31, 119, 180],
  [255, 127, 14],
  [44, 160, 44],
  [214, 39, 40],
  [148, 103, 189],
  [140, 86, 75],
  [227, 119, 194],
  [23, 190, 207],
  [188, 189, 34],
  [127, 127, 127],
];

export const hexColour = ([r, g, b]: number[]) =>
  `#${[r, g, b].map((v) => (v ?? 0).toString(16).padStart(2, "0")).join("")}`;

export function parseHex(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** gzip bytes (masks shrink to a few KB) with the browser's CompressionStream. */
export async function gzip(data: Uint8Array): Promise<Blob> {
  const stream = new Blob([data as BlobPart]).stream().pipeThrough(new CompressionStream("gzip"));
  return new Response(stream).blob();
}
