import { describe, expect, it } from "vitest";

import {
  applyResult,
  bandsToMask,
  changeBetween,
  editable,
  fillPolygon,
  fillRegion,
  gzip,
  type LabelClass,
  type Mask,
  palette,
  revert,
  stroke,
} from "./labels";

const mask = (width: number, height: number): Mask => ({ width, height, data: new Uint8Array(width * height) });
const rows = (m: Mask) =>
  Array.from({ length: m.height }, (_, y) => Array.from(m.data.subarray(y * m.width, (y + 1) * m.width)).join(""));
const CLASSES: LabelClass[] = [
  { index: 1, name: "Al", colour: [0, 0, 255, 255], locked: false },
  { index: 2, name: "IMC", colour: [255, 0, 0, 128], locked: true },
];

describe("stroke", () => {
  it("paints a disk and a line of disks, clipped at the edges", () => {
    const m = mask(7, 5);
    stroke(m, 1, 2, 1, 2, 1, 1, editable([]));
    expect(rows(m)).toEqual(["0000000", "0100000", "1110000", "0100000", "0000000"]);
    stroke(m, 6, 0, 6, 4, 0, 3, editable([]));
    expect(rows(m).map((r) => r[6])).toEqual(["3", "3", "3", "3", "3"]);
  });

  it("never changes locked classes; the eraser can be limited to one class", () => {
    const m = mask(5, 1);
    m.data.set([1, 2, 1, 0, 3]);
    stroke(m, 0, 0, 4, 0, 0, 3, editable(CLASSES));
    expect(rows(m)).toEqual(["32333"]);
    m.data.set([1, 2, 1, 0, 3]);
    stroke(m, 0, 0, 4, 0, 0, 0, editable(CLASSES), 1);
    expect(rows(m)).toEqual(["02003"]);
  });
});

describe("fillPolygon", () => {
  it("fills pixels whose centres are inside", () => {
    const m = mask(6, 5);
    fillPolygon(
      m,
      [
        [1, 1],
        [5, 1],
        [5, 4],
        [1, 4],
      ],
      1,
      editable([]),
    );
    expect(rows(m)).toEqual(["000000", "011110", "011110", "011110", "000000"]);
    const t = mask(5, 5);
    fillPolygon(
      t,
      [
        [0, 0],
        [5, 0],
        [0, 5],
      ],
      2,
      editable([]),
    );
    expect(rows(t)).toEqual(["22222", "22220", "22200", "22000", "20000"]); // centres on the edge count
  });
});

describe("undo", () => {
  it("records the changed rectangle and restores it; revert returns the redo", () => {
    const m = mask(6, 4);
    m.data.set([2, 2], 0);
    const before = m.data.slice();
    stroke(m, 3, 2, 4, 2, 0, 1, editable(CLASSES));
    fillRegion(m, new Uint8Array(24).fill(1, 0, 2), 1, editable(CLASSES)); // locked 2s stay
    const change = changeBetween(before, m)!;
    expect([change.x, change.y, change.width, change.height]).toEqual([3, 2, 2, 1]);
    const after = m.data.slice();
    const redo = revert(m, change);
    expect(Array.from(m.data)).toEqual(Array.from(before));
    revert(m, redo);
    expect(Array.from(m.data)).toEqual(Array.from(after));
    expect(changeBetween(after, m)).toBeNull();
  });
});

describe("palette", () => {
  it("packs RGBA little-endian; unknown values are magenta, 0 clear", () => {
    const p = palette(CLASSES);
    expect(p[0]).toBe(0);
    expect(p[1]).toBe(0xffff0000); // blue: A B G R from the high byte
    expect(p[2]).toBe(0x800000ff);
    expect(p[9]).toBe(0xffff00ff);
  });
});

describe("gzip", () => {
  it("round-trips through DecompressionStream", async () => {
    const data = new Uint8Array(10_000).map((_, i) => i % 3);
    const packed = await gzip(data);
    expect(packed.size).toBeLessThan(500);
    const back = new Uint8Array(
      await new Response(packed.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer(),
    );
    expect(Array.from(back)).toEqual(Array.from(data));
  });
});

describe("pre-annotation", () => {
  it("maps bands to classes (255: no value) and applies previews and cleaned masks around locked classes", () => {
    expect(Array.from(bandsToMask(new Uint8Array([0, 1, 2, 255]), [0, 1, 3]))).toEqual([0, 1, 3, 0]);
    const m = mask(5, 1);
    m.data.set([0, 2, 1, 1, 0]);
    applyResult(m, new Uint8Array([1, 1, 0, 3, 2]), editable(CLASSES), true); // preview: zeros keep, 2 is locked
    expect(rows(m)).toEqual(["12130"]);
    applyResult(m, new Uint8Array([0, 0, 0, 1, 0]), editable(CLASSES), false); // cleaned copy: zeros clear
    expect(rows(m)).toEqual(["02010"]);
  });
});
