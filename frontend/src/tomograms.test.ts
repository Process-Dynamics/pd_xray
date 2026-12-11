import { describe, expect, it } from "vitest";

import { formatTomograms, parseTomograms } from "./tomograms";

describe("parseTomograms", () => {
  it("reads numbers and inclusive ranges, sorted without repeats", () => {
    expect(parseTomograms("0, 5, 10-12, 74", 75)).toEqual([0, 5, 10, 11, 12, 74]);
    expect(parseTomograms("3 1 2-3", 10)).toEqual([1, 2, 3]);
    expect(parseTomograms(" all ", 3)).toEqual([0, 1, 2]);
    expect(parseTomograms("", 2)).toEqual([0, 1]);
  });

  it("explains what is wrong", () => {
    expect(parseTomograms("75", 75)).toMatch("tomograms are 0 to 74");
    expect(parseTomograms("5-2", 75)).toMatch("backwards");
    expect(parseTomograms("a", 75)).toMatch("not a number");
  });

  it("writes lists back compactly", () => {
    expect(formatTomograms([0, 1, 2, 5, 7, 8])).toBe("0-2, 5, 7-8");
    expect(formatTomograms([])).toBe("");
  });
});
