// Which tomograms to open, as typed: "0, 5, 10-20, 74" (ranges inclusive), or "all" / empty for all of them.

/** The tomogram numbers in `text` (sorted, no repeats), each 0 … n - 1, or an error message. */
export function parseTomograms(text: string, n: number): number[] | string {
  const trimmed = text.trim().toLowerCase();
  if (trimmed === "" || trimmed === "all") return Array.from({ length: n }, (_, i) => i);
  const chosen = new Set<number>();
  for (const token of trimmed.split(/[\s,;]+/).filter(Boolean)) {
    const match = /^(\d+)(?:\s*[-–]\s*(\d+))?$/.exec(token);
    if (!match) return `“${token}” is not a number or a range like 10-20.`;
    const first = Number(match[1]);
    const last = match[2] === undefined ? first : Number(match[2]);
    if (last < first) return `“${token}”: the range goes backwards.`;
    if (last >= n) return `${last} doesn't exist: tomograms are 0 to ${n - 1}.`;
    for (let t = first; t <= last; t++) chosen.add(t);
  }
  if (chosen.size === 0) return "Choose at least one tomogram.";
  return [...chosen].sort((a, b) => a - b);
}

/** Tomogram numbers written back compactly: [0, 1, 2, 5, 7, 8] → "0-2, 5, 7-8". */
export function formatTomograms(numbers: number[]): string {
  const parts: string[] = [];
  for (let i = 0; i < numbers.length;) {
    let j = i;
    while (j + 1 < numbers.length && numbers[j + 1] === numbers[j]! + 1) j++;
    parts.push(j === i ? String(numbers[i]) : `${numbers[i]}-${numbers[j]}`);
    i = j + 1;
  }
  return parts.join(", ");
}
