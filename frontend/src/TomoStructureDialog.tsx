// How the chosen files' projections form tomograms: the projections of all files, in file order, are one sequence cut
// into tomograms of P projections (a tomogram can continue into the next file). The user gives P, the number of
// tomograms, and which tomograms to open.

import { useState } from "react";
import { createPortal } from "react-dom";

import type { TomoStructure } from "./api";
import { formatTomograms, parseTomograms } from "./tomograms";

export interface StructureChoice {
  perTomogram: number;
  nTomograms: number;
  text: string; // tomograms to open, as typed
}

interface Props {
  label: string;
  counts: number[];
  /** Last choice, as a starting point (used where it still fits these files). */
  initial: StructureChoice | null;
  onCancel: () => void;
  onOpen: (structure: TomoStructure, choice: StructureChoice) => void;
}

const thousands = (n: number) => n.toLocaleString("en-GB");

export function TomoStructureDialog({ label, counts, initial, onCancel, onOpen }: Props) {
  const total = counts.reduce((a, b) => a + b, 0);
  const startPer = initial && initial.perTomogram <= total ? initial.perTomogram : counts[0]!;
  const [per, setPer] = useState(String(startPer));
  const [n, setN] = useState(String(initial && initial.perTomogram === startPer ? initial.nTomograms : "")); // "" = all
  const [text, setText] = useState(initial?.text ?? "all");

  const perValue = Number(per);
  const perOk = Number.isInteger(perValue) && perValue >= 1 && perValue <= total;
  const available = perOk ? Math.floor(total / perValue) : 0;
  const nValue = n.trim() === "" ? available : Number(n);
  const nOk = perOk && Number.isInteger(nValue) && nValue >= 1 && nValue <= available;
  const chosen = nOk ? parseTomograms(text, nValue) : null;
  const left = nOk ? total - nValue * perValue : 0;
  const same = counts.every((c) => c === counts[0]);
  const error = !perOk
    ? `Projections per tomogram: a whole number from 1 to ${thousands(total)}.`
    : !nOk
      ? `Number of tomograms: 1 to ${available} (${available} × ${thousands(perValue)} ≤ ${thousands(total)}).`
      : typeof chosen === "string"
        ? chosen
        : null;

  return createPortal(
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onCancel()}>
      <div className="modal modal-form" role="dialog" aria-label="Tomograms">
        <div className="modal-title">Tomograms in {label}</div>
        <div className="modal-body">
          <p className="muted">
            {counts.length} {counts.length === 1 ? "file" : "files"}, {thousands(total)} projections (
            {same
              ? `${thousands(counts[0]!)} each`
              : `${thousands(Math.min(...counts))} to ${thousands(Math.max(...counts))}`}
            ). Their projections, in file order, are cut into tomograms; a tomogram can continue into the next file.
          </p>
          <div className="field-grid structure-grid">
            <span>Projections per tomogram</span>
            <input type="number" min={1} value={per} onChange={(e) => setPer(e.target.value)} autoFocus />
            <span>Number of tomograms</span>
            <input
              type="number"
              min={1}
              value={n}
              placeholder={perOk ? `${available} (all that fit)` : ""}
              onChange={(e) => setN(e.target.value)}
            />
            <span>Open tomograms</span>
            <input value={text} placeholder="all, or e.g. 0, 5, 10-20" onChange={(e) => setText(e.target.value)} />
          </div>
          {error ? (
            <p className="warning">{error}</p>
          ) : (
            Array.isArray(chosen) && (
              <p className="muted">
                {chosen.length} of {nValue} tomograms ({formatTomograms(chosen).slice(0, 80)}
                {formatTomograms(chosen).length > 80 ? " …" : ""}).{" "}
                {left > 0 && `${thousands(left)} projections after tomogram ${nValue - 1} are not used.`}
              </p>
            )
          )}
        </div>
        <div className="modal-buttons">
          <button onClick={onCancel}>Cancel</button>
          <button
            className="primary"
            disabled={error !== null}
            onClick={() =>
              Array.isArray(chosen) &&
              onOpen(
                { projections_per_tomogram: perValue, n_tomograms: nValue, tomograms: chosen, counts },
                { perTomogram: perValue, nTomograms: nValue, text },
              )
            }
          >
            Open
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
