// Tomography flat/dark correction, in the right panel (separate from Radiography's processing steps). Darks and flats
// are chosen by ticking files in the browser (any number of files, independent of the projection files) and choosing
// their 3D dataset; all their frames are averaged into one dark and one flat. "Apply" runs the averaging as a job and
// opens a corrected view: T = (P - D) / (F - D), or absorption -ln T. Raw data are never changed.

import { useState } from "react";
import { createPortal } from "react-dom";

import type { Hdf5Dataset, TomoCorrection as Correction, TomoReference } from "./api";

export type ReferenceKind = "darks" | "flats";

/** A reference being chosen: files ticked, waiting for the dataset. */
export interface ReferenceFiles {
  kind: ReferenceKind;
  files: string[];
  label: string;
  datasets: Hdf5Dataset[];
}

const describe = (ref: TomoReference) =>
  `${ref.files.length === 1 ? ref.files[0]!.split("/").pop() : `${ref.files.length} files`} · ${ref.dataset}`;

/** The correction section: references, output, Apply, and the Raw/Corrected switch. */
export function CorrectionPanel({
  darks,
  flats,
  output,
  applied,
  busy,
  showCorrected,
  onPick,
  onClear,
  onOutput,
  onApply,
  onShowCorrected,
}: {
  darks: TomoReference | null;
  flats: TomoReference | null;
  output: Correction["output"];
  /** The correction the corrected view was made with, or null. */
  applied: Correction | null;
  busy: boolean;
  showCorrected: boolean;
  onPick: (kind: ReferenceKind) => void;
  onClear: (kind: ReferenceKind) => void;
  onOutput: (output: Correction["output"]) => void;
  onApply: () => void;
  onShowCorrected: (corrected: boolean) => void;
}) {
  const current: Correction | null = flats ? { darks, flats, output } : null;
  const upToDate = applied !== null && JSON.stringify(applied) === JSON.stringify(current);
  return (
    <section>
      <h3>Flat/dark correction</h3>
      <table className="info correction">
        <tbody>
          {(
            [
              ["darks", "Darks", darks],
              ["flats", "Flats", flats],
            ] as const
          ).map(([kind, label, ref]) => (
            <tr key={kind}>
              <td>{label}</td>
              <td>
                <span title={ref?.files.join("\n")}>
                  {ref ? describe(ref) : kind === "darks" ? "none" : "not chosen"}
                </span>
                <div className="button-row">
                  <button onClick={() => onPick(kind)} title="Tick the files in the file browser">
                    Choose…
                  </button>
                  {ref && <button onClick={() => onClear(kind)}>Clear</button>}
                </div>
              </td>
            </tr>
          ))}
          <tr>
            <td>Output</td>
            <td>
              <select
                value={output}
                onChange={(e) => onOutput(e.target.value as Correction["output"])}
                title="T = (P − D) / (F − D): P projection, D averaged dark, F averaged flat"
              >
                <option value="transmission">Transmission T</option>
                <option value="absorption">Absorption −ln T</option>
              </select>
            </td>
          </tr>
        </tbody>
      </table>
      <div className="button-row">
        <button
          className="primary"
          disabled={!flats || busy || upToDate}
          onClick={onApply}
          title="Average the darks and flats (once; kept for later) and show the corrected projections"
        >
          {busy ? "Applying…" : upToDate ? "Applied" : "Apply"}
        </button>
      </div>
      {applied && (
        <div className="toggle correction-toggle">
          <button className={showCorrected ? "" : "active"} onClick={() => onShowCorrected(false)}>
            Raw
          </button>
          <button className={showCorrected ? "active" : ""} onClick={() => onShowCorrected(true)}>
            Corrected
          </button>
        </div>
      )}
    </section>
  );
}

/** Choose the 3D dataset holding the dark or flat frames in the ticked files. Datasets with the projections' frame
 * size are marked; a name with "dark" / "flat" / "white" is preselected. */
export function ReferenceDialog({
  pending,
  frame,
  suggested,
  onCancel,
  onChoose,
}: {
  pending: ReferenceFiles;
  frame: number[];
  /** The projections' dataset, preselected if nothing named after the kind fits. */
  suggested: string;
  onCancel: () => void;
  onChoose: (reference: TomoReference) => void;
}) {
  const stacks = pending.datasets.filter((d) => d.is_image && d.shape.length === 3);
  const fits = (d: Hdf5Dataset) => d.shape[1] === frame[0] && d.shape[2] === frame[1];
  const words = pending.kind === "darks" ? /dark/i : /flat|white/i;
  const initial =
    stacks.find((d) => fits(d) && words.test(d.name)) ??
    stacks.find((d) => fits(d) && d.name === suggested) ??
    stacks.find(fits);
  const [chosen, setChosen] = useState(initial?.name ?? "");
  const kind = pending.kind === "darks" ? "dark" : "flat";

  return createPortal(
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onCancel()}>
      <div className="modal modal-form" role="dialog" aria-label={`${kind} frames`}>
        <div className="modal-title">
          {kind === "dark" ? "Dark" : "Flat"} frames in {pending.label}
        </div>
        <div className="modal-body">
          <p className="muted">
            Choose the dataset with the {kind} frames (frame, y, x). Every frame of it, in every ticked file, is
            averaged. ✓ marks datasets with the projections&apos; frame size ({frame.join(" × ")}).
          </p>
          {stacks.length === 0 ? (
            <p className="warning">The first file has no 3D image datasets.</p>
          ) : (
            <div className="angles-list">
              {stacks.map((d) => (
                <label key={d.name} className="angles-option">
                  <input type="radio" name="reference" checked={chosen === d.name} onChange={() => setChosen(d.name)} />
                  <span>{d.name}</span>
                  <span className="muted">
                    {d.shape.join(" × ")} {d.dtype}
                  </span>
                  {fits(d) && <span className="ok">✓</span>}
                </label>
              ))}
            </div>
          )}
        </div>
        <div className="modal-buttons">
          <button onClick={onCancel}>Cancel</button>
          <button
            className="primary"
            disabled={!chosen}
            onClick={() => onChoose({ files: pending.files, dataset: chosen })}
          >
            Use as {pending.kind}
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
