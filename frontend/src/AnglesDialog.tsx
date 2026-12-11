// Choose the angles dataset in another HDF5 file (e.g. one angles file for a whole experiment). Lists the file's 1D
// numeric datasets; those with one value per projection of a tomogram, or of the whole sequence, are marked.

import { useState } from "react";
import { createPortal } from "react-dom";

import type { Hdf5Dataset } from "./api";

interface Props {
  fileName: string;
  datasets: Hdf5Dataset[];
  /** Projections per tomogram, and in all files, to mark datasets of matching length. */
  projections: number;
  total: number;
  onCancel: () => void;
  onChoose: (dataset: string) => void;
}

const NUMERIC = /^(u?int|float|bool)/;

export function AnglesDialog({ fileName, datasets, projections, total, onCancel, onChoose }: Props) {
  const candidates = datasets.filter((d) => d.shape.length === 1 && NUMERIC.test(d.dtype));
  const fits = (d: Hdf5Dataset) => d.shape[0] === projections || d.shape[0] === total;
  const sorted = [...candidates].sort((a, b) => Number(fits(b)) - Number(fits(a)));
  const [chosen, setChosen] = useState(sorted.find(fits)?.name ?? "");

  return createPortal(
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onCancel()}>
      <div className="modal modal-form" role="dialog" aria-label="Angles dataset">
        <div className="modal-title">Angles in {fileName}</div>
        <div className="modal-body">
          <p className="muted">
            Choose the dataset with the rotation angles: one value per projection of a tomogram ({projections}, used for
            each) or of all files together ({total}, cut per tomogram). ✓ marks datasets of these lengths.
          </p>
          {candidates.length === 0 ? (
            <p className="warning">This file has no 1D numeric datasets.</p>
          ) : (
            <div className="angles-list">
              {sorted.map((d) => (
                <label key={d.name} className="angles-option">
                  <input type="radio" name="angles" checked={chosen === d.name} onChange={() => setChosen(d.name)} />
                  <span>{d.name}</span>
                  <span className="muted">
                    {d.shape[0]} {d.dtype}
                    {typeof d.attrs?.units === "string" && ` ${d.attrs.units}`}
                  </span>
                  {fits(d) && <span className="ok">✓</span>}
                </label>
              ))}
            </div>
          )}
        </div>
        <div className="modal-buttons">
          <button onClick={onCancel}>Cancel</button>
          <button className="primary" disabled={!chosen} onClick={() => onChoose(chosen)}>
            Use these angles
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
