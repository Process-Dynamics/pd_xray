// Asks where a tomography scan's parts are in an HDF5 file when no known layout (NXtomo, Data Exchange) was found.
// The choice applies to every file opened together.

import { Fragment, useState } from "react";
import { createPortal } from "react-dom";

import type { Hdf5Dataset, TomoLayout } from "./api";

interface Props {
  fileName: string;
  datasets: Hdf5Dataset[];
  /** Last layout chosen, as a starting point. */
  initial: TomoLayout | null;
  onCancel: () => void;
  onChoose: (layout: TomoLayout) => void;
}

const OPTIONAL = [
  ["darks", "Darks", "3D dark frames (frame, y, x)"],
  ["flats", "Flats", "3D flat (white) frames (frame, y, x)"],
  ["angles", "Angles", "1D rotation angles, one per projection"],
] as const;

export function TomoLayoutDialog({ fileName, datasets, initial, onCancel, onChoose }: Props) {
  const exists = (name: string | null | undefined) => (name && datasets.some((d) => d.name === name) ? name : "");
  const stacks = datasets.filter((d) => d.is_image && d.shape.length === 3);
  const [layout, setLayout] = useState<Record<string, string>>({
    data: exists(initial?.data) || (stacks.length === 1 ? stacks[0]!.name : ""),
    darks: exists(initial?.darks),
    flats: exists(initial?.flats),
    angles: exists(initial?.angles),
  });
  const candidates = (role: string) =>
    role === "angles" ? datasets.filter((d) => d.shape.length === 1) : stacks.filter((d) => d.name !== layout.data);
  const describe = (d: Hdf5Dataset) => `${d.name}  (${d.shape.join("×")} ${d.dtype})`;

  return createPortal(
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onCancel()}>
      <div className="modal modal-form" role="dialog" aria-label="Scan layout">
        <div className="modal-title">Where is the scan in {fileName}?</div>
        <div className="modal-body">
          <p className="muted">
            No known tomography layout (NXtomo, Data Exchange) was found. Choose the datasets; the same choice is used
            for every file opened together.
          </p>
          <div className="field-grid">
            <span title="3D projections (angle, y, x)">Projections</span>
            <select value={layout.data} onChange={(e) => setLayout({ ...layout, data: e.target.value })}>
              <option value="">Choose…</option>
              {stacks.map((d) => (
                <option key={d.name} value={d.name}>
                  {describe(d)}
                </option>
              ))}
            </select>
            {OPTIONAL.map(([role, label, help]) => (
              <Fragment key={role}>
                <span title={help}>{label}</span>
                <select value={layout[role]} onChange={(e) => setLayout({ ...layout, [role]: e.target.value })}>
                  <option value="">None</option>
                  {candidates(role).map((d) => (
                    <option key={d.name} value={d.name}>
                      {describe(d)}
                    </option>
                  ))}
                </select>
              </Fragment>
            ))}
          </div>
        </div>
        <div className="modal-buttons">
          <button onClick={onCancel}>Cancel</button>
          <button
            className="primary"
            disabled={!layout.data}
            onClick={() =>
              onChoose({
                data: layout.data!,
                darks: layout.darks || null,
                flats: layout.flats || null,
                angles: layout.angles || null,
                kind: "custom",
              })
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
