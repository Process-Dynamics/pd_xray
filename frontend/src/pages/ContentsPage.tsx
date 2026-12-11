// File contents page: see what is inside a file without visualising it. HDF5 (structure, attributes, small values),
// JSON (collapsible tree), txt, log, CSV and Markdown (plain text). Click a file in the browser (local or on a
// connection).

import { useRef, useState } from "react";

import { api, type Hdf5Tree, type TextFile } from "../api";
import { Hdf5View } from "../contents/Hdf5View";
import { JsonView } from "../contents/JsonView";
import { TextView } from "../contents/TextView";
import { FileBrowser } from "../FileBrowser";
import { useShell } from "../Shell";

const HDF5 = /\.(h5|hdf5|hdf|nxs)$/i;
const JSON_FILE = /\.json$/i;
const TEXT = /\.(txt|log|csv|md|markdown)$/i;
const SUPPORTED = (name: string) => HDF5.test(name) || JSON_FILE.test(name) || TEXT.test(name);

type Shown = { name: string; file: string; connection?: string } & (
  { kind: "hdf5"; tree: Hdf5Tree } | { kind: "json" | "text"; text: TextFile }
);

export function ContentsPage() {
  const { track, clearError } = useShell();
  const [shown, setShown] = useState<Shown | null>(null);
  const latest = useRef(0);

  const load = async (file: { path: string; connection?: string; name: string }) => {
    const request = ++latest.current;
    const where = { name: file.name, file: file.path, connection: file.connection };
    const label = `Reading ${file.name}`;
    let next: Shown | undefined;
    if (HDF5.test(file.name)) {
      const tree = await track(label, api.hdf5Tree(file.path, file.connection));
      if (tree) next = { ...where, kind: "hdf5", tree };
    } else {
      const text = await track(label, api.text(file.path, file.connection));
      if (text) next = { ...where, kind: JSON_FILE.test(file.name) ? "json" : "text", text };
    }
    if (!next || request !== latest.current) return;
    setShown(next);
    clearError();
  };

  const key = shown && `${shown.connection ?? ""}:${shown.file}`; // a new file starts with fresh filters
  return (
    <div className="page page-wide">
      <FileBrowser
        track={track}
        onOpen={() => undefined}
        onPickFile={(file) => void load(file)}
        pickable={SUPPORTED}
        opened={shown && { path: shown.connection ? `/${shown.file}` : shown.file, connection: shown.connection }}
        onDisconnected={(id) => {
          if (shown?.connection === id) setShown(null);
        }}
      />
      {!shown ? (
        <main className="main placeholder">
          <p className="muted">
            Click a file in the file browser to see what is inside it. HDF5: groups, datasets, links, attributes and the
            values of small datasets (large datasets are described, not read). JSON: a collapsible tree. Text, log, CSV
            and Markdown: the text.
          </p>
        </main>
      ) : shown.kind === "hdf5" ? (
        <Hdf5View key={key} tree={shown.tree} name={shown.name} />
      ) : shown.kind === "json" ? (
        <JsonView key={key} file={shown.text} name={shown.name} />
      ) : (
        <TextView key={key} file={shown.text} name={shown.name} />
      )}
    </div>
  );
}
