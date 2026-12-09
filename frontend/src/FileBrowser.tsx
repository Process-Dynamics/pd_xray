// Folder browser within the server's allowed roots and this browser's remote connections (NAS, S3). Opens local
// files, file sequences and HDF5 datasets, and copies files and folders anywhere. With `onOpenFiles` (tomography),
// HDF5 files are ticked and opened together instead; with `onOpenVolumes` (volume viewer), .zarr folders are; with `onPickFile` (File contents page, choosing a file), clicking one only reports it.
// The panel is resizable (drag its right edge).

import { type PointerEvent, useCallback, useEffect, useState } from "react";

import {
  api,
  type Connection,
  type FileEntry,
  type Hdf5Dataset,
  type Listing,
  type Location,
  type OpenOptions,
} from "./api";
import { ConnectionDialog } from "./ConnectionDialog";
import { CopyDialog } from "./CopyDialog";
import { formatBytes } from "./format";

export interface OpenRequest extends OpenOptions {
  path: string; // on a connection: from its root
  label: string;
}

/** HDF5 files chosen together (tomography: one file per time step), in natural name order. */
export interface FileSelection {
  paths: string[]; // on a connection: from its root
  connection?: string;
  label: string;
}

interface Props {
  track: <T>(label: string, work: Promise<T>) => Promise<T | undefined>;
  onOpen: (request: OpenRequest) => void;
  /** The open dataset's path and connection, to highlight it. */
  opened: { path: string; connection?: string } | null;
  /** A connection was closed; the server has closed the datasets read through it. */
  onDisconnected: (connectionId: string) => void;
  /** Tomography mode: HDF5 files get a tick box; clicking one or "Open" calls this. Other files can't be opened. */
  onOpenFiles?: (selection: FileSelection) => void;
  /** Volume viewer mode: .zarr folders (reconstructed stores) get a tick box; clicking one or "Open" calls this.
   * Files can't be opened. */
  onOpenVolumes?: (selection: FileSelection) => void;
  /** File contents page, choosing a file: clicking a file calls this (nothing is opened). Only HDF5 files, or
   * those `pickable` accepts, can be clicked. */
  onPickFile?: (file: { path: string; connection?: string; name: string }) => void;
  pickable?: (name: string) => boolean;
  /** Tomography mode: text and tooltip of the selection bar's button (default "Open"). */
  openLabel?: string;
  openTitle?: string;
}

const MAX_ROWS = 2000; // keep huge folders responsive; the filter finds the rest
const HDF5 = /\.(h5|hdf5|hdf|nxs)$/i;
const ZARR = /\.zarr$/i;
const WIDTH_KEY = "pd-xray.browser-width";
const DEFAULT_WIDTH = 300;
const byName = (a: string, b: string) => a.localeCompare(b, undefined, { numeric: true }); // t_2 before t_10

/** Sets the browser column width (CSS variable used by every page's grid). */
function applyWidth(width: number) {
  document.documentElement.style.setProperty("--browser-width", `${width}px`);
}

try {
  const saved = Number(window.localStorage.getItem(WIDTH_KEY));
  if (saved > 0) applyWidth(saved);
} catch {
  // storage unavailable: default width
}

/** Drag the browser's right edge to resize it; double-click resets. The width is remembered in this browser. */
function ResizeHandle() {
  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    const handle = event.currentTarget;
    const left = handle.parentElement!.getBoundingClientRect().left;
    handle.setPointerCapture(event.pointerId);
    let width = DEFAULT_WIDTH;
    const move = (e: globalThis.PointerEvent) => {
      width = Math.round(Math.min(Math.max(e.clientX - left, 200), window.innerWidth * 0.7));
      applyWidth(width);
    };
    const up = () => {
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", up);
      try {
        window.localStorage.setItem(WIDTH_KEY, String(width));
      } catch {
        // not remembered
      }
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", up);
  };
  const reset = () => {
    applyWidth(DEFAULT_WIDTH);
    try {
      window.localStorage.removeItem(WIDTH_KEY);
    } catch {
      // nothing stored
    }
  };
  return (
    <div
      className="browser-resize"
      onPointerDown={onPointerDown}
      onDoubleClick={reset}
      title="Drag to resize; double-click to reset"
    />
  );
}

export function FileBrowser({
  track,
  onOpen,
  opened,
  onDisconnected,
  onOpenFiles,
  onOpenVolumes,
  onPickFile,
  pickable,
  openLabel,
  openTitle,
}: Props) {
  const [listing, setListing] = useState<Listing | null>(null);
  const [filter, setFilter] = useState("");
  const [picker, setPicker] = useState<{ path: string; datasets: Hdf5Dataset[] } | null>(null);
  const [connections, setConnections] = useState<Connection[]>([]);
  const [remote, setRemote] = useState<Connection | null>(null); // connection being browsed
  const [adding, setAdding] = useState(false);
  const [copying, setCopying] = useState<{ source: Location; name: string } | null>(null);
  const [ticked, setTicked] = useState<Set<string>>(new Set()); // tomography: HDF5 files chosen in this folder
  const [lastTicked, setLastTicked] = useState<string | null>(null); // for Shift-click ranges

  const show = useCallback((result: Listing | undefined, connection: Connection | null) => {
    if (!result) return;
    setListing(result);
    setRemote(connection);
    setFilter("");
    setPicker(null);
    setTicked(new Set());
    setLastTicked(null);
  }, []);

  /** Local folder, or the top level (allowed folders and connections) for null. */
  const go = useCallback(
    async (path: string | null) => {
      if (path === null) void track("Listing connections", api.connections()).then((c) => c && setConnections(c));
      show(await track("Listing folder", api.list(path)), null);
    },
    [track, show],
  );

  const goRemote = async (connection: Connection, path: string) =>
    show(await track(`Listing ${connection.name}`, api.listRemote(connection.id, path)), connection);

  const up = () => {
    if (remote && listing?.parent != null) void goRemote(remote, listing.parent);
    else void go(remote ? null : (listing?.parent ?? null));
  };

  const copy = async (destination: Location, overwrite: boolean, verify: boolean) => {
    if (!copying) return;
    setCopying(null);
    await track(`Starting copy of ${copying.name}`, api.copy(copying.source, destination, overwrite, verify));
  };
  /** Opens the copy dialog for `path` in the folder shown. */
  const startCopy = (path: string, name: string) =>
    setCopying({ source: { connection: remote?.id ?? null, path }, name });

  const disconnect = async (connection: Connection) => {
    await track(`Disconnecting ${connection.name}`, api.disconnect(connection.id));
    setConnections((list) => list.filter((c) => c.id !== connection.id));
    onDisconnected(connection.id);
  };

  useEffect(() => {
    void go(null);
  }, [go]);

  const openFile = async (path: string, name: string) => {
    const connection = remote?.id;
    const inspection = await track(`Inspecting ${name}`, api.inspect(path, connection));
    if (!inspection) return;
    if (inspection.format !== "hdf5") return onOpen({ path, connection, label: name });
    const images = inspection.datasets.filter((d) => d.is_image);
    if (images.length === 1) {
      return onOpen({ path, connection, dataset: images[0]!.name, label: `${name}:${images[0]!.name}` });
    }
    setPicker({ path, datasets: inspection.datasets });
  };
  /** Whether `path` in the folder shown is the open dataset (remote dataset paths start with "/"). */
  const isOpen = (path: string) =>
    opened !== null &&
    (remote
      ? opened.connection === remote.id && opened.path === `/${path}`
      : !opened.connection && opened.path === path);

  const needle = filter.trim().toLowerCase();
  const entries = (listing?.entries ?? []).filter((e) => e.name.toLowerCase().includes(needle));
  const sequences =
    onOpenFiles || onOpenVolumes || onPickFile
      ? []
      : (listing?.sequences ?? []).filter((s) => s.pattern.toLowerCase().includes(needle));
  /** Entries opened together (ticked): HDF5 files (tomography) or .zarr folders (volumes). */
  const selectable = (e: FileEntry) =>
    onOpenFiles
      ? e.kind === "file" && HDF5.test(e.name)
      : onOpenVolumes !== undefined && e.kind === "dir" && ZARR.test(e.name);
  const onSelection = onOpenFiles ?? onOpenVolumes;
  const selectableEntries = entries.filter(selectable);
  const selectionNoun = onOpenFiles ? "HDF5" : "stores";

  /** Tick or untick a file; with Shift, everything from the last ticked file to this one (in the list shown). */
  const tick = (path: string, on: boolean, range: boolean) => {
    const next = new Set(ticked);
    const paths = selectableEntries.map((e) => e.path);
    const [a, b] = [paths.indexOf(lastTicked ?? ""), paths.indexOf(path)];
    for (const p of range && a >= 0 ? paths.slice(Math.min(a, b), Math.max(a, b) + 1) : [path]) {
      if (on) next.add(p);
      else next.delete(p);
    }
    setTicked(next);
    setLastTicked(path);
  };
  const openTicked = (paths: string[]) => {
    const sorted = [...paths].sort((a, b) => byName(name(a), name(b)));
    const label = sorted.length === 1 ? name(sorted[0]!) : `${sorted.length} files in ${name(listing?.path || "")}`;
    onSelection?.({ paths: sorted, connection: remote?.id, label });
  };
  const name = (path: string) => path.split("/").pop() ?? path;
  const top = !remote && listing?.path == null;
  const where = remote ? `${remote.name}: /${listing?.path ?? ""}` : (listing?.path ?? "Allowed folders");

  return (
    <div className="browser">
      <ResizeHandle />
      <div className="browser-path" title={remote ? `${where}\n${remote.url}` : where}>
        <button disabled={top} onClick={up} title="Up one folder">
          ↑
        </button>
        <span>
          <bdi>{where}</bdi>
        </span>
        {listing && !top && (
          <button
            onClick={() => startCopy(listing.path ?? "", name(listing.path || remote!.name))}
            title="Copy this folder to…"
          >
            ⧉
          </button>
        )}
      </div>
      <input
        className="browser-filter"
        placeholder="Filter"
        value={filter}
        onChange={(e) => setFilter(e.target.value)}
        spellCheck={false}
      />
      {picker && (
        <div className="browser-picker">
          <div className="browser-picker-title">
            Choose a dataset in {name(picker.path)}
            <button onClick={() => setPicker(null)} title="Close">
              ×
            </button>
          </div>
          {picker.datasets.length === 0 && <div className="muted">No datasets in this file.</div>}
          {picker.datasets.map((d) => (
            <button
              key={d.name}
              className="row"
              disabled={!d.is_image}
              title={d.warnings.join("\n") || undefined}
              onClick={() =>
                onOpen({
                  path: picker.path,
                  connection: remote?.id,
                  dataset: d.name,
                  label: `${name(picker.path)}:${d.name}`,
                })
              }
            >
              <span className="row-name">{d.name}</span>
              <span className="row-meta">
                {d.shape.join("×")} {d.dtype}
                {d.warnings.length > 0 && " ⚠"}
              </span>
            </button>
          ))}
        </div>
      )}
      {onSelection && selectableEntries.length > 0 && (
        <div className="browser-selection">
          <span>
            {ticked.size} of {selectableEntries.length} {selectionNoun} ticked
          </span>
          <button
            onClick={() => setTicked(new Set(selectableEntries.map((e) => e.path)))}
            title={`Tick every ${onOpenFiles ? "HDF5 file" : "store"} shown`}
          >
            All
          </button>
          <button disabled={ticked.size === 0} onClick={() => setTicked(new Set())}>
            None
          </button>
          <button
            className="primary"
            disabled={ticked.size === 0}
            onClick={() => openTicked([...ticked])}
            title={openTitle ?? "Open the ticked files, in name order. Each file is read only when it is needed."}
          >
            {openLabel ?? "Open"}
          </button>
        </div>
      )}
      <div className="browser-list">
        {top &&
          connections.map((c) => (
            <div key={c.id} className="connection-row">
              <button className="row" onClick={() => void goRemote(c, "")} title={c.url}>
                <span className="row-name">🔌 {c.name}</span>
                <span className="row-meta">{c.kind === "sftp" ? "NAS" : "S3"}</span>
              </button>
              <button onClick={() => void disconnect(c)} title="Disconnect">
                ×
              </button>
            </div>
          ))}
        {top && (
          <button className="row add-connection" onClick={() => setAdding(true)}>
            <span className="row-name">+ Add connection (NAS or S3)</span>
          </button>
        )}
        {sequences.map((s) => (
          <button
            key={s.pattern}
            className="row row-sequence"
            title={`Open the ${s.count} files matching ${s.pattern} as one dataset`}
            onClick={() =>
              onOpen({ path: listing!.path ?? "", connection: remote?.id, pattern: s.pattern, label: s.pattern })
            }
          >
            <span className="row-name">▦ {s.pattern}</span>
            <span className="row-meta">{s.count} files</span>
          </button>
        ))}
        {entries.slice(0, MAX_ROWS).map((e) => {
          const row =
            e.kind === "dir" && onOpenVolumes && selectable(e) ? (
              <button
                key={e.path}
                className="row"
                title={`Open ${e.name} (reconstructed volume)` + (remote ? `\nRead from ${remote.name} as needed` : "")}
                onClick={() => openTicked([e.path])}
              >
                <span className="row-name">🧊 {e.name}</span>
              </button>
            ) : e.kind === "dir" ? (
              <button
                key={e.path}
                className="row"
                onClick={() => void (remote ? goRemote(remote, e.path) : go(e.path))}
              >
                <span className="row-name">📁 {e.name}</span>
              </button>
            ) : (
              <button
                key={e.path}
                className={`row ${isOpen(e.path) ? "row-open" : ""}`}
                disabled={
                  onPickFile
                    ? !(pickable ?? ((fileName: string) => HDF5.test(fileName)))(e.name)
                    : onOpenFiles
                      ? !HDF5.test(e.name)
                      : onOpenVolumes
                        ? true
                        : !e.openable
                }
                title={e.name + (remote ? `\nRead from ${remote.name} as needed (not copied)` : "")}
                onClick={() =>
                  onPickFile
                    ? onPickFile({ path: e.path, connection: remote?.id, name: e.name })
                    : onOpenFiles
                      ? openTicked([e.path])
                      : void openFile(e.path, e.name)
                }
              >
                <span className="row-name">{e.name}</span>
                <span className="row-meta">{formatBytes(e.size)}</span>
              </button>
            );
          const tickable = selectable(e);
          return (
            <div key={e.path} className="connection-row">
              {tickable && (
                <input
                  type="checkbox"
                  className="row-tick"
                  checked={ticked.has(e.path)}
                  title="Tick to open together (Shift: a range)"
                  onChange={() => undefined}
                  onClick={(event) => tick(e.path, event.currentTarget.checked, event.shiftKey)}
                />
              )}
              {row}
              <button onClick={() => startCopy(e.path, e.name)} title={`Copy ${e.name} to…`}>
                ⧉
              </button>
            </div>
          );
        })}
        {entries.length > MAX_ROWS && (
          <div className="muted">{entries.length - MAX_ROWS} more; type in the filter to find them.</div>
        )}
        {listing && entries.length === 0 && sequences.length === 0 && <div className="muted">Nothing here.</div>}
      </div>
      {copying && (
        <CopyDialog
          name={copying.name}
          onCancel={() => setCopying(null)}
          onCopy={(destination, overwrite, verify) => void copy(destination, overwrite, verify)}
        />
      )}
      {adding && (
        <ConnectionDialog
          onCancel={() => setAdding(false)}
          onConnected={(connection) => {
            setAdding(false);
            setConnections((list) => [...list, connection]);
            void goRemote(connection, "");
          }}
        />
      )}
    </div>
  );
}
