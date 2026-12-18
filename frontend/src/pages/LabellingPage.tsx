// Labelling: paint segmentation labels on xy slices of reconstructed series (OME-Zarr stores, local or on a
// connection). Tick one or more .zarr stores and Open; choose the time step and slice, a class and a tool, paint,
// Save. Masks are saved into the stores themselves ("labels/<label set>" in each store, one file per slice), so ML
// code reads volume and labels from one place. Classes (names, colours, locks) are saved as soon as they change.
//
// Auto-label (pre-annotation by thresholds) and cleanup: see AutoLabelPanel.
//
// Keys: B brush, E eraser, P polygon, F fill, W wand, V pan (Space held, or middle-button drag: pan whatever the
// tool), [ ] brush size, 1-9 class, H labels
// on/off, Enter close polygon / apply wand, Escape cancel, Backspace last polygon point, Ctrl+Z / Ctrl+Y undo/redo,
// Ctrl+S save.

import type OpenSeadragon from "openseadragon";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  api,
  DEFAULT_TONE,
  type Display,
  type Operation,
  readLabelSlice,
  type VolumeInfo,
  volumeRegion,
  writeLabelSlice,
} from "../api";
import { AutoLabelPanel } from "../AutoLabelPanel";
import { DisplayPanel } from "../DisplayPanel";
import { FileBrowser, type FileSelection } from "../FileBrowser";
import { formatValue } from "../format";
import { IndexSlider } from "../IndexSlider";
import { InfoBubble } from "../InfoBubble";
import { LabelOverlay, type OverlayState, type Tool } from "../LabelOverlay";
import { CLASS_COLOURS, hexColour, type LabelClass, type LabelsInfo, type Mask, parseHex } from "../labels";
import { SaveSlice } from "../SaveSlice";
import { useShell } from "../Shell";
import { type View, Viewer } from "../Viewer";

const TOOLS: { value: Tool; label: string; key: string; title: string }[] = [
  { value: "pan", label: "Pan", key: "v", title: "Move and zoom only (or hold Space with any tool)" },
  { value: "brush", label: "Brush", key: "b", title: "Paint the active class (drag)" },
  { value: "eraser", label: "Eraser", key: "e", title: "Remove labels (drag)" },
  { value: "polygon", label: "Polygon", key: "p", title: "Click points; double-click or Enter fills the polygon" },
  { value: "fill", label: "Fill", key: "f", title: "Click: fill the connected area of similar values" },
  {
    value: "wand",
    label: "Wand",
    key: "w",
    title: "Click: select the connected area of similar values; Enter applies",
  },
];
const LABEL_SET = "manual";
const CLASS_SAVE_DELAY_MS = 400;

interface History {
  undo: number;
  redo: number;
  pending: string | null;
}

export function LabellingPage() {
  const { info, track, showError, clearError, setPageBusy } = useShell();
  const [volume, setVolume] = useState<VolumeInfo | null>(null);
  const [time, setTime] = useState(0);
  const [z, setZ] = useState(0);
  const [display, setDisplay] = useState<Display>({
    vmin: 0,
    vmax: 1,
    cmap: "grey",
    format: "png",
    tone: DEFAULT_TONE,
  });
  const [operations, setOperations] = useState<Operation[]>([]);
  const [shown, setShown] = useState<View | null>(null);
  const [labels, setLabels] = useState<LabelsInfo | null>(null);
  const [classes, setClasses] = useState<LabelClass[]>([]);
  const [activeIndex, setActiveIndex] = useState<number | null>(null);
  const [tool, setTool] = useState<Tool>("brush");
  const [radius, setRadius] = useState(8);
  const [tolerance, setTolerance] = useState(5); // % of the contrast window
  const [eraseActiveOnly, setEraseActiveOnly] = useState(false);
  const [visible, setVisible] = useState(true);
  const [opacity, setOpacity] = useState(0.5);
  const [panning, setPanning] = useState(false);
  const [maskReady, setMaskReady] = useState<string | null>(null); // "t,z" of the mask being edited
  const [dirty, setDirty] = useState(false);
  const [history, setHistory] = useState<History>({ undo: 0, redo: 0, pending: null });
  const [osd, setOsd] = useState<OpenSeadragon.Viewer | null>(null);
  const [removing, setRemoving] = useState<{ index: number; replaceWith: number } | null>(null);
  const overlay = useRef<LabelOverlay | null>(null);
  const mask = useRef<Mask | null>(null);
  const openId = useRef<string | null>(null);
  const classTimer = useRef<number | null>(null);
  const classSave = useRef<Promise<unknown>>(Promise.resolve());
  const dropAutoPreview = useRef<() => void>(() => undefined); // the auto-label panel registers its "drop preview"

  useEffect(() => {
    void track("Loading operations", api.operations()).then((result) => result && setOperations(result));
  }, [track]);

  // Leaving the page: close the volume and clear the loading label. Unsaved edits: the browser asks on reload/close.
  useEffect(() => {
    openId.current = volume?.id ?? null;
  }, [volume]);
  useEffect(
    () => () => {
      if (openId.current) void api.closeVolume(openId.current).catch(() => undefined);
      setPageBusy(null);
    },
    [setPageBusy],
  );
  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  const applyLabels = useCallback((next: LabelsInfo) => {
    setLabels(next);
    setClasses(next.classes);
    setActiveIndex((a) => (next.classes.some((c) => c.index === a) ? a : (next.classes[0]?.index ?? null)));
  }, []);

  const open = useCallback(
    async (selection: FileSelection) => {
      if (dirty && !window.confirm("The slice has unsaved labels. Open other stores and drop them?")) return;
      const opened = await track(`Opening ${selection.label}`, api.openVolume(selection.paths, selection.connection));
      if (!opened) return;
      const middle = Math.floor(opened.shape[1]! / 2);
      const [stats, set] = await Promise.all([
        track("Reading the middle slice", api.stats(opened.planes.xy.id, [0, middle])),
        track("Reading the labels", api.labels(opened.id, LABEL_SET)),
      ]);
      if (!stats || !set) return void api.closeVolume(opened.id).catch(() => undefined);
      if (volume) void api.closeVolume(volume.id).catch(() => undefined);
      setVolume(opened);
      setTime(0);
      setZ(middle);
      setDirty(false);
      applyLabels(set);
      setDisplay((d) => ({ ...d, vmin: stats.low, vmax: stats.high }));
      clearError();
    },
    [volume, dirty, track, clearError, applyLabels],
  );

  /** Go to another slice, after asking if the current one has unsaved labels. */
  const goTo = (t: number, slice: number) => {
    if (t === time && slice === z) return;
    if (dirty && !window.confirm(`Slice z ${z} has unsaved labels. Drop them?`)) return;
    setDirty(false);
    setTime(t);
    setZ(slice);
  };

  // Load the slice's saved mask (or an empty one) whenever the slice changes.
  useEffect(() => {
    if (!volume) return;
    const [, , height, width] = volume.shape as [number, number, number, number];
    const key = `${time},${z}`;
    const controller = new AbortController();
    setMaskReady(null);
    overlay.current?.setMask(null);
    void track(
      `Loading the labels of slice ${z}`,
      readLabelSlice(volume.id, LABEL_SET, time, z, controller.signal).then((data) => {
        if (controller.signal.aborted) return;
        if (data && data.length !== width * height) throw new Error("The saved mask has the wrong size.");
        mask.current = { width, height, data: data ?? new Uint8Array(width * height) };
        overlay.current?.setMask(mask.current);
        setMaskReady(key);
      }),
    );
    return () => controller.abort();
  }, [volume, time, z, track]);

  const active = classes.find((c) => c.index === activeIndex) ?? null;
  const overlayState: OverlayState = useMemo(
    () => ({ tool, radius, classes, active, eraseActiveOnly, visible, opacity, panning }),
    [tool, radius, classes, active, eraseActiveOnly, visible, opacity, panning],
  );
  const stateRef = useRef(overlayState);
  stateRef.current = overlayState;
  const regionRef = useRef<(row: number, column: number) => Promise<Uint8Array>>(() => Promise.reject());
  regionRef.current = (row, column) =>
    volume
      ? volumeRegion(volume.id, { time, z, row, column, tolerance: ((display.vmax - display.vmin) * tolerance) / 100 })
      : Promise.reject(new Error("No volume open."));

  // The drawing layer lives as long as the viewer.
  useEffect(() => {
    if (!osd) return;
    const layer = new LabelOverlay(
      osd,
      {
        onEdit: () => setDirty(true),
        onHistory: (undo, redo, pending) => setHistory({ undo, redo, pending }),
        region: (row, column) => regionRef.current(row, column),
        onPreviewCommitted: () => dropAutoPreview.current(),
        onError: showError,
      },
      stateRef.current,
    );
    overlay.current = layer;
    if (mask.current) layer.setMask(mask.current);
    return () => {
      layer.destroy();
      overlay.current = null;
    };
  }, [osd, showError]);
  useEffect(() => overlay.current?.setState(overlayState), [overlayState]);

  // Classes: shown at once, saved shortly after the last change (one request for a burst of edits).
  const changeClasses = (next: LabelClass[]) => {
    if (!volume) return;
    setClasses(next);
    if (classTimer.current !== null) window.clearTimeout(classTimer.current);
    const id = volume.id;
    classTimer.current = window.setTimeout(() => {
      classTimer.current = null;
      classSave.current = track("Saving the classes", api.setLabelClasses(id, LABEL_SET, next)).then((saved) => {
        if (saved) setLabels(saved);
        else void api.labels(id, LABEL_SET).then(applyLabels, () => undefined); // refused: show what is stored
      });
    }, CLASS_SAVE_DELAY_MS);
  };
  const flushClasses = async () => {
    if (classTimer.current !== null && volume) {
      window.clearTimeout(classTimer.current);
      classTimer.current = null;
      classSave.current = track("Saving the classes", api.setLabelClasses(volume.id, LABEL_SET, classes)).then(
        (saved) => saved && setLabels(saved),
      );
    }
    await classSave.current;
  };
  const addClass = () => {
    const index = Math.max(0, ...classes.map((c) => c.index), ...(labels?.classes ?? []).map((c) => c.index)) + 1;
    if (index > 255) return showError("At most 255 classes.");
    const [r, g, b] = CLASS_COLOURS[(index - 1) % CLASS_COLOURS.length]!;
    changeClasses([...classes, { index, name: `class ${index}`, colour: [r, g, b, 255], locked: false }]);
    setActiveIndex(index);
  };
  const editClass = (index: number, change: Partial<LabelClass>) =>
    changeClasses(classes.map((c) => (c.index === index ? { ...c, ...change } : c)));

  const removeClass = async () => {
    if (!volume || !removing) return;
    const { index, replaceWith } = removing;
    const name = classes.find((c) => c.index === index)?.name ?? String(index);
    await flushClasses();
    const result = await track(
      `Removing class '${name}' from the saved slices`,
      api.removeLabelClass(volume.id, LABEL_SET, index, replaceWith),
    );
    if (!result) return;
    setRemoving(null);
    applyLabels(result);
    const wasDirty = dirty;
    overlay.current?.replaceValue(index, replaceWith); // the open slice too (its unsaved edits stay unsaved)
    if (!wasDirty) setDirty(false); // the server already rewrote its saved copy the same way
  };

  const isLabelled = labels?.labelled.some(([t, s]) => t === time && s === z) ?? false;
  const save = async () => {
    if (!volume || !mask.current || maskReady !== `${time},${z}`) return;
    await flushClasses();
    const empty = !mask.current.data.some((v) => v !== 0);
    if (empty && !isLabelled) return setDirty(false);
    const saved = await track(
      `Saving the labels of slice ${z}`,
      empty
        ? api.clearLabelSlice(volume.id, LABEL_SET, time, z)
        : writeLabelSlice(volume.id, LABEL_SET, time, z, mask.current.data),
    );
    if (saved) {
      setLabels(saved);
      setDirty(false);
    }
  };

  // Keyboard shortcuts (not while typing in a field).
  const keyActions = useRef<(event: KeyboardEvent, down: boolean) => void>(() => undefined);
  keyActions.current = (event, down) => {
    const target = event.target as HTMLElement | null;
    if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) return;
    if (event.key === " ") {
      event.preventDefault();
      setPanning(down);
      return;
    }
    if (!down) return;
    const key = event.key.toLowerCase();
    const layer = overlay.current;
    if (event.ctrlKey || event.metaKey) {
      if (key === "z" && !event.shiftKey) layer?.undo();
      else if (key === "y" || (key === "z" && event.shiftKey)) layer?.redo();
      else if (key === "s") void save();
      else return;
      event.preventDefault();
      return;
    }
    const chosen = TOOLS.find((t) => t.key === key);
    if (chosen) setTool(chosen.value);
    else if (key === "h") setVisible((v) => !v);
    else if (key === "[") setRadius((r) => Math.max(0, r - 1));
    else if (key === "]") setRadius((r) => Math.min(200, r + 1));
    else if (key === "enter") layer?.commit();
    else if (key === "escape") layer?.cancel();
    else if (key === "backspace") layer?.removeVertex();
    else if (/^[1-9]$/.test(key) && classes[Number(key) - 1]) setActiveIndex(classes[Number(key) - 1]!.index);
    else return;
    event.preventDefault();
  };
  useEffect(() => {
    const down = (e: KeyboardEvent) => keyActions.current(e, true);
    const up = (e: KeyboardEvent) => keyActions.current(e, false);
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, []);

  const view: View | null = useMemo(
    () => volume && { dataset: volume.planes.xy, frame: [time, z], display, processing: null },
    [volume, time, z, display],
  );
  const autoContrast = async (mode: "auto" | "full") => {
    if (!volume) return;
    const stats = await track("Computing contrast", api.stats(volume.planes.xy.id, [time, z]));
    if (stats)
      setDisplay((d) => ({
        ...d,
        ...(mode === "auto" ? { vmin: stats.low, vmax: stats.high } : { vmin: stats.min, vmax: stats.max }),
      }));
  };
  const showPreview = useCallback((preview: Uint8Array | null) => overlay.current?.setPreview(preview), []);
  const applyMask = useCallback(
    (result: Uint8Array, keepZeros: boolean) => overlay.current?.applyMask(result, keepZeros),
    [],
  );
  const toneOperation = operations.find((op) => op.name === "tone");
  const um = volume?.voxel_size_um ?? 0;
  const ready = maskReady === `${time},${z}`;

  return (
    <div className="page">
      <FileBrowser
        track={track}
        onOpen={() => undefined}
        onOpenVolumes={(selection) => void open(selection)}
        openTitle="Open the ticked stores as one series to label (by tomogram number)."
        opened={null}
        onDisconnected={() => {
          setVolume(null);
          setDirty(false);
        }}
      />
      <main className="main">
        {volume ? (
          <Viewer
            view={view}
            onShown={setShown}
            onLoading={(label) => setPageBusy(label)}
            onPreview={() => undefined}
            onError={showError}
            onViewer={setOsd}
          />
        ) : (
          <div className="viewer">
            <div className="viewer-empty">Tick reconstructed .zarr stores in the browser on the left, then Open.</div>
          </div>
        )}
        {volume && (
          <div className="slider">
            <IndexSlider
              label="z"
              value={z}
              max={volume.shape[1]! - 1}
              note={`${formatValue(z * um)} µm${isLabelled ? " · labelled" : ""}`}
              onChange={(v) => goTo(time, v)}
            />
            <IndexSlider
              label="time"
              value={time}
              max={volume.shape[0]! - 1}
              note={`tomogram ${volume.tomograms[time]}`}
              onChange={(v) => goTo(v, z)}
            />
          </div>
        )}
      </main>
      <aside className="side">
        {volume ? (
          <div className="panel">
            <h3>
              Tools
              <InfoBubble title="Tools">
                Pick a class, then paint it onto the slice. Brush and Eraser paint while you drag; Polygon, Fill and
                Wand act on clicks. Switch tool with its shortcut key (Pan V, Brush B, Eraser E, Polygon P, Fill F, Wand
                W). To move the image at any time, hold the middle mouse button (wheel click) and drag, or hold Space.
                Auto-label is only a starting point — the moment you brush, fill or draw on it, it turns into normal,
                editable labels you can correct.
              </InfoBubble>
            </h3>
            <div className="label-tools">
              {TOOLS.map((t) => (
                <button
                  key={t.value}
                  className={tool === t.value ? "primary" : ""}
                  title={`${t.title} (shortcut: ${t.key.toUpperCase()})`}
                  onClick={() => setTool(t.value)}
                >
                  {t.label} <kbd className="key-hint">{t.key.toUpperCase()}</kbd>
                </button>
              ))}
            </div>
            {(tool === "brush" || tool === "eraser") && (
              <label className="label-row" title="Brush radius in pixels ([ and ] keys)">
                Size
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={radius}
                  onChange={(e) => setRadius(Number(e.target.value))}
                />
                <span>{radius} px</span>
              </label>
            )}
            {tool === "eraser" && (
              <label className="label-row" title="Off: erase every unlocked class">
                <input
                  type="checkbox"
                  checked={eraseActiveOnly}
                  onChange={(e) => setEraseActiveOnly(e.target.checked)}
                />
                Erase only the active class
              </label>
            )}
            {(tool === "fill" || tool === "wand") && (
              <label
                className="label-row"
                title="Largest difference from the clicked pixel, in % of the contrast window"
              >
                Tolerance
                <input
                  type="range"
                  min={0}
                  max={50}
                  step={0.5}
                  value={tolerance}
                  onChange={(e) => setTolerance(Number(e.target.value))}
                />
                <span>{tolerance} %</span>
              </label>
            )}
            {history.pending && <p className="label-pending">{history.pending}</p>}
            <div className="label-actions">
              <button disabled={!history.undo} onClick={() => overlay.current?.undo()} title="Undo (Ctrl+Z)">
                Undo
              </button>
              <button disabled={!history.redo} onClick={() => overlay.current?.redo()} title="Redo (Ctrl+Y)">
                Redo
              </button>
              <button
                onClick={() => overlay.current?.clearAll()}
                disabled={!ready}
                title="Remove every unlocked label of this slice (undo brings them back; Save makes it final)"
              >
                Clear slice
              </button>
              <button
                className="primary"
                disabled={!ready || !dirty}
                onClick={() => void save()}
                title="Save this slice's labels into the store (Ctrl+S)"
              >
                {dirty ? "Save" : "Saved"}
              </button>
            </div>
            <label className="label-row" title="Show the labels, preview and selection over the image (H: on/off)">
              <input type="checkbox" checked={visible} onChange={(e) => setVisible(e.target.checked)} />
              Show labels (H)
              <input
                type="range"
                min={0.05}
                max={1}
                step={0.05}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                title="Opacity"
              />
            </label>

            <h3>
              Classes
              <InfoBubble title="Classes">
                The materials you label (e.g. pore, Al, liquid). Each has a colour and a value stored in the mask. The
                highlighted class is the active one that tools paint; press 1–9 to switch. Lock a class to protect its
                pixels from every tool.
              </InfoBubble>
            </h3>
            <ul className="label-classes">
              {classes.map((c, i) => (
                <li
                  key={c.index}
                  className={c.index === activeIndex ? "active" : ""}
                  onClick={() => setActiveIndex(c.index)}
                  title={`Value ${c.index} in the masks${i < 9 ? ` (key ${i + 1})` : ""}`}
                >
                  <input
                    type="color"
                    value={hexColour(c.colour)}
                    onChange={(e) => editClass(c.index, { colour: [...parseHex(e.target.value), 255] })}
                  />
                  <ClassName value={c.name} onCommit={(name) => editClass(c.index, { name })} />
                  <button
                    className={c.locked ? "primary" : ""}
                    onClick={(e) => {
                      e.stopPropagation();
                      editClass(c.index, { locked: !c.locked });
                    }}
                    title={
                      c.locked ? "Locked: its pixels can't be changed. Click to unlock." : "Lock: protect its pixels"
                    }
                  >
                    {c.locked ? "Locked" : "Lock"}
                  </button>
                  <button
                    disabled={c.locked}
                    onClick={(e) => {
                      e.stopPropagation();
                      setRemoving({ index: c.index, replaceWith: 0 });
                    }}
                    title={
                      c.locked ? "Unlock the class to remove it" : "Remove the class (asks what its pixels become)"
                    }
                  >
                    ×
                  </button>
                </li>
              ))}
            </ul>
            {removing && (
              <div className="label-remove">
                <span>
                  Remove '{classes.find((c) => c.index === removing.index)?.name}'? Its pixels, in every saved slice and
                  this one, become
                </span>
                <select
                  value={removing.replaceWith}
                  onChange={(e) => setRemoving({ ...removing, replaceWith: Number(e.target.value) })}
                >
                  <option value={0}>not labelled</option>
                  {classes
                    .filter((c) => c.index !== removing.index)
                    .map((c) => (
                      <option key={c.index} value={c.index}>
                        {c.name} (merge)
                      </option>
                    ))}
                </select>
                <div className="label-actions">
                  <button className="primary" onClick={() => void removeClass()}>
                    Remove
                  </button>
                  <button onClick={() => setRemoving(null)}>Cancel</button>
                </div>
              </div>
            )}
            <button onClick={addClass} title="A new class (its value in the masks is never reused)">
              Add class
            </button>

            <AutoLabelPanel
              volumeId={volume.id}
              time={time}
              z={z}
              classes={classes}
              vmin={display.vmin}
              vmax={display.vmax}
              mask={() => (ready && mask.current ? mask.current.data : null)}
              track={track}
              onPreview={showPreview}
              onApply={applyMask}
              commitRef={dropAutoPreview}
            />

            <h3>
              Labelled slices ({labels?.labelled.length ?? 0})
              <InfoBubble title="Labelled slices">
                Slices (tomogram and z) that already have labels saved in this store. Click one to jump to it. Save
                writes the current slice here.
              </InfoBubble>
            </h3>
            <div className="label-slices">
              {(labels?.labelled ?? []).map(([t, s]) => (
                <button
                  key={`${t},${s}`}
                  className={t === time && s === z ? "primary" : ""}
                  onClick={() => goTo(t, s)}
                  title={`Tomogram ${volume.tomograms[t]}, z ${s}`}
                >
                  t{volume.tomograms[t]} z{s}
                </button>
              ))}
            </div>

            <DisplayPanel
              dataset={volume.planes.xy}
              display={display}
              processed={false}
              colormaps={info?.colormaps ?? ["grey"]}
              rangeJob={null}
              histogramSource={shown ? { datasetId: shown.dataset.id, frame: shown.frame } : null}
              toneParams={(toneOperation?.params ?? []).filter((p) => p.name !== "black" && p.name !== "white")}
              onDisplay={setDisplay}
              onAutoContrast={(mode) => void autoContrast(mode)}
            >
              <SaveSlice
                name={volume.planes.xy.name}
                image={
                  shown && shown.dataset.id === volume.planes.xy.id
                    ? { datasetId: volume.planes.xy.id, frame: shown.frame, display }
                    : null
                }
                mask={{ volumeId: volume.id, mask: () => (ready && mask.current ? mask.current.data : null) }}
                onError={showError}
              />
              <h3>Store</h3>
              <dl className="volume-info">
                <dt>Stores</dt>
                <dd>{volume.paths.map((p) => p.split("/").pop()).join(", ")}</dd>
                <dt>Label set</dt>
                <dd>labels/{LABEL_SET}</dd>
              </dl>
            </DisplayPanel>
          </div>
        ) : (
          <div className="panel muted">No volume open.</div>
        )}
      </aside>
    </div>
  );
}

/** A class name field that saves on Enter or when it loses focus. */
function ClassName({ value, onCommit }: { value: string; onCommit: (value: string) => void }) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  const commit = () => {
    const name = text.trim();
    if (name && name !== value) onCommit(name);
    else setText(value);
  };
  return (
    <input
      type="text"
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
      onClick={(e) => e.stopPropagation()}
    />
  );
}
