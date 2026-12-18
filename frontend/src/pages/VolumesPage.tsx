// Volumes: reconstructed series (OME-Zarr stores from `pd-xray-tomo reconstruct`). Tick one or more .zarr stores in
// the browser: their finished tomograms open as one series, ordered by tomogram number.
// Views: xy, xz, yz slices (one, or all three plus the 3D cut-away), each with its slice slider, one time slider for
// all. Tiles come from the stored resolution levels (a coarse view reads few chunks; full resolution only where
// zoomed in). On xz and yz a line marks the xy slice and can be dragged. The 3D view is rendered by the server on
// request (seconds) from a small stored level, with the current contrast.
// Resolution: Auto (the viewer picks the level for the zoom) or one pyramid level for every zoom, listed from the
// opened data (a slice that fits one tile has only full resolution).
// Side panel: layout, resolution, contrast/histogram (shared by all views), what the reconstruction recorded per time step.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  api,
  ApiError,
  type CutawayView,
  DEFAULT_TONE,
  type Display,
  fetchCutaway,
  type Operation,
  type Plane,
  PLANES,
  type VolumeInfo,
} from "../api";
import { DisplayPanel } from "../DisplayPanel";
import { FileBrowser, type FileSelection } from "../FileBrowser";
import { formatValue } from "../format";
import { IndexSlider } from "../IndexSlider";
import { SaveSlice } from "../SaveSlice";
import { useShell } from "../Shell";
import { type View, Viewer } from "../Viewer";

type Layout = Plane | "all" | "3d";
const LAYOUTS: { value: Layout; label: string; title: string }[] = [
  { value: "all", label: "All", title: "xy, xz, yz and the 3D view" },
  { value: "xy", label: "xy", title: "Horizontal slices (across z)" },
  { value: "xz", label: "xz", title: "Vertical slices across y" },
  { value: "yz", label: "yz", title: "Vertical slices across x" },
  { value: "3d", label: "3D", title: "The 3D cut-away view" },
];
const ACROSS: Record<Plane, "z" | "y" | "x"> = { xy: "z", xz: "y", yz: "x" };
const CUTAWAY_SIZE = 600;
const baseName = (path: string) => path.split("/").pop() ?? path;
/** Display name of pyramid level `level` of an image `width` x `height`: its fraction and size in pixels. */
const levelName = (level: number, width: number, height: number) =>
  `${level === 0 ? "Full" : `1/${2 ** level}`} (${Math.ceil(width / 2 ** level)} × ${Math.ceil(height / 2 ** level)})`;
const middle = (volume: VolumeInfo): Record<Plane, number> => ({
  xy: Math.floor(volume.shape[1]! / 2),
  xz: Math.floor(volume.shape[2]! / 2),
  yz: Math.floor(volume.shape[3]! / 2),
});

export function VolumesPage() {
  const { info, connected, track, showError, clearError, setPageBusy } = useShell();
  const [volume, setVolume] = useState<VolumeInfo | null>(null);
  const [connection, setConnection] = useState<string | undefined>(undefined);
  const [layout, setLayout] = useState<Layout>("all");
  const [level, setLevel] = useState<number | null>(null); // null: by zoom
  const [time, setTime] = useState(0);
  const [position, setPosition] = useState<Record<Plane, number>>({ xy: 0, xz: 0, yz: 0 });
  const [display, setDisplay] = useState<Display>({
    vmin: 0,
    vmax: 1,
    cmap: "grey",
    format: "png",
    tone: DEFAULT_TONE,
  });
  const [shown, setShown] = useState<Partial<Record<Plane, View>>>({});
  const [busy, setBusy] = useState<Partial<Record<Plane, string | null>>>({});
  const [operations, setOperations] = useState<Operation[]>([]);
  const [angles, setAngles] = useState({ elevation: 25, azimuth: -60 });
  const [cutaway, setCutaway] = useState<{ url: string; view: CutawayView } | null>(null);
  const viewerError = useRef<string | null>(null);
  const openId = useRef<string | null>(null);

  useEffect(() => {
    void track("Loading operations", api.operations()).then((result) => result && setOperations(result));
  }, [track]);

  // Leaving the page: close the volume (frees the server's cache) and clear the loading label.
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
    setPageBusy(Object.values(busy).find((label) => label) ?? null);
  }, [busy, setPageBusy]);
  useEffect(() => () => void (cutaway && URL.revokeObjectURL(cutaway.url)), [cutaway]);

  const open = useCallback(
    async (selection: FileSelection) => {
      const opened = await track(`Opening ${selection.label}`, api.openVolume(selection.paths, selection.connection));
      if (!opened) return;
      const start = middle(opened);
      const stats = await track("Reading the middle slice", api.stats(opened.planes.xy.id, [0, start.xy]));
      if (!stats) return void api.closeVolume(opened.id).catch(() => undefined);
      if (volume) void api.closeVolume(volume.id).catch(() => undefined);
      setVolume(opened);
      setConnection(selection.connection);
      setTime(0);
      setPosition(start);
      setLevel(null);
      setShown({});
      setCutaway(null);
      setDisplay((d) => ({ ...d, vmin: stats.low, vmax: stats.high }));
      clearError();
    },
    [volume, track, clearError],
  );

  /** After a viewer error or a reconnect: reopen the stores if the server closed the volume (e.g. a restart). */
  const recover = useCallback(
    async (message?: string) => {
      if (!volume) return message && showError(message);
      const gone = await api.volume(volume.id).then(
        () => false,
        (e: unknown) => e instanceof ApiError && e.status === 404,
      );
      if (!gone) return message && showError(message);
      const reopened = await track(
        "Reopening the volume (the server had closed it)",
        api.openVolume(volume.paths, connection),
      );
      if (!reopened) return;
      setVolume(reopened);
      setCutaway(null);
      clearError();
    },
    [volume, connection, track, showError, clearError],
  );
  useEffect(() => {
    if (connected) void recover();
  }, [connected]); // only on (re)connect

  const views = useMemo(() => {
    if (!volume) return null;
    const make = (plane: Plane): View => ({
      dataset: volume.planes[plane],
      frame: [time, position[plane]],
      display,
      processing: null,
      level,
    });
    return { xy: make("xy"), xz: make("xz"), yz: make("yz") };
  }, [volume, time, position, display, level]);

  const autoContrast = async (mode: "auto" | "full") => {
    if (!volume) return;
    const stats = await track("Computing contrast", api.stats(volume.planes.xy.id, [time, position.xy]));
    if (stats)
      setDisplay((d) => ({
        ...d,
        ...(mode === "auto" ? { vmin: stats.low, vmax: stats.high } : { vmin: stats.min, vmax: stats.max }),
      }));
  };

  const wanted: CutawayView = {
    time,
    vmin: display.vmin,
    vmax: display.vmax,
    elevation: angles.elevation,
    azimuth: angles.azimuth,
    size: CUTAWAY_SIZE,
  };
  const cutawayCurrent = cutaway !== null && JSON.stringify(cutaway.view) === JSON.stringify(wanted);
  const renderCutaway = async () => {
    if (!volume) return;
    const view = wanted;
    const label = `Rendering the 3D view of tomogram ${volume.tomograms[view.time]}`;
    const blob = await track(label, fetchCutaway(volume.id, view));
    if (blob) setCutaway({ url: URL.createObjectURL(blob), view });
  };

  const um = volume?.voxel_size_um ?? 0;
  const planeCell = (plane: Plane) => {
    if (!volume || !views) return null;
    const dataset = volume.planes[plane];
    const across = ACROSS[plane];
    const max = dataset.frame_shape[1]! - 1;
    const rowLine =
      plane === "xy"
        ? null
        : {
            row: position.xy,
            width: dataset.width,
            height: dataset.height,
            label: "xy at z",
            title: "The xy slice. Drag to move it.",
            onChange: (z: number) => setPosition((p) => ({ ...p, xy: z })),
          };
    const imageAxes = (dataset.metadata.image_axes as string[] | undefined)?.join(" ↓, ") ?? "";
    return (
      <div key={plane} className="volume-cell">
        <div className="volume-cell-head" title={`Rows ${imageAxes} →`}>
          <span className="volume-plane">{plane}</span>
          <IndexSlider
            label={across}
            value={position[plane]}
            max={max}
            note={`${formatValue(position[plane] * um)} µm`}
            onChange={(v) => setPosition((p) => ({ ...p, [plane]: v }))}
          />
        </div>
        <Viewer
          view={views[plane]}
          onShown={(v) => {
            setShown((s) => ({ ...s, [plane]: v }));
            if (viewerError.current) clearError(viewerError.current);
            viewerError.current = null;
          }}
          onLoading={(label) => setBusy((b) => ({ ...b, [plane]: label && `${plane}: ${label}` }))}
          onPreview={() => undefined}
          onError={(m) => {
            viewerError.current = m;
            void recover(m);
          }}
          rowLine={rowLine}
        />
      </div>
    );
  };
  const cutawayCell = () =>
    volume && (
      <div key="3d" className="volume-cell">
        <div className="volume-cell-head">
          <span className="volume-plane">3D</span>
          <label title="View elevation in degrees">
            elevation
            <input
              type="number"
              className="slider-number"
              min={-90}
              max={90}
              value={angles.elevation}
              onChange={(e) => e.target.value !== "" && setAngles((a) => ({ ...a, elevation: Number(e.target.value) }))}
            />
          </label>
          <label title="View direction around the axis in degrees">
            azimuth
            <input
              type="number"
              className="slider-number"
              min={-180}
              max={180}
              value={angles.azimuth}
              onChange={(e) => e.target.value !== "" && setAngles((a) => ({ ...a, azimuth: Number(e.target.value) }))}
            />
          </label>
          <button
            className="primary"
            disabled={cutawayCurrent}
            onClick={() => void renderCutaway()}
            title="Render the 3D view of this tomogram with the current contrast (a few seconds)"
          >
            Render
          </button>
        </div>
        <div className="volume-cutaway">
          {cutaway ? (
            <>
              <img src={cutaway.url} alt="3D cut-away view" />
              <span className={`volume-cutaway-note ${cutawayCurrent ? "" : "slider-waiting"}`}>
                tomogram {volume.tomograms[cutaway.view.time]}, contrast {formatValue(cutaway.view.vmin)} to{" "}
                {formatValue(cutaway.view.vmax)}
                {cutawayCurrent ? "" : " (settings changed: render again)"}
              </span>
            </>
          ) : (
            <span className="muted">Press Render for a 3D view of this tomogram.</span>
          )}
        </div>
      </div>
    );

  const cells: (Plane | "3d")[] = layout === "all" ? ["xy", "xz", "yz", "3d"] : [layout];
  const step = volume?.steps[time];
  // The histogram describes a slice on screen: the xy one if shown, else the first plane shown.
  const shownAny = PLANES.map((p) => (volume && shown[p]?.dataset.id === volume.planes[p].id ? shown[p] : null)).find(
    (v) => v,
  );
  const toneOperation = operations.find((op) => op.name === "tone");
  // Levels of the largest plane; a smaller plane shows its coarsest level for a level it doesn't have.
  const levelCount = volume ? Math.max(...PLANES.map((p) => volume.planes[p].levels)) : 1;

  return (
    <div className="page">
      <FileBrowser
        track={track}
        onOpen={() => undefined}
        onOpenVolumes={(selection) => void open(selection)}
        openTitle="Open the ticked stores as one series (by tomogram number). Chunks are read only when shown."
        opened={null}
        onDisconnected={(id) => {
          if (volume && connection === id) setVolume(null);
        }}
      />
      <main className="main">
        {volume ? (
          <div className={`volume-grid volume-grid-${cells.length}`}>
            {cells.map((cell) => (cell === "3d" ? cutawayCell() : planeCell(cell)))}
          </div>
        ) : (
          <div className="viewer">
            <div className="viewer-empty">Tick reconstructed .zarr stores in the browser on the left, then Open.</div>
          </div>
        )}
        {volume && (
          <div className="slider">
            <IndexSlider
              label="time"
              value={time}
              max={volume.shape[0]! - 1}
              note={`tomogram ${volume.tomograms[time]}`}
              title="Time step (all views)"
              onChange={setTime}
            />
          </div>
        )}
      </main>
      <aside className="side">
        {volume ? (
          <div className="panel">
            <h3>Layout</h3>
            <div className="volume-layouts">
              {LAYOUTS.map((l) => (
                <button
                  key={l.value}
                  className={layout === l.value ? "primary" : ""}
                  title={l.title}
                  onClick={() => setLayout(l.value)}
                >
                  {l.label}
                </button>
              ))}
            </div>
            <h3>Resolution</h3>
            {levelCount > 1 ? (
              <div className="field-grid">
                <span>Level</span>
                <select
                  value={level ?? "auto"}
                  onChange={(e) => setLevel(e.target.value === "auto" ? null : Number(e.target.value))}
                  title={
                    "Auto: the level that matches the zoom (full resolution where zoomed in). A fixed level is " +
                    "shown at every zoom; data, contrast and Save slice are unchanged. Sizes are of the xy slice."
                  }
                >
                  <option value="auto">Auto (by zoom)</option>
                  {Array.from({ length: levelCount }, (_, n) => (
                    <option key={n} value={n}>
                      {levelName(n, volume.planes.xy.width, volume.planes.xy.height)}
                      {n > 0 && n >= volume.levels ? ", computed" : ""}
                    </option>
                  ))}
                </select>
              </div>
            ) : (
              <p className="muted">Full resolution only: the slices fit in one tile.</p>
            )}
            <DisplayPanel
              dataset={volume.planes.xy}
              display={display}
              processed={false}
              colormaps={info?.colormaps ?? ["grey"]}
              rangeJob={null}
              histogramSource={shownAny ? { datasetId: shownAny.dataset.id, frame: shownAny.frame } : null}
              toneParams={(toneOperation?.params ?? []).filter((p) => p.name !== "black" && p.name !== "white")}
              onDisplay={setDisplay}
              onAutoContrast={(mode) => void autoContrast(mode)}
            >
              <SaveSlice
                name={shownAny?.dataset.name ?? baseName(volume.paths[0] ?? "volume")}
                image={shownAny ? { datasetId: shownAny.dataset.id, frame: shownAny.frame, display } : null}
                onError={showError}
              />
              <h3>Volume</h3>
              <dl className="volume-info">
                <dt>Stores</dt>
                <dd>{volume.paths.map(baseName).join(", ")}</dd>
                <dt>Size</dt>
                <dd>
                  {volume.shape.slice(1).join(" × ")} voxels of {formatValue(volume.voxel_size_um)} µm,{" "}
                  {volume.shape[0]} tomograms
                </dd>
                <dt>Tomograms</dt>
                <dd>{volume.tomograms.join(", ")}</dd>
              </dl>
              {step && (
                <>
                  <h3>Tomogram {step.tomogram}</h3>
                  <dl className="volume-info">
                    <dt>Store</dt>
                    <dd>{baseName(step.store)}</dd>
                    {typeof step.centre_offset_px === "number" && (
                      <>
                        <dt>Centre offset</dt>
                        <dd>{formatValue(step.centre_offset_px)} px</dd>
                      </>
                    )}
                    {typeof step.clipped_voxels === "number" && (
                      <>
                        <dt>Clipped voxels</dt>
                        <dd>{step.clipped_voxels}</dd>
                      </>
                    )}
                    {Array.isArray(step.angles) && (
                      <>
                        <dt>Angles</dt>
                        <dd>{(step.angles as number[]).map((a) => formatValue(a)).join(" to ")}</dd>
                      </>
                    )}
                    {typeof step.seconds === "number" && (
                      <>
                        <dt>Took</dt>
                        <dd>{Math.round(step.seconds / 60)} min</dd>
                      </>
                    )}
                    <dt>Stored range</dt>
                    <dd>
                      {formatValue(step.value_range[0])} to {formatValue(step.value_range[1])} 1/px
                    </dd>
                  </dl>
                </>
              )}
            </DisplayPanel>
          </div>
        ) : (
          <div className="panel muted">No volume open.</div>
        )}
      </aside>
    </div>
  );
}
