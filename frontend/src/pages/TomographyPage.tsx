// Tomography: raw projections in HDF5 files. Tick the files (or click one); their projections, in file order, form one
// sequence that is cut into tomograms of P projections (asked after counting the projections in each file, together
// with which tomograms to open). Opened as one (time = chosen tomograms, angle, y, x) dataset; files are read only
// when a tomogram shown needs them.
// Side panel: contrast/histogram, flat/dark correction (darks and flats ticked in the browser, averaged by a job; the
// corrected view is a separate dataset with its own contrast) and the tomogram information. Angles can come from
// another HDF5 file: chosen in the tomogram panel, then kept for later opens on the same connection.
// Projections / Sinogram switch: the sinogram of one detector row (a yellow line on the projection, dragged to choose
// it) over all angles of the tomogram, raw or corrected like the projections. Sinograms are a separate dataset on the
// server (frame axes time, row), opened when first shown, sharing the contrast of the projections they come from.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  api,
  ApiError,
  type DatasetInfo,
  DEFAULT_TONE,
  type Display,
  type Hdf5Dataset,
  type TomoCorrection as Correction,
  type TomoLayout,
  type TomoReference,
  type TomoScan,
  type TomoStructure,
} from "../api";
import { AnglesDialog } from "../AnglesDialog";
import { DisplayPanel } from "../DisplayPanel";
import { FileBrowser, type FileSelection } from "../FileBrowser";
import { formatValue } from "../format";
import { FrameSlider } from "../FrameSlider";
import { SaveSlice } from "../SaveSlice";
import { clampFrame } from "../scheduling";
import { useShell } from "../Shell";
import { CorrectionPanel, ReferenceDialog, type ReferenceFiles, type ReferenceKind } from "../TomoCorrection";
import { TomoLayoutDialog } from "../TomoLayoutDialog";
import { type StructureChoice, TomoStructureDialog } from "../TomoStructureDialog";
import { type RowLine, type View, Viewer } from "../Viewer";

const LAYOUT_NAMES: Record<string, string> = { nxtomo: "NXtomo", data_exchange: "Data Exchange", custom: "chosen" };
const baseName = (path: string) => path.split("/").pop() ?? path;
/** The structure of an open tomography dataset (to reopen it the same way). */
const structureOf = (tomo: TomoStructure): TomoStructure => ({
  projections_per_tomogram: tomo.projections_per_tomogram,
  n_tomograms: tomo.n_tomograms,
  tomograms: tomo.tomograms,
  counts: tomo.counts,
});

const FINISHED = ["done", "failed", "cancelled"];
const PICK_BANNERS: Record<"angles" | ReferenceKind, string> = {
  angles: "Click the HDF5 file that holds the angles in the file browser.",
  darks: "Tick the dark files in the file browser and press “Use as darks” (or click one file).",
  flats: "Tick the flat files in the file browser and press “Use as flats” (or click one file).",
};

export function TomographyPage() {
  const { info, connected, jobs, track, showError, clearError, addJob, setPageBusy } = useShell();
  const [dataset, setDataset] = useState<DatasetInfo | null>(null);
  const [frame, setFrame] = useState<number[]>([]); // [time step, angle]
  const [display, setDisplay] = useState<Display>({
    vmin: 0,
    vmax: 1,
    cmap: "grey",
    format: "png",
    tone: DEFAULT_TONE,
  });
  const [shown, setShown] = useState<View | null>(null);
  const [scans, setScans] = useState<Record<number, TomoScan>>({}); // per time step, loaded when first shown
  const [asking, setAsking] = useState<{ selection: FileSelection; datasets: Hdf5Dataset[] } | null>(null);
  const [lastLayout, setLastLayout] = useState<TomoLayout | null>(null); // last layout chosen by hand
  // Angles from another file, chosen by the user; applied to later opens on the same connection.
  const [anglesFrom, setAnglesFrom] = useState<{ file: string; dataset: string; connection?: string } | null>(null);
  // What a file chosen in the browser is for: the angles file, or dark/flat files (else: projections to open).
  const [picking, setPicking] = useState<"angles" | ReferenceKind | null>(null);
  const [askingAngles, setAskingAngles] = useState<{ file: string; name: string; datasets: Hdf5Dataset[] } | null>(
    null,
  );
  // After counting: how the projections form tomograms, and which to open (the last choice is kept for the next).
  const [askingStructure, setAskingStructure] = useState<{
    selection: FileSelection;
    layout: TomoLayout;
    counts: number[];
  } | null>(null);
  const [lastStructure, setLastStructure] = useState<StructureChoice | null>(null);
  // Flat/dark correction: chosen references, the corrected view (a separate dataset) and its own contrast.
  const [darks, setDarks] = useState<TomoReference | null>(null);
  const [flats, setFlats] = useState<TomoReference | null>(null);
  const [output, setOutput] = useState<Correction["output"]>("transmission");
  const [pendingReference, setPendingReference] = useState<ReferenceFiles | null>(null);
  const [corrected, setCorrected] = useState<DatasetInfo | null>(null);
  const [applied, setApplied] = useState<Correction | null>(null);
  const [showCorrected, setShowCorrected] = useState(false);
  const [correctedDisplay, setCorrectedDisplay] = useState<Display>({
    vmin: 0,
    vmax: 1,
    cmap: "grey",
    format: "png",
    tone: DEFAULT_TONE,
  });
  const [correctionJob, setCorrectionJob] = useState<{
    jobId: string;
    sourceId: string;
    correction: Correction;
  } | null>(null);
  const correctedId = useRef<string | null>(null);
  // Sinogram view: the detector row, and the sinogram dataset of the projections shown (raw or corrected).
  const [mode, setMode] = useState<"projections" | "sinogram">("projections");
  const [row, setRow] = useState<number | null>(null);
  const [sinogram, setSinogram] = useState<DatasetInfo | null>(null);
  const sinogramId = useRef<string | null>(null);
  const viewerError = useRef<string | null>(null);
  const openId = useRef<string | null>(null);

  /** `layout` with the chosen angles file, if it is on the same connection as the scans. */
  const withAngles = (layout: TomoLayout, connection?: string): TomoLayout =>
    anglesFrom && anglesFrom.connection === connection
      ? { ...layout, angles: anglesFrom.dataset, angles_file: anglesFrom.file }
      : layout;

  const openWith = async (selection: FileSelection, layout: TomoLayout, structure: TomoStructure) => {
    const label = `Opening ${structure.tomograms.length} tomograms from ${selection.label}`;
    const opened = await track(label, api.openTomo(selection.paths, selection.connection, layout, structure));
    if (!opened) return;
    const first = opened.frame_shape.map(() => 0);
    const stats = await track("Reading the first projection", api.stats(opened.id, first));
    if (!stats) return void api.close(opened.id).catch(() => undefined);
    if (dataset) void api.close(dataset.id).catch(() => undefined);
    setDataset(opened);
    setFrame(first);
    setScans({});
    setDisplay((d) => ({ ...d, vmin: stats.low, vmax: stats.high }));
    clearError();
  };

  /** Reopen the open files with another layout (e.g. other angles), keeping the frame shown. */
  const reopen = async (layout: TomoLayout | null, label: string) => {
    const tomo = dataset?.options.tomo;
    if (!dataset || !tomo) return;
    const reopened = await track(
      label,
      api.openTomo(tomo.files, dataset.options.connection, layout, structureOf(tomo)),
    );
    if (!reopened) return;
    void api.close(dataset.id).catch(() => undefined);
    setDataset(reopened);
    setFrame((f) => clampFrame(f, reopened.frame_shape));
    setScans({});
    clearError();
  };

  /** The file clicked while choosing the angles file: list its datasets to choose the angles. */
  const pickAnglesFile = async (file: { path: string; connection?: string; name: string }) => {
    setPicking(null);
    if (file.connection !== dataset?.options.connection) {
      return showError("The angles file must be in the same place as the scans (the same connection, or both local).");
    }
    const inspection = await track(`Listing datasets in ${file.name}`, api.inspect(file.path, file.connection));
    if (inspection) setAskingAngles({ file: file.path, name: file.name, datasets: inspection.datasets });
  };

  const applyAngles = (file: string, datasetName: string) => {
    const layout = dataset?.options.tomo?.layout;
    if (!dataset || !layout) return;
    setAnglesFrom({ file, dataset: datasetName, connection: dataset.options.connection });
    void reopen({ ...layout, angles: datasetName, angles_file: file }, "Reading the angles");
  };

  /** Back to the angles in the scan files: detected layouts are detected again, chosen ones lose their angles. */
  const clearAngles = () => {
    const layout = dataset?.options.tomo?.layout;
    setAnglesFrom(null);
    if (!layout) return;
    const custom = (layout.kind ?? "custom") === "custom";
    void reopen(custom ? { ...layout, angles: null, angles_file: null } : null, "Using the scan files' angles");
  };

  /** Dark or flat files ticked in the browser: list the first file's datasets to choose the frames. */
  const pickReferenceFiles = async (kind: ReferenceKind, selection: FileSelection) => {
    setPicking(null);
    if (selection.connection !== dataset?.options.connection) {
      return showError(`The ${kind} must be in the same place as the scans (the same connection, or both local).`);
    }
    const first = selection.paths[0]!;
    const inspection = await track(`Listing datasets in ${baseName(first)}`, api.inspect(first, selection.connection));
    if (inspection) {
      setPendingReference({ kind, files: selection.paths, label: selection.label, datasets: inspection.datasets });
    }
  };

  /** Start the correction job for `source` (its result, the corrected view, is picked up below). */
  const applyCorrection = async (correction: Correction, source: DatasetInfo) => {
    const job = await track("Starting the flat/dark correction", api.tomoCorrection(source.id, correction));
    if (!job) return;
    addJob(job);
    setCorrectionJob({ jobId: job.id, sourceId: source.id, correction });
  };

  // The correction job finished: show the corrected view (if it still belongs to the open dataset).
  useEffect(() => {
    const job = correctionJob && jobs[correctionJob.jobId];
    if (!job || !correctionJob || !FINISHED.includes(job.state)) return;
    setCorrectionJob(null);
    if (job.state !== "done") return job.error ? showError(job.error) : undefined;
    const result = job.result as DatasetInfo;
    if (correctionJob.sourceId !== openId.current) return void api.close(result.id).catch(() => undefined);
    if (correctedId.current) void api.close(correctedId.current).catch(() => undefined);
    setCorrected(result);
    setApplied(correctionJob.correction);
    setShowCorrected(true);
    void track("Computing contrast", api.stats(result.id, frame)).then(
      (stats) => stats && setCorrectedDisplay((d) => ({ ...d, vmin: stats.low, vmax: stats.high })),
    );
  }, [jobs, correctionJob]); // only when the job changes

  // Another raw dataset (new files, other angles, reopened): its old corrected view is gone; apply the correction
  // again (the averaged darks/flats are kept on the server, so this is quick).
  useEffect(() => {
    if (!corrected || corrected.options.tomo_correction?.source === dataset?.id) return;
    void api.close(corrected.id).catch(() => undefined);
    setCorrected(null);
    if (dataset && applied) void applyCorrection(applied, dataset);
  }, [dataset?.id]); // only when the raw dataset changes

  /** Use the layout found in the first file, or ask for one; then count the projections. */
  const openFiles = async (selection: FileSelection) => {
    const first = selection.paths[0]!;
    const detected = await track(`Inspecting ${baseName(first)}`, api.tomoLayout(first, selection.connection));
    if (!detected) return;
    if (detected.layout) return countThenAsk(selection, withAngles(detected.layout, selection.connection));
    const inspection = await track(`Listing datasets in ${baseName(first)}`, api.inspect(first, selection.connection));
    if (inspection) setAsking({ selection, datasets: inspection.datasets });
  };

  /** Count the projections in every file (structure only), then ask how they form tomograms. */
  const countThenAsk = async (selection: FileSelection, layout: TomoLayout) => {
    const n = selection.paths.length;
    const label = `Counting the projections in ${n} ${n === 1 ? "file" : "files"}`;
    const count = await track(label, api.tomoCount(selection.paths, selection.connection, layout));
    if (count)
      setAskingStructure({ selection, layout: { ...count.layout, ...pickAngles(layout) }, counts: count.counts });
  };
  const pickAngles = (layout: TomoLayout) =>
    layout.angles_file ? { angles: layout.angles, angles_file: layout.angles_file } : {};

  // Scan information of the time step shown, read once per time step.
  const timeStep = frame[0] ?? 0;
  useEffect(() => {
    if (!dataset || scans[timeStep]) return;
    const id = dataset.id;
    void track(`Reading tomogram information`, api.tomoScan(id, timeStep)).then((scan) => {
      if (scan && openId.current === id) setScans((all) => ({ ...all, [timeStep]: scan }));
    });
  }, [dataset, timeStep, scans, track]);

  // Leaving the page: close the dataset (frees the server's cache and files) and clear the viewer's loading label.
  useEffect(() => {
    openId.current = dataset?.id ?? null;
    correctedId.current = corrected?.id ?? null;
    sinogramId.current = sinogram?.id ?? null;
  }, [dataset, corrected, sinogram]);
  useEffect(
    () => () => {
      if (openId.current) void api.close(openId.current).catch(() => undefined);
      if (correctedId.current) void api.close(correctedId.current).catch(() => undefined);
      if (sinogramId.current) void api.close(sinogramId.current).catch(() => undefined);
      setPageBusy(null);
    },
    [setPageBusy],
  );

  /** After a viewer error or a reconnect: reopen the same files if the server closed them (e.g. it restarted). */
  const recover = useCallback(
    async (message?: string) => {
      const tomo = dataset?.options.tomo;
      if (!dataset || !tomo) return message && showError(message);
      const gone = await api.dataset(dataset.id).then(
        () => false,
        (e: unknown) => e instanceof ApiError && e.status === 404,
      );
      if (!gone) return message && showError(message);
      const label = `Reopening ${dataset.name} (the server had closed it)`;
      const reopened = await track(
        label,
        api.openTomo(tomo.files, dataset.options.connection, tomo.layout, structureOf(tomo)),
      );
      if (!reopened) return;
      setDataset(reopened);
      setFrame((f) => clampFrame(f, reopened.frame_shape));
      clearError();
    },
    [dataset, track, showError, clearError],
  );
  useEffect(() => {
    if (connected) void recover();
  }, [connected]); // only on (re)connect

  // The projections on screen: the corrected view or the raw projections, each with its own contrast.
  const viewing = showCorrected && corrected ? corrected : dataset;
  const viewDisplay = viewing === corrected ? correctedDisplay : display;
  const setViewDisplay = viewing === corrected ? setCorrectedDisplay : setDisplay;

  // Sinogram mode: open the sinograms of the projections shown (again when they change), close the old ones.
  const height = dataset?.height ?? 0;
  const sinogramRow = row !== null && row < height ? row : Math.floor(height / 2);
  useEffect(() => {
    if (mode !== "sinogram" || !viewing || sinogram?.options.tomo_sinograms?.source === viewing.id) return;
    const source = viewing.id;
    void track("Opening the sinograms", api.tomoSinograms(source)).then((opened) => {
      if (!opened) return setMode("projections");
      if (openId.current !== source && correctedId.current !== source) {
        return void api.close(opened.id).catch(() => undefined); // the projections changed meanwhile
      }
      setSinogram((old) => {
        if (old) void api.close(old.id).catch(() => undefined);
        return opened;
      });
    });
  }, [mode, viewing?.id]); // only when the mode or the projections shown change
  const showingSinogram = mode === "sinogram" && sinogram?.options.tomo_sinograms?.source === viewing?.id;
  const shownData = showingSinogram ? sinogram : viewing;
  const shownFrame = useMemo(
    () => (showingSinogram ? [timeStep, sinogramRow] : frame),
    [showingSinogram, timeStep, sinogramRow, frame],
  );

  const autoContrast = async (how: "auto" | "full") => {
    if (!shownData) return;
    const stats = await track("Computing contrast", api.stats(shownData.id, shownFrame));
    if (!stats) return;
    const [vmin, vmax] = how === "auto" ? [stats.low, stats.high] : [stats.min, stats.max];
    setViewDisplay((d) => ({ ...d, vmin, vmax }));
  };

  const view = useMemo<View | null>(
    () => (shownData ? { dataset: shownData, frame: shownFrame, display: viewDisplay, processing: null } : null),
    [shownData, shownFrame, viewDisplay],
  );
  const histogramSource =
    shown && shownData && shown.dataset.id === shownData.id ? { datasetId: shownData.id, frame: shown.frame } : null;
  const rowLine = useMemo<RowLine | null>(
    () =>
      mode === "projections" && dataset
        ? { row: sinogramRow, width: dataset.width, height: dataset.height, onChange: setRow }
        : null,
    [mode, dataset, sinogramRow],
  );
  const scan = scans[timeStep];

  return (
    <div className="page">
      <FileBrowser
        track={track}
        onOpen={() => undefined}
        onOpenFiles={(selection) =>
          void (picking === "darks" || picking === "flats"
            ? pickReferenceFiles(picking, selection)
            : openFiles(selection))
        }
        onPickFile={picking === "angles" ? (file) => void pickAnglesFile(file) : undefined}
        openLabel={picking === "darks" || picking === "flats" ? `Use as ${picking}` : undefined}
        opened={null}
        onDisconnected={(id) => {
          if (dataset?.options.connection === id) {
            setDataset(null);
            setCorrected(null);
            setSinogram(null);
          }
        }}
      />
      <main className={dataset ? "main" : "main placeholder"}>
        {dataset ? (
          <>
            {picking && (
              <div className="pick-banner">
                {PICK_BANNERS[picking]}
                <button onClick={() => setPicking(null)}>Cancel</button>
              </div>
            )}
            <div className="view-switch">
              <button className={mode === "projections" ? "active" : ""} onClick={() => setMode("projections")}>
                Projections
              </button>
              <button
                className={mode === "sinogram" ? "active" : ""}
                onClick={() => setMode("sinogram")}
                title="One detector row over all angles of the tomogram"
              >
                Sinogram
              </button>
              <span className="muted">
                {mode === "projections"
                  ? `Sinogram row ${sinogramRow}: drag the yellow line to change it`
                  : `Row ${sinogramRow}: angles from top to bottom, x across`}
              </span>
            </div>
            <Viewer
              view={view}
              rowLine={rowLine}
              onShown={(v) => {
                setShown(v);
                if (viewerError.current) clearError(viewerError.current);
                viewerError.current = null;
              }}
              onLoading={setPageBusy}
              onPreview={() => undefined}
              onError={(m) => {
                viewerError.current = m;
                void recover(m);
              }}
            />
            {showingSinogram && sinogram ? (
              <FrameSlider
                axes={sinogram.frame_axes}
                shape={sinogram.frame_shape}
                frame={shownFrame}
                shownFrame={shown && shown.dataset.id === sinogram.id ? shown.frame : null}
                onChange={(f) => {
                  setFrame((old) => [f[0] ?? 0, old[1] ?? 0]);
                  setRow(f[1] ?? 0);
                }}
              />
            ) : (
              <FrameSlider
                axes={dataset.frame_axes}
                shape={dataset.frame_shape}
                frame={frame}
                shownFrame={shown && shown.dataset.id === viewing?.id ? shown.frame : null}
                onChange={setFrame}
              />
            )}
          </>
        ) : (
          <p className="muted">
            Tick the HDF5 projection files (e.g. …_prj0.h5 to …_prj11.h5) and press Open, or click a single file. You
            then give the projections per tomogram and which tomograms to open; files are read only when needed.
          </p>
        )}
      </main>
      <aside className="side">
        {dataset ? (
          <div className="panel">
            <DisplayPanel
              dataset={shownData ?? dataset}
              display={viewDisplay}
              processed={false}
              colormaps={info?.colormaps ?? ["grey"]}
              rangeJob={null}
              histogramSource={histogramSource}
              toneParams={[]}
              onDisplay={setViewDisplay}
              onAutoContrast={(how) => void autoContrast(how)}
            >
              <SaveSlice
                name={(shownData ?? dataset).name}
                image={
                  shown && shownData && shown.dataset.id === shownData.id
                    ? { datasetId: shownData.id, frame: shown.frame, display: viewDisplay }
                    : null
                }
                onError={showError}
              />
              <CorrectionPanel
                darks={darks}
                flats={flats}
                output={output}
                applied={corrected ? applied : null}
                busy={correctionJob !== null}
                showCorrected={showCorrected}
                onPick={setPicking}
                onClear={(kind) => (kind === "darks" ? setDarks(null) : setFlats(null))}
                onOutput={setOutput}
                onApply={() => flats && void applyCorrection({ darks, flats, output }, dataset)}
                onShowCorrected={setShowCorrected}
              />
              <ScanInfo
                scan={scan ?? null}
                timeStep={timeStep}
                steps={dataset.frame_shape[0] ?? 1}
                angle={frame[1]}
                onAnglesFile={() => setPicking("angles")}
                onClearAngles={clearAngles}
              />
            </DisplayPanel>
          </div>
        ) : (
          <div className="panel muted">No scan open.</div>
        )}
      </aside>
      {askingStructure && (
        <TomoStructureDialog
          label={askingStructure.selection.label}
          counts={askingStructure.counts}
          initial={lastStructure}
          onCancel={() => setAskingStructure(null)}
          onOpen={(structure, choice) => {
            const { selection, layout } = askingStructure;
            setAskingStructure(null);
            setLastStructure(choice);
            void openWith(selection, layout, structure);
          }}
        />
      )}
      {askingAngles && (
        <AnglesDialog
          fileName={askingAngles.name}
          datasets={askingAngles.datasets}
          projections={dataset?.options.tomo?.projections_per_tomogram ?? 0}
          total={(dataset?.options.tomo?.counts ?? []).reduce((a, b) => a + b, 0)}
          onCancel={() => setAskingAngles(null)}
          onChoose={(name) => {
            const { file } = askingAngles;
            setAskingAngles(null);
            applyAngles(file, name);
          }}
        />
      )}
      {pendingReference && dataset && (
        <ReferenceDialog
          pending={pendingReference}
          frame={dataset.shape.slice(2)}
          suggested={dataset.options.tomo?.layout.data ?? ""}
          onCancel={() => setPendingReference(null)}
          onChoose={(reference) => {
            if (pendingReference.kind === "darks") setDarks(reference);
            else setFlats(reference);
            setPendingReference(null);
          }}
        />
      )}
      {asking && (
        <TomoLayoutDialog
          fileName={baseName(asking.selection.paths[0]!)}
          datasets={asking.datasets}
          initial={lastLayout}
          onCancel={() => setAsking(null)}
          onChoose={(layout) => {
            const { selection } = asking;
            setAsking(null);
            setLastLayout(layout);
            void countThenAsk(selection, withAngles(layout, selection.connection));
          }}
        />
      )}
    </div>
  );
}

/** The time step's file: layout, frame counts, the current angle and the single values stored in the file. */
function ScanInfo({
  scan,
  timeStep,
  steps,
  angle,
  onAnglesFile,
  onClearAngles,
}: {
  scan: TomoScan | null;
  timeStep: number;
  steps: number;
  angle: number | undefined;
  onAnglesFile: () => void;
  onClearAngles: () => void;
}) {
  if (!scan) {
    return (
      <section>
        <h3>Scan</h3>
        <div className="muted">Reading tomogram information…</div>
      </section>
    );
  }
  const unit = scan.angles_unit ? ` ${scan.angles_unit}` : " (unit not stated)";
  const angles = scan.angles;
  const scalars = Object.entries(scan.scalars);
  const parts = Object.entries(scan.layout).filter(([key, value]) => key !== "kind" && value);
  return (
    <section>
      <h3>Tomogram</h3>
      <table className="info">
        <tbody>
          <tr>
            <td>Tomogram</td>
            <td>
              {scan.tomogram} of 0–{scan.n_tomograms - 1} (time step {timeStep + 1} of {steps})
            </td>
          </tr>
          <tr>
            <td>Read from</td>
            <td>
              {scan.parts.map((p) => (
                <div key={p.file} title={`Projections ${p.start} to ${p.stop - 1} of the ${p.count} in ${p.file}`}>
                  {p.file}: {p.start}–{p.stop - 1}
                </div>
              ))}
            </td>
          </tr>
          <tr>
            <td>Angle</td>
            <td>
              {angles && angle !== undefined && angles[angle] !== undefined
                ? `${formatValue(angles[angle]!)}${unit}`
                : "not stored"}
            </td>
          </tr>
          {angles && angles.length > 0 && (
            <tr>
              <td>Angles</td>
              <td>
                {formatValue(angles.reduce((a, b) => Math.min(a, b)))} to{" "}
                {formatValue(angles.reduce((a, b) => Math.max(a, b)))}
                {unit}, {angles.length} projections
              </td>
            </tr>
          )}
          <tr>
            <td>Angles from</td>
            <td>
              <span title={scan.layout.angles_file ?? scan.file}>
                {scan.layout.angles_file ? baseName(scan.layout.angles_file) : "the scan file"}
                {scan.layout.angles ? `: ${scan.layout.angles}` : " (none chosen)"}
              </span>
              <div className="button-row">
                <button onClick={onAnglesFile} title="Click a file in the browser, then choose its angles dataset">
                  Another file…
                </button>
                {scan.layout.angles_file && <button onClick={onClearAngles}>Clear</button>}
              </div>
            </td>
          </tr>
          {scan.darks + scan.flats > 0 && (
            <tr>
              <td>In the file</td>
              <td>
                {scan.darks} darks, {scan.flats} flats
              </td>
            </tr>
          )}
          <tr>
            <td>Layout</td>
            <td>{LAYOUT_NAMES[scan.layout.kind ?? "custom"] ?? scan.layout.kind}</td>
          </tr>
        </tbody>
      </table>
      {scan.warnings.map((w) => (
        <div key={w} className="warning">
          ⚠ {w}
        </div>
      ))}
      <details>
        <summary>Datasets used</summary>
        <table className="info">
          <tbody>
            {parts.map(([key, value]) => (
              <tr key={key}>
                <td>{key}</td>
                <td>{String(value)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
      {scalars.length > 0 && (
        <details>
          <summary>Values in the file ({scalars.length})</summary>
          <table className="info">
            <tbody>
              {scalars.map(([name, { value, unit: u }]) => (
                <tr key={name}>
                  <td title={name}>{name.split("/").pop()}</td>
                  <td title={name}>
                    {typeof value === "number" ? formatValue(value) : String(value)}
                    {u ? ` ${u}` : ""}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </section>
  );
}
