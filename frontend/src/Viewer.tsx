// Zoomable frame viewer (OpenSeadragon) fed by the server's tile API.
//
// Each frame (or display change) is a new tiled image, loaded invisibly on top of the current one and swapped in only
// once every visible tile has arrived. The image on screen therefore always belongs to exactly one frame and one
// display setting, and `onShown` reports which. Loads go through `LatestWins`, so fast scrubbing skips frames instead
// of queueing them. A processed view first asks the server for a preview (which can take seconds and is abandoned as
// soon as a newer view is requested), then shows its tiles the same way.
// Optionally a horizontal line marks an image row (e.g. the sinogram row on a projection) and can be dragged.

import OpenSeadragon from "openseadragon";
import { useEffect, useRef } from "react";

import { api, ApiError, type DatasetInfo, type Display, frameKey, type Preview, type Step, tileUrl } from "./api";
import { LatestWins, nextFrame, shownLevels } from "./scheduling";

export interface View {
  dataset: DatasetInfo;
  frame: number[];
  /** `vmin`/`vmax` null means the frame's automatic contrast (processed views only). */
  display: Omit<Display, "vmin" | "vmax"> & { vmin: number | null; vmax: number | null };
  /** Pipeline steps to preview, or null for the original data. `client` identifies this tab to the server. */
  processing: { steps: Step[]; client: string } | null;
  /** Show only this server pyramid level (0 = full resolution) at every zoom; null or absent: chosen by zoom. */
  level?: number | null;
}

const viewKey = (v: View) =>
  [
    v.dataset.id,
    frameKey(v.frame),
    v.display.vmin,
    v.display.vmax,
    v.display.cmap,
    v.display.format,
    JSON.stringify(v.display.tone),
    v.processing ? JSON.stringify(v.processing.steps) : "",
    v.level ?? "",
  ].join("|");

/** A draggable horizontal line at image row `row` (0 … height - 1) of an image `width` pixels wide. */
export interface RowLine {
  row: number;
  width: number;
  height: number;
  onChange: (row: number) => void;
  /** Shown before the row number (default "row") and as the tooltip (default: the sinogram row). */
  label?: string;
  title?: string;
}

const LOAD_TIMEOUT_MS = 60_000; // safety net for tiles: a load that never completes must not block later frames

/** Why a tile failed: tiles load as plain images (fastest), so ask the server again to read its error message. */
async function tileError(url: string): Promise<string> {
  try {
    const response = await fetch(url);
    if (response.ok) return "A tile failed to load, but loads now; step the frame to retry.";
    const body = (await response.json().catch(() => ({}))) as { detail?: unknown };
    const detail = typeof body.detail === "string" ? body.detail : `${response.status} ${response.statusText}`;
    return `Can't load the frame: ${detail}`;
  } catch {
    return "Can't reach the server to load the frame.";
  }
}

interface Props {
  view: View | null;
  onShown: (view: View) => void;
  /** What is loading ("Loading frame 3", "Processing frame 3"), or null when idle. */
  onLoading: (label: string | null) => void;
  onPreview: (view: View, preview: Preview) => void;
  onError: (message: string) => void;
  rowLine?: RowLine | null;
  /** Called with the OpenSeadragon viewer once created (and null when it is destroyed), e.g. to draw on top. */
  onViewer?: (viewer: OpenSeadragon.Viewer | null) => void;
}

export function Viewer({ view, onShown, onLoading, onPreview, onError, rowLine = null, onViewer }: Props) {
  const element = useRef<HTMLDivElement>(null);
  const viewer = useRef<OpenSeadragon.Viewer | null>(null);
  const loader = useRef<LatestWins<View> | null>(null);
  const shown = useRef<string | null>(null);
  const requested = useRef<string | null>(null); // errors from older requests are not reported
  const callbacks = useRef({ onShown, onLoading, onPreview, onError });
  callbacks.current = { onShown, onLoading, onPreview, onError };
  const line = useRef<{ element: HTMLDivElement; label: HTMLSpanElement; placed: boolean } | null>(null);
  const lineState = useRef<RowLine | null>(rowLine);
  lineState.current = rowLine;
  const viewerCallback = useRef(onViewer);
  viewerCallback.current = onViewer;

  useEffect(() => {
    const osd = OpenSeadragon({
      element: element.current!,
      drawer: "canvas", // the long-established renderer; WebGL is newer in OpenSeadragon
      showNavigationControl: false,
      immediateRender: true, // load the needed level directly, not coarse-to-fine: fewer requests per frame
      blendTime: 0, // no fade: a swapped frame appears at once
      animationTime: 0.3,
      imageSmoothingEnabled: false, // show real pixels when zoomed in
      maxZoomPixelRatio: 32,
      minZoomImageRatio: 0.5,
      visibilityRatio: 0.2,
      crossOriginPolicy: false,
      gestureSettingsMouse: { clickToZoom: false, dblClickToZoom: true },
    });
    viewer.current = osd;
    let generation = 0; // ignores loads that finish after the viewer was reset
    let previous: View | null = null; // last shown view, to guess the next frame
    let shownSize = ""; // "dataset id: width x height" on screen; a change refits the view
    const prefetch = (urls: string[]) => {
      // Plain low-priority image loads fill the browser's and the server's caches for the next step.
      for (const url of urls) {
        const image = new Image();
        image.fetchPriority = "low";
        image.src = url;
      }
    };
    const keepOnly = (keep: OpenSeadragon.TiledImage) => {
      for (let i = osd.world.getItemCount() - 1; i >= 0; i--) {
        const other = osd.world.getItemAt(i);
        if (other !== keep) osd.world.removeItem(other);
      }
    };

    /** Show `next` from tiles: the original frame, or the processed frame described by `preview`. */
    const showTiles = (next: View, preview: Preview | null, done: () => void) => {
      const mine = generation;
      const { dataset, frame } = next;
      const width = preview?.width ?? dataset.width;
      const height = preview?.height ?? dataset.height;
      const display: Display = {
        ...next.display,
        vmin: next.display.vmin ?? preview?.stats.low ?? 0,
        vmax: next.display.vmax ?? preview?.stats.high ?? 1,
      };
      const { minLevel, maxLevel, full, scale } = shownLevels(
        width,
        height,
        preview?.levels ?? dataset.levels,
        next.level ?? null,
      );
      const size = `${dataset.id}:${width}x${height}`;
      const refit = osd.world.getItemCount() === 0 || size !== shownSize;
      let item: OpenSeadragon.TiledImage | null = null;
      let settled = false;
      const tiles = new Map<string, [number, number, number]>(); // server level, column, row of requested tiles

      const finish = (error?: string) => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        osd.removeHandler("tile-load-failed", failed);
        if (error !== undefined) {
          if (item) osd.world.removeItem(item);
          if (requested.current === viewKey(next)) callbacks.current.onError(error);
        } else if (item && mine === generation) {
          keepOnly(item);
          item.setOpacity(1);
          shown.current = viewKey(next);
          shownSize = size;
          callbacks.current.onShown(next);
        }
        callbacks.current.onLoading(null);
        const stepping = previous?.dataset.id === dataset.id && !preview && !previous.processing && !error;
        const ahead = stepping ? nextFrame(previous!.frame, frame, dataset.frame_shape) : null;
        if (error === undefined) previous = next;
        done();
        if (ahead && !loader.current?.busy) {
          prefetch([...tiles.values()].map(([level, x, y]) => tileUrl(dataset.id, ahead, level, x, y, display)));
        }
      };
      const failed = (event: OpenSeadragon.TileLoadFailedEvent) => {
        if (event.tiledImage === item) void tileError(event.tile.getUrl()).then(finish);
      };
      const timeout = () => finish("A frame took over a minute to load; skipped it.");
      const timer = window.setTimeout(timeout, LOAD_TIMEOUT_MS);
      osd.addHandler("tile-load-failed", failed);

      osd.addTiledImage({
        tileSource: {
          width,
          height,
          tileSize: dataset.tile_size,
          tileOverlap: 0,
          minLevel,
          maxLevel,
          getLevelScale: scale, // relative to full resolution, also when maxLevel is a fixed coarser level
          getTileUrl: (level: number, x: number, y: number) => {
            tiles.set(`${level}/${x}/${y}`, [full - level, x, y]);
            return tileUrl(dataset.id, frame, full - level, x, y, display, preview?.pipeline);
          },
        },
        // A new image size replaces everything at once; otherwise the frame loads hidden on top of the current one.
        opacity: refit ? 1 : 0,
        preload: true,
        success: (event) => {
          item = (event as unknown as { item: OpenSeadragon.TiledImage }).item;
          if (refit) {
            keepOnly(item);
            osd.viewport.goHome(true);
          }
          const loaded = item;
          if (loaded.getFullyLoaded()) {
            finish();
          } else {
            const handler = (e: { fullyLoaded: boolean }) => {
              if (!e.fullyLoaded) return;
              loaded.removeHandler("fully-loaded-change", handler);
              finish();
            };
            loaded.addHandler("fully-loaded-change", handler);
          }
        },
        error: (error) => finish(`Can't show the frame: ${String(error)}`),
      });
    };

    loader.current = new LatestWins<View>(
      (next, done, signal) => {
        if (shown.current === viewKey(next)) return done(); // already on screen (e.g. requested again after an abort)
        const label = `${next.processing ? "Processing" : "Loading"} frame ${next.frame.join(", ")}`;
        callbacks.current.onLoading(label);
        if (!next.processing) return showTiles(next, null, done);
        const { steps, client } = next.processing;
        api.preview(next.dataset.id, next.frame, steps, client, signal).then(
          (preview) => {
            if (signal.aborted) {
              callbacks.current.onLoading(null);
              return done();
            }
            callbacks.current.onPreview(next, preview);
            showTiles(next, preview, done);
          },
          (error: unknown) => {
            callbacks.current.onLoading(null);
            const superseded = signal.aborted || (error instanceof ApiError && error.status === 409);
            if (!superseded && requested.current === viewKey(next)) {
              callbacks.current.onError(error instanceof Error ? error.message : String(error));
            }
            done();
          },
        );
      },
      (a, b) => viewKey(a) === viewKey(b),
    );

    // The row line: an overlay in viewport coordinates (the image is 1 wide), dragged without panning the image.
    const lineElement = document.createElement("div");
    lineElement.className = "row-line";
    const label = document.createElement("span");
    lineElement.appendChild(label);
    const rowAt = (event: Event): number | null => {
      const state = lineState.current;
      const pointer = event as MouseEvent;
      if (!state || typeof pointer.clientY !== "number") return null;
      const box = osd.element.getBoundingClientRect();
      const pixel = new OpenSeadragon.Point(pointer.clientX - box.left, pointer.clientY - box.top);
      const y = osd.viewport.pointFromPixel(pixel).y * state.width;
      return Math.min(state.height - 1, Math.max(0, Math.floor(y)));
    };
    const tracker = new OpenSeadragon.MouseTracker({
      element: lineElement,
      preProcessEventHandler: (info) => {
        if (info.eventType.startsWith("pointer") || info.eventType === "click") {
          info.stopPropagation = true; // the viewer must not pan while the line is dragged
          info.preventDefault = true;
        }
      },
      dragHandler: (event) => {
        const row = rowAt(event.originalEvent as Event);
        if (row !== null && row !== lineState.current?.row) lineState.current?.onChange(row);
      },
    });
    line.current = { element: lineElement, label, placed: false };
    viewerCallback.current?.(osd);

    return () => {
      viewerCallback.current?.(null);
      generation++;
      tracker.destroy();
      line.current = null;
      loader.current = null;
      viewer.current = null;
      shown.current = null;
      osd.destroy();
    };
  }, []);

  useEffect(() => {
    requested.current = view && viewKey(view);
    if (view === null) {
      viewer.current?.world.removeAll();
      shown.current = null;
      return;
    }
    if (shown.current !== viewKey(view) || loader.current?.busy) loader.current?.request(view);
  }, [view]);

  // Place (or remove) the row line when it changes.
  useEffect(() => {
    const osd = viewer.current;
    const current = line.current;
    if (!osd || !current) return;
    if (!rowLine) {
      if (current.placed) osd.removeOverlay(current.element);
      current.placed = false;
      return;
    }
    const location = new OpenSeadragon.Rect(0, (rowLine.row + 0.5) / rowLine.width, 1, 0);
    current.label.textContent = `${rowLine.label ?? "row"} ${rowLine.row}`;
    current.element.title = rowLine.title ?? "Drag to choose the sinogram row";
    if (current.placed) osd.updateOverlay(current.element, location);
    else osd.addOverlay({ element: current.element, location });
    current.placed = true;
  }, [rowLine?.row, rowLine?.width, rowLine?.label, rowLine === null]); // only when the line moves, appears or goes

  return (
    <div className="viewer">
      <div ref={element} className="viewer-canvas" />
      {view === null && <div className="viewer-empty">Open a file from the browser on the left.</div>}
      {view !== null && (
        <button
          className="viewer-fit"
          title="Fit to window (double-click zooms in)"
          onClick={() => viewer.current?.viewport.goHome()}
        >
          Fit
        </button>
      )}
    </div>
  );
}
