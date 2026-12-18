// Typed access to the pd-xray server API (see /docs on the server). Errors carry the server's message.

import { gzip, type LabelClass, type LabelsInfo } from "./labels";

export interface ServerInfo {
  roots: string[];
  tile_size: number;
  formats: ImageFormat[];
  colormaps: string[];
  extensions: string[];
}

export interface FileEntry {
  name: string;
  path: string;
  kind: "dir" | "file";
  size: number | null;
  openable?: boolean;
}

export interface SequenceGroup {
  pattern: string;
  count: number;
  first: string;
}

export interface Listing {
  connection?: string; // set for a remote connection's folder; paths are then relative to its root ("" = root)
  path: string | null;
  parent: string | null;
  entries: FileEntry[];
  sequences?: SequenceGroup[];
}

export type ConnectionKind = "sftp" | "s3";

/** Connection fields without secrets (sftp: host, port, username, root, host_key; s3: bucket, prefix, endpoint_url,
 * region). */
export type ConnectionSettings = Record<string, string | number>;

export interface Connection {
  id: string;
  kind: ConnectionKind;
  name: string;
  url: string;
  settings: ConnectionSettings;
}

/** A file or folder on a connection, or on the server (`connection` null: an absolute path inside the roots). */
export interface Location {
  connection: string | null;
  path: string;
}

export interface Hdf5Dataset {
  name: string;
  shape: number[];
  dtype: string;
  is_image: boolean;
  attrs: Record<string, unknown>;
  warnings: string[];
}

export interface Inspection {
  path: string;
  format: string;
  datasets: Hdf5Dataset[];
}

/** How a dataset is opened: HDF5 `dataset`, sequence `pattern`, and `connection` for a file on a NAS/S3. `tomo`:
 * tomograms from the projection sequence of several HDF5 files (POST /api/tomo). */
export interface OpenOptions {
  dataset?: string;
  pattern?: string;
  connection?: string;
  tomo?: { files: string[]; layout: TomoLayout } & TomoStructure;
  /** A flat/dark-corrected view of the tomography dataset `source`. */
  tomo_correction?: TomoCorrection & { source: string };
  /** The sinograms of the tomography dataset `source` (frame axes time, row; image angle × x). */
  tomo_sinograms?: { source: string };
  /** One plane of the reconstructed volume `id` (POST /api/volumes). */
  volume?: { paths: string[]; plane: Plane; id: string };
}

/** Plane of a reconstructed volume: xy (across z), xz (across y), yz (across x). */
export type Plane = "xy" | "xz" | "yz";
export const PLANES: Plane[] = ["xy", "xz", "yz"];

/** A reconstructed series (POST /api/volumes): finished tomograms of one or more stores, by tomogram number. Each
 * plane is a dataset with frame axes (time, slice); its metadata names the image axes (e.g. xz: z rows, x columns). */
export interface VolumeInfo {
  id: string;
  paths: string[];
  shape: number[]; // time, z, y, x
  tomograms: number[];
  levels: number;
  voxel_size_um: number;
  /** Per time step: what the reconstruction recorded (centre_offset_px, clipped_voxels, seconds, …), store,
   * value_range. */
  steps: ({ tomogram: number; store: string; value_range: [number, number] } & Record<string, unknown>)[];
  planes: Record<Plane, DatasetInfo>;
}

/** Dark or flat frames for tomography: every frame of the 3D `dataset` in each file (on the scans' connection). */
export interface TomoReference {
  files: string[];
  dataset: string;
}

/** Tomography flat/dark correction: T = (P - D) / (F - D), or -ln T ("absorption"). */
export interface TomoCorrection {
  darks: TomoReference | null;
  flats: TomoReference;
  output: "transmission" | "absorption";
}

/** How the files' projection sequence (in file order) is cut into tomograms, and which are opened. */
export interface TomoStructure {
  projections_per_tomogram: number;
  n_tomograms: number;
  tomograms: number[];
  counts: number[]; // projections in each file
}

/** POST /api/tomo/count: the layout used, projections per file, projection frame shape and dtype. */
export interface TomoCount {
  layout: TomoLayout;
  counts: number[];
  frame_shape: number[];
  dtype: string;
}

/** Where a tomography scan's parts are inside its HDF5 files (dataset paths). `kind`: "nxtomo", "data_exchange" or
 * "custom". */
export interface TomoLayout {
  data: string;
  image_key?: string | null;
  darks?: string | null;
  flats?: string | null;
  angles?: string | null;
  kind?: string;
  /** Angles read from this HDF5 file instead (same place as the scans), e.g. one for all time steps. */
  angles_file?: string | null;
}

/** One time step: its tomogram, the files it is read from (`parts`: projections start…stop-1 of each), angles (one
 * per projection, or null), and the darks/flats and single values of its first file. */
export interface TomoScan {
  tomogram: number;
  n_tomograms: number;
  parts: { file: string; start: number; stop: number; count: number }[];
  file: string;
  name: string;
  layout: TomoLayout;
  projections: number;
  darks: number;
  flats: number;
  angles: number[] | null;
  angles_unit: string | null;
  scalars: Record<string, { value: unknown; unit: string | null }>;
  warnings: string[];
}

export interface DatasetInfo {
  id: string;
  path: string;
  name: string;
  options: OpenOptions;
  location: string; // full location for display: a server path, or the connection's URL + path
  shape: number[];
  dtype: string;
  axes: string[];
  frame_axes: string[];
  frame_shape: number[];
  height: number;
  width: number;
  channels: number;
  levels: number;
  tile_size: number;
  nbytes: number;
  metadata: Record<string, unknown>;
  warnings: string[];
}

export interface FrameStats {
  min: number;
  max: number;
  low: number;
  high: number;
}

export type JobState = "queued" | "running" | "done" | "failed" | "cancelled";

export interface Job {
  id: string;
  title: string;
  unit: string; // what current/total count: "bytes", or "" for items such as frames
  state: JobState;
  current: number;
  total: number | null;
  fraction: number | null;
  message: string;
  eta_seconds: number | null;
  rate: number | null; // units per second while running
  result: unknown;
  error: string | null;
}

export interface OperationParam {
  name: string;
  kind: "float" | "int" | "bool" | "choice" | "reference" | "curve";
  default: unknown;
  minimum: number | null;
  maximum: number | null;
  choices: string[];
  optional: boolean;
  description: string;
}

export interface Operation {
  name: string;
  title: string;
  description: string;
  params: OperationParam[];
}

/** A reference parameter: a folder or file path, or several file paths. */
export type Reference = string | string[];

/** One pipeline step, as in a pipeline file. */
export interface Step {
  op: string;
  params: Record<string, unknown>;
  enabled: boolean;
}

/** POST /api/jobs/run: apply steps to a whole dataset (or `frames`, a Python slice of the first axis). */
export interface RunRequest {
  dataset_id: string;
  steps: Step[];
  destination: string;
  dtype: OutputType;
  value_range: [number, number] | null;
  frames: [number | null, number | null, number | null] | null;
  overwrite: boolean;
}

export type OutputType = "float32" | "uint16" | "uint8";

export interface Preview {
  pipeline: string;
  height: number;
  width: number;
  levels: number;
  stats: FrameStats;
  timings: { op: string; seconds: number }[];
}

export type ImageFormat = "png" | "jpeg";

/** Tone curve: [x, y] points in 0..1 with increasing x. */
export type Curve = [number, number][];

/** Photo-style tone adjustments between vmin (0) and vmax (1); see `tone_map` in pd_xray.processing. */
export interface Tone {
  exposure: number;
  contrast: number;
  highlights: number;
  shadows: number;
  whites: number;
  blacks: number;
  curve: Curve;
}

/** How frames are shown. Never changes the data. */
export interface Display {
  vmin: number;
  vmax: number;
  cmap: string;
  format: ImageFormat;
  tone: Tone;
}

export interface Histogram {
  low: number;
  high: number;
  counts: number[];
}

/** Samples of a tone setting over 0..1: the curve alone, and every adjustment together. */
export interface ToneCurve {
  curve: number[];
  response: number[];
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number | null = null, // HTTP status, or null if the server couldn't be reached
    readonly body: Record<string, unknown> | null = null, // the server's JSON error, e.g. {error, fingerprint}
  ) {
    super(message);
  }
}

async function request<T>(method: string, url: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (signal?.aborted) throw error; // the caller cancelled; not a connection problem
    throw new ApiError("Can't reach the server. Is `pd-xray serve` running?");
  }
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    let data: Record<string, unknown> | null = null;
    try {
      const json: unknown = await response.json();
      if (json && typeof json === "object") data = json as Record<string, unknown>;
      if (data && "detail" in data) {
        detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // not JSON: keep the status text
    }
    throw new ApiError(detail, response.status, data);
  }
  return response.status === 204 ? (undefined as T) : ((await response.json()) as T);
}

/** One entry of an HDF5 file (see `pd_xray.io.hdf5.HDF5Node`). Paths start with "/". */
export interface Hdf5Node {
  name: string;
  kind: "group" | "dataset" | "soft_link" | "external_link" | "datatype" | "error";
  attrs: Record<string, unknown>;
  shape: number[] | null;
  dtype: string | null;
  chunks: number[] | null;
  compression: string | null;
  stored_bytes: number | null;
  value: unknown; // whole value of a small dataset, else null
  preview: unknown[] | null; // first values of a larger 1D dataset
  target: string | null; // link target, or the first path of an object listed before
  warnings: string[];
}

/** A text file for the File contents page: at most `limit` bytes of it (`truncated` if it is larger). */
export interface TextFile {
  path: string;
  text: string;
  truncated: boolean;
  limit: number;
}

export interface Hdf5Tree {
  path: string;
  nodes: Hdf5Node[];
}

const query = (params: Record<string, string | number>) =>
  new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)]));

export const api = {
  info: () => request<ServerInfo>("GET", "/api/info"),
  list: (path: string | null) =>
    request<Listing>("GET", path === null ? "/api/files" : `/api/files?${query({ path })}`),
  connections: () => request<Connection[]>("GET", "/api/connections"),
  connect: (kind: ConnectionKind, name: string, settings: ConnectionSettings, credentials: Record<string, string>) =>
    request<Connection>("POST", "/api/connections", { kind, name, settings, credentials }),
  disconnect: (id: string) => request<void>("DELETE", `/api/connections/${id}`),
  listRemote: (id: string, path: string) => request<Listing>("GET", `/api/connections/${id}/files?${query({ path })}`),
  inspect: (path: string, connection?: string) =>
    request<Inspection>("GET", `/api/inspect?${query({ path, ...(connection ? { connection } : {}) })}`),
  open: (path: string, options: OpenOptions = {}) =>
    request<DatasetInfo>("POST", "/api/datasets", { path, ...options }),
  /** Everything in an HDF5 file: groups, datasets, links, attributes and the values of small datasets. */
  hdf5Tree: (path: string, connection?: string) =>
    request<Hdf5Tree>("GET", `/api/hdf5/tree?${query({ path, ...(connection ? { connection } : {}) })}`),
  /** A text file (txt, log, CSV, JSON, Markdown) as text, up to the server's size limit. */
  text: (path: string, connection?: string) =>
    request<TextFile>("GET", `/api/text?${query({ path, ...(connection ? { connection } : {}) })}`),
  /** The tomography layout detected in an HDF5 file, or null (then the user picks the datasets). */
  tomoLayout: (path: string, connection?: string) =>
    request<{ layout: TomoLayout | null }>(
      "GET",
      `/api/tomo/layout?${query({ path, ...(connection ? { connection } : {}) })}`,
    ),
  /** Tomograms from the files' projection sequence as one (time, angle, y, x) dataset; layout null: detected. */
  openTomo: (files: string[], connection?: string, layout?: TomoLayout | null, structure?: Partial<TomoStructure>) =>
    request<DatasetInfo>("POST", "/api/tomo", { files, connection, layout, ...structure }),
  /** Projections in each file (structure only), the layout used and the frame shape. */
  tomoCount: (files: string[], connection?: string, layout?: TomoLayout | null) =>
    request<TomoCount>("POST", "/api/tomo/count", { files, connection, layout }),
  /** Job: average the darks and flats, then open a corrected view; the job's result is that dataset. */
  tomoCorrection: (id: string, correction: TomoCorrection) =>
    request<Job>("POST", `/api/datasets/${id}/tomo/correction`, correction),
  /** Open the sinograms of a tomography dataset (raw or corrected) as a new dataset: frame (time, row). */
  tomoSinograms: (id: string) => request<DatasetInfo>("POST", `/api/datasets/${id}/tomo/sinograms`),
  tomoScan: (id: string, timeStep: number) => request<TomoScan>("GET", `/api/datasets/${id}/tomo/${timeStep}`),
  dataset: (id: string) => request<DatasetInfo>("GET", `/api/datasets/${id}`),
  close: (id: string) => request<void>("DELETE", `/api/datasets/${id}`),
  stats: (id: string, frame: number[], pipeline?: string) =>
    request<FrameStats>(
      "GET",
      `/api/datasets/${id}/frames/${frameKey(frame)}/stats` + (pipeline ? `?${query({ pipeline })}` : ""),
    ),
  histogram: (
    id: string,
    frame: number[],
    range: { low: number; high: number } | null,
    pipeline?: string,
    signal?: AbortSignal,
  ) =>
    request<Histogram>(
      "GET",
      `/api/datasets/${id}/frames/${frameKey(frame)}/histogram?` +
        query({ bins: 256, ...(range ?? {}), ...(pipeline ? { pipeline } : {}) }),
      undefined,
      signal,
    ),
  toneCurve: (tone: Tone, signal?: AbortSignal) =>
    request<ToneCurve>(
      "GET",
      `/api/tone-curve?${query({ tone: JSON.stringify(tone), points: 129 })}`,
      undefined,
      signal,
    ),
  operations: () => request<Operation[]>("GET", "/api/operations"),
  preview: (id: string, frame: number[], steps: Step[], client: string, signal?: AbortSignal) =>
    request<Preview>("POST", `/api/datasets/${id}/frames/${frameKey(frame)}/preview`, { steps, client }, signal),
  valueRange: (datasetId: string) => request<Job>("POST", "/api/jobs/value-range", { dataset_id: datasetId }),
  /** Job: copy `source` into the folder `destination`, between any two places. */
  copy: (source: Location, destination: Location, overwrite: boolean, verify: boolean) =>
    request<Job>("POST", "/api/jobs/copy", { source, destination, overwrite, verify }),
  /** Steps of a pipeline file; references may be relative to the dataset's folder. */
  loadPipeline: (path: string) => request<{ path: string; steps: Step[] }>("GET", `/api/pipelines?${query({ path })}`),
  /** Save steps; references inside the dataset's folder are stored relative to it. 409 if the file exists. */
  savePipeline: (path: string, steps: Step[], datasetId: string, overwrite: boolean) =>
    request<{ path: string }>("POST", "/api/pipelines", { path, steps, dataset_id: datasetId, overwrite }),
  run: (body: RunRequest) => request<Job>("POST", "/api/jobs/run", body),
  cancelJob: (id: string) => request<Job>("POST", `/api/jobs/${id}/cancel`),
  /** Reconstructed stores (.zarr folders) as one time series, with its three planes as datasets. */
  openVolume: (paths: string[], connection?: string) =>
    request<VolumeInfo>("POST", "/api/volumes", { paths, connection }),
  volume: (id: string) => request<VolumeInfo>("GET", `/api/volumes/${id}`),
  closeVolume: (id: string) => request<void>("DELETE", `/api/volumes/${id}`),
  /** Label set `name` of an open volume (empty if never saved). */
  labels: (volumeId: string, name: string) =>
    request<LabelsInfo>("GET", `/api/volumes/${volumeId}/labels/${encodeURIComponent(name)}`),
  setLabelClasses: (volumeId: string, name: string, classes: LabelClass[]) =>
    request<LabelsInfo>("PUT", `/api/volumes/${volumeId}/labels/${encodeURIComponent(name)}/classes`, { classes }),
  /** Remove a class in every store; its saved pixels become `replaceWith` (0: not labelled, or another class). */
  removeLabelClass: (volumeId: string, name: string, index: number, replaceWith: number) =>
    request<LabelsInfo & { changed: number }>(
      "DELETE",
      `/api/volumes/${volumeId}/labels/${encodeURIComponent(name)}/classes/${index}?${query({ replace_with: replaceWith })}`,
    ),
  clearLabelSlice: (volumeId: string, name: string, time: number, z: number) =>
    request<LabelsInfo>("DELETE", `/api/volumes/${volumeId}/labels/${encodeURIComponent(name)}/${time}/${z}`),
};

/** Bytes from the server (gzip is undone by the browser), or null for 204 (nothing there). */
async function bytes(url: string, init?: RequestInit): Promise<Uint8Array | null> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch (error) {
    if (init?.signal?.aborted) throw error;
    throw new ApiError("Can't reach the server. Is `pd-xray serve` running?");
  }
  if (!response.ok) {
    const body = (await response.json().catch(() => ({}))) as { detail?: unknown };
    const detail = typeof body.detail === "string" ? body.detail : `${response.status} ${response.statusText}`;
    throw new ApiError(detail, response.status);
  }
  return response.status === 204 ? null : new Uint8Array(await response.arrayBuffer());
}

/** The saved mask of xy slice `z` of time step `time` ((y, x) row by row), or null if not labelled. */
export const readLabelSlice = (volumeId: string, name: string, time: number, z: number, signal?: AbortSignal) =>
  bytes(`/api/volumes/${volumeId}/labels/${encodeURIComponent(name)}/${time}/${z}`, { signal });

/** Save a slice's mask; returns the label set's new state. */
export async function writeLabelSlice(
  volumeId: string,
  name: string,
  time: number,
  z: number,
  mask: Uint8Array,
): Promise<LabelsInfo> {
  const body = await gzip(mask);
  const answer = await bytes(`/api/volumes/${volumeId}/labels/${encodeURIComponent(name)}/${time}/${z}`, {
    method: "PUT",
    body,
    headers: { "Content-Type": "application/gzip" },
  });
  return JSON.parse(new TextDecoder().decode(answer!)) as LabelsInfo;
}

/** Connected pixels of an xy slice within `tolerance` (1/pixel) of pixel (row, column): 0/1 per pixel. */
export const volumeRegion = (
  volumeId: string,
  where: { time: number; z: number; row: number; column: number; tolerance: number },
) => bytes(`/api/volumes/${volumeId}/region?${query({ ...where })}`) as Promise<Uint8Array>;

/** 3D cut-away view of one time step (rendered by the server, seconds the first time). */
export interface CutawayView {
  time: number;
  vmin: number;
  vmax: number;
  elevation: number;
  azimuth: number;
  size: number;
}

export function cutawayUrl(volumeId: string, view: CutawayView): string {
  return `/api/volumes/${volumeId}/cutaway.png?${query({ ...view })}`;
}

/** The 3D cut-away image; errors carry the server's message. */
export async function fetchCutaway(volumeId: string, view: CutawayView): Promise<Blob> {
  let response: Response;
  try {
    response = await fetch(cutawayUrl(volumeId, view));
  } catch {
    throw new ApiError("Can't reach the server. Is `pd-xray serve` running?");
  }
  if (!response.ok) {
    const body = (await response.json().catch(() => ({}))) as { detail?: unknown };
    const detail = typeof body.detail === "string" ? body.detail : `${response.status} ${response.statusText}`;
    throw new ApiError(detail, response.status);
  }
  return response.blob();
}

/** Frame index in URL form: "12", "3,40", or "-" for a single-frame dataset. */
export function frameKey(frame: number[]): string {
  return frame.length ? frame.join(",") : "-";
}

/**
 * URL of one tile. `level` is the server's level: 0 is full resolution, n is shrunk by 2**n. `pipeline` (from a
 * preview) shows the processed frame.
 */
export function tileUrl(
  id: string,
  frame: number[],
  level: number,
  column: number,
  row: number,
  display: Display,
  pipeline?: string,
): string {
  const params = query({
    vmin: display.vmin,
    vmax: display.vmax,
    cmap: display.cmap,
    ...(pipeline ? { pipeline } : {}),
    ...(isDefaultTone(display.tone) ? {} : { tone: JSON.stringify(display.tone) }),
  });
  return `/api/datasets/${id}/frames/${frameKey(frame)}/tiles/${level}/${column}_${row}.${display.format}?${params}`;
}

/** File formats for "save the slice": png is the rendered 8-bit view, tiff the raw data values. */
export type DownloadFormat = "png" | "tiff";

/**
 * URL of the whole current frame as one downloadable file. `png` is the rendered view (contrast, colour map and tone
 * from `display`), `tiff` the raw data values (display is ignored). `pipeline` (from a preview) exports the processed
 * frame.
 */
export function imageUrl(
  id: string,
  frame: number[],
  fmt: DownloadFormat,
  display?: Display,
  pipeline?: string,
): string {
  const params = query({
    ...(display && fmt === "png"
      ? {
          vmin: display.vmin,
          vmax: display.vmax,
          cmap: display.cmap,
          ...(isDefaultTone(display.tone) ? {} : { tone: JSON.stringify(display.tone) }),
        }
      : {}),
    ...(pipeline ? { pipeline } : {}),
  });
  const q = params.toString();
  return `/api/datasets/${id}/frames/${frameKey(frame)}/image.${fmt}` + (q ? `?${q}` : "");
}

/** The whole frame as file bytes (see `imageUrl`); errors carry the server's message. */
export const frameImage = (id: string, frame: number[], fmt: DownloadFormat, display?: Display, pipeline?: string) =>
  bytes(imageUrl(id, frame, fmt, display, pipeline)) as Promise<Uint8Array>;

/** The current slice mask as file bytes: raw class indices (0 = not labelled), png as 8-bit grey or tiff uint8. */
export async function maskImage(volumeId: string, mask: Uint8Array, fmt: DownloadFormat): Promise<Uint8Array> {
  const body = await gzip(mask);
  return (await bytes(`/api/volumes/${volumeId}/mask-image.${fmt}`, {
    method: "POST",
    body,
    headers: { "Content-Type": "application/gzip" },
  }))!;
}

export const DEFAULT_TONE: Tone = {
  exposure: 0,
  contrast: 0,
  highlights: 0,
  shadows: 0,
  whites: 0,
  blacks: 0,
  curve: [
    [0, 0],
    [1, 1],
  ],
};

export function isDefaultTone(tone: Tone): boolean {
  const { curve, ...sliders } = tone;
  return Object.values(sliders).every((v) => v === 0) && JSON.stringify(curve) === JSON.stringify(DEFAULT_TONE.curve);
}

/** Otsu thresholds (1/pixel) splitting an xy slice, blurred by `sigma` pixels, into `bands` intensity bands. */
export const volumeThresholds = (volumeId: string, body: { time: number; z: number; bands: number; sigma: number }) =>
  request<{ thresholds: number[] }>("POST", `/api/volumes/${volumeId}/thresholds`, body);

/** Each pixel's intensity band for these thresholds (0 lowest; 255: no value). */
export const volumeBands = (
  volumeId: string,
  body: { time: number; z: number; thresholds: number[]; sigma: number },
  signal?: AbortSignal,
) =>
  bytes(`/api/volumes/${volumeId}/bands`, {
    method: "POST",
    body: JSON.stringify(body),
    headers: { "Content-Type": "application/json" },
    signal,
  }) as Promise<Uint8Array>;

export type CleanOperation = "remove_small" | "fill_holes" | "erode" | "dilate" | "open" | "close" | "split";

/** A slice mask tidied on the server (see `pd_xray.processing.clean_labels`); `value` null: every class. */
export async function cleanMask(
  volumeId: string,
  mask: Uint8Array,
  operation: CleanOperation,
  size: number,
  value: number | null,
): Promise<Uint8Array> {
  const params = query({ operation, size, ...(value === null ? {} : { value }) });
  const body = await gzip(mask);
  return (await bytes(`/api/volumes/${volumeId}/clean?${params}`, {
    method: "POST",
    body,
    headers: { "Content-Type": "application/gzip" },
  }))!;
}

/** Train a classifier on the labelled (brush) pixels of a slice and predict the whole slice (see
 * `pd_xray.processing.segment_from_labels`). `mask` is the current scribbles; returns the predicted (y, x) mask. */
export async function smartSegment(
  volumeId: string,
  mask: Uint8Array,
  where: { time: number; z: number },
  signal?: AbortSignal,
): Promise<Uint8Array | null> {
  const body = await gzip(mask);
  return bytes(`/api/volumes/${volumeId}/segment?${query(where)}`, {
    method: "POST",
    body,
    headers: { "Content-Type": "application/gzip" },
    signal,
  }) as Promise<Uint8Array>;
}
