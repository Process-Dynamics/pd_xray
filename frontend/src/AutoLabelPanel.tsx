// Pre-annotation for the Labelling page: a first labelling by value, then cleanup, as guidance for hand labelling.
//
// Thresholds: "Find thresholds" asks the server for Otsu (2 bands) or multi-Otsu (3-6 bands) thresholds of the
// slice's real values (1/pixel, blurred by `sigma` pixels against noise); sliders move them. Each band (dark to
// bright) is given a class or left unlabelled. The result shows as a preview over the labels; Apply (Enter) puts it
// in the mask as one undo step (its unlabelled pixels keep what is there; locked classes never change), Discard
// (Escape) drops it. Thresholds stay for the next slice (press Preview there).
// Cleanup: remove small objects, fill holes, erode, dilate, open, close, split touching objects; on the preview or on
// the slice's labels (one undo step). Classes never take each other's pixels.

import { type MutableRefObject, useEffect, useMemo, useRef, useState } from "react";

import { cleanMask, type CleanOperation, smartSegment, volumeBands, volumeThresholds } from "./api";
import { formatValue } from "./format";
import { InfoBubble } from "./InfoBubble";
import { bandsToMask, type LabelClass } from "./labels";

const CLEAN: { value: CleanOperation; label: string; size: string; title: string }[] = [
  { value: "remove_small", label: "Remove small objects", size: "smaller than (px)", title: "Drop specks" },
  { value: "fill_holes", label: "Fill holes", size: "up to (px; 0: all)", title: "Fill unlabelled holes in a class" },
  { value: "erode", label: "Erode", size: "radius (px)", title: "Shrink borders" },
  { value: "dilate", label: "Dilate", size: "radius (px)", title: "Grow into unlabelled pixels" },
  { value: "open", label: "Open", size: "radius (px)", title: "Erode then dilate: removes thin parts and specks" },
  { value: "close", label: "Close", size: "radius (px)", title: "Dilate then erode: fills thin gaps" },
  {
    value: "split",
    label: "Split touching (watershed)",
    size: "min. distance (px)",
    title: "Separate touching objects of a class with an unlabelled line",
  },
];
const BANDS_DELAY_MS = 200;

interface Props {
  volumeId: string;
  time: number;
  z: number;
  classes: LabelClass[];
  /** The contrast window: threshold slider range and step. */
  vmin: number;
  vmax: number;
  /** The slice's current mask (for cleanup on the labels), or null while loading. */
  mask: () => Uint8Array | null;
  track: <T>(label: string, work: Promise<T>) => Promise<T | undefined>;
  onPreview: (preview: Uint8Array | null) => void;
  onApply: (result: Uint8Array, keepZeros: boolean) => void;
  /** The page calls this to drop the preview when a manual edit has committed it into the labels. */
  commitRef: MutableRefObject<() => void>;
}

export function AutoLabelPanel(props: Props) {
  const { volumeId, time, z, classes, vmin, vmax, track, onPreview } = props;
  const [count, setCount] = useState(2);
  const [sigma, setSigma] = useState(1);
  const [thresholds, setThresholds] = useState<number[] | null>(null);
  const [mapping, setMapping] = useState<number[]>([]);
  const [bands, setBands] = useState<Uint8Array | null>(null);
  const [cleaned, setCleaned] = useState<Uint8Array | null>(null);
  const [segmented, setSegmented] = useState<Uint8Array | null>(null);
  const [operation, setOperation] = useState<CleanOperation>("remove_small");
  const [size, setSize] = useState(20);
  const [target, setTarget] = useState<number | null>(null);
  const request = useRef<{ timer: number | null; controller: AbortController | null }>({
    timer: null,
    controller: null,
  });

  // A removed class leaves the bands and the cleanup target.
  useEffect(() => {
    const known = new Set(classes.map((c) => c.index));
    setMapping((m) => (m.every((v) => v === 0 || known.has(v)) ? m : m.map((v) => (known.has(v) ? v : 0))));
    setTarget((t) => (t === null || known.has(t) ? t : null));
  }, [classes]);
  const preview = useMemo(
    () => cleaned ?? segmented ?? (bands && bandsToMask(bands, mapping)),
    [cleaned, segmented, bands, mapping],
  );
  useEffect(() => onPreview(preview), [preview, classes, onPreview]); // classes: recolour
  const drop = () => {
    if (request.current.timer !== null) window.clearTimeout(request.current.timer);
    request.current.controller?.abort();
    setBands(null);
    setCleaned(null);
    setSegmented(null);
  };
  props.commitRef.current = drop; // so the overlay can drop the preview once a manual edit has committed it
  useEffect(drop, [volumeId, time, z]); // another slice: its own preview
  useEffect(() => () => onPreview(null), [onPreview]);

  /** Bands of the current slice for these thresholds (debounced; a newer request cancels an older one). */
  const showBands = (next: number[], delay = BANDS_DELAY_MS) => {
    if (request.current.timer !== null) window.clearTimeout(request.current.timer);
    request.current.timer = window.setTimeout(() => {
      request.current.timer = null;
      request.current.controller?.abort();
      const controller = new AbortController();
      request.current.controller = controller;
      void track(
        "Pre-annotation preview",
        volumeBands(volumeId, { time, z, thresholds: next, sigma }, controller.signal),
      ).then((result) => {
        if (!result || controller.signal.aborted) return;
        setBands(result);
        setCleaned(null);
        setSegmented(null);
      });
    }, delay);
  };

  const find = async () => {
    const found = await track("Finding thresholds", volumeThresholds(volumeId, { time, z, bands: count, sigma }));
    if (!found) return;
    setThresholds(found.thresholds);
    if (mapping.length !== count) {
      // dark band unlabelled, then the classes in order (e.g. pores | Al | IMC)
      setMapping(Array.from({ length: count }, (_, i) => (i === 0 ? 0 : (classes[i - 1]?.index ?? 0))));
    }
    showBands(found.thresholds, 0);
  };

  const moveThreshold = (i: number, value: number) => {
    if (!thresholds) return;
    const next = [...thresholds];
    const step = (vmax - vmin) / 1000 || 1e-9;
    next[i] = Math.min(next[i + 1] ?? Infinity, Math.max(next[i - 1] ?? -Infinity, value));
    if (i > 0 && next[i] <= next[i - 1]!) next[i] = next[i - 1]! + step;
    if (i + 1 < next.length && next[i] >= next[i + 1]!) next[i] = next[i + 1]! - step;
    setThresholds(next);
    showBands(next);
  };

  const apply = () => {
    if (!preview) return;
    props.onApply(preview, true);
    drop();
  };

  const smartSeg = async () => {
    const source = props.mask();
    if (!source) return;
    const result = await track("Smart segment (training a classifier)", smartSegment(volumeId, source, { time, z }));
    if (!result) return;
    setBands(null);
    setCleaned(null);
    setSegmented(result);
  };

  const clean = async (onPreviewOnly: boolean) => {
    const source = onPreviewOnly ? preview : props.mask();
    if (!source) return;
    const label = CLEAN.find((c) => c.value === operation)!.label;
    const result = await track(
      `${label} (${onPreviewOnly ? "preview" : "labels"})`,
      cleanMask(volumeId, source, operation, size, target),
    );
    if (!result) return;
    if (onPreviewOnly) setCleaned(result);
    else props.onApply(result, false);
  };

  // Enter applies and Escape drops the preview (not while typing in a field).
  const keys = useRef<(event: KeyboardEvent) => void>(() => undefined);
  keys.current = (event) => {
    const element = event.target as HTMLElement | null;
    if (!preview || (element && (element.tagName === "INPUT" || element.tagName === "SELECT"))) return;
    if (event.key === "Enter") apply();
    else if (event.key === "Escape") drop();
    else return;
    event.preventDefault();
    event.stopImmediatePropagation();
  };
  useEffect(() => {
    const listener = (event: KeyboardEvent) => keys.current(event);
    window.addEventListener("keydown", listener, true); // before the page's own Enter/Escape
    return () => window.removeEventListener("keydown", listener, true);
  }, []);

  const range = (value: number) => ({ min: Math.min(vmin, value), max: Math.max(vmax, value) });
  const sizeLabel = CLEAN.find((c) => c.value === operation)!.size;
  return (
    <>
      <h3>
        Auto-label (pre-annotation)
        <InfoBubble title="Auto-label">
          A quick first labelling by brightness. Find thresholds splits the slice into intensity bands (2 = Otsu, 3–6 =
          multi-Otsu); assign each band to a class or leave it unlabelled. It shows as a preview over the image — Apply
          (Enter) turns it into labels, or just start editing with a tool and it is applied for you. A starting point to
          correct by hand, not a final answer.
        </InfoBubble>
      </h3>
      <div className="label-row">
        <label title="Intensity bands: 2 = Otsu, 3-6 = multi-Otsu">
          Bands{" "}
          <select value={count} onChange={(e) => setCount(Number(e.target.value))}>
            {[2, 3, 4, 5, 6].map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </label>
        <label title="Gaussian blur before thresholding, in pixels (0: none); smooths band edges in noisy slices">
          Blur{" "}
          <input
            type="number"
            className="slider-number"
            min={0}
            max={20}
            step={0.5}
            value={sigma}
            onChange={(e) => e.target.value !== "" && setSigma(Math.max(0, Number(e.target.value)))}
          />
        </label>
        <button onClick={() => void find()} title="Otsu thresholds of this slice's values">
          Find thresholds
        </button>
      </div>
      {thresholds && (
        <>
          <ol className="auto-bands">
            {mapping.map((value, band) => (
              <li key={band}>
                <span className="muted">
                  {band === 0 ? "darkest" : band === mapping.length - 1 ? "brightest" : `band ${band + 1}`}
                </span>
                <select
                  value={value}
                  onChange={(e) => setMapping((m) => m.map((v, i) => (i === band ? Number(e.target.value) : v)))}
                >
                  <option value={0}>— not labelled</option>
                  {classes.map((c) => (
                    <option key={c.index} value={c.index}>
                      {c.name}
                    </option>
                  ))}
                </select>
                {band < thresholds.length && (
                  <label className="auto-threshold" title="Threshold to the next band (1/pixel)">
                    <input
                      type="range"
                      {...range(thresholds[band]!)}
                      step={(vmax - vmin) / 1000 || 1e-9}
                      value={thresholds[band]}
                      onChange={(e) => moveThreshold(band, Number(e.target.value))}
                    />
                    <span>{formatValue(thresholds[band]!)}</span>
                  </label>
                )}
              </li>
            ))}
          </ol>
          <div className="label-actions">
            <button onClick={() => showBands(thresholds, 0)} title="Preview these thresholds on this slice">
              Preview
            </button>
            <button
              className="primary"
              disabled={!preview}
              onClick={apply}
              title="Put the preview into the labels (Enter)"
            >
              Apply
            </button>
            <button disabled={!preview} onClick={drop} title="Drop the preview (Escape)">
              Discard
            </button>
          </div>
        </>
      )}
      <h3>
        Smart segment (train from labels)
        <InfoBubble title="Smart segment">
          Paint a few strokes of each class with the brush, then this trains a classifier (random forest on intensity,
          edge and texture features) on those pixels and labels the whole slice from it. Unlike thresholds it uses local
          structure, so it can separate phases that look alike in brightness but differ in texture (e.g. dendrites vs.
          liquid). It shows as a preview — Apply (Enter) to keep it, then correct by hand. The more representative your
          strokes, the better.
        </InfoBubble>
      </h3>
      <div className="label-actions">
        <button onClick={() => void smartSeg()} title="Train on your brush strokes and label the whole slice">
          Segment from my labels
        </button>
        <button
          className="primary"
          disabled={!segmented}
          onClick={apply}
          title="Put the prediction into the labels (Enter)"
        >
          Apply
        </button>
        <button disabled={!segmented} onClick={drop} title="Drop the prediction (Escape)">
          Discard
        </button>
      </div>
      <h3>
        Cleanup
        <InfoBubble title="Cleanup">
          Tidy labels with morphology: remove small specks, fill holes, erode or dilate borders, open/close, or split
          touching objects of a class. Run it on the auto-label preview, or on the saved labels of this slice (one undo
          step). Pick one class or every class.
        </InfoBubble>
      </h3>
      <div className="label-row">
        <select
          value={operation}
          onChange={(e) => setOperation(e.target.value as CleanOperation)}
          title={CLEAN.find((c) => c.value === operation)!.title}
        >
          {CLEAN.map((c) => (
            <option key={c.value} value={c.value} title={c.title}>
              {c.label}
            </option>
          ))}
        </select>
        <select value={target ?? ""} onChange={(e) => setTarget(e.target.value === "" ? null : Number(e.target.value))}>
          <option value="">every class</option>
          {classes.map((c) => (
            <option key={c.index} value={c.index}>
              {c.name}
            </option>
          ))}
        </select>
      </div>
      <label className="label-row">
        {sizeLabel}
        <input
          type="number"
          className="slider-number"
          min={0}
          max={1000}
          value={size}
          onChange={(e) => e.target.value !== "" && setSize(Math.max(0, Math.round(Number(e.target.value))))}
        />
      </label>
      <div className="label-actions">
        <button disabled={!preview} onClick={() => void clean(true)} title="Clean the pre-annotation preview">
          On preview
        </button>
        <button onClick={() => void clean(false)} title="Clean this slice's labels (one undo step)">
          On labels
        </button>
      </div>
    </>
  );
}
