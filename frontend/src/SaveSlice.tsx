// "Save slice": download the frame on screen as an image file. PNG is the rendered view (contrast, colour map and
// tone, exactly as shown); TIFF keeps the raw data values (native dtype, or float32 for a processed view). On the
// Labelling page the slice's label mask (raw class indices) can be saved too, in either format.

import { useState } from "react";

import { type Display, type DownloadFormat, frameImage, maskImage } from "./api";
import { saveFile } from "./download";

/** The frame on screen: its dataset, index, display settings and (for a processed view) its preview pipeline. */
export interface ImageTarget {
  datasetId: string;
  frame: number[];
  display: Display;
  pipeline?: string;
}

/** The label mask of the slice on screen (Labelling page): the volume and the current mask bytes, or null if none. */
export interface MaskTarget {
  volumeId: string;
  mask: () => Uint8Array | null;
}

interface Props {
  /** Base file name (the dataset or volume name). */
  name: string;
  /** The image to save, or null when nothing is open. */
  image: ImageTarget | null;
  /** The label mask to save, if the page has one. */
  mask?: MaskTarget;
  onError: (message: string) => void;
}

const extension = (fmt: DownloadFormat) => (fmt === "tiff" ? "tif" : "png");

export function SaveSlice({ name, image, mask, onError }: Props) {
  const [busy, setBusy] = useState(false);
  if (!image) return null;

  const run = async (label: string, fmt: DownloadFormat, fetchBytes: () => Promise<Uint8Array>) => {
    setBusy(true);
    try {
      saveFile(await fetchBytes(), `${label}.${extension(fmt)}`);
    } catch (error) {
      onError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  };

  const stem = `${name}_${image.frame.join("-")}`;
  const saveImage = (fmt: DownloadFormat) =>
    void run(stem, fmt, () => frameImage(image.datasetId, image.frame, fmt, image.display, image.pipeline));
  const saveMask = (fmt: DownloadFormat) =>
    void run(`${stem}_mask`, fmt, () => {
      const data = mask!.mask();
      if (!data) return Promise.reject(new Error("This slice has no labels to save as an image."));
      return maskImage(mask!.volumeId, data, fmt);
    });

  return (
    <section>
      <h3>Save slice</h3>
      <div className="button-row">
        <button
          disabled={busy}
          onClick={() => saveImage("png")}
          title="The view as shown: 8-bit, with contrast, colour map and tone"
        >
          Image PNG
        </button>
        <button
          disabled={busy}
          onClick={() => saveImage("tiff")}
          title="The raw data values at full resolution (native dtype)"
        >
          Image TIFF
        </button>
      </div>
      {mask && (
        <div className="button-row">
          <button
            disabled={busy}
            onClick={() => saveMask("png")}
            title="The label mask (raw class indices, 0 = not labelled) as an 8-bit grey PNG"
          >
            Mask PNG
          </button>
          <button
            disabled={busy}
            onClick={() => saveMask("tiff")}
            title="The label mask (raw class indices, 0 = not labelled) as a uint8 TIFF"
          >
            Mask TIFF
          </button>
        </div>
      )}
    </section>
  );
}
