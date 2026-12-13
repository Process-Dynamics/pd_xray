// Save bytes the browser already holds as a file download (no server round trip for the save itself).

/** Trigger a "Save as" of `data` under `filename` by clicking a temporary object-URL link. */
export function saveFile(data: Uint8Array | Blob, filename: string): void {
  const blob = data instanceof Blob ? data : new Blob([data as BlobPart]);
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
