// Drawing layer of the Labelling page, on top of an OpenSeadragon viewer that shows the slice (one image, 1 viewport
// unit wide). Holds the current slice's mask, paints it in class colours on a canvas over the viewer (redrawn when the
// view moves), turns pointer input into tool edits and keeps the undo history of the slice.
//
// Brush and eraser paint while dragging (the view doesn't pan); polygon, fill and wand act on clicks, so dragging
// still pans with them. The pan tool (or a held Space key, see `setState`) never edits.

import OpenSeadragon from "openseadragon";

import {
  applyResult,
  type Change,
  changeBetween,
  colourise,
  editable,
  fillPolygon,
  fillRegion,
  type LabelClass,
  type Mask,
  palette,
  revert,
  stroke,
} from "./labels";

export type Tool = "pan" | "brush" | "eraser" | "polygon" | "fill" | "wand";

export interface OverlayState {
  tool: Tool;
  /** Brush/eraser radius in image pixels. */
  radius: number;
  classes: LabelClass[];
  active: LabelClass | null;
  /** Eraser removes only the active class (else every unlocked class). */
  eraseActiveOnly: boolean;
  visible: boolean;
  /** Mask overlay opacity, 0 to 1. */
  opacity: number;
  /** Space held: pan whatever the tool. */
  panning: boolean;
}

export interface OverlayCallbacks {
  /** The mask changed (an edit, undo or redo). */
  onEdit: () => void;
  /** Undo/redo steps available, or a selection/polygon waiting for Enter. */
  onHistory: (undo: number, redo: number, pending: string | null) => void;
  /** Pixels connected to (row, column) with similar values (server), 0/1 each. */
  region: (row: number, column: number) => Promise<Uint8Array>;
  /** A manual edit committed the pre-annotation preview: the panel should drop it so it doesn't come back. */
  onPreviewCommitted: () => void;
  onError: (message: string) => void;
}

const MAX_UNDO = 40;
const SELECTION = 0xa000ffff; // yellow, semi-transparent (little-endian RGBA word)

export class LabelOverlay {
  private readonly canvas = document.createElement("canvas");
  private readonly colours = document.createElement("canvas"); // the mask in class colours, one pixel per voxel
  private readonly selectionCanvas = document.createElement("canvas");
  private readonly previewCanvas = document.createElement("canvas"); // pre-annotation preview in class colours
  private image: ImageData | null = null;
  private pixels: Uint32Array | null = null;
  private mask: Mask | null = null;
  private state: OverlayState;
  private undoStack: Change[] = [];
  private redoStack: Change[] = [];
  private before: Uint8Array | null = null; // the mask when the current stroke started
  private last: [number, number] | null = null;
  private vertices: [number, number][] = [];
  private selection: Uint8Array | null = null;
  private pointer: [number, number] | null = null; // image coordinates under the mouse
  private pan: { x: number; y: number; id: number } | null = null; // middle-button (wheel) drag moves the image
  private preview: Uint8Array | null = null;
  private generation = 0; // a new slice invalidates pending region requests
  private readonly handlers: [string, OpenSeadragon.EventHandler<never>][] = [];

  constructor(
    private readonly osd: OpenSeadragon.Viewer,
    private readonly callbacks: OverlayCallbacks,
    state: OverlayState,
  ) {
    this.state = state;
    this.canvas.className = "label-overlay";
    osd.element.appendChild(this.canvas);
    const on = (name: string, handler: (event: never) => void) => {
      osd.addHandler(name as keyof OpenSeadragon.ViewerEventMap, handler as never);
      this.handlers.push([name, handler as never]);
    };
    on("update-viewport", () => this.draw());
    on("resize", () => this.draw());
    on("canvas-press", (e: OpenSeadragon.CanvasPressEvent) => this.press(e));
    on("canvas-drag", (e: OpenSeadragon.CanvasDragEvent) => this.drag(e));
    on("canvas-drag-end", (e: OpenSeadragon.CanvasDragEvent) => this.dragEnd(e));
    on("canvas-release", () => this.release());
    on("canvas-click", (e: OpenSeadragon.CanvasClickEvent) => this.click(e));
    on("canvas-double-click", (e: OpenSeadragon.CanvasDoubleClickEvent) => this.doubleClick(e));
    osd.element.addEventListener("pointermove", this.move);
    osd.element.addEventListener("pointerleave", this.leave);
    osd.element.addEventListener("pointerdown", this.panStart); // middle button pans whatever the tool
    osd.element.addEventListener("pointerup", this.panEnd);
    osd.element.addEventListener("pointercancel", this.panEnd);
  }

  destroy(): void {
    for (const [name, handler] of this.handlers) {
      this.osd.removeHandler(name as keyof OpenSeadragon.ViewerEventMap, handler as never);
    }
    this.osd.element.removeEventListener("pointermove", this.move);
    this.osd.element.removeEventListener("pointerleave", this.leave);
    this.osd.element.removeEventListener("pointerdown", this.panStart);
    this.osd.element.removeEventListener("pointerup", this.panEnd);
    this.osd.element.removeEventListener("pointercancel", this.panEnd);
    this.canvas.remove();
  }

  /** Show and edit this mask (a new slice: history, polygon and selection are cleared). null: nothing to edit. */
  setMask(mask: Mask | null): void {
    this.generation++;
    this.mask = mask;
    this.undoStack = [];
    this.redoStack = [];
    this.before = null;
    this.last = null;
    this.vertices = [];
    this.selection = null;
    this.preview = null;
    if (mask) {
      for (const c of [this.colours, this.selectionCanvas, this.previewCanvas]) {
        c.width = mask.width;
        c.height = mask.height;
      }
      this.image = new ImageData(mask.width, mask.height);
      this.pixels = new Uint32Array(this.image.data.buffer);
      this.recolour();
    }
    this.history();
    this.draw();
  }

  setState(state: OverlayState): void {
    const recolour = state.classes !== this.state.classes;
    if (state.tool !== this.state.tool) {
      this.vertices = [];
      this.selection = null;
      this.history();
    }
    this.state = state;
    this.canvas.style.cursor = this.editing() && state.tool !== "pan" ? "crosshair" : "";
    if (recolour) this.recolour();
    this.draw();
  }

  undo(): void {
    const change = this.undoStack.pop();
    if (!change || !this.mask) return;
    this.redoStack.push(revert(this.mask, change));
    this.edited(change);
  }

  redo(): void {
    const change = this.redoStack.pop();
    if (!change || !this.mask) return;
    this.undoStack.push(revert(this.mask, change));
    this.edited(change);
  }

  /** Enter: close the polygon, or apply the wand selection, with the active class. */
  commit(): void {
    const value = this.paintValue();
    if (!this.mask || value === null) return;
    if (this.vertices.length >= 3) {
      const before = this.mask.data.slice();
      fillPolygon(this.mask, this.vertices, value, editable(this.state.classes));
      this.vertices = [];
      this.record(before);
    } else if (this.selection) {
      const before = this.mask.data.slice();
      fillRegion(this.mask, this.selection, value, editable(this.state.classes));
      this.selection = null;
      this.record(before);
    }
    this.history();
    this.draw();
  }

  /** Escape: drop the polygon or selection. */
  cancel(): void {
    this.vertices = [];
    this.selection = null;
    this.history();
    this.draw();
  }

  /** Backspace: remove the polygon's last vertex. */
  removeVertex(): void {
    this.vertices.pop();
    this.history();
    this.draw();
  }

  /** Show a pre-annotation preview (class values per pixel, 0 = nothing) over the labels, or hide it (null). */
  setPreview(preview: Uint8Array | null): void {
    this.preview = preview;
    if (preview && this.mask) {
      const image = new ImageData(this.mask.width, this.mask.height);
      colourise({ ...this.mask, data: preview }, palette(this.state.classes), new Uint32Array(image.data.buffer));
      this.previewCanvas.getContext("2d")!.putImageData(image, 0, 0);
    }
    this.draw();
  }

  /**
   * Put `result` into the mask as one undo step, never changing locked classes. `keepZeros`: its 0 pixels leave
   * the mask as it is (a pre-annotation preview); otherwise they clear it (a cleaned copy of the mask).
   */
  applyMask(result: Uint8Array, keepZeros: boolean): void {
    if (!this.mask || result.length !== this.mask.data.length) return;
    const before = this.mask.data.slice();
    applyResult(this.mask, result, editable(this.state.classes), keepZeros);
    this.record(before);
  }

  /**
   * After a class was removed: its pixels in this slice become `to`. Clears the undo history (undoing could bring
   * back the removed value). Returns whether the slice changed.
   */
  replaceValue(from: number, to: number): boolean {
    if (!this.mask) return false;
    let changed = false;
    for (let k = 0; k < this.mask.data.length; k++) {
      if (this.mask.data[k] === from) {
        this.mask.data[k] = to;
        changed = true;
      }
    }
    this.undoStack = [];
    this.redoStack = [];
    this.preview = null;
    this.recolour();
    this.history();
    this.draw();
    if (changed) this.callbacks.onEdit();
    return changed;
  }

  /** Remove every unlocked label of the slice (one undo step). */
  clearAll(): void {
    if (!this.mask) return;
    const before = this.mask.data.slice();
    fillRegion(this.mask, new Uint8Array(this.mask.data.length).fill(1), 0, editable(this.state.classes));
    this.record(before);
  }

  /**
   * A manual edit is starting while a pre-annotation preview is shown. Make the preview real first (one undo step),
   * so the edit lands on top of editable labels rather than under a preview that hides it. The panel is told to drop
   * its preview so it does not reappear. No preview: nothing to do.
   */
  private consumePreview(): void {
    if (!this.preview || !this.mask) return;
    const result = this.preview;
    this.preview = null;
    const before = this.mask.data.slice();
    applyResult(this.mask, result, editable(this.state.classes), true);
    this.callbacks.onPreviewCommitted();
    this.record(before); // records the undo step (if anything changed), recolours and redraws without the preview
    this.draw();
  }

  // Pointer input

  private editing(): boolean {
    return this.mask !== null && !this.state.panning;
  }

  private at(position: OpenSeadragon.Point): [number, number] {
    const point = this.osd.viewport.viewerElementToViewportCoordinates(position);
    const width = this.mask?.width ?? 1;
    return [point.x * width, point.y * width];
  }

  /** The value an edit writes, or null (with a message) if the active class can't be painted. */
  private paintValue(): number | null {
    const active = this.state.active;
    if (!active) {
      this.callbacks.onError("Add a class first (Classes panel).");
      return null;
    }
    if (active.locked) {
      this.callbacks.onError(`'${active.name}' is locked: unlock it to paint it.`);
      return null;
    }
    return active.index;
  }

  private painting(): boolean {
    return this.editing() && (this.state.tool === "brush" || this.state.tool === "eraser");
  }

  private press(event: OpenSeadragon.CanvasPressEvent): void {
    if (!this.painting() || !this.mask) return;
    const value = this.state.tool === "brush" ? this.paintValue() : 0;
    if (value === null) return;
    this.consumePreview();
    this.before = this.mask.data.slice();
    this.last = this.at(event.position);
    this.paint(this.last, this.last);
  }

  private drag(event: OpenSeadragon.CanvasDragEvent): void {
    if (!this.painting()) return;
    event.preventDefaultAction = true; // paint, don't pan
    if (!this.before || !this.last) return;
    const point = this.at(event.position);
    this.paint(this.last, point);
    this.last = point;
    this.pointer = point;
  }

  private dragEnd(event: OpenSeadragon.CanvasDragEvent): void {
    if (this.painting()) event.preventDefaultAction = true; // no flick
  }

  private release(): void {
    if (!this.before) return;
    const before = this.before;
    this.before = null;
    this.last = null;
    this.record(before);
  }

  private paint(from: [number, number], to: [number, number]): void {
    const mask = this.mask!;
    const { tool, radius, active, eraseActiveOnly, classes } = this.state;
    const value = tool === "brush" ? active!.index : 0;
    const only = tool === "eraser" && eraseActiveOnly && active ? active.index : null;
    const [x0, y0, x1, y1] = [from[0], from[1], to[0], to[1]].map(Math.floor) as [number, number, number, number];
    stroke(mask, x0, y0, x1, y1, radius, value, editable(classes), only);
    const left = Math.max(0, Math.min(x0, x1) - radius);
    const top = Math.max(0, Math.min(y0, y1) - radius);
    const right = Math.min(mask.width - 1, Math.max(x0, x1) + radius);
    const bottom = Math.min(mask.height - 1, Math.max(y0, y1) + radius);
    if (right >= left && bottom >= top)
      this.recolour({ x: left, y: top, width: right - left + 1, height: bottom - top + 1 });
    this.draw();
  }

  private click(event: OpenSeadragon.CanvasClickEvent): void {
    if (!this.editing() || !event.quick || !this.mask) return;
    const tool = this.state.tool;
    const [x, y] = this.at(event.position);
    const inside = x >= 0 && y >= 0 && x < this.mask.width && y < this.mask.height;
    if (tool === "polygon") {
      event.preventDefaultAction = true;
      if (this.vertices.length === 0) this.consumePreview(); // starting a polygon over the preview
      this.vertices.push([x, y]);
      this.history();
      this.draw();
    } else if ((tool === "fill" || tool === "wand") && inside) {
      event.preventDefaultAction = true;
      if (tool === "fill" && this.paintValue() === null) return;
      this.consumePreview();
      const generation = this.generation;
      this.callbacks.region(Math.floor(y), Math.floor(x)).then(
        (region) => {
          if (generation !== this.generation || !this.mask) return; // another slice by now
          if (tool === "wand") {
            this.selection = region;
            this.showSelection();
            this.history();
            this.draw();
            return;
          }
          const value = this.paintValue();
          if (value === null) return;
          const before = this.mask.data.slice();
          fillRegion(this.mask, region, value, editable(this.state.classes));
          this.record(before);
        },
        (error: unknown) => this.callbacks.onError(error instanceof Error ? error.message : String(error)),
      );
    }
  }

  private doubleClick(event: OpenSeadragon.CanvasDoubleClickEvent): void {
    if (!this.editing() || this.state.tool === "pan") return;
    event.preventDefaultAction = true; // no zoom while labelling
    if (this.state.tool === "polygon") {
      this.vertices.pop(); // the double click's second click added a vertex at the same place
      this.commit();
    }
  }

  private readonly move = (event: PointerEvent) => {
    if (this.pan) {
      // OpenSeadragon only tracks the primary button, so we pan on the middle button ourselves.
      const delta = this.osd.viewport.deltaPointsFromPixels(
        new OpenSeadragon.Point(event.clientX - this.pan.x, event.clientY - this.pan.y),
      );
      this.osd.viewport.panBy(delta.negate(), true);
      this.pan.x = event.clientX;
      this.pan.y = event.clientY;
      return;
    }
    const box = this.osd.element.getBoundingClientRect();
    this.pointer = this.at(new OpenSeadragon.Point(event.clientX - box.left, event.clientY - box.top));
    if (this.state.tool !== "pan") this.draw();
  };

  private readonly leave = () => {
    this.pointer = null;
    this.draw();
  };

  /** Middle mouse button (wheel click) held: move the image, whatever tool is active. */
  private readonly panStart = (event: PointerEvent) => {
    if (event.button !== 1) return;
    event.preventDefault(); // no browser autoscroll/paste on the middle button
    this.pan = { x: event.clientX, y: event.clientY, id: event.pointerId };
    this.osd.element.setPointerCapture(event.pointerId); // keep the moves even if the cursor leaves the viewer
    this.osd.element.style.cursor = "grabbing";
  };

  private readonly panEnd = (event: PointerEvent) => {
    if (!this.pan || event.pointerId !== this.pan.id) return;
    this.osd.element.releasePointerCapture(this.pan.id);
    this.pan = null;
    this.osd.element.style.cursor = "";
    this.osd.viewport.applyConstraints(); // snap back inside the bounds, like a normal pan
  };

  // Edits and drawing

  private record(before: Uint8Array): void {
    if (!this.mask) return;
    const change = changeBetween(before, this.mask);
    if (!change) return;
    this.undoStack.push(change);
    if (this.undoStack.length > MAX_UNDO) this.undoStack.shift();
    this.redoStack = [];
    this.edited(change);
  }

  private edited(change: Change): void {
    this.recolour(change);
    this.history();
    this.draw();
    this.callbacks.onEdit();
  }

  private history(): void {
    const pending =
      this.vertices.length > 0
        ? `Polygon: ${this.vertices.length} points (double-click or Enter closes it, Backspace removes the last)`
        : this.selection
          ? "Wand selection: Enter applies it with the active class, Escape drops it"
          : null;
    this.callbacks.onHistory(this.undoStack.length, this.redoStack.length, pending);
  }

  private recolour(rect?: { x: number; y: number; width: number; height: number }): void {
    if (!this.mask || !this.image || !this.pixels) return;
    const r = rect ?? { x: 0, y: 0, width: this.mask.width, height: this.mask.height };
    colourise(this.mask, palette(this.state.classes), this.pixels, r);
    this.colours.getContext("2d")!.putImageData(this.image, 0, 0, r.x, r.y, r.width, r.height);
  }

  private showSelection(): void {
    if (!this.mask || !this.selection) return;
    const image = new ImageData(this.mask.width, this.mask.height);
    const words = new Uint32Array(image.data.buffer);
    for (let k = 0; k < this.selection.length; k++) if (this.selection[k]) words[k] = SELECTION;
    this.selectionCanvas.getContext("2d")!.putImageData(image, 0, 0);
  }

  private draw(): void {
    const element = this.osd.element;
    const ratio = window.devicePixelRatio || 1;
    const width = Math.round(element.clientWidth * ratio);
    const height = Math.round(element.clientHeight * ratio);
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    const ctx = this.canvas.getContext("2d")!;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const mask = this.mask;
    if (!mask) return;
    // Image pixel -> canvas pixel: the image is 1 viewport unit wide.
    const origin = this.osd.viewport.pixelFromPoint(new OpenSeadragon.Point(0, 0), true);
    const corner = this.osd.viewport.pixelFromPoint(new OpenSeadragon.Point(1, 0), true);
    const scale = ((corner.x - origin.x) / mask.width) * ratio;
    ctx.setTransform(scale, 0, 0, scale, origin.x * ratio, origin.y * ratio);
    ctx.imageSmoothingEnabled = false;
    if (this.state.visible) {
      // Hidden labels (H) show the bare image: saved labels, preview and wand selection all go; tool outlines stay.
      ctx.globalAlpha = this.state.opacity;
      ctx.drawImage(this.colours, 0, 0);
      if (this.preview) {
        ctx.globalAlpha = Math.max(0.35, this.state.opacity);
        ctx.drawImage(this.previewCanvas, 0, 0);
      }
      ctx.globalAlpha = 1;
      if (this.selection) ctx.drawImage(this.selectionCanvas, 0, 0);
    }
    ctx.globalAlpha = 1;
    ctx.lineWidth = (1.5 / scale) * ratio;
    if (this.vertices.length) {
      ctx.strokeStyle = "#ffeb3b";
      ctx.beginPath();
      for (const [x, y] of this.vertices) ctx.lineTo(x, y);
      if (this.pointer) ctx.lineTo(...this.pointer);
      ctx.stroke();
      ctx.fillStyle = "#ffeb3b";
      for (const [x, y] of this.vertices)
        ctx.fillRect(x - (2 / scale) * ratio, y - (2 / scale) * ratio, (4 / scale) * ratio, (4 / scale) * ratio);
    }
    const { tool, radius } = this.state;
    if (this.pointer && this.editing() && (tool === "brush" || tool === "eraser")) {
      const [x, y] = this.pointer.map(Math.floor) as [number, number];
      ctx.strokeStyle = tool === "brush" ? "#ffffff" : "#ff5252";
      ctx.beginPath();
      ctx.arc(x + 0.5, y + 0.5, radius + 0.5, 0, 2 * Math.PI);
      ctx.stroke();
    }
  }
}
