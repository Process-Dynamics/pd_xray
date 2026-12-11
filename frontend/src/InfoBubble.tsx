// A small "i" button that opens a little popover explaining a control. No dependencies: it closes on Escape or a
// click outside it. Keep the text short; pass plain text or inline elements (it renders inside an inline wrapper).

import { type ReactNode, useEffect, useRef, useState } from "react";

export function InfoBubble({ title, children }: { title?: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    if (!open) return;
    const away = (event: Event) => {
      if (!root.current?.contains(event.target as Node)) setOpen(false);
    };
    const escape = (event: KeyboardEvent) => event.key === "Escape" && setOpen(false);
    window.addEventListener("pointerdown", away);
    window.addEventListener("keydown", escape);
    return () => {
      window.removeEventListener("pointerdown", away);
      window.removeEventListener("keydown", escape);
    };
  }, [open]);

  return (
    <span className="info-bubble" ref={root}>
      <button
        type="button"
        className={open ? "info-button active" : "info-button"}
        aria-label={title ? `What is ${title}?` : "More information"}
        aria-expanded={open}
        title="What is this?"
        onClick={(event) => {
          event.stopPropagation();
          setOpen((o) => !o);
        }}
      >
        i
      </button>
      {open && (
        <span className="info-popover" role="tooltip">
          {title && <strong>{title}</strong>}
          {children}
        </span>
      )}
    </span>
  );
}
