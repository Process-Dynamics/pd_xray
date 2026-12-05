// File contents, text (txt, Markdown as plain text): the text, optionally wrapped; "Find" lists matching lines with
// their numbers. Files over the server's limit arrive cut, and say so.

import { useMemo, useState } from "react";

import type { TextFile } from "../api";
import { formatBytes } from "../format";
import { ContentsHeader } from "./ContentsHeader";

const MAX_MATCHES = 2000;

/** Text body: all of it, or with `find`, the matching lines (case-insensitive) with line numbers. */
export function TextBody({ text, find, wrap }: { text: string; find: string; wrap: boolean }) {
  const needle = find.trim().toLowerCase();
  const matches = useMemo(() => {
    if (!needle) return null;
    const found: [number, string][] = [];
    const lines = text.split("\n");
    for (let i = 0; i < lines.length && found.length < MAX_MATCHES; i++) {
      if (lines[i]!.toLowerCase().includes(needle)) found.push([i + 1, lines[i]!]);
    }
    return found;
  }, [text, needle]);
  const className = `text-body ${wrap ? "text-wrap" : ""}`;
  if (!matches) return <pre className={className}>{text}</pre>;
  return (
    <div className={className}>
      <div className="muted">
        {matches.length === 0
          ? `No line contains “${find}”.`
          : `${matches.length}${matches.length === MAX_MATCHES ? "+" : ""} matching lines`}
      </div>
      {matches.map(([n, line]) => (
        <div key={n} className="text-line">
          <span className="text-line-number">{n}</span>
          <span>{line}</span>
        </div>
      ))}
    </div>
  );
}

/** Text tools: find box and wrap toggle. */
export function TextTools({
  find,
  wrap,
  onFind,
  onWrap,
}: {
  find: string;
  wrap: boolean;
  onFind: (find: string) => void;
  onWrap: (wrap: boolean) => void;
}) {
  return (
    <>
      <input type="search" placeholder="Find lines" value={find} onChange={(e) => onFind(e.target.value)} />
      <label className="check">
        <input type="checkbox" checked={wrap} onChange={(e) => onWrap(e.target.checked)} /> Wrap
      </label>
    </>
  );
}

/** "N lines, size" and a warning when the file was cut. */
export function textInfo(file: TextFile, text = file.text) {
  const lines = text ? text.split("\n").length : 0;
  return (
    <>
      {lines} {lines === 1 ? "line" : "lines"}, {formatBytes(new TextEncoder().encode(text).length)}
      {file.truncated && (
        <span className="h5-warn"> · ⚠ only the first {formatBytes(file.limit)} are shown (the file is larger)</span>
      )}
    </>
  );
}

export function TextView({ file, name }: { file: TextFile; name: string }) {
  const [find, setFind] = useState("");
  const [wrap, setWrap] = useState(true);
  return (
    <main className="contents-main">
      <ContentsHeader name={name} path={file.path} info={textInfo(file)}>
        <TextTools find={find} wrap={wrap} onFind={setFind} onWrap={setWrap} />
      </ContentsHeader>
      <TextBody text={file.text} find={find} wrap={wrap} />
    </main>
  );
}
