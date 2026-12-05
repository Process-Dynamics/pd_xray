// File contents, JSON: a collapsible tree (objects and arrays fold; the first two levels start open) with a filter on
// keys and values, or the formatted text. Invalid JSON (or a file cut at the size limit) is shown as text with the
// parse error.

import { useMemo, useState } from "react";

import type { TextFile } from "../api";
import { ContentsHeader } from "./ContentsHeader";
import { TextBody, textInfo, TextTools } from "./TextView";

const MAX_CHILDREN = 500; // more behind "Show all", so huge arrays stay responsive
const OPEN_DEPTH = 2;
const LONG_LIST = 20; // arrays of plain values longer than this start closed, with a preview

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

const isContainer = (value: Json): value is Json[] | { [key: string]: Json } =>
  value !== null && typeof value === "object";
const entries = (value: Json[] | { [key: string]: Json }): [string, Json][] =>
  Array.isArray(value) ? value.map((v, i) => [String(i), v]) : Object.entries(value);
const childPath = (path: string, key: string) => `${path}/${key.replace(/~/g, "~0").replace(/\//g, "~1")}`;

/** Paths (JSON pointers) of entries whose key or value contains `needle`, and of everything above them. */
function matching(root: Json, needle: string): Set<string> {
  const keep = new Set<string>([""]);
  const walk = (value: Json, path: string, key: string): boolean => {
    let found = key.toLowerCase().includes(needle);
    if (isContainer(value)) {
      for (const [k, v] of entries(value)) if (walk(v, childPath(path, k), k)) found = true;
    } else if (String(value).toLowerCase().includes(needle)) {
      found = true;
    }
    if (found) keep.add(path);
    return found;
  };
  walk(root, "", "");
  return keep;
}

/** First values of a list of plain values, and the range if they are all numbers. */
function preview(values: Json[]): string {
  const first =
    values
      .slice(0, 8)
      .map((v) => JSON.stringify(v))
      .join(", ") + (values.length > 8 ? ", …" : "");
  if (values.length < 2 || !values.every((v) => typeof v === "number")) return first;
  const numbers = values as number[];
  const [low, high] = numbers.reduce(([lo, hi], v) => [Math.min(lo, v), Math.max(hi, v)], [Infinity, -Infinity]);
  return `${first}  (${low} to ${high})`;
}

function Value({ value }: { value: Json }) {
  if (typeof value === "string") return <span className="json-string">{JSON.stringify(value)}</span>;
  if (typeof value === "number") return <span className="json-number">{value}</span>;
  return <span className="json-literal">{String(value)}</span>;
}

function JsonNode({
  name,
  value,
  path,
  depth,
  openAll,
  visible,
}: {
  name: string | null;
  value: Json;
  path: string;
  depth: number;
  openAll: boolean | null;
  visible: Set<string> | null;
}) {
  const [showAll, setShowAll] = useState(false);
  if (visible && !visible.has(path)) return null;
  const label = name !== null && <span className="json-key">{name}</span>;
  if (!isContainer(value)) {
    return (
      <div className="json-leaf">
        {label}
        {name !== null && ": "}
        <Value value={value} />
      </div>
    );
  }
  const items = entries(value);
  const shown = showAll || visible ? items : items.slice(0, MAX_CHILDREN);
  const plain = Array.isArray(value) && value.every((v) => !isContainer(v));
  const open = visible !== null || (openAll ?? (depth < OPEN_DEPTH && !(plain && items.length > LONG_LIST)));
  return (
    <details className="json-node" open={open}>
      <summary>
        {label}
        <span className="h5-meta">
          {Array.isArray(value) ? `[${items.length}]` : `{${items.length}}`}
          {!Array.isArray(value) && items.length > 0 && ` ${items.map(([k]) => k).join(", ")}`.slice(0, 120)}
        </span>
        {plain && items.length > 0 && <span className="json-preview">{preview(value as Json[])}</span>}
      </summary>
      <div className="h5-body">
        {shown.map(([k, v]) => (
          <JsonNode
            key={k}
            name={k}
            value={v}
            path={childPath(path, k)}
            depth={depth + 1}
            openAll={openAll}
            visible={visible}
          />
        ))}
        {shown.length < items.length && (
          <button className="json-more" onClick={() => setShowAll(true)}>
            Show all {items.length} (first {MAX_CHILDREN} shown)
          </button>
        )}
      </div>
    </details>
  );
}

export function JsonView({ file, name }: { file: TextFile; name: string }) {
  const parsed = useMemo((): { value: Json } | { error: string } => {
    try {
      return { value: JSON.parse(file.text) as Json };
    } catch (e) {
      return { error: e instanceof Error ? e.message : String(e) };
    }
  }, [file.text]);
  const [mode, setMode] = useState<"tree" | "text">("tree");
  const [filter, setFilter] = useState("");
  const [wrap, setWrap] = useState(true);
  const [expanded, setExpanded] = useState<{ all: boolean | null; version: number }>({ all: null, version: 0 });
  const needle = filter.trim().toLowerCase();
  const visible = useMemo(
    () => ("value" in parsed && needle ? matching(parsed.value, needle) : null),
    [parsed, needle],
  );
  const formatted = useMemo(
    () => ("value" in parsed ? JSON.stringify(parsed.value, null, 2) : file.text),
    [parsed, file],
  );

  if ("error" in parsed) {
    return (
      <main className="contents-main">
        <ContentsHeader name={name} path={file.path} info={textInfo(file)}>
          <TextTools find={filter} wrap={wrap} onFind={setFilter} onWrap={setWrap} />
        </ContentsHeader>
        <div className="warning contents-note">
          ⚠ Not valid JSON{file.truncated ? " (the file was cut at the size limit)" : ""}: {parsed.error}. Shown as
          text.
        </div>
        <TextBody text={file.text} find={filter} wrap={wrap} />
      </main>
    );
  }
  const root = parsed.value;
  return (
    <main className="contents-main">
      <ContentsHeader
        name={name}
        path={file.path}
        info={
          <>
            {isContainer(root) ? `${Array.isArray(root) ? "Array" : "Object"} of ${entries(root).length}` : "Value"} ·{" "}
            {textInfo(file)}
          </>
        }
      >
        {mode === "tree" ? (
          <>
            <input
              type="search"
              placeholder="Filter: key or value"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
            <button onClick={() => setExpanded((e) => ({ all: true, version: e.version + 1 }))}>Expand all</button>
            <button onClick={() => setExpanded((e) => ({ all: false, version: e.version + 1 }))}>Collapse all</button>
          </>
        ) : (
          <TextTools find={filter} wrap={wrap} onFind={setFilter} onWrap={setWrap} />
        )}
        <button onClick={() => setMode(mode === "tree" ? "text" : "tree")}>
          {mode === "tree" ? "Formatted text" : "Tree"}
        </button>
      </ContentsHeader>
      {mode === "tree" ? (
        <div className="h5-tree json-tree" key={`${expanded.version}-${visible ? "f" : ""}`}>
          <JsonNode name={null} value={root} path="" depth={0} openAll={expanded.all} visible={visible} />
          {visible && visible.size === 1 && <div className="muted">Nothing matches “{filter}”.</div>}
        </div>
      ) : (
        <TextBody text={formatted} find={filter} wrap={wrap} />
      )}
    </main>
  );
}
