// File contents, HDF5: everything inside the file without reading large datasets: groups, datasets (shape, dtype,
// chunks, compression), links, every attribute, and the values of small datasets (first values of long 1D ones).

import { type ReactNode, useMemo, useState } from "react";

import type { Hdf5Node, Hdf5Tree } from "../api";
import { formatBytes, formatValue } from "../format";
import { ContentsHeader } from "./ContentsHeader";

const ICONS: Record<Hdf5Node["kind"], string> = {
  group: "📁",
  dataset: "▦",
  soft_link: "↪",
  external_link: "⇗",
  datatype: "T",
  error: "⚠",
};
const leaf = (name: string) => (name === "/" ? "/" : name.slice(name.lastIndexOf("/") + 1));
const parentOf = (name: string) => name.slice(0, name.lastIndexOf("/")) || "/";

/** A value as text: numbers shortened, lists in brackets, nested data as JSON. */
function show(value: unknown): string {
  if (typeof value === "number") return formatValue(value);
  if (typeof value === "string") return value;
  if (value === null || value === undefined) return "null";
  if (Array.isArray(value) && value.every((v) => typeof v !== "object" || v === null)) {
    return `[${value.map(show).join(", ")}]`;
  }
  if (Array.isArray(value) && value.every(Array.isArray)) return value.map(show).join("\n"); // 2D+: a row per line
  return JSON.stringify(value);
}

/** Numbers in a list (any depth): few distinct ones with their counts (e.g. image_key), else the range. */
function summarise(value: unknown): string | null {
  const numbers = Array.isArray(value) ? (value.flat(Infinity) as unknown[]) : [];
  if (numbers.length < 2 || !numbers.every((v) => typeof v === "number")) return null;
  const counts = new Map<number, number>();
  for (const v of numbers as number[]) counts.set(v, (counts.get(v) ?? 0) + 1);
  if (counts.size <= 10) {
    const parts = [...counts].sort(([a], [b]) => a - b).map(([v, n]) => `${formatValue(v)} × ${n}`);
    return `Distinct values: ${parts.join(", ")}`;
  }
  const sorted = [...counts.keys()].sort((a, b) => a - b);
  return `Min ${formatValue(sorted[0]!)}, max ${formatValue(sorted.at(-1)!)}, ${counts.size} distinct`;
}

/** A short value worth showing on the dataset's own line (scalars, short strings), else null. */
function inline(node: Hdf5Node): string | null {
  if (node.value === null || node.value === undefined) return null;
  const text = show(node.value);
  if (text.length > 80 || text.includes("\n")) return null;
  const units = node.attrs.units ?? node.attrs.unit;
  return typeof units === "string" && units ? `${text} ${units}` : text;
}

const describe = (node: Hdf5Node) =>
  node.kind === "dataset"
    ? `${node.shape ? (node.shape.length ? node.shape.join(" × ") : "scalar") : "empty"} ${node.dtype ?? ""}`
    : "";

/** Whether `needle` is in the node's path, attribute names/values or value. */
function matches(node: Hdf5Node, needle: string): boolean {
  if (node.name.toLowerCase().includes(needle)) return true;
  if (node.target?.toLowerCase().includes(needle)) return true;
  for (const [key, value] of Object.entries(node.attrs)) {
    if (key.toLowerCase().includes(needle) || show(value).toLowerCase().includes(needle)) return true;
  }
  return node.value !== null && show(node.value).toLowerCase().includes(needle);
}

export function Hdf5View({ tree, name }: { tree: Hdf5Tree; name: string }) {
  const [filter, setFilter] = useState("");
  const [expanded, setExpanded] = useState<{ all: boolean; version: number }>({ all: false, version: 0 });
  const children = useMemo(() => {
    const map = new Map<string, Hdf5Node[]>();
    for (const node of tree.nodes ?? []) {
      if (node.name === "/") continue;
      const parent = node.name === "…" ? "/" : parentOf(node.name);
      map.set(parent, [...(map.get(parent) ?? []), node]);
    }
    return map;
  }, [tree]);

  // With a filter: the matching entries and the groups above them.
  const needle = filter.trim().toLowerCase();
  const visible = useMemo(() => {
    if (!needle) return null;
    const keep = new Set<string>(["/"]);
    for (const node of tree.nodes) {
      if (!matches(node, needle)) continue;
      for (let name = node.name; name !== "/" && !keep.has(name); name = parentOf(name)) keep.add(name);
    }
    return keep;
  }, [tree, needle]);

  const counts = useMemo(() => {
    const count: Partial<Record<Hdf5Node["kind"], number>> = {};
    for (const node of tree.nodes ?? []) count[node.kind] = (count[node.kind] ?? 0) + 1;
    return count;
  }, [tree]);
  const root = tree.nodes.find((n) => n.name === "/");
  const problems = tree.nodes.filter((n) => n.warnings.length > 0).length;

  const renderNode = (node: Hdf5Node): ReactNode => {
    if (visible && !visible.has(node.name)) return null;
    const open = expanded.all || visible !== null;
    const members = children.get(node.name) ?? [];
    const attrs = Object.entries(node.attrs);
    const value = inline(node);
    return (
      <details key={node.name} className={`h5-node h5-${node.kind}`} open={node.kind === "group" || open}>
        <summary title={node.name}>
          <span className="h5-icon">{ICONS[node.kind]}</span>
          <span className="h5-name">{leaf(node.name)}</span>
          {node.kind === "dataset" && <span className="h5-meta">{describe(node)}</span>}
          {node.compression && <span className="h5-meta">{node.compression}</span>}
          {value !== null && <span className="h5-value-inline">= {value}</span>}
          {node.target && <span className="h5-meta">→ {node.target}</span>}
          {node.kind === "group" && (
            <span className="h5-meta">
              {members.length} {members.length === 1 ? "entry" : "entries"}
              {attrs.length > 0 && `, ${attrs.length} attributes`}
            </span>
          )}
          {node.warnings.length > 0 && <span className="h5-warn">⚠</span>}
        </summary>
        <div className="h5-body">
          {node.warnings.map((w) => (
            <div key={w} className="warning">
              ⚠ {w}
            </div>
          ))}
          {node.kind === "dataset" && <DatasetDetails node={node} />}
          {attrs.length > 0 && <Attributes attrs={attrs} />}
          {members.map(renderNode)}
        </div>
      </details>
    );
  };

  return (
    <main className="contents-main">
      <ContentsHeader
        name={name}
        path={tree.path}
        info={
          <>
            {counts.group ?? 0} groups, {counts.dataset ?? 0} datasets
            {(counts.soft_link ?? 0) + (counts.external_link ?? 0) > 0 &&
              `, ${(counts.soft_link ?? 0) + (counts.external_link ?? 0)} links`}
            {problems > 0 && <span className="h5-warn"> · {problems} with problems (⚠)</span>}
          </>
        }
      >
        <input
          type="search"
          placeholder="Filter: name, attribute or value"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        />
        <button onClick={() => setExpanded((e) => ({ all: true, version: e.version + 1 }))}>Expand all</button>
        <button onClick={() => setExpanded((e) => ({ all: false, version: e.version + 1 }))}>Collapse datasets</button>
      </ContentsHeader>
      <div className="h5-tree" key={`${expanded.version}-${visible ? "f" : ""}`}>
        {root && Object.keys(root.attrs).length > 0 && (
          <section className="h5-root">
            <h3>File attributes</h3>
            <Attributes attrs={Object.entries(root.attrs)} />
          </section>
        )}
        {(children.get("/") ?? []).map(renderNode)}
        {visible && visible.size === 1 && <div className="muted">Nothing matches “{filter}”.</div>}
      </div>
    </main>
  );
}

function DatasetDetails({ node }: { node: Hdf5Node }) {
  const size = node.shape?.reduce((a, b) => a * b, 1);
  return (
    <>
      <table className="info h5-props">
        <tbody>
          <tr>
            <td>Shape</td>
            <td>
              {node.shape ? (node.shape.length ? `${node.shape.join(" × ")} (${size} values)` : "scalar") : "empty"}
            </td>
          </tr>
          <tr>
            <td>Type</td>
            <td>{node.dtype}</td>
          </tr>
          <tr>
            <td>Storage</td>
            <td>
              {node.chunks ? `chunks ${node.chunks.join(" × ")}` : "contiguous"}
              {node.compression ? `, ${node.compression}` : ""}
              {node.stored_bytes !== null && `, ${formatBytes(node.stored_bytes)} in the file`}
            </td>
          </tr>
        </tbody>
      </table>
      {node.value !== null && (
        <>
          {summarise(node.value) && <div className="muted">{summarise(node.value)}</div>}
          <pre className="h5-value">{show(node.value)}</pre>
        </>
      )}
      {node.preview && (
        <>
          <div className="muted">
            First {node.preview.length} of {size} values:
          </div>
          <pre className="h5-value">{show(node.preview)} …</pre>
        </>
      )}
      {node.value === null && !node.preview && node.shape && node.shape.length > 1 && (
        <div className="muted">Not read (too large to list).</div>
      )}
    </>
  );
}

function Attributes({ attrs }: { attrs: [string, unknown][] }) {
  return (
    <table className="info h5-attrs">
      <tbody>
        {attrs.map(([key, value]) => (
          <tr key={key}>
            <td>@{key}</td>
            <td>{show(value)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
