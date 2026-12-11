// Header of a file shown on the File contents page: name (full path on hover), a summary line, and the view's tools.

import type { ReactNode } from "react";

export function ContentsHeader({
  name,
  path,
  info,
  children,
}: {
  name: string;
  path: string;
  info: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className="contents-header">
      <div>
        <h2 title={path}>{name}</h2>
        <div className="muted">{info}</div>
      </div>
      {children}
    </div>
  );
}
