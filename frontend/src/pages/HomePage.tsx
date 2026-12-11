// Entrance page: one card per workflow.

import { Link } from "react-router";

import { useShell } from "../Shell";

const CARDS = [
  {
    path: "/radiography",
    title: "Radiography",
    text: "Open 2D frames and time series (TIFF, PNG/JPG, HDF5), scrub frames, build a processing pipeline and run it on the whole dataset.",
  },
  {
    path: "/tomography",
    title: "Tomography",
    text: "Raw projections in HDF5 files, cut into tomograms (time steps). Open the tomograms you choose, scrub angles and time, see the scan information.",
  },
  {
    path: "/labelling",
    title: "Labelling",
    text: "Paint segmentation labels on xy slices of reconstructed volumes (.zarr): classes, brush, eraser, polygon, fill and wand. Labels are saved into the stores, for ML training.",
  },
  {
    path: "/contents",
    title: "File contents",
    text: "See what is inside a file without visualising it. HDF5: groups, datasets, links, attributes, small values. JSON as a tree; text and Markdown as text.",
  },
] as const;

export function HomePage() {
  const { info } = useShell();
  return (
    <main className="home">
      <h1>pd_xray</h1>
      <p className="home-intro">
        X-ray radiography and tomography. Data can be local, on a Synology NAS (SFTP) or on S3.
      </p>
      <div className="home-cards">
        {CARDS.map((card) => (
          <Link key={card.path} to={card.path} className="home-card">
            <h2>{card.title}</h2>
            <p>{card.text}</p>
          </Link>
        ))}
      </div>
      {info && (
        <p className="home-roots">
          Server folders: <span>{info.roots.join(", ")}</span>
        </p>
      )}
    </main>
  );
}
