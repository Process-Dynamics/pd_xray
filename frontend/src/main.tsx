import "./styles.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes } from "react-router";

import { ContentsPage } from "./pages/ContentsPage";
import { HomePage } from "./pages/HomePage";
import { LabellingPage } from "./pages/LabellingPage";
import { RadiographyPage } from "./pages/RadiographyPage";
import { TomographyPage } from "./pages/TomographyPage";
import { VolumesPage } from "./pages/VolumesPage";
import { Shell } from "./Shell";

// Pages: "/" entrance, "/radiography", "/tomography", "/volumes", "/labelling", "/contents" (old "/hdf5" redirects). The server returns index.html for these paths.
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route element={<Shell />}>
          <Route index element={<HomePage />} />
          <Route path="radiography" element={<RadiographyPage />} />
          <Route path="tomography" element={<TomographyPage />} />
          <Route path="volumes" element={<VolumesPage />} />
          <Route path="labelling" element={<LabellingPage />} />
          <Route path="contents" element={<ContentsPage />} />
          <Route path="hdf5" element={<Navigate to="/contents" replace />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  </StrictMode>,
);
