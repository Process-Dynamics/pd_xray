// Frame shared by every page: navigation bar on top, the page in the middle, the status bar below. Owns what pages
// share: server info, the job events connection, the status bar's tasks, jobs and last error. Jobs started on one page
// stay visible on the others.

import { useCallback, useEffect, useRef, useState } from "react";
import { NavLink, Outlet, useOutletContext } from "react-router";

import { api, ApiError, type Job, type ServerInfo } from "./api";
import { connectJobEvents } from "./events";
import { StatusBar } from "./StatusBar";

const FINISHED_JOB_SHOWN_MS = 8000;

/** What pages get from the shell (`useShell()`). */
export interface ShellContext {
  info: ServerInfo | null;
  connected: boolean;
  jobs: Record<string, Job>;
  /** Show `label` in the status bar while `work` runs; report failures there. Resolves to undefined on failure. */
  track: <T>(label: string, work: Promise<T>) => Promise<T | undefined>;
  /** Show an error in the status bar. */
  showError: (message: string) => void;
  /** Clear the error; with `message`, only if it is the one shown. */
  clearError: (message?: string) => void;
  /** A job this page started (its events follow over the WebSocket). */
  addJob: (job: Job) => void;
  /** The page's own loading label (e.g. the viewer's), or null. */
  setPageBusy: (label: string | null) => void;
}

export function useShell(): ShellContext {
  return useOutletContext<ShellContext>();
}

/** Pages in the navigation bar (the entrance page is the logo). */
export const PAGES = [
  { path: "/radiography", title: "Radiography" },
  { path: "/tomography", title: "Tomography" },
  { path: "/volumes", title: "Volumes" },
  { path: "/labelling", title: "Labelling" },
  { path: "/contents", title: "File contents" },
] as const;

export function Shell() {
  const [info, setInfo] = useState<ServerInfo | null>(null);
  const [tasks, setTasks] = useState<{ id: number; label: string }[]>([]);
  const [pageBusy, setPageBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [connected, setConnected] = useState(false);
  const [jobs, setJobs] = useState<Record<string, Job>>({});
  const [recentJobs, setRecentJobs] = useState<Set<string>>(new Set());
  const nextTask = useRef(0);
  const watchedJobs = useRef(new Set<string>()); // jobs this page saw queued or running

  const track = useCallback(async <T,>(label: string, work: Promise<T>): Promise<T | undefined> => {
    const id = nextTask.current++;
    setTasks((t) => [...t, { id, label }]);
    try {
      return await work;
    } catch (e) {
      setError(e instanceof ApiError ? e.message : `Unexpected error: ${String(e)}`);
      console.error(e);
      return undefined;
    } finally {
      setTasks((t) => t.filter((task) => task.id !== id));
    }
  }, []);
  const showError = useCallback((message: string) => setError(message), []);
  const clearError = useCallback(
    (message?: string) => setError((e) => (message === undefined || e === message ? null : e)),
    [],
  );
  // A job's start response can arrive after its live updates (a quick job may already be done): never let the older
  // snapshot replace a newer one.
  const addJob = useCallback((job: Job) => setJobs((all) => (all[job.id] ? all : { ...all, [job.id]: job })), []);

  useEffect(() => {
    void track("Connecting", api.info()).then((result) => result && setInfo(result));
    return connectJobEvents((job) => {
      setJobs((all) => ({ ...all, [job.id]: job }));
      if (job.state === "queued" || job.state === "running") {
        watchedJobs.current.add(job.id);
      } else if (watchedJobs.current.delete(job.id)) {
        // Finished while this page watched it. Jobs that finished earlier arrive on connect and stay hidden.
        setRecentJobs((r) => new Set(r).add(job.id));
        window.setTimeout(
          () =>
            setRecentJobs((r) => {
              const next = new Set(r);
              next.delete(job.id);
              return next;
            }),
          FINISHED_JOB_SHOWN_MS,
        );
        if (job.state === "failed" && job.error) setError(`${job.title}: ${job.error}`);
      }
    }, setConnected);
  }, [track]);

  const context: ShellContext = { info, connected, jobs, track, showError, clearError, addJob, setPageBusy };
  const busy = [...tasks.map((t) => t.label), ...(pageBusy ? [pageBusy] : [])];
  const visibleJobs = Object.values(jobs).filter(
    (j) => j.state === "queued" || j.state === "running" || recentJobs.has(j.id),
  );

  return (
    <div className="shell">
      <nav className="nav">
        <NavLink to="/" end className="nav-home" title="Entrance page">
          pd_xray
        </NavLink>
        {PAGES.map((page) => (
          <NavLink key={page.path} to={page.path} className="nav-link">
            {page.title}
          </NavLink>
        ))}
      </nav>
      <Outlet context={context} />
      <StatusBar
        connected={connected}
        busy={busy}
        jobs={visibleJobs}
        error={error}
        onCancel={(job) => void track("Cancelling", api.cancelJob(job.id))}
        onDismissError={() => setError(null)}
      />
    </div>
  );
}
