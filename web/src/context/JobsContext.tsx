/**
 * Global GPU-queue state: service health polling, the job list, live SSE
 * logs for the active/selected job and a ``doneTick`` every view watches to
 * auto-refresh after a job finishes.
 */

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { ReactNode } from "react";

import { getHealth, getJob, listJobs, subscribeJob } from "../api/client";
import type { HealthResponse, JobRecord } from "../types/studio";

const HEALTH_POLL_MS = 3000;
const LOG_BUFFER_CAP = 500;

interface TrackOptions {
  /** Fired with the FULL record (result included) once the job ends. */
  onDone?: (record: JobRecord) => void;
}

interface JobsContextValue {
  health: HealthResponse | null;
  jobs: JobRecord[];
  activeJobId: string | null;
  logs: Record<string, string[]>;
  drawerOpen: boolean;
  openDrawer: (jobId?: string | null) => void;
  closeDrawer: () => void;
  selectedJobId: string | null;
  selectJob: (jobId: string | null) => void;
  trackJob: (record: JobRecord, options?: TrackOptions) => void;
  subscribeToJob: (jobId: string) => void;
  refreshJobs: () => void;
  doneTick: number;
  lastDoneJob: JobRecord | null;
}

const JobsContext = createContext<JobsContextValue | null>(null);

export function JobsProvider({ children }: { children: ReactNode }) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [logs, setLogs] = useState<Record<string, string[]>>({});
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [doneTick, setDoneTick] = useState(0);
  const [lastDoneJob, setLastDoneJob] = useState<JobRecord | null>(null);

  const unsubscribes = useRef(new Map<string, () => void>());
  const subscribed = useRef(new Set<string>());
  const doneCallbacks = useRef(new Map<string, (record: JobRecord) => void>());

  const refreshJobs = useCallback(() => {
    listJobs(null, 50)
      .then((response) => setJobs(response.jobs))
      .catch(() => undefined);
  }, []);

  // Service lights + GPU monitor: poll /api/health every 3 s.
  useEffect(() => {
    let cancelled = false;
    const tick = () => {
      getHealth()
        .then((report) => {
          if (!cancelled) setHealth(report);
        })
        .catch(() => undefined);
    };
    tick();
    const timer = window.setInterval(tick, HEALTH_POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  const handleDone = useCallback(
    (jobId: string) => {
      const unsubscribe = unsubscribes.current.get(jobId);
      if (unsubscribe) {
        unsubscribe();
        unsubscribes.current.delete(jobId);
      }
      subscribed.current.delete(jobId);
      // The ``done`` event only carries status/error: fetch the full record
      // (logs + result) so views and the drawer can react to it.
      getJob(jobId)
        .then((record) => {
          setLastDoneJob(record);
          setLogs((prev) => ({ ...prev, [jobId]: record.logs }));
          setDoneTick((tick) => tick + 1);
          refreshJobs();
          const callback = doneCallbacks.current.get(jobId);
          if (callback) {
            doneCallbacks.current.delete(jobId);
            callback(record);
          }
        })
        .catch(() => undefined);
    },
    [refreshJobs],
  );

  const subscribeToJob = useCallback(
    (jobId: string) => {
      if (subscribed.current.has(jobId)) return;
      subscribed.current.add(jobId);
      // Reset the buffer: the server replays every recorded log on connect,
      // so seeding locally would duplicate the history.
      setLogs((prev) => ({ ...prev, [jobId]: [] }));
      const unsubscribe = subscribeJob(jobId, {
        onLog: (line) => {
          setLogs((prev) => {
            const list = prev[jobId] ?? [];
            const next = [...list, line];
            return {
              ...prev,
              [jobId]:
                next.length > LOG_BUFFER_CAP
                  ? next.slice(-LOG_BUFFER_CAP)
                  : next,
            };
          });
        },
        onDone: () => handleDone(jobId),
      });
      unsubscribes.current.set(jobId, unsubscribe);
    },
    [handleDone],
  );

  const trackJob = useCallback(
    (record: JobRecord, options?: TrackOptions) => {
      setActiveJobId(record.job_id);
      setSelectedJobId(record.job_id);
      setDrawerOpen(true);
      if (options?.onDone) {
        doneCallbacks.current.set(record.job_id, options.onDone);
      }
      subscribeToJob(record.job_id);
    },
    [subscribeToJob],
  );

  const openDrawer = useCallback((jobId?: string | null) => {
    if (jobId) setSelectedJobId(jobId);
    setDrawerOpen(true);
  }, []);

  const closeDrawer = useCallback(() => setDrawerOpen(false), []);

  const selectJob = useCallback((jobId: string | null) => {
    setSelectedJobId(jobId);
    if (jobId) subscribeToJob(jobId);
  }, [subscribeToJob]);

  const value = useMemo<JobsContextValue>(
    () => ({
      health,
      jobs,
      activeJobId,
      logs,
      drawerOpen,
      openDrawer,
      closeDrawer,
      selectedJobId,
      selectJob,
      trackJob,
      subscribeToJob,
      refreshJobs,
      doneTick,
      lastDoneJob,
    }),
    [
      health,
      jobs,
      activeJobId,
      logs,
      drawerOpen,
      openDrawer,
      closeDrawer,
      selectedJobId,
      selectJob,
      trackJob,
      subscribeToJob,
      refreshJobs,
      doneTick,
      lastDoneJob,
    ],
  );

  return <JobsContext.Provider value={value}>{children}</JobsContext.Provider>;
}

export function useJobs(): JobsContextValue {
  const context = useContext(JobsContext);
  if (!context) {
    throw new Error("useJobs must be used inside <JobsProvider>");
  }
  return context;
}