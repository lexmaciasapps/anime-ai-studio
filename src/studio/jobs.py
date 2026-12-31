"""Single-GPU job queue for the Studio Web UI (Fase 2A).

The RTX 5090 is shared and every GPU stage (cast, render, TTS, music, foley,
upscale, ...) must run ONE AT A TIME: two concurrent allocations OOM the card
(the same rule ``AGENTS.md`` enforces for CLI/MCP calls). ``JobManager``
guarantees that rule for the Web UI: jobs are submitted from HTTP handlers,
parked in a :class:`queue.Queue` and executed by a SINGLE daemon worker
thread, so N button clicks become N strictly sequential jobs — never a VRAM
race.

Progress observability: every job gets a :class:`JobRecord` with append-only
``logs``; the worker hands the job function an ``emit(msg)`` helper, captures
``warnings.warn`` calls and pushes ``log``/``status``/``done`` events to every
SSE subscriber queue (:meth:`JobManager.subscribe`).

Thread-safety contract: ``JobManager`` methods are safe to call from any
thread (FastAPI handlers included); the worker thread is the only executor.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

#: Job kinds the Web UI submits (documentation; ``submit`` accepts any
#: non-empty string so new pipeline stages need no schema change).
JOB_KINDS: tuple[str, ...] = (
    "create_episode",
    "create_from_video",
    "refs",
    "revise",
    "cast",
    "render_images",
    "render_clips",
    "render",
    "upscale",
    "tts",
    "foley",
    "music",
    "subtitles",
    "assemble",
    "build",
    "continuum",
    "previs",
    "audit",
    "audit_clips",
    "supervise",
    "upload_tiktok",
    "upload_youtube",
)

#: Lifecycle states of a :class:`JobRecord`.
JOB_STATUSES: tuple[str, ...] = ("queued", "running", "completed", "failed")

#: A job function receives the ``emit(msg)`` helper and returns a JSON-safe
#: result (stored on the record for ``GET /api/jobs/{id}``).
JobFn = Callable[[Callable[[str], None]], Any]


@dataclass
class JobRecord:
    """One submitted job: identity, lifecycle timestamps, logs and result."""

    job_id: str
    kind: str
    project_id: str
    params: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    logs: list[str] = field(default_factory=list)
    result: Any = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe snapshot (``result`` may hold pipeline dicts/paths)."""
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "project_id": self.project_id,
            "params": self.params,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "logs": list(self.logs),
            "result": self.result,
            "error": self.error,
        }


class JobManager:
    """Strictly-serial GPU job queue with one daemon worker thread.

    ``submit`` never blocks: it registers the record and enqueues the job id.
    The worker pops ids one by one, so queued jobs run in submission order
    and at most ONE job touches the GPU at any moment.
    """

    def __init__(self) -> None:
        self._records: dict[str, JobRecord] = {}
        self._fns: dict[str, JobFn] = {}
        self._lock = threading.RLock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._subscribers: dict[str, list[queue.Queue[dict[str, Any]]]] = {}
        self._current: str | None = None
        self._worker = threading.Thread(target=self._run, name="studio-gpu-worker", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------
    # Public API (thread-safe)
    # ------------------------------------------------------------------

    def submit(
        self,
        kind: str,
        project_id: str,
        fn: JobFn,
        params: dict[str, Any] | None = None,
    ) -> JobRecord:
        """Register ``fn`` as the next job and enqueue it; returns the record.

        Raises ``ValueError`` on an empty kind or a non-callable ``fn``
        (nothing is enqueued in those cases).
        """
        if not isinstance(kind, str):
            msg = "job kind must be a string"
            raise TypeError(msg)
        if not kind:
            msg = "job kind must be a non-empty string"
            raise ValueError(msg)
        if not callable(fn):
            msg = "job fn must be callable"
            raise TypeError(msg)
        job_id = uuid.uuid4().hex[:12]
        record = JobRecord(
            job_id=job_id,
            kind=kind,
            project_id=project_id,
            params=dict(params or {}),
        )
        with self._lock:
            self._records[job_id] = record
            self._fns[job_id] = fn
        self._queue.put(job_id)
        return record

    def get(self, job_id: str) -> JobRecord | None:
        """The record for ``job_id`` (``None`` when unknown)."""
        with self._lock:
            return self._records.get(job_id)

    def list_jobs(
        self, project_id: str | None = None, limit: int = 50
    ) -> list[JobRecord]:
        """Records newest-first, optionally filtered by project, capped."""
        with self._lock:
            records = list(self._records.values())
        if project_id is not None:
            records = [record for record in records if record.project_id == project_id]
        records.sort(key=lambda record: record.created_at, reverse=True)
        return records[: max(0, limit)]

    def current_job(self) -> JobRecord | None:
        """The record the worker is executing right now (``None`` when idle)."""
        with self._lock:
            return self._records.get(self._current) if self._current else None

    def queue_length(self) -> int:
        """How many jobs are still waiting for the worker."""
        return self._queue.qsize()

    def subscribe(self, job_id: str) -> queue.Queue[dict[str, Any]] | None:
        """Register (and return) an SSE subscriber queue for ``job_id``.

        Events (``log``/``status``/``done`` dicts) are pushed to EVERY
        subscriber queue of the job. ``None`` when the job is unknown.
        """
        with self._lock:
            if job_id not in self._records:
                return None
            subscriber: queue.Queue[dict[str, Any]] = queue.Queue()
            self._subscribers.setdefault(job_id, []).append(subscriber)
            return subscriber

    def unsubscribe(self, job_id: str, subscriber: queue.Queue[dict[str, Any]]) -> None:
        """Drop one subscriber queue (SSE disconnect cleanup)."""
        with self._lock:
            queues = self._subscribers.get(job_id)
            if not queues:
                return
            try:
                queues.remove(subscriber)
            except ValueError:
                pass
            if not queues:
                self._subscribers.pop(job_id, None)

    def shutdown(self) -> None:
        """Ask the worker to stop after draining (test/CLI cleanup)."""
        self._queue.put(None)

    # ------------------------------------------------------------------
    # Worker internals
    # ------------------------------------------------------------------

    def _notify(self, job_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            queues = list(self._subscribers.get(job_id, ()))
        for subscriber in queues:
            subscriber.put(event)

    def _run(self) -> None:
        """The single worker loop: one job at a time, never dies on failures."""
        while True:
            job_id = self._queue.get()
            if job_id is None:  # shutdown sentinel
                return
            with self._lock:
                record = self._records.get(job_id)
                fn = self._fns.pop(job_id, None)
                if record is not None:
                    self._current = job_id
            if record is None or fn is None:
                continue
            self._execute(record, fn)
            with self._lock:
                self._current = None

    def _execute(self, record: JobRecord, fn: JobFn) -> None:
        record.status = "running"
        record.started_at = time.time()
        self._notify(record.job_id, {"type": "status", "status": "running"})

        def emit(msg: str) -> None:
            record.logs.append(str(msg))
            self._notify(record.job_id, {"type": "log", "message": str(msg)})

        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                record.result = fn(emit)
            for warning in caught:
                emit(f"warning: {warning.message}")
            record.status = "completed"
        except Exception as exc:  # noqa: BLE001 -- one failed job must not kill the worker
            record.status = "failed"
            record.error = f"{type(exc).__name__}: {exc}"
            emit(record.error)
        finally:
            record.finished_at = time.time()
            self._notify(
                record.job_id,
                {"type": "done", "status": record.status, "error": record.error},
            )
