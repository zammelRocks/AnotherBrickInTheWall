"""Backend-agnostic job queue built on stdlib multiprocessing.Queue.

Deliberately not concurrent.futures.ProcessPoolExecutor: that API is tuned
for many short stateless calls and kills the whole pool on a subprocess
crash. Here a worker holds an expensive, hard-to-reload GPU model resident
in memory, so we want a persistent worker loop with its own crash handling
instead. Orchestration code talks only to this interface, so a future
FastAPI layer (or a Redis/Celery-backed implementation) can replace the
transport without touching callers.
"""

from __future__ import annotations

import multiprocessing as mp
import queue as pyqueue
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class Job:
    job_id: str
    payload: Any


@dataclass(frozen=True)
class JobResult:
    job_id: str
    status: JobStatus
    result: Any = None
    error: str | None = None
    duration_s: float = 0.0


class JobQueue:
    def __init__(self):
        self._requests: mp.Queue = mp.Queue()
        self._responses: mp.Queue = mp.Queue()
        self._buffer: dict[str, JobResult] = {}

    @property
    def requests(self) -> mp.Queue:
        return self._requests

    @property
    def responses(self) -> mp.Queue:
        return self._responses

    def submit(self, payload: Any) -> str:
        job_id = str(uuid.uuid4())
        self._requests.put(Job(job_id=job_id, payload=payload))
        return job_id

    def _drain_responses(self, block: bool, timeout: float | None) -> None:
        try:
            first = True
            while True:
                result: JobResult = self._responses.get(block=block and first, timeout=timeout if first else 0)
                self._buffer[result.job_id] = result
                first = False
        except pyqueue.Empty:
            return

    def poll(self, job_id: str) -> JobResult | None:
        self._drain_responses(block=False, timeout=None)
        return self._buffer.pop(job_id, None)

    def wait(self, job_id: str, timeout: float | None = None) -> JobResult:
        deadline = None if timeout is None else time.monotonic() + timeout
        while job_id not in self._buffer:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"job {job_id} did not complete within {timeout}s")
            self._drain_responses(block=True, timeout=min(remaining, 0.5) if remaining is not None else 0.5)
        return self._buffer.pop(job_id)

    def health(self) -> dict:
        return {
            "pending_requests": self._requests.qsize(),
            "buffered_responses": len(self._buffer),
        }
