"""Long-lived process pool: N worker processes, each running
`worker_entrypoint(requests, responses, init_kwargs)` in a loop until it
reads the sentinel `None` off `requests`.

Concrete pools (SDWorkerPool, EmbeddingWorkerPool) are just this class
configured with a specific entrypoint + init_kwargs -- see
wwr.workers.sd_worker.
"""

from __future__ import annotations

import multiprocessing as mp
from typing import Any, Callable

from wwr.workers.job_queue import JobQueue, JobResult

WorkerEntrypoint = Callable[[mp.Queue, mp.Queue, dict], None]


class ProcessWorkerPool:
    def __init__(self, worker_entrypoint: WorkerEntrypoint, pool_size: int = 1, init_kwargs: dict | None = None):
        self._entrypoint = worker_entrypoint
        self._pool_size = pool_size
        self._init_kwargs = init_kwargs or {}
        self._queue = JobQueue()
        self._processes: list[mp.Process] = []

    def start(self) -> None:
        if self._processes:
            return
        for _ in range(self._pool_size):
            process = mp.Process(
                target=self._entrypoint,
                args=(self._queue.requests, self._queue.responses, self._init_kwargs),
                daemon=True,
            )
            process.start()
            self._processes.append(process)

    def stop(self, graceful: bool = True) -> None:
        for _ in self._processes:
            self._queue.requests.put(None)  # sentinel: one per worker
        for process in self._processes:
            process.join(timeout=30 if graceful else 1)
            if process.is_alive():
                process.terminate()
        self._processes = []

    def submit(self, payload: Any) -> str:
        return self._queue.submit(payload)

    def result(self, job_id: str, timeout: float | None = None) -> JobResult:
        return self._queue.wait(job_id, timeout=timeout)

    def poll(self, job_id: str) -> JobResult | None:
        return self._queue.poll(job_id)

    def size(self) -> int:
        return len(self._processes)

    def is_alive(self) -> bool:
        return bool(self._processes) and all(p.is_alive() for p in self._processes)

    def health(self) -> dict:
        health = self._queue.health()
        health["pool_size"] = self._pool_size
        health["alive_workers"] = sum(1 for p in self._processes if p.is_alive())
        return health

    def __enter__(self) -> "ProcessWorkerPool":
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()
