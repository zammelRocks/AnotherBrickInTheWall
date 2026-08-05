"""A trivial worker entrypoint for exercising ProcessWorkerPool's real
multiprocessing lifecycle without needing a GPU model. Must be a module-level
function (not a closure/lambda) so it can be pickled for a spawned process.
"""

import os
import time


def crash_once_worker_entrypoint(requests, responses, init_kwargs):
    """Dies via os._exit() on the first job carrying {"crash": True},
    simulating a hard process crash (no cleanup, no JobResult posted) --
    used to verify the pool doesn't hang forever waiting on a dead worker.
    """
    while True:
        job = requests.get()
        if job is None:
            return
        if job.payload.get("crash"):
            os._exit(1)


def echo_worker_entrypoint(requests, responses, init_kwargs):
    from wwr.workers.job_queue import JobResult, JobStatus

    startup_delay = init_kwargs.get("startup_delay_s", 0)
    if startup_delay:
        time.sleep(startup_delay)

    calls_seen = 0
    while True:
        job = requests.get()
        if job is None:
            return
        calls_seen += 1
        start = time.monotonic()
        try:
            if job.payload.get("fail"):
                raise RuntimeError("intentional failure for testing")
            result = {"echo": job.payload, "calls_seen_by_this_worker": calls_seen}
            responses.put(
                JobResult(job_id=job.job_id, status=JobStatus.DONE, result=result, duration_s=time.monotonic() - start)
            )
        except Exception as e:  # noqa: BLE001
            responses.put(
                JobResult(job_id=job.job_id, status=JobStatus.FAILED, error=str(e), duration_s=time.monotonic() - start)
            )
