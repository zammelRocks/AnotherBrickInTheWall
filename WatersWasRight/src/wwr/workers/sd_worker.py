"""SD worker process entry point: builds one SDGenerator (loading weights
once) and then loops, handling one generation job at a time, keeping the
model resident for the life of the process.
"""

from __future__ import annotations

import multiprocessing as mp
import time
import traceback

from wwr.generation.sd_pipeline import DEFAULT_MODEL_ID, SDGenerator
from wwr.workers.job_queue import Job, JobResult, JobStatus


def sd_worker_entrypoint(requests: mp.Queue, responses: mp.Queue, init_kwargs: dict) -> None:
    generator = SDGenerator(**init_kwargs)

    while True:
        job: Job | None = requests.get()
        if job is None:  # sentinel -> shut down
            return

        start = time.monotonic()
        try:
            payload = job.payload
            image_bytes = generator.generate_bytes(
                payload["reference_image_bytes"], payload["prompt"], payload["params"]
            )
            responses.put(
                JobResult(
                    job_id=job.job_id,
                    status=JobStatus.DONE,
                    result=image_bytes,
                    duration_s=time.monotonic() - start,
                )
            )
        except Exception as e:  # noqa: BLE001 - report to caller, keep worker alive
            responses.put(
                JobResult(
                    job_id=job.job_id,
                    status=JobStatus.FAILED,
                    error=f"{e}\n{traceback.format_exc()}",
                    duration_s=time.monotonic() - start,
                )
            )


def make_sd_worker_pool(
    pool_size: int = 1, model_id: str = DEFAULT_MODEL_ID, device: str | None = None
):
    from wwr.workers.pool import ProcessWorkerPool

    return ProcessWorkerPool(
        sd_worker_entrypoint,
        pool_size=pool_size,
        init_kwargs={"model_id": model_id, "device": device},
    )
