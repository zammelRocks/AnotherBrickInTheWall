"""Real multiprocessing.Process lifecycle test for ProcessWorkerPool, using a
trivial echo worker (no GPU needed) so this validates pool mechanics -- job
submission, result retrieval, worker residency across multiple jobs, and
clean shutdown -- independent of the expensive SD/embedding workers.
"""

import pytest

from wwr.workers.job_queue import JobStatus
from wwr.workers.pool import ProcessWorkerPool

from _echo_worker import crash_once_worker_entrypoint, echo_worker_entrypoint


def test_pool_starts_processes_and_reports_alive():
    pool = ProcessWorkerPool(echo_worker_entrypoint, pool_size=2)
    pool.start()
    try:
        assert pool.size() == 2
        assert pool.is_alive()
    finally:
        pool.stop()


def test_pool_submit_and_result_roundtrip():
    pool = ProcessWorkerPool(echo_worker_entrypoint, pool_size=1)
    pool.start()
    try:
        job_id = pool.submit({"value": 42})
        result = pool.result(job_id, timeout=10)
        assert result.status == JobStatus.DONE
        assert result.result["echo"] == {"value": 42}
    finally:
        pool.stop()


def test_pool_worker_stays_resident_across_multiple_jobs():
    """A single worker handling multiple jobs should report an increasing
    'calls_seen' counter -- proof the process (and any model it held) wasn't
    torn down and reloaded between jobs.
    """
    pool = ProcessWorkerPool(echo_worker_entrypoint, pool_size=1)
    pool.start()
    try:
        counts = []
        for i in range(3):
            job_id = pool.submit({"i": i})
            result = pool.result(job_id, timeout=10)
            counts.append(result.result["calls_seen_by_this_worker"])
        assert counts == [1, 2, 3]
    finally:
        pool.stop()


def test_pool_reports_failure_without_crashing_worker():
    pool = ProcessWorkerPool(echo_worker_entrypoint, pool_size=1)
    pool.start()
    try:
        fail_job = pool.submit({"fail": True})
        fail_result = pool.result(fail_job, timeout=10)
        assert fail_result.status == JobStatus.FAILED
        assert "intentional failure" in fail_result.error

        # worker should still be alive and able to process the next job
        ok_job = pool.submit({"value": "still alive"})
        ok_result = pool.result(ok_job, timeout=10)
        assert ok_result.status == JobStatus.DONE
    finally:
        pool.stop()


def test_pool_stop_terminates_processes():
    pool = ProcessWorkerPool(echo_worker_entrypoint, pool_size=2)
    pool.start()
    pool.stop()
    assert not pool.is_alive()


def test_pool_bounds_wait_with_timeout_when_a_worker_dies():
    """Current behavior (no auto-restart yet): if a worker process dies
    mid-job, result() must time out rather than hang forever -- a caller
    always gets a bounded wait, even without automatic recovery.
    """
    pool = ProcessWorkerPool(crash_once_worker_entrypoint, pool_size=1)
    pool.start()
    try:
        job_id = pool.submit({"crash": True})
        with pytest.raises(TimeoutError):
            pool.result(job_id, timeout=3)
        assert not pool.is_alive()  # the crashed worker is confirmed dead, not silently hung
    finally:
        pool.stop(graceful=False)
