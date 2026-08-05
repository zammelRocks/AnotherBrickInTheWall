import pytest

from wwr.workers.job_queue import Job, JobQueue, JobResult, JobStatus


def test_submit_enqueues_a_job_with_matching_id():
    q = JobQueue()
    job_id = q.submit({"foo": "bar"})

    job: Job = q.requests.get(timeout=2)
    assert job.job_id == job_id
    assert job.payload == {"foo": "bar"}


def test_poll_returns_none_when_no_result_yet():
    q = JobQueue()
    q.submit({"foo": "bar"})
    assert q.poll("nonexistent-job-id") is None


def test_poll_returns_result_once_available():
    q = JobQueue()
    job_id = q.submit({"foo": "bar"})
    q.requests.get(timeout=2)  # simulate a worker picking up the job

    q.responses.put(JobResult(job_id=job_id, status=JobStatus.DONE, result=42))

    result = q.wait(job_id, timeout=2)
    assert result.status == JobStatus.DONE
    assert result.result == 42


def test_wait_raises_timeout_error_if_never_completed():
    q = JobQueue()
    job_id = q.submit({"foo": "bar"})
    with pytest.raises(TimeoutError):
        q.wait(job_id, timeout=0.5)


def test_wait_buffers_out_of_order_results_for_other_jobs():
    q = JobQueue()
    job_a = q.submit({"a": 1})
    job_b = q.submit({"b": 2})

    # Results arrive out of order relative to submission
    q.responses.put(JobResult(job_id=job_b, status=JobStatus.DONE, result="B"))
    q.responses.put(JobResult(job_id=job_a, status=JobStatus.DONE, result="A"))

    result_a = q.wait(job_a, timeout=2)
    result_b = q.wait(job_b, timeout=2)
    assert result_a.result == "A"
    assert result_b.result == "B"


def test_health_reports_pending_and_buffered_counts():
    q = JobQueue()
    job_id = q.submit({"a": 1})
    health = q.health()
    assert health["pending_requests"] == 1
    assert health["buffered_responses"] == 0

    q.requests.get(timeout=2)
    q.responses.put(JobResult(job_id=job_id, status=JobStatus.DONE, result=1))
    q.poll(job_id)  # drains into buffer then pops it back out
