from pathlib import Path

from wwr.caching.grading_cache import GradingCache
from wwr.grading.azure_client import AzureGraderClient
from wwr.workers.grading_concurrency import GradingJob, grade_many

from _fakes import FakeAzureClient


async def test_grade_many_calls_client_and_populates_cache(tmp_path):
    fake = FakeAzureClient(
        responses=[
            '{"total_score": 5, "max_score": 10, "rules": []}',
            '{"total_score": 8, "max_score": 10, "rules": []}',
        ]
    )
    client = AzureGraderClient(deployment="gpt-5.1", client=fake, base_backoff_s=0)
    cache = GradingCache(tmp_path)

    jobs = [
        GradingJob(Path("img0.png"), b"image bytes 0", "prompt A"),
        GradingJob(Path("img1.png"), b"image bytes 1", "prompt B"),
    ]

    results = await grade_many(jobs, client, cache, prompt_version="v1", model_deployment="gpt-5.1")

    assert len(results) == 2
    assert all(r.error is None for r in results)
    assert not any(r.from_cache for r in results)
    assert {r.result.total_score for r in results} == {5.0, 8.0}
    assert len(fake.completions.calls) == 2


async def test_grade_many_second_call_hits_cache_no_new_api_calls(tmp_path):
    fake = FakeAzureClient(responses=['{"total_score": 5, "max_score": 10, "rules": []}'])
    client = AzureGraderClient(deployment="gpt-5.1", client=fake, base_backoff_s=0)
    cache = GradingCache(tmp_path)

    job = GradingJob(Path("img0.png"), b"same image bytes", "same prompt")

    first = await grade_many([job], client, cache, prompt_version="v1", model_deployment="gpt-5.1")
    assert not first[0].from_cache
    assert len(fake.completions.calls) == 1

    second = await grade_many([job], client, cache, prompt_version="v1", model_deployment="gpt-5.1")
    assert second[0].from_cache
    assert second[0].result.total_score == 5
    assert len(fake.completions.calls) == 1  # no new API call


async def test_grade_many_one_failure_does_not_abort_the_batch(tmp_path):
    fake = FakeAzureClient(fail_times=10)  # every call fails
    client = AzureGraderClient(deployment="gpt-5.1", client=fake, max_retries=1, base_backoff_s=0)
    cache = GradingCache(tmp_path)

    jobs = [
        GradingJob(Path("img0.png"), b"bad image", "prompt A"),
        GradingJob(Path("img1.png"), b"another bad image", "prompt B"),
    ]

    results = await grade_many(jobs, client, cache, prompt_version="v1", model_deployment="gpt-5.1")

    assert len(results) == 2
    assert all(r.result is None for r in results)
    assert all(r.error is not None for r in results)


async def test_grade_many_respects_concurrency_bound(tmp_path):
    import asyncio

    max_in_flight = 0
    current = 0

    class TrackingCompletions:
        async def create(self, **kwargs):
            nonlocal max_in_flight, current
            current += 1
            max_in_flight = max(max_in_flight, current)
            await asyncio.sleep(0.01)
            current -= 1

            class _R:
                class _C:
                    class _M:
                        content = '{"total_score": 1, "max_score": 1, "rules": []}'
                    message = _M()
                choices = [_C()]
            return _R()

    class TrackingChat:
        completions = TrackingCompletions()

    class TrackingClient:
        chat = TrackingChat()

    client = AzureGraderClient(deployment="gpt-5.1", client=TrackingClient(), base_backoff_s=0)
    cache = GradingCache(tmp_path)
    jobs = [GradingJob(Path(f"img{i}.png"), f"bytes {i}".encode(), "prompt") for i in range(10)]

    await grade_many(jobs, client, cache, prompt_version="v1", model_deployment="gpt-5.1", concurrency=3)

    assert max_in_flight <= 3
