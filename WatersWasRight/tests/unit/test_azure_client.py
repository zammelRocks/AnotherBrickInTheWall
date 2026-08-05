import pytest

from wwr.grading.azure_client import AzureGraderClient, GradingAPIError

from _fakes import FakeAzureClient


async def test_grade_image_returns_response_content():
    fake = FakeAzureClient(responses=['{"total_score": 5, "max_score": 10, "rules": []}'])
    grader = AzureGraderClient(deployment="gpt-5.1", client=fake, base_backoff_s=0)

    result = await grader.grade_image(b"pngbytes", "grade this")
    assert result == '{"total_score": 5, "max_score": 10, "rules": []}'
    assert len(fake.completions.calls) == 1
    assert fake.completions.calls[0]["model"] == "gpt-5.1"


async def test_grade_image_retries_then_succeeds():
    fake = FakeAzureClient(responses=['{"total_score": 5, "max_score": 10, "rules": []}'], fail_times=2)
    grader = AzureGraderClient(deployment="gpt-5.1", client=fake, max_retries=3, base_backoff_s=0)

    result = await grader.grade_image(b"pngbytes", "grade this")
    assert result == '{"total_score": 5, "max_score": 10, "rules": []}'
    assert len(fake.completions.calls) == 3


async def test_grade_image_raises_after_exhausting_retries():
    fake = FakeAzureClient(fail_times=10)
    grader = AzureGraderClient(deployment="gpt-5.1", client=fake, max_retries=3, base_backoff_s=0)

    with pytest.raises(GradingAPIError):
        await grader.grade_image(b"pngbytes", "grade this")
    assert len(fake.completions.calls) == 3
