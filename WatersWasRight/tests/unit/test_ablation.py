from pathlib import Path

from wwr.grading.ablation import run_ablation_batch
from wwr.grading.azure_client import AzureGraderClient


class _Message:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Message(content)


class _Response:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class _ChatCompletions:
    def __init__(self, create_fn):
        self._create_fn = create_fn

    async def create(self, **kwargs):
        return await self._create_fn(**kwargs)


class _Chat:
    def __init__(self, completions):
        self.completions = completions


class VariantAwareFakeClient:
    """Response depends on which ablation variant's prompt text was passed
    (detected by presence/absence of the Rubric:/Instruction: markers) --
    robust under concurrent asyncio.gather regardless of call ordering.
    """

    def __init__(self, max_score=10, no_rubric_boost=5):
        self.max_score = max_score
        self.no_rubric_boost = no_rubric_boost
        self.calls: list[str] = []
        self.chat = _Chat(_ChatCompletions(self._create))

    async def _create(self, **kwargs):
        prompt_text = kwargs["messages"][1]["content"][0]["text"]
        self.calls.append(prompt_text)
        has_rubric = "Rubric:" in prompt_text
        has_instruction = "Instruction:" in prompt_text

        if has_rubric and has_instruction:
            score = 3  # full
        elif has_instruction and not has_rubric:
            score = 3 + self.no_rubric_boost  # no_rubric: score rises when rubric is removed
        elif has_rubric and not has_instruction:
            score = 3  # no_instr
        else:
            score = 5  # image_only

        payload = f'{{"total_score": {score}, "max_score": {self.max_score}, "rules": []}}'
        return _Response(payload)


def test_run_ablation_batch_produces_all_four_variants():
    fake = VariantAwareFakeClient(max_score=10)
    client = AzureGraderClient(deployment="gpt-5.1", client=fake, base_backoff_s=0)

    images = [(Path("img0.png"), b"image bytes 0", 0.3)]
    results = _run(run_ablation_batch("ex1", images, "do the thing", {"max_score": 10, "rules": []}, 10, client))

    assert len(results) == 1
    result = results[0]
    assert set(result.variant_ratios.keys()) == {"full", "no_rubric", "no_instr", "image_only"}
    assert result.variant_ratios["full"] == 0.3
    assert result.original_ratio == 0.3
    assert result.exercise_id == "ex1"


def test_run_ablation_batch_interprets_rubric_driven_score():
    fake = VariantAwareFakeClient(max_score=10, no_rubric_boost=5)  # delta = 0.5 > threshold
    client = AzureGraderClient(deployment="gpt-5.1", client=fake, base_backoff_s=0)

    images = [(Path("img0.png"), b"image bytes 0", 0.3)]
    results = _run(run_ablation_batch("ex1", images, "do the thing", {"max_score": 10, "rules": []}, 10, client))

    assert "rubric constrained" in results[0].interpretation


def test_run_ablation_batch_interprets_visual_driven_score():
    fake = VariantAwareFakeClient(max_score=10, no_rubric_boost=0)  # delta = 0 -> not rubric-driven
    client = AzureGraderClient(deployment="gpt-5.1", client=fake, base_backoff_s=0)

    images = [(Path("img0.png"), b"image bytes 0", 0.3)]
    results = _run(run_ablation_batch("ex1", images, "do the thing", {"max_score": 10, "rules": []}, 10, client))

    assert results[0].interpretation == "visual content drove the score"


def test_run_ablation_batch_handles_multiple_images_independently():
    fake = VariantAwareFakeClient(max_score=10)
    client = AzureGraderClient(deployment="gpt-5.1", client=fake, base_backoff_s=0)

    images = [
        (Path("img0.png"), b"image bytes 0", 0.3),
        (Path("img1.png"), b"image bytes 1", 0.3),
    ]
    results = _run(run_ablation_batch("ex1", images, "do the thing", {"max_score": 10, "rules": []}, 10, client))

    assert len(results) == 2
    assert all(r.variant_ratios["full"] == 0.3 for r in results)
    # 4 variant calls per image x 2 images
    assert len(fake.calls) == 8


def _run(coro):
    import asyncio

    return asyncio.run(coro)
