"""Semaphore-bounded concurrent grading dispatcher.

Not a worker pool -- grading is pure I/O (HTTP calls to Azure), so a single
event loop with a bounded semaphore is the right concurrency primitive, not
separate processes. Checks GradingCache before making any call, so repeated
runs over the same images/prompt never re-pay for already-graded work.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from wwr.caching.grading_cache import GradingCache
from wwr.domain.ids import image_content_hash
from wwr.domain.models import GradingResult
from wwr.grading.azure_client import AzureGraderClient
from wwr.grading.parsing import GradingParseError, build_grading_result


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class GradingJob:
    image_path: Path
    image_bytes: bytes
    prompt_text: str
    prompt_variant: str = "full"


@dataclass(frozen=True)
class GradingJobResult:
    job: GradingJob
    result: GradingResult | None
    error: str | None
    from_cache: bool


async def grade_many(
    jobs: list[GradingJob],
    client: AzureGraderClient,
    cache: GradingCache,
    prompt_version: str,
    model_deployment: str,
    concurrency: int = 12,
    temperature: float = 0.0,
    max_tokens: int = 1200,
) -> list[GradingJobResult]:
    semaphore = asyncio.Semaphore(concurrency)

    async def _run_one(job: GradingJob) -> GradingJobResult:
        image_hash = image_content_hash(job.image_bytes)
        cached = cache.get_or_none(image_hash, prompt_version, model_deployment)
        if cached is not None:
            return GradingJobResult(job=job, result=cached, error=None, from_cache=True)

        async with semaphore:
            try:
                response_text = await client.grade_image(
                    job.image_bytes, job.prompt_text, temperature=temperature, max_tokens=max_tokens
                )
                result = build_grading_result(
                    job.image_path,
                    job.image_bytes,
                    response_text,
                    job.prompt_variant,
                    model_deployment,
                    _utc_now_iso(),
                )
                cache.put(image_hash, prompt_version, result)
                return GradingJobResult(job=job, result=result, error=None, from_cache=False)
            except (GradingParseError, Exception) as e:  # noqa: BLE001
                return GradingJobResult(job=job, result=None, error=str(e), from_cache=False)

    return list(await asyncio.gather(*(_run_one(job) for job in jobs)))
