"""Async-first Azure OpenAI grading client.

Async-first because the concurrency model for grading is a bounded number of
in-flight HTTP requests (asyncio.Semaphore), not a worker process pool --
grading is I/O-bound, not GPU/CPU-bound, so processes would only add
overhead. A `client` can be injected (any object exposing an async
`chat.completions.create`) so tests never need a real Azure endpoint.
"""

from __future__ import annotations

import asyncio
import base64
from typing import Any, Protocol


class GradingAPIError(RuntimeError):
    """Raised when a grading call fails after all retries are exhausted."""


class _AsyncChatClient(Protocol):
    async def create(self, **kwargs: Any) -> Any: ...


def encode_image_base64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


class AzureGraderClient:
    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str | None = None,
        api_version: str = "2024-02-15-preview",
        deployment: str = "",
        max_retries: int = 3,
        base_backoff_s: float = 1.0,
        client: Any | None = None,
    ):
        self.deployment = deployment
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s

        if client is not None:
            self._client = client
        else:
            from openai import AsyncAzureOpenAI

            self._client = AsyncAzureOpenAI(
                api_key=api_key, api_version=api_version, azure_endpoint=endpoint
            )

    async def grade_image(
        self,
        image_bytes: bytes,
        prompt_text: str,
        temperature: float = 0.0,
        max_tokens: int = 1200,
    ) -> str:
        """Send one image + prompt, return the raw response text. Retries
        with exponential backoff on failure; raises GradingAPIError once
        retries are exhausted.
        """
        b64 = encode_image_base64(image_bytes)
        last_exc: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = await self._client.chat.completions.create(
                    model=self.deployment,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": "You are a strict grading engine."},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt_text},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                                },
                            ],
                        },
                    ],
                )
                return response.choices[0].message.content
            except Exception as e:  # noqa: BLE001 - deliberately broad, retried uniformly
                last_exc = e
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.base_backoff_s * (2**attempt))

        raise GradingAPIError(
            f"grading call failed after {self.max_retries} attempts"
        ) from last_exc
