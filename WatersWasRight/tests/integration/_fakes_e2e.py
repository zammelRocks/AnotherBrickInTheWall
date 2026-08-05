"""Fakes for the mocked end-to-end orchestration test: a solid-color image
generator (no SD/GPU) and a grading client whose score is a deterministic
function of the strength that produced the image (no Azure/network).
"""

import base64
from io import BytesIO

from PIL import Image

from wwr.domain.models import GenerationParams


class FakeImageGenerator:
    def __init__(self):
        self.calls = 0
        self.strength_by_bytes: dict[bytes, float] = {}

    def generate_bytes(self, reference_image_bytes: bytes, prompt: str, params: GenerationParams) -> bytes:
        self.calls += 1
        value = max(0, min(255, int(round(params.strength * 255))))
        image = Image.new("RGB", (16, 16), color=(value, value, value))
        buf = BytesIO()
        image.save(buf, format="PNG")
        image_bytes = buf.getvalue()
        self.strength_by_bytes[image_bytes] = params.strength
        return image_bytes


class _ChatCompletions:
    def __init__(self, create_fn):
        self._create_fn = create_fn

    async def create(self, **kwargs):
        return await self._create_fn(**kwargs)


class _Chat:
    def __init__(self, completions):
        self.completions = completions


class _Message:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Message(content)


class _Response:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class DeterministicGradingClient:
    """score_ratio == the strength that produced the image (looked up via
    the shared FakeImageGenerator), giving a non-trivial, reproducible
    score spread across Confusing / Robust-to-Noise / Neither.
    """

    def __init__(self, generator: FakeImageGenerator, max_score: float = 10):
        self._generator = generator
        self._max_score = max_score
        self.calls = 0
        self.chat = _Chat(_ChatCompletions(self._create))

    async def _create(self, **kwargs):
        self.calls += 1
        content = kwargs["messages"][1]["content"]
        image_url = next(c["image_url"]["url"] for c in content if c["type"] == "image_url")
        b64 = image_url.split(",", 1)[1]
        image_bytes = base64.b64decode(b64)
        strength = self._generator.strength_by_bytes.get(image_bytes, 0.5)
        score = round(strength * self._max_score, 2)
        payload = f'{{"total_score": {score}, "max_score": {self._max_score}, "rules": []}}'
        return _Response(payload)
