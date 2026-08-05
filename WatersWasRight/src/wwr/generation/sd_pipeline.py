"""Stable Diffusion v1.5 img2img generator.

Expensive to construct (loads several GB of weights onto the GPU) -- meant
to be instantiated exactly once per SD worker process (see
wwr.workers.sd_worker) and reused across every generate() call in that
process's lifetime, never reloaded per call.
"""

from __future__ import annotations

from io import BytesIO

from PIL import Image

from wwr.domain.models import GenerationParams

DEFAULT_MODEL_ID = "runwayml/stable-diffusion-v1-5"


class SDGenerator:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
        dtype: object | None = None,
    ):
        import torch

        self._model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)
        self._pipe = None
        self._compel = None

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return

        from compel import Compel
        from diffusers import StableDiffusionImg2ImgPipeline

        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(self._model_id, torch_dtype=self.dtype)
        pipe = pipe.to(self.device)
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
        pipe.set_progress_bar_config(disable=True)

        self._pipe = pipe
        self._compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder)

    def generate(self, reference_image: Image.Image, prompt: str, params: GenerationParams) -> Image.Image:
        self._ensure_loaded()
        import torch

        generator = None
        if params.seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(params.seed)

        prompt_embeds = self._compel(prompt)
        result = self._pipe(
            prompt_embeds=prompt_embeds,
            image=reference_image.convert("RGB").resize((512, 512)),
            strength=params.strength,
            guidance_scale=params.guidance_scale,
            num_inference_steps=params.num_inference_steps,
            generator=generator,
        )
        return result.images[0]

    def generate_bytes(self, reference_image_bytes: bytes, prompt: str, params: GenerationParams) -> bytes:
        reference_image = Image.open(BytesIO(reference_image_bytes))
        output_image = self.generate(reference_image, prompt, params)
        buf = BytesIO()
        output_image.save(buf, format="PNG")
        return buf.getvalue()
