"""Integrated Gradients + SmoothGrad pixel-level attribution against the
surrogate, using a blurred (not black) baseline so the model isn't
attributing importance to "how different from solid black" a pixel is.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from wwr.embeddings.resnet_encoder import build_preprocess
from wwr.surrogate.model import ProxyModel


def normalize_attribution_map(attribution_map: np.ndarray, sigma: float, percentile: float = 99.0) -> np.ndarray:
    smoothed = gaussian_filter(attribution_map, sigma=sigma)
    clip_value = np.percentile(smoothed, percentile)
    return np.clip(smoothed, 0, clip_value) / (clip_value + 1e-9)


def integrated_gradients_smoothgrad(
    image: Image.Image,
    proxy: ProxyModel,
    device: str = "cpu",
    n_smooth: int = 20,
    stdevs: float = 0.05,
    n_steps: int = 50,
    sigma: float = 4.0,
    baseline_blur_kernel: int = 51,
    baseline_blur_sigma: float = 15.0,
) -> np.ndarray:
    import torch
    import torchvision.transforms.functional as tvf
    from captum.attr import IntegratedGradients, NoiseTunnel

    preprocess = build_preprocess()
    inp = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
    inp.requires_grad_(True)

    baseline = tvf.gaussian_blur(inp.detach(), kernel_size=baseline_blur_kernel, sigma=baseline_blur_sigma)

    integrated_gradients = IntegratedGradients(proxy)
    noise_tunnel = NoiseTunnel(integrated_gradients)
    attribution = noise_tunnel.attribute(
        inp,
        baselines=baseline,
        nt_type="smoothgrad",
        nt_samples=n_smooth,
        stdevs=stdevs,
        n_steps=n_steps,
        internal_batch_size=4,
    )

    attribution_map = attribution.squeeze().detach().cpu().numpy()
    attribution_map = np.abs(attribution_map).sum(axis=0)
    return normalize_attribution_map(attribution_map, sigma=sigma)


def integrated_gradients_smoothgrad_from_bytes(image_bytes: bytes, proxy: ProxyModel, **kwargs) -> np.ndarray:
    image = Image.open(BytesIO(image_bytes))
    return integrated_gradients_smoothgrad(image, proxy, **kwargs)
