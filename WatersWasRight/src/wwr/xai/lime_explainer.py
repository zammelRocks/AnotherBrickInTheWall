"""LIME attribution using Felzenszwalb superpixel segmentation (edge-
sensitive, avoids the giant blobs SLIC can produce on flat hand-drawn
graphs) and a regression predict_fn wrapping the surrogate.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image

from wwr.embeddings.resnet_encoder import build_preprocess
from wwr.surrogate.model import ProxyModel


def segment_image(image_array: np.ndarray, scale: float = 80, sigma: float = 0.5, min_size: int = 30) -> np.ndarray:
    from skimage.segmentation import felzenszwalb

    return felzenszwalb(image_array, scale=scale, sigma=sigma, min_size=min_size)


def make_predict_fn(proxy: ProxyModel, device: str = "cpu"):
    import torch

    preprocess = build_preprocess()

    def predict_fn(images: np.ndarray) -> np.ndarray:
        tensors = torch.stack([preprocess(Image.fromarray(im.astype(np.uint8))) for im in images]).to(device)
        with torch.no_grad():
            scores = proxy(tensors).cpu().numpy()
        return np.clip(scores, 0, 1).reshape(-1, 1)

    return predict_fn


@dataclass(frozen=True)
class LimeResult:
    image_array: np.ndarray
    overlay: np.ndarray
    segments: np.ndarray


def lime_attribution(
    image: Image.Image,
    proxy: ProxyModel,
    device: str = "cpu",
    n_samples: int = 1000,
    num_features: int = 12,
    segmentation_scale: float = 80,
    segmentation_sigma: float = 0.5,
    segmentation_min_size: int = 30,
) -> LimeResult:
    from lime.lime_image import LimeImageExplainer

    image_array = np.array(image.convert("RGB").resize((224, 224)))
    predict_fn = make_predict_fn(proxy, device=device)

    def segmentation_fn(arr):
        return segment_image(
            arr, scale=segmentation_scale, sigma=segmentation_sigma, min_size=segmentation_min_size
        )

    explainer = LimeImageExplainer()
    explanation = explainer.explain_instance(
        image_array,
        predict_fn,
        top_labels=1,
        num_samples=n_samples,
        segmentation_fn=segmentation_fn,
        hide_color=255,
    )

    label = explanation.top_labels[0]
    weights = dict(explanation.local_exp[label])
    segments = explanation.segments
    top_ids = sorted(weights, key=lambda k: abs(weights[k]), reverse=True)[:num_features]

    overlay = image_array.astype(float) / 255.0
    for segment_id in top_ids:
        mask = segments == segment_id
        weight = weights.get(segment_id, 0)
        color = np.array([0.0, 0.65, 0.0]) if weight > 0 else np.array([0.65, 0.0, 0.0])
        overlay[mask] = overlay[mask] * 0.35 + color * 0.65

    return LimeResult(image_array=image_array, overlay=np.clip(overlay, 0, 1), segments=segments)


def lime_attribution_from_bytes(image_bytes: bytes, proxy: ProxyModel, **kwargs) -> LimeResult:
    image = Image.open(BytesIO(image_bytes))
    return lime_attribution(image, proxy, **kwargs)
