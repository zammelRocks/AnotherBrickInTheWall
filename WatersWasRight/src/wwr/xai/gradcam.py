"""Grad-CAM on the surrogate's last convolutional layer (ResNet-50 layer4's
final block), upsampled to input resolution.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image

from wwr.embeddings.resnet_encoder import build_preprocess
from wwr.surrogate.model import ProxyModel
from wwr.xai.saliency import normalize_attribution_map


def last_conv_layer(proxy: ProxyModel):
    """ResNet-50's `body` is Sequential(conv1, bn1, relu, maxpool, layer1,
    layer2, layer3, layer4, avgpool) -- index 7 is layer4, the last
    residual stage; `[-1].conv3` is its final conv (verified against the
    live torchvision module graph, not assumed from memory).
    """
    return proxy.encoder.body[7][-1].conv3


def gradcam_map(image: Image.Image, proxy: ProxyModel, device: str = "cpu", sigma: float = 6.0) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from captum.attr import LayerGradCam

    preprocess = build_preprocess()
    inp = preprocess(image.convert("RGB")).unsqueeze(0).to(device)

    grad_cam = LayerGradCam(proxy, last_conv_layer(proxy))
    attribution = grad_cam.attribute(inp, relu_attributions=True)

    attribution_np = attribution.squeeze().detach().cpu().numpy()
    attribution_tensor = torch.tensor(attribution_np).unsqueeze(0).unsqueeze(0)
    upsampled = F.interpolate(
        attribution_tensor, size=inp.shape[-2:], mode="bicubic", align_corners=False
    ).squeeze().numpy()

    return normalize_attribution_map(upsampled, sigma=sigma)


def gradcam_map_from_bytes(image_bytes: bytes, proxy: ProxyModel, **kwargs) -> np.ndarray:
    image = Image.open(BytesIO(image_bytes))
    return gradcam_map(image, proxy, **kwargs)
