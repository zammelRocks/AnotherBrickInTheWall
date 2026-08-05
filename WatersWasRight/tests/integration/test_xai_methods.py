"""Real ResNet-50 + captum/lime forward+backward passes on the tiny fixture
image. Fast on CPU (weights already cached locally, proven in
test_embedding_service.py), so these run in the default suite rather than
being gpu-marked.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from wwr.surrogate.model import ProxyModel
from wwr.xai.gradcam import gradcam_map, last_conv_layer
from wwr.xai.lime_explainer import lime_attribution
from wwr.xai.render import render_lime_panel, render_saliency_panel
from wwr.xai.saliency import integrated_gradients_smoothgrad

FIXTURE_IMAGE_PATH = (
    Path(__file__).parent.parent / "fixtures" / "exercises" / "exercise_demo" / "reference.png"
)


def _load_fixture_image() -> Image.Image:
    return Image.open(FIXTURE_IMAGE_PATH)


def test_last_conv_layer_is_the_final_layer4_conv():
    proxy = ProxyModel()
    layer = last_conv_layer(proxy)
    assert layer is proxy.encoder.body[7][-1].conv3
    assert layer.out_channels == 2048


def test_integrated_gradients_smoothgrad_returns_normalized_map():
    proxy = ProxyModel()
    image = _load_fixture_image()

    attribution_map = integrated_gradients_smoothgrad(
        image, proxy, n_smooth=2, n_steps=4  # small values: this is a wiring/shape test, not a quality test
    )

    assert attribution_map.shape == (224, 224)
    assert attribution_map.min() >= 0.0
    assert attribution_map.max() <= 1.0 + 1e-6


def test_gradcam_map_returns_normalized_map():
    proxy = ProxyModel()
    image = _load_fixture_image()

    attribution_map = gradcam_map(image, proxy)

    assert attribution_map.shape == (224, 224)
    assert attribution_map.min() >= 0.0
    assert attribution_map.max() <= 1.0 + 1e-6


def test_lime_attribution_returns_valid_overlay():
    proxy = ProxyModel()
    image = _load_fixture_image()

    result = lime_attribution(image, proxy, n_samples=20, num_features=4)

    assert result.image_array.shape == (224, 224, 3)
    assert result.overlay.shape == (224, 224, 3)
    assert result.overlay.min() >= 0.0
    assert result.overlay.max() <= 1.0 + 1e-6
    assert result.segments.shape == (224, 224)


def test_render_saliency_panel_writes_a_file(tmp_path):
    image = _load_fixture_image().convert("RGB").resize((224, 224))
    dummy_map = np.random.rand(224, 224)

    out_path = render_saliency_panel(image, image, dummy_map, dummy_map, tmp_path / "panel.png")

    assert out_path.exists()
    assert out_path.stat().st_size > 0


def test_render_lime_panel_writes_a_file(tmp_path):
    image_array = np.array(_load_fixture_image().convert("RGB").resize((224, 224)))
    overlay = image_array.astype(float) / 255.0

    out_path = render_lime_panel(image_array, overlay, tmp_path / "lime_panel.png")

    assert out_path.exists()
    assert out_path.stat().st_size > 0
