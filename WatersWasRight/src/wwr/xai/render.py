"""Renders XAI attribution maps to PNGs, matching the paper's figure
layouts (reference | student | IG | Grad-CAM, and student | LIME overlay).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def render_saliency_panel(
    reference_image,
    student_image,
    ig_map: np.ndarray,
    gradcam_map_arr: np.ndarray,
    save_path: str | Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(reference_image)
    axes[0].set_title("Reference (correct)")
    axes[1].imshow(student_image)
    axes[1].set_title("Student submission")
    axes[2].imshow(student_image)
    axes[2].imshow(ig_map, cmap="jet", alpha=0.5)
    axes[2].set_title("IG + SmoothGrad")
    axes[3].imshow(student_image)
    axes[3].imshow(gradcam_map_arr, cmap="jet", alpha=0.5)
    axes[3].set_title("Grad-CAM")
    for ax in axes:
        ax.axis("off")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path


def render_lime_panel(student_image_array: np.ndarray, overlay: np.ndarray, save_path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(student_image_array)
    axes[0].set_title("Student submission")
    axes[1].imshow(overlay)
    axes[1].set_title("LIME (green = supports score, red = hurts score)")
    for ax in axes:
        ax.axis("off")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path
