import pytest

from wwr.reporting.xai_folder_builder import xai_output_path


def test_xai_output_path_creates_expected_structure(tmp_path):
    path = xai_output_path(tmp_path, "confusing", "saliency", "img_0042")
    assert path == tmp_path / "confusing" / "saliency" / "img_0042.png"
    assert path.parent.exists()  # parent dirs created eagerly


def test_xai_output_path_robust_to_noise_category(tmp_path):
    path = xai_output_path(tmp_path, "robust_to_noise", "gradcam", "img_0001")
    assert "robust_to_noise" in str(path)
    assert "gradcam" in str(path)


def test_xai_output_path_rejects_unknown_category(tmp_path):
    with pytest.raises(ValueError):
        xai_output_path(tmp_path, "bogus_category", "saliency", "img_0001")


def test_xai_output_path_rejects_unknown_method(tmp_path):
    with pytest.raises(ValueError):
        xai_output_path(tmp_path, "confusing", "bogus_method", "img_0001")


def test_xai_output_path_custom_suffix(tmp_path):
    path = xai_output_path(tmp_path, "confusing", "ablation", "img_0001_ablation", suffix="xlsx")
    assert path.suffix == ".xlsx"
