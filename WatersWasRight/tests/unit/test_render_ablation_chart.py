from wwr.xai.render import render_ablation_bar_chart


def test_render_ablation_bar_chart_writes_a_file(tmp_path):
    out_path = render_ablation_bar_chart(
        original_ratio=0.3,
        variant_ratios={"full": 0.3, "no_rubric": 0.8, "no_instr": 0.3, "image_only": 0.5},
        save_path=tmp_path / "ablation.png",
    )
    assert out_path.exists()
    assert out_path.stat().st_size > 0


def test_render_ablation_bar_chart_handles_none_values(tmp_path):
    out_path = render_ablation_bar_chart(
        original_ratio=0.3,
        variant_ratios={"full": 0.3, "no_rubric": None},
        save_path=tmp_path / "ablation_with_none.png",
    )
    assert out_path.exists()
