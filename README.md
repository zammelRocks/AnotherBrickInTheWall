

# WatersWasRight (`wwr`)

<img width="882" height="462" alt="image" src="https://github.com/user-attachments/assets/31fea1ef-a647-4cef-b819-f13c32e82eab" />

Clean-room rewrite of the "Stress Testing the Grading Wall" pipeline: an
explainable stress-testing framework for MLLM-graded hand-drawn physics
graphs. Given just an exercise's instructions, rubric, reference/solution
graph, and a short interpretation hint, one call produces:

1. A **synthetic data folder**, structured per exercise/round, with every
   generated image and its generation metadata.
2. A **grading JSON** with full per-image LLM grading detail (score, rule
   breakdown, explanations, classification).
3. An **XAI folder**, organized by edge-case category and method
   (saliency, Grad-CAM, LIME, ablation).
4. A **stats.xlsx** summarizing edge-case rates, surrogate fit quality,
   ablation deltas, prompt-improvement significance, borderline/uncertain
   cases, and cache hit rates -- the place to look for failures at a
   glance.

The old notebook-based implementation (repo root, outside this folder)
stays untouched as reference; nothing here imports from it.

## Install

```bash
pip install -e .
```

Uses the same pinned environment as the rest of the repo (`venv_sd/`):
Python 3.11, torch 2.5.1+cu121, diffusers, compel, captum, lime,
scikit-optimize, optuna, pandas/openpyxl.

Copy `.env.example` to `.env` and fill in your Azure OpenAI credentials.

## Run

```bash
wwr run --exercise examples/exercises/exercise_1 --output-root ./out/run1
wwr run-batch --exercises-dir examples/exercises --output-root ./out/run1
```

Each exercise folder needs `manifest.yaml` + the files it references
(`reference_image`, `instruction_file`, `rubric_file`) -- see
`examples/exercises/exercise_1/` for the shape.

## Architecture

- `config/` -- typed manifest loading (pydantic v2) and run-level settings
  (env-sourced Azure credentials, pool sizes, concurrency).
- `caching/` -- a generic `Cache` protocol with filesystem-backed
  implementations for generated images, embeddings (content-hash keyed),
  grading responses (image-hash + prompt-version keyed), and versioned
  surrogate checkpoints.
- `generation/` + `workers/sd_worker.py` -- Stable Diffusion img2img,
  hosted in a long-lived worker process (`ProcessWorkerPool`) so the model
  loads once, not per call.
- `grading/` -- async Azure OpenAI client with bounded concurrency
  (`workers/grading_concurrency.py`), prompt ablation, and prompt
  improvement + paired t-test comparison.
- `embeddings/` + `classification/` -- ResNet-50 similarity to the
  reference graph, crossed with score_ratio, to label Confusing /
  Robust-to-Noise / Neither, plus borderline-case flagging.
- `optimization/` -- Bayesian Optimization (GP + Expected Improvement) for
  Confusing-image hunting, Optuna/TPE for Robust-to-Noise hunting.
- `surrogate/` + `xai/` -- a frozen-ResNet-50-backed proxy model, with
  Integrated Gradients+SmoothGrad, Grad-CAM, and LIME (Felzenszwalb
  superpixels) attribution.
- `orchestration/` -- `run_exercise()` (single exercise, all four
  deliverables) and `run_many()` (batch, plus a cross-exercise rollup).
- `cli.py` -- `wwr run` / `wwr run-batch`.

## Testing

```bash
pytest                          # unit + fast integration (no GPU/network)
pytest -m gpu                   # real Stable Diffusion generation
```

`tests/unit/` is fully mocked (no GPU, no network). `tests/integration/`
uses the real ResNet-50 encoder (CPU-fast, weights cached locally) and,
for the mocked end-to-end pipeline test, a fake generator + fake grading
client -- so the wiring is validated without GPU or API cost. Only
`test_sd_generation_smoke.py` is marked `gpu` and skipped by default.

## Known limitations

- Ablation and prompt-improvement re-grades are deliberate one-off
  diagnostics and are **not** cached -- rerunning them re-pays the API
  cost every time, unlike the main grading loop.
- The worker pool detects a crashed worker via a bounded timeout but does
  not yet auto-restart it; a dead worker must be replaced by restarting
  the pool.
- The surrogate is a linear probe on frozen ResNet-50 features (no
  layer4 fine-tuning), matching the paper's own caveat that this proxy
  only partially captures the MLLM's behavior and is meant for exploratory
  attribution, not exact reproduction.
