# Adversarial Test Case Generation via Bayesian Optimization

**A Comprehensive Framework for Automated Discovery of Challenging yet Valid Educational Assessment Images**

---

## Table of Contents

1. [Overview](#overview)
2. [Problem Statement](#problem-statement)
3. [Solution Architecture](#solution-architecture)
4. [Installation](#installation)
5. [Quick Start](#quick-start)
6. [Configuration](#configuration)
7. [Pipeline Workflow](#pipeline-workflow)
8. [Key Concepts](#key-concepts)
9. [Output & Results](#output--results)
10. [Troubleshooting](#troubleshooting)
11. [Project Structure](#project-structure)

---

## Overview

This project implements a **fully automated pipeline** for discovering challenging yet valid test images for educational assessment systems. The approach combines three powerful technologies:

- **Stable Diffusion v1.5**: Generative image creation with fine-grained control via the strength parameter
- **Azure OpenAI GPT-4V**: Vision-language grading to evaluate generated images against rubrics
- **Optuna TPE**: Bayesian optimization to systematically search parameter space

**The Core Innovation**: A **peaked reward objective function** that rewards images in the "sweet spot"—images that pass grading (validity) but are challenging enough to differentiate capable systems (difficulty).

---

## Problem Statement

### The Challenge

Educational assessment systems increasingly rely on automated grading. To validate these systems robustly, we need test images that satisfy two competing criteria:

1. **Validity**: The image correctly demonstrates the concept (passes grader threshold)
2. **Difficulty**: The image is challenging enough to differentiate capable from incapable systems

Standard approaches (e.g., random image generation) are inefficient; they waste computational resources on trivial (too easy) or invalid (too hard) images.

### The Solution

We formulate this as a **constrained optimization problem**:

$$f(\mathbf{x}) = \begin{cases}
0 & \text{if } r(\mathbf{x}) < \tau \text{ (rejected)} \\
r(\mathbf{x}) - \tau + \epsilon & \text{if } \tau \leq r(\mathbf{x}) < 1.0 \text{ (sweet spot)} \\
0 & \text{if } r(\mathbf{x}) = 1.0 \text{ (perfect, trivial)}
\end{cases}$$

where:
- $r(\mathbf{x})$ = score_ratio = grader_score / max_score
- $\tau$ = acceptance threshold (default: 0.60)
- $\epsilon$ = numerical visibility buffer (default: 0.001)

This peaked reward **explicitly penalizes** both failure and perfect scores, steering optimization toward maximally challenging yet valid images.

---

## Solution Architecture

### Three-Layer Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                   WARM-START LAYER                          │
│  Load historical grading data + seed Optuna TPE with past   │
│  observations from previous runs                            │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                ITERATIVE OPTIMIZATION LOOP                  │
│                    (N_ROUNDS iterations)                    │
├─────────────────────────────────────────────────────────────┤
│ [1] TPE Sampler          → Suggest 5 diverse strength       │
│                           values (0.20–0.65 range)          │
├─────────────────────────────────────────────────────────────┤
│ [2] Stable Diffusion     → Generate 100 images per          │
│                           exercise per round                │
├─────────────────────────────────────────────────────────────┤
│ [3] GPT-4V Grader        → Score images against rubrics     │
├─────────────────────────────────────────────────────────────┤
│ [4] Objective Computation→ Apply peaked reward function     │
├─────────────────────────────────────────────────────────────┤
│ [5] TPE Update           → Add observations, learn from     │
│                           data, generate next suggestions   │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                   VISUALIZATION & EXPORT                    │
│  Convergence plots, per-round diagnostics, Excel summaries  │
└─────────────────────────────────────────────────────────────┘
```

### Key Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Generator** | Stable Diffusion v1.5 (img2img) | Controlled image variation via strength ∈ [0.20, 0.65] |
| **Grader** | Azure OpenAI GPT-4V | Vision-language evaluation against structured rubrics |
| **Optimizer** | Optuna TPE Sampler | Gradient-free Bayesian optimization with warm-start support |
| **Storage** | SQLite | Persistent trial database for reproducibility & resumption |

---

## Installation

### Prerequisites

- **Python 3.9+**
- **CUDA GPU** (recommended for Stable Diffusion)
- **Virtual Environment** (venv or conda recommended)

### Setup Steps

```bash
# 1. Navigate to workspace
cd c:\Users\edupa\Desktop\ETH

# 2. Create and activate virtual environment
python -m venv venv_sd
.\venv_sd\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify Azure credentials are set
# Edit optunaEnhanced/pipeline_optuna_full.ipynb:
#   API_KEY = "your_azure_openai_key"
#   ENDPOINT = "your_azure_endpoint"
#   DEPLOYMENT = "your_model_deployment_name"
```

### Required Dependencies

```
torch>=2.0.0
diffusers>=0.21.0
transformers>=4.30.0
compel>=0.1.8
optuna>=3.0.0
pandas>=1.5.0
matplotlib>=3.7.0
numpy>=1.24.0
pillow>=9.5.0
openai>=1.0.0
openpyxl>=3.10.0
```

---

## Quick Start

### 1. Prepare Data

Ensure your directory structure matches:

```
DATA_DIR = C:\Users\edupa\Desktop\ETH\diffusion_module\data\
  ├── exercice_1/
  │   ├── correct_image.png
  │   ├── instruction_1.txt
  │   └── rubric_1.json
  ├── exercice_2/
  └── ...

RESULTS_DIR = C:\Users\edupa\Desktop\ETH\grader\results\
  ├── exercice_1.xlsx    (from prior grading runs)
  └── ...

GEN_DIR = C:\Users\edupa\Desktop\ETH\diffusion_module\generated_images\
  ├── generated_exercice_1/
  │   └── metadata.json  (strength & noise parameters)
  └── ...
```

### 2. Configure Pipeline

Open `optunaEnhanced/pipeline_optuna_full.ipynb` and set key parameters:

```python
# Number of rounds (optimization iterations)
OPTUNA_ROUNDS = 3  # or 5 for more thorough search

# Number of images per exercise per round
NUM_SAMPLES = 100

# Acceptance threshold (60% = C grade equivalent)
DEFAULT_THRESHOLD_ENHANCED = 0.60

# Whether to penalize perfect scores
PENALISE_PERFECT = True
```

### 3. Run the Pipeline

```bash
# From VS Code or Jupyter Lab:
jupyter notebook optunaEnhanced/pipeline_optuna_full.ipynb

# Or in terminal:
jupyter lab optunaEnhanced/pipeline_optuna_full.ipynb
```

**Execution order**:
1. Cell 1: Academic methodology writeup
2. Cell 2-5: Dependencies & config
3. Cell 6-8: Load SD pipeline & Azure grader
4. Cell 9: Helper functions
5. Cell 10-11: Optuna study management
6. Cell 12: Warm-start (loads historical data)
7. Cell 13: Generate images
8. Cell 14: Grade images
9. Cell 15: Optuna update
10. Cell 16: Diagnostic plots
11. Cell 17: **Main loop** ← runs all OPTUNA_ROUNDS
12. Cell 18: Convergence visualization
13. Cell 19: Launch dashboard

### 4. Monitor Results

```bash
# Launch interactive Optuna dashboard
pip install optuna-dashboard
optuna-dashboard sqlite:///C:/Users/edupa/Desktop/ETH/optunaEnhanced/optuna.db

# Open browser to http://localhost:8080
```

---

## Configuration

### Threshold Configuration

The framework supports exercise-specific thresholds:

**Exercise 1** (Binary):
- Accepted: score = 4/4 (perfect)
- Rejected: score = 0/4 (no points)
- Intermediate: 1-3 points (neither accepted nor bad)

**Exercises 2-4** (Continuous):
- Accepted: score_ratio ≥ 0.60 (60%)
- Rejected: score_ratio < 0.60
- Sweet spot: 0.60 ≤ score_ratio < 1.0

### Objective Function Parameters

```python
# Acceptance threshold for non-binary exercises
DEFAULT_THRESHOLD_ENHANCED = 0.60

# Small constant ensuring boundary scores get positive reward
EPSILON = 1e-3  # e.g., 0.60 score_ratio → 0.001 objective

# Penalize perfect scores as trivially easy
PENALISE_PERFECT = True

# Strength bounds for img2img transformation
STRENGTH_BOUNDS = (0.20, 0.65)
```

### Optimization Hyperparameters

```python
# Number of suggestions per round (distinct strength values to try)
N_SUGGEST = 5

# Images generated per exercise per round
NUM_SAMPLES = 100

# Total optimization rounds
OPTUNA_ROUNDS = 3
```

---

## Pipeline Workflow

### Round-Based Procedure

For each round $t = 1, \ldots, N_{\text{rounds}}$:

#### Step 1: Suggestion
Optuna's TPE sampler proposes $N_{\text{suggest}} = 5$ diverse strength values:

$$\{\sigma_1^{(t)}, \ldots, \sigma_5^{(t)}\} \leftarrow \text{TPE-Ask}(\text{Study})$$

These acquisition-function-maximizing values balance exploration (find new regions) and exploitation (refine good regions).

#### Step 2: Image Generation
Generate $N_{\text{samples}} = 100$ images per exercise by cycling through suggestions:

$$\mathbf{I}_{j}^{(t)} = \text{SD-img2img}(\mathbf{I}_{\text{ref}}, \mathbf{p}, \sigma = \sigma_{(j \mod 5)}^{(t)})$$

Images are saved with metadata:
- Image filename
- Strength parameter used
- Distortion metadata

#### Step 3: Grading
GPT-4V scores each image against the exercise rubric:

$$s_j^{(t)} = \text{GPT-4V}(\mathbf{I}_j^{(t)}, \text{rubric})$$

Scores are normalized to ratios:
$$r_j^{(t)} = \frac{s_j^{(t)}}{s_{\max}}$$

#### Step 4: Objective Computation
Apply peaked reward function to each score ratio:

$$f_j^{(t)} = \begin{cases}
0 & \text{if } r_j^{(t)} < 0.60 \\
r_j^{(t)} - 0.60 + 0.001 & \text{if } 0.60 \leq r_j^{(t)} < 1.0 \\
0 & \text{if } r_j^{(t)} = 1.0
\end{cases}$$

#### Step 5: Update & Learn
Add all $(strength, objective)$ pairs as new Optuna trials:

$$\text{Study}.add\_trials\left(\{(\sigma_{(j \mod 5)}^{(t)}, f_j^{(t)}) : j=1 \ldots 100\}\right)$$

TPE model updates its kernel density estimators and generates next round's suggestions.

### Per-Round Output

Each round produces:

**Subdirectory**: `round_{t}/`

| File | Contents |
|------|----------|
| `exercice_1_scores.xlsx` | Grading details: image, score, score_ratio, strength, objective, accepted/bad flags |
| `exercice_2_scores.xlsx` | ... |
| `exercice_3_scores.xlsx` | ... |
| `exercice_4_scores.xlsx` | ... |
| `summary.xlsx` | Per-exercise summary: n_images, mean_objective, best_objective, n_sweet_spot, pct_sweet_spot, next suggestions |
| `optuna_diagnostic.png` | 2-row figure: (top) objective vs strength scatter colored by acceptance status; (bottom) trial history with running best |

---

## Key Concepts

### The Peaked Objective Function

**Why not maximize 1 - score_ratio?**

A naive "stress" objective $\text{stress} = 1 - r$ is **monotonically decreasing** in score. This creates perverse incentives:
- Failed images (r=0.2) → stress=0.8 → highly rewarded
- Valid but hard (r=0.7) → stress=0.3 → less rewarded
- Perfect (r=1.0) → stress=0 → not rewarded

Our **peaked reward** inverts this logic:

```
Objective vs Score Ratio

  ▲
  │     
  │        ┌─────────┐
  │       /           \
  │      /             \
  │     /               \
  │ ───┴─────────────────┴─── ► score_ratio
      ↑                ↑
     τ=0.60         1.0
   (threshold)    (perfect)

Sweet Spot: 0.60 ≤ r < 1.0
→ Reward = r - 0.60 + ε
→ Higher r means higher reward (but not at r=1.0)
```

### Warm-Start Integration

Rather than starting from scratch, we inject observations from **all previous grading runs**:

$$\mathcal{D}_{\text{historical}} = \{(strength_i, objective_i) : i=1 \ldots N_{\text{prev}}\}$$

TPE immediately learns from this data, building better kernel estimators from day one. No wasted iterations on regions already explored.

### The Strength Parameter

The single tunable parameter in img2img mode:

- **Low strength (0.20)**: Minimal transformation, image stays close to reference
- **High strength (0.65)**: Major transformation, image deviates significantly
- **Search space [0.20, 0.65]**: Bounded to ensure realistic variations

---

## Output & Results

### File Structure After Run

```
optunaEnhanced/
├── optuna.db                          # SQLite trial database (persistent)
├── pipeline_optuna_full.ipynb         # Main notebook
├── round_1/
│   ├── exercice_1_scores.xlsx         # 100 image details
│   ├── exercice_2_scores.xlsx
│   ├── exercice_3_scores.xlsx
│   ├── exercice_4_scores.xlsx
│   ├── summary.xlsx                   # Round 1 summary
│   └── optuna_diagnostic.png          # Diagnostic plot
├── round_2/
│   ├── exercice_1_scores.xlsx
│   ├── ...
│   └── optuna_diagnostic.png
├── round_3/
│   └── ...
└── convergence.png                    # Running best across all rounds
```

### Excel Column Descriptions

**`exercice_N_scores.xlsx`** columns:

| Column | Type | Example | Meaning |
|--------|------|---------|---------|
| image | str | "img_5.png" | Filename (saved under `round_{t}/{exercice_N}/`) |
| score | int | 6 | Raw points awarded by grader |
| max_score | int | 10 | Maximum possible score |
| score_ratio | float | 0.6000 | score / max_score |
| strength | float | 0.4230 | IMG2IMG strength parameter used |
| objective | float | 0.0010 | Peaked reward (0 if rejected/perfect, >0 if sweet-spot) |
| accepted | bool | True | Passes threshold (score_ratio ≥ 0.60) |
| bad | bool | False | Below threshold (score_ratio < 0.60) |
| details | JSON | `{...}` | Full grader response with per-rule evaluation |

**`summary.xlsx`** columns:

| Column | Example | Meaning |
|--------|---------|---------|
| exercise | "exercice_2" | Exercise identifier |
| round | 1 | Round number |
| n_images | 87 | Images successfully graded in this round |
| mean_objective | 0.0523 | Average peaked reward in round |
| best_objective | 0.2134 | Maximum peaked reward in round |
| n_sweet_spot | 34 | Count of images in sweet spot (0.60 ≤ r < 1.0) |
| n_zero_obj | 53 | Count of rejected/perfect images |
| pct_sweet_spot | 0.391 | Fraction achieving sweet spot |
| suggestions_next | "[0.35, 0.42, ...]" | Next round's 5 strength suggestions |

### Convergence Plot (`convergence.png`)

Four subplots (one per exercise), each showing:

- **X-axis**: Cumulative observation count (including warm-start)
- **Y-axis**: Running best objective achieved so far
- **Vertical line**: Marks where optimization rounds began (after warm-start)
- **Horizontal line**: Theoretical peak (1.0 - threshold)

**Interpretation**:
- **Flat line** → optimization not improving
- **Upward trend** → TPE learning better regions
- **Plateau** → convergence (near-optimal parameter region found)

### Diagnostic Plot (`round_N/optuna_diagnostic.png`)

**Top row** (Objective vs Strength scatter):
- **Green points**: Accepted images (passed threshold)
- **Red points**: Rejected images (below threshold)
- **Blue points**: Intermediate (neither accepted nor explicitly rejected)
- **Green dashed line**: Sweet-spot peak (what we're steering toward)
- **Red dashed line**: Objective = 0 baseline
- **Red vertical dashed lines**: Next round's strength suggestions

**Bottom row** (Optuna trial history):
- **Orange dots**: Each trial's objective value
- **Red line**: Running best (maximum seen so far)
- **X-axis**: Trial number (globally across all rounds)
- **Y-axis**: Objective value

---

## Troubleshooting

### Issue: Threshold Appears Wrong in Memory

**Symptom**: Notebook prints "Threshold in memory: 0.70" but config says 0.60

**Solution**:
```python
# In config cell, explicitly set:
DEFAULT_THRESHOLD_ENHANCED = 0.60

# Restart kernel and re-run config cell
# Print to verify:
print(f"Threshold in memory: {DEFAULT_THRESHOLD_ENHANCED}")
```

### Issue: Objectives Show as 0.00 in Excel

**Symptom**: Excel displays "0.00" for all objective values despite knowing they're correct

**Root Cause**: EPSILON too small; after rounding to 4 decimals, small values disappear

**Solution**:
```python
# In compute_objective():
EPSILON = 1e-3  # Increased from 1e-6

# Example: threshold score (6/10 = 0.60 ratio)
# → objective = 0.60 - 0.60 + 0.001 = 0.001
# → displays as 0.0010 in Excel (not 0.0000)
```

### Issue: API Authentication Errors

**Symptom**: OpenAI authentication failures when grading

**Solution**:
```python
# Verify Azure credentials in config cell:
API_KEY = "your_actual_key"  # Not placeholder
ENDPOINT = "https://your-openai-ethel.openai.azure.com/"
DEPLOYMENT = "your_deployment_name"

# Test grader before main loop
client = AzureOpenAI(api_key=API_KEY, ...)
print("Grader client ready!")
```

### Issue: Out of Memory (CUDA)

**Symptom**: CUDA out of memory during image generation

**Solution**:
```python
# Reduce simultaneous processing:
NUM_SAMPLES = 50  # Reduce from 100
NUM_INFERENCE_STEPS = 15  # Reduce from 20

# Or enable memory optimizations:
pipe.enable_attention_slicing()
pipe.enable_vae_slicing()
```

### Issue: Database Lock / Optuna Errors

**Symptom**: "Database is locked" when resuming optimization

**Solution**:
```bash
# Delete the corrupted database and restart
rm C:\Users\edupa\Desktop\ETH\optunaEnhanced\optuna.db

# Re-run warm-start cell to rebuild from Excel observations
```

---

## Project Structure

```
ETH/
├── README.md                               ← This file
├── requirements.txt                        ← Dependencies
│
├── diffusion_module/
│   ├── ETH.code-workspace
│   ├── pretrained_inference.ipynb
│   ├── data/
│   │   ├── exercice_1/ {image, instruction, rubric}
│   │   ├── exercice_2/
│   │   ├── exercice_3/
│   │   └── exercice_4/
│   └── generated_images/
│       ├── generated_exercice_1/ {images + metadata.json}
│       └── ...
│
├── grader/
│   ├── analysis.ipynb                     ← Analysis utilities
│   ├── graderAssistant.ipynb
│   └── results/
│       ├── exercice_1.xlsx                ← Historical grading
│       ├── exercice_2.xlsx
│       ├── exercice_3.xlsx
│       └── exercice_4.xlsx
│
├── optunaEnhanced/                         ← **MAIN PIPELINE**
│   ├── pipeline_optuna_full.ipynb          ← Primary notebook
│   ├── optuna.db                           ← Trial database
│   ├── round_1/
│   │   ├── exercice_1/ {generated images}
│   │   ├── exercice_1_scores.xlsx
│   │   ├── summary.xlsx
│   │   └── optuna_diagnostic.png
│   ├── round_2/
│   └── round_3/
│   └── convergence.png                     ← Overall convergence
│
├── optuna/                                 ← Alternative optuna structure
│   └── optuna.db
│
├── pipeline/                               ← Earlier experiments
│   └── ...
│
├── venv_sd/                                ← Python virtual environment
│   ├── Scripts/ {Activate.ps1, ...}
│   └── Lib/site-packages/ {installed packages}
│
└── swift_batch_process/                    ← Utility scripts
    └── shared_grader.py
```

---

## References & Further Reading

### Academic Concepts

- **Bayesian Optimization**: Brochu et al. (2010), "A Tutorial on Bayesian Optimization of Expensive Cost Functions"
- **Tree-structured Parzen Estimator (TPE)**: Bergstra et al. (2011), "Algorithms for Hyper-Parameter Optimization"
- **Optuna Framework**: https://optuna.readthedocs.io/

### Technologies Used

- **Stable Diffusion**: Rombach et al. (2022), "High-Resolution Image Synthesis with Latent Diffusion Models"
- **GPT-4V**: OpenAI (2023), "GPT-4 Technical Report"
- **Compel Library**: https://github.com/damian0815/compel

### Related Work

- Adversarial example generation in ML
- Active learning for educational assessment
- Generative model control via diffusion parameters

---

## Citation

If you use this framework in research, please cite:

```bibtex
@software{eth_adv_testgen_2024,
  title={Adversarial Test Case Generation via Bayesian Optimization},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo}
}
```

---

## License

[Specify your license here: MIT, Apache 2.0, etc.]

---

## Contact & Support

For questions or issues:
1. Check the **Troubleshooting** section above
2. Review the **Methodology** writeup in cell 1 of the notebook
3. Inspect Excel outputs and diagnostic plots for clues
4. Examine optuna.db via the dashboard

**Last Updated**: April 8, 2026
