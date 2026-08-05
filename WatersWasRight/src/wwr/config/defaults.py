"""Default constants carried over from the original notebooks.

These are the values discovered empirically in the old pipeline (see
BO_EXPERIMENTS/pipeline3, OPTUNA_EXPERIMENTS/optunaEnhanced,
similarity_evaluation_BO). They are defaults only -- every one of them is
overridable per exercise via ExerciseConfig.
"""

DEFAULT_STRENGTH_BOUNDS: tuple[float, float] = (0.20, 0.65)
DEFAULT_GUIDANCE_SCALE: float = 6.5
DEFAULT_NUM_INFERENCE_STEPS: int = 20
DEFAULT_WARM_START_SAMPLES: int = 100

DEFAULT_DREF_THRESHOLD: float = 0.25
DEFAULT_SCORE_RATIO_THRESHOLD: float = 0.60
DEFAULT_BORDERLINE_EPSILON: float = 0.05

DEFAULT_BO_ROUNDS: int = 3
DEFAULT_N_SUGGEST_PER_ROUND: int = 5
DEFAULT_GP_KERNEL_NU: float = 2.5
DEFAULT_EI_XI: float = 0.01
DEFAULT_EI_N_CANDIDATES: int = 10_000
DEFAULT_EI_MIN_GAP: float = 0.005

DEFAULT_OPTUNA_N_STARTUP_TRIALS: int = 10

DEFAULT_GRADING_TEMPERATURE: float = 0.0
DEFAULT_GRADING_MAX_TOKENS: int = 1200
DEFAULT_PROMPT_TEMPLATE_VERSION: str = "v1"
DEFAULT_AZURE_API_VERSION: str = "2024-02-15-preview"

DEFAULT_XAI_IMAGES_PER_CATEGORY: int = 6

DEFAULT_GRADING_CONCURRENCY: int = 12
