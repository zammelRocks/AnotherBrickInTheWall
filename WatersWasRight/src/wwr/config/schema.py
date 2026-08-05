"""Typed configuration objects.

ExerciseConfig / its sub-configs are pydantic v2 models: they're parsed from
YAML manifests authored by humans, so validation + clear error messages
matter here. RunConfig carries process-wide settings and reads secrets from
the environment (never from a committed manifest).
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from wwr.config import defaults as d

VALID_QUANTITIES = {"f", "dfdx", "d2fdx2"}
VALID_RELATIONS = {"gt", "ge", "lt", "le", "eq"}


class ExactScoreOverride(BaseModel):
    """Declarative replacement for the old hardcoded exercise-1 binary rule:
    only an exact `good_score` counts as accepted, everything else rejected.
    """

    enabled: bool = False
    good_score: float | None = None
    bad_score: float | None = None

    @model_validator(mode="after")
    def _check_scores_present_if_enabled(self) -> "ExactScoreOverride":
        if self.enabled and self.good_score is None:
            raise ValueError("exact_score_override.good_score is required when enabled=true")
        return self


class ThresholdConfig(BaseModel):
    dref_confusing_max: float = d.DEFAULT_DREF_THRESHOLD
    score_ratio_confusing_max: float = d.DEFAULT_SCORE_RATIO_THRESHOLD
    dref_robust_min: float = d.DEFAULT_DREF_THRESHOLD
    score_ratio_robust_min: float = d.DEFAULT_SCORE_RATIO_THRESHOLD
    borderline_epsilon: float = d.DEFAULT_BORDERLINE_EPSILON
    exact_score_override: ExactScoreOverride = Field(default_factory=ExactScoreOverride)


class GenerationConfig(BaseModel):
    strength_bounds: tuple[float, float] = d.DEFAULT_STRENGTH_BOUNDS
    guidance_scale: float = d.DEFAULT_GUIDANCE_SCALE
    num_inference_steps: int = d.DEFAULT_NUM_INFERENCE_STEPS
    num_warm_start_samples: int = d.DEFAULT_WARM_START_SAMPLES

    @field_validator("strength_bounds")
    @classmethod
    def _bounds_ordered(cls, v: tuple[float, float]) -> tuple[float, float]:
        lo, hi = v
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError(f"strength_bounds must satisfy 0 <= lo < hi <= 1, got {v}")
        return v


class BayesianConfig(BaseModel):
    kernel_nu: float = d.DEFAULT_GP_KERNEL_NU
    xi: float = d.DEFAULT_EI_XI
    n_candidates: int = d.DEFAULT_EI_N_CANDIDATES
    min_gap: float = d.DEFAULT_EI_MIN_GAP


class OptunaConfig(BaseModel):
    n_startup_trials: int = d.DEFAULT_OPTUNA_N_STARTUP_TRIALS
    storage_url: str | None = None


class OptimizationConfig(BaseModel):
    rounds: int = d.DEFAULT_BO_ROUNDS
    n_suggest_per_round: int = d.DEFAULT_N_SUGGEST_PER_ROUND
    bayesian: BayesianConfig = Field(default_factory=BayesianConfig)
    optuna: OptunaConfig = Field(default_factory=OptunaConfig)


class GradingConfig(BaseModel):
    model_deployment: str | None = None
    temperature: float = d.DEFAULT_GRADING_TEMPERATURE
    max_tokens: int = d.DEFAULT_GRADING_MAX_TOKENS
    prompt_template_version: str = d.DEFAULT_PROMPT_TEMPLATE_VERSION


class XAIConfig(BaseModel):
    n_images_per_category: int = d.DEFAULT_XAI_IMAGES_PER_CATEGORY
    run_ablation: bool = True
    run_prompt_improvement: bool = True


class RubricRule(BaseModel):
    id: str
    points: float
    quantity: str
    relation: str
    expected: float

    @field_validator("quantity")
    @classmethod
    def _valid_quantity(cls, v: str) -> str:
        if v not in VALID_QUANTITIES:
            raise ValueError(f"rubric rule quantity must be one of {VALID_QUANTITIES}, got {v!r}")
        return v

    @field_validator("relation")
    @classmethod
    def _valid_relation(cls, v: str) -> str:
        if v not in VALID_RELATIONS:
            raise ValueError(f"rubric rule relation must be one of {VALID_RELATIONS}, got {v!r}")
        return v


class Rubric(BaseModel):
    max_score: float
    rules: list[RubricRule]

    @model_validator(mode="after")
    def _points_sum_matches_max_score(self) -> "Rubric":
        total = sum(r.points for r in self.rules)
        if abs(total - self.max_score) > 1e-6:
            raise ValueError(
                f"rubric max_score={self.max_score} does not match sum of rule points={total}"
            )
        return self


class ExerciseConfig(BaseModel):
    exercise_id: str
    display_name: str
    reference_image_path: Path
    instruction: str
    rubric: Rubric
    interpretation_hint: str

    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    grading: GradingConfig = Field(default_factory=GradingConfig)
    xai: XAIConfig = Field(default_factory=XAIConfig)

    @field_validator("reference_image_path")
    @classmethod
    def _reference_image_must_exist(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"reference_image_path does not exist: {v}")
        return v


class RunConfig(BaseSettings):
    """Process-wide settings. Azure credentials come from the environment
    (.env), never from a committed exercise manifest.
    """

    model_config = SettingsConfigDict(env_prefix="", extra="ignore", populate_by_name=True)

    output_root: Path
    cache_root: Path

    azure_openai_api_key: str = Field(validation_alias="AZURE_OPENAI_API_KEY")
    azure_openai_endpoint: str = Field(validation_alias="AZURE_OPENAI_ENDPOINT")
    azure_openai_deployment: str = Field(validation_alias="AZURE_OPENAI_DEPLOYMENT")
    azure_openai_api_version: str = Field(
        default=d.DEFAULT_AZURE_API_VERSION, validation_alias="AZURE_OPENAI_API_VERSION"
    )

    grading_concurrency: int = d.DEFAULT_GRADING_CONCURRENCY
    gpu_pool_size_sd: int = 1
    gpu_pool_size_embedding: int = 1
    share_gpu_between_pools: bool = True
    seed: int | None = None
