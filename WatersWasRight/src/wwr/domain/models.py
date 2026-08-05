"""Runtime domain records.

Frozen dataclasses, not pydantic: these are high-volume, internally-produced
records (one per generated image, per grading call, ...). They don't need
re-validation on every construction the way externally-authored config does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class ClassificationLabel(str, Enum):
    CONFUSING = "confusing"
    ROBUST_TO_NOISE = "robust_to_noise"
    NEITHER = "neither"


class OptimizerSource(str, Enum):
    WARM_START = "warm_start"
    BAYESIAN_OPT = "bayesian_opt"
    OPTUNA_TPE = "optuna_tpe"


@dataclass(frozen=True)
class GenerationParams:
    strength: float
    guidance_scale: float
    num_inference_steps: int
    seed: int | None = None


@dataclass(frozen=True)
class GeneratedImage:
    exercise_id: str
    round_index: int
    sample_index: int
    optimizer_source: OptimizerSource
    params: GenerationParams
    image_path: Path
    image_hash: str
    generated_at: str


@dataclass(frozen=True)
class RuleBreakdown:
    rule_id: str
    satisfied: bool
    points_awarded: float
    max_points: float
    explanation: str


@dataclass(frozen=True)
class GradingResult:
    image_path: Path
    image_hash: str
    prompt_variant: str
    total_score: float
    max_score: float
    rules: tuple[RuleBreakdown, ...]
    model_deployment: str
    graded_at: str

    @property
    def score_ratio(self) -> float:
        if self.max_score == 0:
            return 0.0
        return self.total_score / self.max_score


@dataclass(frozen=True)
class ClassificationRecord:
    image_path: Path
    image_hash: str
    dref: float
    score_ratio: float
    label: ClassificationLabel
    borderline: bool


@dataclass(frozen=True)
class AblationResult:
    exercise_id: str
    image_path: Path
    original_ratio: float
    variant_ratios: dict[str, float | None] = field(default_factory=dict)
    interpretation: str = ""


@dataclass(frozen=True)
class PromptImprovementResult:
    exercise_id: str
    image_path: Path
    original_ratio: float
    improved_ratio: float
    criteria: tuple[str, ...] = field(default_factory=tuple)
