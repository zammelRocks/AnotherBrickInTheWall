"""The four deliverables a user collects at the end of a run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunArtifacts:
    synthetic_data_dir: Path
    grading_json_path: Path
    xai_dir: Path
    stats_xlsx_path: Path | None = None
